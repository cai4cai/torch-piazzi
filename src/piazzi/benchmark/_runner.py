"""Solver selection, execution and scoring for benchmark reports."""

from __future__ import annotations

import importlib
import importlib.util
import math
from collections.abc import Callable
from dataclasses import dataclass, field
from time import perf_counter
from typing import Any

import torch

import piazzi

from ._problem import BenchmarkProblem

SCHEMA_VERSION = 1
NIST_SOLVED_DIGITS = 5.0
COST_SOLVED_DIGITS = 4.0  # Ceres's threshold for correct digits of the cost


@dataclass(frozen=True)
class Solver:
    """An adapter supported by the benchmark runner."""

    method: str
    kind: str
    backend: str = "native"
    dependencies: tuple[str, ...] = ()
    bounded: bool = False
    options: dict[str, Any] = field(default_factory=dict)
    schur: str = "direct"  # for kind "schur": "direct" (piazzi.schur_solver) or "iterative"
    opt_in: bool = False  # left out of a run that names no solvers: run only with --solver

    def unavailable(self, problem: BenchmarkProblem) -> str | None:
        """The reason this solver cannot run the problem, if any."""
        missing = [name for name in self.dependencies if importlib.util.find_spec(name) is None]
        if missing:
            return "missing optional dependency: " + ", ".join(missing)
        if problem.bounds is not None and not self.bounded:
            return "solver does not support bounds"
        if self.kind != "scalar" and problem.fun is None:
            return "solver requires residuals"
        if self.kind == "schur" and problem.blocks is None:
            return "solver requires residual blocks"
        if (
            problem.blocks is not None
            and self.kind != "schur"
            and not (self.backend == "native" and self.method in ("lbfgs", "hzcg"))
        ):
            return "problem requires sparse equations or a limited-memory scalar solver"
        native_trf = self.backend == "native" and self.method == "trf"
        if native_trf and problem.manifold is not None and problem.bounds is not None:
            return "TRF does not support bounds with a manifold"  # it keeps x on a manifold, or within bounds
        native_projected = self.backend == "native" and self.method in ("dogleg", "lm", "gn")
        if native_projected and problem.manifold is not None and problem.bounds is not None:
            return f"{self.method} does not support bounds with a manifold"  # its bounds clip x, not a tangent step
        if self.backend == "nlopt" and problem.manifold is not None and problem.bounds is not None:
            return "NLopt does not support bounds with a manifold"  # a fixed chart has no box
        if self.backend == "cma" and problem.manifold is not None and problem.bounds is not None:
            return "CMA-ES does not support bounds with a manifold"  # a fixed chart has no box
        if self.backend == "cma" and problem.manifold is not None and "x_scale" in self.options:
            return "relative scaling needs plain vectors"  # abs(x0) gives no size for tangent coordinates
        if self.backend == "cma" and problem.n < 2:
            return "CMA-ES needs at least two variables"  # cma does not support one dimension
        return None


SOLVERS = {
    "lm": Solver("lm", "residual", bounded=True),
    "gn": Solver("gn", "residual", bounded=True),
    "dogleg": Solver("dogleg", "residual", bounded=True),
    "trf": Solver("trf", "residual", bounded=True),
    "lm-qr": Solver("lm", "residual", options={"linear_solver": "qr"}),
    "lm-lsmr": Solver("lm", "residual", dependencies=("torchsparsegradutils",), options={"linear_solver": "lsmr"}),
    "lm-schur": Solver("lm", "schur", options={"damping": "marquardt", "max_step": 1e3}),
    "lm-iterative-schur": Solver(
        "lm",
        "schur",
        dependencies=("torchsparsegradutils",),
        options={"damping": "marquardt", "max_step": 1e3},
        schur="iterative",
    ),
    "lbfgs": Solver("lbfgs", "scalar", bounded=True),
    "bfgs": Solver("bfgs", "scalar"),
    **{
        f"scipy-{method}": Solver(method, "scalar", "scipy", ("scipy",), method in ("l-bfgs-b", "nelder-mead"))
        for method in ("bfgs", "l-bfgs-b", "nelder-mead")
    },
    **{
        f"scipy-ls-{method}": Solver(method, "residual", "scipy", ("scipy",), method in ("trf", "dogbox"))
        for method in ("lm", "trf", "dogbox")
    },
    **{f"pypose-{method}": Solver(method, "residual", "pypose", ("pypose",)) for method in ("lm", "gn")},
    **{
        f"torchmin-{method}": Solver(method, "scalar", "torchmin", ("torchmin",))
        for method in (
            "bfgs",
            "l-bfgs",
            "cg",
            "newton-cg",
            "newton-exact",
            "dogleg",
            "trust-ncg",
            "trust-krylov",
            "trust-exact",
        )
    },
}
SOLVERS["hzcg"] = Solver("hzcg", "scalar")

# NLopt's local algorithms, opt-in everywhere: no default run, regression test or notebook includes them, so their
# baselines and outputs do not depend on NLopt. Their budget is NLopt's maxeval, a number of evaluations rather than
# of iterations (an NLopt iteration is an evaluation that lowers the best value). LN_NEWUOA is left out, as it ignores
# bounds, and so is LN_NEWUOA_BOUND: in NLopt 2.11 it loops forever inside NLopt on nist.strd.Hahn1 from start 0 (after
# about 1,500 evaluations, holding the GIL, so that nothing interrupts it). BOBYQA is NLopt's successor to both.
NLOPT_ALGORITHMS = (
    "LN_BOBYQA",
    "LN_COBYLA",
    "LN_NELDERMEAD",
    "LN_SBPLX",
    "LN_PRAXIS",
    "LD_LBFGS",
    "LD_SLSQP",
    "LD_MMA",
    "LD_CCSAQ",
    "LD_TNEWTON_PRECOND_RESTART",
    "LD_VAR2",
)
NLOPT_BUDGET = 1000  # evaluations, NLopt's wrapper's own default, for a run that sets no budget


def nlopt_solvers(prefix: str, budget: int, options: dict[str, Any]) -> dict[str, tuple[Solver, int]]:
    """The opt-in NLopt solvers, named ``prefix + algorithm``, each with ``budget`` evaluations."""
    return {
        prefix + algorithm: (
            Solver(algorithm, "scalar", "nlopt", ("nlopt",), bounded=True, options=options, opt_in=True),
            budget,
        )
        for algorithm in NLOPT_ALGORITHMS
    }


# CMA-ES (piazzi.cma), opt-in everywhere like NLopt: a derivative-free global baseline, seeded so that a run is
# repeatable. Its budget is cma's maxfevals, a number of evaluations; cma checks it after each generation. "cma" starts
# with a standard deviation of sigma0 = 0.5 in every variable, cma's own defaults otherwise; "relative" scales it by the
# size of each variable at the start (x_scale = abs(x0), 1 where x0 is 0), as the NIST problems' variables range
# from 1e-6 to 1e3.
CMA_SETTINGS: dict[str, dict[str, Any]] = {"": {"seed": 0}, "relative": {"seed": 0, "x_scale": "abs(x0)"}}
CMA_BUDGET = 20000


def cma_solvers(separator: str, budget: int) -> dict[str, tuple[Solver, int]]:
    """The opt-in CMA-ES solvers, ``cma`` and ``cma`` + ``separator`` + setting, each with ``budget`` evaluations."""
    return {
        "cma" + (separator + setting if setting else ""): (
            Solver("cma", "scalar", "cma", ("cma",), bounded=True, options=options, opt_in=True),
            budget,
        )
        for setting, options in CMA_SETTINGS.items()
    }


SOLVERS.update((name, solver) for name, (solver, _) in cma_solvers("-", CMA_BUDGET).items())

# Stopping tolerances for NLopt: without one, it runs until maxeval. Relative ones, as NLopt recommends: a relative
# change of the value below ftol_rel, or of every variable below xtol_rel, ends the run as converged.
NLOPT_TOLERANCES = {"ftol_rel": 1e-15, "xtol_rel": 1e-10}
SOLVERS.update((name, solver) for name, (solver, _) in nlopt_solvers("nlopt-", NLOPT_BUDGET, NLOPT_TOLERANCES).items())

# The solver settings of the MGH regression benchmark, kept separate from CLI defaults: MGH_SOLVERS on the 35
# problems, MGH_BOUNDED_SOLVERS on the ten with Gay's bounds.
MGH_RESIDUAL_BUDGET = 1000
MGH_SCALAR_BUDGET = 5000
MGH_SOLVERS = {
    **{name: (SOLVERS[name], MGH_RESIDUAL_BUDGET) for name in ("trf", "lm", "gn", "dogleg")},
    "lbfgs": (Solver("lbfgs", "scalar", bounded=True, options={"line_search": "strong_wolfe"}), MGH_SCALAR_BUDGET),
    **{name: (SOLVERS[name], MGH_SCALAR_BUDGET) for name in ("bfgs", "hzcg")},
}
# NLopt on both the published and the bounded problems, opt-in (see NLOPT_ALGORITHMS): evaluations, not iterations.
MGH_NLOPT_BUDGET = 20000
MGH_NLOPT_SOLVERS = nlopt_solvers("nlopt-", MGH_NLOPT_BUDGET, NLOPT_TOLERANCES)
MGH_CMA_SOLVERS = cma_solvers("-", CMA_BUDGET)  # opt-in, on both kinds of problem
MGH_BOUNDED_SOLVERS = {
    "trf": (SOLVERS["trf"], MGH_RESIDUAL_BUDGET),
    "lm": MGH_SOLVERS["lm"],  # Levenberg-Marquardt with Ceres's projected line search
    "gn": MGH_SOLVERS["gn"],  # Gauss-Newton's Armijo search along the projected path
    "dogleg": MGH_SOLVERS["dogleg"],  # the ellipsoid with Ceres's projected line search
    "dogleg-box": (Solver("dogleg", "residual", bounded=True, options={"region": "box"}), MGH_RESIDUAL_BUDGET),
    "lbfgs": MGH_SOLVERS["lbfgs"],  # L-BFGS-B: the projected L-BFGS of piazzi.lbfgs with bounds
}

# The solver settings of the BAL regression benchmark (tests/bal_benchmark.py): the methods of least_squares_system
# with piazzi.schur_solver, 100 iterations, lm and gn with the step capped as in the bundle adjustment notebook.
BAL_BUDGET = 100
BAL_SOLVERS = {
    "lm": (Solver("lm", "schur", options={"damping": "marquardt", "max_step": 1e3}), BAL_BUDGET),
    "gn": (Solver("gn", "schur", options={"max_step": 1e3}), BAL_BUDGET),
    "dogleg": (Solver("dogleg", "schur"), BAL_BUDGET),
    "trf": (Solver("trf", "schur"), BAL_BUDGET),
}
# The BAL problems of the slow regression test and of --bal-settings: each run under a minute. The other BAL problems
# take longer per run: more points and cameras, and a dense reduced camera matrix in schur_solver.
BAL_PROBLEMS = ("bal.ladybug_49", "bal.ladybug_73", "bal.trafalgar_21", "bal.trafalgar_50", "bal.dubrovnik_16")
MAX_COST_DIGITS = 12.0  # a cost at or below the best known one has this many digits


def best_known_digits(problem: BenchmarkProblem, cost: float) -> float:
    """The correct digits of ``cost`` against ``problem.metadata["best_known_cost"]``, as Ceres Solver counts them.

    A problem without a certified optimum (BAL) is scored against the lowest cost known. A cost at or below it has
    ``MAX_COST_DIGITS``: a better local minimum, not a wrong answer.
    """
    best = problem.metadata["best_known_cost"]
    if not math.isfinite(cost):
        return 0.0
    excess = (cost - best) / best
    return MAX_COST_DIGITS if excess <= 0 else min(max(-math.log10(excess), 0.0), MAX_COST_DIGITS)


def nist_solvers(smoke: bool = False) -> tuple[dict[str, tuple[Solver, int]], dict[str, tuple[Solver, int]]]:
    """The residual and scalar solver settings shared by the NIST notebook and CLI."""
    residual_budget, scalar_budget = (20, 20) if smoke else (2000, 500)
    tolerances = {"step_tol": 1e-8, "ftol": 1e-14}
    native = {**tolerances, "damping": "marquardt"}
    scipy = {"ftol": 1e-14, "xtol": 1e-14, "gtol": 1e-14}
    residual = {
        method: (Solver(method, "residual", bounded=method == "trf", options=native), residual_budget)
        for method in ("dogleg", "trf")
    }
    for method in ("lm", "gn"):
        options = {**native, "max_step": math.inf}
        residual[method] = Solver(method, "residual", options=options), residual_budget
        for linear in ("qr", "lsmr"):
            dependencies = ("torchsparsegradutils",) if linear == "lsmr" else ()
            residual[f"{method} {linear}"] = (
                Solver(method, "residual", dependencies=dependencies, options={**options, "linear_solver": linear}),
                residual_budget,
            )
    residual["lm tau=1e-14"] = (
        Solver("lm", "residual", options={**residual["lm"][0].options, "tau": 1e-14}),
        residual_budget,
    )
    for method in ("lm", "trf", "dogbox"):
        options = scipy if method == "lm" else {**scipy, "x_scale": "jac"}
        adapter = Solver(method, "residual", "scipy", ("scipy",), bounded=method != "lm", options=options)
        residual[f"scipy {method}"] = adapter, residual_budget
    order = ("lm", "lm tau=1e-14", "gn", "lm qr", "gn qr", "lm lsmr", "gn lsmr", "dogleg", "trf")
    residual = {name: residual[name] for name in (*order, "scipy lm", "scipy trf", "scipy dogbox")}
    scalar = {
        f"{method} {label}": (
            Solver(method, "scalar", options={**tolerances, "max_step": math.inf, "line_search": search}),
            scalar_budget,
        )
        for method in ("lbfgs", "bfgs")
        for label, search in (("armijo", "armijo"), ("wolfe", "strong_wolfe"), ("hz", "hager_zhang"))
    }
    scalar["hzcg"] = Solver("hzcg", "scalar", options={"max_step": math.inf}), scalar_budget
    scalar.update(
        (f"torchmin {method}", (SOLVERS[f"torchmin-{method}"], scalar_budget))
        for method in (
            "bfgs",
            "l-bfgs",
            "cg",
            "newton-cg",
            "newton-exact",
            "trust-ncg",
            "trust-exact",
            "trust-krylov",
            "dogleg",
        )
    )
    return residual, scalar


def nist_nlopt_solvers(smoke: bool = False) -> dict[str, tuple[Solver, int]]:
    """NLopt's algorithms with the NIST settings, opt-in: kept out of :func:`nist_solvers` and so of the notebook."""
    return nlopt_solvers("nlopt ", 20 if smoke else 20000, NLOPT_TOLERANCES)


def nist_cma_solvers(smoke: bool = False) -> dict[str, tuple[Solver, int]]:
    """CMA-ES with the NIST settings, opt-in: kept out of :func:`nist_solvers` and so of the notebook."""
    return cma_solvers(" ", 20 if smoke else CMA_BUDGET)


def _objective(problem: BenchmarkProblem) -> Callable:
    """Use the same half squared norm for residual and scalar solvers."""
    residual = problem.fun
    if residual is None:
        return problem.objective

    def objective(x):
        return 0.5 * residual(x).square().sum()

    return objective


def solve(problem: BenchmarkProblem, x0: torch.Tensor, name: str, solver: Solver, limit: int) -> piazzi.OptimizeResult:
    """Run an adapter, leaving error handling and scoring to the caller."""
    if solver.backend == "native":
        if solver.kind == "scalar":
            return piazzi.minimize(
                _objective(problem),
                x0,
                solver.method,
                manifold=problem.manifold,
                bounds=problem.bounds,
                options={"max_iter": limit, **solver.options},
            )
        if solver.kind == "schur":
            assert problem.blocks is not None
            factory = piazzi.iterative_schur_solver if solver.schur == "iterative" else piazzi.schur_solver
            linear_solver = factory(n_eliminate=3 * problem.metadata["n_points"])
            return piazzi.least_squares_system(
                problem.blocks.system,
                x0,
                method=solver.method,
                manifold=problem.blocks.manifold,
                value_fun=problem.blocks.value,
                linear_solver=linear_solver,
                max_iter=limit,
                **solver.options,
            )
        assert problem.fun is not None  # unavailable() rejects residual solvers for scalar-only problems
        return piazzi.least_squares(
            problem.fun,
            x0,
            method=solver.method,
            manifold=problem.manifold,
            bounds=problem.bounds,
            max_iter=limit,
            **solver.options,
        )
    backend = importlib.import_module(f"piazzi.{solver.backend}")
    if solver.backend == "nlopt":
        return backend.minimize(
            _objective(problem),
            x0,
            solver.method,
            bounds=problem.bounds,
            manifold=problem.manifold,
            final_poll=True,  # a claim of convergence that the objective confirms, at up to 2 n evaluations
            options={**solver.options, "maxeval": limit},
        )
    if solver.backend == "cma":
        options = dict(solver.options)
        x_scale = None
        if options.pop("x_scale", None) == "abs(x0)":  # unavailable() refuses it on a manifold
            x_scale = torch.where(x0 == 0, 1.0, x0.abs()).reshape(-1)
        return backend.minimize(
            _objective(problem),
            x0,
            bounds=problem.bounds,
            manifold=problem.manifold,
            x_scale=x_scale,
            final_poll=True,  # a claim of convergence that the objective confirms, at up to 2 n evaluations
            options={**options, "maxfevals": limit},
        )
    if solver.kind == "scalar":
        if solver.backend == "scipy":
            bounds = None if problem.bounds is None else torch.stack(problem.bounds, dim=-1)
            return backend.minimize(
                _objective(problem),
                x0,
                method=solver.method,
                bounds=bounds,
                manifold=problem.manifold,
                options={"maxiter": limit},
            )
        return backend.minimize(
            _objective(problem),
            x0,
            method=solver.method,
            manifold=problem.manifold,
            options={"max_iter": limit, **solver.options},
        )
    if solver.backend == "scipy":
        options = {"method": solver.method, "max_nfev": limit, **solver.options}
        if problem.bounds is not None:
            options["bounds"] = problem.bounds
        return backend.least_squares(problem.fun, x0, manifold=problem.manifold, **options)
    return backend.least_squares(
        problem.fun, x0, method=solver.method, manifold=problem.manifold, max_iter=limit, **solver.options
    )


def solve_nist(problem: BenchmarkProblem, start: int, name: str, solver: Solver, limit: int):
    """Call the same solver dispatch as the CLI, leaving errors to the NIST regression harness."""
    return solve(problem, problem.starts[start].clone(), name, solver, limit)


BUDGET_WORDS = ("maxfevals", "max_iter", "max_nfev", "maxiter", "maxeval", "maximum number", "exceeded")


def _budget_exhausted(result: piazzi.OptimizeResult, limit: int) -> bool:
    """Say whether a run that did not converge stopped on its budget.

    The iteration count reached it, or the message says so (the wrappers of SciPy, pytorch-minimize and NLopt
    report function-evaluation limits in their own words).
    """
    message = result.message.lower()
    return result.n_iter >= limit or any(word in message for word in BUDGET_WORDS)


def system_cost(problem: BenchmarkProblem, solver: Solver) -> float:
    """The cost of one ``n_system`` evaluation of the solver on the problem, in value-only evaluations.

    The weight of ``n_system`` in the report's cost, ``n_fun + 2 n_fun_grad + system_cost * n_system``, with the
    weights of :meth:`piazzi.OptimizeResult.evaluation_cost`: ``1 + n`` for a dense Jacobian by forward-mode
    autograd (``n`` tangent coordinates), ``1 + k`` for residual blocks whose residuals each see ``k`` coordinates
    (:attr:`piazzi.ResidualBlocks.observation_tangent_size`), and 2 for a Hessian-vector product of a scalar
    minimiser, about one value and gradient.
    """
    if solver.kind == "schur":
        assert problem.blocks is not None  # unavailable() rejects the Schur solvers for problems without blocks
        return 1.0 + problem.blocks.observation_tangent_size
    if solver.kind == "scalar":
        return 2.0
    n = problem.n if problem.manifold is None else problem.manifold.tangent_size(problem.x0)
    return 1.0 + n


def _synchronise(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


def run_case(
    problem: BenchmarkProblem, start: int, name: str, limit: int, solver: Solver | None = None
) -> dict[str, Any]:
    """Return one serialisable report row, including failures as data."""
    solver = SOLVERS[name] if solver is None else solver
    options = {
        key: str(value) if isinstance(value, float) and math.isinf(value) else value
        for key, value in solver.options.items()
    }
    settings = {"method": solver.method, "backend": solver.backend, "budget": limit, **options}
    row: dict[str, Any] = {
        "problem": problem.name,
        "solver": name,
        "start": start,
        "settings": settings,
        "objective": None,
        "dual_feas": None,
        "elapsed_time": None,
        "digits": None,
        "solved": False,
        "converged": False,
        "iter": 0,
        "n_fun_grad": 0,
        "n_fun": 0,
        "n_system": 0,
        "system_cost": None,
    }
    unavailable = solver.unavailable(problem)
    if unavailable:
        return dict(row, status="unsupported", message=unavailable)
    row["system_cost"] = system_cost(problem, solver)
    x0 = problem.starts[start].clone()
    _synchronise(x0.device)
    started = perf_counter()
    try:
        result = solve(problem, x0, name, solver, limit)
        _synchronise(x0.device)
    except Exception as err:
        return dict(
            row, status="exception", message=f"{type(err).__name__}: {err}", elapsed_time=perf_counter() - started
        )
    elapsed = perf_counter() - started
    loss = result.fun.item()
    finite = math.isfinite(loss) and bool(torch.isfinite(result.x).all())
    digits = None
    threshold = COST_SOLVED_DIGITS
    if finite and problem.name.startswith("nist.strd.") and problem.x_star is not None:
        digits, threshold = problem.parameter_digits(result.x), NIST_SOLVED_DIGITS
    elif finite and problem.optimal_cost is not None:
        digits = problem.log_relative_error(loss)
    elif finite and problem.metadata.get("best_known_cost") is not None:
        digits = best_known_digits(problem, loss)
    if digits is not None and not math.isfinite(digits):
        digits = None
    if not finite:
        status = "non_finite"
    elif result.converged:
        status = "converged"  # what the solver reports: not checked here (issue 151)
    elif _budget_exhausted(result, limit):
        status = "max_iter"
    else:
        status = "unknown"
    return dict(
        row,
        status=status,
        message=result.message,
        objective=loss if finite else None,
        elapsed_time=elapsed,
        digits=digits,
        solved=finite and digits is not None and digits >= threshold,  # neither optimum nor best known: by the CLI
        converged=bool(result.converged),
        iter=result.n_iter,
        n_fun_grad=result.n_fun_grad,
        n_fun=result.n_fun,
        n_system=result.n_system,
    )
