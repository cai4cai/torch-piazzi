"""The Bundle Adjustment in the Large benchmark of the regression test: piazzi's solvers on the BAL subset.

The problems are those of ``piazzi.benchmark`` (``bal.*``), from their one start, BAL's initial guess, in two tiers:
``PROBLEMS``, the subset of the slow test (a few minutes in all), and ``LARGE_PROBLEMS``, the very slow tier (up to ten
minutes per run: more points and cameras, and :func:`piazzi.schur_solver` forms a dense reduced camera matrix).

Every solver is a method of :func:`piazzi.least_squares_system` on the problem's sparse normal equations, on its
manifold, with the Schur complement (:func:`piazzi.schur_solver`), as in ``notebooks/bundle_adjustment.ipynb``.
A bundle adjustment has no certified optimum: a run is scored by the correct digits of its final cost against the
lowest cost known, ``metadata["best_known_cost"]`` (:func:`cost_digits`), and is *solved* at ``SOLVED`` digits, as
Ceres Solver counts the Moré-Garbow-Hillstrom problems.

The baseline, ``tests/bal_baseline.json``, holds for every run (solver, problem, start) the correct digits, whether the
solver reported convergence, and the evaluations used, in the format of the MGH and NIST baselines. Regenerate it with
``uv run python scripts/bal_baseline.py`` (``--large`` for the very slow tier) and review the diff. Every run is slow
or very slow (see ``test_bal_benchmark.py``).

The default configuration runs on the CPU in float64. A :class:`Config` runs the benchmark elsewhere, for example on a
GPU in float32: the objective runs on ``device`` in ``dtype``, and the normal equations are solved where ``placement``
says (``"cpu64"``, piazzi's default: float64 on the CPU; ``"device"``: on ``device`` in ``dtype``). Its runs are
scored by the final cost re-evaluated in float64 on the CPU, and compared with a baseline of their own,
``tests/bal_baseline.<config>.json`` (``scripts/bal_baseline.py --device mps --dtype float32``).
"""

from __future__ import annotations

import json
import math
import warnings
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import torch

import piazzi
import piazzi.benchmark
from piazzi.benchmark._runner import BAL_BUDGET, BAL_PROBLEMS, MAX_COST_DIGITS, best_known_digits

BASELINE = Path(__file__).with_name("bal_baseline.json")
# The subset of the slow test: a few thousand to twenty thousand points, each run under a minute.
PROBLEMS = list(BAL_PROBLEMS)
# The very slow tier: the other BAL problems of piazzi.benchmark.
LARGE_PROBLEMS = [p for p in piazzi.benchmark.list_problems("bal") if p not in PROBLEMS]
STARTS = (0,)
SOLVED = 4.0  # correct digits of the cost at which a run counts as solved, as for the MGH benchmark
MAX_DIGITS = MAX_COST_DIGITS  # a run at or below the best known cost has this many digits
MAX_ITER = BAL_BUDGET


@dataclass(frozen=True)
class Config:
    """Where the benchmark runs: the device and dtype of the objective, and where the normal equations are solved."""

    device: str = "cpu"
    dtype: str = "float64"
    placement: str = "cpu64"  # "cpu64": float64 on the CPU (piazzi's default), "device": on device in dtype

    def __post_init__(self):
        if self.dtype not in ("float32", "float64"):
            raise ValueError(f"dtype must be float32 or float64, got {self.dtype!r}")
        if self.placement not in ("cpu64", "device"):
            raise ValueError(f"placement must be cpu64 or device, got {self.placement!r}")
        if self.device.startswith("mps") and self.dtype == "float64":
            raise ValueError("MPS has no float64: use dtype float32")

    @property
    def torch_dtype(self) -> torch.dtype:
        return getattr(torch, self.dtype)

    @property
    def name(self) -> str:
        """The name of the configuration in its baseline file: empty for the default one."""
        if self == Config():
            return ""
        return f"{self.device}-{self.dtype}" + ("-device-solve" if self.placement == "device" else "")

    @property
    def baseline(self) -> Path:
        return BASELINE if not self.name else BASELINE.with_name(f"bal_baseline.{self.name}.json")

    def unavailable(self) -> str | None:
        """Why the configuration cannot run on this machine, or ``None``."""
        if self.device.startswith("cuda") and not torch.cuda.is_available():
            return "CUDA is not available"
        if self.device.startswith("mps") and not torch.backends.mps.is_available():
            return "MPS is not available"
        return None

    def solve_settings(self) -> dict:
        if self.placement == "cpu64":
            return {}
        return {"solve_device": self.device, "solve_dtype": self.torch_dtype}


DEFAULT = Config()

# Runs whose result changes from one run to the next in a configuration (MPS float32 is not bit-reproducible), keyed
# by Config.name: a failure is an xfail, not a regression, as PLATFORM_SENSITIVE in mgh_benchmark.py. Found by
# repeating the run: do not loosen the slack for every run instead.
PLATFORM_SENSITIVE = {
    # The default configuration (CPU, float64). Two runs whose final cost is the best known cost of their problem
    # (BEST_KNOWN_COSTS): both stop at max_iter, unconverged, so their digits only measure how exactly a 100-iteration
    # path is reproduced. trf on Venice 52 (12 digits in the baseline): from x0 scaled by 1 +- 1e-13, the same code
    # ends at 3.9 and 2.7 digits on an M2 Pro, its costs parting by 1e-9 relative from the eighth iteration. dogleg on
    # Ladybug 138 (11.3 digits): 4.9 digits on an M2 Pro with unchanged code.
    "": {"trf|bal.venice_52|1", "dogleg|bal.ladybug_138|1"},
    # lm on Ladybug 73: 23 to 49 evaluations over twelve runs of the same code, with converged=True or False (5.1 to
    # 7.0 digits). lm on Trafalgar 50: 13 to 19 evaluations over twelve runs (baseline 13), and 22 in one run of the
    # benchmark, above its limit of 21.
    # dogleg on Trafalgar 50: 19 to 46 evaluations over three runs of the same code (baseline 24, limit 30).
    "mps-float32": {"lm|bal.ladybug_73|1", "lm|bal.trafalgar_50|1", "dogleg|bal.trafalgar_50|1"},
    # lm on Dubrovnik 16: 12 to 17 evaluations over three runs of the same code (baseline 12, limit 15).
    "mps-float32-device-solve": {"lm|bal.dubrovnik_16|1"},
}


def load_data(problem: str) -> None:
    """Download (once) and read the BAL file of ``problem``: it raises ``OSError`` or ``ValueError`` if it cannot.

    Only the data, not the solver: a test skips on these errors, and must not skip on an error of a solver.
    """
    from piazzi.benchmark import _bal

    _bal.read_bal_data(problem.removeprefix("bal."))


def cost_digits(problem: piazzi.benchmark.BenchmarkProblem, cost: float) -> float:
    """The correct digits of ``cost`` against the best known cost of ``problem``, as Ceres Solver counts them.

    That is :meth:`piazzi.benchmark.BenchmarkProblem.log_relative_error` with ``best_known_cost`` in place of the
    optimum, except that a cost at or below the best known one has ``MAX_DIGITS``: it is a better local minimum, not a
    wrong answer (``scripts/bal_baseline.py`` reports it, so that the best known cost can be updated).
    """
    if not math.isfinite(cost):
        return 0.0
    best = problem.metadata["best_known_cost"]
    if best is None:
        raise ValueError(
            f"{problem.name} has no best known cost: add one to BEST_KNOWN_COSTS in src/piazzi/benchmark/_bal.py "
            "(the lowest cost of a long run, see the comment there) before benchmarking it"
        )
    return best_known_digits(problem, cost)


def _system(
    method: str, **settings
) -> Callable[[piazzi.benchmark.BenchmarkProblem, torch.Tensor, Config], piazzi.OptimizeResult]:
    def run(problem, x0, config):
        assert problem.blocks is not None  # every BAL problem has its residual blocks
        schur = piazzi.schur_solver(n_eliminate=3 * problem.metadata["n_points"], block_size=3)
        return piazzi.least_squares_system(
            problem.blocks.system,
            x0,
            method=method,
            manifold=problem.blocks.manifold,
            value_fun=problem.blocks.value,
            max_iter=MAX_ITER,
            linear_solver=schur,
            **config.solve_settings(),
            **settings,
        )

    return run


# The solvers of the benchmark: name -> run(problem, x0) with the settings used for every problem. The generic
# minimisers are left out: they take a flat vector, not a manifold, and would leave SE(3). lm and gn cap the step as in
# the notebook; dogleg and trf have their own trust region (trf solves its subproblem in a subspace, as H is sparse).
SOLVERS = {
    "lm": _system("lm", damping="marquardt", max_step=1e3),
    "gn": _system("gn", max_step=1e3),
    "dogleg": _system("dogleg"),
    "trf": _system("trf"),
}


def run(solver: str, problem: str, start: int, config: Config = DEFAULT) -> dict:
    """Solve ``problem`` from start ``start`` (0, its only one) with ``solver``, in the configuration ``config``.

    The baseline entry, with the final cost as ``"cost"``, for ``scripts/bal_baseline.py`` to compare with the best
    known cost (it is not written to the baseline).
    """
    pb = piazzi.benchmark.get_problem(problem, dtype=config.torch_dtype, device=config.device)
    with warnings.catch_warnings():
        # Solvers may warn about the cases they cannot solve (a singular system, an overflow): the score is the result.
        warnings.simplefilter("ignore")
        result = SOLVERS[solver](pb, pb.starts[start].clone(), config)
    evals = result.n_fun_grad + result.n_fun + result.n_system
    if config.torch_dtype == torch.float64 and config.device == "cpu":
        cost = result.fun.item()
    else:  # scored in float64 on the CPU, so that the digits do not count the rounding of the run's dtype
        pb64 = piazzi.benchmark.get_problem(problem)
        assert pb64.fun is not None and pb64.blocks is not None  # every BAL problem has residuals and blocks
        x = result.x.detach().to(device="cpu").to(torch.float64)  # to the CPU first: no float64 on MPS
        # The rotations of a float32 run are orthogonal only to float32 precision, about 1e-7. Read as they are in
        # float64, those slightly non-rigid cameras can fit the data better than any rigid one (float32 runs of lm on
        # MPS end 5e-7 below the best known cost of bal.trafalgar_21), so the score would count the rounding. On the
        # nearest rigid cameras, which the manifold's project gives, it does not.
        cost = (0.5 * pb64.fun(pb64.blocks.manifold.project(x)).square().sum()).item()
    # Rounded down, so that a run just below the threshold (3.96 digits) is unsolved here too.
    lre = cost_digits(pb, cost)
    return {"lre": math.floor(lre * 10) / 10, "converged": bool(result.converged), "evals": evals, "cost": cost}


def key(solver: str, problem: str, start: int) -> str:
    """The baseline key of a run; ``start`` is 0."""
    return f"{solver}|{problem}|{start + 1}"


def all_keys(problems: list[str] | None = None) -> list[str]:
    """The baseline keys of the runs on ``problems``: both tiers by default."""
    problems = [*PROBLEMS, *LARGE_PROBLEMS] if problems is None else problems
    return [key(s, p, st) for s in SOLVERS for p in problems for st in STARTS]


def is_large(run_key: str) -> bool:
    """Whether a run is in the very slow tier."""
    return run_key.split("|")[1] in LARGE_PROBLEMS


def read_baseline(config: Config = DEFAULT) -> dict[str, dict]:
    return json.loads(config.baseline.read_text())["runs"] if config.baseline.exists() else {}


def write_baseline(runs: dict[str, dict], config: Config = DEFAULT) -> None:
    # One run per line keeps the diff of a regenerated baseline readable.
    entries = {k: {f: v for f, v in entry.items() if f != "cost"} for k, entry in runs.items()}
    lines = [f"  {json.dumps(k)}: {json.dumps(v)}" for k, v in sorted(entries.items())]
    config.baseline.write_text('{\n "runs": {\n' + ",\n".join(lines) + "\n }\n}\n")
