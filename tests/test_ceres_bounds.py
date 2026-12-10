"""Bound-constrained tests ported from Ceres Solver, run on :func:`piazzi.trf`, :func:`piazzi.gauss_newton` (``lm``
and ``gn``), :func:`piazzi.dogleg` and bounded :func:`piazzi.lbfgs`.

Sources (ceres-solver, master; the licence is in ``piazzi/benchmark/_mgh.py``):

- ``examples/more_garbow_hillstrom.cc``: the bounded Moré-Garbow-Hillstrom problems, with Ceres's success rule
  (``-log10`` of the relative error of ``2 * cost`` against the constrained optimum is at least 4) and its three
  starting points per problem (``10**trial * x0``). See ``piazzi/benchmark/_mgh.py``.
- ``internal/ceres/trust_region_minimizer_test.cc``: ``GradientToleranceConvergenceUpdatesStep``, where the
  solution lies on a bound.
- ``internal/ceres/program_test.cc``: ``InfeasibleParameterBlock`` (a lower bound above the upper one is
  rejected, with the word "infeasible").

Differences from Ceres:

- Ceres projects a starting point outside the bounds onto them. :func:`piazzi.lbfgs` does too, but
  :func:`piazzi.trf`, :func:`piazzi.gauss_newton` and :func:`piazzi.dogleg` raise (as SciPy's do), so the
  starting points are projected here.
- Ceres runs these with its default Levenberg-Marquardt strategy and the projected line search that it adds for
  bounds, which ``lm`` and ``lm-marquardt`` follow (identity and Jacobi damping); ``gn`` runs piazzi's Gauss-Newton
  with its halving search along the projected path (Ceres has no Gauss-Newton strategy); the ``dogleg-*`` solvers
  run Ceres's dog-leg strategy in the ellipsoid, with the same line search (traditional and subspace, identity and
  Jacobi scaling). Ceres's steps have no cap: ``lm`` and ``gn`` run with ``max_step=1e7`` rather than piazzi's
  default of 1, which Brown badly scaled (steps of ``1e6``) cannot be solved with.
- Ceres's line-search minimiser (its L-BFGS) rejects bounds (``line_search_preprocessor_test.cc``,
  ``ParameterBlockHasBounds``); piazzi's bounded L-BFGS is L-BFGS-B, so that test is not ported.
- The residual of the objective in :func:`piazzi.lbfgs` is ``0.5 * |r|^2``, as in Ceres (the problems' optima
  are those of ``2 * cost``).
- Ceres's table of the problems it solves is not in the repository, so the problems marked ``xfail`` below are
  the ones that this port does not solve; each says why.
"""

import math

import pytest
import torch

import piazzi
import piazzi.benchmark

SOLVERS = [
    "trf-exact",
    "trf-subspace",
    "lm",
    "lm-marquardt",
    "gn",
    "dogleg-traditional",
    "dogleg-subspace",
    "dogleg-marquardt",
    "lbfgs",
]
# Levenberg-Marquardt (Ceres's default strategy, which is what Ceres's own runs of these problems use) and Gauss-Newton.
GAUSS_NEWTON = {
    "lm": {"method": "lm"},
    "lm-marquardt": {"method": "lm", "damping": "marquardt"},
    "gn": {"method": "gn"},
}
DOGLEG = {
    "dogleg-traditional": {},
    "dogleg-subspace": {"dogleg_type": "subspace"},
    "dogleg-marquardt": {"damping": "marquardt"},
}


def solve(solver, fun, x0, bounds):
    if solver == "lbfgs":
        return piazzi.lbfgs(
            lambda x: 0.5 * fun(x).square().sum(),
            x0,
            bounds=bounds,
            line_search="strong_wolfe",  # extrapolates up to the box: the badly scaled problems need it
            max_iter=2000,
            step_tol=0.0,
            xtol=1e-9,  # relative: an absolute step_tol is out of reach at |x| ~ 1e6 (Brown badly scaled)
            max_step=1e7,
        )
    if solver in GAUSS_NEWTON:
        # max_step: the badly scaled problems need steps of 1e6 (Brown badly scaled), as for L-BFGS-B below.
        options = {"max_iter": 1000, "step_tol": 1e-10, "max_step": 1e7}
        return piazzi.least_squares(fun, x0, bounds=bounds, **options, **GAUSS_NEWTON[solver])
    if solver in DOGLEG:
        return piazzi.least_squares(
            fun, x0, method="dogleg", bounds=bounds, max_iter=1000, step_tol=1e-10, **DOGLEG[solver]
        )
    tr_solver = solver.split("-")[1]
    return piazzi.least_squares(
        fun, x0, method="trf", bounds=bounds, tr_solver=tr_solver, max_iter=1000, step_tol=1e-10
    )


# Runs that this port does not solve: (solver, problem, trial) -> why.
GULF = "Gulf from a far start: the cost is flat there (exp(-large)) and the solver stops above the optimum"
WOOD = "Wood: L-BFGS-B with an Armijo search ends in another local minimum (SciPy's, with a Wolfe search, does not)"
POWELL = "Powell badly scaled from a start on the bounds: SciPy's L-BFGS-B also stops far from the optimum"
DOGLEG_WOOD = "Wood: dogleg ends in another constrained local minimum (its projected gradient vanishes), as box mode"
GULF_FLAT = (
    "Gulf with Jacobi scaling: the first step reaches the flat corner x1 = 1e-16, x2 = 0, where the loss is constant"
    " (the projected gradient is zero)"
)
GN_BADLY_SCALED = (
    "Gauss-Newton's halving search on a badly scaled problem (Powell's from x0, Brown's): it fails without bounds too"
)
XFAIL = {
    ("trf-exact", "mgh.pb11", 2): GULF,
    ("trf-subspace", "mgh.pb11", 2): GULF,
    **{(solver, "mgh.pb11", 2): GULF for solver in DOGLEG},
    **{(s, "mgh.pb14", trial): DOGLEG_WOOD for s in ("dogleg-traditional", "dogleg-subspace") for trial in (0, 1, 2)},
    ("dogleg-marquardt", "mgh.pb11", 0): GULF_FLAT,
    **{(solver, "mgh.pb11", 2): GULF for solver in GAUSS_NEWTON},
    ("lm-marquardt", "mgh.pb11", 0): GULF_FLAT,
    ("gn", "mgh.pb3", 0): GN_BADLY_SCALED,
    **{("gn", "mgh.pb4", trial): GN_BADLY_SCALED for trial in (0, 1, 2)},
    ("lbfgs", "mgh.pb11", 1): GULF,
    ("lbfgs", "mgh.pb11", 2): GULF,
    ("lbfgs", "mgh.pb3", 0): POWELL,
    **{("lbfgs", "mgh.pb14", trial): WOOD for trial in (0, 1, 2)},
}


# The ten problems that Gay gave bounds to (get_problem(name, bounded=True)).
BOUNDED = [f"mgh.pb{k}" for k in (3, 4, 5, 7, 9, 11, 12, 14, 16, 18)]


def cases():
    for solver in SOLVERS:
        for name in BOUNDED:
            for trial in (0, 1, 2):
                reason = XFAIL.get((solver, name, trial))
                marks = [pytest.mark.xfail(reason=reason, raises=AssertionError, strict=True)] if reason else []
                yield pytest.param(solver, name, trial, id=f"{solver}-{name}-t{trial}", marks=marks)


@pytest.mark.parametrize(("solver", "name", "trial"), list(cases()))
def test_more_garbow_hillstrom_with_bounds(solver, name, trial):
    """Ceres: examples/more_garbow_hillstrom.cc, the constrained problems (solved at 4 correct digits)."""
    problem = piazzi.benchmark.get_problem(name, bounded=True)
    assert problem.bounds is not None
    res = solve(solver, problem.fun, problem.starts[trial], problem.bounds)
    assert problem.log_relative_error(res.fun.item()) >= 4.0, (res.message, res.fun.item())
    assert ((res.x >= problem.bounds[0]) & (res.x <= problem.bounds[1])).all()


@pytest.mark.parametrize("solver", SOLVERS)
def test_gradient_tolerance_convergence_updates_step(solver):
    """Ceres: TrustRegionMinimizer.GradientToleranceConvergenceUpdatesStep. The residual 10 - exp(x) has its
    minimiser at ln 10 < 3, so with a lower bound of 3 the solution is on the bound."""
    x0 = torch.tensor([5.0], dtype=torch.float64)
    bounds = (torch.tensor([3.0], dtype=torch.float64), torch.tensor([math.inf], dtype=torch.float64))
    res = solve(solver, lambda x: 10.0 - torch.exp(x), x0, bounds)
    expected_cost = 0.5 * (10.0 - math.exp(3.0)) ** 2
    assert res.converged, res.message
    # L-BFGS-B and dogleg reach the bound exactly; trf stays strictly inside it, within a few ulps.
    assert res.x.item() == pytest.approx(3.0, abs=1e-9 if solver.startswith("trf") else 1e-12)
    assert res.fun.item() == pytest.approx(expected_cost, rel=1e-9)
    assert res.x.item() >= 3.0


@pytest.mark.parametrize("solver", SOLVERS)
def test_infeasible_bounds_are_rejected(solver):
    """Ceres: Program.InfeasibleParameterBlock (lower 2 above upper 1)."""
    x0 = torch.zeros(2, dtype=torch.float64)
    bounds = (torch.tensor([2.0, -1.0], dtype=torch.float64), torch.tensor([1.0, 1.0], dtype=torch.float64))
    with pytest.raises(ValueError, match="bound"):
        solve(solver, lambda x: x, x0, bounds)
