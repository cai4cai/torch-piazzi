"""Tests of :func:`piazzi.dogleg` with bounds in the ellipsoid: Ceres Solver's projected line search.

The SciPy ports of ``test_dogleg_box.py`` and the Ceres ports of ``test_ceres_bounds.py`` also run this mode; the tests
here check what is particular to it: the evaluations that the line search costs, monotonicity and feasibility, and
the steps it takes near a bound.
"""

import itertools
import math

import pytest
import torch
from problems import fun_rosenbrock

import piazzi
from piazzi._bounds import projected_gradient_norm
from piazzi.benchmark import get_problem

VARIANTS = {
    "traditional": {},
    "subspace": {"dogleg_type": "subspace"},
    "marquardt": {"damping": "marquardt"},
    "no line search": {"max_line_search_iter": 0},
}


def rosenbrock_case(dtype):
    """Rosenbrock with ``x2 <= 0.5``: the minimiser, (0.70856, 0.5), is on the bound, and the full steps cross it."""
    x0 = torch.tensor([-1.2, 0.4], dtype=dtype)
    bounds = (torch.full((2,), -math.inf, dtype=dtype), torch.tensor([math.inf, 0.5], dtype=dtype))
    return x0, bounds


@pytest.mark.parametrize("dtype", [torch.float64, torch.float32])
@pytest.mark.parametrize("variant", list(VARIANTS))
def test_bounded_rosenbrock_matches_trf(dtype, variant):
    x0, bounds = rosenbrock_case(dtype)
    res = piazzi.least_squares(fun_rosenbrock, x0, method="dogleg", bounds=bounds, **VARIANTS[variant])
    ref = piazzi.least_squares(fun_rosenbrock, x0.double(), method="trf", bounds=tuple(b.double() for b in bounds))
    assert res.converged, res.message
    assert res.x[1].item() == 0.5  # on the bound exactly, where trf stays a hair inside
    tol = 1e-6 if dtype == torch.float64 else 1e-3
    assert res.x.double() == pytest.approx(ref.x, abs=tol)
    assert res.fun.item() == pytest.approx(ref.fun.item(), rel=tol)


def test_never_steps_uphill_or_leaves_the_bounds():
    x0, bounds = rosenbrock_case(torch.float64)
    infos = []
    res = piazzi.least_squares(fun_rosenbrock, x0, method="dogleg", bounds=bounds, callback=infos.append)
    assert res.converged, res.message
    for info in infos:
        assert bool(((info.x >= bounds[0]) & (info.x <= bounds[1])).all())
        if info.accepted:
            assert info.fun < info.fun_start
        else:
            assert info.fun == info.fun_start


def counted_system(fun):
    """A residual system and a value function that count their calls."""
    calls = {"system": 0, "value": 0}
    model = piazzi.residual_model(fun)

    def system(x):
        calls["system"] += 1
        return model(x)

    def value(x):
        calls["value"] += 1
        return 0.5 * fun(x).square().sum()

    return system, value, calls


def test_line_search_evaluates_values_and_the_system_only_at_accepted_points():
    """Every point that the line search only compares costs a value evaluation; the system is evaluated at x0 and at
    each accepted point, once."""
    x0, bounds = rosenbrock_case(torch.float64)
    system, value, calls = counted_system(fun_rosenbrock)
    infos = []
    res = piazzi.dogleg(system, x0, bounds=bounds, value_fun=value, first_trial="value", callback=infos.append)
    assert res.converged, res.message
    accepted = sum(info.accepted for info in infos)
    assert res.n_system == calls["system"] == accepted + 1
    assert res.n_fun == calls["value"]
    assert infos[-1].n_system == res.n_system and infos[-1].n_fun == res.n_fun
    per_iteration = [b.n_fun - a.n_fun for a, b in itertools.pairwise(infos)]
    assert max(per_iteration) > 1, "the run should have needed the line search"
    assert max(per_iteration) <= 20  # max_line_search_iter


def test_without_line_search_each_iteration_evaluates_one_trial():
    x0, bounds = rosenbrock_case(torch.float64)
    system, _, calls = counted_system(fun_rosenbrock)
    infos = []
    res = piazzi.dogleg(system, x0, bounds=bounds, max_line_search_iter=0, callback=infos.append)
    assert res.converged, res.message
    assert res.n_system == calls["system"] == len(infos) + 1 and res.n_fun == 0


def test_steps_into_a_face_rather_than_creeping_towards_it():
    """MGH 18 (Biggs EXP6) with Gay's bounds: three bounds are active at the solution.

    A coordinate on a bound whose Gauss-Newton step points out of the box is pinned, and the step solved again without
    it (Ceres does not). Without that the projection clipped it at every step of the line search, and the run took
    over 500 iterations of tiny steps (about 1,300 evaluations); box mode takes 64.
    """
    problem = get_problem("mgh.pb18", dtype=torch.float64, bounded=True)
    assert problem.bounds is not None
    x0 = problem.starts[0].clamp(*problem.bounds)
    res = piazzi.least_squares(problem.fun, x0, method="dogleg", bounds=problem.bounds, max_iter=1000)
    assert res.converged, res.message
    assert problem.log_relative_error(res.fun.item()) >= 4.0
    assert res.n_system + res.n_fun < 100


@pytest.mark.parametrize("damping", ["identity", "marquardt"])
def test_indefinite_curvature_with_a_bound(damping):
    """f = x^4 / 16 - x^2 / 2 per coordinate has minima at +-2 and negative curvature around 0: the Gauss-Newton step
    is not a descent direction there, so the line search follows the Cauchy step. The lower bound -1.5 cuts off the
    minimum at -2, so the second coordinate ends on it."""

    def system(x):
        loss = (x**4 / 16 - x**2 / 2).sum()
        return loss, x**3 / 4 - x, torch.diag(0.75 * x**2 - 1.0)

    x0 = torch.tensor([0.1, -0.2], dtype=torch.float64)
    infos = []
    res = piazzi.dogleg(system, x0, bounds=(-1.5, 3.0), initial_radius=0.5, damping=damping, callback=infos.append)
    assert all(info.fun < info.fun_start for info in infos if info.accepted)
    assert res.converged, res.message
    assert res.x[0].item() == pytest.approx(2.0, abs=1e-4)
    assert res.x[1].item() == -1.5


def test_singular_minimiser_inside_the_bounds_ends_converged():
    """r = x^2 + 5: H vanishes at the minimiser, and the line search lands far closer to it than the step_tol scale.
    Every later trial raises the loss measurably (the Gauss-Newton model misses the curvature r r''): halving the
    radius after each took more than the 20 rejections allowed to collapse it."""
    res = piazzi.least_squares(
        lambda x: x**2 + 5.0, torch.tensor([2.0], dtype=torch.float64), method="dogleg", bounds=(-1.0, 3.0)
    )
    assert res.converged, res.message
    assert abs(res.x.item()) < 1e-5


def test_objective_scale_does_not_matter():
    x0, bounds = rosenbrock_case(torch.float64)
    runs = [
        piazzi.least_squares(lambda x, c=c: c * fun_rosenbrock(x), x0, method="dogleg", bounds=bounds)
        for c in (1.0, 1e-5)
    ]
    assert all(r.converged for r in runs)
    assert runs[0].n_iter == runs[1].n_iter
    assert runs[0].x == pytest.approx(runs[1].x, abs=1e-8)


def test_reaches_a_projected_gradient_of_zero_on_a_bound():
    """Ceres's GradientToleranceConvergenceUpdatesStep, from inside: r = 10 - exp(x), x >= 3, x0 = 5."""
    x0 = torch.tensor([5.0], dtype=torch.float64)
    bounds = (3.0, math.inf)
    res = piazzi.least_squares(lambda x: 10.0 - torch.exp(x), x0, method="dogleg", bounds=bounds)
    assert res.converged, res.message
    assert res.x.item() == 3.0
    g = piazzi.residual_model(lambda x: 10.0 - torch.exp(x))(res.x).g
    assert projected_gradient_norm(res.x, g, torch.tensor([3.0], dtype=torch.float64), torch.tensor([math.inf])) == 0


def test_stops_at_the_first_bound_after_a_trial_that_a_bound_cut():
    """MGH 3 (Powell badly scaled) with Gay's bounds, from the first start: backtracking along the projected path
    alone (Ceres's search) ended with converged=True at 3.9 correct digits of the cost, short of the 4 that count as
    solved; the step to the first bound along the dog-leg step reaches 5.6."""
    problem = get_problem("mgh.pb3", dtype=torch.float64, bounded=True)
    assert problem.bounds is not None
    x0 = problem.starts[0].clamp(*problem.bounds)
    res = piazzi.least_squares(problem.fun, x0, method="dogleg", bounds=problem.bounds, max_iter=1000)
    assert res.converged, res.message
    assert problem.log_relative_error(res.fun.item()) >= 5.0


@pytest.mark.parametrize("region", ["ellipsoid", "box"])
def test_a_trial_without_a_finite_system_is_no_evidence_of_convergence(region):
    """value_fun falls by less than its rounding noise at the first trial, where the system has no value: the run ended
    there as converged. It goes on as if value_fun had no value there either."""

    def value(x):
        return 1 + 0.5 * (x * x).sum()

    def walled(x):
        return torch.where((x.abs() < 3e-8).any(), torch.nan, value(x))

    def system(x):
        return walled(x), x, torch.eye(1, dtype=x.dtype)

    x0 = torch.tensor([4e-8], dtype=torch.float64)
    res, ordinary = (
        piazzi.dogleg(system, x0, value_fun=f, first_trial="value", bounds=(-1.0, 1.0), region=region, step_tol=1e-6)
        for f in (value, walled)
    )
    assert res.n_system > ordinary.n_system  # the system evaluated at trials that value_fun accepted
    assert res.n_iter > 1 and res.n_iter == ordinary.n_iter
    assert torch.equal(res.x, ordinary.x) and res.message == ordinary.message
