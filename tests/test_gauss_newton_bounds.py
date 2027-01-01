"""Tests of :func:`piazzi.gauss_newton` with bounds: Levenberg-Marquardt with Ceres's projected line search, and
Gauss-Newton with its halving search along the projected path (#185).

The SciPy ports of ``test_dogleg_box.py``, the Ceres ports of ``test_ceres_bounds.py`` and the ``x_scale`` tests of
``test_scaled_manifold.py`` also run these methods; the tests here check what is particular to them: the evaluations
that the search costs, monotonicity and feasibility, the models that the solves use, and the refusals.
"""

import importlib.util
import math

import pytest
import torch
from problems import fun_rosenbrock

import piazzi
from piazzi.benchmark import get_problem

NEEDS_CG = pytest.mark.skipif(
    importlib.util.find_spec("torchsparsegradutils") is None, reason="needs torchsparsegradutils (piazzi[sparse])"
)
D = torch.float64
VARIANTS = {
    "lm": {"method": "lm"},
    "lm-marquardt": {"method": "lm", "damping": "marquardt"},
    "lm-no-line-search": {"method": "lm", "max_line_search_iter": 0},
    "gn": {"method": "gn"},
    "gn-gll": {"method": "gn", "line_search": "gll"},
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
    res = piazzi.least_squares(fun_rosenbrock, x0, bounds=bounds, **VARIANTS[variant])
    ref = piazzi.least_squares(fun_rosenbrock, x0.double(), method="trf", bounds=tuple(b.double() for b in bounds))
    assert res.converged, res.message
    assert res.x[1].item() == 0.5  # on the bound exactly, where trf stays a hair inside
    tol = 1e-6 if dtype == torch.float64 else 1e-3
    assert res.x.double() == pytest.approx(ref.x, abs=tol)


@pytest.mark.parametrize("variant", ["lm", "lm-marquardt", "lm-no-line-search", "gn"])
def test_never_steps_uphill_or_leaves_the_bounds(variant):
    """Levenberg-Marquardt with bounds accepts a strict decrease only; Gauss-Newton keeps its rule, a rise within the
    rounding noise of the loss for a step below step_tol."""
    problem = get_problem("mgh.pb7", dtype=D, bounded=True)  # the helical valley, with a bound active at the end
    assert problem.bounds is not None
    x0 = problem.starts[2].clamp(*problem.bounds)
    infos = []
    res = piazzi.least_squares(
        problem.fun, x0, bounds=problem.bounds, callback=infos.append, max_iter=1000, **VARIANTS[variant]
    )
    assert res.converged, res.message
    noise = 8 * torch.finfo(D).eps
    for info in infos:
        assert bool(((info.x >= problem.bounds[0]) & (info.x <= problem.bounds[1])).all())
        if not info.accepted:
            assert info.fun == info.fun_start
        elif variant.startswith("lm"):
            assert info.fun < info.fun_start
        else:
            assert info.fun <= info.fun_start * (1 + noise)


def counted(fun):
    calls = {"system": 0, "value": 0}
    model = piazzi.residual_model(fun)

    def system(x):
        calls["system"] += 1
        return model(x)

    def value(x):
        calls["value"] += 1
        return 0.5 * fun(x).square().sum()

    return system, value, calls


def test_the_line_search_of_levenberg_marquardt_evaluates_values():
    """Every point of the projected search after the first is a value evaluation: an iteration evaluates the system
    at most twice (its first trial, and the point that a value-only trial made acceptable). MGH 14 (Wood) with
    Gay's bounds needs the search."""
    problem = get_problem("mgh.pb14", dtype=D, bounded=True)
    assert problem.bounds is not None
    system, value, calls = counted(problem.fun)
    infos = []
    x0 = problem.starts[0].clamp(*problem.bounds)
    res = piazzi.gauss_newton(system, x0, bounds=problem.bounds, value_fun=value, callback=infos.append, max_iter=1000)
    assert res.converged, res.message
    assert (res.n_system, res.n_fun) == (calls["system"], calls["value"])
    assert infos[-1].n_system == res.n_system and infos[-1].n_fun == res.n_fun
    previous = [(0, 1)] + [(i.n_fun, i.n_system) for i in infos[:-1]]
    steps = [(i.n_fun - f, i.n_system - s) for (f, s), i in zip(previous, infos, strict=True)]
    assert max(system_calls for _, system_calls in steps) <= 2
    assert max(value_calls for value_calls, _ in steps) > 1, "the run should have needed the line search"
    assert max(value_calls for value_calls, _ in steps) <= 20  # max_line_search_iter


def test_without_the_line_search_an_iteration_evaluates_one_trial():
    x0, bounds = rosenbrock_case(D)
    system, _, calls = counted(fun_rosenbrock)
    infos = []
    res = piazzi.gauss_newton(system, x0, bounds=bounds, max_line_search_iter=0, callback=infos.append)
    assert res.converged, res.message
    assert res.n_system == calls["system"] == len(infos) + 1 and res.n_fun == 0


def test_pinning_a_coordinate_whose_step_points_out_of_its_bound():
    """MGH 7 (the helical valley) with Gay's bounds, from 100 x0. A coordinate on a bound whose Levenberg-Marquardt
    step points out of the box is pinned and the step solved again, as in dogleg: without that the projection clipped
    it at every trial, and the run took 273 evaluations instead of 108."""
    problem = get_problem("mgh.pb7", dtype=D, bounded=True)
    assert problem.bounds is not None
    res = piazzi.least_squares(
        problem.fun, problem.starts[2].clamp(*problem.bounds), bounds=problem.bounds, max_iter=1000
    )
    assert res.converged, res.message
    assert problem.log_relative_error(res.fun.item()) >= 4.0
    assert res.n_system + res.n_fun < 150


def test_the_search_stops_at_the_first_bound_after_a_trial_that_a_bound_cut():
    """MGH 3 (Powell badly scaled) with Gay's bounds, from x0: after a trial that a bound cut, the search tries the
    step to the first bound along the Levenberg-Marquardt step, as in dogleg. Backtracking along the projected path
    alone took 146 evaluations instead of 85."""
    problem = get_problem("mgh.pb3", dtype=D, bounded=True)
    assert problem.bounds is not None
    x0 = problem.starts[0].clamp(*problem.bounds)
    res = piazzi.least_squares(problem.fun, x0, bounds=problem.bounds, max_iter=1000)
    assert res.converged, res.message
    assert problem.log_relative_error(res.fun.item()) >= 5.0
    assert res.n_system + res.n_fun < 120


@pytest.mark.parametrize("method", ["lm", "gn"])
def test_reaches_a_projected_gradient_of_zero_on_a_bound(method):
    """Ceres's GradientToleranceConvergenceUpdatesStep, from inside: r = 10 - exp(x), x >= 3, x0 = 5."""
    res = piazzi.least_squares(
        lambda x: 10.0 - torch.exp(x), torch.tensor([5.0], dtype=D), method=method, bounds=(3.0, math.inf)
    )
    assert res.converged, res.message
    assert res.x.item() == 3.0


@pytest.mark.parametrize("method", ["lm", "gn"])
def test_singular_minimiser_inside_the_bounds_ends_converged(method):
    # Levenberg-Marquardt ends on rejected steps (not converged) next to this minimiser, from almost any start, with
    # or without bounds and whatever the cap: the residual has no curvature that J^T J could see. The unit steps from 2
    # land on 0 exactly, where the projected gradient is zero, which is the end this test is about.
    options = {"max_step": 1.0} if method == "lm" else {}
    x0 = torch.tensor([2.0], dtype=D)
    res = piazzi.least_squares(lambda x: x**2 + 5.0, x0, method=method, bounds=(-1.0, 3.0), **options)
    assert res.converged, res.message
    assert abs(res.x.item()) < 1e-4


@pytest.mark.parametrize("method", ["gn"])
def test_indefinite_curvature_with_a_bound(method):
    """f = x^4 / 16 - x^2 / 2 per coordinate: negative curvature around 0, minima at +-2. The lower bound -1.5 cuts off
    the minimum at -2, so the second coordinate ends on it. Gauss-Newton falls back to the gradient there.
    Levenberg-Marquardt, whose damping starts from tau * max(diag H) < 0 here, does not get going, without bounds
    either."""

    def system(x):
        loss = (x**4 / 16 - x**2 / 2).sum()
        return loss, x**3 / 4 - x, torch.diag(0.75 * x**2 - 1.0)

    infos = []
    x0 = torch.tensor([0.1, -0.2], dtype=D)
    res = piazzi.gauss_newton(system, x0, method=method, bounds=(-1.5, 3.0), callback=infos.append, max_iter=300)
    assert all(info.fun <= info.fun_start for info in infos if info.accepted)
    assert res.converged, res.message
    assert res.x[0].item() == pytest.approx(2.0, abs=1e-4)
    assert res.x[1].item() == -1.5


def test_objective_scale_does_not_matter():
    x0, bounds = rosenbrock_case(D)
    runs = [piazzi.least_squares(lambda x, c=c: c * fun_rosenbrock(x), x0, bounds=bounds) for c in (1.0, 1e-5)]
    assert all(r.converged for r in runs)
    assert runs[0].n_iter == runs[1].n_iter
    assert runs[0].x == pytest.approx(runs[1].x, abs=1e-8)


@NEEDS_CG  # a matrix-free model and a sparse H solve with CG by default
@pytest.mark.parametrize("form", ["sparse", "matrix-free"])
@pytest.mark.parametrize("method", ["lm", "gn"])
def test_pinned_models_of_every_form_solve_as_the_dense_one(form, method):
    """The active coordinates are pinned in H, whatever its form: a sparse H stays sparse, and a matrix-free model is
    pinned through its products."""
    A = torch.tensor([[1.0, 0.2, 0.0], [0.2, 2.0, 0.3], [0.0, 0.3, 1.5], [1.0, 1.0, 1.0]], dtype=D)
    b = torch.tensor([3.0, -1.0, 2.0, 0.5], dtype=D)

    def dense(x):
        r = A @ x - b
        return 0.5 * r @ r, A.T @ r, A.T @ A

    def other(x):
        loss, g, H = dense(x)
        if form == "sparse":
            return loss, g, H.to_sparse()
        return piazzi.LocalQuadraticModel.from_operator(loss, g, lambda v: H @ v, diag=torch.diagonal(H))

    bounds = (torch.tensor([0.0, 0.0, -1.0], dtype=D), torch.tensor([1.0, 1.0, 1.0], dtype=D))
    x0 = torch.full((3,), 0.5, dtype=D)
    ref = piazzi.gauss_newton(dense, x0, method=method, bounds=bounds)
    res = piazzi.gauss_newton(other, x0, method=method, bounds=bounds)
    assert ref.converged and res.converged, (ref.message, res.message)
    assert torch.allclose(res.x, ref.x, atol=1e-8)
    assert bool(((ref.x == bounds[0]) | (ref.x == bounds[1])).any()), "a bound should be active at the solution"


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"bounds": (1.0, 2.0)}, "outside bounds"),
        ({"bounds": (-1.0, 1.0), "linear_solver": "qr"}, "bounds need a linear solver on the normal equations"),
        ({"bounds": (-1.0, 1.0), "manifold": piazzi.Subset(2, [0])}, "bounds do not combine with a manifold"),
        ({"bounds": (-1.0, 1.0), "max_line_search_iter": -1}, "max_line_search_iter must be"),
        ({"bounds": (-1.0, 1.0), "max_line_search_iter": True}, "max_line_search_iter must be"),
    ],
)
def test_refuses_what_bounds_cannot_do(options, message):
    with pytest.raises(ValueError, match=message):
        piazzi.least_squares(lambda x: x - 1.0, torch.zeros(2, dtype=D), **options)


@pytest.mark.parametrize("vectorised", [None, False, True])
def test_no_free_coordinate_left_after_a_blocked_step_ends_the_search(vectorised):
    """A negative curvature at a bound: the gradient points into the box and the Gauss-Newton step out of it, so the
    coordinate is pinned and neither step moves. The cap of the zero gradient step divided by zero."""

    def system(x):
        return -x.sum(-1), -torch.ones_like(x), -torch.ones(*x.shape, 1, dtype=x.dtype)

    x0, options = torch.zeros(1, dtype=torch.float64), {"method": "gn", "bounds": (0.0, 5.0)}
    if vectorised is None:
        res = piazzi.least_squares_system(system, x0, **options)
    else:
        res = piazzi.least_squares_system_batched(system, x0[None], vectorised=vectorised, **options).row(0)
    assert res.message == "line search failed" and not res.converged and res.x.item() == 0.0
