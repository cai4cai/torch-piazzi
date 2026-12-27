"""Tests of bounded :func:`piazzi.lbfgs` (L-BFGS-B), including tests ported from SciPy's ``test_optimize.py``.

Ported (BSD-3-Clause; see ``problems.py`` for the licence): ``TestLBFGSBBounds`` (``test_l_bfgs_b_bounds``,
``test_minimize_l_bfgs_b_bounds``, ``test_minimize_l_bfgs_b_incorrect_bounds``, and the clipping of a start outside
the bounds from ``test_minimize_l_bfgs_b_bounds_FD``), ``test_minimize_with_scalar``, and ``test_all_bounds_equal`` /
``test_equal_bounds``. ``SciPy:`` in a docstring names the test. Bounded problems from Ceres are in
``test_ceres_bounds.py``.

Differences from SciPy: piazzi takes gradients from autograd, so the ``jac`` and finite-difference variants are
dropped; ``Bounds`` objects do not exist; bounds are a ``(lb, ub)`` pair with ``inf`` for none, not a list of
``(min, max)`` pairs with ``None``.
"""

import math

import pytest
import torch
from problems import rosen

import piazzi
from piazzi._bounds import projected_gradient_norm, step_to_bound
from piazzi._lbfgsb import _cauchy_point, _compact, bounded_direction
from piazzi.benchmark import get_problem

INF = math.inf
LINE_SEARCHES = ["armijo", "strong_wolfe", "hager_zhang"]


def t(*values):
    return torch.tensor(values, dtype=torch.float64)


def power2(x):
    """SciPy's TestLBFGSBBounds.fun with p = 2."""
    return 0.5 * (x[0] ** 2 + x[1] ** 2)


# Ported from SciPy.


@pytest.mark.parametrize("line_search", LINE_SEARCHES)
def test_l_bfgs_b_bounds(line_search):
    """SciPy: TestLBFGSBBounds.test_l_bfgs_b_bounds / test_minimize_l_bfgs_b_bounds. The start (0, -1) is
    outside the bound x[0] >= 1, and is clipped onto it (test_minimize_l_bfgs_b_bounds_FD)."""
    res = piazzi.minimize(
        power2, t(0.0, -1.0), bounds=(t(1.0, -INF), t(INF, INF)), options={"line_search": line_search}
    )
    assert res.converged, res.message
    assert torch.allclose(res.x, t(1.0, 0.0), atol=1e-6)


@pytest.mark.parametrize("lb_ub", [([10.0, 1.0], [1.0, 10.0]), ([1.0, 10.0], [10.0, 1.0]), ([10.0, 10.0], [1.0, 1.0])])
def test_minimize_l_bfgs_b_incorrect_bounds(lb_ub):
    """SciPy: TestLBFGSBBounds.test_minimize_l_bfgs_b_incorrect_bounds (the pairs (10, 1), (1, 10), (10, 1))."""
    lb, ub = (torch.tensor(v, dtype=torch.float64) for v in lb_ub)
    with pytest.raises(ValueError, match="bound"):
        piazzi.minimize(power2, t(0.0, -1.0), bounds=(lb, ub))


def test_minimize_with_scalar():
    """SciPy: test_minimize_with_scalar (a single parameter, bounds -100 and 100)."""
    res = piazzi.minimize(lambda x: (x**2).sum(), t(17.0), bounds=(-100.0, 100.0))
    assert res.converged, res.message
    assert torch.allclose(res.x, t(0.0), atol=1e-5)


def test_all_bounds_equal():
    """SciPy: test_all_bounds_equal: every variable fixed by its bounds, one evaluation."""

    def f(x):
        return torch.linalg.vector_norm(x) + 1.0

    res = piazzi.minimize(f, t(1.0, 3.0), bounds=(t(1.0, 2.0), t(1.0, 2.0)))
    assert res.converged and torch.equal(res.x, t(1.0, 2.0))
    assert res.fun.item() == pytest.approx(f(t(1.0, 2.0)).item())
    assert res.n_fun_grad == 1 and res.n_iter == 0


def test_equal_bounds_for_some_variables():
    """SciPy: test_equal_bounds. The fixed variable keeps its value; the others are optimised."""
    res = piazzi.minimize(
        lambda x: ((x - t(3.0, 4.0, -2.0)) ** 2).sum(), t(0.0, 0.0, 0.0), bounds=(t(-INF, 1.0, -INF), t(INF, 1.0, INF))
    )
    assert res.converged, res.message
    assert torch.allclose(res.x, t(3.0, 1.0, -2.0), atol=1e-6)


# The algorithm.


def explicit_bfgs(S, Y, theta):
    """The BFGS matrix built from ``theta * I`` by the explicit updates with the pairs, oldest first."""
    n = S[0].numel()
    B = theta * torch.eye(n, dtype=torch.float64)
    for s, y in zip(S, Y, strict=True):
        Bs = B @ s
        B = B - torch.outer(Bs, Bs) / torch.dot(s, Bs) + torch.outer(y, y) / torch.dot(y, s)
    return B


def memory(n=6, k=3, seed=0):
    g = torch.Generator().manual_seed(seed)
    A = torch.randn(n, n, generator=g, dtype=torch.float64)
    H = A @ A.T + n * torch.eye(n, dtype=torch.float64)  # a positive definite Hessian, so that s^T y > 0
    S = [torch.randn(n, generator=g, dtype=torch.float64) for _ in range(k)]
    return S, [H @ s for s in S], H


def test_compact_representation_is_the_bfgs_matrix():
    """B = theta I - W M W^T is the matrix of the explicit BFGS updates (Byrd et al. 1995, eq. 3.5)."""
    S, Y, _ = memory()
    theta = torch.dot(Y[-1], Y[-1]).item() / torch.dot(S[-1], Y[-1]).item()
    W, M = _compact(S, Y, theta)
    B = theta * torch.eye(6, dtype=torch.float64) - W @ M @ W.T
    assert torch.allclose(B, explicit_bfgs(S, Y, theta), atol=1e-9)


def model_value(B, g, d):
    return (g @ d + 0.5 * d @ B @ d).item()


@pytest.mark.parametrize("seed", range(5))
def test_cauchy_point_minimises_the_model_along_the_projected_path(seed):
    S, Y, _ = memory(seed=seed)
    g_gen = torch.Generator().manual_seed(100 + seed)
    x = torch.rand(6, generator=g_gen, dtype=torch.float64)
    g = torch.randn(6, generator=g_gen, dtype=torch.float64)
    lb, ub = (
        x - 0.05 - 0.2 * torch.rand(6, generator=g_gen, dtype=torch.float64),
        x + 0.05 + 0.2 * torch.rand(6, generator=g_gen, dtype=torch.float64),
    )
    theta = torch.dot(Y[-1], Y[-1]).item() / torch.dot(S[-1], Y[-1]).item()
    W, M = _compact(S, Y, theta)
    B = explicit_bfgs(S, Y, theta)
    xc, _ = _cauchy_point(x, g, lb, ub, theta, W, M)
    assert ((xc >= lb - 1e-12) & (xc <= ub + 1e-12)).all()
    # Brute force: the projected path P(x - t g), on a fine grid of t.
    ts = torch.logspace(-6, 2, 20000, dtype=torch.float64)
    best = min(model_value(B, g, torch.minimum(torch.maximum(x - t_ * g, lb), ub) - x) for t_ in ts)
    assert model_value(B, g, xc - x) <= best + 1e-7 * max(1.0, abs(best))


def test_direction_is_feasible_descent_and_beats_the_cauchy_point():
    S, Y, _ = memory(seed=3)
    g_gen = torch.Generator().manual_seed(7)
    x = torch.rand(6, generator=g_gen, dtype=torch.float64)
    g = torch.randn(6, generator=g_gen, dtype=torch.float64)
    lb, ub = x - 0.1, x + 0.3
    theta = torch.dot(Y[-1], Y[-1]).item() / torch.dot(S[-1], Y[-1]).item()
    W, M = _compact(S, Y, theta)
    B = explicit_bfgs(S, Y, theta)
    d = bounded_direction(x, g, lb, ub, S, Y)
    xc, _ = _cauchy_point(x, g, lb, ub, theta, W, M)
    assert ((x + d >= lb - 1e-12) & (x + d <= ub + 1e-12)).all()
    assert torch.dot(g, d) < 0
    assert (
        model_value(B, g, d) <= model_value(B, g, xc - x) + 1e-12
    )  # the subspace step never loses to the Cauchy point


def test_direction_never_points_out_of_a_bound_that_x_is_on():
    """The Cauchy point moves x[0] off its bound and the subspace step brings it back, which rounded to an ulp outside
    the box in 16 of these 200 cases: d[0] was about -1e-17, and the largest feasible step along d was 0. Which cases
    round outwards depends on the platform, so there are many."""
    gen = torch.Generator().manual_seed(0)
    x, lb, ub = t(0.0, 0.1, 0.2), t(0.0, -1.0, -1.0), t(1.0, 1.0, 1.0)
    for _ in range(200):
        j = 1 + 0.01 * torch.rand(3, 3, generator=gen, dtype=torch.float64)
        s, y, g = t(-0.8, 0.2, -0.1) * j[0], t(-1.28, 0.342, -0.541) * j[1], t(-0.1, 0.7, -0.8) * j[2]
        d = bounded_direction(x, g, lb, ub, [s], [y])
        assert d[0] >= 0, d
        assert step_to_bound(x, d, lb, ub)[0] >= 1 - 1e-15


@pytest.mark.parametrize("dtype", [torch.float64, torch.float32])
def test_a_direction_that_rounds_out_of_the_box_does_not_stop_the_search(dtype):
    """MGH 16 with Gay's bounds and no max_step: a direction that pointed out of the box by an ulp capped the step at
    0, and the Hager-Zhang search divided by it (ZeroDivisionError). The paper's second start only does so with some
    versions of PyTorch, but about a quarter of the starts near it do with any (7 to 12 of the 40 here, by the
    version and the dtype)."""
    problem = get_problem("mgh.pb16", bounded=True)
    lb, ub = (b.to(dtype) for b in problem.bounds)
    for seed in range(40):
        gen = torch.Generator().manual_seed(seed)
        x0 = (problem.starts[1] * (1 + (seed > 0) * 0.01 * torch.rand(4, generator=gen, dtype=torch.float64))).to(dtype)
        res = piazzi.lbfgs(
            lambda x: 0.5 * problem.fun(x.double()).square().sum().to(dtype),
            x0,
            bounds=(lb, ub),
            line_search="hager_zhang",
            max_step=INF,
            max_iter=100,
        )
        assert ((res.x >= lb) & (res.x <= ub)).all()
        assert res.fun.item() < 44431, (seed, res.message)


def test_projected_gradient_norm():
    x, lb, ub = t(0.0, 1.0, 0.5), t(0.0, 0.0, 0.0), t(1.0, 1.0, 1.0)
    # x[0] at its lower bound with the gradient pushing down: no feasible descent; x[1] at the upper bound with the
    # gradient pushing up: none either; x[2] is free.
    assert projected_gradient_norm(x, t(2.0, -3.0, 0.25), lb, ub) == pytest.approx(0.25)
    # The measure is |P(x - g) - x|: a gradient is cut at the distance to the bound it points at.
    assert projected_gradient_norm(x, t(-2.0, 3.0, 0.0), lb, ub) == pytest.approx(1.0)


# Behaviour of the solver.


@pytest.mark.parametrize("line_search", LINE_SEARCHES)
def test_iterates_stay_inside_the_box_and_the_counts_add_up(line_search):
    lb, ub = t(-INF, 1.5), t(0.5, INF)
    seen = []
    res = piazzi.lbfgs(
        rosen,
        t(-1.2, 2.0),
        bounds=(lb, ub),
        line_search=line_search,
        callback=lambda info: seen.append(info.x.clone()) or None,
        max_iter=500,
    )
    assert res.converged, res.message
    assert all(((v >= lb) & (v <= ub)).all() for v in seen)
    assert res.n_fun_grad >= res.n_iter


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64], ids=["float32", "float64"])
def test_bounded_armijo_clips_the_trial_without_shortening_the_other_coordinate(dtype):
    x0 = torch.zeros(2, dtype=dtype)
    target = x0.new_tensor([3.0, 1.0])
    trials, seen = [], []

    def fun(x):
        trials.append(x.detach().clone())
        return 0.5 * (x - target).square().sum()

    res = piazzi.lbfgs(
        fun,
        x0,
        bounds=(None, x0.new_tensor([2.0, INF])),
        line_search="armijo",
        lr=1.5,
        max_step=INF,
        max_iter=2,
        callback=seen.append,
    )
    # On the second trial, the first coordinate reaches its bound while the other can take the full step.
    expected = x0.new_tensor([[0.0, 0.0], [0.75, 0.375], [2.0, 1.3125]])
    torch.testing.assert_close(torch.stack(trials), expected)
    assert torch.equal(torch.stack([info.x for info in seen]), torch.stack(trials[1:]))
    assert [(info.accepted, info.n_fun_grad, info.n_fun) for info in seen] == [(True, 2, 0), (True, 3, 0)]
    assert torch.equal(res.x, trials[-1])
    assert res.message == "max_iter reached"


def test_solution_on_a_bound_is_reached_exactly():
    res = piazzi.lbfgs(lambda x: ((x - 5.0) ** 2).sum(), t(0.5, 0.5), bounds=(0.0, 1.0))
    assert torch.equal(res.x, t(1.0, 1.0)) and res.converged


def test_starting_at_a_constrained_minimiser_stops_at_once():
    res = piazzi.lbfgs(lambda x: ((x - 5.0) ** 2).sum(), t(1.0), bounds=(0.0, 1.0))
    assert res.converged and res.message == "gradient is zero" and res.n_iter == 0 and res.n_fun_grad == 1


def test_gtol_is_judged_on_the_projected_gradient():
    """The raw gradient at the solution on the bound is large, the projected one is zero: gtol must see the latter."""
    res = piazzi.lbfgs(lambda x: ((x - 5.0) ** 2).sum(), t(0.9), bounds=(0.0, 1.0), gtol=1e-6, step_tol=0.0)
    assert res.converged and res.message in ("gradient is zero", "gradient below gtol")
    assert res.x.item() == 1.0


@pytest.mark.parametrize("line_search", LINE_SEARCHES)
def test_matches_scipy_on_bounded_rosenbrock(line_search):
    scipy_optimize = pytest.importorskip("scipy.optimize")  # piazzi.scipy raises a plain ImportError without SciPy
    import piazzi.scipy as pzs

    bounds = (t(-2.0, 1.5), t(0.5, 3.0))
    ours = piazzi.lbfgs(rosen, t(-1.2, 1.0), bounds=bounds, line_search=line_search, max_iter=500, step_tol=1e-10)
    scipy_bounds = scipy_optimize.Bounds(*bounds)  # a (lb, ub) pair is not SciPy's format
    theirs = pzs.minimize(rosen, t(-1.2, 1.0), method="L-BFGS-B", bounds=scipy_bounds)
    assert ours.converged, ours.message
    assert torch.allclose(ours.x, theirs.x, atol=1e-5)


def test_float32():
    def f(x):
        return ((x - torch.tensor([5.0, -3.0])) ** 2).sum()

    res = piazzi.lbfgs(f, torch.tensor([0.5, 0.5]), bounds=(torch.tensor([0.0, 0.0]), torch.tensor([1.0, 2.0])))
    assert res.converged, res.message
    assert res.x.dtype == torch.float32 and torch.equal(res.x, torch.tensor([1.0, 0.0]))


def test_bounds_are_rejected_where_they_cannot_work():
    x0 = t(0.5, 0.5)
    with pytest.raises(ValueError, match="manifold"):  # a curved one: plain vectors (Euclidean) are fine
        piazzi.lbfgs(lambda R: R.sum(), torch.eye(3, dtype=torch.float64), bounds=(-1.0, 1.0), manifold=piazzi.SO3())
    with pytest.raises(ValueError, match="lbfgs"):
        piazzi.minimize(power2, x0, method=torch.optim.LBFGS, bounds=(0.0, 1.0))
    with pytest.raises(ValueError, match="shape"):
        piazzi.lbfgs(power2, x0, bounds=(t(0.0), t(1.0, 2.0)))
    with pytest.raises(ValueError, match="pair"):
        piazzi.lbfgs(power2, x0, bounds=(0.0, 1.0, 2.0))


def test_bounds_in_the_formats_of_the_scipy_wrappers():
    """An (n, 2) tensor of (min, max) rows, and an object with lb and ub attributes (scipy.optimize.Bounds)."""
    lb, ub = t(1.0, -INF), t(INF, INF)

    class Box:  # what scipy.optimize.Bounds looks like to piazzi, which does not import SciPy
        pass

    box = Box()
    box.lb, box.ub = lb, ub
    rows = torch.stack([lb, ub], dim=1)
    for bounds in ((lb, ub), rows, box):
        res = piazzi.minimize(power2, t(0.0, -1.0), bounds=bounds)
        assert res.converged and torch.allclose(res.x, t(1.0, 0.0), atol=1e-6)
    with pytest.raises(ValueError, match="shape"):
        piazzi.minimize(power2, t(0.0, -1.0), bounds=torch.zeros(3, 2, dtype=torch.float64))


def test_a_gradient_of_rounding_size_at_the_minimiser_ends_the_run():
    """With one variable fixed by equal bounds the free ones end at 2.9999999999999996, where the gradient is 1e-15, not
    0: the steepest-descent steps no longer change x. This used to run to max_iter, accepting a zero step each time."""
    res = piazzi.lbfgs(
        lambda x: ((x - t(3.0, 4.0, -2.0)) ** 2).sum(), t(0.0, 0.0, 0.0), bounds=(t(-INF, 1.0, -INF), t(INF, 1.0, INF))
    )
    assert res.converged and res.n_iter < 20, (res.message, res.n_iter)


@pytest.mark.parametrize("bounds", [[(0.0, 1.0), (0.0, 1.0)], ([0.0, 0.0], [1.0, 1.0]), ((0.0, 1.0), (0.0, 1.0))])
def test_bounds_as_lists_are_refused_not_misread(bounds):
    """A SciPy-style [(min, max), ...] is indistinguishable from a (lb, ub) pair of lists when n = 2, and was read as
    lb = (0, 1), ub = (0, 1), pinning both variables: x came back as (0, 1), converged."""
    with pytest.raises(ValueError, match="ambiguous"):
        piazzi.minimize(lambda x: ((x - t(5.0, -5.0)) ** 2).sum(), t(0.5, 0.5), bounds=bounds)


def test_none_means_no_bound_and_tensors_are_unambiguous_for_two_variables():
    f = lambda x: ((x - t(5.0, -5.0)) ** 2).sum()  # noqa: E731
    res = piazzi.minimize(f, t(0.5, 0.5), bounds=(t(0.0, 0.0), t(1.0, 1.0)))
    assert torch.allclose(res.x, t(1.0, 0.0))
    res = piazzi.minimize(f, t(0.5, 0.5), bounds=(None, 1.0))  # None: no lower bound
    assert torch.allclose(res.x, t(1.0, -5.0), atol=1e-6)


def test_an_accepted_step_that_leaves_x_unchanged_ends_an_unbounded_run():
    """f = 1e-20 x^2 at x = 1e-10: the gradient (2e-30) is not zero, but the step is far below the spacing of x
    (1e-26), so the Armijo search accepts a zero move, which every later iteration would repeat. The normalised first
    step (#133) now moves x, and the run ends at the minimiser in two iterations."""
    res = piazzi.lbfgs(lambda x: (1e-20 * x**2).sum(), t(1e-10), max_iter=100)
    assert res.converged, (res.message, res.n_iter)
    assert res.n_iter < 5 and res.x.abs().item() < 1e-30


def test_a_step_that_rounds_away_even_when_normalised_ends_an_unbounded_run():
    """One ulp from the minimiser, even the normalised step predicts less than the noise of the offset.
    Armijo accepts a zero move, which every later iteration would repeat."""
    res = piazzi.lbfgs(lambda x: 1 + 0.1 * ((x - 1) ** 2).sum(), t(1 + torch.finfo(torch.float64).eps))
    assert res.converged and res.message == "predicted decrease below rounding noise", (res.message, res.n_iter)
    assert res.n_iter == 1
