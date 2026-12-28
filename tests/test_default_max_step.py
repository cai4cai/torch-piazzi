"""The default ``max_step`` (#241): no cap, and for Gauss-Newton a cap that follows the size of ``x``.

It was 1 for every solver, in the units of ``x``: a run whose minimiser is 1e6 away used up its iterations.
"""

from __future__ import annotations

import itertools
import math

import pytest
import torch

import piazzi
from piazzi.benchmark import get_problem

D = torch.float64


def half_squares(fun):
    return lambda x: 0.5 * fun(x).square().sum()


def solve(method, fun, x0, **options):
    """``fun`` (residuals) with ``method``, with the default ``max_step`` unless ``options`` has one."""
    if method in ("lm", "gn"):
        return piazzi.least_squares(fun, x0, method=method, **options)
    return getattr(piazzi, method)(half_squares(fun), x0, **options)


# Each run used up its iterations with a cap of 1. The minimum of MGH 4 (Brown badly scaled) is at (1e6, 2e-6); no
# default of Gauss-Newton solves it, whose runs are MGH 13, 14 and 22 from 100 x0.
FAR = [(method, "mgh.pb4", start) for method in ("lm", "lbfgs", "bfgs", "hzcg") for start in range(3)]
FAR += [("gn", problem, 2) for problem in ("mgh.pb13", "mgh.pb14", "mgh.pb22")]


@pytest.mark.parametrize(("method", "problem", "start"), FAR)
def test_a_minimiser_far_from_the_start_is_reached(method, problem, start):
    p = get_problem(problem, dtype=D)
    seen = []
    res = solve(method, p.fun, p.starts[start], max_iter=300, callback=lambda info: seen.append(info.fun.item()))
    assert res.converged, res.message
    assert 2 * half_squares(p.fun)(res.x).item() < 1e-8  # the minimum of these four problems is 0
    # Hager-Zhang's approximate Wolfe conditions, the default search of hzcg, allow a rise of hz_epsilon.
    slack = 1 + (1e-6 if method == "hzcg" else 0.0)
    assert all(b <= a * slack for a, b in itertools.pairwise(seen))


def registration(scale, seed, dtype=D):
    """A rigid registration of 30 points spread over ``scale`` units, about 5 ``scale`` from the start."""
    g = torch.Generator().manual_seed(seed)
    P = scale * torch.randn(30, 3, generator=g, dtype=D)
    T = torch.eye(4, dtype=D)
    T[:3, :3] = piazzi.so3_exp(0.5 * torch.randn(3, generator=g, dtype=D))
    T[:3, 3] = 5 * scale * torch.randn(3, generator=g, dtype=D)
    return P.to(dtype), (P @ T[:3, :3].T + T[:3, 3]).to(dtype), T.to(dtype)


@pytest.mark.parametrize("dtype", [D, torch.float32])
@pytest.mark.parametrize("method", ["lm", "gn"])
def test_a_registration_in_millimetres_converges(method, dtype):
    # A translation of 500 to 1,000 mm took as many iterations with a cap of 1 mm, and at most 100 are made.
    for seed in range(3):
        P, Q, T = registration(100.0, seed, dtype)
        manifold = piazzi.SE3(pivot=P.mean(0))
        x0 = torch.eye(4, dtype=dtype)
        res = piazzi.least_squares(
            lambda x, P=P, Q=Q: P @ x[:3, :3].T + x[:3, 3] - Q, x0, method=method, manifold=manifold
        )
        assert res.converged, res.message
        torch.testing.assert_close(res.x, T, rtol=0, atol=2e-3 if dtype == torch.float32 else 1e-5)


def far_quadratic(x):
    """Residuals of a linear problem, which an uncapped Gauss-Newton step solves at once."""
    return x - torch.tensor([1000.0, 0.0], dtype=x.dtype)


def test_the_steps_of_gauss_newton_double_x_by_default():
    path = []
    x0 = torch.tensor([0.5, 0.0], dtype=D)
    res = piazzi.least_squares(far_quadratic, x0, method="gn", callback=lambda info: path.append(info.x[0].item()))
    assert res.converged, res.message
    # A step of 1 while abs(x) < 1, and of abs(x) from there on.
    assert path[:5] == pytest.approx([1.5, 3.0, 6.0, 12.0, 24.0])
    assert res.x[0].item() == pytest.approx(1000.0)


@pytest.mark.parametrize(("max_step", "steps"), [(1.0, [1.5, 2.5, 3.5]), (100.0, [100.5, 200.5, 300.5])])
def test_a_max_step_that_is_given_replaces_the_default(max_step, steps):
    for method in ("gn", "lm"):
        infos = []
        options = {"tau": 1e-12} if method == "lm" else {}  # as good as no damping
        options |= {"max_step": max_step, "max_iter": 3, "callback": infos.append}
        piazzi.least_squares(far_quadratic, torch.tensor([0.5, 0.0], dtype=D), method=method, **options)
        assert [info.x[0].item() for info in infos] == pytest.approx(steps)


@pytest.mark.parametrize("method", ["gn", "lm"])
def test_no_cap_takes_the_whole_step(method):
    options = {"max_step": math.inf} if method == "gn" else {"tau": 1e-12}
    x0 = torch.tensor([0.5, 0.0], dtype=D)
    path = []
    piazzi.least_squares(far_quadratic, x0, method=method, callback=lambda i: path.append(i.x[0].item()), **options)
    assert path[0] == pytest.approx(1000.0)


def test_the_cap_of_gauss_newton_is_measured_in_the_scaled_coordinates():
    # x_scale = 10: y = x / 10 starts at 4, so y moves by 4 and x by 40. The run is that of the problem in y.
    path, y_path = [], []
    x0 = torch.tensor([40.0, 0.0], dtype=D)
    options = {"method": "gn", "max_iter": 3}
    piazzi.least_squares(far_quadratic, x0, x_scale=10.0, callback=lambda i: path.append(i.x.clone()), **options)
    piazzi.least_squares(
        lambda y: far_quadratic(10 * y), x0 / 10, callback=lambda i: y_path.append(10 * i.x), **options
    )
    assert [x[0].item() for x in path] == pytest.approx([80.0, 160.0, 320.0])
    torch.testing.assert_close(torch.stack(path), torch.stack(y_path))


def test_the_cap_of_gauss_newton_on_a_manifold_follows_the_stored_point():
    P, _, _ = registration(1.0, 0)
    P = P - P.mean(0)
    Q = P + torch.tensor([1000.0, 0.0, 0.0], dtype=D)
    x0 = torch.eye(4, dtype=D)
    x0[0, 3] = 20.0
    path = []
    piazzi.least_squares(
        lambda x: P @ x[:3, :3].T + x[:3, 3] - Q,
        x0,
        method="gn",
        manifold=piazzi.SE3(),
        max_iter=3,
        callback=lambda i: path.append(i.x[0, 3].item()),
    )
    assert path == pytest.approx([40.0, 80.0, 160.0])


@pytest.mark.parametrize("x_scale", [None, 10.0, torch.tensor([[1.0, 2.0], [10.0, 1.0], [0.1, 5.0]], dtype=D)])
def test_each_problem_of_a_batch_has_its_own_cap(x_scale):
    x0 = torch.tensor([[0.5, 0.0], [40.0, 1.0], [-3.0, 700.0]], dtype=D)
    target = torch.tensor([[1000.0, 0.0], [1e5, 3.0], [2.0, -5e3]], dtype=D)
    weights = torch.tensor([1.0, 0.3], dtype=D)
    options = {"method": "gn", "x_scale": x_scale}
    res = piazzi.least_squares_batched(lambda x, b: weights * (x - b), x0, args=(target,), **options)
    assert res.converged.all(), res.message
    for i in range(3):
        if isinstance(x_scale, torch.Tensor):
            options["x_scale"] = x_scale[i]
        alone = piazzi.least_squares(lambda x, b=target[i]: weights * (x - b), x0[i], **options)
        assert (alone.n_iter, alone.message) == (int(res.n_iter[i]), res.message[i])
        torch.testing.assert_close(res.x[i], alone.x, rtol=1e-14, atol=1e-14)
    assert len(set(res.n_iter.tolist())) > 1


def plateau(x):
    # A well with its bottom at 3, and a plateau beyond 50 that is lower than the start at -1. The slope at the start
    # is 1e-3, so the Gauss-Newton step is 745 long: it lands on the plateau, and any line search accepts that.
    return 1.0 - torch.exp(-0.5 * (x - 3.0) ** 2) - 0.01 * torch.sigmoid(x - 50.0)


@pytest.mark.parametrize("x_scale", [None, "jac"])
def test_the_cap_keeps_gauss_newton_off_a_far_plateau(x_scale):
    x0 = torch.tensor([-1.0], dtype=D)
    assert abs(piazzi.least_squares(plateau, x0, method="gn", x_scale=x_scale).x.item() - 3.0) < 1e-3
    assert piazzi.least_squares(plateau, x0, method="gn", max_step=math.inf).x.item() > 50.0


def test_levenberg_marquardt_can_jump_to_a_far_plateau():
    # The documented price of no cap: the damping only shortens a step that does not reduce the loss.
    x0 = torch.tensor([-1.0], dtype=D)
    assert piazzi.least_squares(plateau, x0).x.item() > 50.0
    assert abs(piazzi.least_squares(plateau, x0, max_step=1.0).x.item() - 3.0) < 1e-3


@pytest.mark.parametrize("c", [1e-6, 1.0, 1e6, 1e9])
def test_the_cap_of_gauss_newton_with_jacobian_scaling_does_not_depend_on_the_units_of_the_residuals(c):
    ts = torch.linspace(0, 2, 10, dtype=D)
    path = []
    res = piazzi.least_squares(
        lambda x: c * (x[0] + x[1] * ts - torch.exp(-ts) - 5.0),
        torch.zeros(2, dtype=D),
        method="gn",
        x_scale="jac",
        callback=lambda info: path.append(info.x.clone()),
    )
    assert path[0].abs().max().item() == pytest.approx(1.0)  # the cap, in the units of x
    torch.testing.assert_close(res.x, torch.tensor([5.861628668875642, -0.414162867561033], dtype=D), rtol=1e-4, atol=0)
    assert res.n_iter <= 9  # step_tol, in the scaled variables, does depend on c


@pytest.mark.parametrize("batched", [False, True])
@pytest.mark.parametrize("x_scale", [0.01, 100.0, 1e6, [0.01, 0.01, 0.01, 1.0, 1.0, 1.0]])
def test_the_cap_of_gauss_newton_on_a_manifold_does_not_depend_on_x_scale(x_scale, batched):
    P, Q, _ = registration(1.0, 0)
    Q = Q + torch.tensor([50.0, -30.0, 70.0], dtype=D)
    options = {"method": "gn", "manifold": piazzi.SE3(), "step_tol": 0.0, "max_iter": 9}

    def fun(x):
        return P @ x[..., :3, :3].mT + x[..., None, :3, 3] - Q

    x0 = torch.eye(4, dtype=D)
    plain = piazzi.least_squares(fun, x0, **options)
    assert plain.fun < 1e-10
    if batched:
        res = piazzi.least_squares_batched(fun, x0.expand(2, 4, 4), x_scale=x_scale, **options)
        torch.testing.assert_close(res.x, plain.x.expand(2, 4, 4), rtol=0, atol=1e-4)
    else:
        res = piazzi.least_squares(fun, x0, x_scale=x_scale, **options)
        torch.testing.assert_close(res.x, plain.x, rtol=0, atol=1e-4)


@pytest.mark.parametrize("batched", [False, True])
@pytest.mark.parametrize("method", ["gn", "lm"])
def test_a_step_cut_to_a_cap_below_step_tol_does_not_count_as_converged(method, batched):
    # step_tol is 1e-5: every step is shorter, and the minimiser is 1000 away.
    solver, x0 = (
        (piazzi.least_squares_batched, torch.zeros(1, 1, dtype=D)) if batched else (piazzi.least_squares, [0.0])
    )
    x0 = torch.as_tensor(x0, dtype=D)
    res = solver(lambda x: x - 1000.0, x0, method=method, max_step=1e-6, max_iter=5)
    assert not bool(torch.as_tensor(res.converged).any()), res.message


def test_a_cap_below_step_tol_in_the_scaled_coordinates_does_not_end_the_run():
    P, Q, _ = registration(1.0, 0)
    Q = Q + torch.tensor([50.0, -30.0, 70.0], dtype=D)
    options = {"method": "gn", "manifold": piazzi.SE3(), "x_scale": 1e6}
    res = piazzi.least_squares(lambda x: P @ x[:3, :3].T + x[:3, 3] - Q, torch.eye(4, dtype=D), **options)
    assert res.converged and res.fun < 1e-3  # the first steps are 1e-6 long in x / x_scale


@pytest.mark.parametrize("run", ["single", "value_fun", "batched"])
@pytest.mark.parametrize("start", [-8.0, -14.0])
def test_a_step_that_overflows_the_dtype_of_x_is_not_accepted(start, run):
    # The undamped step is above 3.4e38, inf in float32, where the residual still has a finite, lower value.
    points = []
    if run == "batched":
        res = piazzi.least_squares_batched(plateau, torch.tensor([[start]]), vectorised=True)
    else:
        options = {"value_fun": lambda x: 0.5 * plateau(x).square().sum()} if run == "value_fun" else {}
        res = piazzi.least_squares(
            plateau, torch.tensor([start]), callback=lambda info: points.append(info.x.item()), **options
        )
    assert torch.isfinite(res.x).all() and torch.isfinite(res.recorded_best_x).all()
    assert all(math.isfinite(x) for x in points)


@pytest.mark.parametrize("method", ["lbfgs", "bfgs", "hzcg"])
def test_a_line_search_does_not_accept_an_infinite_point(method):
    # The first step, along the normalised gradient, overflows float32; the loss at infinity is 0, its lowest value.
    def fun(x):
        return (1e30 / (1.0 + torch.exp(1e-38 * x))).sum()

    x0 = torch.tensor([3.3e38])
    points = []
    res = getattr(piazzi, method)(fun, x0, callback=lambda info: points.append(info.x.item()), lr=1e38)
    assert math.isfinite(res.x.item()) and all(math.isfinite(x) for x in points)


SEARCHES = [(method, None) for method in ("lm", "gn")]
SEARCHES += [(m, search) for m in ("lbfgs", "bfgs", "hzcg") for search in ("armijo", "strong_wolfe", "hager_zhang")]
SEARCHES.remove(("hzcg", "armijo"))


@pytest.mark.parametrize("beyond", [math.nan, math.inf])
@pytest.mark.parametrize(("method", "line_search"), SEARCHES)
@pytest.mark.parametrize("dtype", [D, torch.float32])
def test_a_far_trial_that_is_not_finite_is_not_accepted(method, line_search, dtype, beyond):
    # The model's minimiser is at 2,000, beyond a wall at 1,500: without a cap the solvers jump there from 900.
    walls, points = [], []

    def fun(x):
        walls.append(x.item() > 1500)
        return torch.where(x > 1500, beyond, x - 2000)

    def callback(info):
        points.append((info.x.item(), info.fun.item()))

    options = {} if line_search is None else {"line_search": line_search}
    x0 = torch.tensor([900.0], dtype=dtype)
    res = solve(method, fun, x0, max_iter=500, callback=callback, **options)
    assert any(walls), "the run should have tried a point beyond the wall"
    assert points and all(x <= 1500 and math.isfinite(loss) for x, loss in points)
    assert res.x.item() <= 1500 and math.isfinite(res.fun.item())
    assert res.x.item() > 901  # it moved, by more than one step of the old cap
