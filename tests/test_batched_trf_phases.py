"""The vectorised phases of batched Trust Region Reflective, against the problems' generators.

As ``tests/test_batched_phases.py`` for the other least-squares methods, with one difference: ``trf`` works in the
eigenbasis of its scaled curvature, whose products (``V v``) and dot products a single run takes from kernels that no
batched operator reproduces to the last bit. Each problem must then end as its generator does, with its message, its
iterations and its evaluations, at the same point up to rounding. The fits here end by steps or tolerances that leave
room for that rounding.
"""

import collections

import pytest
import torch
from test_batched_least_squares import (
    exponential,
    exponential_batch,
    exponential_jac,
    exponential_system,
    exponential_value,
)

import piazzi
import piazzi._batched as batched
from piazzi._bounds import make_strictly_feasible

D = torch.float64
OPTIONS = [
    {},
    {"damping": "marquardt"},
    {"first_trial": "system"},
    {"first_trial": "value"},
    {"initial_radius": 0.01},
    {"initial_radius": 100.0},
    {"xtol": 1e-6, "step_tol": 0.0},
    {"ftol": 1e-6},
    {"gtol": 1e-4},
    {"max_iter": 3},
]


def end(row):
    return row.message, row.converged, row.n_iter, row.n_system, row.n_fun, row.n_fun_grad


def same_ends(a, b):
    assert [end(a.row(i)) for i in range(len(a))] == [end(b.row(i)) for i in range(len(b))]
    rounding = 200 * torch.finfo(a.x.dtype).eps
    for field in ("x", "fun", "recorded_best_x", "recorded_best_fun"):
        one, other = getattr(a, field), getattr(b, field)
        torch.testing.assert_close(one, other, rtol=rounding, atol=rounding, equal_nan=True)


def both(system, x0, **options):
    a, b = (
        piazzi.least_squares_system_batched(system, x0, method="trf", vectorised=v, **options) for v in (False, True)
    )
    same_ends(a, b)
    return b


def box(x0):
    """Bounds of each problem's own around ``x0``, some active at the minimiser, and one with an infinite end."""
    lb, ub = torch.zeros_like(x0), torch.full_like(x0, 10.0)
    ub[::3, 1] = 1.05
    lb[1::3, 0] = 0.999
    ub[1::4] = 1.4
    lb[2::5, 0] = -torch.inf
    return lb, ub


def far(x0):
    return x0 * torch.tensor([3.0, 0.1], dtype=x0.dtype)


@pytest.mark.parametrize("bounded", [False, True], ids=["free", "bounded"])
@pytest.mark.parametrize("dtype", [torch.float64, torch.float32])
@pytest.mark.parametrize("options", OPTIONS, ids=str)
def test_each_problem_ends_as_its_generator(options, dtype, bounded):
    for noise, value_fun in ((0.01, None), (0.01, exponential_value), (0.3, exponential_value)):
        x0, args = exponential_batch(64, dtype=dtype, noise=noise)
        bounds = None
        if bounded:
            bounds = box(x0)
            x0 = torch.minimum(torch.maximum(far(x0), bounds[0]), bounds[1])
        res = both(exponential_system, x0, args=args, value_fun=value_fun, bounds=bounds, **options)
        if bounds is not None:
            assert ((res.x > bounds[0]) & (res.x < bounds[1])).all()
        if options.get("max_iter") is None and "xtol" not in options:  # xtol=1e-6 is at the resolution of float32
            assert res.converged.all()


def test_the_steps_that_leave_the_box_are_covered(monkeypatch):
    """The bounded fits of these tests take all three candidates in the phases (whose runs alone are counted): the cut
    step, the reflected and the Cauchy step."""
    import piazzi._trf as trf

    taken, original = collections.Counter(), trf._best

    def best(*values):
        out = original(*values)
        taken[out[0]] += 1
        return out

    for noise in (0.01, 0.3):
        x0, args = exponential_batch(64, noise=noise)
        lb, ub = box(x0)
        for start in (x0, far(x0)):
            options = {"args": args, "bounds": (lb, ub), "initial_radius": 10.0}
            both(exponential_system, start.clamp(lb, ub), **options)
            with monkeypatch.context() as patch:
                patch.setattr(trf, "_best", best)
                piazzi.least_squares_system_batched(
                    exponential_system, start.clamp(lb, ub), method="trf", vectorised=True, **options
                )
    assert set(taken) == {0, 1, 2}


@pytest.mark.parametrize("bounds", [(0.0, 1.3), (torch.tensor([0.0, 0.5], dtype=D), 5.0), (-torch.inf, 1.2)], ids=str)
def test_bounds_shared_by_the_problems(bounds):
    x0, args = exponential_batch(32)
    res = both(exponential_system, x0, args=args, bounds=bounds)
    assert res.converged.all()


def test_the_bounds_of_every_problem_are_checked():
    """The checks of a single run, for each problem, not just the first: phases and generators refuse alike."""
    x0, args = exponential_batch(20)
    lb, ub = torch.zeros_like(x0), torch.full_like(x0, 5.0)
    outside, empty = lb.clone(), lb.clone()
    outside[7, 1], empty[7, 1] = 1.5, 5.0
    for lower, match in ((outside, "x0 is infeasible"), (empty, "strictly less")):
        for vectorised in (False, True):
            with pytest.raises(ValueError, match=match):
                piazzi.least_squares_batched(
                    exponential, x0, args=args, method="trf", bounds=(lower, ub), vectorised=vectorised
                )


def test_strictly_feasible_rows_are_those_of_each_point():
    """The batched move inside the bounds, next to and one ulp from each other, is each point's own."""
    gen = torch.Generator().manual_seed(0)
    lb = torch.randn(200, 3, generator=gen, dtype=D)
    ub = lb + torch.rand(200, 3, generator=gen, dtype=D)
    ub[:20] = torch.nextafter(lb[:20], ub[:20])
    lb[50:80, 0], ub[70:100, 1] = -torch.inf, torch.inf
    x = lb + (ub - lb) * (1.4 * torch.rand(200, 3, generator=gen, dtype=D) - 0.2)
    x[::2] = torch.where(torch.isfinite(lb[::2]), lb[::2], x[::2])
    x = torch.nan_to_num(x, nan=0.5, posinf=0.5, neginf=0.5)
    for rstep in (0.0, 1e-10):
        rows = make_strictly_feasible(x, lb, ub, rstep)
        assert torch.equal(
            rows, torch.stack([make_strictly_feasible(*row, rstep) for row in zip(x, lb, ub, strict=True)])
        )
        assert ((rows >= lb) & (rows <= ub)).all()
        assert ((rows > lb) & (rows < ub))[20:].all()


@pytest.mark.parametrize("dtype", [torch.float64, torch.float32])
def test_the_phases_make_the_evaluations_that_they_count(dtype):
    """Each problem's evaluations, logged by its row, are those that it counts, which are its generator's."""
    x0, (t, y) = exponential_batch(64, dtype=dtype, noise=0.3)
    bounds = box(x0)
    log = collections.Counter()

    def system(x, t, y, ids):
        log.update(("system", i) for i in ids.tolist())
        return exponential_system(x, t, y)

    def value_fun(x, t, y, ids):
        log.update(("value", i) for i in ids.tolist())
        return exponential_value(x, t, y)

    args = (t, y, torch.arange(64))
    x0 = far(x0).clamp(*bounds)
    res = piazzi.least_squares_system_batched(
        system, x0, args=args, value_fun=value_fun, method="trf", bounds=bounds, first_trial="value", vectorised=True
    )
    assert [log["system", i] for i in range(64)] == res.n_system.tolist()
    assert [log["value", i] for i in range(64)] == res.n_fun.tolist()
    same = both(exponential_system, x0, args=(t, y), value_fun=exponential_value, bounds=bounds, first_trial="value")
    assert torch.equal(same.n_fun, res.n_fun) and torch.equal(same.n_system, res.n_system)
    assert (res.n_fun > 0).all()


@pytest.mark.parametrize("loss", ["soft_l1", "cauchy"])
@pytest.mark.parametrize("bounds", [None, (0.0, 1.5)], ids=["free", "bounded"])
def test_robust_losses(loss, bounds):
    x0, args = exponential_batch(32, noise=0.05)
    options = {"args": args, "jac": exponential_jac, "loss": loss, "f_scale": 0.05, "bounds": bounds, "method": "trf"}
    a = piazzi.least_squares_batched(exponential, x0, vectorised=False, **options)
    b = piazzi.least_squares_batched(exponential, x0, vectorised=True, **options)
    same_ends(a, b)
    assert b.converged.all()


def registrations(dtype, B=24):
    gen = torch.Generator().manual_seed(1)
    points = torch.randn(B, 10, 3, generator=gen, dtype=D)
    eye = torch.eye(4, dtype=D).expand(B, 4, 4)
    T = piazzi.SE3().plus(eye.reshape(B, 16), 1.5 * torch.randn(B, 6, generator=gen, dtype=D)).reshape(B, 4, 4)
    moved = points @ T[:, :3, :3].mT + T[:, None, :3, 3] + 0.01 * torch.randn(B, 10, 3, generator=gen, dtype=D)

    def residuals(x, points, moved):
        pose = x.reshape(-1, 4, 4)
        return (points @ pose[:, :3, :3].mT + pose[:, None, :3, 3] - moved).reshape(len(x), -1)

    return residuals, eye.to(dtype).clone(), (points.to(dtype), moved.to(dtype)), T.to(dtype)


@pytest.mark.parametrize("dtype", [torch.float64, torch.float32])
@pytest.mark.parametrize("options", [{}, {"damping": "marquardt"}, {"initial_radius": 50.0}], ids=str)
def test_registrations_on_se3(options, dtype):
    """A manifold: the region is around the origin of each point's tangent space. In float32 these fits end within the
    rounding of the loss, on one convergence message or another."""
    residuals, x0, args, T = registrations(dtype)
    options = {"manifold": piazzi.SE3(), "args": args, "method": "trf", "step_tol": 1e-4, **options}
    a = piazzi.least_squares_batched(residuals, x0, vectorised=False, **options)
    b = piazzi.least_squares_batched(residuals, x0, vectorised=True, **options)
    assert a.converged.all() and b.converged.all()
    if dtype == D:
        assert a.message == b.message and torch.equal(a.n_system, b.n_system)
    tol = 1e-8 if dtype == D else 1e-4
    torch.testing.assert_close(b.x, a.x, atol=tol, rtol=0)
    torch.testing.assert_close(b.x, T, atol=0.05, rtol=0)


def test_a_value_only_trial_on_a_manifold_is_checked_by_the_system():
    """On a manifold a trial accepted on value_fun's loss is accepted only if the system's does not rise: with a
    value_fun that is always lower, the system rejects some, and the radius follows the system's loss."""

    def system(x, target):
        r = x - target + 0.5 * torch.sin(4 * x)
        J = torch.diag_embed(1 + 2 * torch.cos(4 * x))
        return 0.5 * r.square().sum(-1), (J @ r[..., None])[..., 0], J @ J

    def value_fun(x, target):
        return system(x, target)[0] - 0.5

    gen = torch.Generator().manual_seed(0)
    x0, target = (4 * torch.randn(32, 2, generator=gen, dtype=D) for _ in range(2))
    options = {"manifold": piazzi.Euclidean(), "args": (target,), "value_fun": value_fun, "first_trial": "value"}
    res = both(system, x0, max_iter=60, **options)
    # Every trial is value-only here, so each system after the first is at a trial that value_fun's loss accepted: those
    # beyond the accepted iterations (which the callback of a run in the generators counts) are the system's rejections.
    accepted = torch.zeros(32, dtype=torch.long)

    def callback(info):
        accepted[info.problem] += info.accepted

    piazzi.least_squares_system_batched(system, x0, method="trf", max_iter=60, callback=callback, **options)
    assert (res.n_system - 1 >= accepted).all() and (res.n_system - 1 > accepted).any()
    assert (res.n_fun > 0).all()


def test_singular_curvatures():
    """Problems whose curvature has no full rank have no Gauss-Newton step: each step is on the region's boundary, and
    the run ends as its radius collapses or at a zero gradient, next to problems of full rank."""
    A = torch.tensor([[[1.0, 1.0], [1.0, 1.0]], [[1.0, 0.0], [0.0, 2.0]], [[0.0, 0.0], [0.0, 1.0]]], dtype=D)
    A = A.repeat(8, 1, 1)
    gen = torch.Generator().manual_seed(2)
    y, x0 = torch.randn(24, 2, generator=gen, dtype=D), torch.randn(24, 2, generator=gen, dtype=D)

    def system(x, A, y):
        r = (A @ x[..., None])[..., 0] - y
        return 0.5 * r.square().sum(-1), (A.mT @ r[..., None])[..., 0], A.mT @ A

    for bounds in (None, (-6.0, 6.0)):
        a, b = (
            piazzi.least_squares_system_batched(
                system, x0, args=(A, y), method="trf", vectorised=v, bounds=bounds, ftol=1e-10
            )
            for v in (False, True)
        )
        assert a.message == b.message and b.converged.all()
        torch.testing.assert_close(a.fun, b.fun, rtol=1e-9, atol=1e-12)


def test_a_root_finding_that_underflows_takes_the_steepest_descent_step():
    """A gradient near 1e-163 (MGH Box three-dimensional at its end): More's root finding underflows, and the step is
    the steepest descent to the region's boundary, next to a problem whose root finding does not."""
    lam = torch.tensor([1e-3, 0.0655, 1.2329], dtype=D)
    tiny = torch.tensor([-1.5530e-163, 1.5530e-163, -6.8707e-163], dtype=D)
    g = torch.stack([tiny, torch.ones(3, dtype=D)])

    points = []

    def system(x, g):
        points.append(x.clone())
        return (g * x).sum(-1) + 0.5 * (lam * x.square()).sum(-1), g + lam * x, torch.diag(lam).expand(len(x), 3, 3)

    both(system, torch.zeros(2, 3, dtype=D), args=(g,), initial_radius=1.5559e-161, max_iter=2)
    points.clear()
    piazzi.least_squares_system_batched(
        system, torch.zeros(2, 3, dtype=D), args=(g,), method="trf", initial_radius=1.5559e-161, vectorised=True
    )
    trial = points[1][0]
    assert torch.isfinite(trial).all() and (trial.sign() == -tiny.sign()).all()


def test_stops_and_failures():
    """A non-finite start or model, a region that shrinks to nothing and too many rejections, as in the generators."""
    x0, args = exponential_batch(16)
    x0[3] = float("nan")
    res = both(exponential_system, x0, args=args)
    assert res.message[3] == "objective is not finite at x0" and int(res.converged.sum()) == 15

    def wall(x):  # finite only at the start: every trial is rejected
        loss = torch.where((x == 1).all(-1), 1.0, torch.nan).to(D)
        return loss, torch.ones_like(x), torch.eye(2, dtype=D).expand(len(x), 2, 2)

    for options, message in (
        ({"max_rejections": 4}, "too many rejected steps in a row"),
        ({"max_rejections": 2000, "max_iter": 2000}, "predicted decrease below rounding noise"),
        ({"max_rejections": 2000, "max_iter": 2000, "step_tol": 0.0}, "trust region collapsed"),
    ):
        assert set(both(wall, torch.ones(4, 2, dtype=D), **options).message) == {message}

    def broken(x):
        loss, g, H = wall(x)
        return loss, g, H * torch.nan

    assert set(both(broken, torch.ones(4, 2, dtype=D)).message) == {"gradient or curvature is not finite"}


@pytest.mark.parametrize(
    ("options", "match"),
    [
        ({"tr_solver": "subspace"}, "tr_solver='subspace'"),
        ({"tr_solver": "subspace", "bounds": (0.0, 5.0)}, "tr_solver='subspace'"),
        ({"callback": lambda info: None, "bounds": (0.0, 5.0)}, "callback"),
        ({"has_aux": True}, "has_aux"),
    ],
)
def test_vectorised_true_refuses_a_run_that_the_phases_do_not_cover(options, match):
    x0, args = exponential_batch(8)
    with pytest.raises(ValueError, match=match):
        piazzi.least_squares_batched(exponential, x0, args=args, method="trf", vectorised=True, **options)


@pytest.mark.parametrize("bounds", [None, (0.0, 5.0)], ids=["free", "bounded"])
def test_auto_runs_the_phases_from_sixteen_problems(bounds, monkeypatch):
    calls = []
    original = batched._in_phases
    monkeypatch.setattr(batched, "_in_phases", lambda *a, **k: calls.append(1) or original(*a, **k))
    for batch, expected in ((15, 0), (16, 1)):
        calls.clear()
        x0, args = exponential_batch(batch)
        piazzi.least_squares_batched(exponential, x0, args=args, method="trf", bounds=bounds)
        assert len(calls) == expected


def test_calls_split_by_max_batch_and_a_run_without_free_parameters():
    x0, args = exponential_batch(20)
    options = {"args": args, "method": "trf", "vectorised": True, "bounds": (0.0, 1.5)}
    a = piazzi.least_squares_batched(exponential, x0, **options)
    b = piazzi.least_squares_batched(exponential, x0, max_batch=3, **options)
    assert torch.equal(a.x, b.x) and a.message == b.message
    empty = piazzi.least_squares_batched(lambda x: x, torch.zeros(3, 0, dtype=D), method="trf", vectorised=True)
    assert empty.message == ["no free parameters"] * 3


def test_a_newton_step_as_long_as_the_radius_in_the_phases():
    """One such problem in the batch raised, which lost the results of all (see ``tests/test_trf.py``)."""
    gen = torch.Generator().manual_seed(0)
    A = torch.randn(1000, 6, 3, generator=gen, dtype=D)
    H, x0 = A.mT @ A, torch.randn(1000, 3, generator=gen, dtype=D)

    def system(x, H):
        g = (H @ x[..., None])[..., 0]
        return 0.5 * (x * g).sum(-1), g, H

    res = piazzi.least_squares_system_batched(system, x0, args=(H,), method="trf", vectorised=True)
    assert res.converged.all() and res.x.abs().max() < 1e-10


def test_the_bounds_of_one_problem_near_the_largest_float():
    x0, args = exponential_batch(16)
    end = torch.full_like(x0, 10.0)
    end[3] = 1.7e308
    res = both(exponential_system, x0, args=args, bounds=(-end, end))
    assert res.converged.all()


@pytest.mark.parametrize("bounds", [None, (-5.0, 5.0)], ids=["free", "bounded"])
def test_a_value_only_trial_without_a_finite_system_is_rejected(bounds):
    """The run goes on as if value_fun had not been finite there either (see ``tests/test_trf.py``)."""

    def value(x):
        return 0.25 * (x**4).sum(-1)

    def walled(x):
        return torch.where((x.abs() < 0.9).any(-1), torch.nan, value(x))

    def system(x):
        return walled(x), x**3, torch.diag_embed(3 * x**2)

    x0 = -torch.linspace(1.0, 3.0, 16, dtype=D)[:, None]
    res = both(system, x0, value_fun=value, first_trial="value", bounds=bounds)
    ordinary = both(system, x0, value_fun=walled, first_trial="value", bounds=bounds)
    assert torch.isfinite(res.fun).all() and (res.x <= -0.9).all()
    assert torch.equal(res.x, ordinary.x) and res.message == ordinary.message


def test_a_radius_too_large_to_square_in_the_phases():
    """One such problem raised, which lost the results of all (see ``tests/test_trf.py``)."""
    x0, args = exponential_batch(32)
    lb, ub = box(x0)
    start = far(x0).clamp(lb, ub)
    res = both(exponential_system, start, args=args, bounds=(lb, ub), initial_radius=1e200)
    assert res.converged.all()


def test_far_bounds_with_a_large_curvature_in_the_phases():
    x0, target = torch.full((16, 2), 0.5), torch.ones(16, 2)
    H = torch.tensor([[2.0, 1.0], [1.0, 3.0]]).repeat(16, 1, 1)
    H[3] *= 1e20

    def system(x, target, H):
        g = (H @ (x - target)[..., None])[..., 0]
        return 0.5 * ((x - target) * g).sum(-1), g, H

    options = {"args": (target, H), "bounds": (-1e19, 1e19), "solve_dtype": torch.float32, "step_tol": 1e-3}
    for vectorised in (False, True):
        res = piazzi.least_squares_system_batched(system, x0, method="trf", vectorised=vectorised, **options)
        assert res.converged.all(), res.message
        torch.testing.assert_close(res.x, target, atol=1e-5, rtol=0)
