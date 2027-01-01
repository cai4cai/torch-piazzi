"""Stopping rules of lbfgs and bfgs without units: no default step_tol (#130), a stall needs a gradient (#151)."""

from __future__ import annotations

import math

import pytest
import torch

import piazzi
from piazzi.benchmark import get_problem

D = torch.float64
METHODS = [piazzi.lbfgs, piazzi.bfgs]


def half_squares(p):
    """``0.5 * ||r||^2`` of a benchmark problem's residuals (its ``objective`` has no 0.5)."""
    return lambda x: 0.5 * p.fun(x).square().sum()


def linear_fit(scale: float):
    """The same 30 x 9 least-squares problem with ``x`` in other units: the loss is rescaled so that every step is the
    same, apart from the units of ``x``. Returns the loss, the start and the minimiser."""
    B = torch.randn(30, 9, dtype=D, generator=torch.Generator().manual_seed(7))
    y = torch.randn(30, dtype=D, generator=torch.Generator().manual_seed(8))
    x_opt = torch.linalg.lstsq(B, (y * scale)[:, None]).solution[:, 0]

    def loss(x):
        return 0.5 * (B @ x - y * scale).square().sum() / scale**2

    return loss, torch.zeros(9, dtype=D), x_opt


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("scale", [1.0, 1e-4, 1e-6])
def test_converged_means_a_minimiser_whatever_the_units_of_x(method, scale):
    # #130: step_tol=1e-5 was an absolute length, so with the solution at 4e-7 a step of 1e-5 ended the run at a
    # relative error of 0.43 (0.097 at 4e-5), with converged=True.
    loss, x0, x_opt = linear_fit(scale)
    res = method(loss, x0)
    assert res.converged, res.message
    assert ((res.x - x_opt).abs().max() / x_opt.abs().max()).item() < 1e-6, res.message


@pytest.mark.parametrize("method", METHODS)
def test_a_short_step_along_a_curved_valley_is_not_convergence(method):
    # #151: from (-120, 100) BFGS took steps below 1e-5 (relative 1e-8) at a loss of 64, with a gradient of 0.55.
    p = get_problem("scipy.rosen", n=2)
    res = method(half_squares(p), p.starts[2].clone(), max_iter=5000)
    assert res.fun.item() < 1e-12, (res.message, res.fun.item())
    assert res.converged, res.message


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("c", [1e-9, 1e9])
def test_the_stall_rule_does_not_depend_on_the_units_of_the_loss(method, c):
    # The relative gradient divides by the loss: multiplying the loss by a constant leaves the verdict unchanged.
    p = get_problem("scipy.rosen", n=2)
    res = method(lambda x: c * half_squares(p)(x), p.starts[2].clone(), max_iter=5000)
    assert res.converged and res.fun.item() / c < 1e-12, (res.message, res.fun.item() / c)


def test_your_step_tol_ends_the_run_but_does_not_make_it_converged():
    # Your own criteria are enough to end the run, at a point with a large gradient too, but not to call it converged.
    p = get_problem("scipy.rosen", n=2)
    loss = half_squares(p)
    res = piazzi.lbfgs(loss, p.starts[1].clone(), step_tol=1.0)
    assert not res.converged and res.message == "step below step_tol, but the gradient is not small"
    assert res.fun.item() > 1.0
    assert piazzi.lbfgs(loss, p.starts[1].clone(), max_iter=5000).fun.item() < 1e-12


def moved_by_rounding(x0, count):
    """``count`` copies of ``x0``, shaped ``(count, n)``, each entry moved by up to 4 units of rounding."""
    ulps = torch.randint(-4, 5, (count, x0.numel()), generator=torch.Generator().manual_seed(0))
    return x0 * (1 + torch.finfo(x0.dtype).eps * ulps.to(x0.dtype))


def test_a_stop_on_ftol_in_a_flat_valley_is_not_convergence():
    # #221: from NIST's first start of MGH09, about a quarter of the runs whose starts differ by rounding take a step
    # at (0.012, 189, 6.9, 4.7) that changes the loss by less than ftol. They reported convergence there, at three
    # times the minimum. Which starts do depends on the platform, so this takes enough of them for some to do it.
    p = get_problem("nist.strd.MGH09")
    x0 = moved_by_rounding(p.starts[0], 48)
    options = {"max_iter": 500, "max_step": math.inf, "step_tol": 1e-8, "ftol": 1e-14}
    res = piazzi.minimize_batched(torch.vmap(half_squares(p)), x0, method="lbfgs", options=options)
    solved = torch.tensor([p.log_relative_error(f.item()) > 4 for f in res.fun])
    assert solved.any() and (~solved).any()
    assert not (res.converged & ~solved).any()
    assert res.converged[solved].all()
    flat = "function change below ftol, but the gradient is not small"
    assert flat in {res.message[i] for i in (~solved).nonzero().flatten().tolist()}


@pytest.mark.parametrize("method", ["lbfgs", "bfgs"])
@pytest.mark.parametrize("options", [{"step_tol": 0.5}, {"xtol": 0.3}, {"ftol": 0.5}, {"step_tol": 1e-6}])
def test_single_and_batched_runs_agree_on_the_support_of_the_gradient(method, options):
    # Early stops (not converged) and stops at the minimiser (converged), alone and in the vectorised phases.
    p = get_problem("scipy.rosen", n=2)
    loss = lambda x: half_squares(p)(x) + 1.0  # noqa: E731
    x0 = torch.stack([p.starts[0], p.starts[1], torch.tensor([1.1, 1.2], dtype=D)])
    options = {"max_iter": 500, **options}
    batch = piazzi.minimize_batched(torch.vmap(loss), x0, method=method, options=options, vectorised=True)
    for i, start in enumerate(x0):
        single = piazzi.minimize(loss, start.clone(), method, options=options)
        assert (single.converged, single.message) == (bool(batch.converged[i]), batch.message[i])
        assert single.converged == (options.get("step_tol") == 1e-6), single.message


@pytest.mark.parametrize("c", [1e-9, 1.0, 1e9])
@pytest.mark.parametrize("factor", [1.0, 2.0])
@pytest.mark.parametrize("bounded", [False, True])
def test_the_support_of_the_gradient_does_not_depend_on_units(c, factor, bounded):
    # Coordinates of sizes 1e3 and 1e-3, a loss in any unit, any x_scale, with and without bounds.
    size = torch.tensor([1e3, 1e-3], dtype=D)

    def loss(x):
        u = x / size
        return c * (1 + 0.5 * (u[0] - 1) ** 2 + 5 * (u[1] - u[0] ** 2) ** 2)

    x0 = size * torch.tensor([-1.2, 1.1], dtype=D)
    options = {"max_iter": 500, "max_step": math.inf, "x_scale": size * factor}
    if bounded:
        options["bounds"] = (size * -5, size * 5)
    done = piazzi.lbfgs(loss, x0, ftol=1e-13, **options)
    assert done.converged, done.message
    assert torch.allclose(done.x / size, torch.ones(2, dtype=D), atol=1e-4)
    early = piazzi.lbfgs(loss, x0, ftol=0.9, **options)
    assert not early.converged and early.message == "function change below ftol, but the gradient is not small"


def test_a_bound_supports_the_convergence_of_a_constrained_minimiser():
    # The gradient does not vanish at a minimiser on a bound: the projected one does.
    res = piazzi.lbfgs(
        lambda x: 1 + 0.5 * (x - 3).square().sum(), torch.zeros(2, dtype=D), bounds=(-1.0, 1.0), ftol=1e-10
    )
    assert res.converged and res.x.tolist() == [1.0, 1.0], res.message


@pytest.mark.parametrize(("dtype", "step_tol"), [(torch.float64, 1e-6), (torch.float32, 1e-3)])
@pytest.mark.parametrize("method", METHODS)
def test_a_loss_that_vanished_supports_your_step_tol(method, dtype, step_tol):
    # At a zero loss the gradient is large relative to the loss, however close the minimiser is.
    p = get_problem("scipy.rosen", n=2, dtype=dtype)
    res = method(half_squares(p), p.starts[0].clone(), step_tol=step_tol, max_iter=500)
    assert res.converged and torch.allclose(res.x, torch.ones(2, dtype=dtype), atol=1e-3), (res.message, res.x)


def run_alone_and_in_a_batch(loss, x0, method="lbfgs", **options):
    """The result of a single run, whose verdict the batched run of the same problem must share."""
    options = {"max_step": math.inf, **options}
    res = piazzi.minimize(loss, x0.clone(), method, options=options)
    batch = piazzi.minimize_batched(torch.vmap(loss), x0.expand(2, *x0.shape).clone(), method=method, options=options)
    assert batch.converged.tolist() == [res.converged] * 2 and batch.message == [res.message] * 2
    return res


@pytest.mark.parametrize("method", ["lbfgs", "bfgs"])
@pytest.mark.parametrize("offset", [0.0, 1e-6, -1e-6])
def test_a_constant_near_zero_does_not_hide_a_minimiser(method, offset):
    # A gradient of 1e-8 is no small fraction of a loss of 1e-6, however close the minimiser is.
    res = run_alone_and_in_a_batch(
        lambda x: 0.5 * (x - 3).square().sum() + (x[0] - 3) ** 4 + offset,
        torch.tensor([1.0, 2.0], dtype=D),
        method,
        xtol=1e-6,
    )
    assert torch.allclose(res.x, torch.full((2,), 3.0, dtype=D), atol=1e-6)
    assert res.converged and res.message == "step below step_tol", res.message


@pytest.mark.parametrize("method", ["lbfgs", "bfgs"])
@pytest.mark.parametrize("options", [{"ftol": 1e-3}, {"step_tol": 1e-2}])
def test_a_far_start_does_not_support_a_stop_in_a_valley(method, options):
    # The loss starts at 1e18 and is 5,100 in the valley, at x = (-100, 10003): a vanishing fraction, not a zero loss.
    loss = half_squares(get_problem("scipy.rosen", n=2))
    res = run_alone_and_in_a_batch(loss, torch.tensor([-12000.0, 10000.0], dtype=D), method, **options)
    assert res.fun.item() > 1e3
    assert not res.converged and res.message.endswith("but the gradient is not small"), res.message


@pytest.mark.parametrize("method", ["lbfgs", "bfgs"])
def test_an_x_near_zero_does_not_hide_the_gradient(method):
    # After two short steps from zero, a relative change of x = (3e-6, 2e-4) changes the loss by 8e-5 of it, with a
    # gradient of 500.
    weights = torch.tensor([1.0, 100.0], dtype=D)
    res = run_alone_and_in_a_batch(
        lambda x: 1 + 0.5 * (weights * (x - 5) ** 2).sum(), torch.zeros(2, dtype=D), method, max_step=1e-4, ftol=1e-3
    )
    assert not res.converged and res.message == "function change below ftol, but the gradient is not small"


@pytest.mark.parametrize("size", [1.0, 1e-3, 1e-5])
@pytest.mark.parametrize("x_scale", [False, True])
def test_bounds_that_are_not_active_do_not_support_a_stop(size, x_scale):
    # The projected gradient is at most the distance to a bound: 5e-3 for variables of 1e-3, whatever the gradient.
    def loss(x):
        u = x / size
        return 1 + 0.5 * (u[0] - 1) ** 2 + 5 * (u[1] - u[0] ** 2) ** 2

    options = {"ftol": 1e-2, "max_step": math.inf, "bounds": (-5 * size, 5 * size)}
    if x_scale:
        options["x_scale"] = size
    res = piazzi.lbfgs(loss, size * torch.tensor([-1.2, 1.1], dtype=D), **options)
    assert res.fun.item() > 2
    assert not res.converged and res.message == "function change below ftol, but the gradient is not small"


@pytest.mark.parametrize("method", ["lbfgs", "bfgs"])
def test_a_pose_far_from_the_origin_converges_like_one_near_it(method):
    # Moving the target along x changes the translation of the pose, not the fit: the slope of a rotation (radians)
    # has nothing to do with a translation of 5,000.
    M = piazzi.SE3()
    g = torch.Generator().manual_seed(0)
    P = 30 * torch.randn(40, 3, generator=g, dtype=D)
    noise = 0.5 * torch.randn(40, 3, generator=g, dtype=D)
    x_scale = torch.tensor([30.0, 30.0, 30.0, 1.0, 1.0, 1.0], dtype=D)
    verdicts = []
    for shift in (0.0, 5000.0):
        T = piazzi.se3_exp(torch.tensor([shift, 1.0, -2.0, 0.2, -0.1, 0.3], dtype=D))
        Q = P @ T[:3, :3].T + T[:3, 3] + noise
        x0 = torch.eye(4, dtype=D)
        x0[:3, 3] = T[:3, 3] + 1
        res = piazzi.minimize(
            lambda X, Q=Q: 0.5 * (P @ X[:3, :3].T + X[:3, 3] - Q).square().mean(),
            x0,
            method,
            manifold=M,
            x_scale=x_scale,
            options={"ftol": 1e-12, "max_step": math.inf},
        )
        verdicts.append((res.converged, res.message))
    assert verdicts == [(True, "function change below ftol")] * 2


def test_a_batch_takes_the_same_rule():
    # The vectorised phases apply the same stall rule as a single run: every start of Rosenbrock reaches the minimiser.
    p = get_problem("scipy.rosen", n=2)
    x0 = torch.stack([s.clone() for s in p.starts])
    res = piazzi.minimize_batched(torch.vmap(half_squares(p)), x0, method="bfgs", options={"max_iter": 5000})
    assert res.converged.all(), res.message
    assert (res.fun < 1e-12).all(), res.fun


def test_far_starts_in_float32_reach_the_minimiser():
    # In float32 the built-in step rule is 16 ulps of x, and from a far start a gradient check with the floor
    # r * abs(f0) alone let almost any gradient pass: lbfgs from (-120, 100) claimed convergence at a loss of 68, bfgs
    # from (-12, 10) at 9.2 (#151 in float32). The unit-floor check of Dennis and Schnabel must pass as well.
    p = get_problem("scipy.rosen", n=2, dtype=torch.float32)
    for method in METHODS:
        for x0 in ([-12.0, 10.0], [-120.0, 100.0]):
            res = method(half_squares(p), torch.tensor(x0), max_iter=5000)
            assert res.converged and res.fun.item() < 1e-6, (method.__name__, x0, res.message, res.fun.item())


def test_a_small_loss_does_not_loosen_the_gradient_check():
    # MGH17's optimal cost is 2.7e-5: with unit floors alone (max(abs(f), 1)) the gradient check passes far from the
    # minimiser, and lbfgs from the first start claimed convergence on the stall rule at a plateau of cost 0.012 (0.7
    # relative error). The stall rule must not claim it. (On Linux x86-64 the run reaches the same plateau and ends on
    # "predicted decrease below rounding noise", the plateau of #202, #210, which this test does not cover.)
    p = get_problem("nist.strd.MGH17")
    res = piazzi.lbfgs(p.objective, p.starts[0].clone(), max_iter=3000)
    stalled = res.converged and res.message == "step and gradient below tolerance"
    assert not stalled or p.log_relative_error(res.fun.item()) > 4, (res.message, res.fun.item())


@pytest.mark.parametrize("method", METHODS)
def test_a_minimiser_at_zero_with_a_zero_loss_ends_the_run(method):
    # Converging to x = 0 with f = 0, every step is a fixed fraction of x and makes measurable progress: the stall
    # rule needs the full step to be short too, by the built-in relative step (whose absolute floor is 1e-24).
    w = torch.tensor([1.0, 10.0, 100.0, 1e3, 1e4], dtype=D)
    res = method(lambda x: 0.5 * (w * x * x).sum() + 0.25 * x.sum() ** 4, torch.ones(5, dtype=D), max_iter=3000)
    assert res.converged and res.fun.item() < 1e-40, (res.message, res.fun.item(), res.n_iter)


def test_a_zero_step_is_below_your_step_tol_when_the_full_step_is_too():
    # NIST's settings (step_tol=1e-8). A step that leaves x unchanged counts as below step_tol, as a backtracked step
    # does, only if the full step was below it too: from Lanczos3's second start it was (4e-12), and the run is solved;
    # from Bennett5's first start it was not (1.7e-8, with a model that predicts a decrease above the rounding noise),
    # and counting the zero step ended the run at 0.6 digits as converged, on a plateau.
    options = {"max_iter": 500, "max_step": math.inf, "step_tol": 1e-8, "ftol": 1e-14}
    p = get_problem("nist.strd.Lanczos3")
    res = piazzi.lbfgs(p.objective, p.starts[1].clone(), **options)
    assert res.converged and res.message == "step below step_tol", res.message
    assert p.log_relative_error(res.fun.item()) > 4
    p = get_problem("nist.strd.Bennett5")
    res = piazzi.lbfgs(p.objective, p.starts[0].clone(), **options)
    assert not res.converged and res.message == "step does not change x", res.message


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("dtype", [torch.float64, torch.float32])
def test_x_scale_does_not_change_when_a_run_is_done(method, dtype):
    # The relative gradient pairs the gradient with x in its own units: with x_scale the solver's gradient is x_scale
    # times larger, and x_scale=1e-4 let the stall rule end float32 runs from (-120, 100) at a loss of 2e10.
    p = get_problem("scipy.rosen", n=2, dtype=dtype)
    res = method(half_squares(p), torch.tensor([-120.0, 100.0], dtype=dtype), x_scale=1e-4)
    assert not res.converged or (res.x - 1).abs().max().item() < 1e-2, (res.message, res.fun.item())


def test_the_failed_search_rules_take_the_built_in_step_by_default():
    # With step_tol off, the rules of #131 and #198 (a failed search from the memory with a short last trial at a
    # flat loss is a minimiser) never fired: these float32 registrations near a zero residual, run as one batch with the
    # default options, ended "line search failed twice in a row" at the minimiser. They take the built-in step now.
    from test_solvers import sweep_failures

    seeds = {"matmul": [115, 225, 557, 636, 815], "elementwise": [198, 795]}
    failures = [f for order, chosen in seeds.items() for f in sweep_failures(order, chosen, {"max_iter": 2000})]
    assert not failures, failures
