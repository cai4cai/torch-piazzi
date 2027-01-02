"""The vectorised phases of batched L-BFGS, BFGS and HZCG, against the problems' generators.

With ``vectorised=True`` the problems advance together in tensor operations (``piazzi._lbfgs.QuasiNewtonPhases`` and
``piazzi._hzcg.ConjugateGradientPhases``, run by ``piazzi._batch_driver``). Each problem must take its generator's path
in a batched run without the phases (``vectorised=False``) bit for bit, with the same evaluations and the same message:
the phases share the rules and the dot products (``piazzi._tensors.dot``, a sum over the last dimension, which on the
small problems here rounds the same for one vector as for a row of a batch).
"""

import math
from itertools import pairwise

import pytest
import torch
from test_batched_minimize import rosenbrock

import piazzi
import piazzi._hzcg as hz
import piazzi._lbfgs as qn
from piazzi._scalar_phases import PointCache
from piazzi.benchmark import get_problem

D = torch.float64


# The settings each comparison runs: the defaults, a short history, xtol in place of step_tol, ftol, gtol, small steps
# (many iterations), no backtracking (failed searches and steepest-descent tries), and a long first step.
OPTIONS = [
    {},
    {"history_size": 3},
    {"xtol": 1e-6, "step_tol": 0.0},
    {"ftol": 1e-10},
    {"gtol": 1e-6},
    {"max_step": 0.05},
    {"max_backtracks": 0},
    {"lr": 4.0, "max_step": math.inf},
    {"line_search": "strong_wolfe"},
    {"line_search": "strong_wolfe", "max_backtracks": 3, "history_size": 3},
    {"line_search": "strong_wolfe", "c2": 0.1, "max_step": 0.05},
    {"line_search": "hager_zhang"},
    {"line_search": "hager_zhang", "hz_epsilon": 0.0, "max_backtracks": 2},
    {"line_search": "hager_zhang", "max_step": 0.05, "ftol": 1e-10},
    # In float32, every search that ends at the same time can have failed.
    {"line_search": "hager_zhang", "hz_epsilon": 0.0, "max_backtracks": 2, "max_step": math.inf},
    {"line_search": "gll"},
    {"line_search": "gll", "gll_memory": 3, "max_backtracks": 3},
    {"line_search": "gll", "gll_memory": 1},
    {"line_search": "zh_average"},
    {"line_search": "zh_average", "zh_eta": 0.5, "max_step": 0.05},
    {"line_search": "zh_average", "zh_eta": 0.0},
]


def batch(B=64, n=4, dtype=D, seed=0):
    gen = torch.Generator().manual_seed(seed)
    x0 = (2 * torch.randn(B, n, generator=gen, dtype=D)).to(dtype)
    return x0, (torch.linspace(5.0, 30.0, B, dtype=D).to(dtype),)


def same_runs(a, b):
    """Each problem ends at the same point, loss, counts and message, bit for bit."""
    assert a.message == b.message
    torch.testing.assert_close(a.x, b.x, rtol=0, atol=0, equal_nan=True)
    torch.testing.assert_close(a.fun, b.fun, rtol=0, atol=0, equal_nan=True)
    for name in ("n_iter", "n_fun_grad", "n_fun", "n_system", "converged"):
        assert torch.equal(getattr(a, name), getattr(b, name)), name
    torch.testing.assert_close(a.recorded_best_fun, b.recorded_best_fun, rtol=0, atol=0, equal_nan=True)
    torch.testing.assert_close(a.recorded_best_x, b.recorded_best_x, rtol=0, atol=0, equal_nan=True)


def both(fun, x0, method="lbfgs", **kwargs):
    a = piazzi.minimize_batched(fun, x0, method, vectorised=False, **kwargs)
    b = piazzi.minimize_batched(fun, x0, method, vectorised=True, **kwargs)
    same_runs(a, b)
    return b


@pytest.mark.parametrize("options", OPTIONS, ids=str)
@pytest.mark.parametrize("dtype", [D, torch.float32])
@pytest.mark.parametrize("method", ["lbfgs", "bfgs"])
def test_each_problem_takes_its_generators_path(method, dtype, options):
    if method == "bfgs" and "history_size" in options:
        pytest.skip("bfgs keeps the dense inverse Hessian")
    x0, args = batch(dtype=dtype)
    res = both(rosenbrock, x0, method, args=args, options={"max_iter": 300, **options})
    if not options.get("max_backtracks", 1):
        assert any(m.startswith("line search failed") for m in res.message) or (res.n_fun == 0).all()


def boxes(B=16, n=4, dtype=D, seed=0):
    """A box per problem, as ``(lb, ub)`` rows: finite, one-sided, absent or fixed (``lb == ub``) in each coordinate,
    many of them active at the solution of ``batch`` (ones), and some starts outside."""
    gen = torch.Generator().manual_seed(100 + seed)
    lb = 1.0 - 2.5 * torch.rand(B, n, generator=gen, dtype=D)
    ub = lb + 2.0 * torch.rand(B, n, generator=gen, dtype=D)
    kind = torch.rand(B, n, generator=gen, dtype=D)
    lb = torch.where(kind < 0.3, -math.inf, lb)
    ub = torch.where((kind > 0.2) & (kind < 0.5), math.inf, ub)
    return lb.to(dtype), torch.where(kind > 0.93, lb, ub).to(dtype)


@pytest.mark.parametrize("options", OPTIONS, ids=str)
@pytest.mark.parametrize("dtype", [D, torch.float32])
def test_bounded_problems_take_their_generators_path(dtype, options):
    """L-BFGS-B, with a box per problem: the Cauchy points and subspace steps of a round come from one computation for
    all the problems with as many curvature pairs, and each problem's trials stay in its own box."""
    x0, args = batch(16, dtype=dtype)
    lb, ub = boxes(dtype=dtype)
    res = both(rosenbrock, x0, args=args, bounds=(lb, ub), options={"max_iter": 40, **options})
    assert ((res.x >= lb) & (res.x <= ub)).all()
    assert ((res.x == lb) | (res.x == ub)).any(-1).sum() > 8  # most problems end on a bound


@pytest.mark.parametrize("line_search", ["armijo", "strong_wolfe", "hager_zhang", "gll"])
@pytest.mark.parametrize("dtype", [D, torch.float32])
def test_bounded_problems_with_a_shared_scale(dtype, line_search):
    """With ``x_scale`` the direction and the projected gradient are in the scaled coordinates, and a coordinate whose
    scaled step reaches a bound lands on it exactly."""
    x0, args = batch(16, dtype=dtype)
    lb, ub = boxes(dtype=dtype, seed=1)
    scale = torch.tensor([0.1, 1.0, 3.0, 0.7], dtype=dtype)
    for x_scale, options in ((scale, {}), (0.3, {"gtol": 1e-4, "xtol": 1e-6, "history_size": 3})):
        options = {"max_iter": 40, "line_search": line_search, **options}
        res = both(rosenbrock, x0, args=args, bounds=(lb, ub), x_scale=x_scale, options=options)
        assert ((res.x >= lb) & (res.x <= ub)).all()


def test_bounded_problems_on_plain_vectors():
    """``Euclidean``, the one manifold that bounds combine with, is an ``x_scale`` of 1."""
    x0, args = batch(16)
    lb, ub = boxes()
    res = both(rosenbrock, x0, args=args, bounds=(lb, ub), manifold=piazzi.Euclidean(4), options={"max_iter": 40})
    same_runs(res, both(rosenbrock, x0, args=args, bounds=(lb, ub), x_scale=1.0, options={"max_iter": 40}))


def test_the_forms_of_bounds():
    """Shared and per problem, a pair, an object, rows of ``(min, max)``, or ``None`` for a side without a bound: the
    phases read each as the generators do, and equal boxes give equal runs."""
    x0, args = batch(20)
    lb, ub = torch.tensor([-1.0, -math.inf, 0.0, 0.5], dtype=D), torch.tensor([0.5, 0.75, math.inf, 0.5], dtype=D)

    class Box:
        def __init__(self, lb, ub):
            self.lb, self.ub = lb, ub

    forms = [
        (lb, ub),
        (lb.expand(20, 4), ub),
        (lb, ub.expand(20, 4)),
        Box(lb, ub),
        torch.stack([lb, ub], -1),
        torch.stack([lb, ub], -1).expand(20, 4, 2),
        (lb.float().double(), ub.float()),
    ]
    runs = [both(rosenbrock, x0, args=args, bounds=b, options={"max_iter": 12}) for b in forms]
    for run in runs[1:]:
        same_runs(runs[0], run)
    for b in ((None, 0.5), (0.0, None), (None, None), (-1.0, 0.5)):
        both(rosenbrock, x0, args=args, bounds=b, options={"max_iter": 12})
    bad = lb.repeat(20, 1)
    bad[7, 1] = 2.0  # above its upper bound, in one problem that is not the first
    for vectorised in (False, True):
        with pytest.raises(ValueError, match="a lower bound exceeds the upper bound"):
            piazzi.minimize_batched(rosenbrock, x0, args=args, bounds=(bad, ub), vectorised=vectorised)


def test_bounds_on_points_of_other_shapes():
    """Points of shape ``(2, 2)``, scalar points, and a point with no entries, each with a row of bounds per problem."""
    x0, (a,) = batch(16)
    lb, ub = boxes(16)

    def fun(X, a):
        return rosenbrock(X.reshape(len(X), 4), a)

    res = both(
        fun,
        x0.reshape(16, 2, 2),
        args=(a,),
        bounds=(lb.reshape(16, 2, 2), ub.reshape(16, 2, 2)),
        options={"max_iter": 40},
    )
    flat = both(rosenbrock, x0, args=(a,), bounds=(lb, ub), options={"max_iter": 40})
    assert torch.equal(res.x.reshape(16, 4), flat.x)
    c = torch.linspace(-2, 2, 16, dtype=D)
    res = both(lambda x, c: (x - c) ** 2, torch.zeros(16, dtype=D), args=(c,), bounds=(c - 3, c * 0 + 0.5))
    assert torch.allclose(res.x, c.clamp(max=0.5))
    none = torch.zeros(16, 0, dtype=D)
    res = both(lambda x, a: a + x.sum(-1), none, args=(a,), bounds=(none, none))
    assert set(res.message) == {"no free parameters"}


def test_every_coordinate_fixed_or_at_an_active_bound():
    """A start that the box fixes, or at a corner that the gradient points out of, has a projected gradient of zero."""
    x0, args = batch(16)
    res = both(rosenbrock, x0, args=args, bounds=(x0, x0))
    assert set(res.message) == {"gradient is zero"} and res.converged.all() and (res.n_fun_grad == 1).all()
    res = both(lambda x: x.sum(-1), x0, bounds=(x0, x0 + 1))
    assert set(res.message) == {"gradient is zero"} and torch.equal(res.x, x0)


def test_bounded_non_finite_starts_trials_and_gradients():
    """The stops of ``test_non_finite_starts_trials_and_gradients`` with bounds, in every line search."""

    def fun(x, a, wall, fragile):
        loss = rosenbrock(x, a)
        loss = torch.where(x[:, 0] > wall, torch.full_like(loss, math.inf), loss)
        return _NanGradient.apply(loss, fragile & (x[:, 0] > 0.5).detach())

    x0, (a,) = batch(32)
    x0[:, 0] = -x0[:, 0].abs()
    fragile = torch.arange(32) % 4 == 0
    x0[1, 0] = math.nan
    for line_search in ("armijo", "strong_wolfe", "hager_zhang", "zh_average"):
        res = both(
            fun,
            x0,
            args=(a, torch.full((32,), 1.2, dtype=D), fragile),
            bounds=(-3.0, 2.0),
            options={"max_iter": 40, "line_search": line_search},
        )
        assert res.message[1] == "objective is not finite at x0"
        if line_search == "armijo":
            assert "gradient is not finite" in res.message


@pytest.mark.parametrize("scale", [1e-30, 1e-165])
@pytest.mark.parametrize("line_search", ["armijo", "strong_wolfe", "hager_zhang"])
def test_bounded_tiny_losses(scale, line_search):
    """With bounds the first step has no rule for a tiny loss scale, and a slope that underflows does not stop the run
    on its own: the phases leave both out, as a single run does."""
    weights = torch.tensor([1.0, scale], dtype=D)
    x0 = torch.full((2, 3), 0.9, dtype=D)
    options = {"line_search": line_search, "max_iter": 50}
    res = both(lambda x, w: w * (x - 2).square().sum(-1), x0, args=(weights,), bounds=(0.0, 1.0), options=options)
    assert torch.equal(res.x[0], torch.ones(3, dtype=D))


def test_bounded_step_that_underflows():
    x0 = torch.full((2, 2), 3.0, dtype=D)
    weights = torch.tensor([1e30, 1.0], dtype=D)
    for line_search in ("armijo", "strong_wolfe", "hager_zhang"):
        options = {"lr": 1e-300, "line_search": line_search, "max_iter": 3}
        res = both(lambda x, w: w * x.square().sum(-1), x0, args=(weights,), bounds=(1.0, 4.0), options=options)
        assert res.message[0] == "step length underflowed"


def test_bounded_problems_with_different_numbers_of_pairs():
    """Problems that skip curvature pairs or lose their memory to a failed search store fewer than the others: each
    direction uses its own problem's pairs. Without backtracking, many searches fail."""
    direction = qn.bounded_directions

    def recorded(x, g, lb, ub, S, Y):
        rounds.append(S.shape[1])
        return direction(x, g, lb, ub, S, Y)

    x0, args = batch(16)
    rounds: list[int] = []
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(qn, "bounded_directions", recorded)
        both(rosenbrock, x0, args=args, bounds=boxes(), options={"max_backtracks": 1, "max_iter": 100})
    assert {0, 1, 2, 5, 10} <= set(rounds)
    assert any(a > b for a, b in pairwise(rounds))  # several counts in one round


# The settings of the HZCG comparisons: the defaults, a monotone search, no gradient tolerance (runs to the end of what
# the searches find, with many reused evaluations), gtol, ftol, xtol, small steps, spent search budgets (failed searches
# and steepest-descent retries), a long first step, and another safeguard of beta.
HZCG_OPTIONS = [
    {},
    {"hz_epsilon": 0.0},
    {"gtol": 0.0, "max_iter": 3000},
    {"gtol": 1e-6},
    {"ftol": 1e-10},
    {"xtol": 1e-8},
    {"max_step": 0.05},
    {"max_backtracks": 0},
    {"max_backtracks": 1},
    {"lr": 4.0, "max_step": math.inf},
    {"eta": 0.5},
    {"line_search": "strong_wolfe"},
    {"line_search": "strong_wolfe", "max_backtracks": 3},
    {"line_search": "strong_wolfe", "c2": 0.1, "max_step": 0.05},
]


@pytest.mark.parametrize("options", HZCG_OPTIONS, ids=str)
@pytest.mark.parametrize("dtype", [D, torch.float32])
def test_hzcg_each_problem_takes_its_generators_path(dtype, options):
    x0, args = batch(dtype=dtype)
    both(rosenbrock, x0, "hzcg", args=args, options={"max_iter": 2000, **options})


def test_hzcg_reuses_evaluations_as_a_single_run(monkeypatch):
    """A search that comes back to a point evaluated since the last accepted one (x itself, a trial of the failed search
    it retries) reuses its evaluation: the phases find the same points, with the same counts."""
    reused = []
    look_up = PointCache.find

    def counted(self, rows, x):
        slot = look_up(self, rows, x)
        reused.append(int((slot >= 0).sum()))
        return slot

    monkeypatch.setattr(PointCache, "find", counted)
    x0, args = batch(dtype=torch.float32)
    res = both(rosenbrock, x0, "hzcg", args=args, options={"gtol": 0.0, "max_iter": 3000})
    assert sum(reused) > 0
    assert "line search failed" in res.message


def test_hzcg_cycles_end_at_their_lowest_point():
    """On NIST's BoxBOD at its rounding floor, the approximate Wolfe conditions let the searches go round a cycle of
    neighbouring points: the phases detect each cycle where the generator does, and end at the same lowest point."""
    pb = get_problem("nist.strd.BoxBOD")
    fun = torch.vmap(lambda x: 0.5 * pb.fun(x).square().sum())
    x0 = pb.x0.to(D) * (1 + 1e-3 * torch.linspace(-1, 1, 32, dtype=D)[:, None])
    res = both(fun, x0, "hzcg", options={"max_iter": 2000})
    assert res.message.count("iterates cycle") > 16


@pytest.mark.parametrize("method", ["lbfgs", "bfgs"])
@pytest.mark.parametrize("options", [{"line_search": "gll"}, {"line_search": "zh_average"}])
def test_non_monotone_stop_at_a_last_iterate_that_is_not_the_best_point(method, options):
    """From MGH 27's first start in float32, a non-monotone search with ``step_tol=1e-5`` stops (on a step below it) at
    an iterate that is not the best accepted point: the run returns that point, is not converged, and says why, in a
    batch as alone. (Without ``step_tol`` the same runs reach the zero loss.)"""
    from mgh_benchmark import problem_and_starts

    pb, starts = problem_and_starts("mgh.pb27", torch.float32)
    x0 = starts[0][None].repeat(16, 1)
    res = both(torch.vmap(pb.objective), x0, method, options={"max_iter": 200, "step_tol": 1e-5, **options})
    assert all(m.endswith("at the last iterate, which is not the best accepted point") for m in res.message)
    assert not res.converged.any()


def test_float32_noise_floor_verdicts():
    """Near a zero residual in float32, runs end on the evidence of a failed search ("step below the resolution of x",
    "step below step_tol" from a near full step): the phases weigh it as the generators do."""
    x0, args = batch(256, dtype=torch.float32, seed=1)
    res = both(rosenbrock, x0, args=args, options={"max_iter": 500, "step_tol": 1e-6})
    assert "step below the resolution of x" in res.message
    assert res.converged.all(), set(res.message)


class _NanGradient(torch.autograd.Function):
    """The identity on the losses, whose gradient is NaN for the rows of ``broken``."""

    @staticmethod
    def forward(ctx, loss, broken):
        ctx.save_for_backward(broken)
        return loss.clone()

    @staticmethod
    def backward(ctx, grad):
        (broken,) = ctx.saved_tensors
        return torch.where(broken, math.nan, grad), None


@pytest.mark.parametrize("method", ["lbfgs", "hzcg"])
def test_non_finite_starts_trials_and_gradients(method):
    """A start with a non-finite loss or gradient stops at once, a trial with an infinite loss is rejected, and a trial
    whose gradient is not finite is not accepted (L-BFGS stops when it accepts one, from its value alone; HZCG's
    search, which needs every trial's slope, shrinks the step): each problem as its generator."""

    def fun(x, a, wall, fragile):
        loss = rosenbrock(x, a)
        loss = torch.where(x[:, 0] > wall, torch.full_like(loss, math.inf), loss)  # beyond the wall: infinite trials
        return _NanGradient.apply(loss, fragile & (x[:, 0] > 0.5).detach())

    x0, (a,) = batch(32)
    x0[:, 0] = -x0[:, 0].abs()  # every start left of the wall and of x[0] = 0.5
    wall = torch.full((32,), 1.2, dtype=D)
    fragile = torch.zeros(32, dtype=torch.bool)
    fragile[::4] = True  # a NaN gradient once x[0] > 0.5
    x0[1, 0] = math.nan
    x0[4, 0] = 0.7  # fragile: a NaN gradient at x0
    res = both(fun, x0, method, args=(a, wall, fragile), options={"max_iter": 300})
    assert res.message[1] == "objective is not finite at x0" and res.n_iter[1] == 0
    if method == "lbfgs":
        assert "gradient is not finite" in res.message
        assert (res.n_fun > 0).any()
    else:
        assert res.message[4] == "gradient is not finite at x0" and res.n_iter[4] == 0


@pytest.mark.parametrize("max_step", [1.0, 0.01, float("inf")])
@pytest.mark.parametrize("line_search", ["armijo", "strong_wolfe", "hager_zhang"])
@pytest.mark.parametrize("method", ["lbfgs", "bfgs"])
@pytest.mark.parametrize(("dtype", "scale"), [(torch.float32, 2.0**-30), (D, 2.0**-60)])
def test_small_loss_scale(method, dtype, scale, line_search, max_step):
    """#133: the scaled fit used to stop as converged at its starting point after one iteration."""
    t = torch.linspace(0, 4, 40, dtype=dtype)
    y = 2.5 * torch.exp(-1.3 * t)

    def fit(x, weight):
        residual = x[:, :1] * torch.exp(-x[:, 1:] * t) - y
        return 0.5 * weight * residual.square().sum(-1)

    x0 = torch.tensor([[1.0, 0.5], [1.0, 0.5]], dtype=dtype)
    weights = torch.tensor([1.0, scale], dtype=dtype)
    res = both(
        fit, x0, method, args=(weights,), options={"line_search": line_search, "max_step": max_step, "max_iter": 1000}
    )
    assert res.converged.all()
    torch.testing.assert_close(res.x[1], torch.tensor([2.5, 1.3], dtype=dtype))
    if line_search == "armijo" and max_step == 1.0:  # the scaled problem takes the path of the unscaled one
        assert torch.equal(res.x[0], res.x[1])
        assert res.n_iter[0] == res.n_iter[1]
        assert res.n_fun_grad[0] == res.n_fun_grad[1]
        assert res.n_fun[0] == res.n_fun[1]


@pytest.mark.parametrize("method", ["lbfgs", "bfgs"])
@pytest.mark.parametrize(("dtype", "scale"), [(torch.float32, 1e-25), (D, 1e-165)])
def test_underflow_in_the_first_slope(method, dtype, scale):
    """A non-zero gradient whose square rounds to zero cannot certify a minimiser."""
    x0 = torch.ones(2, 1, dtype=dtype)
    weights = torch.tensor([1.0, scale], dtype=dtype)
    res = both(lambda x, w: w * x.square().sum(-1), x0, method, args=(weights,))
    assert res.converged.tolist() == [True, False]
    assert res.message[1] == "squared gradient underflowed"
    assert res.n_fun_grad[1] == 1 and res.n_fun[1] == 0


@pytest.mark.parametrize("method", ["lbfgs", "bfgs"])
@pytest.mark.parametrize("line_search", ["armijo", "strong_wolfe", "hager_zhang"])
@pytest.mark.parametrize("option", ["lr", "max_step"])
def test_a_first_step_that_underflows(method, line_search, option):
    """An lr or a max_step of 1e-300 over a gradient of 1e30 is a step of 0. The strong Wolfe and Hager-Zhang searches
    divided by it, and Armijo evaluated x again and reported it as converged. The other problem of the batch goes on."""
    weights = torch.tensor([1e30, 1.0], dtype=D)
    x0 = torch.full((2, 2), 3.0, dtype=D)
    options = {option: 1e-300, "line_search": line_search, "max_iter": 3}
    res = both(lambda x, w: w * (x - 1).square().sum(-1), x0, method, args=(weights,), options=options)
    assert res.message[0] == "step length underflowed" and not res.converged[0]
    assert res.n_iter[0] == 0 and res.n_fun_grad[0] == 1 and res.n_fun[0] == 0
    assert torch.equal(res.x[0], x0[0])
    assert res.message[1] != "step length underflowed"


def test_a_step_that_does_not_move_x():
    """One ulp from a minimiser, a gradient of rounding size gives a step that leaves x unchanged, and the Armijo test
    accepts it when its bound rounds to the loss. That ends the run: as converged when the decrease predicted (about
    4e-33) is below the rounding noise of the loss (an offset of 1), else not (an offset of 2e-19, whose rounding
    noise is ten times smaller than the decrease predicted, and whose ulp hides the Armijo bound)."""
    c = torch.linspace(1.0, 1.9, 16, dtype=D)[:, None].repeat(1, 2)
    x0 = torch.nextafter(c, torch.full_like(c, 3.0))
    offset = torch.where(torch.arange(16) % 2 == 0, 1.0, 2e-19).to(D)

    def fun(x, c, offset):
        return offset + 0.1 * ((x - c) ** 2).sum(-1)

    res = both(fun, x0, args=(c, offset), options={"max_iter": 50})
    assert set(res.message[::2]) == {"predicted decrease below rounding noise"} and res.converged[::2].all()
    assert set(res.message[1::2]) == {"step does not change x"} and not res.converged[1::2].any()


@pytest.mark.parametrize("method", ["lbfgs", "bfgs", "hzcg"])
def test_no_free_parameters(method):
    """A problem with no free parameters ends at its first evaluation, before any phase computes a max-norm of its rows:
    ``max_lane`` returns 0 for an empty row (where ``amax`` raises), which must never be read as a zero gradient."""

    def fun(x, a):
        return a + x.sum(-1)

    res = both(fun, torch.zeros(16, 0, dtype=D), method, args=(torch.ones(16, dtype=D),))
    assert set(res.message) == {"no free parameters"} and res.converged.all()


@pytest.mark.parametrize("method", ["lbfgs", "bfgs", "hzcg"])
def test_registration_on_se3_with_a_shared_scale(method):
    """Rigid registrations on SE(3), with and without a shared x_scale: the phases retract through one batched plus.

    To a tolerance, not bit for bit: the batched exponential of SE(3) rounds differently from one point at a time. HZCG
    often ends "line search failed" at the minimiser there (as single runs do), on a path that this rounding moves:
    its phases are compared with the true poses only (its generators, whose runs can stop elsewhere, by a few
    1e-5, after max_iter, are left out). The two runs of L-BFGS or BFGS stop on a last step below step_tol = 1e-10, and
    rounding can give one of them another iteration, so they agree to a few step_tol, not to step_tol itself.
    """
    gen = torch.Generator().manual_seed(0)
    B = 24
    P = 5 * torch.randn(B, 20, 3, generator=gen, dtype=D) + torch.tensor([10.0, 8.0, -6.0], dtype=D)
    T = piazzi.se3_exp(0.5 * torch.randn(B, 6, generator=gen, dtype=D))
    Q = P @ T[:, :3, :3].mT + T[:, None, :3, 3]

    def fun(X, P, Q):
        r = P @ X[:, :3, :3].mT + X[:, None, :3, 3] - Q
        return 0.5 * r.reshape(len(X), -1).square().sum(-1)

    x0 = torch.eye(4, dtype=D).expand(B, 4, 4).clone()
    scale = torch.tensor([0.1, 0.1, 0.1, 1.0, 1.0, 1.0], dtype=D)
    for x_scale in (None, scale):
        options = {"max_iter": 2000} if method == "hzcg" else {"max_iter": 2000, "step_tol": 1e-10}
        kwargs = {"args": (P, Q), "manifold": piazzi.SE3(), "x_scale": x_scale, "options": options}
        b = piazzi.minimize_batched(fun, x0, method, vectorised=True, **kwargs)
        if method == "hzcg":
            torch.testing.assert_close(b.x, T, atol=1e-6, rtol=0)
            assert set(b.message) <= {"gradient below rounding tolerance", "line search failed"}
            continue
        a = piazzi.minimize_batched(fun, x0, method, vectorised=False, **kwargs)
        assert b.converged.all(), set(b.message)
        torch.testing.assert_close(b.x, T, atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(b.x, a.x, atol=5e-10, rtol=0)


@pytest.mark.parametrize("method", ["lbfgs", "hzcg"])
def test_chunked_calls_and_finished_problems(method):
    """Calls split by max_batch give the same runs, and a problem is evaluated exactly as often as it counts."""
    x0, (a,) = batch(40)
    x0[0] = 1.0  # the minimiser: a zero gradient at x0
    rows = torch.zeros(40, dtype=torch.long)

    def fun(x, a, ids):
        rows.index_add_(0, ids, torch.ones_like(ids))
        return rosenbrock(x, a)

    args = (a, torch.arange(40))
    options = {"max_iter": 300}
    whole = piazzi.minimize_batched(fun, x0, method, args=args, vectorised=True, options=options)
    assert torch.equal(rows, whole.n_fun_grad + whole.n_fun)
    assert whole.message[0] == "gradient is zero" and whole.n_iter[0] == 0
    chunked = piazzi.minimize_batched(fun, x0, method, args=args, vectorised=True, max_batch=7, options=options)
    same_runs(whole, chunked)


def test_deferred_gradients_take_one_backward_per_call():
    """The accepted trials of a call get their gradients from one backward through its graph."""
    calls, backwards = [], []

    class Counted(torch.autograd.Function):
        @staticmethod
        def forward(ctx, loss):
            return loss.clone()

        @staticmethod
        def backward(ctx, grad):
            backwards.append(grad.shape[0])
            return grad

    def fun(x, a):
        calls.append(x.shape[0])
        return Counted.apply(rosenbrock(x, a))

    x0, args = batch(32)
    res = piazzi.minimize_batched(fun, x0, args=args, vectorised=True, options={"max_iter": 300})
    assert res.converged.all()
    assert len(backwards) <= len(calls)
    assert int(res.n_fun_grad.sum() + res.n_fun.sum()) == sum(calls)


@pytest.mark.parametrize(("method", "program"), [("lbfgs", qn.QuasiNewtonPhases), ("hzcg", hz.ConjugateGradientPhases)])
def test_auto_uses_the_phases_from_16_problems(method, program, monkeypatch):
    created = []
    original = program.__init__

    def counted(self, *args, **kwargs):
        created.append(True)
        original(self, *args, **kwargs)

    monkeypatch.setattr(program, "__init__", counted)
    for B, expected in ((15, 0), (16, 1)):
        created.clear()
        x0, args = batch(B)
        piazzi.minimize_batched(rosenbrock, x0, method, args=args, options={"max_iter": 5})
        assert len(created) == expected, B


@pytest.mark.parametrize(("n", "bounds", "expected"), [(4000, (0.0, 0.8), 1), (4001, (0.0, 0.8), 0), (4001, None, 1)])
def test_auto_leaves_large_bounded_problems_to_the_generators(n, bounds, expected, monkeypatch):
    """From about 4,000 variables the phases of L-BFGS-B are slower than the generators."""
    created = []
    original = qn.QuasiNewtonPhases.__init__

    def counted(self, *args, **kwargs):
        created.append(True)
        original(self, *args, **kwargs)

    monkeypatch.setattr(qn.QuasiNewtonPhases, "__init__", counted)
    x0, args = batch(16, n)
    piazzi.minimize_batched(rosenbrock, x0, args=args, bounds=bounds, options={"max_iter": 1})
    assert len(created) == expected


@pytest.mark.parametrize(
    ("kwargs", "reason"),
    [
        ({"callback": lambda info: False}, "a callback"),
        ({"verbose": True}, "a callback or verbose"),
        ({"options": {"value_fun": rosenbrock}}, "a value_fun"),
        ({"x_scale": torch.ones(16, 4, dtype=D)}, "an x_scale per problem"),
    ],
)
def test_runs_the_phases_do_not_cover_are_refused(kwargs, reason):
    x0, args = batch(16)
    with pytest.raises(ValueError, match="vectorised phases do not cover this run") as err:
        piazzi.minimize_batched(rosenbrock, x0, args=args, vectorised=True, **kwargs)
    assert reason in str(err.value)
    with pytest.raises(ValueError, match="vectorised must be"):
        piazzi.minimize_batched(rosenbrock, x0, args=args, vectorised="yes")


def test_a_single_runs_checks_come_first():
    x0, args = batch(16)
    with pytest.raises(ValueError, match="history_size must be at least 1"):
        piazzi.minimize_batched(rosenbrock, x0, args=args, vectorised=True, options={"history_size": 0})
