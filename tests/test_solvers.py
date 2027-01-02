import concurrent.futures
import functools
import multiprocessing
import warnings

import pytest
import torch
from problems import fun_rosenbrock, rosen

import piazzi


def exp_residuals(theta, t, y):
    return theta[0] * torch.exp(-theta[1] * t) - y


@pytest.fixture
def exp_data():
    t = torch.linspace(0, 4, 40, dtype=torch.float64)
    y = 2.5 * torch.exp(-1.3 * t)
    return t, y


def test_lbfgs_rosenbrock():
    x0 = torch.tensor([-1.2, 1.0], dtype=torch.float64)
    res = piazzi.lbfgs(rosen, x0, max_iter=500, step_tol=1e-10)
    assert torch.allclose(res.x, torch.ones(2, dtype=torch.float64), atol=1e-4)
    assert res.n_fun_grad > 0


def test_lbfgs_keeps_shape_aux_and_callback():
    target = torch.arange(6, dtype=torch.float64).reshape(2, 3)

    def fun(x):
        loss = ((x - target) ** 2).sum()
        return loss, {"half": 0.5 * loss}

    seen = []
    res = piazzi.lbfgs(
        fun,
        torch.zeros(2, 3, dtype=torch.float64),
        has_aux=True,
        max_step=10.0,
        callback=lambda info: seen.append(info.iteration),
    )
    assert res.x.shape == (2, 3)
    assert torch.allclose(res.x, target, atol=1e-6)
    assert torch.allclose(res.aux["half"], 0.5 * res.fun)
    assert seen == list(range(res.n_iter))


def test_lbfgs_callback_stop():
    res = piazzi.lbfgs(rosen, torch.tensor([-1.2, 1.0]), max_iter=100, callback=lambda info: True)
    assert res.n_iter == 1 and res.message == "stopped by callback"


@pytest.mark.parametrize("method", ["gn", "lm"])
def test_gauss_newton_exponential_fit(method, exp_data):
    t, y = exp_data
    system = piazzi.residual_model(lambda th: exp_residuals(th, t, y))
    res = piazzi.gauss_newton(system, torch.tensor([1.0, 0.5], dtype=torch.float64), method=method, step_tol=1e-10)
    assert torch.allclose(res.x, torch.tensor([2.5, 1.3], dtype=torch.float64), atol=1e-6)
    assert res.converged, res.message


def test_gauss_newton_linear_one_step():
    A = torch.tensor([[1.0, 2.0], [3.0, 4.0], [5.0, 7.0]], dtype=torch.float64)
    b = torch.tensor([1.0, 0.0, 2.0], dtype=torch.float64)
    system = piazzi.residual_model(lambda x: A @ x - b)
    res = piazzi.gauss_newton(system, torch.zeros(2, dtype=torch.float64), method="gn", max_step=100.0, gn_ridge=0.0)
    expected = torch.linalg.lstsq(A, b).solution
    assert torch.allclose(res.x, expected, atol=1e-10)
    assert res.n_iter <= 2


def test_residual_model_matches_autograd(exp_data):
    t, y = exp_data
    theta = torch.tensor([1.7, 0.9], dtype=torch.float64)
    m = piazzi.residual_model(lambda th: exp_residuals(th, t, y))(theta)
    loss, g, H = m.loss, m.g, m.H
    th = theta.clone().requires_grad_(True)
    ref = 0.5 * (exp_residuals(th, t, y) ** 2).sum()
    (g_ref,) = torch.autograd.grad(ref, th)
    assert torch.allclose(loss, ref.detach())
    assert torch.allclose(g, g_ref)
    assert torch.allclose(H, H.T) and torch.linalg.eigvalsh(H).min() >= 0


def test_lm_float32_objective_value_fun(exp_data):
    t, y = (v.float() for v in exp_data)
    calls = {"value": 0}

    def value_fun(th):
        calls["value"] += 1
        return 0.5 * (exp_residuals(th, t, y) ** 2).sum()

    system = piazzi.residual_model(lambda th: exp_residuals(th, t, y))
    res = piazzi.levenberg_marquardt(system, torch.tensor([1.0, 0.5]), value_fun=value_fun)
    assert res.x.dtype == torch.float32
    assert torch.allclose(res.x, torch.tensor([2.5, 1.3]), atol=1e-3)
    assert calls["value"] == res.n_fun


def test_bad_method():
    with pytest.raises(ValueError, match="method must be"):
        piazzi.gauss_newton(lambda x: None, torch.zeros(2), method="dogleg")


# --- Regression tests from the code review of the solvers ----------------------------------


@pytest.mark.parametrize("scale", [1.0, 1e-3, 1e-6, 1e-9])
def test_lbfgs_is_scale_invariant(scale):
    """Absolute thresholds made tiny objectives stall (1e-6) or stop at x0 as converged (1e-9)."""
    x0 = torch.tensor([-1.2, 1.0], dtype=torch.float64)
    res = piazzi.lbfgs(lambda x: scale * rosen(x), x0, max_iter=500, step_tol=1e-9)
    assert res.converged, res.message
    assert torch.allclose(res.x, torch.ones(2, dtype=torch.float64), atol=1e-5)


def test_lbfgs_tiny_gradient_is_not_converged_at_x0():
    target = torch.tensor([3.0, -2.0], dtype=torch.float64)
    res = piazzi.lbfgs(lambda x: 1e-7 * ((x - target) ** 2).sum(), torch.zeros(2, dtype=torch.float64))
    assert res.converged and torch.allclose(res.x, target, atol=1e-6), (res.x, res.message)


def test_lbfgs_stops_on_a_non_finite_gradient():
    # sqrt((x - 1)^2) has a NaN gradient exactly at its minimiser, which the first step hits.
    res = piazzi.lbfgs(lambda x: ((x - 1) ** 2).sqrt().sum(), torch.zeros(1, dtype=torch.float64))
    assert res.message == "gradient is not finite" and res.n_fun_grad == 2 and res.n_fun == 0
    assert res.x.item() == 1.0 and res.fun.item() == 0.0


def test_lbfgs_does_not_repeat_a_failed_steepest_descent_search():
    points = []

    def wrong_gradient(x):  # value 2 |x|^2, but gradient -2 x: every search direction goes uphill
        points.append(x.detach().clone())
        return 3 * (x.detach() ** 2).sum() - (x**2).sum()

    res = piazzi.lbfgs(wrong_gradient, torch.ones(2, dtype=torch.float64))
    assert not res.converged and res.message == "line search failed"
    assert len({tuple(p.tolist()) for p in points}) == len(points)


def test_lbfgs_at_the_minimiser_evaluates_once():
    res = piazzi.lbfgs(rosen, torch.ones(3, dtype=torch.float64))
    assert res.converged and res.message == "gradient is zero" and res.n_fun_grad == 1


@pytest.mark.parametrize("n", [2, 5, 10])
def test_lbfgs_float32_reports_convergence(n):
    x0 = torch.tensor([-1.2, 1.0]).repeat(n // 2) if n % 2 == 0 else torch.zeros(n)
    res = piazzi.lbfgs(rosen, x0, max_iter=1000)
    assert res.converged, res.message
    assert torch.allclose(res.x, torch.ones(n), atol=1e-4)


@pytest.mark.parametrize("solver", ["lbfgs", "gn"])
def test_value_fun_may_return_aux(solver, exp_data):
    t, y = exp_data

    def fun_aux(th):
        r = exp_residuals(th, t, y)
        return 0.5 * (r**2).sum(), {"r0": r[0]}

    x0 = torch.tensor([1.0, 0.5], dtype=torch.float64)
    if solver == "lbfgs":
        res = piazzi.lbfgs(fun_aux, x0, has_aux=True, value_fun=fun_aux, lr=50.0, max_step=100.0, max_iter=500)
    else:
        system = piazzi.residual_model(lambda th: (exp_residuals(th, t, y), {"r0": th[0]}), has_aux=True)
        x0 = torch.tensor([50.0, 10.0], dtype=torch.float64)  # far away: the line search backtracks
        res = piazzi.gauss_newton(system, x0, has_aux=True, method="gn", value_fun=fun_aux, max_step=10.0)
    assert res.n_fun > 0, "the line search never used value_fun"
    assert torch.allclose(res.x, torch.tensor([2.5, 1.3], dtype=torch.float64), atol=1e-4)


@pytest.mark.parametrize("method", ["gn", "lm"])
def test_gauss_newton_copes_with_a_system_that_reuses_its_buffers(method, exp_data):
    t, y = exp_data
    fresh = piazzi.residual_model(lambda th: exp_residuals(th, t, y))
    g_buf, H_buf = torch.empty(2, dtype=torch.float64), torch.empty(2, 2, dtype=torch.float64)

    def buffered(th):
        m = fresh(th)
        g_buf.copy_(m.g)
        H_buf.copy_(m.H)
        return m.loss, g_buf, H_buf

    x0 = torch.tensor([50.0, 10.0], dtype=torch.float64)
    a = piazzi.gauss_newton(fresh, x0, method=method, max_step=10.0, step_tol=1e-10)
    b = piazzi.gauss_newton(buffered, x0, method=method, max_step=10.0, step_tol=1e-10)
    assert torch.equal(a.x, b.x) and a.n_iter == b.n_iter and a.message == b.message


@pytest.mark.parametrize("method", ["gn", "lm"])
def test_gauss_newton_stops_on_non_finite_curvature(method):
    def system(x):
        return (x**2).sum(), 2 * x, torch.full((2, 2), float("nan"), dtype=x.dtype)

    res = piazzi.gauss_newton(system, torch.ones(2, dtype=torch.float64), method=method)
    assert not res.converged and res.message == "gradient or curvature is not finite"
    assert res.n_system == 1 and res.n_fun == 0


def test_gauss_newton_never_steps_uphill_with_an_indefinite_curvature():
    def system(x):  # f = |x|^2 with a negative-definite "curvature"
        return (x**2).sum(), 2 * x, -torch.eye(2, dtype=x.dtype)

    x0 = torch.tensor([1.0, -2.0], dtype=torch.float64)
    values = []
    res = piazzi.gauss_newton(system, x0, method="gn", callback=lambda info: values.append(info.fun.item()))
    assert all(b <= a for a, b in zip([5.0, *values], values, strict=False)), values
    assert res.fun.item() < 5.0


def test_least_squares_aux_may_hold_non_tensors(exp_data):
    t, y = exp_data

    def fun(th):
        r = exp_residuals(th, t, y)
        return r, {"name": "fit", "n": 3, "worst": r.abs().max(), "nested": [r[0], None]}

    res = piazzi.least_squares(fun, torch.tensor([1.0, 0.5], dtype=torch.float64), has_aux=True)
    assert res.aux["name"] == "fit" and res.aux["n"] == 3 and res.aux["nested"][1] is None
    assert torch.equal(res.aux["worst"], exp_residuals(res.x, t, y).abs().max())


# --- Issue #19: float32 runs that reach a minimiser must report convergence ----------------

FLOAT32_ROSEN_STARTS = {
    # Found among random starts in [-2, 2]: each ended "line search failed twice in a row" at a
    # minimiser accurate to float32 precision. The values are exact float32 numbers.
    "2d": [-1.9106969833374023, -1.3245642185211182],
    "4d": [0.07636308670043945, 0.463409423828125, 1.240753173828125, 1.9203882217407227],
    "10d-local": [  # the local minimum near (-1, 1, ..., 1), f ~ 3.99
        -0.701124906539917,
        1.5627131462097168,
        -0.3598811626434326,
        0.7786250114440918,
        0.3552436828613281,
        0.8509364128112793,
        -0.6796550750732422,
        0.9751427173614502,
        -1.396941900253296,
        0.4517099857330322,
    ],
}


@pytest.mark.parametrize("start", FLOAT32_ROSEN_STARTS, ids=list(FLOAT32_ROSEN_STARTS))
def test_lbfgs_float32_converges_at_the_minimiser(start):
    x0 = torch.tensor(FLOAT32_ROSEN_STARTS[start])
    res = piazzi.lbfgs(rosen, x0, max_iter=3000)
    ref = piazzi.lbfgs(rosen, x0.double(), max_iter=3000, step_tol=1e-12)
    assert res.converged, res.message
    # A minimiser is determined to about sqrt(eps) of the dtype.
    assert torch.allclose(res.x.double(), ref.x, atol=3 * torch.finfo(torch.float32).eps ** 0.5)


# The same residual (P R^T + t), computed in other orders: each rounds differently.
TRANSFORMS = {
    "matmul": lambda P, R, t: P @ R.T + t,
    "einsum": lambda P, R, t: torch.einsum("ij,nj->ni", R, P) + t,
    "transposed": lambda P, R, t: (R @ P.T).T + t,
    "elementwise": lambda P, R, t: (P[:, None, :] * R[None]).sum(-1) + t,
}


def registration(seed, dtype, transform="matmul"):
    """Points ~100 from the origin; data perturbed by +-1e-5 (about an ulp) to mimic how float32
    rounding differs across platforms. The residual is zero up to that rounding."""
    g = torch.Generator().manual_seed(0)
    P = 5 * torch.randn(30, 3, generator=g, dtype=torch.float64) + torch.tensor([100.0, 80.0, -60.0])
    T_true = piazzi.se3_exp(torch.tensor([3.0, -2.0, 5.0, 0.9, -1.2, 0.6], dtype=torch.float64))
    P = P.float() + 1e-5 * torch.randint(-1, 2, P.shape, generator=torch.Generator().manual_seed(seed))
    Q = (P.double() @ T_true[:3, :3].T + T_true[:3, 3]).float()
    P, Q = P.to(dtype), Q.to(dtype)
    apply = TRANSFORMS[transform]
    return (lambda T: (apply(P, T[:3, :3], T[:3, 3]) - Q).reshape(-1)), piazzi.SE3(pivot=P.mean(0)), T_true


# Seeds 0-7, plus those where L-BFGS once ended on a steepest-descent failure after a
# steepest-descent step had succeeded on noise (58, 63, 113, 126, 189), one step short of the
# resolution of x at 32 ulps (185), or on a double failure when backtracked steps at the noise
# floor no longer counted as converged (111, 134, 148, 170; #29).
@pytest.mark.parametrize("seed", [*range(8), 58, 63, 111, 113, 126, 134, 148, 170, 185, 189])
@pytest.mark.parametrize("solver", ["lm", "gn", "lbfgs"])
def test_float32_registration_converges_near_a_zero_residual(solver, seed):
    """Near a zero residual the loss's rounding noise is absolute: the relative noise test cannot
    see it, and LM rejected (L-BFGS failed) every step at the minimiser before #19."""
    residuals, manifold, T_true = registration(seed, torch.float32)
    T0 = torch.eye(4)
    if solver == "lbfgs":
        options = {"max_iter": 2000, "step_tol": 1e-6}
        res = piazzi.minimize(lambda T: 0.5 * residuals(T).square().sum(), T0, manifold=manifold, options=options)
    else:
        res = piazzi.least_squares(residuals, T0, manifold=manifold, method=solver, max_step=1e3)
    assert res.converged, res.message
    torch.testing.assert_close(res.x.double(), T_true, atol=1e-3, rtol=1e-3)


# Each ended "line search failed twice in a row" at the minimiser on macOS arm64 (#131). In the first
# three, the last failed search from the memory left the loss unchanged, with a full step of about
# 100 ulps, more than the resolution of x (test_lbfgs_failed_search_at_a_flat_loss_converges checks
# this deterministically). In the last, a backtracked step at the noise floor added a curvature pair
# made of rounding noise (s.y at 3 % of what the rejected trial implied), and the next step from the
# memory was 3,500 ulps long. Whether a seed fails depends on the platform's rounding: the rate (21 of
# 8,000 runs over four orders, two sums and 1,000 seeds before the fix) is what reproduces, and
# test_float32_registration_sweep_converges checks it on any platform.
@pytest.mark.parametrize(
    ("transform", "seed"), [("einsum", 165), ("transposed", 169), ("elementwise", 13), ("einsum", 827)]
)
def test_float32_registration_converges_near_a_zero_residual_in_any_order(transform, seed):
    res, T_true = lbfgs_registration(seed, transform)
    assert res.converged, res.message
    torch.testing.assert_close(res.x.double(), T_true, atol=1e-3, rtol=1e-3)


def lbfgs_registration(seed, transform):
    residuals, manifold, T_true = registration(seed, torch.float32, transform)
    options = {"max_iter": 2000, "step_tol": 1e-6}
    res = piazzi.minimize(lambda T: 0.5 * residuals(T).square().sum(), torch.eye(4), manifold=manifold, options=options)
    return res, T_true


# The orders of TRANSFORMS, for a batch of poses (k, 3, 3) and (k, 3) and point sets (k, 30, 3).
BATCHED_TRANSFORMS = {
    "matmul": lambda P, R, t: P @ R.mT + t[:, None],
    "einsum": lambda P, R, t: torch.einsum("kij,knj->kni", R, P) + t[:, None],
    "transposed": lambda P, R, t: (R @ P.mT).mT + t[:, None],
    "elementwise": lambda P, R, t: (P[:, :, None, :] * R[:, None]).sum(-1) + t[:, None],
}


SWEEP_OPTIONS = {"max_iter": 2000, "step_tol": 1e-6}


def sweep_failures(transform, seeds=range(1000), options=None):
    """The runs of one order, as one batched minimisation: what went wrong in those not at the minimiser.

    Each problem is ``registration(seed)``'s, but all share one pivot (``SE3`` takes one), the mean of the points
    before the perturbation: the problems are those of the single runs up to that ulp-sized change of the pivot.
    ``options`` are those of :func:`piazzi.minimize_batched` (default :data:`SWEEP_OPTIONS`).
    """
    seeds = list(seeds)
    g = torch.Generator().manual_seed(0)
    P0 = 5 * torch.randn(30, 3, generator=g, dtype=torch.float64) + torch.tensor([100.0, 80.0, -60.0])
    T_true = piazzi.se3_exp(torch.tensor([3.0, -2.0, 5.0, 0.9, -1.2, 0.6], dtype=torch.float64))
    P = torch.stack(
        [P0.float() + 1e-5 * torch.randint(-1, 2, P0.shape, generator=torch.Generator().manual_seed(s)) for s in seeds]
    )
    Q = (P.double() @ T_true[:3, :3].T + T_true[:3, 3]).float()
    apply = BATCHED_TRANSFORMS[transform]

    def loss(T, P, Q):
        r = apply(P, T[:, :3, :3], T[:, :3, 3]) - Q
        return 0.5 * r.reshape(len(T), -1).square().sum(-1)

    x0 = torch.eye(4).expand(len(P), 4, 4).clone()
    with warnings.catch_warnings():  # pytest's filterwarnings = ["error"] does not reach the workers
        warnings.simplefilter("error")
        res = piazzi.minimize_batched(
            loss,
            x0,
            args=(P, Q),
            manifold=piazzi.SE3(pivot=P0.float().mean(0)),
            vectorised=True,
            options=SWEEP_OPTIONS if options is None else options,
        )
    error = (res.x.double() - T_true).abs().amax((-2, -1))
    bad = torch.nonzero(~(res.converged & (error <= 1e-3))).flatten().tolist()
    return [(transform, seeds[i], res.message[i], f"{error[i]:.1e}") for i in bad]


def sweep_failures_in_one_thread(transform, options=None):
    """:func:`sweep_failures` in a worker of the slow sweep: one order per process, the pool is the parallelism."""
    torch.set_num_threads(1)
    return sweep_failures(transform, options=options)


@pytest.mark.slow
@pytest.mark.parametrize("options", [SWEEP_OPTIONS, {"max_iter": 2000}], ids=["step_tol", "default"])
def test_float32_registration_sweep_converges(options):
    """The rate behind #131, on any platform: 1,000 seeds for each order of computing the residual, each order one
    batched run of 1,000 problems (``minimize_batched``, about 4 minutes of CPU, one process per order, against 9 for
    the runs one at a time). Before the fix, 12 of these 4,000 runs ended "line search failed" at the minimiser on
    macOS arm64 when run one at a time (at least one per order), and 1 after the first half of it (the failed-search
    verdict, without skipping noise-made curvature pairs). Batched, with both halves of the fix taken out, 15 of them
    do on macOS arm64 (seeds 446, 496, 654 and 899 "line search failed twice in a row" at the minimiser, and 377 at
    max_iter far from it, in three of the four orders): the batch fails other seeds than the single runs did (it shares
    one pivot, from which each single run's differs by an ulp, and rounds its reductions in its own way), at the
    same rate. The seed-targeted tests above keep the single-problem
    path. A converged run must also be at the minimiser. The sweep runs the vectorised phases, which retract on SE(3)
    with one batched ``plus`` and round in their own way: in that rounding seed 397 (three orders) and 795
    ("elementwise") ended "line search failed twice in a row" at the minimiser, after a step from a curvature history
    inflated by rounding noise, until a failed search with a last trial below ``step_tol``, whose slope predicted
    more than the noise where the loss did not move, counted as convergence (#198). The sweep runs both with
    ``step_tol=1e-6`` and with the default options, where ``step_tol`` is off (#130): there those rules take the
    built-in relative step instead, without which 17 of these 4,000 runs ended "line search failed twice in a row" at
    the minimiser on macOS arm64 (#209), and 8 on Linux x86-64 (2 per order, with PyTorch 2.15's CPU wheel)."""
    context = multiprocessing.get_context("spawn")  # fork is unsafe once torch has started its threads
    with concurrent.futures.ProcessPoolExecutor(len(TRANSFORMS), mp_context=context) as pool:
        sweep = functools.partial(sweep_failures_in_one_thread, options=options)
        failures = [f for found in pool.map(sweep, TRANSFORMS) for f in found]
    assert not failures, failures


def test_failed_search_verdict_trusts_a_slope_the_loss_did_not_show():
    """A failed search whose last trial is below step_tol and flat is a minimiser when the full step barely moved x
    (#131) or when its slope predicted a decrease above the noise that the loss did not show: a gradient made of
    rounding noise, from a memory inflated by it (#198). That holds for a loss of either sign, and a last trial that
    predicts nothing (a step of 0) shows no such thing (MGH17 from start 1 with strong Wolfe)."""
    from piazzi._lbfgs import search_verdict

    def verdict(f, *, last_small=True, near=False, last_pred=1e-13):
        t = torch.tensor
        return int(
            search_verdict(
                t(False),
                t(f),
                t(f),
                t(1e-15),
                t(False),
                t(1e-6),
                t(last_small),
                t(near),
                t(last_pred, dtype=torch.float64),
            )
        )

    for f in (8.9e-10, -3.0, 1e-12):  # near zero, negative: the rule does not look at the loss's size or sign
        assert verdict(f) == 2
    assert verdict(8.9e-10, last_pred=0.0) == 0  # the last trial predicted nothing
    assert verdict(8.9e-10, last_pred=0.0, near=True) == 2  # the rule of #131
    assert verdict(8.9e-10, last_small=False) == 0  # a last trial above step_tol is a failure
    assert verdict(8.9e-10, last_pred=1e-16) == 0  # a decrease within the noise says nothing


class _Floored(torch.autograd.Function):
    """``max(q, floor)``, with the gradient of ``q`` everywhere: where the loss is flat, the
    gradient is small but not zero, as at a noise floor near a zero residual."""

    @staticmethod
    def forward(ctx, q, floor):
        return torch.maximum(q, floor)

    @staticmethod
    def backward(ctx, grad):
        return grad, None


def test_lbfgs_failed_search_at_a_flat_loss_converges():
    """Once the loss is flat (exactly 1e-9 within about 250 ulps of the minimiser), every trial of
    the search from the memory leaves it unchanged and fails Armijo by less than an ulp of the loss.
    The full step (the distance to the minimiser) is within NEAR_ULPS, the last trial below step_tol:
    had the trial passed, the step would have counted as converged, so the failure must too (#131). (From other
    starts the run can land where the gradient is zero or x cannot move, and end by another rule.)"""
    a, m = torch.tensor([1.0, 100.0]), torch.tensor([1.0, 2.0])
    floor = torch.tensor(1e-9)

    def fun(x):
        return _Floored.apply(0.5 * (a * (x - m) ** 2).sum(), floor)

    res = piazzi.lbfgs(fun, torch.tensor([0.5, 1.0]), max_iter=500, step_tol=1e-6)
    assert res.converged and res.message == "step below step_tol", res.message
    assert res.fun.item() == floor.item()
    torch.testing.assert_close(res.x, m, atol=1e-4, rtol=0)


def test_lbfgs_failed_search_needs_a_finite_full_step():
    """As above, with the loss NaN within 1e-6 of the minimiser, where the full step of the failed
    search lands: a non-finite trial estimates no distance, so the failure is no convergence (review
    of #132; Gauss-Newton has the same rule, test_resolution_rule_needs_a_finite_trial_value)."""
    a, m = torch.tensor([1.0, 100.0]), torch.tensor([1.0, 2.0])
    floor = torch.tensor(1e-9)

    def fun(x):
        loss = _Floored.apply(0.5 * (a * (x - m) ** 2).sum(), floor)
        return torch.where((x[0] - m[0]).abs() < 1e-6, torch.nan, loss)

    res = piazzi.lbfgs(fun, torch.tensor([0.5, 1.0]), max_iter=500, step_tol=1e-6)
    assert not res.converged and res.message == "line search failed twice in a row", res.message


def _hash_noise(x):
    """Pseudo-random values in [-1, 1) from the bits of ``x`` (float32): integer arithmetic only, so
    that they are the same on every platform, unlike real rounding noise."""
    h = (x.detach().view(torch.int32).to(torch.int64) * 2654435761 + 40503) % 4294967296
    h = (h ^ (h >> 15)) * 2246822519 % 4294967296
    return (h.to(torch.float64) / 2147483648.0 - 1.0).to(x.dtype)


def noisy_floored_quadratic(a, m, floor, amplitude):
    """``max(q, floor)`` for ``q = 0.5 * sum(a (x - m)^2)`` (summed in a fixed order), whose gradient
    has deterministic noise of size ``amplitude`` added: a noise floor that does not depend on how the
    platform rounds."""

    class Noisy(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x):
            ctx.save_for_backward(x)
            terms, q = 0.5 * a * (x - m) ** 2, torch.zeros((), dtype=x.dtype)
            for term in terms:
                q = q + term
            return torch.maximum(q, floor)

        @staticmethod
        def backward(ctx, grad):
            (x,) = ctx.saved_tensors
            return grad * (a * (x - m) + amplitude * _hash_noise(x))

    return Noisy.apply


@pytest.mark.parametrize(("n", "amplitude"), [(3, 3e-4), (6, 1e-4)])
def test_lbfgs_skips_curvature_pairs_made_of_noise(n, amplitude):
    """At the noise floor, a backtracked step can keep a curvature pair whose gradient change is
    noise; it inflated the inverse Hessian, the next step from the memory was far too long and failed,
    and the run ended "line search failed twice in a row" at the minimiser (#131). Such a pair is far
    below the curvature that the rejected first trial implies, and is now skipped."""
    g = torch.Generator().manual_seed(9)
    a, m = 1 + 99 * torch.rand(n, generator=g), 1 + torch.rand(n, generator=g)
    fun = noisy_floored_quadratic(a, m, torch.tensor(1e-10), amplitude)
    res = piazzi.lbfgs(fun, torch.zeros(n), max_iter=500, step_tol=1e-6)
    assert res.converged, res.message
    torch.testing.assert_close(res.x, m, atol=1e-5, rtol=0)


def test_lbfgs_keeps_curvature_pairs_after_a_non_finite_trial():
    """A full step that lands beyond a log barrier (NaN) bounds no curvature: the pair of the step it
    is cut back to must be kept, or the memory goes stale and the run slows down (review of #132: 245
    evaluations instead of 170 here)."""
    n = 20
    g = torch.Generator().manual_seed(n)
    w = 100 * (1 + torch.rand(n, generator=g, dtype=torch.float64))
    x0 = -3 * torch.rand(n, generator=g, dtype=torch.float64)
    # With a step cap of 1, the size of the variables: without one the steps land beyond the barrier so often that
    # the run takes about 300 evaluations with or without the pair.
    res = piazzi.lbfgs(lambda x: -(w * x).sum() - torch.log(1 - x).sum(), x0, max_iter=500, max_step=1.0)
    assert res.converged, res.message
    torch.testing.assert_close(res.x, 1 - 1 / w, atol=1e-5, rtol=0)
    assert res.n_fun_grad + res.n_fun <= 200, (res.n_fun_grad, res.n_fun)


def pinned_quadratic(x0, minimum, penalty):
    """A (loss, g, H) system for 0.5 |x - minimum|^2, except that the loss gets ``penalty``
    added anywhere but at ``x0``: every step is then rejected, as at a noise floor."""

    def system(x):
        r = x - minimum
        loss = 0.5 * (r * r).sum() + (0.0 if torch.equal(x, x0) else penalty)
        return torch.as_tensor(loss, dtype=x.dtype), r, torch.eye(x.numel(), dtype=x.dtype)

    return system


@pytest.mark.parametrize("method", ["gn", "lm"])
def test_resolution_rule_measures_each_parameter_at_its_own_scale(method):
    """With a large parameter next to a small one, a step that is tiny next to max|x| can still
    move the small one: the run must not report convergence (review of #25)."""
    x0 = torch.tensor([1e4, 1.0])
    system = pinned_quadratic(x0, torch.tensor([1e4, 1.001]), penalty=1.0)
    res = piazzi.gauss_newton(system, x0, method=method)
    assert not res.converged, res.message


def test_resolution_rule_ignores_heavily_damped_lm_trials():
    """With heavy damping the first trial is tiny however far the minimiser is: the undamped
    Gauss-Newton step must be checked before reporting convergence (review of #25)."""
    x0 = torch.tensor([1.0, 1.0], dtype=torch.float64)
    system = pinned_quadratic(x0, torch.tensor([2.0, 2.0], dtype=torch.float64), penalty=1.0)
    # tau = 1e15: the first trial moves x by ~1e-15, a few ulps. Two rejections keep the trials
    # above half an ulp, so that x does move (a zero step is another matter: step_tol).
    res = piazzi.gauss_newton(system, x0, method="lm", tau=1e15, max_rejections=2)
    assert not res.converged and res.message == "too many rejected steps in a row", res.message


@pytest.mark.parametrize("method", ["gn", "lm"])
def test_resolution_rule_needs_a_finite_trial_value(method):
    """A step that leaves x unmoved but lands on a NaN must not count as convergence."""
    x0 = torch.tensor([1.0, 1.0], dtype=torch.float64)
    minimum = x0 + 2 * torch.finfo(torch.float64).eps
    system = pinned_quadratic(x0, minimum, penalty=float("nan"))
    # Judge the first (full) step alone: no backtracking, a single rejection.
    res = piazzi.gauss_newton(system, x0, method=method, max_backtracks=0, max_rejections=1)
    assert not res.converged, res.message


def test_float32_zero_valued_parameter_converges():
    """An offset whose true value is 0 has no scale of its own: without a floor on the entry
    scale, the resolution rule could never fire (review of #25)."""
    g = torch.Generator().manual_seed(1)
    t = torch.linspace(0, 4, 40)
    a, b = 1 + 3 * torch.rand(1, generator=g).item(), 0.5 + torch.rand(1, generator=g).item()
    y = a * torch.exp(-b * t)  # a zero residual at (a, b, 0)
    res = piazzi.least_squares(lambda th: th[0] * torch.exp(-th[1] * t) + th[2] - y, torch.tensor([1.0, 1.0, 0.5]))
    assert res.converged, res.message
    assert abs(res.x[0].item() - a) < 1e-3 * a and abs(res.x[2].item()) < 1e-3


def scripted(values, gradients):
    """An objective whose value and gradient at the k-th call are values[k] and gradients[k],
    wherever it is evaluated: it scripts the line search's decisions exactly."""
    calls = []

    def fun(x):
        k = min(len(calls), len(values) - 1)
        calls.append(k)
        g = torch.tensor(gradients[k], dtype=x.dtype)
        return values[k] + (g * (x - x.detach())).sum()

    return fun


def test_lbfgs_stall_verdict_does_not_survive_real_progress(monkeypatch):
    """A failed step from memory may show a minimiser, and that verdict is kept for a later
    steepest-descent failure, but only near where it was given (review of #25)."""
    monkeypatch.setattr("piazzi._line_search.unmoved", lambda *args: True)  # every step from memory "unmoved"
    values = [10.0, 5.0] + [6.0] * 11 + [1.0] + [2.0] * 11
    gradients = [[1.0, 0.0], [0.5, 0.0]] + [[0.5, 0.0]] * 11 + [[0.5, 1.0]] + [[0.5, 1.0]] * 11
    # 0: x0. 1: steepest step, accepted (a curvature pair). 2-12: a step from memory and its
    # backtracks fail: verdict. 13: the steepest-descent retry moves x by 0.5 and is accepted,
    # real progress; its pair is dropped. 14-24: the next steepest-descent search fails.
    res = piazzi.lbfgs(scripted(values, gradients), torch.zeros(2, dtype=torch.float64))
    assert res.message == "line search failed" and not res.converged, res.message


# --- Issue #29: a step shortened by damping or backtracking is not convergence -------------


def test_heavy_lm_damping_does_not_stop_the_run_at_x0():
    """With tau = 1e6 the first steps are ~1e-7: short, but only because of the damping."""
    x0 = torch.tensor([-1.2, 1.0], dtype=torch.float64)
    res = piazzi.least_squares(fun_rosenbrock, x0, tau=1e6)
    assert res.converged, res.message
    assert torch.allclose(res.x, torch.ones(2, dtype=torch.float64), atol=1e-6), res.x


def test_lm_step_that_cannot_move_x_is_not_convergence():
    """With tau = 1e20 the trial step rounds away entirely: x + d == x, which used to be accepted
    as a step below step_tol (or a decrease below rounding noise) at x0."""
    x0 = torch.tensor([-1.2, 1.0], dtype=torch.float64)
    res = piazzi.least_squares(fun_rosenbrock, x0, tau=1e20)
    assert not res.converged and torch.equal(res.x, x0), res.message


def test_gauss_newton_backtracking_to_no_step_is_not_convergence():
    """Backtracking until the step no longer changes x used to accept that step as converged."""
    x0 = torch.tensor([1.0, 1.0], dtype=torch.float64)
    system = pinned_quadratic(x0, torch.tensor([2.0, 2.0], dtype=torch.float64), penalty=1.0)
    res = piazzi.gauss_newton(system, x0, method="gn", max_backtracks=80)
    assert not res.converged and res.message == "line search failed", res.message


def test_lbfgs_backtracked_step_below_step_tol_is_not_convergence():
    """A step from memory of length 1 accepted after backtracking to t ~ 2e-6, with a real
    decrease: the accepted step is below step_tol, the distance to the minimiser is not."""
    values = [10.0, 5.0] + [6.0] * 6 + [4.0] + [4.5] * 30
    gradients = [[1.0, 0.0]] + [[0.5, 0.0]] * 38
    # 0: x0. 1: a steepest step, accepted (a curvature pair). 2-7: the step from memory (length 1)
    # and five backtracks fail. 8: t ~ 1.7e-6 decreases the loss by 1: accepted. Then every
    # trial fails, so the run must end on a failed line search, not on step_tol.
    res = piazzi.lbfgs(scripted(values, gradients), torch.zeros(2, dtype=torch.float64))
    assert not res.converged and res.message != "step below step_tol", res.message


def test_heavy_lm_damping_with_no_gauss_newton_descent_step_is_not_convergence():
    """With an indefinite curvature the Gauss-Newton step may not descend: then there is no
    estimate of the distance to the minimiser, and a tiny damped step is no convergence."""
    minimum = torch.tensor([1.0, -1.0], dtype=torch.float64)
    H = torch.tensor([[1.0, 2.0], [2.0, 1.0]], dtype=torch.float64)  # eigenvalues 3 and -1

    def system(x):  # loss 0.5 |x - minimum|^2; the gradient lies along H's negative eigenvector
        r = x - minimum
        return 0.5 * (r * r).sum(), r, H

    x0 = torch.zeros(2, dtype=torch.float64)
    res = piazzi.gauss_newton(system, x0, method="lm", tau=1e6)
    assert not (res.converged and torch.allclose(res.x, x0, atol=1e-3)), (res.message, res.x)


def test_lbfgs_full_step_far_beyond_float_noise_is_not_convergence():
    """Near x ~ 1000 in float32, a full step of 0.3 (~2500 ulps) is real distance, although it
    is within sqrt(eps) of x; backtracked to below step_tol, it must not count as converged."""
    values = [10.0, 5.0] + [6.0] * 5 + [4.0] + [4.5] * 30
    gradients = [[1.0, 0.0]] + [[0.3 / 1.3, 0.0]] * 37
    # 0: x0. 1: a steepest step, accepted; the curvature pair makes the next step from memory
    # 0.3 long. 2-6: it fails at t = 1, 0.1, ..., 1e-4. 7: t = 1e-5 (a step of 3e-6) decreases
    # the loss by 1: accepted. Then every trial fails.
    res = piazzi.lbfgs(scripted(values, gradients), torch.tensor([1000.0, 0.0]))
    assert not res.converged and res.message != "step below step_tol", res.message


def test_gauss_newton_flat_backtracked_trial_ends_the_line_search():
    """A loss that is flat (to rounding) for tiny steps and much higher for larger ones: the line
    search used to accept a flat backtracked trial, then repeat the same search until max_iter."""
    x0 = torch.tensor([1.0, 1.0], dtype=torch.float64)
    minimum = torch.tensor([2.0, 2.0], dtype=torch.float64)

    def system(x):
        r = x - minimum
        smooth = 0.5 * (r * r).sum()
        loss = torch.round(smooth * 1e3) / 1e3 + (1e3 if (x - x0).abs().max() > 1e-6 else 0.0)
        return loss, r, torch.eye(2, dtype=torch.float64)

    res = piazzi.gauss_newton(system, x0, method="gn", max_backtracks=30)
    assert not res.converged and res.message == "line search failed" and res.n_iter == 1, res


def test_large_gn_ridge_step_is_no_distance_estimate():
    """With gn_ridge = 1e12 the Gauss-Newton step is ~1e-11 long: that says nothing about the
    distance to the minimiser, so neither step_tol nor the resolution of x may count it as
    convergence (the run creeps along until max_iter instead)."""
    x0 = torch.tensor([-1.2, 1.0], dtype=torch.float64)
    res = piazzi.least_squares(fun_rosenbrock, x0, method="gn", gn_ridge=1e12, max_iter=20)
    assert not res.converged, res.message


# Not fixed (#224): every local test of the end of a run that does not change when the loss is multiplied by a
# constant shows this point as nearer a minimiser than a float32 zero-residual fit at its noise floor, which must stay
# converged at any loss scale (test_float32_registration_converges_at_any_loss_scale). A check of the gradient against
# a loss of unit size fixed it, and turned registrations with a loss 1,000 times larger into failures.
@pytest.mark.xfail(reason="float32 far start reported as a minimiser: #210, left to #224", strict=False)
@pytest.mark.parametrize("batched", [False, True])
@pytest.mark.parametrize("method", ["lbfgs", "bfgs"])
def test_float32_far_start_is_not_reported_as_a_minimiser(method, batched):
    """From (-1200, 1000) float32 cannot follow Rosenbrock's valley: the line search fails at a loss of 1,000 and the
    loss cannot show any decrease. That is not a minimiser (#210)."""
    start = torch.tensor([-1200.0, 1000.0])
    if batched:
        rows = lambda x: 100 * (x[..., 1] - x[..., 0] ** 2) ** 2 + (1 - x[..., 0]) ** 2  # noqa: E731
        batch = piazzi.minimize_batched(rows, start[None].clone(), method=method, options={"max_iter": 3000})
        converged, fun, message = bool(batch.converged[0]), batch.fun[0].item(), batch.message[0]
    else:
        res = getattr(piazzi, method)(rosen, start.clone(), max_iter=3000)
        converged, fun, message = res.converged, res.fun.item(), res.message
    assert not converged or fun < 1e-3, (message, fun)


@pytest.mark.parametrize("method", ["lbfgs", "bfgs"])
def test_far_start_converges_in_float64(method):
    """The start of test_float32_far_start_is_not_reported_as_a_minimiser is no problem in float64."""
    res = getattr(piazzi, method)(rosen, torch.tensor([-1200.0, 1000.0], dtype=torch.float64), max_iter=5000)
    assert res.converged and res.fun.item() < 1e-12, (res.message, res.fun.item())


@pytest.mark.parametrize("scale", [1e3, 1e9])
@pytest.mark.parametrize("seed", [0, 1, 148])
def test_float32_registration_converges_at_any_loss_scale(seed, scale):
    """The rules that end a run at a float32 noise floor must not depend on the units of the loss: a zero-residual
    registration whose loss is multiplied by a constant still converges (a check of the gradient against a loss of
    unit size, tried for #210, failed every such run with a loss 1,000 times larger)."""
    residuals, manifold, T_true = registration(seed, torch.float32)
    res = piazzi.minimize(
        lambda T: scale * 0.5 * residuals(T).square().sum(), torch.eye(4), manifold=manifold, options={"max_iter": 2000}
    )
    assert res.converged, res.message
    torch.testing.assert_close(res.x.double(), T_true, atol=1e-3, rtol=1e-3)
