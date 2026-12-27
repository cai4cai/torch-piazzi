"""HZCG: the original Hager-Zhang recurrence, numerical behaviour and solver contracts.

The exact-line-search quadratic test uses the equivalence to linear CG; the descent
bound is Theorem 2.1 of Hager and Zhang (2005), SIAM J. Optim. 16, 170-192.
SciPy's nonlinear CG is a different recurrence and is compared at the solution only.
"""

import weakref
from collections import namedtuple

import pytest
import torch
from problems import rosen
from test_bfgs import ill_conditioned_quadratic

import piazzi
from piazzi import _hzcg
from piazzi._hzcg import _direction

SEARCHES = ["hager_zhang", "strong_wolfe"]
DTYPES = [torch.float32, torch.float64]


def test_original_coefficient_and_lower_safeguard():
    # Exact rational example: d.y=11/2, y.g_new=1, y.y=13/2, d.g_new=1/2,
    # hence beta=-4/121 in the original Hager-Zhang formula.
    g = torch.tensor([1.0, 2.0], dtype=torch.float64)
    direction, conjugate = _direction(g, torch.tensor([0.5, -0.5], dtype=g.dtype), -g, 0.01)
    assert conjugate
    torch.testing.assert_close(direction, torch.tensor([-113 / 242, 137 / 242], dtype=g.dtype))
    # In one dimension beta_raw=-0.1, while eta_k=-0.01; the lower safeguard is active.
    g = torch.tensor([10000.0], dtype=torch.float64)
    direction, conjugate = _direction(g, -0.1 * g, -g, 0.01)
    assert conjugate
    torch.testing.assert_close(direction, torch.tensor([1100.0], dtype=g.dtype))


@pytest.mark.parametrize("n", [2, 5, 10])
def test_exact_line_search_recovers_linear_conjugate_gradients(n):
    weights = torch.linspace(1, 4, n, dtype=torch.float64)
    x = torch.arange(1, n + 1, dtype=torch.float64)
    g = weights * x
    d = -g
    for _ in range(n):
        step = -(g @ d) / (d @ (weights * d))
        x = x + step * d
        g_new = weights * x
        d, _ = _direction(g, g_new, d, 0.01)
        g = g_new
    torch.testing.assert_close(x, torch.zeros_like(x), rtol=0, atol=1e-10)


@pytest.mark.parametrize("seed", range(10))
@pytest.mark.parametrize("dtype", DTYPES)
def test_hager_zhang_direction_satisfies_sufficient_descent(seed, dtype):
    generator = torch.Generator().manual_seed(seed)
    g = torch.randn(8, dtype=dtype, generator=generator)
    d = -g
    g_new = g + torch.linspace(0.2, 2, 8, dtype=dtype) * d
    direction, _ = _direction(g, g_new, d, 0.01)
    assert (g_new @ direction).item() <= -(7 / 8) * (g_new @ g_new).item()


@pytest.mark.parametrize("dtype", DTYPES)
def test_degenerate_curvature_restarts(dtype):
    g = torch.tensor([1.0, -2.0], dtype=dtype)
    direction, conjugate = _direction(g, g, -g, 0.01)
    assert not conjugate and torch.equal(direction, -g)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("line_search", SEARCHES)
def test_rosenbrock(dtype, line_search):
    result = piazzi.hzcg(rosen, torch.tensor([-1.2, 1.0], dtype=dtype), line_search=line_search, max_iter=500)
    assert result.converged, result.message
    torch.testing.assert_close(result.x, torch.ones(2, dtype=dtype), atol=1e-4, rtol=0)
    gradient = torch.autograd.functional.jacobian(rosen, result.x)
    # The Hessian's entries are about 1e3: in float32, one ulp of x changes the gradient by up to 1e-4.
    assert gradient.abs().max() <= (1e-4 if dtype == torch.float32 else 1e-5)


@pytest.mark.parametrize("line_search", SEARCHES)
def test_ill_conditioned_quadratic_matches_scipy(line_search):
    scipy = pytest.importorskip("scipy.optimize")
    fun, target = ill_conditioned_quadratic(8)
    x0 = torch.zeros_like(target)
    result = piazzi.hzcg(fun, x0, line_search=line_search, max_iter=1000, max_step=float("inf"), gtol=1e-7)
    reference = scipy.minimize(
        lambda x: fun(torch.from_numpy(x)).item(),
        x0.numpy(),
        jac=lambda x: torch.autograd.functional.jacobian(fun, torch.from_numpy(x)).numpy(),
        method="CG",
        options={"gtol": 1e-7, "maxiter": 1000},
    )
    assert result.converged, result.message
    torch.testing.assert_close(result.x, target, atol=1e-6, rtol=0)
    torch.testing.assert_close(result.x, torch.from_numpy(reference.x), atol=1e-6, rtol=0)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("line_search", SEARCHES)
def test_ill_conditioned_diagonal_quadratic(dtype, line_search):
    weights = torch.logspace(0, 3, 20, dtype=dtype)
    target = torch.linspace(-1, 1, 20, dtype=dtype)
    tolerance = 1e-4 if dtype == torch.float32 else 1e-8
    result = piazzi.hzcg(
        lambda x: 0.5 * (weights * (x - target).square()).sum(),
        torch.zeros_like(target),
        gtol=tolerance,
        max_iter=1000,
        line_search=line_search,
    )
    assert result.converged, result.message
    assert (weights * (result.x - target)).abs().max() <= tolerance
    torch.testing.assert_close(result.x, target, rtol=0, atol=tolerance)


@pytest.mark.parametrize("scale", [1e-9, 1.0, 1e9])
@pytest.mark.parametrize("line_search", SEARCHES)
def test_rescaled_objective_with_rescaled_gradient_tolerance(scale, line_search):
    result = piazzi.hzcg(
        lambda x: scale * rosen(x),
        torch.tensor([-1.2, 1.0], dtype=torch.float64),
        gtol=scale * 1e-6,
        line_search=line_search,
        max_iter=1000,
    )
    assert result.converged, result.message
    torch.testing.assert_close(result.x, torch.ones(2, dtype=torch.float64), atol=1e-5, rtol=0)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("line_search", SEARCHES)
@pytest.mark.parametrize("scale", [1e-9, 1.0, 1e9])
def test_default_stopping_is_relative_to_the_objective(dtype, line_search, scale):
    result = piazzi.hzcg(
        lambda x: scale * rosen(x), torch.tensor([-1.2, 1.0], dtype=dtype), line_search=line_search, max_iter=500
    )
    assert result.converged and result.n_iter > 0, result.message
    torch.testing.assert_close(
        result.x, torch.ones_like(result.x), atol=1e-4 if dtype == torch.float32 else 1e-10, rtol=0
    )


@pytest.mark.parametrize("line_search", SEARCHES)
@pytest.mark.parametrize(("cap", "message"), [(1.0, "function change below ftol"), (1e-8, "max_iter reached")])
def test_small_loss_change_in_a_flat_direction_does_not_certify_convergence(line_search, cap, message):
    result = piazzi.hzcg(
        lambda x: 1 + 1e-6 * (x - 1).square().sum(),
        torch.zeros(1, dtype=torch.float64),
        line_search=line_search,
        ftol=1e-8,
        gtol=0,
        max_step=cap,
        max_backtracks=0,
        max_iter=1,
    )
    assert result.n_iter == 1 and result.x.item() < 0.01
    assert not result.converged and result.message == message


def test_large_gradient_reduction_does_not_certify_a_large_move():
    x0 = torch.tensor([1.0, 0.0], dtype=torch.float64)
    result = piazzi.hzcg(
        lambda x: 0.5 * (1e18 * x[0].square() + (x[1] - 1).square()),
        x0,
        max_iter=1,
        max_step=float("inf"),
    )
    assert result.x[0] == 0 and result.x[1] < 0.01
    assert not result.converged and result.message == "max_iter reached"


@pytest.mark.parametrize("solver", [piazzi.hzcg, piazzi.lbfgs])
def test_namedtuple_aux_keeps_its_type_and_is_detached(solver):
    aux_type = namedtuple("Aux", "point loss")

    def fun(x):
        loss = (x - 2).square().sum()
        return loss, aux_type(x, loss)

    res = solver(fun, torch.zeros(2, dtype=torch.float64), has_aux=True)
    assert isinstance(res.aux, aux_type)
    torch.testing.assert_close(res.aux.point, res.x)
    assert not res.aux.point.requires_grad and not res.aux.loss.requires_grad


@pytest.mark.parametrize("line_search", SEARCHES)
def test_counts_callback_and_no_repeated_evaluations(line_search):
    points, seen, graphs = [], [], []

    def fun(x):
        points.append(tuple(x.detach().tolist()))
        assert all(ref() is None for ref in graphs)
        loss = rosen(x)
        graphs.append(weakref.ref(loss))
        return loss

    def callback(info):
        seen.append(info)
        assert info.n_fun_grad == len(points)
        return len(seen) == 5

    result = piazzi.minimize(
        fun,
        torch.tensor([-1.2, 1.0], dtype=torch.float64),
        "hzcg",
        callback=callback,
        options={"line_search": line_search},
    )
    assert result.message == "stopped by callback" and result.n_iter == len(seen) == 5
    assert result.n_fun_grad == len(points) == len(set(points))
    assert result.n_fun == result.n_system == 0


@pytest.mark.parametrize("line_search", SEARCHES)
def test_failed_conjugate_search_restarts_and_recovers(line_search, monkeypatch):
    search = _hzcg.curvature_steps
    calls, infos = [], []

    def fail_second_search(*args):
        calls.append(1)
        trial = yield from search(*args)
        return (*trial[:-1], False) if len(calls) == 2 else trial

    monkeypatch.setattr(_hzcg, "curvature_steps", fail_second_search)
    result = piazzi.hzcg(
        rosen,
        torch.tensor([-1.2, 1.0], dtype=torch.float64),
        line_search=line_search,
        callback=infos.append,
        max_iter=500,
    )
    assert not infos[1].accepted and torch.equal(infos[1].x, infos[0].x)
    assert infos[2].accepted and result.converged
    torch.testing.assert_close(result.x, torch.ones(2, dtype=torch.float64), atol=1e-4, rtol=0)


@pytest.mark.parametrize("line_search", SEARCHES)
def test_failed_search_is_not_convergence_even_with_loose_step_tolerances(line_search):
    seen = []
    result = piazzi.hzcg(
        lambda x: torch.where(x == 0, -x, torch.full_like(x, float("nan"))).sum(),
        torch.zeros(1, dtype=torch.float64),
        line_search=line_search,
        max_backtracks=2,
        ftol=2,
        xtol=2,
        callback=seen.append,
    )
    assert not result.converged and result.message == "line search failed"
    assert result.n_fun_grad <= 4 and result.n_iter == len(seen) == 1
    assert not seen[0].accepted and torch.equal(result.x, torch.zeros_like(result.x))


@pytest.mark.parametrize("dtype", DTYPES)
def test_small_step_cap_does_not_imply_convergence(dtype):
    result = piazzi.hzcg(lambda x: (x - 100).square().sum(), torch.zeros(2, dtype=dtype), max_step=1e-6, max_iter=3)
    # In float32 the decrease may round away already at the first capped trial.
    assert not result.converged and result.message in ("max_iter reached", "line search failed")
    assert result.x.abs().max() <= 3.1e-6


def test_unrepresentable_step_reuses_start_and_fails():
    result = piazzi.hzcg(lambda x: x.square().sum(), torch.tensor([1e10]), max_step=1e-5)
    assert not result.converged and result.message == "line search failed"
    assert result.n_fun_grad == 1


@pytest.mark.parametrize("line_search", SEARCHES)
def test_nonfinite_trial_recovers(line_search):
    result = piazzi.hzcg(
        lambda x: torch.where(x < 0.5, (x - 0.3).square(), torch.full_like(x, float("nan"))).sum(),
        torch.zeros(1, dtype=torch.float64),
        line_search=line_search,
    )
    assert result.converged and torch.isfinite(result.fun)
    assert result.x.item() == pytest.approx(0.3, abs=1e-5)


@pytest.mark.parametrize(
    ("fun", "message"),
    [
        (lambda x: x.sum() * float("nan"), "objective is not finite at x0"),
        (lambda x: x.sqrt().sum(), "gradient is not finite at x0"),
    ],
)
def test_nonfinite_start(fun, message):
    result = piazzi.hzcg(fun, torch.zeros(1))
    assert result.message == message and not result.converged
    assert result.n_iter == 0 and result.n_fun_grad == 1


@pytest.mark.parametrize("stop", [False, True])
def test_overflowing_slope_reports_a_rejected_iteration(stop):
    seen = []
    result = piazzi.hzcg(
        lambda x: 1e20 * x.sum(),
        torch.zeros(2),
        callback=lambda info: seen.append(info) or stop,
    )
    assert not result.converged and result.n_iter == len(seen) == 1
    assert not seen[0].accepted and result.n_fun_grad == seen[0].n_fun_grad == 1
    assert result.message == ("stopped by callback" if stop else "no finite descent direction")


@pytest.mark.parametrize("line_search", SEARCHES)
def test_underflowing_initial_length_stops_without_repeating_the_start(line_search):
    result = piazzi.hzcg(
        lambda x: (10 * x).sum(),
        torch.zeros(2, dtype=torch.float64),
        lr=5e-324,
        line_search=line_search,
    )
    assert not result.converged and result.message == "line search failed"
    assert result.n_fun_grad == 1 and result.n_iter == 1


@pytest.mark.parametrize("line_search", SEARCHES)
def test_finite_value_with_nonfinite_trial_gradient_is_not_accepted(line_search):
    seen = []
    result = piazzi.hzcg(
        lambda x: x.sqrt().sum(),
        torch.ones(1, dtype=torch.float64),
        lr=2,
        line_search=line_search,
        max_backtracks=0,
        callback=seen.append,
    )
    assert not result.converged and result.message == "line search failed"
    assert torch.equal(result.x, torch.ones_like(result.x)) and not seen[0].accepted
    assert result.n_fun_grad == 2


@pytest.mark.parametrize("epsilon", [0.0, 1e-6])
def test_accepted_losses_obey_documented_bound(epsilon):
    seen = []
    result = piazzi.hzcg(
        lambda x: rosen(x) + 1,
        torch.tensor([-1.2, 1.0], dtype=torch.float64),
        hz_epsilon=epsilon,
        callback=seen.append,
        max_iter=500,
    )
    assert result.converged and seen
    assert all(info.fun <= info.fun_start + epsilon * info.fun_start.abs() for info in seen if info.accepted)


def test_snapshots_and_aux_cannot_modify_the_run():
    x0 = torch.zeros(2, 2, dtype=torch.float64)

    def fun(x):
        loss = (x - 2).square().sum()
        return loss, {"x": x, "values": [loss]}

    def corrupt(info):
        info.x.fill_(100)
        info.fun.fill_(100)
        info.fun_start.fill_(100)
        info.aux["x"].fill_(100)
        info.aux["values"][0].fill_(100)

    with torch.no_grad():
        result = piazzi.hzcg(fun, x0, has_aux=True, callback=corrupt)
    assert result.converged and result.x.shape == x0.shape
    assert torch.equal(x0, torch.zeros_like(x0))
    assert torch.equal(result.aux["x"], result.x) and torch.equal(result.aux["values"][0], result.fun)
    assert result.aux["x"].grad_fn is None
    result.x.zero_()
    assert torch.equal(result.aux["x"], torch.full_like(x0, 2))


@pytest.mark.parametrize("line_search", SEARCHES)
def test_reused_aux_buffer_does_not_overwrite_an_accepted_evaluation(line_search):
    buffer = torch.zeros(2, dtype=torch.float64)

    def fun(x):
        buffer.copy_(x.detach())
        return rosen(x), {"point": buffer}

    result = piazzi.hzcg(
        fun,
        torch.tensor([-1.2, 1.0], dtype=torch.float64),
        has_aux=True,
        line_search=line_search,
        max_iter=3,
    )
    buffer.fill_(float("nan"))
    torch.testing.assert_close(result.aux["point"], result.x)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("line_search", SEARCHES)
def test_scaled_quadratic_matches_explicit_reparametrisation(dtype, line_search):
    scale = torch.tensor([0.01, 1.0, 100.0], dtype=dtype)
    target = torch.tensor([0.5, -2.0, 1.0], dtype=dtype)
    start = torch.zeros_like(target)

    def fun(x):
        return 0.5 * ((x / scale - target).square()).sum()

    options = {"line_search": line_search, "gtol": 1e-5}
    scaled = piazzi.minimize(fun, start, "HZCG", x_scale=scale, options=options)
    explicit = piazzi.hzcg(lambda z: fun(scale * z), start, **options)
    assert scaled.converged and explicit.converged
    torch.testing.assert_close(scaled.x, explicit.x * scale, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(scaled.x / scale, target, rtol=1e-5, atol=1e-6)


def test_scaled_manifold_and_dispatch():
    manifold = piazzi.SE3()
    x0 = torch.eye(4, dtype=torch.float64)
    target = manifold.plus(x0, torch.tensor([3.0, -2.0, 1.0, 0.2, -0.1, 0.3], dtype=torch.float64))
    result = piazzi.minimize(
        lambda x: (x - target).square().sum(),
        x0,
        "hzcg",
        manifold=manifold,
        x_scale=torch.tensor([10.0] * 3 + [1.0] * 3),
        options={"max_iter": 500},
    )
    assert result.converged, result.message
    torch.testing.assert_close(result.x, target, atol=1e-4, rtol=0)
    with pytest.raises(ValueError, match="bounds"):
        piazzi.minimize(rosen, torch.zeros(2), "hzcg", bounds=(-1, 1))


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"max_iter": 0}, "gradient is zero"),
        ({"manifold": piazzi.Subset(2, [0, 1])}, "no free parameters"),
    ],
)
def test_stationary_start_is_evaluated_once(options, message):
    result = piazzi.hzcg(lambda x: x.square().sum(), torch.zeros(2), **options)
    assert result.converged and result.n_iter == 0 and result.n_fun_grad == 1
    assert result.message == message


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"gtol": 100}, "gradient below gtol"),
        ({"gtol": 0, "ftol": 2}, "function change below ftol"),
        ({"gtol": 0, "xtol": 2}, "step below xtol"),
        ({"gtol": 0, "max_iter": 0}, "max_iter reached"),
    ],
)
def test_stopping_messages(options, message):
    result = piazzi.hzcg(lambda x: (x - 3).square().sum(), torch.zeros(2), **options)
    assert result.message == message


@pytest.mark.parametrize(
    "options",
    [
        {"line_search": "armijo"},
        {"c1": 0.5},
        {"c2": 0.0},
        {"hz_epsilon": -1},
        {"max_iter": -1},
        {"max_backtracks": -1},
        {"max_step": 0},
        {"eta": 0},
        {"lr": float("inf")},
        {"gtol": -1},
        {"ftol": -1},
        {"xtol": -1},
    ],
)
def test_invalid_options(options):
    with pytest.raises(ValueError, match="line_search|line search|hager_zhang|" + next(iter(options))):
        piazzi.hzcg(rosen, torch.zeros(2), **options)


def test_a_cycle_stops_at_its_lowest_point():
    # Started near the minimiser of a small linear least-squares problem, the initial gradient is so small that the
    # relative gradient test lies below the gradient's rounding noise. The Hager-Zhang search then went round a cycle
    # of two or three neighbouring points (accepting rises within hz_epsilon) until max_iter: from 19 of these 40
    # starts, with up to 1006 evaluations each. Scalar arithmetic, and many starts, so that the test does not hang
    # on one platform's last bits.
    rows = [(1.0, 1.0, 2.0), (1.0, 2.0, 2.9), (1.0, 3.0, 4.2), (1.0, 4.0, 4.8)]

    def fun(x):
        loss = x.new_zeros(())
        for a, b, y in rows:
            r = a * x[0] + b * x[1] - y
            loss = loss + r * r
        return loss

    minimiser = torch.tensor([1.05, 0.97], dtype=torch.float64)  # the least-squares solution of the rows
    cycles = 0
    for k in range(40):
        offset = torch.tensor([(k % 7 - 3) * 1e-7, (k % 5 - 2) * 1e-7 + 1e-8 * k], dtype=torch.float64)
        history = []
        res = piazzi.hzcg(fun, minimiser + offset, max_iter=500, callback=history.append)
        assert res.message != "max_iter reached" and res.n_fun_grad < 200, (k, res.message, res.n_fun_grad)
        assert not res.converged
        if res.message == "iterates cycle":
            cycles += 1
            # The run stops at the lowest point of the cycle, a point it already evaluated: one of its latest
            # accepted points, and no higher than the last step's two ends.
            points = [(info.x, info.fun.item()) for info in history if info.accepted][-(_hzcg.CYCLE_MEMORY + 1) :]
            assert any(torch.equal(res.x, x) for x, _ in points)
            assert res.fun.item() <= min(points[-1][1], points[-2][1])
            torch.testing.assert_close(res.fun, fun(res.x))
        torch.testing.assert_close(res.x, minimiser)
    assert cycles > 0
