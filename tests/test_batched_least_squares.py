"""Independent damping, stopping and evaluation counts for dense batched LM."""

import pytest
import torch

import piazzi


def _residual(x, t, target):
    return x[0] * torch.exp(-x[1] * t) - target


def _jacobian(x, t, target):
    decay = torch.exp(-x[1] * t)
    return torch.stack((decay, -x[0] * t * decay), dim=-1)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("damping", ["identity", "marquardt"])
def test_batched_exponential_fits_match_independent_scalar_solves(dtype, damping):
    expected = torch.tensor([[2.5, 1.3], [1.2, 0.7], [3.0, 2.2]], dtype=dtype)
    t = torch.linspace(0, 3, 32, dtype=dtype).expand(3, -1)
    y = expected[:, :1] * torch.exp(-expected[:, 1:] * t)
    x = torch.tensor([[2.5, 1.3], [1.0, 0.5], [1.0, 0.5]], dtype=dtype)
    result = piazzi.least_squares_batched(_residual, x, jac=_jacobian, args=(t, y), damping=damping)

    scalar = [
        piazzi.least_squares(
            lambda p, ti=ti, yi=yi: _residual(p, ti, yi),
            xi,
            jac=lambda p, ti=ti, yi=yi: _jacobian(p, ti, yi),
            damping=damping,
        )
        for xi, ti, yi in zip(x, t, y, strict=True)
    ]
    assert result.converged.all() and all(row.converged for row in scalar)
    assert result.n_iter.tolist()[0] == 0
    assert result.n_system.tolist()[0] == 1
    assert result.n_fun.tolist()[0] == 0
    tol = 2e-5 if dtype == torch.float32 else 1e-6
    torch.testing.assert_close(result.x, torch.stack([row.x for row in scalar]), atol=tol, rtol=0)
    torch.testing.assert_close(result.x, expected, atol=tol, rtol=0)

    order = torch.tensor([2, 0, 1])
    permuted = piazzi.least_squares_batched(
        _residual, x[order], jac=_jacobian, args=(t[order], y[order]), damping=damping
    )
    torch.testing.assert_close(permuted.x, result.x[order], atol=0, rtol=0)
    torch.testing.assert_close(permuted.n_system, result.n_system[order])
    torch.testing.assert_close(permuted.n_fun, result.n_fun[order])


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_rejected_nonfinite_trials_do_not_affect_other_rows(dtype):
    x0 = torch.zeros(3, 1, dtype=dtype)
    targets = torch.tensor([[0.25], [2.0], [0.0]], dtype=dtype)
    bounds = torch.tensor([1.0, 0.1, 1.0], dtype=dtype)
    snapshots = []

    def residual(x, target, bound):
        return torch.where(x.abs() < bound, x - target, torch.nan)

    def jacobian(x, target, bound):
        return x.new_ones(1, 1)

    result = piazzi.least_squares_batched(
        residual,
        x0,
        jac=jacobian,
        args=(targets, bounds),
        max_step=torch.inf,
        max_rejections=2,
        callback=snapshots.append,
    )
    alone = piazzi.least_squares_batched(
        residual, x0[:1], jac=jacobian, args=(targets[:1], bounds[:1]), max_step=torch.inf
    )

    assert result.converged.tolist() == [True, False, True]
    assert result.message[1] == "too many rejected steps in a row"
    assert result.x[1].item() == 0
    assert result.n_system.tolist()[1:] == [1, 1]
    assert result.n_fun.tolist()[1:] == [2, 0]
    assert result.n_iter.tolist()[1:] == [2, 0]
    assert result.n_fun_grad.tolist() == [0, 0, 0]
    torch.testing.assert_close(result.x[:1], alone.x, rtol=0, atol=0)
    torch.testing.assert_close(result.n_system[:1], alone.n_system)
    assert snapshots[0].active.tolist() == [True, True, False]
    assert snapshots[0].accepted.tolist() == [True, False, False]
    assert len(snapshots) > 2 and not snapshots[2].active[1]
    assert all((item.fun <= item.fun_start).all() for item in snapshots)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_short_capped_or_heavily_damped_steps_do_not_establish_convergence(dtype):
    x0 = torch.ones(1, 1, dtype=dtype)
    for options in ({"tau": 1e20}, {"max_step": 1e-6}):
        result = piazzi.least_squares_batched(
            lambda x: x - 2, x0, jac=lambda x: x.new_ones(1, 1), max_iter=2, ftol=1e-3, **options
        )
        assert not result.converged.item()
        assert result.message == ("max_iter reached",)
        assert result.x.item() < 1.00001
    assert result.n_iter.item() == 2


def test_repeated_capped_trial_is_evaluated_once():
    calls = []

    def residual(x):
        calls.append("residual")
        return torch.where(x == 0, -2 + x, torch.nan)

    def jacobian(x):
        calls.append("jacobian")
        return x.new_ones(1, 1)

    result = piazzi.least_squares_batched(residual, torch.zeros(1, 1), jac=jacobian, max_rejections=3)
    assert calls == ["residual", "jacobian", "residual"]
    assert result.n_system.item() == result.n_fun.item() == 1
    assert result.n_iter.item() == 3
    assert not result.converged.item()


def test_rows_with_different_loss_scales_use_relative_damping():
    targets = torch.full((3, 1), 0.5)
    scales = torch.tensor([1e-9, 1.0, 1e9])
    result = piazzi.least_squares_batched(
        lambda x, target, scale: scale * (x - target),
        torch.zeros_like(targets),
        jac=lambda x, target, scale: scale.reshape(1, 1),
        args=(targets, scales),
    )
    assert result.converged.all(), result.message
    torch.testing.assert_close(result.x, targets)
    assert result.n_iter.unique().numel() == 1


def test_large_curvature_in_one_coordinate_does_not_hide_distance_in_another():
    weights = torch.tensor([1e5, 1e-5])
    target = torch.tensor([0.0, 1.0])
    x0 = torch.zeros(1, 2)

    def residual(x):
        return weights * (x - target)

    def jacobian(x):
        return weights.diag()

    stalled = piazzi.least_squares_batched(residual, x0, jac=jacobian, max_rejections=2)
    assert not stalled.converged.item()
    assert stalled.message == ("too many rejected steps in a row",)
    scaled = piazzi.least_squares_batched(residual, x0, jac=jacobian, damping="marquardt")
    assert scaled.converged.item()
    torch.testing.assert_close(scaled.x[0], target)


def test_float32_stops_at_nonzero_minimum():
    scipy = pytest.importorskip("scipy.optimize")
    params = torch.tensor([[2.5, 1.3], [1.2, 0.7], [3.0, 2.2]])
    t = torch.linspace(0, 3, 32)
    targets = params[:, :1] * torch.exp(-params[:, 1:] * t) + 0.05 * torch.sin(15 * t)
    x0 = torch.ones_like(params)
    result = piazzi.least_squares_batched(_residual, x0, jac=_jacobian, args=(t.expand_as(targets), targets))

    reference = [
        scipy.least_squares(
            lambda p, target=target: _residual(torch.from_numpy(p), t.double(), target.double()).numpy(), x.numpy()
        )
        for x, target in zip(x0.double(), targets, strict=True)
    ]
    assert result.converged.all(), result.message
    assert all(fit.success for fit in reference)
    assert torch.all(result.fun > 0)
    expected = torch.stack([torch.from_numpy(fit.x) for fit in reference]).float()
    torch.testing.assert_close(result.x, expected, atol=1e-5, rtol=0)


def _offset_residual(x, t, target):
    return x[0] * torch.exp(-x[1] * t) + x[2] - target


def _offset_jacobian(x, t, target):
    decay = torch.exp(-x[1] * t)
    return torch.stack((decay, -x[0] * t * decay, torch.ones_like(t)), dim=-1)


def test_float32_noisy_fits_converge_where_levenberg_marquardt_does():
    """At a float32 minimiser with nonzero residuals, rounding noise in the gradient keeps the Gauss-Newton step above
    step_tol. Three of these 32 rows used to stop on "too many rejected steps in a row", unconverged at the minimiser,
    where least_squares stops converged on its predicted decrease below rounding noise."""
    gen = torch.Generator().manual_seed(0)
    B = 32
    t = torch.linspace(0, 4, 40)
    params = torch.stack(
        [1 + torch.rand(B, generator=gen), 0.5 + torch.rand(B, generator=gen), 0.1 * torch.rand(B, generator=gen)], -1
    )
    targets = params[:, :1] * torch.exp(-params[:, 1:2] * t) + params[:, 2:] + 0.05 * torch.randn(B, 40, generator=gen)
    x0 = torch.tensor([1.0, 1.0, 0.0]).repeat(B, 1)
    ts = t.expand_as(targets)
    result = piazzi.least_squares_batched(_offset_residual, x0, jac=_offset_jacobian, args=(ts, targets))

    scalar = [
        piazzi.least_squares(lambda p, y=y: _offset_residual(p, t, y), x, jac=lambda p, y=y: _offset_jacobian(p, t, y))
        for x, y in zip(x0, targets, strict=True)
    ]
    assert all(fit.converged for fit in scalar)
    assert result.converged.all(), result.message
    torch.testing.assert_close(result.fun, torch.stack([fit.fun for fit in scalar]), rtol=1e-5, atol=0)


def test_trial_with_invalid_jacobian_does_not_replace_checked_point():
    targets = torch.tensor([[0.25], [2.0]])
    result = piazzi.least_squares_batched(
        lambda x, target: x - target,
        torch.zeros_like(targets),
        jac=lambda x, target: torch.where(x < 0.5, 1.0, torch.nan).reshape(1, 1),
        args=(targets,),
        max_rejections=2,
    )
    assert result.converged.tolist() == [True, False]
    assert result.message[1] == "too many rejected steps in a row"
    assert result.x[1].item() == 0 and result.fun[1].item() == 2
    assert result.n_fun[1].item() == 0
    assert result.n_system[1].item() == 2


def test_invalid_start_and_singular_row_have_independent_status():
    x0 = torch.tensor([[torch.nan], [1.0], [1.0], [0.0]])
    slopes = torch.tensor([1.0, 0.0, 1.0, torch.nan])

    result = piazzi.least_squares_batched(
        lambda x, slope: slope * x - 2,
        x0,
        jac=lambda x, slope: slope.reshape(1, 1),
        args=(slopes,),
    )

    assert result.converged.tolist() == [False, True, True, False]
    assert result.message[:2] == ("point or objective is not finite at x0", "gradient is zero")
    assert result.message[-1] == "point or objective is not finite at x0"
    assert result.n_system.tolist()[:2] == [0, 1]
    assert result.n_fun.tolist() == [0, 0, 0, 1]
    assert result.x[2].item() == pytest.approx(2.0)


def test_rank_deficient_and_full_rank_fits_converge_independently():
    matrices = torch.tensor([[[1.0, 1.0], [0.0, 0.0]], [[1.0, 0.0], [0.0, 1.0]]])
    targets = torch.tensor([[2.0, 0.0], [1.0, 2.0]])
    result = piazzi.least_squares_batched(
        lambda x, A, y: A @ x - y,
        torch.zeros_like(targets),
        jac=lambda x, A, y: A,
        args=(matrices, targets),
        solve_dtype=torch.float32,
        tau=1e-14,
    )
    assert result.converged.all(), result.message
    torch.testing.assert_close((matrices @ result.x.unsqueeze(-1)).squeeze(-1), targets)


def test_callback_snapshot_and_input_do_not_alias_solver_state():
    x0 = torch.zeros(2, 1, 1, dtype=torch.float64, requires_grad=True)
    targets = torch.tensor([0.0, 3.0], dtype=x0.dtype)

    def stop(info):
        assert info.active.tolist() == [False, True]
        assert info.accepted.tolist() == [False, True]
        assert info.n_system.tolist() == [1, 2]
        assert info.x.shape == x0.shape
        info.x.fill_(99)
        info.fun.zero_()
        info.n_iter.zero_()
        info.n_system.zero_()
        return True

    result = piazzi.least_squares_batched(
        lambda x, target: (x - target).flatten(),
        x0,
        jac=lambda x, target: x.new_ones(1, 1),
        args=(targets,),
        callback=stop,
    )
    assert result.message == ("gradient is zero", "stopped by callback")
    assert result.n_system.tolist() == [1, 2]
    assert result.n_iter.tolist() == [0, 1]
    assert torch.equal(x0, torch.zeros_like(x0))
    assert result.x[1].item() == 1 and result.fun[1].item() == 2
    assert not result.x.requires_grad
