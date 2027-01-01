"""Tests of the ``ftol``, ``gtol`` and ``xtol`` stopping criteria of the native solvers."""

import pytest
import torch
from problems import fun_rosenbrock
from test_solvers import registration

import piazzi
from piazzi._stopping import function_change_small, gradient_small, relative_step_small
from piazzi._tensors import num

X0 = torch.tensor([-1.2, 1.0], dtype=torch.float64)


def residuals(x):
    """Rosenbrock plus a pull towards x0 = 3: a non-zero minimum, where a relative ftol can work."""
    return torch.stack([10 * (x[1] - x[0] ** 2), 1 - x[0], 0.3 * (x[0] - 3)])


def rosenbrock_scalar(x):
    return 0.5 * residuals(x).square().sum()


def run(solver, **kwargs):
    """Run Rosenbrock with ``solver``, a name from ``SOLVERS``, and tight default tolerances."""
    kwargs.setdefault("step_tol", 1e-12)
    if solver == "lbfgs":
        return piazzi.minimize(rosenbrock_scalar, X0, options={"max_iter": 500, **kwargs})
    return piazzi.least_squares(residuals, X0, method=solver, max_iter=500, **kwargs)


SOLVERS = ["lm", "gn", "dogleg", "lbfgs"]


def check_stop(solver, res, message):
    """The run ended on a loose tolerance: as converged, except L-BFGS, which says that the gradient is not small."""
    if solver == "lbfgs":
        assert not res.converged and res.message == f"{message}, but the gradient is not small"
    else:
        assert res.converged and res.message == message


@pytest.mark.parametrize("solver", SOLVERS)
def test_tolerances_are_off_by_default(solver):
    base = run(solver)
    off = run(solver, ftol=0.0, gtol=0.0, xtol=0.0)
    assert (base.n_iter, base.message) == (off.n_iter, off.message)
    assert torch.equal(base.x, off.x)


@pytest.mark.parametrize("solver", SOLVERS)
def test_gtol_stops_at_x0_when_the_gradient_is_small_enough(solver):
    res = run(solver, gtol=1e6)  # |g(x0)| for Rosenbrock from (-1.2, 1) is a few hundred
    assert res.converged and res.message == "gradient below gtol"
    assert res.n_iter == 0 and torch.equal(res.x, X0)


@pytest.mark.parametrize("solver", SOLVERS)
def test_gtol_stops_earlier_than_the_default(solver):
    full = run(solver)
    res = run(solver, gtol=1e-2)
    assert res.converged and res.message == "gradient below gtol"
    assert 0 < res.n_iter < full.n_iter
    g = torch.autograd.functional.jacobian(rosenbrock_scalar, res.x)
    assert g.abs().max() <= 1e-2


@pytest.mark.parametrize("solver", SOLVERS)
def test_ftol_stops_earlier_than_the_default(solver):
    full = run(solver)
    res = run(solver, ftol=1e-1)
    check_stop(solver, res, "function change below ftol")
    assert 0 < res.n_iter < full.n_iter
    assert res.fun >= full.fun


@pytest.mark.parametrize("solver", SOLVERS)
def test_ftol_applies_to_an_accepted_step_only(solver):
    # ftol=2 is met by any accepted step (the change is at most the larger of the two values), so it
    # stops after the first accepted iteration, never at x0.
    res = run(solver, ftol=2.0)
    check_stop(solver, res, "function change below ftol")
    assert not torch.equal(res.x, X0) and res.fun < rosenbrock_scalar(X0)


@pytest.mark.parametrize("solver", SOLVERS)
def test_xtol_stops_earlier_than_a_tight_step_tol(solver):
    full = run(solver)
    res = run(solver, xtol=1e-2)
    check_stop(solver, res, "step below step_tol")
    assert res.n_iter < full.n_iter
    if solver != "lbfgs":  # L-BFGS can take short steps along the valley
        assert torch.allclose(res.x, full.x, atol=0.5)


@pytest.mark.parametrize("solver", SOLVERS)
@pytest.mark.parametrize("name", ["ftol", "gtol", "xtol"])
def test_negative_tolerances_are_rejected(solver, name):
    with pytest.raises(ValueError, match=name):
        run(solver, **{name: -1.0})


def test_float32_ftol():
    t = torch.linspace(0, 4, 40)
    y = 2.5 * torch.exp(-1.3 * t) + 0.05 * torch.sin(7 * t)  # a non-zero residual at the minimum
    res = piazzi.least_squares(lambda th: th[0] * torch.exp(-th[1] * t) - y, torch.tensor([1.0, 0.5]), ftol=1e-3)
    assert res.converged and res.message == "function change below ftol"
    assert res.x.dtype == torch.float32


def test_helpers():
    def small(ftol, f_old, f_new):
        return bool(function_change_small(ftol, num(f_old), num(f_new)))

    assert not small(0.0, 1.0, 1.0)  # off
    assert small(1e-3, 1.0, 1.0005) and not small(1e-3, 1.0, 1.1)
    assert small(1e-3, 0.0, 0.0)  # tiny floor: a zero loss does not divide by zero
    assert not gradient_small(0.0, 0.0)  # off: an exactly zero gradient is handled by the solvers themselves
    assert gradient_small(1e-3, 1e-3) and not gradient_small(1e-3, 2e-3)


def test_relative_step_is_scale_free():
    x, step = torch.tensor([1e6, 2e6], dtype=torch.float64), torch.tensor([1.0, 1.0], dtype=torch.float64)
    assert relative_step_small(1e-5, x, x + step)  # |step| ~ 1.4 against |x| ~ 2.2e6
    assert not relative_step_small(1e-5, x / 1e6, x / 1e6 + step * 1e-3)
    assert not relative_step_small(0.0, x, x + step)


def test_relative_step_on_a_manifold_compares_the_change_of_the_pose():
    # Ceres measures the change of the stored parameters: a rotation of 0.1 rad moves the pose matrix by
    # about 0.14, however large the translation is, so it is not small against xtol * |x| of a translation.
    manifold = piazzi.SE3()
    pose = torch.eye(4, dtype=torch.float64)
    pose[:3, 3] = torch.tensor([100.0, 0.0, 0.0], dtype=torch.float64)
    tiny = manifold.plus(pose, torch.full((6,), 1e-9, dtype=torch.float64))
    rotated = manifold.plus(pose, torch.tensor([0.0, 0.0, 0.0, 0.1, 0.0, 0.0], dtype=torch.float64))
    assert relative_step_small(1e-6, pose, tiny)
    assert not relative_step_small(1e-6, pose, rotated)


@pytest.mark.parametrize("solver", ["lm", "dogleg"])
@pytest.mark.parametrize("damping", ["identity", "marquardt"])
def test_tolerances_with_marquardt_damping(solver, damping):
    full = piazzi.least_squares(residuals, X0, method=solver, damping=damping, max_iter=500, step_tol=1e-12)
    for kwargs, message in (
        ({"ftol": 1e-1}, "function change below ftol"),
        ({"gtol": 1e-2}, "gradient below gtol"),
        ({"xtol": 1e-2}, "step below step_tol"),
    ):
        res = piazzi.least_squares(
            residuals, X0, method=solver, damping=damping, max_iter=500, step_tol=1e-12, **kwargs
        )
        assert res.converged and res.message == message, (kwargs, res.message)
        assert res.n_iter < full.n_iter


def test_xtol_does_not_stop_a_heavily_damped_lm_run():
    """With tau = 1e6 the first damped steps are ~1e-7, short only because of the damping: a relative
    tolerance judged on them would end the run at x0 (the safeguard of step_tol applies to xtol)."""
    res = piazzi.least_squares(fun_rosenbrock, X0, tau=1e6, xtol=1e-3, step_tol=0.0)
    assert res.converged and res.message == "step below step_tol"
    assert res.n_iter > 5 and torch.allclose(res.x, torch.ones(2, dtype=torch.float64), atol=0.05), res


@pytest.mark.parametrize("solver", ["lm", "dogleg"])
def test_tolerances_on_a_manifold(solver):
    """SE(3) registration: gtol is judged on the tangent gradient, ftol on a loss with a non-zero minimum."""
    fun, manifold, T_true = registration(0, torch.float64)
    T0 = torch.eye(4, dtype=torch.float64)
    run_kwargs = {"manifold": manifold, "method": solver}
    if solver == "lm":
        run_kwargs["max_step"] = 1e3
    full = piazzi.least_squares(fun, T0, step_tol=1e-12, **run_kwargs)
    assert full.converged

    res = piazzi.least_squares(fun, T0, gtol=1e-1, step_tol=1e-12, **run_kwargs)
    assert res.converged and res.message == "gradient below gtol" and res.n_iter < full.n_iter
    g = piazzi.residual_model(fun, manifold=manifold)(res.x).g
    assert g.shape == (6,) and g.abs().max() <= 1e-1

    res = piazzi.least_squares(fun, T0, xtol=1e-3, step_tol=1e-12, **run_kwargs)
    assert res.converged and res.message == "step below step_tol" and res.n_iter < full.n_iter
    torch.testing.assert_close(res.x, T_true, atol=5e-2, rtol=5e-2)

    def offset(T):  # a constant offset that no pose can cancel: the minimum is not zero
        return torch.cat([fun(T), torch.full((3,), 0.5, dtype=torch.float64)])

    full = piazzi.least_squares(offset, T0, step_tol=1e-12, **run_kwargs)
    res = piazzi.least_squares(offset, T0, ftol=1e-3, step_tol=1e-12, **run_kwargs)
    assert res.converged and res.message == "function change below ftol" and res.n_iter < full.n_iter


def test_lbfgs_ftol_ignores_the_unscaled_first_step():
    """f = 1e8 + 0.005 x^2 from x = 1000: the first steepest-descent step is tiny and the loss barely
    changes (5e-7 relative), but x is nowhere near the minimiser. ftol counts only steps from the memory."""

    def f(x):
        return 1e8 + 0.005 * (x**2).sum()

    res = piazzi.minimize(
        f, torch.tensor([1000.0], dtype=torch.float64), options={"ftol": 1e-3, "step_tol": 1e-12, "max_step": 1e4}
    )
    assert res.converged and res.message == "function change below ftol"
    assert res.x.abs().item() < 1.0, res.x


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64], ids=["float32", "float64"])
@pytest.mark.parametrize(
    ("options", "message"),
    [
        pytest.param({"ftol": 0.5}, "function change below ftol", id="ftol"),
        pytest.param({"xtol": 0.125}, "step below step_tol", id="xtol"),
        pytest.param({"step_tol": 1.25}, "step below step_tol", id="step_tol"),
        pytest.param({"step_tol": 1.25, "ftol": 0.5}, "step below step_tol", id="step_tol_before_ftol"),
    ],
)
def test_lbfgs_reports_the_tolerance_met_on_an_accepted_memory_step(dtype, options, message):
    x0 = torch.tensor([8.0], dtype=dtype)
    res = piazzi.lbfgs(lambda x: 10.0 + 0.5 * x.square().sum(), x0, lr=0.125, **({"step_tol": 0.0} | options))
    # The tolerance ends the run, but x is far from the minimiser at 0: the gradient does not support a convergence.
    assert not res.converged and res.message == f"{message}, but the gradient is not small"
    # The first step uses steepest descent; the second moves by 0.984375 with a non-zero loss decrease.
    assert res.n_iter == 2 and res.x.item() == 6.890625
