"""Gauss-Newton at a minimiser whose loss rounds far beyond ``8 * eps * abs(f)`` (#191).

For a least-squares loss with small residuals against the data they are the difference of (``r = model - y`` with
``abs(r)`` about 0.01 and ``abs(y)`` about 1.5), each residual carries an absolute error of about ``eps * abs(y_i)``, so
the loss carries about ``eps * sum(abs(r_i) * abs(y_i))``: ten or twenty times the solvers' bound ``rounding_noise``.
At the minimiser the Gauss-Newton step then raises the loss by more than the bound whatever its length, the line search
fails, and the run ended as ``line search failed`` (``converged=False``). The trials along the step now measure the
rounding (:func:`piazzi._stopping.noise_after_rejection`, as in dog-leg), and a step that predicts no more than that
ends the run as converged.

Which fits fail depends on rounding (about 1 in 2,000 with ``x_scale``, 1 in 13,000 without), so the default test
keeps one that fails here and the slow sweep is large enough to fail without the rule on any platform.
"""

import pytest
import torch

import piazzi
from piazzi._gauss_newton import MEASURED_RISE, measure_trial, predicts_no_change
from piazzi._stopping import NO_MEASURE, rounding_noise
from piazzi._tensors import flag, num

D = torch.float64
X_SCALE = torch.tensor([3.0, 0.2], dtype=D)


def exponential_fits(n: int):
    """``n`` fits of ``a exp(-b t)`` to 24 noisy samples (noise 0.01): ``(t, y)`` with ``y`` of shape ``(n, 24)``."""
    gen = torch.Generator().manual_seed(0)
    t = torch.linspace(0, 2, 24, dtype=D)
    a = 1 + torch.rand(n, generator=gen, dtype=D)
    b = 0.5 + torch.rand(n, generator=gen, dtype=D)
    return t, a[:, None] * torch.exp(-b[:, None] * t) + 0.01 * torch.randn(n, 24, generator=gen, dtype=D)


def fit(t, y, **kwargs):
    def residuals(p):
        return p[0] * torch.exp(-p[1] * t) - y

    def jac(p):
        e = torch.exp(-p[1] * t)
        return torch.stack([e, -p[0] * t * e], -1)

    return piazzi.least_squares(residuals, torch.ones(2, dtype=D), jac=jac, method="gn", **kwargs), residuals


def test_gauss_newton_at_a_minimiser_whose_loss_rounds_beyond_the_bound_converges():
    """Fit 380 of 400: the loss bound is 2.2e-18, the rounding of the loss 2.8e-17.

    On macOS arm64 the line search failed there, and now ends as ``predicted decrease below rounding noise``. Another
    platform's rounding may end the run as ``step below step_tol`` before it gets there (CI's Linux does), so the
    message is not checked: the fit that fails depends on rounding, and the rule is tested on numbers below and by the
    slow sweep.
    """
    t, ys = exponential_fits(400)
    y = ys[380]
    res, residuals = fit(t, y)
    # The premise: the bound is far below the rounding of the loss at this point.
    r = residuals(res.x)
    bound = rounding_noise(res.fun.item(), D)
    assert torch.finfo(D).eps * (r.abs() * y.abs()).sum().item() > 5 * bound
    assert res.converged, res.message
    reference, _ = fit(t, y, x_scale=X_SCALE)
    assert torch.allclose(res.x, reference.x, rtol=1e-6)


def trials(f_val, steps_and_rises, *, d_max=1e-9, gtd=-1e-18, step_tol=1e-8):
    """The measure after backtracked trials ``(t, rise)`` along a step of max-norm ``d_max`` and slope ``gtd``."""
    measure = tuple(num(v) for v in NO_MEASURE)
    for t, rise in steps_and_rises:
        measure = measure_trial(
            measure, flag(True), num(t), num(f_val + rise), step_tol, num(d_max), num(gtd), num(f_val), D
        )
    return tuple(float(v) for v in measure)


def test_rounding_measured_along_the_backtracked_trials():
    """Rises that do not fall with the step are rounding: two of them measure it, and the smaller is the measure."""
    f_val = 1e-3  # the bound is 8 eps f = 1.8e-18
    assert rounding_noise(f_val, D) < 2e-18
    # Rises of 4e-18, 5e-18 and 3e-18 at t = 1, 1/2 and 1/4: the rise per unit length at least doubles each time.
    measure = trials(f_val, [(1.0, 4e-18), (0.5, 5e-18), (0.25, 3e-18)])
    assert 2.9e-18 < measure[0] <= 5e-18
    # A smooth loss's rise falls with the step (here halving with it): nothing is measured.
    assert trials(f_val, [(1.0, 4e-18), (0.5, 2e-18), (0.25, 1e-18)])[0] == 0
    # Trials above step_tol, or with a prediction above the bound, are no samples.
    assert trials(f_val, [(1.0, 4e-18), (0.5, 5e-18)], d_max=1.0)[0] == 0
    assert trials(f_val, [(1.0, 4e-18), (0.5, 5e-18)], gtd=-1e-3)[0] == 0


def test_failed_step_that_predicts_no_more_than_the_measured_rounding_is_at_noise():
    f_val, seen = 1e-3, 4e-18

    def at_noise(pred, rise, seen):
        return bool(predicts_no_change(num(pred), num(f_val + rise), num(f_val), num(seen), D))

    # A predicted decrease of 3.5e-18 is above the bound (1.8e-18) but below the rounding that the trials measured.
    assert not at_noise(3.5e-18, 3e-18, 0.0)
    assert at_noise(3.5e-18, 3e-18, seen)
    # A prediction above the measure, a non-finite trial, or a last rise far above it is no evidence of a minimiser.
    assert not at_noise(5e-18, 3e-18, seen)
    assert not at_noise(3.5e-18, float("nan"), seen)
    assert not at_noise(3.5e-18, (MEASURED_RISE + 1) * seen, seen)


@pytest.mark.slow
def test_gauss_newton_with_x_scale_rarely_fails_on_40000_exponential_fits():
    """Without the rule about 1 in 2,000 of these fails (21 where it was found); with it about 1 in 20,000 (2).

    The trials measure a lower bound of the rounding, so a step that predicts a little more than they saw can still
    fail, as converged=False and honestly: at most 6 may (Poisson: 21 expected without the rule, 2 with it).
    """
    t, ys = exponential_fits(40000)
    failed = [(i, res.message) for i, y in enumerate(ys) if not (res := fit(t, y, x_scale=X_SCALE)[0]).converged]
    assert len(failed) <= 6, failed[:5]
