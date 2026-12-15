"""Gauss-Newton at a minimiser whose loss rounds far beyond ``8 * eps * abs(f)`` (#191).

For a least-squares loss with small residuals against the data they are the difference of (``r = model - y`` with
``abs(r)`` about 0.01 and ``abs(y)`` about 1.5), each residual carries an absolute error of about ``eps * abs(y_i)``, so
the loss carries about ``eps * sum(abs(r_i) * abs(y_i))``: ten or twenty times the solvers' bound ``rounding_noise``.
At the minimiser the Gauss-Newton step then raises the loss by more than the bound whatever its length, the line search
fails, and the run ended as ``line search failed`` (``converged=False``). The trials along the step now measure the
rounding (:func:`piazzi._stopping.noise_after_rejection`, as in dog-leg), and a step that predicts no more than that
ends the run as converged.

Which fits fail depends on rounding (about 1 in 2,500 with ``x_scale``, 1 in 13,000 without), so the default test
keeps one that fails here and the slow sweep is large enough to fail without the rule on any platform.
"""

import pytest
import torch

import piazzi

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
    """Fit 380 of 400: the loss bound is 2.2e-18, the rounding of the loss 2.8e-17, and the line search failed."""
    t, ys = exponential_fits(400)
    y = ys[380]
    res, residuals = fit(t, y)
    # The premise: the bound is far below the rounding of the loss at this point.
    r = residuals(res.x)
    bound = piazzi._stopping.rounding_noise(res.fun.item(), D)
    assert torch.finfo(D).eps * (r.abs() * y.abs()).sum().item() > 5 * bound
    assert res.converged, res.message
    assert res.message == "predicted decrease below rounding noise"
    reference, _ = fit(t, y, x_scale=X_SCALE)
    assert torch.allclose(res.x, reference.x, rtol=1e-6)


@pytest.mark.slow
def test_gauss_newton_with_x_scale_rarely_fails_on_24000_exponential_fits():
    """Without the rule about 1 in 2,500 of these fails (9 where it was found); with it about 1 in 24,000.

    The trials measure a lower bound of the rounding, so a step that predicts a little more than they saw can still
    fail, as converged=False and honestly: the bound allows three.
    """
    t, ys = exponential_fits(24000)
    failed = [(i, res.message) for i, y in enumerate(ys) if not (res := fit(t, y, x_scale=X_SCALE)[0]).converged]
    assert len(failed) <= 3, failed[:5]
