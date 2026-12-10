"""The tests behind the solvers' stopping rules: tolerances, rounding noise and the resolution of ``x``."""

from __future__ import annotations

import math
import sys

import torch

from ._tensors import retract, transfer

# How many units in the last place an entry of x may change by and still count as unmoved.
# Tuned on a float32 benchmark (Rosenbrock from random starts, SE(3) registration with data
# perturbed by an ulp, robust and far-off exponential fits, scaled objectives, runs capped by
# max_iter; see #19 and #25): there, it let every run that reached a minimiser report
# convergence, and no run that had not. 32 left an L-BFGS registration on 1 in 200 perturbed
# data sets one step short (45 ulps), so 64 leaves a margin. A heuristic, not a guarantee.
RESOLUTION_ULPS = 64


def entry_scales(manifold, x: torch.Tensor) -> torch.Tensor:
    """The scale of each entry of ``x``, floored at ``sqrt(eps)`` times the largest one.

    The scale is ``|x|``, or the manifold's :meth:`~piazzi.Manifold.entry_scale`. The floor
    gives entries at or near 0 (a parameter whose value is 0, a translation at the origin) a
    usable scale, and is small enough that a small parameter next to a large one still moves
    visibly.
    """
    scale = x.abs() if manifold is None else manifold.entry_scale(x)
    return scale.clamp(min=torch.finfo(x.dtype).eps ** 0.5 * scale.max().item())


def within(manifold, x: torch.Tensor, x_new: torch.Tensor, relative: float) -> bool:
    """Whether every entry of ``x_new`` is within ``relative`` times its scale of ``x``."""
    return bool(((x_new - x).abs() <= relative * entry_scales(manifold, x)).all())


def unmoved(manifold, x: torch.Tensor, x_new: torch.Tensor) -> bool:
    """Whether ``x_new`` is within the resolution of ``x``.

    That is, every entry is within ``RESOLUTION_ULPS`` units in the last place of its scale
    (see :func:`entry_scales`). A Newton-like step (the Gauss-Newton step, an L-BFGS step from its memory) estimates the
    distance to the minimiser, so when it leaves ``x`` unmoved in this sense, ``x`` is a
    minimiser to working precision and any change in the loss along the step is rounding
    noise. Comparing points entry by entry (rather than the step with ``max|x|``) keeps small
    parameters next to large ones from counting as converged early, and works on manifolds,
    where the step lives in tangent coordinates.
    """
    return within(manifold, x, x_new, RESOLUTION_ULPS * torch.finfo(x.dtype).eps)


def function_change_small(ftol: float, f_old: float, f_new: float) -> bool:
    """Whether ``|f_old - f_new| <= ftol * max(|f_old|, |f_new|, tiny)``; never for ``ftol = 0``."""
    return ftol > 0 and abs(f_old - f_new) <= ftol * max(abs(f_old), abs(f_new), sys.float_info.min)


def rounding_noise(value: float, dtype: torch.dtype) -> float:
    """The rounding noise of a loss ``value`` computed in ``dtype``: ``8 * eps * abs(value)``.

    Two evaluations of the same loss on different code paths, or at points that rounding cannot tell apart, may differ
    by this much; the solvers treat a change of the loss within it as no change.
    """
    return 8 * torch.finfo(dtype).eps * abs(value)


def below_noise(pred: float, f_new: float, f_val: float, dtype: torch.dtype) -> bool:
    """Whether a model predicts less than the rounding noise of ``f_val`` and the loss did not measurably rise.

    ``pred`` is the predicted decrease, ``f_new`` the loss at the trial point and ``f_val`` the current one. A failed
    trial for which this holds says that the current point is a minimiser to working precision.
    """
    noise = rounding_noise(f_val, dtype)
    return pred <= noise and math.isfinite(f_new) and f_new <= f_val + noise


def gradient_small(gtol: float, g_max: float) -> bool:
    """Whether the max-norm of the gradient is at most ``gtol``; never for ``gtol = 0``."""
    return gtol > 0 and g_max <= gtol


def relative_step_small(xtol: float, x: torch.Tensor, x_new: torch.Tensor) -> bool:
    """Whether ``|x_new - x| <= xtol * (xtol + |x|)`` in the 2-norm; never for ``xtol = 0``.

    As in Ceres Solver, the norms are those of the stored point: for a point on a manifold the
    change of its entries (the matrix of a pose, say), not of the tangent step, whose units
    (radians next to lengths) have no common scale to compare with ``|x|``.
    """
    if not xtol > 0:
        return False
    return torch.linalg.vector_norm(x_new - x).item() <= xtol * (xtol + torch.linalg.vector_norm(x).item())


def start_verdict(f: torch.Tensor, n_free: int, limits: tuple[torch.Tensor, torch.Tensor] | None = None):
    """``(converged, message)`` if the run ends at ``x0``, else None.

    It ends, as not converged, when the loss ``f`` is not finite there, and, as converged, when there is nothing to
    optimise: no tangent coordinates (``n_free = 0``, a manifold with no degrees of freedom such as a ``Subset`` with
    every entry fixed), or ``limits`` that fix every coordinate.
    """
    if not torch.isfinite(f):
        return False, "objective is not finite at x0"
    if n_free == 0 or (limits is not None and torch.equal(*limits)):
        return True, "no free parameters"
    return None


def gradient_verdict(g_max: float, gtol: float, projected: bool = False) -> str | None:
    """The message that ends a run, as converged, at a point whose gradient has max-norm ``g_max``, else None.

    A gradient that is exactly zero (``projected``: the projected gradient, with bounds) always ends it, whatever the
    curvature (``H`` may be singular there); one at most ``gtol`` ends it when ``gtol`` is on.
    """
    if g_max == 0:
        return "projected gradient is zero" if projected else "gradient is zero"
    if gradient_small(gtol, g_max):
        return "gradient below gtol"
    return None


def step_small(step: torch.Tensor, x: torch.Tensor, manifold, step_tol: float, xtol: float) -> bool:
    """Whether ``step`` (in tangent coordinates, on the solve side) is below ``step_tol`` or ``xtol`` from ``x``.

    Below ``step_tol`` in the max-norm, or, with ``xtol > 0``, such that the change of ``x`` along it is below
    ``xtol`` relative to ``x`` (:func:`relative_step_small`). The solvers apply it to a step that estimates the distance
    to the minimiser (the Gauss-Newton step), never to a damped or backtracked one.
    """
    if step.abs().max().item() < step_tol:
        return True
    return xtol > 0 and relative_step_small(xtol, x, retract(manifold, x, transfer(step, x.device, x.dtype)))
