"""The tests behind the solvers' stopping rules: tolerances, rounding noise and the resolution of ``x``.

The rules that a single run and the vectorised phases of a batched run
(:class:`piazzi._levenberg_marquardt.LevenbergMarquardtPhases`) share are written once, for tensors of shape ``(B,)``,
one entry per problem, and give a tensor. A single run passes zero-dimensional float64 tensors (:func:`num` and
:func:`flag` make them from Python numbers) and reads the answer back with ``float``, ``int`` or ``bool``: float64
arithmetic is that of Python floats, in the same order, so that a single run stays bit for bit as it was. Where Python
short-circuits (``and``, ``or``, a division behind a guard) a rule evaluates both sides and masks the result.
"""

from __future__ import annotations

import sys
from typing import Any

import torch

from ._tensors import flag, lane, num, retract, transfer  # noqa: F401 (re-exported for the rules' callers)

# How many units in the last place an entry of x may change by and still count as unmoved.
# Tuned on a float32 benchmark (Rosenbrock from random starts, SE(3) registration with data
# perturbed by an ulp, robust and far-off exponential fits, scaled objectives, runs capped by
# max_iter; see #19 and #25): there, it let every run that reached a minimiser report
# convergence, and no run that had not. 32 left an L-BFGS registration on 1 in 200 perturbed
# data sets one step short (45 ulps), so 64 leaves a margin. A heuristic, not a guarantee.
RESOLUTION_ULPS = 64


def over(a: float, b: torch.Tensor) -> torch.Tensor:
    """``a / b`` for a float ``a``, rounded as a Python division.

    PyTorch computes ``float / tensor`` as ``float * tensor.reciprocal()``, which can round differently.
    """
    return torch.full_like(b, a) / b


def gain_ratio(actual: Any, pred: Any) -> Any:
    """The decrease ``actual`` against the decrease ``pred`` that a model predicted, ``pred`` floored at ``1e-20``."""
    return actual / pred.clamp(min=1e-20)


def accept_trial(moved: Any, fn: Any, f_val: Any, pred: Any, rho: Any, small: Any, min_gain: float) -> Any:
    """Whether a trust-region trial is accepted on its loss ``fn`` against the current ``f_val``.

    It must have moved and have a finite loss, and either a gain ratio ``rho`` above ``min_gain``, or a model that
    predicts no decrease (``pred <= 0``) and a loss that did not rise, or a step below ``step_tol`` (``small``, see
    :func:`trial_small`): at a minimiser the model predicts no decrease and the gain ratio would reject the zero step
    forever. A non-finite trial value is never accepted (``-inf`` would give ``rho = +inf``).
    """
    return moved & torch.isfinite(fn) & ((rho > min_gain) | ((pred <= 0) & (fn <= f_val)) | small)


def cut_by_cap(size: Any, max_step: Any) -> Any:
    """Whether a step of max-norm ``size`` is as long as ``max_step`` allows (to rounding), so probably cut to it.

    Its length is then that of the cap, not an estimate of the distance to the minimiser: with a cap below ``step_tol``
    it must not end the run.
    """
    return size >= 0.999 * max_step


def trial_small(step_max: Any, fn: Any, f_val: Any, noise: Any, step_tol: float) -> Any:
    """Whether a step of max-norm ``step_max`` is below ``step_tol`` and its loss rose by no more than ``noise``."""
    return (step_max < step_tol) & (fn <= f_val + noise)


def entry_scales(manifold, x: torch.Tensor, *, batch: bool = False) -> torch.Tensor:
    """The scale of each entry of ``x``, floored at ``sqrt(eps)`` times the largest one.

    The scale is ``|x|``, or the manifold's :meth:`~piazzi.Manifold.entry_scale`. The floor
    gives entries at or near 0 (a parameter whose value is 0, a translation at the origin) a
    usable scale, and is small enough that a small parameter next to a large one still moves
    visibly.

    ``x`` is one point, or with ``batch`` one per row (``(B, N)``, each floored at its own largest scale). The floor of
    a batch is computed in float64, as the single point's (from its largest scale as a Python float), then cast.
    """
    scale = x.abs() if manifold is None else manifold.entry_scale(x)
    root_eps = torch.finfo(x.dtype).eps ** 0.5
    if not batch:
        return scale.clamp(min=root_eps * scale.max().item())
    floor = transfer(lane(scale.amax(-1, keepdim=True)) * root_eps, scale.device, scale.dtype)
    return torch.maximum(scale, floor)


def within(manifold, x: torch.Tensor, x_new: torch.Tensor, relative: float, *, batch: bool = False) -> Any:
    """Whether every entry of ``x_new`` is within ``relative`` times its scale of ``x``.

    A bool for one point; with ``batch`` (one point per row), a boolean tensor with one entry per row.
    """
    close = (x_new - x).abs() <= relative * entry_scales(manifold, x, batch=batch)
    return close.all(-1) if batch else bool(close.all())


def unmoved(manifold, x: torch.Tensor, x_new: torch.Tensor, *, batch: bool = False) -> Any:
    """Whether ``x_new`` is within the resolution of ``x``.

    That is, every entry is within ``RESOLUTION_ULPS`` units in the last place of its scale
    (see :func:`entry_scales`). A Newton-like step (the Gauss-Newton step, an L-BFGS step from its memory) estimates the
    distance to the minimiser, so when it leaves ``x`` unmoved in this sense, ``x`` is a
    minimiser to working precision and any change in the loss along the step is rounding
    noise. Comparing points entry by entry (rather than the step with ``max|x|``) keeps small
    parameters next to large ones from counting as converged early, and works on manifolds,
    where the step lives in tangent coordinates. With ``batch``, one point per row and one answer per row.
    """
    return within(manifold, x, x_new, RESOLUTION_ULPS * torch.finfo(x.dtype).eps, batch=batch)


def function_change_small(ftol: float, f_old: Any, f_new: Any) -> Any:
    """Whether ``|f_old - f_new| <= ftol * max(|f_old|, |f_new|, tiny)``; never for ``ftol = 0``."""
    if not ftol > 0:
        return torch.zeros_like(f_new, dtype=torch.bool)
    scale = torch.maximum(f_old.abs(), f_new.abs()).clamp(min=sys.float_info.min)
    return (f_old - f_new).abs() <= ftol * scale


def rounding_noise(value: Any, dtype: torch.dtype) -> Any:
    """The rounding noise of a loss ``value`` computed in ``dtype``: ``8 * eps * abs(value)``.

    Two evaluations of the same loss on different code paths, or at points that rounding cannot tell apart, may differ
    by this much; the solvers treat a change of the loss within it as no change.
    """
    return 8 * torch.finfo(dtype).eps * abs(value)


def below_noise(pred: Any, f_new: Any, f_val: Any, dtype: torch.dtype) -> Any:
    """Whether a model predicts less than the rounding noise of ``f_val`` and the loss did not measurably rise.

    ``pred`` is the predicted decrease, ``f_new`` the loss at the trial point and ``f_val`` the current one. A failed
    trial for which this holds says that the current point is a minimiser to working precision.
    """
    noise = rounding_noise(f_val, dtype)
    return (pred <= noise) & torch.isfinite(f_new) & (f_new <= f_val + noise)


# What the rejected trials from the current point measured (noise_after_rejection): the rounding of the loss, and the
# length and the rise of the last sample. Nothing at a new point.
NO_MEASURE = (0.0, 0.0, 0.0)


def noise_after_rejection(
    measure: tuple, cut: Any, t: Any, step_max: Any, step_tol: float, pred: Any, fn: Any, f_val: Any, noise: Any
) -> tuple:
    """The rounding of the loss that the rejected trials from the current point measured, after one more.

    ``measure`` is ``(seen, last_t, last_rise)``: the rounding measured so far (``0`` for none), and the length and the
    rise of the last sample (``last_t = 0`` for none). A sample is a trial on the one ray from the point that the
    rejected trials share (``cut``: dog-leg's Cauchy step cut at the radius, or a step of Gauss-Newton's backtracking
    search), of length ``t`` along it (any unit), below ``step_tol`` (max-norm ``step_max``), that the model predicts
    to change the loss by at most the rounding noise ``noise`` (``pred``), and whose finite loss ``fn`` rose by more
    than that noise.

    Along a ray, a loss that is a quadratic ``a t + c t^2 / 2`` with ``a < 0`` (a descent direction) and that rises
    at ``t`` has ``c > 0``: its rise per unit length, ``a + c t / 2``, falls as the step shrinks, and a loss with a
    kink at ``x`` along the ray (a rise linear in ``t``) keeps it. A sample shorter than the last whose rise per unit
    length at least doubled shows two rises that neither gives: they are rounding, and the smaller of the two
    measures it. Tensors of shape ``(B,)``.
    """
    seen, last_t, last_rise = measure
    rise = fn - f_val
    sample = cut & (step_max < step_tol) & (pred <= noise) & torch.isfinite(fn) & (rise > noise)
    confirmed = sample & (t < last_t) & (rise * last_t >= 2 * last_rise * t)
    seen = torch.where(confirmed, torch.maximum(seen, torch.minimum(rise, last_rise)), seen)
    return seen, torch.where(sample, t, last_t), torch.where(sample, rise, last_rise)


def gradient_small(gtol: float, g_max: float) -> bool:
    """Whether the max-norm of the gradient is at most ``gtol``; never for ``gtol = 0``."""
    return gtol > 0 and g_max <= gtol


def relative_step_small(xtol: float, x: torch.Tensor, x_new: torch.Tensor, *, batch: bool = False) -> Any:
    """Whether ``|x_new - x| <= xtol * (xtol + |x|)`` in the 2-norm; never for ``xtol = 0``.

    As in Ceres Solver, the norms are those of the stored point: for a point on a manifold the
    change of its entries (the matrix of a pose, say), not of the tangent step, whose units
    (radians next to lengths) have no common scale to compare with ``|x|``. With ``batch`` (one flat point per row),
    one answer per row, with the norms compared in float64 as a single point's.
    """
    if batch:
        if not xtol > 0:
            return torch.zeros(x.shape[0], dtype=torch.bool, device="cpu")
        change, size = lane(torch.linalg.vector_norm(x_new - x, dim=-1)), lane(torch.linalg.vector_norm(x, dim=-1))
        return change <= xtol * (xtol + size)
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
