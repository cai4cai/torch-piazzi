"""L-BFGS, and BFGS with a dense inverse Hessian, with an Armijo, strong Wolfe or Hager-Zhang line search."""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any, Literal

import torch

from ._arguments import check_tolerances
from ._bounds import parse_bounds, projected_gradient_norm, step_in_box, step_to_bound
from ._evaluation import ScalarEvaluator
from ._lbfgsb import bounded_direction
from ._line_search import (
    NonmonotoneRows,
    NonmonotoneTracker,
    armijo_ok,
    armijo_search,
    check_nonmonotone,
    curvature_steps,
    quadratic_step,
)
from ._manifolds import (
    Manifold,
    Scaled,
    XScale,
    coordinate_scale,
    rescales_vectors,
    scaled_manifold,
    unscaled_gradient,
)
from ._progress import progress_handler
from ._requests import FUN_GRAD, TRIAL, Requests, relay, solver
from ._results import Callback, OptimizeResult, RunReport
from ._scalar_phases import EVALUATE, CurvatureSearches
from ._stopping import (
    RESOLUTION_ULPS,
    function_change_small,
    gradient_verdict,
    over,
    relative_step_small,
    rounding_noise,
    start_verdict,
    unmoved,
    within,
)
from ._tensors import check_x0, dot, flag, lane, matvec, max_lane, num, per_row, retract, transfer

LineSearch = Literal["armijo", "gll", "zh_average", "strong_wolfe", "hager_zhang"]

__all__ = ["bfgs", "lbfgs", "quasi_newton"]

# How far (in units in the last place of each entry's scale) the full step of a backtracked
# L-BFGS step may move x for that step to count towards step_tol: 16 times the resolution of x,
# a 6x margin over the largest full step seen at a float32 noise floor (171 ulps), and far
# below sqrt(eps) (~2900 ulps in float32), which admitted full steps of 0.35 at |x| ~ 1000.
NEAR_ULPS = 16 * RESOLUTION_ULPS

# The fraction of the curvature that a backtracked step's failed first trial implies below which its curvature
# pair is taken as rounding noise and skipped. Noise-made pairs at a float32 noise floor measured 3 to 5 % of
# the bound, sound pairs 70 % and more; 0.25 skipped sound pairs on the NIST benchmark.
NOISY_CURVATURE = 0.1
# The built-in stall rule: an accepted step from the memory whose change of x is at most STEP_REL of x (in the 2-norm,
# as Ceres's ``parameter_tolerance``) ends the run where the relative gradient is at most ``eps ** (1 / 3)`` as well
# (Dennis and Schnabel: 6e-6 in float64, 5e-3 in float32, where a gradient near a minimiser is rounding noise). A step
# is also short when the memory underestimates the curvature along a curved valley, with the gradient far from zero.
STEP_REL = 1e-12
STEP_ULPS = 16  # in float32 the rule is 16 units in the last place of x, which 1e-12 of x is far below


def stall_step(eps: float) -> float:
    """The relative step of the built-in stall rule: ``STEP_REL``, or ``STEP_ULPS`` units in the last place."""
    return max(STEP_REL, STEP_ULPS * eps)


def built_in_step(step_tol: float, xtol: float, eps: float) -> float:
    """The relative step that stands in for ``step_tol`` (:func:`stall_step`), or 0 when you set ``step_tol``/``xtol``.

    It judges the full step for the stall rule and the last trial of a failed search for the rules of #131 and #198,
    which would otherwise never fire by default.
    """
    return 0.0 if step_tol > 0 or xtol > 0 else stall_step(eps)


# The rules of an iteration, written once for a single run and for the vectorised phases of a batched run: float64 and
# boolean tensors with one entry per problem, on the CPU. A single run passes zero-dimensional ones (``num``, ``flag``).

# The verdicts of a failed line search: a minimiser to working precision, or none (0).
SEARCH_VERDICTS = {
    1: "step below the resolution of x",
    2: "step below step_tol",
    3: "predicted decrease below rounding noise",
}
# The verdicts of an accepted step that leaves x unchanged and ends the run as converged; otherwise (0) it ends as not
# converged, with UNMOVED.
ZERO_STEP_VERDICTS = {1: "predicted decrease below rounding noise", 2: "step below step_tol"}
UNMOVED = "step does not change x"
UNDERFLOW = "squared gradient underflowed"
STEP_UNDERFLOW = "step length underflowed"
# The verdicts of an accepted step that end the run as converged, or none (0).
STEP_VERDICTS = {1: "step below step_tol", 2: "function change below ftol", 3: "step and gradient below tolerance"}


def not_descent(gtd: Any, norms: Any, eps: float) -> Any:
    """Whether a direction ``d`` with slope ``gtd = g.d`` does not descend.

    That is, ``gtd`` is not finite or not below ``-eps |g| |d|`` (``norms``): relative to the scale of ``g`` and ``d``,
    so that an objective with tiny gradients still descends.
    """
    return ~torch.isfinite(gtd) | (gtd >= -eps * norms)


def first_step(
    lr: float, used_memory: Any, g_sum: Any, d_max: Any, max_step: float, gtd: Any, noise: Any, initial: Any
) -> tuple[Any, Any]:
    """The first trial step along ``d`` and the largest length allowed by ``max_step``.

    ``lr``, times ``min(1, 1 / |g|_1)`` without curvature pairs (``g_sum``), capped so that no coordinate moves more
    than ``max_step`` (``d_max``, the max-norm of ``d``). On the first iteration without bounds (``initial``),
    allow a longer normalised step when only its predicted decrease exceeds the rounding noise.
    """
    tiny = torch.finfo(g_sum.dtype).tiny
    unit = over(1.0, g_sum.clamp(min=tiny))  # 1 / |g|_1
    t = torch.where(used_memory, lr, lr * unit.clamp(max=1.0))
    cap = over(max_step, d_max.clamp(min=1e-12))
    # At the start, -lr*g predicts a decrease quadratic in the loss scale, while the noise is linear (#133), so a
    # tiny loss can hide the decrease of the step above. The normalised step lr / |g|_1 is linear in the scale too.
    # Only the start qualifies: a failed search near a minimiser can already have exhausted the useful steps.
    scaled_cap = over(max_step, d_max.clamp(min=tiny))
    normalised = torch.minimum(lr * unit, scaled_cap)
    hidden = initial & (-lr * gtd <= noise) & torch.isfinite(normalised) & (-normalised * gtd > noise)
    return torch.where(hidden, normalised, torch.minimum(t, cap)), torch.where(hidden, scaled_cap, cap)


def search_verdict(
    first_unmoved: Any,
    f_new: Any,
    f_val: Any,
    noise: Any,
    step0_small: Any,
    pred: Any,
    last_small: Any,
    near: Any,
    last_pred: Any,
) -> Any:
    """The code (:data:`SEARCH_VERDICTS`) of what a failed line search shows, or 0.

    A minimiser to working precision when its first trial left ``x`` unmoved; or when its last trial ``f_new`` did not
    measurably rise above ``f_val`` (by more than ``noise``) and the full step was below ``step_tol``
    (``step0_small``), or the decrease predicted (``pred``) is below the noise, or the last trial, from the memory,
    was below ``step_tol`` (``last_small``) and either the full step barely moved ``x`` (``near``) or the decrease that
    the slope predicts at that trial (``last_pred``, 0 without a finite first trial) is above the noise although the
    loss did not move: a gradient made of rounding noise, as from a curvature history inflated by it at a float32
    noise floor, which proposes a full step thousands of ulps long (#198). The rule does not depend on the sign or
    the size of the loss.
    """
    flat = torch.isfinite(f_new) & (f_new <= f_val + noise)
    code = torch.where(
        step0_small, 2, torch.where(pred <= noise, 3, torch.where(last_small & (near | (last_pred > noise)), 2, 0))
    )
    return torch.where(first_unmoved, 1, torch.where(flat, code, 0))


def after_failure(stalled: Any, verdict: Any, used_memory: Any, fails: Any) -> tuple[Any, Any, Any]:
    """``(stalled, new, ends)`` after a failed line search with ``verdict``, given the ``stalled`` verdict so far.

    A failure from the memory gives the verdict; steepest-descent attempts, whose unscaled step and prediction say
    nothing about the distance to the minimiser, keep that of the last such failure (``new``: the verdict and its
    point were replaced). The run ends after two failures in a row or one of a steepest-descent step, as converged
    when the verdict is a minimiser.
    """
    new = used_memory | (stalled == 0)
    return torch.where(new, verdict, stalled), new, (fails >= 2) | ~used_memory


def noisy_curvature(t: Any, t0: Any, sy: Any, gtd: Any, c1: float) -> Any:
    """Whether a step cut back from ``t0`` to ``t`` has a curvature ``sy`` made of rounding noise.

    A backtracked step's failed (finite) first trial bounds the curvature along ``d`` from below (on a quadratic,
    ``sy >= 2 (1 - c1) |g.d| t^2 / t0``); a pair far below that bound would inflate the inverse Hessian (#131).
    """
    bound = NOISY_CURVATURE * 2 * (1 - c1) * -gtd * t * t / t0
    return (t < t0) & (sy < bound)


def zero_step_verdict(pred: Any, noise: Any, step0_small: Any) -> Any:
    """The code (:data:`ZERO_STEP_VERDICTS`) of an accepted step that leaves ``x`` unchanged, or 0 (not converged).

    Every later iteration would repeat it. It is a stationary point to working precision when the model predicts no
    more than the rounding ``noise`` (a gradient of rounding size, not exactly zero, at a minimiser), and below your
    ``step_tol`` or ``xtol`` when the full step was below it too (``step0_small``), as for a backtracked step: where
    the loss rounds beyond the bound of the noise, as on SO(3) with a rounded retraction, only your criterion can end
    the run. Counting every zero step ended NIST's Bennett5 at 0.6 digits (a plateau, #202), where the full step was
    1.7e-8 against ``step_tol=1e-8``; the built-in rule does not count it: with its gradient check, a zero step also
    ended Lanczos3 on a plateau.
    """
    return torch.where(pred <= noise, 1, torch.where(step0_small, 2, 0))


def relative_gradient_small(g_max: Any, x_max: Any, x0_max: Any, f: Any, f0: Any, eps: float) -> Any:
    """Whether the relative gradient is at most ``r = eps ** (1 / 3)`` by two measures (Dennis and Schnabel).

    Both ``g_max * max(x_max, x0_max) <= r * max(abs(f), r * abs(f0))`` and ``g_max * max(x_max, 1) <=
    r * max(abs(f), 1)`` must hold, for the max-norms ``g_max`` of the gradient and ``x_max``, ``x0_max`` of the point
    and of the start, and the losses ``f`` and ``f0`` at the point and at the start. The first has no units, and its
    floor ``r * abs(f0)`` lets a run that ends at a zero loss pass; but from a far start ``f0`` is huge and the floor
    lets almost any gradient pass (in float32 from Rosenbrock's (-120, 100), a gradient of 2e5). The second, with the
    unit typical sizes of Dennis and Schnabel, is loose where the loss is far below 1 (MGH17), which the first is not.
    Neither alone kept every far start and every small loss from a stall that is not a minimiser. The values are
    float64 tensors on the CPU, one entry per problem (a single run passes zero-dimensional ones, ``num``).
    """
    rel = eps ** (1 / 3)
    scale_free = g_max * torch.maximum(x_max, x0_max) <= rel * torch.maximum(abs(f), rel * abs(f0))
    unit = g_max * torch.clamp(x_max, min=1.0) <= rel * torch.clamp(abs(f), min=1.0)
    return scale_free & unit


def step_verdict(
    step_small: Any,
    step0_small: Any,
    near: Any,
    decrease: Any,
    noise: Any,
    ftol: float,
    f_start: Any,
    f: Any,
    stalled: Any = False,
    step0_stalled: Any = False,
) -> Any:
    """The code (:data:`STEP_VERDICTS`) of an accepted step from the memory that ends the run, or 0.

    A short step (``step_small``) counts if the full step was short too (``step0_small``), if the full step barely
    moved ``x`` (``near``), or if it made no measurable progress (``decrease`` within ``noise``); a change of the loss
    from ``f_start`` to ``f`` within ``ftol`` ends the run on its own. ``stalled`` is the built-in rule (a relative step
    of at most ``STEP_REL`` where the relative gradient is small), which needs the same conditions on the step, with
    the full step judged by the built-in relative step too (``step0_stalled``): a run that converges to ``x = 0``
    with a zero loss makes progress at every step, so only the full step shows that it is done.
    """
    by_ftol = function_change_small(ftol, f_start, f)
    evidence = step0_small | near | (decrease <= noise)
    stall = stalled & (evidence | step0_stalled)
    return torch.where(step_small & evidence, 1, torch.where(by_ftol, 2, torch.where(stall, 3, 0)))


# The messages of a run that your own tolerance ended where the gradient is not small: not converged.
UNSUPPORTED = {code: f"{STEP_VERDICTS[code]}, but the gradient is not small" for code in (1, 2)}
# What the gradient is compared with there (``supported``), chosen on 2,700 such stops on NIST and MGH, with six
# settings of the tolerances: fewer false claims than any rule on the decrease that the memory predicts.
FALLEN, FLAT, STATIONARY, VANISHED = 1e-3, 1e-4, 1e-7, 1e-10


def free_gradient(x: torch.Tensor, g: torch.Tensor, lb: torch.Tensor, ub: torch.Tensor) -> torch.Tensor:
    """The gradient without the entries that push ``x`` out of the box at a bound it is on, all shaped ``(n,)``.

    Unlike the projected gradient, whose entries are at most the distance to a bound (a length, in the units of ``x``),
    it is the gradient of the loss wherever ``x`` can move.
    """
    return g.masked_fill(((x <= lb) & (g > 0)) | ((x >= ub) & (g < 0)), 0.0)


def slopes(
    manifold: Manifold | None, x: torch.Tensor, g: torch.Tensor, path: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """How much the loss changes, to first order, for three changes of one coordinate (the largest over them).

    The changes are the coordinate's size, its size or 1 if that is larger, and the length of its path in the run.
    ``g`` and ``path`` (the sum of ``abs(step)``) are in the coordinates of the steps (of ``x_scale``), shaped
    ``(..., t)``, and ``x`` is shaped ``(..., n)``. The size is the larger of ``abs(x)``, in those coordinates, and the
    path. On a manifold the entries of ``x`` are not the coordinates of a step, and a translation far from the origin
    says nothing about a rotation: there the size is the path, or 1 (``x_scale`` is what the user calls a typical size).
    """
    size = path
    if manifold is None:
        size = torch.maximum(path, x.abs())
    elif rescales_vectors(manifold):
        scale = manifold.scale_for(x, g) if isinstance(manifold, Scaled) else 1.0
        size = torch.maximum(path, (x / scale).abs())
    typical = (g.abs() * size.clamp(min=1.0)).amax(-1)
    relative = (g.abs() * size).amax(-1) if manifold is None or rescales_vectors(manifold) else typical
    return relative, typical, (g.abs() * path).amax(-1)


def supported(relative: Any, typical: Any, travelled: Any, f: Any, f0: Any, noise: Any, eps: float) -> Any:
    """Whether the gradient supports a claim of convergence where your ``step_tol``, ``xtol`` or ``ftol`` ends a run.

    Those only say that the last step was short or changed the loss little, as any step does along a curved valley whose
    curvature the memory overestimates: ``lbfgs`` ended NIST's MGH09 so, at three times the minimum (#221). The decrease
    that the memory predicts does not tell either: it is as small there, for the same reason. The gradient does not
    depend on the memory. ``relative``, ``typical`` and ``travelled`` are its :func:`slopes`. Two things must hold:

    - the slope has fallen: ``travelled``, the decrease that the path of the run would give at the present slope, is at
      most ``FALLEN`` of the decrease since the start, ``f0 - f`` (or within the loss's rounding ``noise``). This has no
      units and no origin, and a constant added to the loss does not change it, but after a far start it always holds.
    - the slope is small: ``relative <= FLAT * abs(f)``, or, for a loss close to zero, of which the slope is no small
      fraction at any minimiser, ``typical <= STATIONARY * max(abs(f), 1)``, or the loss is gone: below ``VANISHED`` of
      ``f0`` and ``FLAT`` itself (after a far start the first is true all along a valley).

    The 1 and ``FLAT`` in the last line are absolute: a loss in tiny units (multiplied by 1e-9) passes it more easily.

    In float32 ``FLAT`` is ``eps ** (1 / 3)`` and ``STATIONARY`` ``1e3 * eps``, since a gradient near a minimiser is
    rounding noise. The values are float64 tensors, one entry per problem (a single run passes zero-dimensional ones).
    """
    flat = relative <= max(FLAT, eps ** (1 / 3)) * abs(f)
    stationary = typical <= max(STATIONARY, 1e3 * eps) * torch.clamp(abs(f), min=1.0)
    fallen = travelled <= FALLEN * (f0 - f) + noise
    vanished = (abs(f) <= VANISHED * abs(f0)) & (abs(f) <= FLAT)
    return fallen & (flat | stationary | vanished)


class LimitedMemory:
    """The L-BFGS inverse Hessian: the last ``size`` curvature pairs, applied by the two-loop recursion.

    Update the stored pairs only through ``update`` and ``clear`` to keep the cached coefficients in sync.
    """

    def __init__(self, size: int):
        self.size = size
        self._steps: list[torch.Tensor] = []
        self._gradient_changes: list[torch.Tensor] = []
        self._rho: list[torch.Tensor] = []
        self._scale: torch.Tensor | None = None
        self._host: list[tuple[torch.Tensor, torch.Tensor]] = []  # the first pairs on the CPU in float64 (L-BFGS-B)

    def __bool__(self) -> bool:
        return bool(self._steps)

    def clear(self) -> None:
        self._steps.clear()
        self._gradient_changes.clear()
        self._rho.clear()
        self._host.clear()
        self._scale = None

    def update(self, s: torch.Tensor, y: torch.Tensor) -> None:
        self._steps.append(s)
        self._gradient_changes.append(y)
        self._scale = None
        if len(self._steps) > self.size:
            self._steps.pop(0)
            self._gradient_changes.pop(0)
            if self._rho:
                self._rho.pop(0)
            if self._host:
                self._host.pop(0)

    def host_pairs(self) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
        """The stored steps and gradient changes on the CPU in float64 (for L-BFGS-B), each pair moved there once."""
        for s, y in zip(self._steps[len(self._host) :], self._gradient_changes[len(self._host) :], strict=True):
            self._host.append((transfer(s, "cpu", torch.float64), transfer(y, "cpu", torch.float64)))
        return [s for s, _ in self._host], [y for _, y in self._host]

    def direction(self, g: torch.Tensor) -> torch.Tensor:
        """``-H g`` for the inverse Hessian ``H`` of the stored pairs, with ``H = (s.y / y.y) I`` before them."""
        # Fill the cache lazily: L-BFGS-B reads the pairs through host_pairs and does not use these coefficients.
        for i in range(len(self._rho), len(self._steps)):
            self._rho.append(1.0 / dot(self._gradient_changes[i], self._steps[i]))
        pairs = list(zip(self._steps, self._gradient_changes, self._rho, strict=True))
        qv = -g
        alphas = []
        for s_, y_, rho in reversed(pairs):
            a = rho * dot(s_, qv)
            qv = qv - a * y_
            alphas.append(a)
        if pairs:
            if self._scale is None:
                s, y, _ = pairs[-1]
                self._scale = dot(s, y) / dot(y, y)
            qv = qv * self._scale
        for (s_, y_, rho), a in zip(pairs, reversed(alphas), strict=True):
            b = rho * dot(y_, qv)
            qv = qv + s_ * (a - b)
        return qv


class DenseMemory:
    """The full BFGS inverse Hessian, an ``(n, n)`` matrix updated by every curvature pair.

    It starts as ``(s.y / y.y) I`` from the first pair (Nocedal and Wright, eq. 6.20) and is
    updated as ``H <- (I - rho s y^T) H (I - rho y s^T) + rho s s^T`` with ``rho = 1 / s.y``, in ``O(n^2)``.
    """

    def __init__(self) -> None:
        self.H: torch.Tensor | None = None

    def __bool__(self) -> bool:
        return self.H is not None

    def clear(self) -> None:
        self.H = None

    def update(self, s: torch.Tensor, y: torch.Tensor) -> None:
        sy = dot(s, y)
        if self.H is None:
            self.H = torch.eye(s.numel(), dtype=s.dtype, device=s.device) * (sy / dot(y, y))
        rho = 1.0 / sy
        hy = matvec(self.H, y)
        # Expanded form of the product above, which needs no (n, n) matrix products.
        self.H = (
            self.H
            - rho * (torch.outer(s, hy) + torch.outer(hy, s))
            + (rho * rho * dot(y, hy) + rho) * torch.outer(s, s)
        )

    def direction(self, g: torch.Tensor) -> torch.Tensor:
        """``-H g``, or ``-g`` before the first pair."""
        return -g if self.H is None else -matvec(self.H, g)


def quasi_newton(
    fun: Callable,
    x0: torch.Tensor,
    *,
    has_aux: bool = False,
    manifold: Manifold | None = None,
    x_scale: XScale | None = None,
    bounds: Any = None,
    value_fun: Callable | None = None,
    max_iter: int = 100,
    lr: float = 1.0,
    history_size: int | None = 10,
    line_search: LineSearch = "armijo",
    c1: float = 1e-4,
    c2: float = 0.9,
    hz_epsilon: float = 1e-6,
    gll_memory: int = 10,
    zh_eta: float = 0.85,
    max_backtracks: int = 10,
    max_step: float = 1.0,
    step_tol: float = 0.0,
    ftol: float = 0.0,
    gtol: float = 0.0,
    xtol: float = 0.0,
    callback: Callback | None = None,
    verbose: bool | int = False,
) -> Requests[OptimizeResult]:
    """L-BFGS (``history_size`` pairs) or, with ``history_size=None``, BFGS (a dense inverse Hessian).

    The shared implementation of :func:`piazzi.lbfgs` and :func:`piazzi.bfgs`, which document it: a generator of
    evaluation requests (:mod:`piazzi._requests`).
    """
    if history_size is not None and history_size < 1:
        raise ValueError(f"history_size must be at least 1, got {history_size!r}")
    searches = ("armijo", "gll", "zh_average", "strong_wolfe", "hager_zhang")
    if line_search not in searches:
        raise ValueError(f"line_search must be one of {', '.join(searches)}, got {line_search!r}")
    backtracking = line_search in ("armijo", "gll", "zh_average")
    if not backtracking and not 0 < c1 < c2 < 1:
        raise ValueError(f"{line_search} needs 0 < c1 < c2 < 1, got c1={c1!r}, c2={c2!r}")
    check_nonmonotone(line_search, gll_memory, zh_eta)
    if line_search == "hager_zhang" and not (c1 < 0.5 and hz_epsilon >= 0):
        raise ValueError(f"hager_zhang needs c1 < 1/2 and hz_epsilon >= 0, got c1={c1!r}, hz_epsilon={hz_epsilon!r}")
    check_tolerances(ftol, gtol, xtol)
    progress = progress_handler(verbose)
    x, shape = check_x0(x0, manifold)
    if bounds is not None and not (manifold is None or rescales_vectors(manifold)):
        raise ValueError("bounds do not combine with a manifold other than plain vectors (Euclidean)")
    manifold = scaled_manifold(manifold, x_scale)
    bounded = bounds is not None
    lb = ub = lb_h = ub_h = torch.empty(0)  # unused without bounds
    # With x_scale, the scale of each coordinate (on the device of x, and on the CPU in float64): x stays in its own
    # coordinates, where the bounds are, and the direction, the gradient and the curvature pairs are in the scaled
    # ones. The L-BFGS-B direction and the projected gradient see x and the bounds divided by the scale: x == lb is
    # x / scale == lb / scale, so the active set is the same.
    scale = scale_h = None
    if bounded:
        lb, ub = parse_bounds(bounds, x, shape)
        x = torch.minimum(torch.maximum(x, lb), ub)  # an x0 outside the box is projected onto it
        lb_h, ub_h = transfer(lb, "cpu", torch.float64), transfer(ub, "cpu", torch.float64)
        if manifold is not None:
            assert rescales_vectors(manifold)  # plain vectors, maybe scaled: any other manifold was refused above
            scale = coordinate_scale(manifold, x, x.reshape(-1))
            scale_h = transfer(scale, "cpu", torch.float64)
    run = RunReport(shape, callback, "bfgs" if history_size is None else "lbfgs", progress)
    # The evaluations, as requests: the value and gradient; a trial's value with its graph kept, whose gradient
    # (the deferred backward pass) is requested only if the trial is accepted; and value_fun's loss.
    evaluator = ScalarEvaluator(fun, value_fun, run, has_aux=has_aux, manifold=manifold)
    eval_full = evaluator.request_fun_grad

    tracker: NonmonotoneTracker | None = None

    def mk_result(n_iter, converged, message):
        bx, bf, baux = (x, f, aux) if tracker is None else tracker.point
        # The point returned had already passed the gradient and step checks without stopping when the run
        # left it, and its loss is lower than the last iterate's by more than rounding noise: a stopping rule
        # met at the last iterate says nothing about it.
        judged = converged or message in UNSUPPORTED.values()
        if judged and tracker is not None and not torch.equal(bx, x):
            converged = False
            message = f"{message} at the last iterate, which is not the best accepted point"
        return run.result(bx, bf, baux, n_iter, converged, message)

    f, aux, g = yield from eval_full(x)
    if (verdict := start_verdict(f, g.numel())) is not None:
        return mk_result(0, *verdict)
    mem: LimitedMemory | DenseMemory = DenseMemory() if history_size is None else LimitedMemory(history_size)
    tracker = NonmonotoneTracker.create(line_search, gll_memory, zh_eta, x, f, aux)

    def notify(it, start, accepted):
        return run.notify(it, x, f, start, aux, accepted, None if tracker is None else tracker.point[1])

    def retract_ls(manifold_, xv, dv):
        # Inside the box, as a step of at most 1 along the L-BFGS-B direction is, up to rounding.
        if not bounded:
            return retract(manifold_, xv, dv)
        return step_in_box(xv, dv, lb, ub, scale)

    def box_direction(memory):
        """The L-BFGS-B direction from ``x`` (on the CPU in float64), back on the device of ``x``."""
        assert isinstance(mem, LimitedMemory)  # bounds need the stored pairs; bfgs has no bounds
        s_h, y_h = mem.host_pairs() if memory else ([], [])
        x_h = transfer(x, "cpu", torch.float64)
        if scale_h is None:
            d_h = bounded_direction(x_h, transfer(g, "cpu", torch.float64), lb_h, ub_h, s_h, y_h)
        else:
            g_h = transfer(g, "cpu", torch.float64)
            d_h = bounded_direction(x_h / scale_h, g_h, lb_h / scale_h, ub_h / scale_h, s_h, y_h)
        return transfer(d_h, x.device, x.dtype)

    fails, stalled, x_stalled = 0, 0, None
    eps = torch.finfo(g.dtype).eps
    x0_max, f0 = x.abs().max().item(), f.item()  # the scales of the start, for the relative gradient
    built_in = built_in_step(step_tol, xtol, eps)
    path = torch.zeros_like(g.reshape(-1))  # the sum of abs(step) per coordinate, for the check of your tolerances

    def optimality(x_: torch.Tensor, g_: torch.Tensor, units_of_x: bool = False) -> float:
        """The max-norm of the gradient, or of the projected gradient with bounds.

        In the coordinates of ``x_scale`` (for ``gtol``), or in the units of ``x`` (``units_of_x``, for the relative
        gradient of the stall rule, so that ``x_scale`` changes the path of a run and not when it is done).
        """
        if units_of_x:
            if not bounded:
                return unscaled_gradient(manifold, x_, g_.reshape(-1)).abs().max().item()
            return projected_gradient_norm(x_, g_ if scale is None else g_ / scale, lb, ub)
        if not bounded:
            return g_.abs().max().item()
        if scale is None:
            return projected_gradient_norm(x_, g_, lb, ub)
        return projected_gradient_norm(x_ / scale, g_, lb / scale, ub / scale)

    def gradient_is_small() -> bool:
        """The check of the built-in stall rule at the current point (:func:`relative_gradient_small`)."""
        g_max, x_max = optimality(x, g, units_of_x=True), x.abs().max().item()
        return bool(relative_gradient_small(num(g_max), num(x_max), num(x0_max), num(f.item()), num(f0), eps))

    for it in range(max_iter):
        f_val = f.item()
        g_max = optimality(x, g)
        if (message := gradient_verdict(g_max, gtol)) is not None:  # stationary: no direction to search
            return mk_result(it, True, message)
        # Two-loop recursion or dense product (L-BFGS-B: the generalised Cauchy point and a subspace minimisation).
        d = box_direction(True) if bounded else mem.direction(g)
        gtd = dot(g, d).item()
        # Not a descent direction (relative to the scale of g and d, so that objectives with
        # tiny gradients still count as descending): restart from steepest descent.
        if not_descent(num(gtd), num((torch.linalg.vector_norm(g) * torch.linalg.vector_norm(d)).item()), eps):
            run.event(
                "restart", "iteration %d: not a descent direction, restart from steepest descent", it, iteration=it
            )
            mem.clear()
            d = box_direction(False) if bounded else -g
            gtd = dot(g, d).item()
            # g is non-zero, but at the start no step length can recover its slope. Later, a zero slope ends the run
            # through the noise rules, as it always did.
            if not bounded and gtd == 0 and it == 0:
                return mk_result(it, False, UNDERFLOW)
        used_memory = bool(mem)
        d_max = d.abs().max().item()
        length, cap = first_step(
            lr,
            flag(used_memory),
            num(g.abs().sum().item()),
            num(d_max),
            max_step,
            num(gtd),
            num(rounding_noise(f_val, f.dtype)),
            flag(it == 0 and not bounded),
        )
        t, t_cap = float(length), float(cap)
        if t == 0:  # lr or max_step over the size of the gradient or of d underflowed: every trial would be x itself
            return mk_result(it, False, STEP_UNDERFLOW)
        # Armijo only backtracks from t and does not use t_cap; retract_ls clips each trial to the box.
        # The extrapolating searches need the cap: they may not step past max_step or (after the first
        # iteration in L-BFGS-B) past the box along d.
        if bounded and it > 0 and not backtracking:
            t_cap = min(t_cap, max(step_to_bound(x, d if scale is None else scale * d, lb, ub)[0], 0.0))
        pred, step0 = -t * gtd, t * d_max
        step0_small = step0 < step_tol or (xtol > 0 and relative_step_small(xtol, x, retract(manifold, x, t * d)))

        t0 = t
        # ---- line search ----
        reference = None if tracker is None else tracker.reference
        if backtracking:
            x_new, f_new, aux_new, g_new, t, x_first, first_unmoved, search_ok = yield from armijo_search(
                x,
                f_val,
                d,
                t,
                gtd,
                used_memory,
                manifold,
                c1,
                max_backtracks,
                evaluator,
                retract_ls,
                f_ref=reference,
            )
        else:
            args = (x, f_val, g, aux, d, t, t_cap, gtd, used_memory, manifold, c1, c2)
            steps = curvature_steps(line_search, args, hz_epsilon, max_backtracks, retract_ls)
            trial = yield from relay(steps, eval_full)
            x_new, f_new, aux_new, g_new, t, x_first, first_unmoved, search_ok = trial

        if not search_ok:  # no sufficient decrease found
            run.event(
                "line_search_failed",
                "iteration %d: %s line search found no acceptable step (failure %d in a row, from the %s)",
                it,
                line_search,
                fails + 1,
                "memory" if used_memory else "steepest descent",
                iteration=it,
                failures=fails + 1,
                from_memory=used_memory,
            )
            mem.clear()
            fails += 1
            stop = notify(it, f, False)
            # Whether this failure shows a minimiser to working precision. A failure from the
            # L-BFGS memory gives the verdict; steepest-descent attempts, whose unscaled step and
            # prediction say nothing about the distance to the minimiser, keep the verdict of the
            # last such failure, even across a steepest-descent step that succeeded on noise.
            # A failure from the memory whose last trial is below step_tol and left the loss unchanged
            # within its noise has lost the Armijo test to rounding when the full step barely moved x
            # (within NEAR_ULPS): near a zero residual the loss's noise is absolute, so a trial that
            # leaves the loss unchanged can miss a sufficient decrease smaller than an ulp of the loss
            # (#131). So it has when the full step was long but the slope predicts a decrease above the
            # noise at the last trial that the loss did not show: a gradient made of rounding noise (#198).
            noise = rounding_noise(f_val, f.dtype)
            last_small = (
                (step_tol > 0 and t * d_max < step_tol)
                or relative_step_small(xtol, x, x_new)
                or relative_step_small(built_in, x, x_new)
            )
            verdict = search_verdict(
                flag(first_unmoved),
                num(f_new.item()),
                num(f_val),
                num(noise),
                flag(step0_small),
                num(pred),
                flag(used_memory and last_small),
                flag(x_first is not None and within(manifold, x, x_first, NEAR_ULPS * torch.finfo(x.dtype).eps)),
                num(t * abs(gtd) if x_first is not None else 0.0),  # a non-finite first trial bounds nothing
            )
            stalled, new, ends = after_failure(num(stalled).long(), verdict, flag(used_memory), num(fails))
            stalled, new, ends = int(stalled), bool(new), bool(ends)
            if new:
                x_stalled = x
            if ends:
                if stalled:
                    return mk_result(it + 1, True, SEARCH_VERDICTS[stalled])
                message = "line search failed twice in a row" if fails >= 2 else "line search failed"
                return mk_result(it + 1, False, message)
            if stop:
                return mk_result(it + 1, False, "stopped by callback")
            continue
        fails = 0
        if torch.equal(x_new, x):
            # An accepted step that does not change x: every further iteration would repeat it.
            code = int(zero_step_verdict(num(pred), num(rounding_noise(f_val, f.dtype)), flag(step0_small)))
            notify(it, f, False)
            return mk_result(it + 1, code != 0, ZERO_STEP_VERDICTS.get(code, UNMOVED))
        # An earlier verdict holds across steepest-descent steps that succeed on noise at a noise
        # floor, not across real progress: an accepted step from memory clears it, and so does
        # leaving the neighbourhood where it was given. A minimiser is only determined to about
        # sqrt(eps) (the loss is flat to second order), so within that distance (per entry, at
        # its scale) every point is a minimiser to working precision. Near a zero residual the
        # loss's noise is absolute, so the size of the decrease cannot tell noise from progress.
        if (
            stalled
            and x_stalled is not None
            and (used_memory or not within(manifold, x_stalled, x_new, torch.finfo(x.dtype).eps ** 0.5))
        ):
            stalled = 0
        if g_new is None:  # Armijo accepted on a value_fun evaluation: need a full eval for g
            f_new, aux_new, g_new = yield from eval_full(x_new)
            if reference is not None and not (math.isfinite(f_new.item()) and f_new.item() <= reference + c1 * t * gtd):
                notify(it, f, False)
                return mk_result(it + 1, False, "value_fun disagrees with objective at accepted trial")
        f_start, x_prev = f, x
        x, f, aux = x_new, f_new, aux_new
        if tracker is not None:
            tracker.accept(x, f, aux)
        if not torch.isfinite(g_new).all():
            notify(it, f_start, True)
            return mk_result(it + 1, False, "gradient is not finite")
        # The tangent step (x - x_prev without a manifold); in the box, the step taken after keeping x inside it.
        s_vec = (x - x_prev if scale is None else (x - x_prev) / scale) if bounded else t * d
        path = path + s_vec.reshape(-1).abs()
        y_vec = g_new - g
        # Keep only pairs with positive curvature, relative to the scale of s and y. Armijo does
        # not guarantee it, nor does a strong Wolfe search that ended on Armijo alone (budget
        # spent, or step capped by max_step).
        sy = dot(s_vec, y_vec).item()
        # A backtracked step's failed (finite) first trial bounds the curvature along d from below (on a quadratic,
        # sy >= 2 (1 - c1) |g.d| t^2 / t0). A pair far below that bound has a gradient change made of rounding
        # noise, as at a float32 noise floor, and would inflate the inverse Hessian: the next step would be
        # thousands of ulps long, fail, and end the run unrecognised (#131).
        noisy = (
            backtracking
            and not bounded
            and x_first is not None  # a non-finite first trial bounds nothing
            and bool(noisy_curvature(num(t), num(t0), num(sy), num(gtd), c1))
        )
        if not noisy and sy > eps * (torch.linalg.vector_norm(s_vec) * torch.linalg.vector_norm(y_vec)).item():
            mem.update(s_vec, y_vec)
        else:
            run.event(
                "pair_skipped",
                "iteration %d: curvature pair skipped (%s, s.y=%.3e)",
                it,
                "made of rounding noise" if noisy else "no positive curvature",
                sy,
                iteration=it,
                noisy=noisy,
                sy=sy,
            )
        g = g_new
        stop = notify(it, f_start, True)
        # An unscaled steepest-descent step (no curvature pairs yet) says nothing about
        # convergence: with a tiny gradient it is tiny too.
        # A backtracked step is short without the minimiser being any closer: it counts only if
        # the full step was short too, if the full step barely moved x (within NEAR_ULPS units
        # in the last place of each entry's scale: at a float32 noise floor near a zero residual,
        # where the loss's absolute noise makes backtracked steps succeed on noise, the full
        # steps measured 0.25 to 171 ulps), or if it made no measurable progress (at a minimiser
        # the Armijo bound can round to the loss itself, so a step that changes nothing passes).
        if used_memory:
            step_small = (step_tol > 0 and s_vec.abs().max().item() < step_tol) or relative_step_small(xtol, x_prev, x)
            # Your own criteria (``step_tol``, ``xtol``, ``ftol``) end the run; whether it converged is for the gradient
            # to say (``supported``). The built-in stall rule needs a small gradient to end it.
            # Not ``stalled``, the verdict of a failed search carried across iterations (a ``True`` left there would
            # end a later failed steepest-descent search as "step below the resolution of x").
            stall = relative_step_small(stall_step(eps), x_prev, x) and gradient_is_small()
            # The full step as evidence, judged by the built-in bound only where the rule could end the run (a
            # retraction on a manifold costs a little, and every iteration would pay it).
            step0_stalled = (
                stall and built_in > 0 and relative_step_small(built_in, x_prev, retract(manifold, x_prev, t0 * d))
            )
            near = x_first is not None and within(manifold, x_prev, x_first, NEAR_ULPS * torch.finfo(x.dtype).eps)
            f_start_value, f_value = f_start.item(), f.item()
            decrease = f_start_value - f_value if tracker is None else abs(f_start_value - f_value)
            noise = rounding_noise(f_start_value, f.dtype)
            verdict = int(
                step_verdict(
                    flag(step_small),
                    flag(step0_small),
                    flag(near),
                    num(decrease),
                    num(noise),
                    ftol,
                    num(f_start_value),
                    num(f_value),
                    flag(stall),
                    flag(step0_stalled),
                )
            )
            if verdict in UNSUPPORTED and not stall:
                if bounded:
                    widths = slopes(None, x if scale is None else x / scale, free_gradient(x, g, lb, ub), path)
                else:
                    widths = slopes(manifold, x, g.reshape(-1), path)
                relative, typical, travelled = (num(w.item()) for w in widths)
                f_noise = num(rounding_noise(f_value, f.dtype))
                if not supported(relative, typical, travelled, num(f_value), num(f0), f_noise, eps):
                    return mk_result(it + 1, False, UNSUPPORTED[verdict])
            if verdict:
                return mk_result(it + 1, True, STEP_VERDICTS[verdict])
        if stop:
            return mk_result(it + 1, False, "stopped by callback")
    return mk_result(max_iter, False, "max_iter reached")


@solver
def lbfgs(
    fun: Callable,
    x0: torch.Tensor,
    *,
    has_aux: bool = False,
    manifold: Manifold | None = None,
    x_scale: XScale | None = None,
    bounds: Any = None,
    value_fun: Callable | None = None,
    max_iter: int = 100,
    lr: float = 1.0,
    history_size: int = 10,
    line_search: LineSearch = "armijo",
    c1: float = 1e-4,
    c2: float = 0.9,
    hz_epsilon: float = 1e-6,
    gll_memory: int = 10,
    zh_eta: float = 0.85,
    max_backtracks: int = 10,
    max_step: float = 1.0,
    step_tol: float = 0.0,
    ftol: float = 0.0,
    gtol: float = 0.0,
    xtol: float = 0.0,
    callback: Callback | None = None,
    verbose: bool | int = False,
) -> Requests[OptimizeResult]:
    """Minimise a scalar function with L-BFGS and a line search.

    Built for expensive, deterministic objectives, where every evaluation counts. For problems with few variables
    (up to a few hundred), :func:`piazzi.bfgs` keeps the full inverse Hessian instead of ``history_size`` pairs.

    With ``bounds`` this is L-BFGS-B (Byrd, Lu, Nocedal and Zhu, 1995): each iteration finds the
    generalised Cauchy point of the limited-memory quadratic model along the projected gradient path,
    minimises the model over the variables that are free there, and searches along the direction to the
    result, which stays inside the box for steps up to 1. The Armijo search backtracks from a unit step
    (as before, a rejected trial costs a forward pass only). The strong Wolfe and Hager-Zhang searches
    may extrapolate beyond it, up to the largest step that stays inside the box, which finds the scale of
    a badly scaled problem much faster. The iterates are always feasible. The
    direction needs ``O(n m)`` memory for the compact representation and is computed on the CPU in
    float64. The optimality measure, for ``gtol`` and the zero-gradient stop, is the max-norm of the
    projected gradient ``P(x - g) - x``, which vanishes at a constrained minimiser. A solution on a
    bound is reached exactly, unlike with :func:`piazzi.trf`, whose iterates stay strictly inside.

    An accepted step that leaves ``x`` unchanged would be repeated by every later iteration, so it ends the run: as
    converged, with the message ``predicted decrease below rounding noise``, when the model predicted no more than
    the rounding noise of the loss (a gradient of rounding size, not exactly zero, at a minimiser); as converged with
    ``step below step_tol`` when you set ``step_tol`` or ``xtol`` and the full step was below it too (as for a
    backtracked step, below); otherwise as not converged, with ``step does not change x``.

    The optional tolerances ``step_tol``, ``gtol``, ``ftol`` and ``xtol`` (all off by default) add your own stopping
    rules with their own messages: ``step below step_tol`` (for ``xtol`` too, its relative version, judged on the
    same step), ``gradient below gtol`` and ``function change below ftol``.

    Your ``step_tol``, ``xtol`` and ``ftol`` end the run where an accepted step meets them, but a short step or a small
    change of the loss is no proof of a minimiser: along a curved valley, both happen far from it. The run is reported
    as converged only if the gradient there, which is known at no extra cost, supports it, by two measures. The slope
    must have fallen: at the slope of the end, the path of any coordinate in the run would change the loss by at most
    1e-3 of what the run gained. And it must be small: changing any entry of ``x`` by its size (the larger of
    ``abs(x_i)`` and the length of its path) changes the loss, to first order, by at most 1e-4 of ``abs(f)``
    (``eps ** (1 / 3)``, 5e-3, in float32), or, for a loss close to zero, with sizes of at least 1 (1 in the units of
    ``x_scale``), by at most 1e-7 of ``max(abs(f), 1)`` (1e-4 in float32); a loss below 1e-4 that fell to 1e-10 of that
    at the start counts as zero. With bounds, the entries that push ``x`` out of the box at a bound do not count. On a
    manifold the size is the length of the path in the tangent coordinates, at least 1, so that the verdict does not
    depend on the origin: give ``x_scale`` if 1 is not a typical change of each. Otherwise the run ends at the same
    point with ``converged=False`` and the message followed by ``, but the gradient is not small``. A loose tolerance,
    such as ``ftol=1e-2``, usually ends so.

    Whether you set them or not, a step from the memory that is hardly one (at most 1e-12 of ``x`` in the 2-norm, and
    at least 16 units in the last place of ``x`` in float32) ends the run, with the message ``step and gradient below
    tolerance``, where the relative gradient is small too, by two measures of Dennis and Schnabel with
    ``r = eps ** (1 / 3)``: ``max|g| * max(|x|, |x0|) <= r * max(|f|, r * |f0|)`` and
    ``max|g| * max(|x|, 1) <= r * max(|f|, 1)``, with the max-norms of ``g`` (the projected gradient with bounds, in
    the units of ``x``, not of ``x_scale``), ``x`` and the start ``x0`` and the losses ``f`` and ``f0`` at the point
    and at the start. The first has no units, and its floor lets a run end at a zero loss, but from a far start it
    lets almost any gradient pass; the second, with unit typical sizes, is loose where the loss
    is far below 1. The step counts, as for ``step_tol``, if the full step was below your ``step_tol`` or ``xtol``
    (without them, within the same bound as the step), if it barely moved ``x``, or if the step made no measurable
    progress. A short step alone says little: along a curved
    valley a memory that underestimates the curvature takes steps of any size smaller than the distance to the
    minimiser. The same bound on the step stands in for ``step_tol`` in the rules of a failed line search
    (Convergence). L-BFGS-B has no step test: it stops on the projected gradient and on the relative reduction of the
    loss (Zhu et al. 1997, section 3; ``factr`` times the machine precision, 1e7 by default in SciPy), which are
    ``gtol`` and ``ftol`` here; that reduction is no proof of a minimiser (SciPy's L-BFGS-B stops on it on Rosenbrock
    from (-1200, 1000) at a loss of 533).

    **First step** (every line search, without bounds): on the first iteration, if the decrease predicted for
    ``lr`` times the steepest-descent step is within the loss's rounding noise (a loss multiplied by a small constant),
    but that predicted for the normalised step ``lr / ||g||_1``, capped by ``max_step``, exceeds it, the search starts
    at the latter length. The comparison costs no evaluations. If the gradient is non-zero but its squared norm
    rounds to zero at the start, the run ends as ``squared gradient underflowed`` (not converged) before evaluating
    a trial: rescale the loss or use a wider dtype. A first trial length that underflows to 0 (an extreme ``lr`` or
    ``max_step`` for the size of the gradient) ends the run, with or without bounds, as ``step length underflowed``
    (not converged), also before a trial.

    **Armijo backtracking** (``line_search="armijo"``, the default): each iteration
    tries the full step (``lr`` times the L-BFGS direction, scaled by
    ``min(1, 1 / ||g||_1)`` while there is no curvature history, at the start or after a
    reset), capped so that no coordinate moves more than ``max_step``. If the
    sufficient-decrease condition (Armijo, parameter ``c1``) fails, the step is shrunk by
    quadratic interpolation up to ``max_backtracks`` times. Each trial point is evaluated
    with its autograd graph kept, and the backward pass runs only once a point is accepted:
    a typical iteration costs one value-and-gradient evaluation, a rejected trial costs a
    forward pass only, and no point is evaluated twice. The accepted losses are monotone.

    **Strong Wolfe** (``line_search="strong_wolfe"``): a bracketing phase followed by a
    zoom phase with cubic interpolation, following Nocedal and Wright Algorithm 3.5/3.6
    (ported from ``torch.optim.LBFGS``). Every trial point requires a gradient evaluation
    (the curvature condition needs it), so rejected trials cost one ``n_fun_grad`` count
    instead of one ``n_fun`` count. ``value_fun`` is ignored when
    ``line_search="strong_wolfe"``. A step that satisfies the curvature condition (parameter
    ``c2``) has ``sᵀy > 0``, so its curvature pair is kept; if the search ends on the Armijo
    condition alone (its trial budget is spent, or the step reached ``max_step``), the pair is
    kept only if ``sᵀy > 0``, as with Armijo. On a failed search the memory is still
    reset and the solver retries with steepest descent, exactly as with Armijo. The accepted
    losses are monotone.

    **Hager-Zhang** (``line_search="hager_zhang"``): the line search of CG_DESCENT (Hager and
    Zhang, 2006, ported from ``LineSearches.jl``): bracketing, then secant steps and bisection,
    accepting a point that satisfies the Wolfe conditions (``c1``, ``c2``) or the approximate
    Wolfe conditions, which compare slopes instead of values and so stay meaningful near a
    minimiser, where the loss differences drown in rounding noise (``hz_epsilon`` bounds how far
    the loss may exceed its starting value for them to apply). Like strong Wolfe, every trial
    needs its gradient (``n_fun_grad``) and ``value_fun`` is ignored. Unlike it, a step satisfying
    the approximate conditions may raise the loss by up to ``hz_epsilon * |loss|`` (``hz_epsilon=0``
    keeps the loss from rising), a non-finite trial shrinks the step instead of failing the
    search, and the interpolation is by secant steps on the slope, not cubic.

    **Non-monotone Armijo backtracking** (``line_search="gll"`` or ``"zh_average"``):
    accept a finite trial when ``f_trial <= C + c1 * t * g^T d``. GLL (Grippo, Lampariello
    and Lucidi) uses the maximum of the last ``gll_memory`` accepted losses, including
    the current loss. Zhang-Hager uses a running average, initially ``C = f(x0)``,
    ``Q = 1``; after acceptance set ``Q_new = 1 + zh_eta * Q``,
    ``C_new = (zh_eta * Q * C + f_trial) / Q_new``. Both bounds may allow a loss increase.
    ``gll_memory=1`` and ``zh_eta=0`` give ordinary Armijo. The Zhang-Hager average
    (Zhang and Hager, 2004) is not the ``"hager_zhang"`` line search (Hager and Zhang, 2005).
    With a non-monotone reference, the result is the latest accepted point whose loss is
    within rounding noise (``8 * eps * |loss|``) of the lowest accepted loss, with its
    auxiliary output: the point of the lowest loss, unless a later iterate ties it to working
    precision. Callbacks report its loss in ``best_fun``. A non-finite gradient at an
    accepted trial stops the run with ``gradient is not finite`` and ``converged=False``.
    A stopping test met at an iterate whose loss is higher than that by more than the noise
    does not establish convergence of the returned point: the result reports
    ``converged=False``, and ``message`` ends with
    ``"at the last iterate, which is not the best accepted point"``.

    **Convergence** (every line search): curvature pairs with ``s·y ≤ 0`` are skipped (the strong
    Wolfe curvature condition rules them out when it holds). With a backtracking search and no
    bounds, so is the pair of a backtracked step whose curvature is below a tenth of what the
    rejected first trial implies when that trial is finite (``s·y < 0.2 (1 - c1) |g·d| t^2 / t0``
    for a step ``t`` cut back from ``t0`` along ``d``): its gradient change is rounding noise, as at
    a float32 noise floor. If no sufficient decrease is found, the memory is reset and the iterate
    does not move; the run retries once with steepest descent. It stops after two failures in a row,
    after one failure of a steepest-descent step, or by one of the step rules above.
    The stop counts as convergence when the last failed search from the L-BFGS memory showed a
    minimiser to working precision: its step left ``x`` unmoved (every entry within 64 units in the
    last place of its scale, ``|x|`` or the manifold's :meth:`~piazzi.Manifold.entry_scale`, at a
    finite value), or the loss did not measurably go up (by more than ``8 * eps * |loss|``) at its
    last trial while that step was below ``step_tol``, or predicted a decrease below rounding noise,
    or its last trial was below ``step_tol`` without a measurable rise of the loss, and either its full step, at a
    finite value, barely moved ``x`` (1024 units in the last place of each entry's scale) or the slope predicted a
    decrease above the rounding noise at that trial, which the loss did not show (a gradient made of noise, from a
    memory inflated by it at a float32 noise floor near a zero residual; message ``step below step_tol``). Without
    ``step_tol`` and ``xtol``, the built-in bound on the step (above) stands in for ``step_tol`` here. A trial
    point with a
    non-finite value never passes the line search, and a non-finite value at ``x0`` stops the run at
    once.

    Args:
        fun (Callable): ``fun(x) -> loss``, or ``(loss, aux)`` with ``has_aux=True``, where
            ``loss`` is a scalar tensor differentiable with respect to ``x`` and ``x`` has
            the shape of ``x0``.
        x0 (Tensor): starting point, of any shape (it is flattened internally).

    Keyword Args:
        has_aux (bool, optional): whether ``fun`` also returns an auxiliary output (any tree
            of tensors), returned detached in ``result.aux`` and ``info.aux``.
            Default: ``False``
        manifold (Manifold, optional): keeps ``x`` on a manifold such as
            :class:`piazzi.SE3`. The gradient is then taken with respect to the tangent
            vector ``delta`` of ``fun(manifold.plus(x, delta))`` at ``delta = 0``, steps are
            applied with ``manifold.plus``, and the curvature pairs are kept in tangent
            coordinates without vector transport (as in Ceres Solver's line-search
            solver). ``max_step`` and ``step_tol`` apply to the tangent step.
            Default: ``None``
        x_scale (float or Tensor, optional): the characteristic size of each variable, as in
            :func:`scipy.optimize.least_squares`: the solver works in ``y = x / x_scale``, that is, ``x`` changes by
            ``x_scale * y``. L-BFGS starts from an identity Hessian and measures ``max_step`` and ``step_tol`` in
            the coordinates it works in, so variables of very different sizes or units (a translation in mm and a
            rotation in radians) are best given a scale, the size of a unit change of each. A float, or a tensor
            with one entry per variable (per tangent coordinate with a ``manifold``, for example 6 for
            :class:`piazzi.SE3`; for a :class:`piazzi.Product`, one entry per tangent coordinate of all the
            blocks, in order), positive and finite. The result, the callbacks and ``fun`` see ``x`` itself, but
            ``gtol`` (and ``step_tol`` and ``max_step``) are measured in the scaled coordinates ``y``: the gradient
            with respect to ``y`` is ``x_scale`` times that with respect to ``x``. With ``bounds``, ``x`` stays
            in its own units, where the bounds are: L-BFGS-B works on ``x / x_scale`` and the bounds divided by
            ``x_scale`` (the projected gradient for ``gtol`` too), and a coordinate whose scaled step reaches a
            bound lands on it exactly. Default: ``None``
        bounds (tuple or Tensor, optional): the box ``lb <= x <= ub`` to minimise in, with L-BFGS-B (see above):
            a ``(lb, ub)`` pair, each a float or a tensor of the shape of ``x0`` (``-inf`` / ``inf`` for
            none), an ``(n, 2)`` tensor of ``(min, max)`` rows, or an object with ``lb`` and ``ub``
            attributes such as :class:`scipy.optimize.Bounds`, as in the SciPy wrappers. Every ``lb``
            must not exceed the matching ``ub``; an ``x0`` outside the box is projected onto it. The
            strong Wolfe and Hager-Zhang searches extrapolate up to the largest step that stays inside
            the box. Does not combine with a ``manifold`` other than :class:`piazzi.Euclidean` (``x_scale`` does).
            Default: ``None``
        value_fun (Callable, optional): a cheaper ``value_fun(x) -> loss`` for the Armijo
            backtracking evaluations, run under :class:`torch.no_grad`. The gradient at an
            accepted backtracked point then needs one more call to ``fun``. With the default,
            the backtracking evaluates ``fun`` itself and records its graph for the deferred
            backward pass; if ``fun`` is much cheaper without a graph, pass
            ``value_fun=fun`` to backtrack under :class:`torch.no_grad` instead. Ignored
            by strong Wolfe and Hager-Zhang, which always need the gradient. With a
            non-monotone reference, if the full loss does not satisfy the bound, the
            trial is rejected and the run stops with
            ``value_fun disagrees with objective at accepted trial``.
            Default: ``None``
        max_iter (int, optional): maximum number of iterations. Default: ``100``
        lr (float, optional): initial step length along the L-BFGS direction.
            Default: ``1.0``
        history_size (int, optional): number of curvature pairs kept. Default: ``10``
        line_search (str, optional): ``"armijo"``, ``"gll"`` or ``"zh_average"`` for Armijo
            backtracking (one forward pass per rejected trial), ``"strong_wolfe"`` for the bracketing and
            zoom method with cubic interpolation, or ``"hager_zhang"`` for the CG_DESCENT
            search (one value-and-gradient evaluation per trial for both).
            Default: ``"armijo"``
        c1 (float, optional): sufficient-decrease (Armijo) constant, used by every line
            search; ``"hager_zhang"`` needs ``c1 < 1/2`` (its ``delta``). Default: ``1e-4``
        c2 (float, optional): curvature constant of the Wolfe conditions; must satisfy
            ``c1 < c2 < 1`` for strong Wolfe or Hager-Zhang; ignored by backtracking.
            Default: ``0.9``
        hz_epsilon (float, optional): relative tolerance of the approximate Wolfe conditions of
            ``"hager_zhang"``: they apply to points whose loss is at most
            ``loss + hz_epsilon * |loss|``, so a step may raise the loss by that much; ``0`` keeps
            every step monotone. Ignored by the other line searches.
            Default: ``1e-6``
        gll_memory (int, optional): positive number of accepted losses used by GLL. Default: ``10``
        zh_eta (float, optional): weight in ``[0, 1)`` of prior losses for Zhang-Hager.
            Default: ``0.85``
        max_backtracks (int, optional): maximum number of trial points in one line search
            after the first one (step reductions for Armijo, bracketing and zoom trials for
            strong Wolfe, evaluations for Hager-Zhang), so a search makes at most ``max_backtracks + 1`` evaluations.
            Default: ``10``
        max_step (float, optional): largest change of any coordinate in one step (in the
            units of ``x``, or of the tangent vector). Default: ``1.0``
        step_tol (float, optional): stop once an accepted step from the
            L-BFGS memory has a max-norm below this, in the units of ``x`` (or of the tangent vector), as converged
            if the gradient is small too (see above). It
            is your own criterion, and an absolute one, so it depends on those units (a minimiser with entries
            of 1e-7 is reached by a step of 1e-5). A step shortened by backtracking counts
            only if the full step was below it too, or if the step made no measurable progress
            (at a minimiser the line search may accept a step that changes nothing), or if the
            full step, at a finite value, barely moved ``x`` (1024 units in the last place of each
            entry's scale), as at a float32 noise floor. A failed search from the memory counts likewise
            (see Convergence). Default: ``0.0``, which is off: the run ends on the rules without
            units of Convergence.
        ftol (float, optional): stop after an accepted step that changes the loss by
            at most ``ftol * max(|f_old|, |f_new|)`` (Ceres's ``function_tolerance``), as converged if the gradient
            is small too (see above). Only a step
            from the L-BFGS memory counts, not the unscaled steepest-descent step that starts a run
            or follows a failed line search. It is your own criterion. Default: ``0.0``, which is off.
        gtol (float, optional): stop, as converged, once the max-norm of the gradient (in tangent
            coordinates on a manifold) is at most ``gtol``, checked at every point including ``x0``.
            A gradient that is exactly zero always stops the run. Default: ``0.0``
        xtol (float, optional): like ``step_tol`` but relative: a step also counts as below
            tolerance when the 2-norm of the change of ``x`` is at most ``xtol * (xtol + |x|)``. The
            norms are those of the stored point: on a manifold, of the change of its entries, not of
            the tangent step. The same conditions apply as for ``step_tol``. Default: ``0.0``, which is off
        callback (Callable, optional): called with an :class:`piazzi.IterationInfo` after
            every iteration, accepted or not; returning ``True`` stops the run.
            Default: ``None``
        verbose (bool or int, optional): print a table of the run's progress with
            :func:`piazzi.print_progress` before calling ``callback``: ``True`` prints every
            iteration and an integer ``k`` every ``k``-th one. Default: ``False``

    Returns:
        OptimizeResult: the solution ``x`` (shaped like ``x0``), the final loss ``fun`` and
        ``aux``, ``n_iter``, the counts ``n_fun_grad`` (value and gradient) and ``n_fun``
        (value only, Armijo backtracking only), and ``converged`` and ``message``.

    See Also:
        - :func:`piazzi.minimize`: the high-level interface, which runs this method by default
          and passes its ``options`` here.
        - :func:`piazzi.bfgs`: the same solver with a dense inverse Hessian, for problems with few variables.
        - :func:`piazzi.minimize_batched`: many independent problems, each running this solver, in batched calls.

    Example::

        >>> def rosenbrock(x):
        ...     return (100 * (x[1:] - x[:-1] ** 2) ** 2 + (1 - x[:-1]) ** 2).sum()
        >>> res = piazzi.lbfgs(rosenbrock, torch.tensor([-1.2, 1.0], dtype=torch.float64))
        >>> res.x, res.converged
        (tensor([1.0000, 1.0000], dtype=torch.float64), True)
        >>> res_sw = piazzi.lbfgs(
        ...     rosenbrock, torch.tensor([-1.2, 1.0], dtype=torch.float64),
        ...     line_search="strong_wolfe",
        ... )
        >>> res_sw.x, res_sw.converged
        (tensor([1.0000, 1.0000], dtype=torch.float64), True)
        >>> res_hz = piazzi.lbfgs(
        ...     rosenbrock, torch.tensor([-1.2, 1.0], dtype=torch.float64),
        ...     line_search="hager_zhang",
        ... )
        >>> res_hz.x, res_hz.converged
        (tensor([1., 1.], dtype=torch.float64), True)
    """
    if isinstance(history_size, bool) or not isinstance(history_size, int):
        raise TypeError(f"history_size must be an int (use piazzi.bfgs for the full matrix), got {history_size!r}")
    return (
        yield from quasi_newton(
            fun,
            x0,
            has_aux=has_aux,
            manifold=manifold,
            x_scale=x_scale,
            bounds=bounds,
            value_fun=value_fun,
            max_iter=max_iter,
            lr=lr,
            history_size=history_size,
            line_search=line_search,
            c1=c1,
            c2=c2,
            hz_epsilon=hz_epsilon,
            gll_memory=gll_memory,
            zh_eta=zh_eta,
            max_backtracks=max_backtracks,
            max_step=max_step,
            step_tol=step_tol,
            ftol=ftol,
            gtol=gtol,
            xtol=xtol,
            callback=callback,
            verbose=verbose,
        )
    )


@solver
def bfgs(
    fun: Callable,
    x0: torch.Tensor,
    *,
    has_aux: bool = False,
    manifold: Manifold | None = None,
    x_scale: XScale | None = None,
    value_fun: Callable | None = None,
    max_iter: int = 100,
    lr: float = 1.0,
    line_search: LineSearch = "armijo",
    c1: float = 1e-4,
    c2: float = 0.9,
    hz_epsilon: float = 1e-6,
    gll_memory: int = 10,
    zh_eta: float = 0.85,
    max_backtracks: int = 10,
    max_step: float = 1.0,
    step_tol: float = 0.0,
    ftol: float = 0.0,
    gtol: float = 0.0,
    xtol: float = 0.0,
    callback: Callback | None = None,
    verbose: bool | int = False,
) -> Requests[OptimizeResult]:
    """Minimise a scalar function with BFGS and a line search.

    Built for expensive, deterministic objectives with few variables (rigid or affine registration, camera
    calibration, low-dimensional shape models), where every evaluation counts and the linear algebra of the
    optimiser is cheap in comparison. It is :func:`piazzi.lbfgs` with the limited memory replaced by the full
    inverse Hessian: an ``(n, n)`` matrix, started as ``(s^T y / y^T y) I`` from the first curvature pair and
    updated by every later pair (Nocedal and Wright, 2nd ed., eq. 6.17 and 6.20), which costs ``O(n^2)``
    memory (``4 n^2`` bytes in float32, ``8 n^2`` in float64) and time per iteration. It uses everything the
    history of a run says about the curvature, which can save iterations and gradient evaluations over L-BFGS
    when ``n`` is small and the run is longer than L-BFGS's memory (about 6 % fewer weighted evaluations in the
    6-variable X-ray registration example, where a run takes about 25 iterations). For more than a few hundred
    variables, use :func:`piazzi.lbfgs`.

    The line searches, the evaluation counts, the treatment of non-finite values, the curvature-pair tests
    (pairs with ``s^T y <= 0``, or made of rounding noise, are skipped), the reset to steepest descent after a
    failed line search (which also discards the matrix), the stopping rules and the messages (such as
    ``step length underflowed``, for an extreme ``lr`` or ``max_step``) are those of
    :func:`piazzi.lbfgs`, which documents them. There are no bounds. The matrix is kept on the device
    and in the dtype of ``x0`` (in tangent coordinates with a ``manifold``, without vector transport).

    Args:
        fun (Callable): ``fun(x) -> loss``, or ``(loss, aux)`` with ``has_aux=True``, where
            ``loss`` is a scalar tensor differentiable with respect to ``x`` and ``x`` has
            the shape of ``x0``.
        x0 (Tensor): starting point, of any shape (it is flattened internally).

    Keyword Args:
        has_aux (bool, optional): whether ``fun`` also returns an auxiliary output (any tree
            of tensors), returned detached in ``result.aux`` and ``info.aux``.
            Default: ``False``
        manifold (Manifold, optional): keeps ``x`` on a manifold such as :class:`piazzi.SE3`; see
            :func:`piazzi.lbfgs`. Default: ``None``
        x_scale (float or Tensor, optional): the characteristic size of each variable; see
            :func:`piazzi.lbfgs`. BFGS starts from a scaled identity, so variables of very different
            units are best given a scale. Default: ``None``
        value_fun (Callable, optional): a cheaper ``value_fun(x) -> loss`` for the Armijo backtracking
            evaluations; see :func:`piazzi.lbfgs`. Default: ``None``
        max_iter (int, optional): maximum number of iterations. Default: ``100``
        lr (float, optional): initial step length along the BFGS direction. Default: ``1.0``
        line_search (str, optional): ``"armijo"``, ``"gll"``, ``"zh_average"``, ``"strong_wolfe"``
            or ``"hager_zhang"``; see :func:`piazzi.lbfgs`. Default: ``"armijo"``
        c1 (float, optional): sufficient-decrease (Armijo) constant. Default: ``1e-4``
        c2 (float, optional): curvature constant of the Wolfe conditions, ``c1 < c2 < 1``.
            Default: ``0.9``
        hz_epsilon (float, optional): relative tolerance of the approximate Wolfe conditions of
            ``"hager_zhang"``; ``0`` keeps every step monotone. Default: ``1e-6``
        gll_memory (int, optional): number of accepted losses in the GLL window. Default: ``10``
        zh_eta (float, optional): weight in ``[0, 1)`` of prior losses for Zhang-Hager.
            Default: ``0.85``
        max_backtracks (int, optional): maximum number of trial points in one line search after the
            first one. Default: ``10``
        max_step (float, optional): largest change of any coordinate in one step (in the units of ``x``,
            or of the tangent vector). Default: ``1.0``
        step_tol (float, optional): stop once an accepted step from the matrix has a
            max-norm below this, in the units of ``x`` (your own criterion), as converged if the gradient is small
            too (with the conditions of :func:`piazzi.lbfgs`). Default: ``0.0``, which is off
        ftol (float, optional): stop after an accepted step that changes the loss by at most
            ``ftol * max(|f_old|, |f_new|)``, as converged if the gradient is small too. Default: ``0.0``, which is off.
        gtol (float, optional): stop, as converged, once the max-norm of the gradient is at most
            ``gtol``. A gradient that is exactly zero always stops the run. Default: ``0.0``
        xtol (float, optional): like ``step_tol`` but relative; see :func:`piazzi.lbfgs`.
            Default: ``0.0``
        callback (Callable, optional): called with an :class:`piazzi.IterationInfo` after
            every iteration, accepted or not; returning ``True`` stops the run.
            Default: ``None``
        verbose (bool or int, optional): print a table of the run's progress with
            :func:`piazzi.print_progress` before calling ``callback``. Default: ``False``

    Returns:
        OptimizeResult: the solution ``x`` (shaped like ``x0``), the final loss ``fun`` and
        ``aux``, ``n_iter``, the counts ``n_fun_grad`` and ``n_fun``, and ``converged`` and ``message``.

    See Also:
        - :func:`piazzi.lbfgs`: the limited-memory variant, which documents the line searches and stopping rules.
        - :func:`piazzi.minimize`: the high-level interface; ``method="bfgs"`` runs this solver.
        - :func:`piazzi.minimize_batched`: many independent problems, each running this solver, in batched calls.

    Example::

        >>> def rosenbrock(x):
        ...     return (100 * (x[1:] - x[:-1] ** 2) ** 2 + (1 - x[:-1]) ** 2).sum()
        >>> res = piazzi.bfgs(rosenbrock, torch.tensor([-1.2, 1.0], dtype=torch.float64))
        >>> res.x, res.converged
        (tensor([1., 1.], dtype=torch.float64), True)
    """
    return (
        yield from quasi_newton(
            fun,
            x0,
            has_aux=has_aux,
            manifold=manifold,
            x_scale=x_scale,
            value_fun=value_fun,
            max_iter=max_iter,
            lr=lr,
            history_size=None,
            line_search=line_search,
            c1=c1,
            c2=c2,
            hz_epsilon=hz_epsilon,
            gll_memory=gll_memory,
            zh_eta=zh_eta,
            max_backtracks=max_backtracks,
            max_step=max_step,
            step_tol=step_tol,
            ftol=ftol,
            gtol=gtol,
            xtol=xtol,
            callback=callback,
            verbose=verbose,
        )
    )


# The stage of a problem in the vectorised phases: its step to compute, its trial waiting for its value, or its start
# waiting for its value and gradient. An accepted trial's gradient comes in the same call as its value.
_START, _STEP, _TRIAL = range(3)


class _BatchedPairs:
    """The L-BFGS memories of a batch: each problem's last ``size`` curvature pairs, the newest last.

    The arithmetic of :class:`LimitedMemory`, row by row, with the pairs of each problem right-aligned so that its
    newest pair is always the last: a slot before its first pair is skipped.
    """

    def __init__(self, batch: int, n: int, size: int, dtype: torch.dtype):
        self.size = size
        self.S = torch.zeros(batch, size, n, dtype=dtype)
        self.Y = torch.zeros(batch, size, n, dtype=dtype)
        self.rho = torch.zeros(batch, size, dtype=dtype)
        self.scale = torch.zeros(batch, dtype=dtype)
        self.count = torch.zeros(batch, dtype=torch.long)

    def used(self, rows) -> torch.Tensor:
        return rows.take(self.count) > 0

    def clear(self, rows) -> None:
        rows.put(self.count, 0)

    def update(self, rows, s: torch.Tensor, y: torch.Tensor) -> None:
        idx = rows.idx
        self.S[idx] = torch.cat([self.S[idx, 1:], s[:, None]], 1)
        self.Y[idx] = torch.cat([self.Y[idx, 1:], y[:, None]], 1)
        self.rho[idx] = torch.cat([self.rho[idx, 1:], (1.0 / dot(y, s))[:, None]], 1)
        self.scale[idx] = dot(s, y) / dot(y, y)
        self.count[idx] = (self.count[idx] + 1).clamp(max=self.size)

    def direction(self, rows, g: torch.Tensor) -> torch.Tensor:
        """``-H g`` for each row, by the two-loop recursion over its pairs (``-g`` without any)."""
        idx = rows.idx
        S, Y, rho, count = self.S[idx], self.Y[idx], self.rho[idx], self.count[idx]
        first = self.size - int(count.max()) if len(rows) else self.size
        qv = -g
        alphas: dict[int, torch.Tensor] = {}
        for j in reversed(range(first, self.size)):
            valid = (count >= self.size - j)[:, None]
            a = rho[:, j] * dot(S[:, j], qv)
            qv = torch.where(valid, qv - a[:, None] * Y[:, j], qv)
            alphas[j] = a
        qv = torch.where((count > 0)[:, None], qv * self.scale[idx][:, None], qv)
        for j in range(first, self.size):
            valid = (count >= self.size - j)[:, None]
            b = rho[:, j] * dot(Y[:, j], qv)
            qv = torch.where(valid, qv + S[:, j] * (alphas[j] - b)[:, None], qv)
        return qv


class _BatchedInverse:
    """The dense BFGS inverse Hessians of a batch: the arithmetic of :class:`DenseMemory`, row by row."""

    def __init__(self, batch: int, n: int, dtype: torch.dtype):
        self.H = torch.zeros(batch, n, n, dtype=dtype)
        self.has = torch.zeros(batch, dtype=torch.bool)

    def used(self, rows) -> torch.Tensor:
        return rows.take(self.has)

    def clear(self, rows) -> None:
        rows.put(self.has, False)

    def update(self, rows, s: torch.Tensor, y: torch.Tensor) -> None:
        idx, n = rows.idx, s.shape[-1]
        sy = dot(s, y)
        start = torch.eye(n, dtype=s.dtype)[None] * (sy / dot(y, y))[:, None, None]
        H = torch.where(self.has[idx][:, None, None], self.H[idx], start)
        rho = 1.0 / sy
        hy = matvec(H, y)
        outer_shy = s[:, :, None] * hy[:, None, :] + hy[:, :, None] * s[:, None, :]
        self.H[idx] = (
            H
            - rho[:, None, None] * outer_shy
            + (rho * rho * dot(y, hy) + rho)[:, None, None] * (s[:, :, None] * s[:, None, :])
        )
        self.has[idx] = True

    def direction(self, rows, g: torch.Tensor) -> torch.Tensor:
        return torch.where(self.used(rows)[:, None], -matvec(self.H[rows.idx], g), -g)


class QuasiNewtonPhases(CurvatureSearches):
    """The loop of :func:`quasi_newton` as vectorised phases, with any line search (a batched run's fast path).

    The problems at the same stage advance together on tensors with one row per problem (a
    :class:`piazzi._batch_driver.PhaseProgram`): the directions from each problem's curvature pairs (or dense inverse
    Hessian), the trial steps and their Armijo tests, the backtracking, the deferred gradients of the accepted trials
    (one backward through each call's graph, with those of the generators of the call), the curvature updates and the
    stopping rules, with the rules of a single run written once (:func:`first_step`, :func:`search_verdict`,
    :func:`after_failure`, :func:`noisy_curvature`, :func:`step_verdict`, :func:`piazzi._line_search.quadratic_step`).
    The Armijo searches (``"armijo"``, and the non-monotone ``"gll"`` and ``"zh_average"``, whose reference loss and
    returned point each problem keeps) run as tensor operations; the strong Wolfe and Hager-Zhang searches branch too
    much for that, so each problem's search is a generator of rules on numbers that :class:`CurvatureSearches` answers
    for all problems at once. Every rule of these runs is implemented, so no problem is handed to its generator. The
    state is on the CPU, points and gradients in the dtype of ``x0``, decisions in float64.
    """

    def __init__(self, driver, x: torch.Tensor, *, manifold, settings: dict[str, Any]):
        super().__init__(driver, x, manifold=manifold)
        self.max_iter, self.lr = settings["max_iter"], settings["lr"]
        self.max_backtracks, self.max_step = settings["max_backtracks"], settings["max_step"]
        # The Armijo searches (monotone or not) backtrack and test each trial's loss; the others are generators of
        # rules on numbers, whose trials each need a gradient (and none is reused).
        self.backtracking = settings["line_search"] in ("armijo", "gll", "zh_average")
        # The reference loss and returned point of a non-monotone search (None for ordinary Armijo).
        self.nonmonotone = NonmonotoneRows.create(
            settings["line_search"], settings["gll_memory"], settings["zh_eta"], self.x
        )
        self._init_searches(settings, reuse=False)
        self.step_tol, self.ftol, self.gtol, self.xtol = (settings[k] for k in ("step_tol", "ftol", "gtol", "xtol"))
        batch, dtype = x.shape[0], x.dtype
        f64, long, flag = torch.float64, torch.long, torch.bool
        # ``f`` is the loss that the result reports, ``f_val`` what the decisions read: the same, but for a problem
        # that stops on a step that does not move x.
        self.f_val = torch.zeros(batch, dtype=f64)
        self.f0 = torch.zeros(batch, dtype=f64)
        self.it, self.fails, self.stalled = (torch.zeros(batch, dtype=long) for _ in range(3))
        self.x_stalled = x.clone()
        self.x0_max = max_lane(x)  # the scale of the start, for the relative gradient
        self.path = torch.zeros_like(self.g)  # the sum of abs(step) per coordinate, for the check of your tolerances
        # The current line search: its direction and first step, the slope and the decrease it predicts, the max-norm
        # of the direction, the current trial (step, point, loss and backtracks so far), and its first trial point.
        self.t, self.t0, self.gtd, self.pred, self.d_max = (torch.zeros(batch, dtype=f64) for _ in range(5))
        self.step0_small, self.used, self.has_first = (torch.zeros(batch, dtype=flag) for _ in range(3))
        self.step0_stalled = torch.zeros(batch, dtype=flag)
        self.built_in = built_in_step(self.step_tol, self.xtol, self.eps)
        self.n_back = torch.zeros(batch, dtype=long)
        self.x_first = x.clone()
        self.f_trial = torch.zeros(batch, dtype=f64)
        history_size = settings["history_size"]
        self.memory: _BatchedPairs | _BatchedInverse = (
            _BatchedInverse(batch, self.n, dtype)
            if history_size is None
            else _BatchedPairs(batch, self.n, history_size, dtype)
        )

    # The program, as the driver runs it.

    def requests(self, live):
        self._step(live.where(self.stage[live.idx] == _STEP))
        trial = live.where(self.stage[live.idx] == _TRIAL)
        waiting = live.where(self.stage[live.idx] == EVALUATE)
        requests = [(TRIAL, trial, trial.take(self.x_trial))] if len(trial) else []
        return requests + ([(FUN_GRAD, waiting, waiting.take(self.x_trial))] if len(waiting) else [])

    def receive(self, rows, reply) -> torch.Tensor | None:
        if reply.kind == TRIAL:
            return self._judge(rows, reply)
        # A FUN_GRAD reply is the first evaluation of every row of the call, or a trial of the curvature searches of
        # every row (``requests`` sends the two apart).
        stage = self.stage[rows.idx]
        if bool((stage == _START).all()):
            self._begin(rows, reply)
        elif bool((stage == EVALUATE).all()):
            self._evaluated(rows, reply)
        else:
            raise RuntimeError("a call mixes first evaluations and trials of the searches")
        return None

    def receive_gradients(self, rows, g: torch.Tensor) -> None:
        self.n_fun_grad[rows.idx] += 1  # the deferred backward pass of an accepted trial
        self._accept(rows, g)

    # The phases.

    def _begin(self, rows, reply) -> None:
        """The value and gradient at ``x0``: its stops (:meth:`ScalarPhases._first_evaluation`), then the first step."""
        rows, f, _ = self._first_evaluation(rows, reply)
        rows.put(self.f_val, f)
        rows.put(self.f0, f)  # the loss at the start, for the relative gradient
        rows.put(self.stage, _STEP)
        if self.nonmonotone is not None and len(rows):
            self.nonmonotone.begin(rows, rows.take(self.x), f)

    def columns(self) -> dict[str, Any]:
        """The results; with a non-monotone search, the point it returned (a stop elsewhere does not vouch for it)."""
        columns = super().columns()
        if self.nonmonotone is not None:
            stops = self.driver.converged, self.driver.messages
            self.nonmonotone.finish(columns, self.x, *stops, unsupported=UNSUPPORTED.values())
        return columns

    def _step(self, rows) -> None:
        """Start an iteration: the stops at its point, the direction, the first trial step and its point."""
        if not len(rows):
            return
        exhausted = rows.take(self.it) >= self.max_iter
        self.driver.finish(rows.where(exhausted), False, "max_iter reached", self.max_iter)
        rows = rows.where(~exhausted)
        g = rows.take(self.g)
        g_max = max_lane(g)
        zero = g_max == 0
        small = ~zero & (g_max <= self.gtol) if self.gtol > 0 else torch.zeros_like(zero)
        self.driver.finish(rows.where(zero), True, "gradient is zero", rows.where(zero).take(self.it))
        self.driver.finish(rows.where(small), True, "gradient below gtol", rows.where(small).take(self.it))
        keep = ~(zero | small)
        rows, g = rows.keep(keep, g)
        if not len(rows):
            return
        d = self.memory.direction(rows, g)
        gtd = lane(dot(g, d))
        norms = lane(torch.linalg.vector_norm(g, dim=-1) * torch.linalg.vector_norm(d, dim=-1))
        bad = not_descent(gtd, norms, self.eps)
        if bool(bad.any()):  # not a descent direction: restart from steepest descent
            self.memory.clear(rows.where(bad))
            d = torch.where(bad[:, None], -g, d)
            gtd = torch.where(bad, lane(dot(g, d)), gtd)
            stuck = (gtd == 0) & (rows.take(self.it) == 0)  # as in a single run: only at the start
            underflow = rows.where(stuck)
            if len(underflow):
                self.driver.finish(underflow, False, UNDERFLOW, underflow.take(self.it))
                rows, g, d, gtd = rows.keep(~stuck, g, d, gtd)
                if not len(rows):
                    return
        used = self.memory.used(rows)
        d_max = max_lane(d)
        t, cap = first_step(
            self.lr,
            used,
            lane(g.abs().sum(-1)),
            d_max,
            self.max_step,
            gtd,
            rounding_noise(rows.take(self.f_val), self.loss_dtype),
            rows.take(self.it) == 0,
        )
        zero_step = t == 0  # as in a single run: every trial would be x itself
        if bool(zero_step.any()):
            underflow = rows.where(zero_step)
            self.driver.finish(underflow, False, STEP_UNDERFLOW, underflow.take(self.it))
            rows, g, d, gtd, used, d_max, t, cap = rows.keep(~zero_step, g, d, gtd, used, d_max, t, cap)
            if not len(rows):
                return
        x = rows.take(self.x)
        x_trial = self._retract(x, t, d)
        step0_small = t * d_max < self.step_tol
        if self.xtol > 0:
            step0_small |= relative_step_small(self.xtol, x, x_trial, batch=True)
        step0_stalled = relative_step_small(self.built_in, x, x_trial, batch=True)
        for name, value in (
            ("d", d),
            ("t", t),
            ("t0", t),
            ("gtd", gtd),
            ("pred", -t * gtd),
            ("d_max", d_max),
            ("step0_small", step0_small),
            ("step0_stalled", step0_stalled),
            ("used", used),
        ):
            rows.put(getattr(self, name), value)
        if self.backtracking:
            rows.put(self.x_trial, x_trial)
            rows.put(self.n_back, 0)
            rows.put(self.stage, _TRIAL)
            return
        # The search may not step past max_step (Armijo only backtracks from t).
        self.cache.store(rows, x, rows.take(self.f_val), g, reset=True)
        self._start_searches(rows, rows.take(self.f_val), gtd, t, cap)

    def _searched(self, rows, index, t, ok, x_new, f_new, g_new) -> None:
        """Searches that have ended: the point each ended at is its accepted trial, or the failure of the search."""
        x_first, f_first, _ = self.cache.search_point(rows, torch.ones_like(index))  # the searches' verdicts look at it
        rows.put(self.x_first, x_first)
        rows.put(self.has_first, torch.isfinite(f_first))
        rows.put(self.x_trial, x_new)
        rows.put(self.f_trial, f_new)
        rows.put(self.t, t)
        self._fail(rows.where(~ok))
        self._accept(rows.where(ok), g_new[ok])
        self.cache.compact(~self.driver.done)

    def _judge(self, rows, reply) -> torch.Tensor:
        """A trial's value: the Armijo test, the next trial of a rejected one, or the end of a failed search.

        The rows (a boolean mask) whose trials are accepted, which ask for their gradients.
        """
        f_t = lane(reply.loss)
        x_trial = rows.take(self.x_trial)
        self._record(rows, x_trial, f_t)
        first = rows.take(self.n_back) == 0
        rows.put(self.has_first, torch.where(first, torch.isfinite(f_t), rows.take(self.has_first)))
        rows.put(self.x_first, torch.where(first[:, None], x_trial, rows.take(self.x_first)))
        rows.put(self.f_trial, f_t)
        t, gtd, f_val = rows.take(self.t), rows.take(self.gtd), rows.take(self.f_val)
        reference = f_val if self.nonmonotone is None else rows.take(self.nonmonotone.ref)
        ok = armijo_ok(f_t, reference + self.c1 * t * gtd)
        rejected = rows.where(~ok)
        self.n_fun[rejected.idx] += 1
        again = ~ok & (rows.take(self.n_back) < self.max_backtracks)
        if bool(again.any()):
            more = rows.where(again)
            t_next = quadratic_step(t[again], f_t[again], f_val[again], gtd[again])
            more.put(self.t, t_next)
            self.n_back[more.idx] += 1
            more.put(self.x_trial, self._retract(more.take(self.x), t_next, more.take(self.d)))
        self._fail(rows.where(~ok & ~again))
        return ok

    def _fail(self, rows) -> None:
        """A line search without sufficient decrease: its verdict, then the end of the run or a steepest-descent try."""
        if not len(rows):
            return
        x, x_first, used = rows.take(self.x), rows.take(self.x_first), rows.take(self.used)
        has_first = rows.take(self.has_first)
        first_unmoved = used & has_first & unmoved(self.manifold, x, x_first, batch=True)
        self.memory.clear(rows)
        self.fails[rows.idx] += 1
        f_val, t, d_max = rows.take(self.f_val), rows.take(self.t), rows.take(self.d_max)
        noise = rounding_noise(f_val, self.loss_dtype)
        last_small = (
            (t * d_max < self.step_tol)
            | relative_step_small(self.xtol, x, rows.take(self.x_trial), batch=True)
            | relative_step_small(self.built_in, x, rows.take(self.x_trial), batch=True)
        )
        verdict = search_verdict(
            first_unmoved,
            rows.take(self.f_trial),
            f_val,
            noise,
            rows.take(self.step0_small),
            rows.take(self.pred),
            used & last_small,
            has_first & within(self.manifold, x, x_first, NEAR_ULPS * self.eps, batch=True),
            torch.where(has_first, t * rows.take(self.gtd).abs(), 0.0),
        )
        fails = rows.take(self.fails)
        stalled, new, ends = after_failure(rows.take(self.stalled), verdict, used, fails)
        rows.put(self.stalled, stalled)
        renewed = rows.where(new)
        renewed.put(self.x_stalled, renewed.take(self.x))
        done = rows.where(ends)
        self.driver.finish_by_code(done, done.take(self.stalled), SEARCH_VERDICTS, done.take(self.it) + 1)
        failed = ends & (stalled == 0)
        twice = failed & (fails >= 2)
        self.driver.finish(
            rows.where(twice), False, "line search failed twice in a row", rows.where(twice).take(self.it) + 1
        )
        once = failed & ~twice
        self.driver.finish(rows.where(once), False, "line search failed", rows.where(once).take(self.it) + 1)
        retry = rows.where(~ends)
        self.it[retry.idx] += 1
        retry.put(self.stage, _STEP)

    def _accept(self, rows, g_new: torch.Tensor) -> None:
        """An accepted trial with its gradient: the move, the curvature update and the stopping rules.

        The caller has counted the evaluation (``n_fun_grad``): :meth:`receive_gradients` for an Armijo trial,
        :meth:`piazzi._scalar_phases.CurvatureSearches._evaluated` for every trial of the other searches.
        """
        if not len(rows):  # every search that ended failed
            return
        rows.put(self.fails, 0)
        x, x_new = rows.take(self.x), rows.take(self.x_trial)
        same = (x_new == x).all(-1)
        if bool(same.any()):  # every later iteration would repeat a step that does not change x
            still = rows.where(same)
            noise = rounding_noise(still.take(self.f_val), self.loss_dtype)
            codes = zero_step_verdict(still.take(self.pred), noise, still.take(self.step0_small))
            iterations = still.take(self.it) + 1
            self.driver.finish_by_code(still, codes, ZERO_STEP_VERDICTS, iterations)
            self.driver.finish(still.where(codes == 0), False, UNMOVED, iterations[codes == 0])
            moved = ~same
            rows, x, x_new, g_new = rows.keep(moved, x, x_new, g_new)
            if not len(rows):
                return
        used = rows.take(self.used)
        # An earlier verdict holds across steepest-descent steps that succeed on noise near where it was given.
        root_eps = self.eps**0.5
        reset = (rows.take(self.stalled) != 0) & (
            used | ~within(self.manifold, rows.take(self.x_stalled), x_new, root_eps, batch=True)
        )
        rows.where(reset).put(self.stalled, 0)
        f_start = rows.take(self.f_val)
        f = rows.take(self.f_trial)
        rows.put(self.x, x_new)
        rows.put(self.f, f)
        rows.put(self.f_val, f)
        if self.nonmonotone is not None:
            self.nonmonotone.accept(rows, x_new, f, self.loss_dtype)
        finite = torch.isfinite(g_new).all(-1)
        if not bool(finite.all()):
            bad = rows.where(~finite)
            self.driver.finish(bad, False, "gradient is not finite", bad.take(self.it) + 1)
            rows, x, x_new, g_new, used, f_start, f = rows.keep(finite, x, x_new, g_new, used, f_start, f)
            if not len(rows):
                return
        t, t0, gtd = rows.take(self.t), rows.take(self.t0), rows.take(self.gtd)
        s = per_row(t, g_new) * rows.take(self.d)
        path = rows.take(self.path) + s.abs()
        rows.put(self.path, path)
        y = g_new - rows.take(self.g)
        sy = lane(dot(s, y))
        has_first = rows.take(self.has_first)
        noisy = self.backtracking & has_first & noisy_curvature(t, t0, sy, gtd, self.c1)
        norms = lane(torch.linalg.vector_norm(s, dim=-1) * torch.linalg.vector_norm(y, dim=-1))
        keep = ~noisy & (sy > self.eps * norms)
        if bool(keep.any()):
            self.memory.update(rows.where(keep), s[keep], y[keep])
        rows.put(self.g, g_new)
        # A step from the memory may end the run (an unscaled steepest-descent step says nothing about convergence).
        step_small = (max_lane(s) < self.step_tol) | relative_step_small(self.xtol, x, x_new, batch=True)
        near = has_first & within(self.manifold, x, rows.take(self.x_first), NEAR_ULPS * self.eps, batch=True)
        noise = rounding_noise(f_start, self.loss_dtype)
        decrease = f_start - f if self.nonmonotone is None else (f_start - f).abs()  # a non-monotone search may rise
        stalled_here = relative_step_small(stall_step(self.eps), x, x_new, batch=True) & relative_gradient_small(
            max_lane(unscaled_gradient(self.manifold, x_new[0], g_new)),
            max_lane(x_new),
            rows.take(self.x0_max),
            f,
            rows.take(self.f0),
            self.eps,
        )
        verdict = step_verdict(
            step_small,
            rows.take(self.step0_small),
            near,
            decrease,
            noise,
            self.ftol,
            f_start,
            f,
            stalled_here,
            rows.take(self.step0_stalled),
        )
        verdict = torch.where(used, verdict, 0)
        relative, typical, travelled = (lane(w) for w in slopes(self.manifold, x_new, g_new, path))
        f0, f_noise = rows.take(self.f0), rounding_noise(f, self.loss_dtype)
        claims = stalled_here | supported(relative, typical, travelled, f, f0, f_noise, self.eps)
        iterations = rows.take(self.it) + 1
        for code, message in UNSUPPORTED.items():
            unsupported = (verdict == code) & ~claims
            self.driver.finish(rows.where(unsupported), False, message, iterations[unsupported])
        converged = (verdict == 3) | claims
        self.driver.finish_by_code(rows.where(converged), verdict[converged], STEP_VERDICTS, iterations[converged])
        going = rows.where(verdict == 0)
        self.it[going.idx] += 1
        going.put(self.stage, _STEP)
