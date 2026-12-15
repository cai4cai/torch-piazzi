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
    NonmonotoneTracker,
    armijo_ok,
    armijo_search,
    check_nonmonotone,
    curvature_steps,
    lowest_loss,
    quadratic_step,
    zhang_hager_average,
)
from ._manifolds import Manifold, XScale, coordinate_scale, rescales_vectors, scaled_manifold
from ._progress import with_progress
from ._requests import FUN_GRAD, TRIAL, Requests, relay, solver
from ._results import Callback, OptimizeResult, RunReport
from ._scalar_phases import EVALUATE, SEARCH, CurvatureSearches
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
from ._tensors import check_x0, dot, flag, lane, matvec, num, per_row, retract, transfer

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

# The rules of an iteration, written once for a single run and for the vectorised phases of a batched run: float64 and
# boolean tensors with one entry per problem, on the CPU. A single run passes zero-dimensional ones (``num``, ``flag``).

# The verdicts of a failed line search: a minimiser to working precision, or none (0).
SEARCH_VERDICTS = {
    1: "step below the resolution of x",
    2: "step below step_tol",
    3: "predicted decrease below rounding noise",
}
# The verdicts of an accepted step that end the run as converged, or none (0).
STEP_VERDICTS = {1: "step below step_tol", 2: "function change below ftol"}


def not_descent(gtd: Any, norms: Any, eps: float) -> Any:
    """Whether a direction ``d`` with slope ``gtd = g.d`` does not descend.

    That is, ``gtd`` is not finite or not below ``-eps |g| |d|`` (``norms``): relative to the scale of ``g`` and ``d``,
    so that an objective with tiny gradients still descends.
    """
    return ~torch.isfinite(gtd) | (gtd >= -eps * norms)


def first_step(lr: Any, used_memory: Any, g_sum: Any, d_max: Any, max_step: float) -> Any:
    """The first trial step along ``d``.

    ``lr``, times ``min(1, 1 / |g|_1)`` without curvature pairs (``g_sum``), capped so that no coordinate moves more
    than ``max_step`` (``d_max``, the max-norm of ``d``).
    """
    t = torch.where(used_memory, lr, lr * over(1.0, g_sum.clamp(min=1e-12)).clamp(max=1.0))
    return torch.minimum(t, over(max_step, d_max.clamp(min=1e-12)))


def search_verdict(
    first_unmoved: Any, f_new: Any, f_val: Any, noise: Any, step0_small: Any, pred: Any, near_small: Any
) -> Any:
    """The code (:data:`SEARCH_VERDICTS`) of what a failed line search shows, or 0.

    A minimiser to working precision when its first trial left ``x`` unmoved; or when its last trial ``f_new`` did not
    measurably rise above ``f_val`` (by more than ``noise``) and the full step was below ``step_tol``
    (``step0_small``), or the decrease predicted (``pred``) is below the noise, or the last trial was below
    ``step_tol`` with a full step from the memory that barely moved ``x`` (``near_small``).
    """
    flat = torch.isfinite(f_new) & (f_new <= f_val + noise)
    code = torch.where(step0_small, 2, torch.where(pred <= noise, 3, torch.where(near_small, 2, 0)))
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


def step_verdict(
    step_small: Any, step0_small: Any, near: Any, decrease: Any, noise: Any, ftol: float, f_start: Any, f: Any
) -> Any:
    """The code (:data:`STEP_VERDICTS`) of an accepted step from the memory that ends the run, or 0.

    A short step (``step_small``) counts if the full step was short too (``step0_small``), if the full step barely
    moved ``x`` (``near``), or if it made no measurable progress (``decrease`` within ``noise``); a change of the loss
    from ``f_start`` to ``f`` within ``ftol`` ends the run on its own.
    """
    by_ftol = function_change_small(ftol, f_start, f)
    by_step = step_small & (step0_small | near | (decrease <= noise))
    return torch.where(by_step, 1, torch.where(by_ftol, 2, 0))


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
    step_tol: float = 1e-5,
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
    callback = with_progress(callback, verbose)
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
    run = RunReport(shape, callback)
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
        if converged and tracker is not None and not torch.equal(bx, x):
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
    for it in range(max_iter):
        f_val = f.item()
        if not bounded:
            g_max = g.abs().max().item()
        elif scale is None:
            g_max = projected_gradient_norm(x, g, lb, ub)
        else:
            g_max = projected_gradient_norm(x / scale, g, lb / scale, ub / scale)
        if (message := gradient_verdict(g_max, gtol)) is not None:  # stationary: no direction to search
            return mk_result(it, True, message)
        # Two-loop recursion or dense product (L-BFGS-B: the generalised Cauchy point and a subspace minimisation).
        d = box_direction(True) if bounded else mem.direction(g)
        gtd = dot(g, d).item()
        # Not a descent direction (relative to the scale of g and d, so that objectives with
        # tiny gradients still count as descending): restart from steepest descent.
        if not_descent(num(gtd), num((torch.linalg.vector_norm(g) * torch.linalg.vector_norm(d)).item()), eps):
            mem.clear()
            d = box_direction(False) if bounded else -g
            gtd = dot(g, d).item()
        used_memory = bool(mem)
        d_max = d.abs().max().item()
        t = float(first_step(lr, flag(used_memory), num(g.abs().sum().item()), num(d_max), max_step))
        t_cap = max_step / max(d_max, 1e-12)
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
            mem.clear()
            fails += 1
            stop = notify(it, f, False)
            # Whether this failure shows a minimiser to working precision. A failure from the
            # L-BFGS memory gives the verdict; steepest-descent attempts, whose unscaled step and
            # prediction say nothing about the distance to the minimiser, keep the verdict of the
            # last such failure, even across a steepest-descent step that succeeded on noise.
            # A failure from the memory whose last trial is below step_tol and whose full step barely
            # moved x (within NEAR_ULPS) is the accepted-step rule below with the Armijo test lost to
            # rounding: near a zero residual the loss's noise is absolute, so a trial that leaves the
            # loss unchanged can miss a sufficient decrease smaller than an ulp of the loss (#131).
            noise = rounding_noise(f_val, f.dtype)
            last_small = (step_tol > 0 and t * d_max < step_tol) or relative_step_small(xtol, x, x_new)
            near_small = (
                used_memory
                and last_small
                and x_first is not None
                and within(manifold, x, x_first, NEAR_ULPS * torch.finfo(x.dtype).eps)
            )
            verdict = search_verdict(
                flag(first_unmoved),
                num(f_new.item()),
                num(f_val),
                num(noise),
                flag(step0_small),
                num(pred),
                flag(near_small),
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
            # An accepted step that does not change x: every further iteration would repeat it. That is a
            # stationary point to working precision when the model predicts no measurable decrease (a gradient of
            # rounding size, not exactly zero, at a minimiser).
            at_noise = pred <= rounding_noise(f_val, f.dtype)
            notify(it, f, False)
            if at_noise:
                return mk_result(it + 1, True, "predicted decrease below rounding noise")
            return mk_result(it + 1, False, "step does not change x")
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
                )
            )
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
    step_tol: float = 1e-5,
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
    the rounding noise of the loss (a gradient of rounding size, not exactly zero, at a minimiser); otherwise as not
    converged, with ``step does not change x``.

    The optional tolerances ``gtol``, ``ftol`` and ``xtol`` (all off by default) add stopping rules with
    their own messages: ``gradient below gtol``, ``function change below ftol``, and for ``xtol``, a
    relative version of ``step_tol`` that is judged on the same step (``step below step_tol``).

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
    after one failure of a steepest-descent step, or once a step is below ``step_tol`` (max-norm).
    The stop counts as convergence when the last failed search from the L-BFGS memory showed a
    minimiser to working precision: its step left ``x`` unmoved (every entry within 64 units in the
    last place of its scale, ``|x|`` or the manifold's :meth:`~piazzi.Manifold.entry_scale`, at a
    finite value), or the loss did not measurably go up (by more than ``8 * eps * |loss|``) at its
    last trial while that step was below ``step_tol``, or predicted a decrease below rounding noise,
    or its last trial was below ``step_tol`` and its full step, at a finite value, barely moved
    ``x`` (1024 units in the last place of each entry's scale: the rule for a backtracked step under
    ``step_tol``, met by a search whose sufficient decrease is below an ulp of the loss, as at a
    float32 noise floor near a zero residual; message ``step below step_tol``). A trial point with a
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
        step_tol (float, optional): stop, as converged, once an accepted step from the
            L-BFGS memory has a max-norm below this. A step shortened by backtracking counts
            only if the full step was below it too, or if the step made no measurable progress
            (at a minimiser the line search may accept a step that changes nothing), or if the
            full step, at a finite value, barely moved ``x`` (1024 units in the last place of each
            entry's scale), as at a float32 noise floor. A failed search from the memory counts likewise (see
            Convergence). Default: ``1e-5``
        ftol (float, optional): stop, as converged, after an accepted step that changes the loss by
            at most ``ftol * max(|f_old|, |f_new|)`` (Ceres's ``function_tolerance``). Only a step
            from the L-BFGS memory counts, not the unscaled steepest-descent step that starts a run
            or follows a failed line search. It is your own criterion. Default: ``0.0``, which is off.
        gtol (float, optional): stop, as converged, once the max-norm of the gradient (in tangent
            coordinates on a manifold) is at most ``gtol``, checked at every point including ``x0``.
            A gradient that is exactly zero always stops the run. Default: ``0.0``
        xtol (float, optional): like ``step_tol`` but relative: a step also counts as below
            tolerance when the 2-norm of the change of ``x`` is at most ``xtol * (xtol + |x|)``. The
            norms are those of the stored point: on a manifold, of the change of its entries, not of
            the tangent step. The same conditions apply as for ``step_tol``. Default: ``0.0``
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
        (tensor([1.0000, 1.0000], dtype=torch.float64), True)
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
    step_tol: float = 1e-5,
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
    failed line search (which also discards the matrix), the stopping rules and the messages are those of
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
        step_tol (float, optional): stop, as converged, once an accepted step from the matrix has a
            max-norm below this (with the conditions of :func:`piazzi.lbfgs`). Default: ``1e-5``
        ftol (float, optional): stop, as converged, after an accepted step that changes the loss by
            at most ``ftol * max(|f_old|, |f_new|)``. Default: ``0.0``, which is off.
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
        (tensor([1.0000, 1.0000], dtype=torch.float64), True)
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
assert _TRIAL < SEARCH  # the stages of the curvature searches are numbered from SEARCH up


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

    @staticmethod
    def refuses(settings: dict[str, Any]) -> str | None:
        """Why the phases do not cover a run with these ``settings``, or None if they do."""
        return None

    def __init__(self, driver, x: torch.Tensor, *, manifold, settings: dict[str, Any]):
        super().__init__(driver, x, manifold=manifold)
        self.max_iter, self.lr = settings["max_iter"], settings["lr"]
        self.max_backtracks, self.max_step = settings["max_backtracks"], settings["max_step"]
        # The Armijo searches (monotone or not) backtrack and test each trial's loss; the others are generators of
        # rules on numbers, whose trials each need a gradient (and none is reused).
        self.backtracking = settings["line_search"] in ("armijo", "gll", "zh_average")
        self._init_tracking(settings)
        self._init_searches(settings, reuse=False)
        self.step_tol, self.ftol, self.gtol, self.xtol = (settings[k] for k in ("step_tol", "ftol", "gtol", "xtol"))
        batch, dtype = x.shape[0], x.dtype
        f64, long, flag = torch.float64, torch.long, torch.bool
        # ``f`` is the loss that the result reports, ``f_val`` what the decisions read: the same, but for a problem
        # that stops on a step that does not move x.
        self.f_val = torch.zeros(batch, dtype=f64)
        self.it, self.fails, self.stalled = (torch.zeros(batch, dtype=long) for _ in range(3))
        self.x_stalled = x.clone()
        # The current line search: its direction and first step, the slope and the decrease it predicts, the max-norm
        # of the direction, the current trial (step, point, loss and backtracks so far), and its first trial point.
        self.t, self.t0, self.gtd, self.pred, self.d_max = (torch.zeros(batch, dtype=f64) for _ in range(5))
        self.step0_small, self.used, self.has_first = (torch.zeros(batch, dtype=flag) for _ in range(3))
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
        else:
            assert bool((stage == EVALUATE).all()), "a call mixes first evaluations and trials"
            self._evaluated(rows, reply)
        return None

    def receive_gradients(self, rows, g: torch.Tensor) -> None:
        self.n_fun_grad[rows.idx] += 1  # the deferred backward pass of an accepted trial
        self._accept(rows, g)

    # The phases.

    def _begin(self, rows, reply) -> None:
        """The value and gradient at ``x0``: its stops (:meth:`ScalarPhases._first_evaluation`), then the first step."""
        rows, f, _ = self._first_evaluation(rows, reply)
        rows.put(self.f_val, f)
        rows.put(self.stage, _STEP)
        if self.tracking and len(rows):
            rows.put(self.started, True)
            rows.put(self.point_x, rows.take(self.x))
            for column in (self.recent, self.average, self.lowest, self.ref, self.point_f):
                rows.put(column, f if column.ndim == 1 else f[:, None].expand(-1, column.shape[1]))
            rows.put(self.weight, 1.0)

    def _init_tracking(self, settings: dict[str, Any]) -> None:
        """The state of a non-monotone search (:class:`piazzi._line_search.NonmonotoneTracker` for each problem).

        Its reference loss, the point the run returns, and what they are made of: the last ``gll_memory`` accepted
        losses, or the Zhang-Hager average and its weight. A run with ``gll_memory=1`` or ``zh_eta=0`` is ordinary
        Armijo, with no tracking.
        """
        search = settings["line_search"]
        self.gll, self.zh_eta = search == "gll", settings["zh_eta"]
        self.tracking = (self.gll and settings["gll_memory"] > 1) or (search == "zh_average" and self.zh_eta > 0)
        batch, f64 = self.x.shape[0], torch.float64
        self.started = torch.zeros(batch, dtype=torch.bool)
        self.recent = torch.zeros(batch, settings["gll_memory"] if self.gll else 1, dtype=f64)
        self.average, self.weight, self.lowest, self.ref, self.point_f = (
            torch.zeros(batch, dtype=f64) for _ in range(5)
        )
        self.point_x = self.x.clone()

    def _track(self, rows, x_new: torch.Tensor, f: torch.Tensor) -> None:
        """Note the accepted points ``x_new`` with losses ``f``: the reference loss and the point to return."""
        if not self.tracking:
            return
        if self.gll:
            window = torch.cat([rows.take(self.recent)[:, 1:], f[:, None]], 1)
            rows.put(self.recent, window)
            rows.put(self.ref, window.amax(-1))
        else:
            average, weight = zhang_hager_average(rows.take(self.average), rows.take(self.weight), self.zh_eta, f)
            rows.put(self.average, average)
            rows.put(self.weight, weight)
            rows.put(self.ref, average)
        lowest, best = lowest_loss(rows.take(self.lowest), f, self.loss_dtype)
        rows.put(self.lowest, lowest)
        better = rows.where(best)
        better.put(self.point_x, x_new[best])
        better.put(self.point_f, f[best])

    def columns(self) -> dict[str, Any]:
        """The results; with a non-monotone search, the point it returned (a stop elsewhere does not vouch for it)."""
        columns = super().columns()
        if not self.tracking:
            return columns
        use = self.started
        differs = use & ~(self.point_x == self.x).all(-1)
        columns["x"] = torch.where(use[:, None], self.point_x, columns["x"])
        columns["fun"] = torch.where(use, self.point_f.to(self.loss_dtype), columns["fun"])
        warn = differs & self.driver.converged
        columns["converged"] = self.driver.converged & ~differs
        columns["message"] = [
            f"{m} at the last iterate, which is not the best accepted point" if w else m
            for m, w in zip(self.driver.messages, warn.tolist(), strict=True)
        ]
        return columns

    def _step(self, rows) -> None:
        """Start an iteration: the stops at its point, the direction, the first trial step and its point."""
        if not len(rows):
            return
        exhausted = rows.take(self.it) >= self.max_iter
        self.driver.finish(rows.where(exhausted), False, "max_iter reached", self.max_iter)
        rows = rows.where(~exhausted)
        g = rows.take(self.g)
        g_max = lane(g.abs().amax(-1))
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
        used = self.memory.used(rows)
        d_max = lane(d.abs().amax(-1))
        t = first_step(self.lr, used, lane(g.abs().sum(-1)), d_max, self.max_step)
        x = rows.take(self.x)
        x_trial = self._retract(x, t, d)
        step0_small = t * d_max < self.step_tol
        if self.xtol > 0:
            step0_small |= relative_step_small(self.xtol, x, x_trial, batch=True)
        for name, value in (
            ("d", d),
            ("t", t),
            ("t0", t),
            ("gtd", gtd),
            ("pred", -t * gtd),
            ("d_max", d_max),
            ("step0_small", step0_small),
            ("used", used),
        ):
            rows.put(getattr(self, name), value)
        if self.backtracking:
            rows.put(self.x_trial, x_trial)
            rows.put(self.n_back, 0)
            rows.put(self.stage, _TRIAL)
            return
        # The search may not step past max_step (Armijo only backtracks from t).
        cap = over(self.max_step, d_max.clamp(min=1e-12))
        self._cache(rows, x, rows.take(self.f_val), g, reset=True)
        self._start_searches(rows, rows.take(self.f_val), gtd, t, cap)

    def _searched(self, rows, index, t, ok, x_new, f_new, g_new) -> None:
        """Searches that have ended: the point each ended at is its accepted trial, or the failure of the search."""
        first = self.points[rows.idx, 1]  # the first trial, which the searches' verdicts look at
        x_first, f_first = self.cache_x[rows.idx, first], self.cache_f[rows.idx, first]
        rows.put(self.x_first, x_first)
        rows.put(self.has_first, torch.isfinite(f_first))
        rows.put(self.x_trial, x_new)
        rows.put(self.f_trial, f_new)
        rows.put(self.t, t)
        self._fail(rows.where(~ok))
        self._accept(rows.where(ok), g_new[ok])
        self._compact()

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
        reference = rows.take(self.ref) if self.tracking else f_val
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
        last_small = (t * d_max < self.step_tol) | relative_step_small(
            self.xtol, x, rows.take(self.x_trial), batch=True
        )
        near = within(self.manifold, x, x_first, NEAR_ULPS * self.eps, batch=True)
        near_small = used & last_small & has_first & near
        verdict = search_verdict(
            first_unmoved,
            rows.take(self.f_trial),
            f_val,
            noise,
            rows.take(self.step0_small),
            rows.take(self.pred),
            near_small,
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
        rows.put(self.fails, 0)
        x, x_new = rows.take(self.x), rows.take(self.x_trial)
        same = (x_new == x).all(-1)
        if bool(same.any()):  # every later iteration would repeat a step that does not change x
            still = rows.where(same)
            at_noise = still.take(self.pred) <= rounding_noise(still.take(self.f_val), self.loss_dtype)
            iterations = still.take(self.it) + 1
            self.driver.finish(
                still.where(at_noise), True, "predicted decrease below rounding noise", iterations[at_noise]
            )
            self.driver.finish(still.where(~at_noise), False, "step does not change x", iterations[~at_noise])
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
        self._track(rows, x_new, f)
        finite = torch.isfinite(g_new).all(-1)
        if not bool(finite.all()):
            bad = rows.where(~finite)
            self.driver.finish(bad, False, "gradient is not finite", bad.take(self.it) + 1)
            rows, x, x_new, g_new, used, f_start, f = rows.keep(finite, x, x_new, g_new, used, f_start, f)
            if not len(rows):
                return
        t, t0, gtd = rows.take(self.t), rows.take(self.t0), rows.take(self.gtd)
        s = per_row(t, g_new) * rows.take(self.d)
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
        step_small = (lane(s.abs().amax(-1)) < self.step_tol) | relative_step_small(self.xtol, x, x_new, batch=True)
        near = has_first & within(self.manifold, x, rows.take(self.x_first), NEAR_ULPS * self.eps, batch=True)
        noise = rounding_noise(f_start, self.loss_dtype)
        decrease = (f_start - f).abs() if self.tracking else f_start - f  # a non-monotone search may rise
        verdict = step_verdict(step_small, rows.take(self.step0_small), near, decrease, noise, self.ftol, f_start, f)
        verdict = torch.where(used, verdict, 0)
        self.driver.finish_by_code(rows, verdict, STEP_VERDICTS, rows.take(self.it) + 1)
        going = rows.where(verdict == 0)
        self.it[going.idx] += 1
        going.put(self.stage, _STEP)
