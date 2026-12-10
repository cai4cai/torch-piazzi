"""L-BFGS, and BFGS with a dense inverse Hessian, with an Armijo, strong Wolfe or Hager-Zhang line search."""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any, Literal

import torch

from ._bounds import parse_bounds, projected_gradient_norm, step_in_box, step_to_bound
from ._common import (
    RESOLUTION_ULPS,
    Callback,
    IterationInfo,
    OptimizeResult,
    check_tolerances,
    check_x0,
    detach_tree,
    function_change_small,
    gradient_small,
    relative_step_small,
    retract,
    rounding_noise,
    split_aux,
    transfer,
    within,
)
from ._lbfgsb import bounded_direction
from ._line_search import (
    NonmonotoneTracker,
    armijo_search,
    check_nonmonotone,
    hager_zhang_search,
    wolfe_search,
)
from ._manifolds import Manifold, XScale, coordinate_scale, rescales_vectors, scaled_manifold
from ._progress import with_progress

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
            self._rho.append(1.0 / torch.dot(self._gradient_changes[i], self._steps[i]))
        pairs = list(zip(self._steps, self._gradient_changes, self._rho, strict=True))
        qv = -g
        alphas = []
        for s_, y_, rho in reversed(pairs):
            a = rho * torch.dot(s_, qv)
            qv = qv - a * y_
            alphas.append(a)
        if pairs:
            if self._scale is None:
                s, y, _ = pairs[-1]
                self._scale = torch.dot(s, y) / torch.dot(y, y)
            qv = qv * self._scale
        for (s_, y_, rho), a in zip(pairs, reversed(alphas), strict=True):
            b = rho * torch.dot(y_, qv)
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
        sy = torch.dot(s, y)
        if self.H is None:
            self.H = torch.eye(s.numel(), dtype=s.dtype, device=s.device) * (sy / torch.dot(y, y))
        rho = 1.0 / sy
        hy = self.H @ y
        # Expanded form of the product above, which needs no (n, n) matrix products.
        self.H = (
            self.H
            - rho * (torch.outer(s, hy) + torch.outer(hy, s))
            + (rho * rho * torch.dot(y, hy) + rho) * torch.outer(s, s)
        )

    def direction(self, g: torch.Tensor) -> torch.Tensor:
        """``-H g``, or ``-g`` before the first pair."""
        return -g if self.H is None else -(self.H @ g)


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
) -> OptimizeResult:
    """L-BFGS (``history_size`` pairs) or, with ``history_size=None``, BFGS (a dense inverse Hessian).

    The shared implementation of :func:`piazzi.lbfgs` and :func:`piazzi.bfgs`, which document it.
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
    counts = {"fg": 0, "f": 0}

    def leaf(xv):
        # The variable to differentiate with respect to, and the point to pass to fun: x itself,
        # or, on a manifold, the tangent vector delta = 0 and the point plus(x, delta).
        if manifold is None:
            var = xv.detach().reshape(shape).requires_grad_(True)
            return var, var
        var = xv.new_zeros(manifold.tangent_size(xv)).requires_grad_(True)
        return var, manifold.plus(xv.detach(), var).reshape(shape)

    def eval_full(xv):
        with torch.enable_grad():
            var, xg = leaf(xv)
            loss, aux = split_aux(fun(xg), has_aux)
            (grad,) = torch.autograd.grad(loss, var)
        counts["fg"] += 1
        return loss.detach(), detach_tree(aux, clone=True), grad.detach().reshape(-1)

    def eval_trial(xv):
        """Value and aux at ``xv``, keeping the graph so that ``accept`` can add the gradient."""
        with torch.enable_grad():
            var, xg = leaf(xv)
            loss, aux = split_aux(fun(xg), has_aux)
        return loss.detach(), detach_tree(aux, clone=True), (loss, var)

    def accept(pending):
        loss, var = pending
        (grad,) = torch.autograd.grad(loss, var)
        counts["fg"] += 1
        return grad.detach().reshape(-1)

    def reject(pending):
        if pending is not None:  # a value_fun evaluation was counted when it was made
            counts["f"] += 1

    def eval_value(xv):
        with torch.no_grad():
            assert value_fun is not None  # only called with a value_fun
            loss = value_fun(xv.reshape(shape))
        if isinstance(loss, tuple):  # value_fun=fun with has_aux: drop the aux
            loss = loss[0]
        counts["f"] += 1
        return loss.detach()

    tracker: NonmonotoneTracker | None = None

    def mk_result(n_iter, converged, message):
        bx, bf, baux = (x, f, aux) if tracker is None else tracker.point
        # The point returned had already passed the gradient and step checks without stopping when the run
        # left it, and its loss is lower than the last iterate's by more than rounding noise: a stopping rule
        # met at the last iterate says nothing about it.
        if converged and tracker is not None and not torch.equal(bx, x):
            converged = False
            message = f"{message} at the last iterate, which is not the best accepted point"
        return OptimizeResult(
            x=bx.reshape(shape),
            fun=bf,
            aux=baux,
            n_iter=n_iter,
            n_fun_grad=counts["fg"],
            n_fun=counts["f"],
            converged=converged,
            message=message,
        )

    f, aux, g = eval_full(x)
    if not torch.isfinite(f):
        return mk_result(0, False, "objective is not finite at x0")
    if g.numel() == 0:  # a manifold with no degrees of freedom (e.g. Subset with every entry fixed)
        return mk_result(0, True, "no free parameters")
    mem: LimitedMemory | DenseMemory = DenseMemory() if history_size is None else LimitedMemory(history_size)
    tracker = NonmonotoneTracker.create(line_search, gll_memory, zh_eta, x, f, aux)

    def notify(it, start, accepted):
        if callback is None:
            return False
        point = x.reshape(shape)
        if tracker is None:
            return callback(IterationInfo(it, point, f, start, aux, accepted, counts["fg"], counts["f"]))
        return callback(
            IterationInfo(
                it,
                point.clone(),
                f.clone(),
                start.clone(),
                detach_tree(aux, clone=True),
                accepted,
                counts["fg"],
                counts["f"],
                best_fun=tracker.point[1].clone(),
            )
        )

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

    fails, stalled, x_stalled = 0, None, None
    eps = torch.finfo(g.dtype).eps
    for it in range(max_iter):
        f_val = f.item()
        if not bounded:
            g_max = g.abs().max().item()
        elif scale is None:
            g_max = projected_gradient_norm(x, g, lb, ub)
        else:
            g_max = projected_gradient_norm(x / scale, g, lb / scale, ub / scale)
        if g_max == 0:  # stationary: nothing to do, and no direction to search
            return mk_result(it, True, "gradient is zero")
        if gradient_small(gtol, g_max):
            return mk_result(it, True, "gradient below gtol")
        # Two-loop recursion or dense product (L-BFGS-B: the generalised Cauchy point and a subspace minimisation).
        d = box_direction(True) if bounded else mem.direction(g)
        gtd = torch.dot(g, d).item()
        # Not a descent direction (relative to the scale of g and d, so that objectives with
        # tiny gradients still count as descending): restart from steepest descent.
        if not math.isfinite(gtd) or gtd >= -eps * (torch.linalg.vector_norm(g) * torch.linalg.vector_norm(d)).item():
            mem.clear()
            d = box_direction(False) if bounded else -g
            gtd = torch.dot(g, d).item()
        used_memory = bool(mem)
        t = lr if used_memory else lr * min(1.0, 1.0 / max(g.abs().sum().item(), 1e-12))
        d_max = d.abs().max().item()
        t_cap = max_step / max(d_max, 1e-12)
        t = min(t, t_cap)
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
            x_new, f_new, aux_new, g_new, t, x_first, first_unmoved, search_ok = armijo_search(
                x,
                f_val,
                d,
                t,
                gtd,
                used_memory,
                manifold,
                c1,
                max_backtracks,
                eval_trial,
                eval_value,
                accept,
                reject,
                retract_ls,
                value_fun,
                f_ref=reference,
            )
        else:
            args = (x, f_val, g, aux, d, t, t_cap, gtd, used_memory, manifold, c1, c2)
            if line_search == "hager_zhang":
                trial = hager_zhang_search(*args, hz_epsilon, max_backtracks, eval_full, retract_ls)
            else:
                trial = wolfe_search(*args, max_backtracks, eval_full, retract_ls)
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
            verdict = None
            if first_unmoved:
                verdict = "step below the resolution of x"
            else:
                f_new_value = f_new.item()
                if math.isfinite(f_new_value) and f_new_value <= f_val + noise:
                    last_small = (step_tol > 0 and t * d_max < step_tol) or relative_step_small(xtol, x, x_new)
                    if step0_small:
                        verdict = "step below step_tol"
                    elif pred <= noise:
                        verdict = "predicted decrease below rounding noise"
                    elif (
                        used_memory
                        and last_small
                        and x_first is not None
                        and within(manifold, x, x_first, NEAR_ULPS * torch.finfo(x.dtype).eps)
                    ):
                        verdict = "step below step_tol"
            if used_memory or stalled is None:
                stalled, x_stalled = verdict, x
            if fails >= 2 or not used_memory:
                if stalled is not None:
                    return mk_result(it + 1, True, stalled)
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
            stalled is not None
            and x_stalled is not None
            and (used_memory or not within(manifold, x_stalled, x_new, torch.finfo(x.dtype).eps ** 0.5))
        ):
            stalled = None
        if g_new is None:  # Armijo accepted on a value_fun evaluation: need a full eval for g
            f_new, aux_new, g_new = eval_full(x_new)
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
        sy = torch.dot(s_vec, y_vec).item()
        # A backtracked step's failed (finite) first trial bounds the curvature along d from below (on a quadratic,
        # sy >= 2 (1 - c1) |g.d| t^2 / t0). A pair far below that bound has a gradient change made of rounding
        # noise, as at a float32 noise floor, and would inflate the inverse Hessian: the next step would be
        # thousands of ulps long, fail, and end the run unrecognised (#131).
        noisy = (
            backtracking
            and not bounded
            and x_first is not None  # a non-finite first trial bounds nothing
            and t < t0
            and sy < NOISY_CURVATURE * 2 * (1 - c1) * -gtd * t * t / t0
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
            # A short step is not a minimiser by itself: along a curved valley the quasi-Newton step is short
            # because the stiff direction dominates the curvature estimate, with the gradient far from zero (#151).
            # Dennis and Schnabel's relative gradient test, at its cube-root-of-eps tolerance, backs it up.
            rel_gradient = g.abs().max().item() * max(x.abs().max().item(), 1.0) / max(abs(f.item()), 1.0)
            if step_small and (step0_small or near) and rel_gradient <= eps ** (1 / 3):
                return mk_result(it + 1, True, "step below step_tol")
            if step_small or ftol > 0:
                f_start_value, f_value = f_start.item(), f.item()
                decrease = f_start_value - f_value
                if tracker is not None:
                    decrease = abs(decrease)
                if step_small and decrease <= rounding_noise(f_start_value, f.dtype):
                    return mk_result(it + 1, True, "step below step_tol")
                if function_change_small(ftol, f_start_value, f_value):
                    return mk_result(it + 1, True, "function change below ftol")
        if stop:
            return mk_result(it + 1, False, "stopped by callback")
    return mk_result(max_iter, False, "max_iter reached")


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
) -> OptimizeResult:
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
    return quasi_newton(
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
) -> OptimizeResult:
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

    Example::

        >>> def rosenbrock(x):
        ...     return (100 * (x[1:] - x[:-1] ** 2) ** 2 + (1 - x[:-1]) ** 2).sum()
        >>> res = piazzi.bfgs(rosenbrock, torch.tensor([-1.2, 1.0], dtype=torch.float64))
        >>> res.x, res.converged
        (tensor([1.0000, 1.0000], dtype=torch.float64), True)
    """
    return quasi_newton(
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
