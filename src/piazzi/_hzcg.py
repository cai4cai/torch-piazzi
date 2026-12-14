"""Hager-Zhang nonlinear conjugate gradients."""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Callable, Generator
from typing import Any, Literal

import torch

from ._arguments import check_choice, check_tolerances
from ._evaluation import ScalarEvaluator
from ._line_search import HZ_RESOLVED, curvature_lengths, curvature_steps
from ._manifolds import Manifold, XScale, scaled_manifold
from ._progress import with_progress
from ._requests import FUN_GRAD, Requests, relay, solver
from ._results import Callback, OptimizeResult, RunReport
from ._scalar_phases import ScalarPhases
from ._stopping import (
    function_change_small,
    gradient_small,
    over,
    relative_step_small,
    start_verdict,
    within,
)
from ._tensors import check_x0, dot, flag, host_scalars, lane, num, per_row, retract

__all__ = ["ConjugateGradientPhases", "hzcg"]

# Hager-Zhang's psi_2: try twice the previous accepted length before the next search.
STEP_GROWTH = 2.0
# Require a tighter gradient while progressing than at a failed uncapped search.
GRADIENT_PROGRESS_EPS = 0.25
GRADIENT_ROUNDOFF_EPS = 4.0
# Earlier iterates kept to detect a cycle: an accepted point equal to one of them stops the run.
CYCLE_MEMORY = 8


# The verdicts of the gradient test, by code (0: none).
STATIONARY = {1: "gradient is zero", 2: "gradient below gtol", 3: "gradient below rounding tolerance"}


def initial_length(lr: float, g_sum: Any, tiny: float) -> Any:
    """The first step length at the start or a restart: ``lr * min(1, 1 / norm(g, 1))`` (float64 tensors)."""
    return lr * over(1.0, g_sum.clamp(min=tiny)).clamp(max=1.0)


def stationary_verdict(g_max: Any, tolerance: Any, by_gtol: bool, near: Any) -> Any:
    """The code in :data:`STATIONARY` of the gradient test (float64 and boolean tensors, one entry per problem).

    A zero gradient always stops. A gradient max-norm ``g_max`` at most ``tolerance`` (never for a tolerance of zero)
    stops on ``gtol`` when the user gave it (``by_gtol``), else only when the latest uncapped accepted move was within
    the resolution of ``x`` (``near``).
    """
    small = (tolerance > 0) & (g_max <= tolerance)
    code = torch.where(small, 2 if by_gtol else torch.where(near, 3, 0), 0)
    return torch.where(g_max == 0, 1, code)


def hz_beta(dy: Any, d_norm: Any, y_norm: Any, g_norm: Any, yg: Any, yy: Any, dg: Any, eta: float, eps: float) -> Any:
    """The coefficient ``beta`` of the safeguarded update, NaN where it degenerates (float64 tensors, one per problem).

    Hager and Zhang (2006), Algorithm 851, equations (1.3)-(1.5): the original coefficient with the factor 2, rather
    than the later limited-memory generalisation, bounded below by ``-1 / (norm(d) * min(eta, norm(g)))``. It
    degenerates, and the direction restarts from steepest descent, when the curvature ``d^T y`` is not finite or not
    positive relative to ``norm(d) norm(y)``, when the lower bound is undefined, or when ``beta`` is not finite.
    """
    degenerate = ~torch.isfinite(dy) | (dy <= eps * d_norm * y_norm)
    lower_den = d_norm * g_norm.clamp(max=eta)
    degenerate |= ~(lower_den > 0)
    beta = (yg - 2 * (yy / dy) * dg) / dy
    beta = torch.maximum(beta, over(-1.0, lower_den))
    return torch.where(degenerate | ~torch.isfinite(beta), math.nan, beta)


def descends(slope: Any, scale: Any, eps: float) -> Any:
    """Whether a direction of slope ``g^T d`` is a finite descent direction, relative to ``scale = norm(g) norm(d)``."""
    return torch.isfinite(slope) & ~(slope >= -eps * scale)


def _direction(g: torch.Tensor, g_new: torch.Tensor, d: torch.Tensor, eta: float) -> tuple[torch.Tensor, bool]:
    """The safeguarded Hager-Zhang direction (:func:`hz_beta`), or steepest descent after a degenerate update."""
    y = g_new - g
    norm = torch.linalg.vector_norm
    eps = torch.finfo(g.dtype).eps
    terms = (dot(d, y), norm(d), norm(y), norm(g), dot(y, g_new), dot(y, y), dot(d, g_new))
    beta = hz_beta(*lane(torch.stack(terms)), eta=eta, eps=eps)
    if not bool(torch.isfinite(beta)):
        return -g_new, False
    candidate = -g_new + beta.to(d.dtype) * d
    slope, g_new_norm, candidate_norm = lane(torch.stack((dot(g_new, candidate), norm(g_new), norm(candidate))))
    if not bool(descends(slope, g_new_norm * candidate_norm, eps)):
        return -g_new, False
    return candidate, bool(beta != 0)


@solver
def hzcg(
    fun: Callable,
    x0: torch.Tensor,
    *,
    has_aux: bool = False,
    manifold: Manifold | None = None,
    x_scale: XScale | None = None,
    max_iter: int = 100,
    lr: float = 1.0,
    eta: float = 0.01,
    line_search: Literal["hager_zhang", "strong_wolfe"] = "hager_zhang",
    c1: float = 1e-4,
    c2: float = 0.9,
    hz_epsilon: float = 1e-6,
    max_backtracks: int = 20,
    max_step: float = 1.0,
    ftol: float = 0.0,
    gtol: float | None = None,
    xtol: float = 0.0,
    callback: Callback | None = None,
    verbose: bool | int = False,
) -> Requests[OptimizeResult]:
    """Minimise a scalar function with Hager-Zhang nonlinear conjugate gradients.

    The original safeguarded update of Hager and Zhang (2006), Algorithm 851:
    ``d_new = -g_new + beta * d``, with ``y = g_new - g`` and
    ``beta = max((y - 2 * d * (y^T y) / (d^T y))^T g_new / (d^T y),
    -1 / (norm(d) * min(eta, norm(g))))``. A degenerate curvature denominator or
    a non-descent direction restarts from steepest descent. The method keeps a
    fixed number of vectors between iterations, without a Hessian or curvature
    history. Including the line search's bounded trial cache and the last
    ``CYCLE_MEMORY = 8`` iterates and gradients kept to detect a cycle, storage is
    ``O(n * (max_backtracks + 1))``.

    Every trial evaluates value and gradient together, counted in ``n_fun_grad``;
    ``n_fun`` and ``n_system`` are zero. The accepted evaluation starts the next
    iteration. Repeated points within a search and its steepest-descent retry reuse
    their evaluations, including the current point. A failed conjugate-direction
    search leaves the iterate unchanged and retries with steepest descent on the
    next iteration. A failed steepest-descent search stops with ``converged=False``
    and ``line search failed``.

    The default Hager-Zhang search accepts Wolfe or approximate Wolfe conditions;
    an accepted loss may rise by at most ``hz_epsilon * abs(loss)``.
    ``hz_epsilon=0`` makes it monotone. Strong Wolfe is monotone too. Both searches
    may return a finite Armijo-only step when their budget is spent or the step
    cap is reached; the direction update still checks descent.

    By default the gradient must fall to one quarter of machine epsilon times its
    initial max-norm, or to four epsilons after a failed steepest-descent search
    started below the step cap. In either case the latest uncapped accepted move
    must be within ``sqrt(eps)`` of the point's entry scales. A zero gradient always
    stops successfully. A conjugate direction's
    length is not a distance estimate: a loss change below ``ftol`` on an uncapped
    accepted step stops as stagnation (``converged=False``) unless the gradient
    test already passed. Optional ``xtol`` applies to the actual accepted movement.
    A failed search or an unchanged point never establishes convergence on its
    own. When an accepted step repeats an earlier step between two consecutive
    iterates (the approximate Wolfe conditions accept small rises, so the searches
    can go round a cycle of neighbouring points at the rounding floor), the run
    stops at the lowest point of the cycle with ``converged=False`` and
    ``iterates cycle``. Non-finite trial values or gradients are never accepted.

    Args:
        fun (Callable): ``fun(x) -> loss`` or, with ``has_aux=True``,
            ``(loss, aux)``. The loss is a differentiable scalar tensor and
            ``x`` has the shape of ``x0``.
        x0 (Tensor): starting point, of any shape; flattened internally.

    Keyword Args:
        has_aux (bool, optional): whether the objective returns auxiliary output,
            a tree of tensors returned detached and copied. Default: ``False``
        manifold (Manifold, optional): differentiate in tangent coordinates and
            apply steps with ``manifold.plus``. As in :func:`piazzi.lbfgs`,
            successive gradients and directions use the same coordinate
            convention without vector transport; this is not a general
            Riemannian conjugate-gradient method. Default: ``None``
        x_scale (float or Tensor, optional): positive characteristic scale, a scalar
            or shape ``(n,)`` with one entry per variable (per tangent coordinate
            with a manifold). Gradients and ``max_step`` use these scaled coordinates; the objective, callbacks
            and result see the original coordinates. Default: ``None``
        max_iter (int, optional): maximum iterations, including rejected searches.
            Default: ``100``
        lr (float, optional): positive finite initial line-search length, scaled
            by ``min(1, 1 / norm(g, 1))`` at the start or a restart. Later searches
            start at twice the last accepted length, capped by ``max_step``.
            Default: ``1.0``
        eta (float, optional): positive finite parameter of the original
            Hager-Zhang lower safeguard on ``beta``. Default: ``0.01``
        line_search (str, optional): ``"hager_zhang"`` or ``"strong_wolfe"``;
            see :func:`piazzi.lbfgs` for the searches. Default: ``"hager_zhang"``
        c1 (float, optional): sufficient-decrease constant, with
            ``0 < c1 < c2 < 1``; Hager-Zhang also needs ``c1 < 1/2``.
            Default: ``1e-4``
        c2 (float, optional): curvature constant. Default: ``0.9``
        hz_epsilon (float, optional): non-negative finite relative bound on the
            Hager-Zhang approximate-Wolfe loss increase; ignored by strong Wolfe.
            Default: ``1e-6``
        max_backtracks (int, optional): maximum trial evaluations after the first
            in each search. Default: ``20``
        max_step (float, optional): positive maximum change of a coordinate in
            one trial, in the units of ``x`` or scaled tangent coordinates;
            ``inf`` removes the cap. Default: ``1.0``
        ftol (float, optional): stop without certifying convergence after an
            uncapped accepted step changes the loss by at most
            ``ftol * max(abs(f_old), abs(f_new))``. Default: ``0.0`` (off)
        gtol (float, optional): absolute gradient max-norm tolerance in scaled tangent
            coordinates when applicable. ``0`` tests only for an exactly zero gradient.
            Default: ``None``, which uses a relative tolerance as described above.
        xtol (float, optional): stop after an accepted step changes the stored
            point by at most ``xtol * (xtol + norm(x_old))`` in the 2-norm.
            Default: ``0.0`` (off)
        callback (Callable, optional): receives :class:`piazzi.IterationInfo`
            after every accepted or rejected iteration; returning ``True`` stops
            the run. Default: ``None``
        verbose (bool or int, optional): print progress before the callback,
            every iteration with ``True`` or every ``k``-th with an integer ``k``.
            Default: ``False``

    Returns:
        OptimizeResult: the last accepted point (the lowest point of the cycle after
        ``iterates cycle``), with the shape, dtype and device
        of ``x0``, its loss and auxiliary output, iteration/evaluation counts and
        stopping verdict. Messages include ``gradient below gtol``,
        ``function change below ftol``, ``step below xtol``, ``line search failed``,
        ``no finite descent direction``, ``iterates cycle``, ``stopped by callback`` and
        ``max_iter reached``.

    See Also:
        - :func:`piazzi.minimize`: the high-level interface; use ``method="hzcg"``.
        - :func:`piazzi.lbfgs`: a limited-memory quasi-Newton alternative.
        - :func:`piazzi.minimize_batched`: many independent problems, each running this solver, in batched calls.

    Example::

        >>> res = piazzi.hzcg(lambda x: (x - 2).square().sum(), torch.zeros(3))
        >>> torch.allclose(res.x, torch.full((3,), 2.0)), res.converged
        (True, True)
    """
    check_choice("line_search", line_search, ("hager_zhang", "strong_wolfe"))
    if not 0 < c1 < c2 < 1:
        raise ValueError("line search needs 0 < c1 < c2 < 1")
    if line_search == "hager_zhang" and not (c1 < 0.5 and math.isfinite(hz_epsilon) and hz_epsilon >= 0):
        raise ValueError("hager_zhang needs c1 < 1/2 and a finite non-negative hz_epsilon")
    for name, value in (("max_iter", max_iter), ("max_backtracks", max_backtracks)):
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ValueError(f"{name} must be a non-negative integer")
    for name, value in (("lr", lr), ("eta", eta)):
        if not math.isfinite(value) or value <= 0:
            raise ValueError(f"{name} must be positive and finite")
    if not max_step > 0:
        raise ValueError("max_step must be positive")
    check_tolerances(ftol, 0.0 if gtol is None else gtol, xtol)
    callback = with_progress(callback, verbose)
    x, shape = check_x0(x0, manifold)
    manifold = scaled_manifold(manifold, x_scale)
    run = RunReport(shape, callback)
    evaluator = ScalarEvaluator(fun, None, run, has_aux=has_aux, manifold=manifold)
    # At most two search budgets: retain a failed conjugate search through its retry.
    cache: list[tuple[torch.Tensor, torch.Tensor, Any, torch.Tensor]] = []

    def evaluate(xv: torch.Tensor) -> Requests[tuple[torch.Tensor, Any, torch.Tensor]]:
        key = xv.detach().cpu()
        for point, loss, output, grad in cache:
            if torch.equal(point, key):
                return loss, output, grad
        loss, output, grad = yield from evaluator.request_fun_grad(xv)
        cache.append((key, loss, output, grad))
        return loss, output, grad

    def result(n_iter, converged, message):
        return run.result(x, f, aux, n_iter, converged, message)

    def notify(it, f_start, accepted):
        return run.notify(it, x, f, f_start, aux, accepted)

    def stationary(g_max, tolerance, previous=None):
        near = (
            gtol is None
            and previous is not None
            and gradient_small(tolerance, g_max)
            and within(manifold, previous, x, resolution)
        )
        return STATIONARY.get(int(stationary_verdict(num(g_max), num(tolerance), gtol is not None, flag(near))))

    def first_length():
        return float(initial_length(lr, num(g.abs().sum().item()), torch.finfo(g.dtype).tiny))

    f, aux, g = yield from evaluate(x)
    f_val = f.item()
    if (verdict := start_verdict(f, g.numel())) is not None:
        return result(0, *verdict)
    if not bool(torch.isfinite(g).all()):
        return result(0, False, "gradient is not finite at x0")
    g_max = g.abs().max().item()
    eps = torch.finfo(g.dtype).eps
    roundoff, resolution = eps * g_max, eps**0.5
    tolerance = GRADIENT_PROGRESS_EPS * roundoff if gtol is None else gtol
    message = stationary(g_max, tolerance)
    if message is not None:
        return result(0, True, message)
    last_uncapped_start = None
    # The latest earlier iterates, (x, f, aux, g), to detect a cycle.
    recent: deque[tuple[torch.Tensor, torch.Tensor, Any, torch.Tensor]] = deque(maxlen=CYCLE_MEMORY)
    d, conjugate, length = -g, False, first_length()
    for it in range(max_iter):
        f_start, x_start = f, x
        slope, d_max = host_scalars(dot(g, d), d.abs().max())
        if not math.isfinite(slope) or slope >= 0:
            stop = notify(it, f_start, False)
            return result(it + 1, False, "stopped by callback" if stop else "no finite descent direction")
        cap = max_step / d_max
        length = min(length, cap)
        initial_trial_uncapped = 0 < length < cap
        next_point = None
        if length > 0:  # Scaling lr or max_step can underflow: neither search accepts a zero initial length.
            args = (x, f_val, g, aux, d, length, cap, slope, False, manifold, c1, c2)
            trial = yield from relay(curvature_steps(line_search, args, hz_epsilon, max_backtracks, retract), evaluate)
            x_new, f_new, aux_new, g_new, length, _, _, ok = trial
            if ok:
                new_key = x_new.detach().cpu()
                f_new_val, g_new_max = host_scalars(f_new, g_new.abs().max())
                if not torch.equal(new_key, cache[0][0]) and math.isfinite(f_new_val) and math.isfinite(g_new_max):
                    next_point = x_new, f_new, aux_new, g_new, new_key, f_new_val, g_new_max
        if next_point is None:
            stop = notify(it, f_start, False)
            if stop:
                return result(it + 1, False, "stopped by callback")
            if not conjugate:
                if gtol is None and initial_trial_uncapped:
                    message = stationary(g_max, GRADIENT_ROUNDOFF_EPS * roundoff, last_uncapped_start)
                    if message is not None:
                        return result(it + 1, True, message)
                return result(it + 1, False, "line search failed")
            d, conjugate, length = -g, False, first_length()
            continue
        old_g, old_d, old_aux = g, d, aux
        x, f, aux, g, new_key, f_new_val, g_max = next_point
        last_uncapped_start = x_start if length < cap else None
        cache[:] = [(new_key, f, aux, g)]
        stop = notify(it, f_start, True)
        message = stationary(g_max, tolerance, last_uncapped_start)
        if message is not None:
            return result(it + 1, True, message)
        recent.append((x_start, f_start, old_aux, old_g))
        # The step just taken, from x_start to x, repeats an earlier step between two consecutive iterates. A single
        # revisited point is not enough: the direction there depends on the steps before it, and a run can leave it
        # by another way (NIST's Misra1d from its first start does, and certifies 11 digits later on).
        points = list(recent)
        repeat = next(
            (
                i
                for i in range(len(points) - 2)
                if torch.equal(x, points[i + 1][0]) and torch.equal(x_start, points[i][0])
            ),
            None,
        )
        if repeat is not None:
            # The searches went round a cycle (the approximate Wolfe conditions accept a rise within hz_epsilon),
            # which they would repeat until max_iter, as on NIST problems at their rounding floor (Misra1a, BoxBOD,
            # ENSO). No point of the cycle passed the gradient test, so this is no certificate: stop without
            # converging, at the lowest point of the cycle, all already evaluated.
            x, f, aux, g = min(points[repeat:], key=lambda point: point[1].item())
            return result(it + 1, False, "iterates cycle")
        if length < cap and bool(function_change_small(ftol, num(f_val), num(f_new_val))):
            return result(it + 1, False, "function change below ftol")
        f_val = f_new_val
        if relative_step_small(xtol, x_start, x):
            return result(it + 1, True, "step below xtol")
        if stop:
            return result(it + 1, False, "stopped by callback")
        d, conjugate = _direction(old_g, g, old_d, eta)
        length = STEP_GROWTH * length if conjugate else first_length()
    return result(max_iter, False, "max_iter reached")


# The stages of a problem in the vectorised phases: its first evaluation, the start of an iteration, waiting for the
# evaluation of a trial of its line search, and between the two (its search's rules being answered).
_START, _ITERATE, _EVALUATE, _SEARCH = range(4)


class ConjugateGradientPhases(ScalarPhases):
    """The loop of :func:`hzcg` with either curvature search as vectorised phases (a batched run's fast path).

    The problems at the same stage advance together on tensors with one row per problem (a
    :class:`piazzi._batch_driver.PhaseProgram`): the start of each iteration (its slope, step cap and first length), the
    trial points of the line searches, their evaluations (one call for every problem that waits for one), their slopes,
    the reuse of points already evaluated, the stopping rules, the cycle test and the direction update, with the rules
    of a single run written once (:func:`initial_length`, :func:`stationary_verdict`, :func:`hz_beta`,
    :func:`descends`). Each problem's line search runs the rules of a single run's,
    :func:`piazzi._line_search.curvature_lengths` (the Hager-Zhang or the strong Wolfe search), a generator on numbers
    whose questions (the loss and slope at a step, whether two steps' points are told apart) the phases answer for all
    problems at once. Every rule of these
    runs is implemented, so no problem is handed to its generator. The state is on the CPU, points and gradients in
    the dtype of ``x0``, decisions in float64.
    """

    @staticmethod
    def refuses(settings: dict[str, Any]) -> str | None:
        """Why the phases do not cover a run with these ``settings``, or None if they do."""
        return None

    def __init__(self, driver, x: torch.Tensor, *, manifold, settings: dict[str, Any]):
        super().__init__(driver, x, manifold=manifold)
        self.max_iter, self.lr, self.eta = settings["max_iter"], settings["lr"], settings["eta"]
        self.c1, self.c2, self.hz_epsilon = settings["c1"], settings["c2"], settings["hz_epsilon"]
        self.line_search = settings["line_search"]
        self.max_ls, self.max_step = settings["max_backtracks"], settings["max_step"]
        self.ftol, self.gtol, self.xtol = settings["ftol"], settings["gtol"], settings["xtol"]
        batch, dtype = x.shape[0], x.dtype
        self.tiny, self.resolution = torch.finfo(dtype).tiny, self.eps**0.5
        f64, long, flag = torch.float64, torch.long, torch.bool
        self.stage = torch.full((batch,), _START, dtype=long)
        # The gradient's max-norm, and the gradient tolerance of each problem (relative to its first gradient).
        self.g_max, self.roundoff, self.tolerance = (torch.zeros(batch, dtype=f64) for _ in range(3))
        # The direction, whether it is a conjugate one, the next first step length, and the iteration.
        self.d = torch.zeros(batch, self.n, dtype=dtype)
        self.conjugate = torch.zeros(batch, dtype=flag)
        self.length = torch.zeros(batch, dtype=f64)
        self.it = torch.zeros(batch, dtype=long)
        # The start of the latest uncapped accepted move (the gradient test's evidence of a minimiser).
        self.last, self.has_last = x.clone(), torch.zeros(batch, dtype=flag)
        # The current line search: its slope, step cap and whether its first trial was uncapped, the trial waiting for
        # its evaluation, and the slot in the cache of each point it has evaluated (its point ``k`` at column ``k``).
        self.slope, self.cap = torch.zeros(batch, dtype=f64), torch.zeros(batch, dtype=f64)
        self.uncapped = torch.zeros(batch, dtype=flag)
        self.x_trial = x.clone()
        self.points = torch.zeros(batch, self.max_ls + 2, dtype=long)
        self.n_points = torch.zeros(batch, dtype=long)
        self.rules: dict[int, Generator[tuple, Any, tuple[int, float, bool]]] = {}
        # The points evaluated since the last accepted one (that one first), whose evaluations a search reuses: at most
        # two searches' (a failed one and its retry). The slots are shared by the batch: grown when a problem needs
        # another, and shrunk again once the problems still running need fewer (_compact).
        self.cache_x = torch.zeros(batch, 4, x.shape[1], dtype=dtype)
        self.cache_f = torch.zeros(batch, 4, dtype=f64)
        self.cache_g = torch.zeros(batch, 4, self.n, dtype=dtype)
        self.n_cache = torch.zeros(batch, dtype=long)
        # The latest earlier iterates and their losses (oldest first, right-aligned), to detect a cycle.
        self.recent_x = torch.zeros(batch, CYCLE_MEMORY, x.shape[1], dtype=dtype)
        self.recent_f = torch.zeros(batch, CYCLE_MEMORY, dtype=f64)
        self.n_recent = torch.zeros(batch, dtype=long)

    # The program, as the driver runs it.

    def requests(self, live):
        while True:  # an iteration may end without an evaluation (and the next one start)
            starting = live.where(self.stage[live.idx] == _ITERATE)
            if not len(starting):
                break
            self._iterate(starting)
            live = live.where(~self.driver.done[live.idx])
        waiting = live.where(self.stage[live.idx] == _EVALUATE)
        return [(FUN_GRAD, waiting, waiting.take(self.x_trial))] if len(waiting) else []

    def receive(self, rows, reply) -> None:
        if bool((self.stage[rows.idx] == _START).all()):
            self._begin(rows, reply)
        else:
            self._evaluated(rows, reply)

    def receive_gradients(self, rows, g: torch.Tensor) -> None:  # pragma: no cover - every evaluation has its gradient
        raise AssertionError("the phases of hzcg ask for no deferred gradient")

    # The phases.

    def _begin(self, rows, reply) -> None:
        """The value and gradient at ``x0``: the stops there, then the first direction (steepest descent)."""
        self.loss_dtype = reply.loss.dtype
        rows, f, g = self._first_evaluation(rows, reply)
        if not len(rows):
            return
        self._cache(rows, rows.take(self.x), f, g, reset=True)
        bad = ~torch.isfinite(g).all(-1)
        self.driver.finish(rows.where(bad), False, "gradient is not finite at x0", 0)
        rows, g = rows.keep(~bad, g)
        g_max = lane(g.abs().amax(-1))
        roundoff = self.eps * g_max
        tolerance = GRADIENT_PROGRESS_EPS * roundoff if self.gtol is None else torch.full_like(g_max, self.gtol)
        rows.put(self.g_max, g_max)
        rows.put(self.roundoff, roundoff)
        rows.put(self.tolerance, tolerance)
        code = stationary_verdict(g_max, tolerance, self.gtol is not None, torch.zeros_like(g_max, dtype=torch.bool))
        self.driver.finish_by_code(rows, code, STATIONARY, 0)
        rows, g = rows.keep(code == 0, g)
        rows.put(self.d, -g)
        rows.put(self.length, initial_length(self.lr, lane(g.abs().sum(-1)), self.tiny))
        rows.put(self.stage, _ITERATE)

    def _iterate(self, rows) -> None:
        """Start an iteration: its stops, the slope and step cap of its direction, then its line search."""
        over_budget = rows.take(self.it) >= self.max_iter
        self.driver.finish(rows.where(over_budget), False, "max_iter reached", self.max_iter)
        rows = rows.where(~over_budget)
        if not len(rows):
            return
        g, d = rows.take(self.g), rows.take(self.d)
        slope, d_max = lane(dot(g, d)), lane(d.abs().amax(-1))
        bad = ~torch.isfinite(slope) | (slope >= 0)
        self.driver.finish(rows.where(bad), False, "no finite descent direction", rows.where(bad).take(self.it) + 1)
        rows, slope, d_max = rows.keep(~bad, slope, d_max)
        cap = over(self.max_step, d_max)
        length = torch.minimum(rows.take(self.length), cap)
        rows.put(self.slope, slope)
        rows.put(self.cap, cap)
        rows.put(self.length, length)
        rows.put(self.uncapped, (length > 0) & (length < cap))
        # Scaling lr or max_step can underflow: neither search accepts a zero initial length.
        self._no_point(rows.where(~(length > 0)))
        searching = rows.where(length > 0)
        if not len(searching):
            return
        searching.put(self.n_points, 1)  # the search's point 0 is x
        searching.put(self.stage, _SEARCH)
        f, slope, length, cap = (searching.take(t).tolist() for t in (self.f, self.slope, self.length, self.cap))
        dtype_eps = self.eps
        for k, i in enumerate(searching.tolist()):
            self.rules[i] = curvature_lengths(
                self.line_search,
                f[k],
                slope[k],
                length[k],
                cap[k],
                self.c1,
                self.c2,
                self.hz_epsilon,
                self.max_ls,
                dtype_eps,
            )
        self._drive(dict.fromkeys(searching.tolist()))

    def _evaluated(self, rows, reply) -> None:
        """The value and gradient at the trials of some searches: kept for reuse, then sent to the searches' rules."""
        f, g = lane(reply.loss), reply.g
        x_t = rows.take(self.x_trial)
        self._record(rows, x_t, f)
        self.n_fun_grad[rows.idx] += 1
        slot = self._cache(rows, x_t, f, g)
        self._add_point(rows, slot)
        slope = lane(dot(g, rows.take(self.d)))
        rows.put(self.stage, _SEARCH)
        self._drive(dict(zip(rows.tolist(), zip(f.tolist(), slope.tolist(), strict=True), strict=True)))

    def _drive(self, answers: dict[int, Any]) -> None:
        """Send each search's rules their answer, and answer what they ask next, all problems at once.

        A search goes on until it waits for the evaluation of a trial not evaluated yet, or ends (and its iteration
        with it).
        """
        ended: dict[int, tuple[int, float, bool]] = {}
        while answers:
            resolved: list[tuple[int, float, float]] = []
            trials: list[tuple[int, float]] = []
            for i, answer in answers.items():
                try:
                    question = self.rules[i].send(answer)
                except StopIteration as stop:
                    ended[i] = stop.value
                    del self.rules[i]
                    continue
                if question[0] == HZ_RESOLVED:
                    resolved.append((i, question[1], question[2]))
                else:
                    trials.append((i, question[1]))
            answers = {}
            if resolved:
                rows = self.driver.rows(torch.tensor([i for i, _, _ in resolved]))
                a = torch.tensor([a for _, a, _ in resolved], dtype=torch.float64)
                b = torch.tensor([b for _, _, b in resolved], dtype=torch.float64)
                x, d = rows.take(self.x), rows.take(self.d)
                same = within(self.manifold, self._retract(x, a, d), self._retract(x, b, d), self.eps, batch=True)
                answers.update(zip(rows.tolist(), same.tolist(), strict=True))
            if trials:
                rows = self.driver.rows(torch.tensor([i for i, _ in trials]))
                t = torch.tensor([t for _, t in trials], dtype=torch.float64)
                d = rows.take(self.d)
                x_t = self._retract(rows.take(self.x), t, d)
                slot = self._look_up(rows, x_t)
                hit = slot >= 0
                if bool(hit.any()):  # evaluated already in this search or the one it retries: reused
                    again = rows.where(hit)
                    self._add_point(again, slot[hit])
                    f = self.cache_f[again.idx, slot[hit]]
                    slope = lane(dot(self.cache_g[again.idx, slot[hit]], d[hit]))
                    answers.update(zip(again.tolist(), zip(f.tolist(), slope.tolist(), strict=True), strict=True))
                waiting = rows.where(~hit)
                waiting.put(self.x_trial, x_t[~hit])
                waiting.put(self.stage, _EVALUATE)
        if ended:
            self._ended(ended)

    def _ended(self, ended: dict[int, tuple[int, float, bool]]) -> None:
        """Searches that have ended: their accepted points, or the iteration's failure."""
        rows = self.driver.rows(torch.tensor(list(ended)))
        index = torch.tensor([i for i, _, _ in ended.values()])
        t = torch.tensor([t for _, t, _ in ended.values()], dtype=torch.float64)
        ok = torch.tensor([ok for _, _, ok in ended.values()])
        slot = self.points[rows.idx, index]
        x_new, f_new, g_new = (c[rows.idx, slot] for c in (self.cache_x, self.cache_f, self.cache_g))
        g_new_max = lane(g_new.abs().amax(-1))
        moved = ~(x_new == rows.take(self.x)).all(-1)
        good = ok & (index > 0) & moved & torch.isfinite(f_new) & torch.isfinite(g_new_max)
        self._no_point(rows.where(~good))
        self._accept(rows.where(good), x_new[good], f_new[good], g_new[good], g_new_max[good], t[good])

    def _no_point(self, rows) -> None:
        """An iteration without a new point: a retry with steepest descent, or the end of the run."""
        if not len(rows):
            return
        conjugate = rows.take(self.conjugate)
        steepest = rows.where(~conjugate)
        iterations = steepest.take(self.it) + 1
        code = torch.zeros(len(steepest), dtype=torch.long)
        if self.gtol is None:  # a failed uncapped search may still be at a minimiser
            g_max = steepest.take(self.g_max)
            tolerance = GRADIENT_ROUNDOFF_EPS * steepest.take(self.roundoff)
            near = steepest.take(self.has_last) & within(
                self.manifold, steepest.take(self.last), steepest.take(self.x), self.resolution, batch=True
            )
            code = torch.where(steepest.take(self.uncapped), stationary_verdict(g_max, tolerance, False, near), 0)
        self.driver.finish_by_code(steepest, code, STATIONARY, iterations)
        self.driver.finish(steepest.where(code == 0), False, "line search failed", iterations[code == 0])
        retry = rows.where(conjugate)
        g = retry.take(self.g)
        retry.put(self.d, -g)
        retry.put(self.conjugate, False)
        retry.put(self.length, initial_length(self.lr, lane(g.abs().sum(-1)), self.tiny))
        self.it[retry.idx] += 1
        retry.put(self.stage, _ITERATE)

    def _accept(self, rows, x_new, f_new, g_new, g_new_max, t) -> None:
        """An accepted point: the move, the stopping rules, the cycle test and the next direction."""
        if not len(rows):
            return
        x_start, f_start, g_old, d_old = rows.take(self.x), rows.take(self.f), rows.take(self.g), rows.take(self.d)
        for name, value in (("x", x_new), ("f", f_new), ("g", g_new), ("g_max", g_new_max)):
            rows.put(getattr(self, name), value)
        uncapped = t < rows.take(self.cap)
        rows.put(self.last, x_start)
        rows.put(self.has_last, uncapped)
        self._cache(rows, x_new, f_new, g_new, reset=True)
        self._compact()
        iterations = rows.take(self.it) + 1
        near = uncapped & within(self.manifold, x_start, x_new, self.resolution, batch=True)
        code = stationary_verdict(g_new_max, rows.take(self.tolerance), self.gtol is not None, near)
        self.driver.finish_by_code(rows, code, STATIONARY, iterations)
        rows, x_start, f_start, g_old, d_old, x_new, f_new, g_new, t, uncapped, iterations = rows.keep(
            code == 0, x_start, f_start, g_old, d_old, x_new, f_new, g_new, t, uncapped, iterations
        )
        if not len(rows):
            return
        cycle = self._cycle(rows, x_start, f_start, x_new)
        stop = cycle.clone()
        small_change = ~stop & uncapped & function_change_small(self.ftol, f_start, f_new)
        self.driver.finish(rows.where(small_change), False, "function change below ftol", iterations[small_change])
        stop |= small_change
        small_step = ~stop & relative_step_small(self.xtol, x_start, x_new, batch=True)
        self.driver.finish(rows.where(small_step), True, "step below xtol", iterations[small_step])
        stop |= small_step
        going = ~stop
        rows, g_old, g_new, d_old, t = rows.keep(going, g_old, g_new, d_old, t)
        if not len(rows):
            return
        d, conjugate = self._direction(g_old, g_new, d_old)
        rows.put(self.d, d)
        rows.put(self.conjugate, conjugate)
        steepest_length = initial_length(self.lr, lane(g_new.abs().sum(-1)), self.tiny)
        rows.put(self.length, torch.where(conjugate, STEP_GROWTH * t, steepest_length))
        self.it[rows.idx] += 1
        rows.put(self.stage, _ITERATE)

    # Helpers.

    def _cycle(self, rows, x_start, f_start, x_new) -> torch.Tensor:
        """Note each row's earlier iterate, and end the runs whose step repeats an earlier step between two iterates.

        Those end at the lowest point of the cycle (all evaluated), without converging. Returns the mask of them.
        """
        idx = rows.idx
        self.recent_x[idx] = torch.cat([self.recent_x[idx, 1:], x_start[:, None]], 1)
        self.recent_f[idx] = torch.cat([self.recent_f[idx, 1:], f_start[:, None]], 1)
        self.n_recent[idx] = torch.clamp(self.n_recent[idx] + 1, max=CYCLE_MEMORY)
        points, count = self.recent_x[idx], self.n_recent[idx]
        slot = torch.arange(CYCLE_MEMORY - 1)
        # Slot j holds the earlier iterate i = j - (CYCLE_MEMORY - count) of a single run's list, for i <= count - 3.
        valid = (slot >= CYCLE_MEMORY - count[:, None]) & (slot <= CYCLE_MEMORY - 3)
        match = (points[:, 1:] == x_new[:, None]).all(-1) & (points[:, :-1] == x_start[:, None]).all(-1) & valid
        cycle = match.any(-1)
        if bool(cycle.any()):
            first = match[cycle].to(torch.long).argmax(-1)
            losses = self.recent_f[idx[cycle]]
            later = torch.arange(CYCLE_MEMORY) >= first[:, None]
            lowest = torch.where(later, losses, math.inf).argmin(-1)  # the earliest on ties, as min()
            ends = rows.where(cycle)
            ends.put(self.x, self.recent_x[ends.idx, lowest])
            ends.put(self.f, losses[torch.arange(len(lowest)), lowest])
            self.driver.finish(ends, False, "iterates cycle", ends.take(self.it) + 1)
        return cycle

    def _direction(self, g: torch.Tensor, g_new: torch.Tensor, d: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Each row's next direction (:func:`hz_beta`, or steepest descent) and whether it is a conjugate one."""
        y = g_new - g
        norm = torch.linalg.vector_norm
        terms = (dot(d, y), norm(d, dim=-1), norm(y, dim=-1), norm(g, dim=-1), dot(y, g_new), dot(y, y), dot(d, g_new))
        beta = hz_beta(*lane(torch.stack(terms, -1)).unbind(-1), eta=self.eta, eps=self.eps)
        candidate = -g_new + per_row(beta, d) * d
        slope, g_new_norm, candidate_norm = lane(
            torch.stack((dot(g_new, candidate), norm(g_new, dim=-1), norm(candidate, dim=-1)), -1)
        ).unbind(-1)
        conjugate = torch.isfinite(beta) & descends(slope, g_new_norm * candidate_norm, self.eps)
        return torch.where(conjugate[:, None], candidate, -g_new), conjugate & (beta != 0)

    def _cache(self, rows, x, f, g, *, reset: bool = False) -> torch.Tensor:
        """Keep the evaluations at ``x`` (one point per row), after the others or in place of them; their slots."""
        slot = torch.zeros(len(rows), dtype=torch.long) if reset else rows.take(self.n_cache)
        if len(rows) and int(slot.max()) >= self.cache_x.shape[1]:
            grow = self.cache_x.shape[1]
            self.cache_x = torch.cat([self.cache_x, torch.zeros_like(self.cache_x[:, :grow])], 1)
            self.cache_f = torch.cat([self.cache_f, torch.zeros_like(self.cache_f[:, :grow])], 1)
            self.cache_g = torch.cat([self.cache_g, torch.zeros_like(self.cache_g[:, :grow])], 1)
        self.cache_x[rows.idx, slot] = x
        self.cache_f[rows.idx, slot] = f
        self.cache_g[rows.idx, slot] = g
        rows.put(self.n_cache, slot + 1)
        return slot

    def _compact(self) -> None:
        """Shrink the cache to what the problems still running hold, when that is under half of its slots.

        A long search of one problem grows the slots of the whole batch; they go once its point is accepted (or its run
        ends), so that the batch does not keep the largest cache any problem ever needed.
        """
        running = ~self.driver.done
        need = max(4, int(self.n_cache[running].max()) if bool(running.any()) else 0)
        if 2 * need <= self.cache_x.shape[1]:
            self.cache_x = self.cache_x[:, :need].clone()
            self.cache_f = self.cache_f[:, :need].clone()
            self.cache_g = self.cache_g[:, :need].clone()

    def _look_up(self, rows, x: torch.Tensor) -> torch.Tensor:
        """The slot of each row's point ``x`` in its cache (the first that holds it), or -1."""
        kept = self.cache_x[rows.idx]
        valid = torch.arange(kept.shape[1]) < rows.take(self.n_cache)[:, None]
        equal = (kept == x[:, None]).all(-1) & valid
        return torch.where(equal.any(-1), equal.to(torch.long).argmax(-1), -1)

    def _add_point(self, rows, slot: torch.Tensor) -> None:
        """Add the evaluated points in ``slot`` of the cache to each row's search."""
        count = rows.take(self.n_points)
        self.points[rows.idx, count] = slot
        rows.put(self.n_points, count + 1)
