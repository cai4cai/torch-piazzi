"""Line search algorithms shared by gradient-based solvers.

Provides:

- :func:`cubic_interp`: cubic Hermite minimiser used by :func:`wolfe_steps`.
- :func:`backtrack_steps` (run by :func:`backtrack`) and :func:`quadratic_step`: the backtracking loop of the Armijo
  searches, here and in :func:`piazzi.gauss_newton` and :func:`piazzi.dogleg`, and its quadratic interpolation;
  :func:`ceres_step`, the interpolation of Ceres Solver's Armijo search, which the projected search of
  :func:`piazzi.dogleg` uses.
- :func:`armijo_search`: cheap Armijo backtracking (one forward pass per rejected trial), a generator of evaluation
  requests that relays :func:`backtrack_steps`.
- :func:`wolfe_lengths`, :func:`wolfe_steps`: strong Wolfe bracketing and zoom with cubic interpolation, as rules on
  numbers and as steps.
- :func:`hager_zhang_lengths`, :func:`hager_zhang_steps`: the Hager-Zhang search of CG_DESCENT, with approximate Wolfe
  conditions.
- :func:`curvature_lengths`, :func:`curvature_steps`: one of the two, by name.

Evaluation counting and graph management stay in the solver: :func:`armijo_search` takes the solver's
:class:`~piazzi._evaluation.ScalarEvaluator`, whose evaluations are generators of requests, and :func:`wolfe_steps` and
:func:`hager_zhang_steps` are generators of plain steps (each trial point, answered with its value, aux and gradient),
which a solver relays inside its requests (:func:`piazzi._requests.relay`) and a test drives with a function
(:func:`piazzi._requests.drive`). The common return tuple is::

    (x_new, f_new, aux_new, g_new_or_None, t_accepted, x_first, first_unmoved, search_ok)

``g_new_or_None`` is ``None`` only from :func:`armijo_search` when the accepted point came
from a ``value_fun`` evaluation (the caller must call its full evaluator to get the gradient).
``x_first`` is the first trial point (the full step), or ``None`` if its value was not finite: only
a finite first trial tells the caller anything about the distance to the minimiser or the curvature
along ``d``. ``search_ok`` is ``False`` when no sufficient decrease was found. Only then is
``first_unmoved`` meaningful: a finite first trial that left ``x`` unmoved within the resolution of
the dtype can signal a minimiser to working precision when the search was from memory.
"""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Callable, Generator
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import torch

from ._arguments import check_integer
from ._requests import Requests, drive, relay
from ._stopping import rounding_noise, unmoved, within
from ._tensors import detach_tree, dot, host_scalars, num

if TYPE_CHECKING:
    from ._bounds import Box
    from ._evaluation import ScalarEvaluator

__all__: list[str] = []  # private module; nothing exported directly

# :func:`hager_zhang_steps` is a port of LineSearches.jl's ``HagerZhang`` (src/hagerzhang.jl), which
# is licensed under the MIT licence:
#
# Copyright (c) 2012: John Myles White and other contributors (Optim.jl).
# Copyright (c) 2016: Asbjørn Nilsen Riseth and other contributors (LineSearches.jl).
#
# Permission is hereby granted, free of charge, to any person obtaining a copy of this software and
# associated documentation files (the "Software"), to deal in the Software without restriction,
# including without limitation the rights to use, copy, modify, merge, publish, distribute,
# sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all copies or
# substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT
# NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND
# NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM,
# DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT
# OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.


def cubic_interp(
    t0: float,
    f0: float,
    g0: float,
    t1: float,
    f1: float,
    g1: float,
    lo: float,
    hi: float,
) -> float:
    """Cubic minimiser of the Hermite interpolant through ``(t0, f0, g0)`` and ``(t1, f1, g1)``.

    Clamped to ``[lo, hi]``.  When the discriminant is negative (complex root), or the minimiser is
    undefined (a zero denominator, as for a piecewise-linear function whose slopes agree, or a
    NaN result) the midpoint is returned.  Ported from ``torch/optim/lbfgs.py::_cubic_interpolate``,
    which itself is ported from ``torch/optim/lswolfe.lua`` (BSD-3-Clause).
    """
    d1 = g0 + g1 - 3.0 * (f0 - f1) / (t0 - t1)
    d2sq = d1 * d1 - g0 * g1
    if d2sq >= 0.0:
        d2 = math.sqrt(d2sq)
        if t0 <= t1:
            num, den, base, width = g1 + d2 - d1, g1 - g0 + 2.0 * d2, t1, t1 - t0
        else:
            num, den, base, width = g0 + d2 - d1, g0 - g1 + 2.0 * d2, t0, t0 - t1
        t_min = base - width * num / den if den != 0.0 else math.nan
    else:
        t_min = math.nan
    if math.isnan(t_min):  # an infinite one is still clamped to the nearer end
        t_min = (lo + hi) / 2.0
    return min(max(t_min, lo), hi)


def _bracket_resolved(manifold, retract, x: torch.Tensor, d: torch.Tensor, a: float, b: float) -> bool:
    """Whether the points at steps ``a`` and ``b`` along ``d`` cannot be told apart at the resolution of ``x``.

    Compared entry by entry, each at its own scale (see :func:`piazzi._tensors.within`), so that a
    problem whose parameters are all tiny, or huge, is judged like any other.
    """
    return within(manifold, retract(manifold, x, a * d), retract(manifold, x, b * d), torch.finfo(x.dtype).eps)


def _lower_end(f0: float, f1: float) -> int:
    """Index (0 or 1) of the lower end of a bracket; a non-finite value is the higher one.

    A plain ``f0 <= f1`` is False when either is NaN, which would make a NaN trial point the low end.
    """
    if not math.isfinite(f0):
        return 1 if math.isfinite(f1) else 0
    return 0 if not math.isfinite(f1) or f0 <= f1 else 1


def armijo_ok(fn: Any, bound: Any) -> Any:
    """Whether ``fn`` is finite and ``fn <= bound``, elementwise (float64 tensors, one entry per problem)."""
    return torch.isfinite(fn) & (fn <= bound)


def quadratic_step(t: Any, f_t: Any, f0: Any, slope: Any, shrink: tuple[float, float] = (0.1, 0.5)) -> Any:
    """The step after ``t`` failed: the minimiser of the quadratic through ``(0, f0)`` with ``slope`` and ``(t, f_t)``.

    Kept within ``[shrink[0] t, shrink[1] t]``, and half of ``t`` (within the same range) when the quadratic has no
    minimum or ``f_t`` is NaN. :func:`armijo_search` keeps to ``[0.1 t, 0.5 t]``; the projected search of
    :func:`piazzi.dogleg` to Ceres's ``[1e-3 t, 0.6 t]``. Float64 tensors with one entry per problem (zero-dimensional
    in a single run), as the rules of :mod:`piazzi._stopping`.
    """
    denom = 2.0 * (f_t - f0 - slope * t)
    t_q = torch.where(denom > 0, -slope * t * t / denom, 0.5 * t)
    return torch.minimum(torch.maximum(t_q, shrink[0] * t), shrink[1] * t)


# Ceres Solver's Armijo line search (line_search_sufficient_function_decrease, max_line_search_step_contraction and
# min_line_search_step_contraction), which the projected search of piazzi.dogleg follows.
CERES_SUFFICIENT_DECREASE = 1e-4
CERES_MAX_CONTRACTION = 1e-3
CERES_MIN_CONTRACTION = 0.6


def ceres_step(t: float, f0: float, slope: float, f_t: float) -> float:
    """The step after ``t`` failed with loss ``f_t``, as Ceres's ``ArmijoLineSearch`` with quadratic interpolation.

    :func:`quadratic_step` within ``[1e-3 t, 0.6 t]``, and half of ``t`` when ``f_t`` is not finite (Ceres's invalid
    sample). ``f0`` and ``slope`` are the loss and its derivative along the path at ``0``.
    """
    return float(ceres_steps(num(t), num(f0), num(slope), num(f_t))) if math.isfinite(f_t) else 0.5 * t


def ceres_steps(t: Any, f0: Any, slope: Any, f_t: Any) -> Any:
    """:func:`ceres_step` on float64 tensors with one entry per problem."""
    step = quadratic_step(t, f_t, f0, slope, (CERES_MAX_CONTRACTION, CERES_MIN_CONTRACTION))
    return torch.where(torch.isfinite(f_t), step, 0.5 * t)


def ceres_armijo(f: float, f0: float, t: float, slope: float) -> bool:
    """Ceres's sufficient decrease at step ``t`` along a path from a loss ``f0`` with ``slope``, and a strict decrease.

    ``f <= f0 + 1e-4 t slope`` and ``f < f0``, which rounding can hide when ``t slope`` is below an ulp of ``f0``; a
    non-finite ``f`` never passes.
    """
    return math.isfinite(f) and bool(ceres_sufficient(f, f0, t, slope))


def ceres_sufficient(f: Any, f0: Any, t: Any, slope: Any) -> Any:
    """:func:`ceres_armijo` for a finite ``f``, on numbers or on float64 tensors with one entry per problem.

    ``-inf`` passes: the caller tests that the loss is finite.
    """
    return (f < f0) & (f <= f0 + CERES_SUFFICIENT_DECREASE * t * slope)


def projected_armijo_steps(
    f0: float, slope: float, f_first: float, to_bound: float, max_evaluations: int
) -> Generator[float, float | None, tuple[float, float]]:
    """Ceres's projected Armijo line search along ``a -> P(x + a s)``, from a first trial at ``a = 1``.

    The projected search of :func:`piazzi.dogleg` and :func:`piazzi.gauss_newton` with bounds. The test is
    :func:`ceres_armijo` with the slope ``g^T s`` of the unprojected step, as in Ceres; the next step is
    :func:`ceres_step`, except after a trial that a bound cut (``a > to_bound``, the step to the first bound along
    ``s``): then it is ``to_bound``, whose point is not projected, so that it keeps the direction of ``s`` and the next
    point can pin that bound. Ceres backtracks along the projected path alone, which from near a bound creeps towards
    it in tiny steps (MGH 18 with bounds). A generator of the steps (:func:`backtrack_steps`): it yields each step
    ``a`` and receives its loss, or ``None`` to stop without evaluating; ``max_evaluations`` counts the first trial
    (Ceres's ``max_num_line_search_step_size_iterations``).

    Returns:
        tuple: ``(a, f_a)``, the step and loss of the last trial evaluated.
    """

    def next_step(a: float, f_a: float) -> float:
        return to_bound if 0 < to_bound < a else ceres_step(a, f0, slope, f_a)

    a, f_a, _ = yield from backtrack_steps(
        1.0, f_first, lambda f, a: ceres_armijo(f, f0, a, slope), next_step, max_evaluations - 1
    )
    return a, f_a


@dataclass
class ProjectedTrial:
    """The last point that a projected search evaluated.

    The point, its step in the coordinates of ``g``, whether a bound cut it, the model's predicted decrease, and its
    loss, ``aux`` and model (``None`` for a value-only evaluation).
    """

    x: torch.Tensor
    s: torch.Tensor
    clipped: bool
    pred: float
    f: torch.Tensor
    aux: Any
    model: Any


def projected_search(
    trial: ProjectedTrial,
    box: Box,
    f0: float,
    noise: float,
    slope: float,
    step_x: torch.Tensor,
    to_bound: float,
    faces: torch.Tensor | None,
    predict: Callable[[torch.Tensor], float],
    evaluate_point: Callable[[torch.Tensor], Requests[tuple[torch.Tensor, Any, Any]]],
    max_evaluations: int,
) -> Requests[tuple[float, float]]:
    """:func:`projected_armijo_steps` along ``a -> P(x + a s)``, from the first trial in ``trial``.

    The projected search of :func:`piazzi.dogleg` and of Levenberg-Marquardt in :func:`piazzi.gauss_newton` with
    bounds, as a generator of evaluation requests (:mod:`piazzi._requests`). Each point after the first is
    :meth:`Box.trial <piazzi._bounds.Box.trial>`, evaluated by the requests of ``evaluate_point`` (a value-only
    evaluation where the solver has one), unless the model puts its change of the loss (``predict`` of its step)
    within ``noise`` or rounding does not tell it apart from the last point or from ``x``: the search then stops
    without evaluating. ``trial`` is updated to the last point evaluated.

    Returns:
        tuple: ``(a, f_a)``, the step and loss of the last trial evaluated.
    """

    def evaluate(a: float) -> Requests[float | None]:
        x_a, s_a, clipped_a = box.trial(a, step_x, faces if a == to_bound else None)
        pred_a = predict(s_a)
        if abs(pred_a) <= noise or torch.equal(x_a, trial.x) or torch.equal(x_a, box.x):
            return None
        trial.x, trial.s, trial.clipped, trial.pred = x_a, s_a, clipped_a, pred_a
        trial.f, trial.aux, trial.model = yield from evaluate_point(x_a)
        return trial.f.item()

    steps = projected_armijo_steps(f0, slope, trial.f.item(), to_bound, max_evaluations)
    return (yield from relay(steps, evaluate))


def backtrack_steps(
    t: float,
    f_t: float,
    sufficient: Callable[[float, float], bool],
    next_step: Callable[[float, float], float],
    max_backtracks: int,
) -> Generator[float, float | None, tuple[float, float, bool]]:
    """Backtrack from a first trial at step ``t`` with loss ``f_t`` until ``sufficient(f, t)`` holds.

    The loop shared by the Armijo searches: :func:`armijo_search`, the Armijo backtracking of
    :func:`piazzi.gauss_newton` and the projected search of :func:`piazzi.dogleg`. Each of them evaluates the first
    trial itself, and keeps the points, auxiliary outputs and evaluation counts in its own evaluation. A generator: it
    yields each step to try and receives its loss, or ``None`` to end the search without evaluating (a point that
    rounding does not tell apart from one already seen, for example), after which the trial that failed remains the
    last one. :func:`backtrack` runs it with a function, :func:`piazzi._requests.relay` inside a solver's requests.

    Args:
        t (float): the step of the first trial.
        f_t (float): its loss.
        sufficient (Callable): ``sufficient(f, t)``, the acceptance test of a trial.
        next_step (Callable): ``next_step(t, f_t)``, the step to try after ``t`` failed.
        max_backtracks (int): most evaluations after the first.

    Returns:
        tuple: ``(t, f_t, ok)``, the last trial evaluated and whether it passed ``sufficient``.
    """
    n, ok = 0, sufficient(f_t, t)
    while not ok and n < max_backtracks:
        t_next = next_step(t, f_t)
        f_next = yield t_next
        if f_next is None:
            break
        t, f_t = t_next, f_next
        n, ok = n + 1, sufficient(f_t, t)
    return t, f_t, ok


def backtrack(
    t: float,
    f_t: float,
    sufficient: Callable[[float, float], bool],
    next_step: Callable[[float, float], float],
    evaluate: Callable[[float], float | None],
    max_backtracks: int,
) -> tuple[float, float, bool]:
    """:func:`backtrack_steps`, with ``evaluate(t)`` giving the loss at step ``t`` (or ``None`` to stop)."""
    return drive(backtrack_steps(t, f_t, sufficient, next_step, max_backtracks), evaluate)


NONMONOTONE_SEARCHES = ("gll", "zh_average")


def check_nonmonotone(line_search: str, gll_memory: int, zh_eta: float) -> None:
    """Validate the parameter of the non-monotone search that ``line_search`` selects."""
    if line_search == "gll":
        check_integer("gll_memory", gll_memory, 1)
    if line_search == "zh_average" and not 0 <= zh_eta < 1:
        raise ValueError(f"zh_eta must be in [0, 1), got {zh_eta!r}")


def zhang_hager_average(average: Any, weight: Any, eta: float, f: Any) -> tuple[Any, Any]:
    """The Zhang-Hager average and weight after an accepted loss ``f``.

    ``Q_new = 1 + eta Q`` and ``C_new = (eta Q C + f) / Q_new``.

    Float64 tensors with one entry per problem (zero-dimensional in a single run), as the rules of
    :mod:`piazzi._stopping`.
    """
    old = eta * weight
    weight = old + 1.0
    return (old / weight) * average + f / weight, weight


def lowest_loss(lowest: Any, f: Any, dtype: torch.dtype) -> tuple[Any, Any]:
    """The lowest accepted loss after ``f``, and whether ``f`` is within rounding noise of it (the point to return)."""
    lowest = torch.minimum(lowest, f)
    return lowest, f <= lowest + rounding_noise(lowest, dtype)


class NonmonotoneTracker:
    """The reference loss of a non-monotone Armijo search and the point that the run returns.

    The reference is the largest of the last ``gll_memory`` accepted losses (Grippo, Lampariello and Lucidi), or
    the Zhang-Hager weighted average ``C`` with ``Q_new = 1 + zh_eta * Q`` and
    ``C_new = (zh_eta * Q * C + f_new) / Q_new``, from ``C = f(x0)`` and ``Q = 1``.

    The point returned is the latest accepted one whose loss is within rounding noise (``8 * eps * |loss|`` in
    the loss's dtype) of the lowest accepted loss: the lowest itself, unless a later iterate ties it to working
    precision. A stopping rule at such a later iterate then applies to the point returned, which a stop at a point
    other than the returned one does not.
    """

    def __init__(self, line_search: str, gll_memory: int, zh_eta: float, x, f, aux):
        self.recent = deque([f.item()], maxlen=gll_memory) if line_search == "gll" else None
        self.average, self.weight, self.eta = f.item(), 1.0, zh_eta
        self.dtype = f.dtype
        self.lowest = f.item()
        self.point = x.clone(), f.clone(), detach_tree(aux, clone=True)

    @classmethod
    def create(cls, line_search: str, gll_memory: int, zh_eta: float, x, f, aux) -> NonmonotoneTracker | None:
        """A tracker, or ``None`` for ordinary Armijo, which ``gll_memory=1`` and ``zh_eta=0`` are."""
        if (line_search == "gll" and gll_memory > 1) or (line_search == "zh_average" and zh_eta > 0):
            return cls(line_search, gll_memory, zh_eta, x, f, aux)
        return None

    @property
    def reference(self) -> float:
        """The loss that the Armijo condition compares a trial with, instead of the current loss."""
        return max(self.recent) if self.recent is not None else self.average

    def accept(self, x, f, aux) -> None:
        """Record an accepted point with a finite loss."""
        fn = f.item()
        if self.recent is not None:
            self.recent.append(fn)
        else:
            average, weight = zhang_hager_average(num(self.average), num(self.weight), self.eta, num(fn))
            self.average, self.weight = float(average), float(weight)
        lowest, best = lowest_loss(num(self.lowest), num(fn), self.dtype)
        self.lowest = float(lowest)
        if bool(best):
            self.point = x.clone(), f.clone(), detach_tree(aux, clone=True)


class NonmonotoneRows:
    """:class:`NonmonotoneTracker` for each problem of a batch, as columns: the state of the vectorised phases.

    The same rules (:func:`zhang_hager_average`, :func:`lowest_loss`, the largest of the last ``gll_memory`` losses),
    on one row per problem: its reference loss ``ref``, the point it returns and the loss there, and what the
    reference is made of (the ring ``recent`` of the last accepted losses, or the Zhang-Hager ``average`` and
    ``weight``). A problem takes part from :meth:`begin`, its first evaluation.
    """

    def __init__(self, line_search: str, gll_memory: int, zh_eta: float, x: torch.Tensor):
        self.gll, self.eta = line_search == "gll", zh_eta
        batch, f64 = x.shape[0], torch.float64
        self.started = torch.zeros(batch, dtype=torch.bool, device="cpu")
        self.recent = torch.zeros(batch, gll_memory if self.gll else 1, dtype=f64, device="cpu")
        self.average, self.weight, self.lowest, self.ref, self.point_f = (
            torch.zeros(batch, dtype=f64, device="cpu") for _ in range(5)
        )
        self.point_x = x.clone()

    @classmethod
    def create(cls, line_search: str, gll_memory: int, zh_eta: float, x: torch.Tensor) -> NonmonotoneRows | None:
        """The columns, or ``None`` for ordinary Armijo, which ``gll_memory=1`` and ``zh_eta=0`` are."""
        if (line_search == "gll" and gll_memory > 1) or (line_search == "zh_average" and zh_eta > 0):
            return cls(line_search, gll_memory, zh_eta, x)
        return None

    def begin(self, rows, x: torch.Tensor, f: torch.Tensor) -> None:
        """Start the problems of ``rows`` from their points ``x`` with losses ``f`` (float64)."""
        rows.put(self.started, True)
        rows.put(self.point_x, x)
        for column in (self.recent, self.average, self.lowest, self.ref, self.point_f):
            rows.put(column, f if column.ndim == 1 else f[:, None].expand(-1, column.shape[1]))
        rows.put(self.weight, 1.0)

    def accept(self, rows, x_new: torch.Tensor, f: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
        """Note the accepted points ``x_new`` with losses ``f``: the reference loss and the point to return.

        Returns which of them are now the points to return.
        """
        if self.gll:
            window = torch.cat([rows.take(self.recent)[:, 1:], f[:, None]], 1)
            rows.put(self.recent, window)
            rows.put(self.ref, window.amax(-1))
        else:
            average, weight = zhang_hager_average(rows.take(self.average), rows.take(self.weight), self.eta, f)
            rows.put(self.average, average)
            rows.put(self.weight, weight)
            rows.put(self.ref, average)
        lowest, best = lowest_loss(rows.take(self.lowest), f, dtype)
        rows.put(self.lowest, lowest)
        better = rows.where(best)
        better.put(self.point_x, x_new[best])
        better.put(self.point_f, f[best])
        return best

    def finish(self, columns: dict[str, Any], x: torch.Tensor, converged: torch.Tensor, messages: list[str]) -> None:
        """Put the point each problem returned into the result ``columns``, given its last iterate ``x``.

        A stop at a last iterate that is not the point returned does not vouch for it: ``converged`` becomes False and
        the message says so.
        """
        differs = self.started & ~(self.point_x == x).all(-1)
        loss = columns["fun"].dtype
        columns["x"] = torch.where(self.started[:, None], self.point_x, columns["x"])
        columns["fun"] = torch.where(self.started, self.point_f.to(loss), columns["fun"])
        warn = differs & converged
        columns["converged"] = converged & ~differs
        columns["message"] = [
            f"{m} at the last iterate, which is not the best accepted point" if w else m
            for m, w in zip(messages, warn.tolist(), strict=True)
        ]


def armijo_search(
    x: torch.Tensor,
    f_val: float,
    d: torch.Tensor,
    t: float,
    gtd: float,
    used_memory: bool,
    manifold,
    c1: float,
    max_backtracks: int,
    evaluator: ScalarEvaluator,
    retract,
    *,
    f_ref: float | None = None,
) -> Requests[tuple]:
    """Armijo backtracking line search, as a generator of evaluation requests (:mod:`piazzi._requests`).

    Each trial that fails the sufficient-decrease condition costs one forward pass (a trial of ``evaluator``, or its
    ``value_fun`` when it has one); the backward pass runs only once a point is accepted, as the request right after
    that point's evaluation. The evaluator counts every evaluation, a rejected trial included. When the accepted point
    came from a ``value_fun`` evaluation the returned ``g_new`` is ``None``; the caller must call its full evaluator.
    The loop is :func:`backtrack_steps`, relayed.

    Args:
        x (Tensor): current flat iterate.
        f_val (float): objective value at ``x``.
        d (Tensor): search direction (flat).
        t (float): initial step length.
        gtd (float): directional derivative ``g · d`` at ``x``.
        used_memory (bool): whether the direction came from L-BFGS memory (vs steepest descent).
        manifold: manifold object or ``None``.
        c1 (float): Armijo sufficient-decrease constant.
        max_backtracks (int): maximum number of step reductions.
        evaluator (ScalarEvaluator): the solver's evaluations: ``request_trial(xv)``, the requests of
            ``(f, aux, pending)``; ``request_value(xv)``, those of ``f`` (no-grad, used when ``has_value_fun``);
            ``request_gradient(xv, pending)``, those of ``g``, the deferred backward pass; and ``reject(pending)``,
            which counts a rejected trial.
        retract: ``retract(manifold, x, delta)`` → ``x_new``.
        f_ref (float, optional): reference loss for sufficient decrease. Interpolation still uses
            the current loss ``f_val``. Default: ``None``, which uses ``f_val``.

    Returns:
        tuple: ``(x_new, f_new, aux_new, g_new_or_None, t, x_first, first_unmoved, search_ok)``.
            ``first_unmoved`` is ``False`` on success and only checked on failure.
    """
    x_new = retract(manifold, x, t * d)
    f_new, aux_new, pending = yield from evaluator.request_trial(x_new)
    first_value = f_new.item()
    x_first = x_new if math.isfinite(first_value) else None
    reference = f_val if f_ref is None else f_ref

    def evaluate(t_next: float) -> Requests[float]:
        nonlocal x_new, f_new, aux_new, pending
        evaluator.reject(pending)
        pending = None  # free the rejected trial's graph before the next forward pass
        x_new = retract(manifold, x, t_next * d)
        if not evaluator.has_value_fun:
            f_new, aux_new, pending = yield from evaluator.request_trial(x_new)
        else:
            f_new, pending = (yield from evaluator.request_value(x_new)), None
        return f_new.item()

    steps = backtrack_steps(
        t,
        first_value,
        lambda f, t_: bool(armijo_ok(num(f), num(reference + c1 * t_ * gtd))),
        lambda t_, f: float(quadratic_step(num(t_), num(f), num(f_val), num(gtd))),
        max_backtracks,
    )
    t, _, ok = yield from relay(steps, evaluate)
    if not ok:  # no sufficient decrease found
        first_unmoved = used_memory and x_first is not None and unmoved(manifold, x, x_first)
        evaluator.reject(pending)
        return x_new, f_new, aux_new, None, t, x_first, first_unmoved, False
    # Accepted.  Resolve the deferred backward pass, or flag that the caller must re-evaluate.
    # pending is None when the accepted point came from a value_fun evaluation (no graph kept).
    g_new = None if pending is None else (yield from evaluator.request_gradient(x_new, pending))
    return x_new, f_new, aux_new, g_new, t, x_first, False, True


class _SearchEnded(Exception):
    """Ends the Hager-Zhang search early; the search then falls back to its best point.

    Raised once the trial budget is spent, or when a bracket end that must descend does not (the gradient is
    inconsistent with the values).
    """


# The questions of the searches' rules on numbers (:func:`wolfe_lengths`, :func:`hager_zhang_lengths`): a trial step,
# and whether two steps' points are told apart.
HZ_TRIAL = "trial"
HZ_RESOLVED = "resolved"


def wolfe_lengths(
    f_val: float,
    gtd: float,
    t_init: float,
    t_max: float,
    c1: float,
    c2: float,
    max_ls: int,
) -> Generator[tuple, Any, tuple[int, float, bool]]:
    """The rules of the strong Wolfe search on numbers: the step lengths to try, and which point it accepts.

    A generator of questions about the line, which :func:`wolfe_steps` answers for one problem and the vectorised
    phases of :func:`piazzi.hzcg` for each problem of a batch (``piazzi._hzcg.ConjugateGradientPhases``): it yields
    ``(HZ_TRIAL, t)``, answered with the loss and the slope ``g_t^T d`` at the step ``t`` (floats), and
    ``(HZ_RESOLVED, a, b)``, answered with whether the points at the steps ``a`` and ``b`` are within the resolution of
    ``x``. It returns ``(i, t, ok)``: the index of the point it ends at (``0`` for ``x``, ``k`` for its ``k``-th
    trial), its step, and whether it is acceptable. See :func:`wolfe_steps` for the rules.
    """
    # Every evaluated point; index 0 is the start.
    alphas, values, slopes = [0.0], [f_val], [gtd]

    def evaluate(t: float) -> Generator[tuple, Any, int]:
        f_value, slope = yield HZ_TRIAL, t
        alphas.append(t)
        values.append(f_value)
        slopes.append(slope)
        return len(alphas) - 1

    def armijo(i: int) -> bool:
        return math.isfinite(values[i]) and values[i] <= f_val + c1 * alphas[i] * gtd

    # ---- bracketing phase (Algorithm 3.5) ----
    i_prev, ls_iter = 0, 0
    bracket: list[int] = []  # the indices of the bracket's ends
    done = False
    t = t_init
    i = yield from evaluate(t)
    while ls_iter < max_ls:
        f_new_v, gtd_new = values[i], slopes[i]
        # Violation of Armijo, or the function went back up (monotone bracketing).
        if not math.isfinite(f_new_v) or f_new_v > f_val + c1 * t * gtd or (ls_iter > 0 and f_new_v >= values[i_prev]):
            bracket = [i_prev, i]
            break
        if abs(gtd_new) <= -c2 * gtd:
            # Strong Wolfe conditions already satisfied.
            bracket = [i]
            done = True
            break
        if gtd_new >= 0:
            # Derivative turned positive: bracket is [t, t_prev].
            bracket = [i, i_prev]
            break
        if t >= t_max:
            # Cannot expand beyond max_step: take this point (Armijo holds, curvature may not).
            return i, t, True
        # Expand: interpolate a new trial step in [t + 0.01*(t-t_prev), min(10*t, t_max)].
        t_prev, f_prev, gtd_prev = alphas[i_prev], values[i_prev], slopes[i_prev]
        min_step = min(t + 0.01 * (t - t_prev), t_max)
        max_step = min(t * 10.0, t_max)
        t_new = cubic_interp(t_prev, f_prev, gtd_prev, t, f_new_v, gtd_new, min_step, max_step)
        i_prev = i
        t = t_new
        i = yield from evaluate(t)
        ls_iter += 1

    if ls_iter == max_ls and not done and not bracket:
        # Budget exhausted during expansion without bracketing. The last trial was never put
        # through the tests above: if it went back up (or is not finite), the previous trial,
        # which satisfied Armijo with a descending slope, is the better point.
        ok = t > 0 and armijo(i)
        if alphas[i_prev] > 0 and (not ok or values[i] >= values[i_prev]):
            return i_prev, alphas[i_prev], True
        return i, t, ok

    if done:
        return bracket[0], alphas[bracket[0]], True

    # ---- zoom phase (Algorithm 3.6) ----
    low_pos = _lower_end(values[bracket[0]], values[bracket[-1]])
    high_pos = 1 - low_pos
    insuf_progress = False
    while ls_iter < max_ls:
        ends = [alphas[k] for k in bracket]
        # Bracket collapsed below the resolution of x.
        if (yield HZ_RESOLVED, ends[0], ends[1]):
            break
        # Cubic interpolation within the current bracket.
        t = cubic_interp(
            ends[0],
            values[bracket[0]],
            slopes[bracket[0]],
            ends[1],
            values[bracket[1]],
            slopes[bracket[1]],
            min(ends),
            max(ends),
        )
        # Guard against insufficient progress (t lands too close to a boundary).
        eps_bracket = 0.1 * (max(ends) - min(ends))
        if min(max(ends) - t, t - min(ends)) < eps_bracket:
            if insuf_progress or t >= max(ends) or t <= min(ends):
                t = max(ends) - eps_bracket if abs(t - max(ends)) < abs(t - min(ends)) else min(ends) + eps_bracket
                insuf_progress = False
            else:
                insuf_progress = True
        else:
            insuf_progress = False

        i = yield from evaluate(t)
        ls_iter += 1
        f_new_v, gtd_new = values[i], slopes[i]

        if not math.isfinite(f_new_v) or f_new_v > f_val + c1 * t * gtd or f_new_v >= values[bracket[low_pos]]:
            # Armijo failed or not better than the current low: update the high end.
            bracket[high_pos] = i
            low_pos = _lower_end(values[bracket[0]], values[bracket[1]])
            high_pos = 1 - low_pos
        else:
            if abs(gtd_new) <= -c2 * gtd:
                # Strong Wolfe conditions satisfied.
                return i, t, True
            if gtd_new * (alphas[bracket[high_pos]] - alphas[bracket[low_pos]]) >= 0:
                # Old high becomes new low.
                bracket[high_pos] = bracket[low_pos]
            # New point becomes the new low.
            bracket[low_pos] = i

    # Return the best Armijo-satisfying point found (strong Wolfe may not have been met).
    best = bracket[low_pos]
    return best, alphas[best], alphas[best] > 0 and armijo(best)


def _steps_of(
    rules: Generator[tuple, Any, tuple[int, float, bool]],
    x: torch.Tensor,
    f_val: float,
    g: torch.Tensor,
    aux,
    d: torch.Tensor,
    used_memory: bool,
    manifold,
    retract,
) -> Generator[torch.Tensor, tuple[torch.Tensor, Any, torch.Tensor], tuple]:
    """Answer the questions of a search's ``rules`` for one problem: the steps that :func:`wolfe_steps` yields.

    Each trial is a point to evaluate; the points are kept to return the one the rules end at, with
    ``(x_new, f_new, aux_new, g_new, t, x_first, first_unmoved, search_ok)``.
    """
    pts_x, pts_f, pts_aux, pts_g = [x], [torch.tensor(f_val, dtype=g.dtype, device=g.device)], [aux], [g]
    x_first: torch.Tensor | None = None
    first_unmoved = False
    answer: Any = None
    while True:
        try:
            question = rules.send(answer)
        except StopIteration as stop:
            i, t, ok = stop.value
            return pts_x[i], pts_f[i], pts_aux[i], pts_g[i], t, x_first, first_unmoved, ok
        if question[0] == HZ_RESOLVED:
            answer = _bracket_resolved(manifold, retract, x, d, question[1], question[2])
            continue
        x_t = retract(manifold, x, question[1] * d)
        f_t, aux_t, g_t = yield x_t
        answer = f_value, _ = host_scalars(f_t, dot(g_t, d))
        pts_x.append(x_t)
        pts_f.append(f_t)
        pts_aux.append(aux_t)
        pts_g.append(g_t)
        if len(pts_x) == 2:  # the first trial
            x_first = x_t if math.isfinite(f_value) else None
            first_unmoved = used_memory and x_first is not None and unmoved(manifold, x, x_first)


def wolfe_steps(
    x: torch.Tensor,
    f_val: float,
    g: torch.Tensor,
    aux,
    d: torch.Tensor,
    t_init: float,
    t_max: float,
    gtd: float,
    used_memory: bool,
    manifold,
    c1: float,
    c2: float,
    max_ls: int,
    retract,
) -> Generator[torch.Tensor, tuple[torch.Tensor, Any, torch.Tensor], tuple]:
    """Strong Wolfe line search: bracketing phase then zoom with cubic interpolation.

    A generator of plain steps: it yields each trial point and receives ``(f, aux, g)`` there, the value-and-gradient
    evaluation that the caller counts. A test drives it with a function; a solver relays it
    (:func:`piazzi._requests.relay`) inside its requests. The rules are those of :func:`wolfe_lengths`, which works on
    numbers: this generator answers its questions for one problem.

    Implements Nocedal and Wright (2006) Algorithms 3.5 and 3.6.  Every trial point requires
    a gradient evaluation (the curvature condition needs it), so all evaluations are counted
    in ``n_fun_grad`` by the caller.  The curvature condition guarantees ``sᵀy > 0``
    at any point that fully satisfies the strong Wolfe conditions; when the budget is exhausted
    the best point found is returned with ``search_ok=True`` if it moved and satisfies Armijo,
    or ``search_ok=False`` otherwise (a step of length zero is never a success).

    The implementation is ported from ``torch/optim/lbfgs.py::_strong_wolfe`` (BSD-3-Clause),
    which is itself ported from ``torch/optim/lswolfe.lua``.  Manifold support follows Ceres
    Solver's line-search minimiser: steps are applied via the manifold's ``plus`` operator and
    directional derivatives are computed in tangent coordinates.

    Args:
        x (Tensor): current flat iterate.
        f_val (float): objective value at ``x``.
        g (Tensor): gradient at ``x`` (flat, tangent coordinates).
        aux: auxiliary output at ``x`` (returned if the search ends back at ``x``).
        d (Tensor): search direction (flat, tangent coordinates).
        t_init (float): initial step length.
        t_max (float): largest step length (``max_step`` over the largest entry of ``d``); the
            expansion phase never goes beyond it.
        gtd (float): directional derivative ``g · d`` at ``x`` (must be negative).
        used_memory (bool): whether the direction came from L-BFGS memory (vs steepest descent).
        manifold: manifold object or ``None``.
        c1 (float): Armijo sufficient-decrease constant (``0 < c1 < c2``).
        c2 (float): curvature constant (``c1 < c2 < 1``).
        max_ls (int): number of trial points after the first one (as ``max_backtracks`` for
            Armijo), for the bracketing and zoom phases together.
        retract: ``retract(manifold, x, delta)`` → ``x_new``.

    Returns:
        tuple: ``(x_new, f_new, aux_new, g_new, t, x_first, first_unmoved, search_ok)``
    """
    rules = wolfe_lengths(f_val, gtd, t_init, t_max, c1, c2, max_ls)
    return (yield from _steps_of(rules, x, f_val, g, aux, d, used_memory, manifold, retract))


def hager_zhang_lengths(
    f_val: float,
    gtd: float,
    t_init: float,
    t_max: float,
    c1: float,
    c2: float,
    epsilon: float,
    max_ls: int,
    dtype_eps: float,
) -> Generator[tuple, Any, tuple[int, float, bool]]:
    """The rules of the Hager-Zhang search on numbers: the step lengths to try, and which point it accepts.

    A generator of questions about the line, which :func:`hager_zhang_steps` answers for one problem and the vectorised
    phases of :func:`piazzi.hzcg` for each problem of a batch (``piazzi._hzcg.ConjugateGradientPhases``): it yields
    ``(HZ_TRIAL, t)``, answered with the loss and the slope ``g_t^T d`` at the step ``t`` (floats), and
    ``(HZ_RESOLVED, a, b)``, answered with whether the points at the steps ``a`` and ``b`` are within the resolution of
    ``x`` (asked only once the steps themselves are not). It returns ``(i, t, ok)``: the index of the point it ends at
    (``0`` for ``x``, ``k`` for its ``k``-th trial), its step, and whether it is acceptable. See
    :func:`hager_zhang_steps` for the rules.
    """
    rho, gamma, psi3 = 5.0, 2.0 / 3.0, 0.1  # HZ's expansion factor, contraction test and shrink factor
    phi_lim = f_val + epsilon * abs(f_val)

    # Every evaluated point; index 0 is the start.
    alphas, values, slopes = [0.0], [f_val], [gtd]

    def evaluate(t: float) -> Generator[tuple, Any, int]:
        if len(alphas) - 1 > max_ls or not t > 0:  # a step that underflowed to 0 is the start, evaluated already
            raise _SearchEnded
        f_value, slope = yield HZ_TRIAL, t
        alphas.append(t)
        values.append(f_value)
        slopes.append(slope)
        return len(alphas) - 1

    def finite(i: int) -> bool:
        return math.isfinite(values[i]) and math.isfinite(slopes[i])

    def collapsed(a: float, b: float) -> Generator[tuple, Any, bool]:
        # bracket below the resolution of t, or of x (entry by entry)
        if b - a <= 2.2e-16 * abs(b):
            return True
        return (yield HZ_RESOLVED, a, b)

    def satisfies_wolfe(i: int) -> bool:
        t, f_t, df_t = alphas[i], values[i], slopes[i]
        exact = c1 * gtd >= (f_t - f_val) / t and df_t >= c2 * gtd
        approx = (2 * c1 - 1) * gtd >= df_t >= c2 * gtd and f_t <= phi_lim
        return exact or approx

    def acceptable(i: int) -> bool:  # a finite step with enough decrease (up to epsilon for approximate Wolfe)
        t = alphas[i]
        return (
            i > 0
            and t > 0
            and finite(i)
            and values[i] <= phi_lim
            and (values[i] <= f_val + c1 * t * gtd or satisfies_wolfe(i))
        )

    def result(i: int) -> tuple[int, float, bool]:
        return i, alphas[i], acceptable(i)

    def secant(ia: int, ib: int) -> float:
        den = slopes[ib] - slopes[ia]
        if den == 0.0 or not math.isfinite(den):
            return math.nan
        return (alphas[ia] * slopes[ib] - alphas[ib] * slopes[ia]) / den

    def bisect(ia: int, ib: int) -> Generator[tuple, Any, tuple[int, int, bool]]:
        # HZ, stage U3 with theta = 1/2: returns (ia, ib, wolfe found at ib)
        a, b = alphas[ia], alphas[ib]
        while not (yield from collapsed(a, b)):
            mid = 0.5 * (a + b)
            im = yield from evaluate(mid)
            if satisfies_wolfe(im):
                return ia, im, True
            if slopes[im] >= 0.0:
                return ia, im, False
            if values[im] <= phi_lim and math.isfinite(slopes[im]):
                a, ia = mid, im
            else:
                b, ib = mid, im
        return ia, ib, False

    def update(ia: int, ib: int, ic: int) -> Generator[tuple, Any, tuple[int, int, bool]]:  # HZ, U0-U3
        a, b, c = alphas[ia], alphas[ib], alphas[ic]
        if not a < c < b:  # only a point strictly inside can narrow the bracket
            return ia, ib, False
        if slopes[ic] >= 0.0:
            return ia, ic, False
        if values[ic] <= phi_lim and math.isfinite(slopes[ic]):
            return ic, ib, False
        return (yield from bisect(ia, ic))

    def secant2(ia: int, ib: int) -> Generator[tuple, Any, tuple[bool, int, int]]:
        # HZ, stages S1-S4: returns (wolfe found, iA, iB)
        if not slopes[ia] < 0.0:  # the bracket invariant: inaccurate gradients can break it
            raise _SearchEnded
        a, b = alphas[ia], alphas[ib]
        c = secant(ia, ib)
        if not a < c < b:  # not finite, or on an endpoint: bisect instead
            c = 0.5 * (a + b)
        ic = yield from evaluate(c)
        if satisfies_wolfe(ic):
            return True, ic, ic
        i_a, i_b, found = yield from update(ia, ib, ic)
        if found:
            return True, i_b, i_b
        if i_b == ic:  # b was updated: also update a
            c = secant(ib, i_b)
        elif i_a == ic:
            c = secant(ia, i_a)
        if (i_a == ic or i_b == ic) and alphas[i_a] < c < alphas[i_b]:
            ic = yield from evaluate(c)
            if satisfies_wolfe(ic):
                return True, ic, ic
            i_a, i_b, found = yield from update(i_a, i_b, ic)
            if found:
                return True, i_b, i_b
        return False, i_a, i_b

    try:
        # ---- first trial: shrink while the value or slope is not finite ----
        c = min(t_init, t_max)
        ic = yield from evaluate(c)
        for _ in range(math.ceil(-math.log2(dtype_eps))):
            if finite(ic):
                break
            c *= psi3
            ic = yield from evaluate(c)
        if not finite(ic):
            raise _SearchEnded
        if satisfies_wolfe(ic):
            return result(ic)

        # ---- bracketing (HZ, stages B0-B3) ----
        ia, ib = 0, ic
        alpha_max = t_max
        while True:
            if slopes[ic] >= 0.0:  # past the minimum: b found, look back for a
                ib = ic
                ia = next((i for i in range(ib - 1, -1, -1) if finite(i) and values[i] <= phi_lim), 0)
                break
            if values[ic] > phi_lim:  # downhill slope but higher value: crested over a peak
                ia, ib, found = yield from bisect(0, ic)
                if found:
                    return result(ib)
                break
            # Still going downhill: expand. c_old is a viable step if bracketing fails.
            c_old, i_old = alphas[ic], ic
            if math.nextafter(c_old, math.inf) >= alpha_max:
                return result(i_old)
            c = min(c_old * rho, alpha_max)
            ic = yield from evaluate(c)
            for _ in range(math.ceil(-math.log2(dtype_eps))):
                if finite(ic) or c <= math.nextafter(c_old, math.inf):
                    break
                alpha_max = c  # steps from c on are assumed to be infeasible
                c = 0.5 * (c_old + c)
                ic = yield from evaluate(c)
            if not finite(ic):
                return result(i_old)
            if satisfies_wolfe(ic):
                return result(ic)

        # ---- secant steps and bisection inside the bracket (HZ, stages L1-L3) ----
        while True:
            a, b = alphas[ia], alphas[ib]
            if (yield from collapsed(a, b)):
                return result(ia)
            found, i_a, i_b = yield from secant2(ia, ib)
            if found:
                return result(i_a)
            width = alphas[i_b] - alphas[i_a]
            if width < gamma * (b - a):
                ia, ib = i_a, i_b
            else:  # the secant steps converge too slowly: bisect
                mid = 0.5 * (alphas[i_a] + alphas[i_b])
                im = yield from evaluate(mid)
                if satisfies_wolfe(im):
                    return result(im)
                ia, ib, found = yield from update(i_a, i_b, im)
                if found:
                    return result(ib)
    except _SearchEnded:
        pass
    # Budget spent, or no finite point: the best acceptable point, if any.
    best = min((i for i in range(1, len(alphas)) if acceptable(i)), key=lambda i: values[i], default=None)
    return result(best if best is not None else min(1, len(alphas) - 1))


def hager_zhang_steps(
    x: torch.Tensor,
    f_val: float,
    g: torch.Tensor,
    aux,
    d: torch.Tensor,
    t_init: float,
    t_max: float,
    gtd: float,
    used_memory: bool,
    manifold,
    c1: float,
    c2: float,
    epsilon: float,
    max_ls: int,
    retract,
) -> Generator[torch.Tensor, tuple[torch.Tensor, Any, torch.Tensor], tuple]:
    """Hager-Zhang line search: bracketing, secant steps and bisection with approximate Wolfe conditions.

    A generator of plain steps, as :func:`wolfe_steps`: it yields each trial point and receives ``(f, aux, g)`` there.
    A test drives it with a function; a solver relays it inside its requests. The rules are those of
    :func:`hager_zhang_lengths`, which works on numbers: this generator answers its questions for one problem.

    Implements Algorithm 851 (CG_DESCENT) of Hager and Zhang (2006), in the form of
    ``LineSearches.jl::HagerZhang`` (MIT licence, itself from Optim.jl): bracket (stages B0-B3),
    then secant steps (S1-S4) with the bracket update (U0-U3) and bisection. A trial point is
    accepted when it satisfies the Wolfe conditions with ``delta = c1`` and ``sigma = c2``, or the
    approximate Wolfe conditions ``(2 c1 - 1) g.d <= g_t.d <= c2 g.d`` with ``f_t <= f + epsilon |f|``,
    which stay meaningful where the loss differences are lost in rounding noise. Every trial
    needs the gradient, so every evaluation is a value-and-gradient one.

    As in the references, a point that satisfies the approximate conditions may be higher than
    the starting value, by at most ``epsilon |f|``; ``epsilon=0`` makes the search monotone.

    If the gradient is inconsistent with the values, so that a bracket end that must descend does
    not, the search ends like a spent budget: it returns its best acceptable point, or fails.

    Difference from the Julia code: the budget is a number of evaluations (``max_ls`` after the
    first), enforced exactly, and a step that underflows to 0 is never tried: it ends the search like a
    spent budget. When the budget is spent, or no finite point is found, the best
    evaluated point whose loss is at most ``f + epsilon |f|`` and which satisfies Armijo (or the
    Wolfe conditions) is returned, else ``search_ok=False``. A non-finite value or slope shrinks
    the step (first trial) or bisects towards the last good step (expansion).

    Args:
        x (Tensor): current flat iterate.
        f_val (float): objective value at ``x``.
        g (Tensor): gradient at ``x`` (flat, tangent coordinates).
        aux: auxiliary output at ``x`` (returned if the search ends back at ``x``).
        d (Tensor): search direction (flat, tangent coordinates).
        t_init (float): initial step length.
        t_max (float): largest step length (``max_step`` over the largest entry of ``d``).
        gtd (float): directional derivative ``g . d`` at ``x`` (must be negative).
        used_memory (bool): whether the direction came from L-BFGS memory (vs steepest descent).
        manifold: manifold object or ``None``.
        c1 (float): sufficient-decrease constant ``delta`` (``0 < c1 < min(c2, 1/2)``).
        c2 (float): curvature constant ``sigma`` (``c1 < c2 < 1``).
        epsilon (float): relative tolerance of the approximate Wolfe conditions.
        max_ls (int): number of trial points after the first one.
        retract: ``retract(manifold, x, delta)`` -> ``x_new``.

    Returns:
        tuple: ``(x_new, f_new, aux_new, g_new, t, x_first, first_unmoved, search_ok)``
    """
    rules = hager_zhang_lengths(f_val, gtd, t_init, t_max, c1, c2, epsilon, max_ls, torch.finfo(g.dtype).eps)
    return (yield from _steps_of(rules, x, f_val, g, aux, d, used_memory, manifold, retract))


def curvature_lengths(
    line_search: str,
    f_val: float,
    gtd: float,
    t_init: float,
    t_max: float,
    c1: float,
    c2: float,
    epsilon: float,
    max_ls: int,
    dtype_eps: float,
) -> Generator[tuple, Any, tuple[int, float, bool]]:
    """The rules on numbers of the search that needs a gradient at every trial, by name.

    ``line_search`` is ``"hager_zhang"`` (:func:`hager_zhang_lengths`) or ``"strong_wolfe"`` (:func:`wolfe_lengths`,
    which ignores ``epsilon`` and ``dtype_eps``). The questions and the result are those of both.
    """
    if line_search == "hager_zhang":
        return hager_zhang_lengths(f_val, gtd, t_init, t_max, c1, c2, epsilon, max_ls, dtype_eps)
    return wolfe_lengths(f_val, gtd, t_init, t_max, c1, c2, max_ls)


def curvature_steps(
    line_search: str,
    args: tuple,
    hz_epsilon: float,
    max_ls: int,
    retract,
) -> Generator[torch.Tensor, tuple[torch.Tensor, Any, torch.Tensor], tuple]:
    """The steps of the search that needs a gradient at every trial: :func:`hager_zhang_steps` or :func:`wolfe_steps`.

    ``line_search`` is ``"hager_zhang"`` or ``"strong_wolfe"``, and ``args`` the arguments that both take first,
    ``(x, f_val, g, aux, d, t_init, t_max, gtd, used_memory, manifold, c1, c2)``; ``hz_epsilon`` is ignored by strong
    Wolfe. A solver relays the steps inside its requests (:func:`piazzi._requests.relay`), and a test drives them with a
    function (:func:`piazzi._requests.drive`).
    """
    if line_search == "hager_zhang":
        return hager_zhang_steps(*args, epsilon=hz_epsilon, max_ls=max_ls, retract=retract)
    return wolfe_steps(*args, max_ls=max_ls, retract=retract)
