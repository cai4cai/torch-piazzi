"""What the vectorised phases of the scalar minimisers share.

:class:`ScalarPhases` is the base of :class:`piazzi._lbfgs.QuasiNewtonPhases` (L-BFGS and BFGS) and
:class:`piazzi._hzcg.ConjugateGradientPhases` (HZCG), each a :class:`piazzi._batch_driver.PhaseProgram`: the state that
every problem has (its point, loss and gradient, its counts and the lowest loss evaluated), the first evaluation and its
stops, the columns of the results, and the trial points; :class:`CurvatureSearches` adds the line searches that run as
generators of rules on numbers (Hager-Zhang and strong Wolfe).
"""

from __future__ import annotations

import math
from collections.abc import Generator
from typing import Any

import torch

from ._line_search import HZ_RESOLVED, curvature_lengths
from ._requests import FUN_GRAD
from ._stopping import within
from ._tensors import dot, lane, per_row

__all__ = ["EVALUATE", "SEARCH", "CurvatureSearches", "PointCache", "ScalarPhases"]


class ScalarPhases:
    """The base of a scalar minimiser's vectorised phases, on a :class:`piazzi._batch_driver.BatchDriver`.

    The state is on the CPU, points and gradients in the dtype of ``x0`` (``x``, one flat point per row), losses and
    decisions in float64 (which holds the losses of any dtype, handed back in their own). A subclass implements
    ``requests``, ``receive`` and ``receive_gradients``, and takes the first evaluation with :meth:`_first_evaluation`.
    """

    @staticmethod
    def refuses(settings: dict[str, Any]) -> str | None:
        """Why the phases do not cover a run with these ``settings``, or None if they do (the default: all of them)."""
        return None

    def __init__(self, driver, x: torch.Tensor, *, manifold):
        self.driver, self.manifold = driver, manifold
        batch, dtype = x.shape[0], x.dtype
        self.n = x.shape[1] if manifold is None else manifold.tangent_size(x[0])
        self.eps = torch.finfo(dtype).eps
        self.everyone = driver.rows(torch.arange(batch))
        self.loss_dtype = torch.float64  # the dtype of the losses, set by the first reply
        self.x, self.f = x, torch.zeros(batch, dtype=torch.float64)
        # The stage of each problem in the program, which a subclass numbers: 0 is waiting for its first evaluation.
        self.stage = torch.zeros(batch, dtype=torch.long)
        self.g = torch.zeros(batch, self.n, dtype=dtype)
        self.n_fun_grad, self.n_fun = torch.zeros(batch, dtype=torch.long), torch.zeros(batch, dtype=torch.long)
        self.best_val = torch.full((batch,), math.inf, dtype=torch.float64)
        self.best_loss = torch.full((batch,), math.nan, dtype=torch.float64)
        self.best_x = x.clone()

    def start(self):
        return [(FUN_GRAD, self.everyone, self.x)]

    def columns(self) -> dict[str, Any]:
        none = ~torch.isfinite(self.best_val)
        batch = self.x.shape[0]
        return {
            "x": self.x.clone(),
            "fun": self.f.to(self.loss_dtype),
            "aux": [None] * batch,
            "n_iter": self.driver.n_iter,
            "n_fun_grad": self.n_fun_grad,
            "n_fun": self.n_fun,
            "n_system": torch.zeros(batch, dtype=torch.long),
            "converged": self.driver.converged,
            "message": self.driver.messages,
            "n_linear_iter": torch.zeros(batch, dtype=torch.long),
            "recorded_best_x": self.best_x.masked_fill(none[:, None], math.nan),
            "recorded_best_fun": self.best_loss.masked_fill(none, math.nan).to(self.loss_dtype),
        }

    def _first_evaluation(self, rows, reply) -> tuple[Any, torch.Tensor, torch.Tensor]:
        """The value and gradient at ``x0``, kept and counted, and the stops there.

        The run ends at ``x0`` on a non-finite loss, or with no free parameters. Returns the rows that go on, with their
        losses (in float64) and gradients.
        """
        self.loss_dtype = reply.loss.dtype
        f, g = lane(reply.loss), reply.g
        rows.put(self.f, f)
        rows.put(self.g, g)
        self._record(rows, rows.take(self.x), f)
        self.n_fun_grad[rows.idx] += 1
        bad = ~torch.isfinite(f)
        self.driver.finish(rows.where(bad), False, "objective is not finite at x0", 0)
        going = ~bad
        if self.n == 0:
            self.driver.finish(rows.where(going), True, "no free parameters", 0)
            going = torch.zeros_like(going)
        return rows.keep(going, f, g)

    def _record(self, rows, points: torch.Tensor, losses: torch.Tensor) -> None:
        """Note evaluations: the lowest finite loss of each problem and its point, the earliest on ties."""
        lower = torch.isfinite(losses) & (losses < rows.take(self.best_val))
        if bool(lower.any()):
            better = rows.where(lower)
            better.put(self.best_val, losses[lower])
            better.put(self.best_loss, losses[lower])
            better.put(self.best_x, points[lower])

    def _trial_point(self, rows, t: torch.Tensor, d: torch.Tensor) -> torch.Tensor:
        """Each row's trial point at the step ``t`` along its ``d``, from its current point (in the box, if it has one).

        Every trial of a line search comes from here; :meth:`_retract` is the plain step.
        """
        return self._retract(rows.take(self.x), t, d)

    def _retract(self, x: torch.Tensor, t: torch.Tensor, d: torch.Tensor) -> torch.Tensor:
        """Each row's point ``x`` moved by ``t d`` (``t`` in float64, one per row): a single run's ``t * d``."""
        step = per_row(t, d) * d
        return x + step if self.manifold is None else self.manifold.plus(x, step).reshape(x.shape)


# The stages of a problem that runs a line search of the curvature kind: its search's rules are being answered, or it
# waits for the evaluation of a trial. They are negative: a program numbers its own stages from 0 (0 is the first
# evaluation), so that they cannot clash.
SEARCH, EVALUATE = -2, -1


class PointCache:
    """The points that the searches of a batch evaluated since each problem's last accepted point, one row each.

    Slot ``k`` of a problem's row holds an evaluated point ``x``, its loss ``f`` (float64) and gradient ``g``; ``n`` is
    the number of slots it uses, and ``points`` lists the slots of its current search's points (point ``k`` at column
    ``k``, 0 being the point the search starts from), ``n_points`` how many it has. A search with reuse looks for a
    trial point among the slots, which may hold those of the failed search that it retries. The slots are shared by
    the batch: grown when a problem needs another, and shrunk again by :meth:`compact` once the problems still running
    need fewer.
    """

    def __init__(self, batch: int, size: int, n: int, n_points: int, dtype: torch.dtype):
        self.x = torch.zeros(batch, 4, size, dtype=dtype)
        self.f = torch.zeros(batch, 4, dtype=torch.float64)
        self.g = torch.zeros(batch, 4, n, dtype=dtype)
        self.n = torch.zeros(batch, dtype=torch.long)
        self.points = torch.zeros(batch, n_points, dtype=torch.long)
        self.n_points = torch.zeros(batch, dtype=torch.long)

    def store(self, rows, x, f, g, *, reset: bool = False) -> torch.Tensor:
        """Keep the evaluations at ``x`` (one point per row), after the others or in place of them; their slots."""
        slot = torch.zeros(len(rows), dtype=torch.long) if reset else rows.take(self.n)
        if len(rows) and int(slot.max()) >= self.x.shape[1]:
            grow = self.x.shape[1]
            self.x = torch.cat([self.x, torch.zeros_like(self.x[:, :grow])], 1)
            self.f = torch.cat([self.f, torch.zeros_like(self.f[:, :grow])], 1)
            self.g = torch.cat([self.g, torch.zeros_like(self.g[:, :grow])], 1)
        self.x[rows.idx, slot] = x
        self.f[rows.idx, slot] = f
        self.g[rows.idx, slot] = g
        rows.put(self.n, slot + 1)
        return slot

    def compact(self, running: torch.Tensor) -> None:
        """Shrink the slots to what the problems ``running`` hold, when that is under half of them.

        A long search of one problem grows the slots of the whole batch; they go once its point is accepted (or its run
        ends), so that the batch does not keep the largest cache any problem ever needed.
        """
        need = max(4, int(self.n[running].max()) if bool(running.any()) else 0)
        if 2 * need <= self.x.shape[1]:
            self.x = self.x[:, :need].clone()
            self.f = self.f[:, :need].clone()
            self.g = self.g[:, :need].clone()

    def find(self, rows, x: torch.Tensor) -> torch.Tensor:
        """The slot of each row's point ``x`` (the first that holds it), or -1."""
        kept = self.x[rows.idx]
        valid = torch.arange(kept.shape[1]) < rows.take(self.n)[:, None]
        equal = (kept == x[:, None]).all(-1) & valid
        return torch.where(equal.any(-1), equal.to(torch.long).argmax(-1), -1)

    def add_point(self, rows, slot: torch.Tensor) -> None:
        """Add the evaluated points in ``slot`` to each row's search."""
        count = rows.take(self.n_points)
        if len(rows) and int(count.max()) >= self.points.shape[1]:
            raise RuntimeError("a search evaluated more points than its budget of trials allows")
        self.points[rows.idx, count] = slot
        rows.put(self.n_points, count + 1)

    def search_point(self, rows, index: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """The point ``index`` of each row's search (0 for its start): ``x``, ``f`` and ``g``."""
        slot = self.points[rows.idx, index]
        return self.x[rows.idx, slot], self.f[rows.idx, slot], self.g[rows.idx, slot]


class CurvatureSearches(ScalarPhases):
    """The base of phases whose problems run the Hager-Zhang or the strong Wolfe search, one generator each.

    Both searches branch too much to run as tensor masks: each problem's search is a generator of
    :func:`piazzi._line_search.curvature_lengths`, the rules of a single run's on numbers, whose questions (the loss
    and slope at a step, whether two steps' points are told apart) this class answers for all problems at once. The
    trials that wait for an evaluation are sent as one call, and every point a search evaluates is kept in a
    :class:`PointCache` that its end picks the accepted point from. With ``reuse`` a trial at a point already in the
    cache is answered from it, as a single run of :func:`piazzi.hzcg` does; without, every trial is evaluated, as in
    :func:`piazzi.lbfgs`.

    A subclass calls :meth:`_init_searches`, starts the searches of the problems at the start of an iteration with
    :meth:`_start_searches` (their point 0 being ``x``, stored with ``cache.store(..., reset=True)``), sends
    ``(FUN_GRAD, rows, rows.take(self.x_trial))`` for the problems at the stage :data:`EVALUATE`, takes the reply of
    :meth:`_evaluated`, and implements :meth:`_searched`, what follows a search that ended.
    """

    def _init_searches(self, settings: dict[str, Any], *, reuse: bool) -> None:
        """Create the state of the searches, with the search and its constants from ``settings``."""
        batch, dtype = self.x.shape[0], self.x.dtype
        self.reuse = reuse
        self.line_search, self.c1, self.c2 = settings["line_search"], settings["c1"], settings["c2"]
        self.hz_epsilon, self.max_ls = settings["hz_epsilon"], settings["max_backtracks"]
        # The direction of the search and the trial waiting for its evaluation.
        self.d = torch.zeros(batch, self.n, dtype=dtype)
        self.x_trial = self.x.clone()
        self.cache = PointCache(batch, self.x.shape[1], self.n, self.max_ls + 2, dtype)
        self.rules: dict[int, Generator[tuple, Any, tuple[int, float, bool]]] = {}

    def _searched(self, rows, index, t, ok, x_new, f_new, g_new) -> None:  # pragma: no cover - a subclass's
        """What follows the searches of ``rows`` that ended.

        Each ended at the point of index ``index`` (0 for ``x``), with the step ``t`` (float64), acceptable or not
        (``ok``); ``x_new``, ``f_new`` (float64) and ``g_new`` are that point's.
        """
        raise NotImplementedError

    def _start_searches(self, rows, f, slope, length, cap) -> None:
        """Start the search of each problem of ``rows`` from its current point (cached), and run it to its first wait.

        ``f``, ``slope``, ``length`` and ``cap`` are its loss and slope at ``x``, first step and largest step (float64).
        """
        rows.put(self.cache.n_points, 1)  # the search's point 0 is x
        rows.put(self.stage, SEARCH)
        values = (v.tolist() for v in (f, slope, length, cap))
        for i, (f_i, slope_i, length_i, cap_i) in zip(rows.tolist(), zip(*values, strict=True), strict=True):
            self.rules[i] = curvature_lengths(
                self.line_search,
                f_i,
                slope_i,
                length_i,
                cap_i,
                self.c1,
                self.c2,
                self.hz_epsilon,
                self.max_ls,
                self.eps,
            )
        self._drive(dict.fromkeys(rows.tolist()))

    def _evaluated(self, rows, reply) -> None:
        """The value and gradient at the trials of some searches: kept for reuse, then sent to the searches' rules."""
        f, g = lane(reply.loss), reply.g
        x_t = rows.take(self.x_trial)
        self._record(rows, x_t, f)
        self.n_fun_grad[rows.idx] += 1
        self.cache.add_point(rows, self.cache.store(rows, x_t, f, g))
        slope = lane(dot(g, rows.take(self.d)))
        rows.put(self.stage, SEARCH)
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
                d = rows.take(self.d)
                x_a, x_b = self._trial_point(rows, a, d), self._trial_point(rows, b, d)
                same = within(self.manifold, x_a, x_b, self.eps, batch=True)
                answers.update(zip(rows.tolist(), same.tolist(), strict=True))
            if trials:
                rows = self.driver.rows(torch.tensor([i for i, _ in trials]))
                t = torch.tensor([t for _, t in trials], dtype=torch.float64)
                d = rows.take(self.d)
                x_t = self._trial_point(rows, t, d)
                slot = self.cache.find(rows, x_t) if self.reuse else torch.full((len(rows),), -1)
                hit = slot >= 0
                if bool(hit.any()):  # evaluated already in this search or the one it retries: reused
                    again = rows.where(hit)
                    self.cache.add_point(again, slot[hit])
                    f = self.cache.f[again.idx, slot[hit]]
                    slope = lane(dot(self.cache.g[again.idx, slot[hit]], d[hit]))
                    answers.update(zip(again.tolist(), zip(f.tolist(), slope.tolist(), strict=True), strict=True))
                waiting = rows.where(~hit)
                waiting.put(self.x_trial, x_t[~hit])
                waiting.put(self.stage, EVALUATE)
        if ended:
            self._finish_searches(ended)

    def _finish_searches(self, ended: dict[int, tuple[int, float, bool]]) -> None:
        """Searches that have ended: their accepted points, picked from the cache, handed to :meth:`_searched`."""
        rows = self.driver.rows(torch.tensor(list(ended)))
        index = torch.tensor([i for i, _, _ in ended.values()])
        t = torch.tensor([t for _, t, _ in ended.values()], dtype=torch.float64)
        ok = torch.tensor([ok for _, _, ok in ended.values()])
        self._searched(rows, index, t, ok, *self.cache.search_point(rows, index))
