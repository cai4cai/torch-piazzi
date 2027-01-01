"""The driver of batched runs: one generator of requests per problem, and optionally a solver's vectorised phases.

A batched run (:mod:`piazzi._batched`, :mod:`piazzi._batched_minimize`) drives one generator of requests per problem
(:mod:`piazzi._requests`), whose Python rules cost a fixed amount per problem and iteration, whatever the evaluation
costs. A *phase program* instead advances the problems that are at the same stage of a solver together, in tensor
operations with one entry per problem, with the rules of a single run (the trust-region loop's
:class:`piazzi._trust_region_phases.TrustRegionPhases`, for Levenberg-Marquardt and dog-leg,
:class:`piazzi._gauss_newton.GaussNewtonPhases`, :class:`piazzi._trf.TrustRegionReflectivePhases`,
:class:`piazzi._lbfgs.QuasiNewtonPhases`, for L-BFGS and BFGS, and :class:`piazzi._hzcg.ConjugateGradientPhases`, for
HZCG). A program implements every rule of the runs that it covers, and the problems of any other run are in their
generators.

:class:`BatchDriver` runs either. Each round, it groups the pending requests of the generators or of the program by
kind, and answers each group with one call of the batched function (split into calls of at most ``max_batch``
problems); a call of trials has a second phase, in which the generators that ask for their trial's gradient get it from
one backward through the call's graph (deferred gradients), as do a program's trials that ask for theirs. It records
how each problem ended, and gathers the results.
:class:`Rows` (a subset of the problems) and :class:`Reply` or :class:`ScalarReply` (a call's output for them, of a
least-squares system or of a scalar objective) keep the indexing in one place.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Protocol

import torch
import torch.utils._pytree as pytree

from ._batch import _slice_tree
from ._logging import BATCHED, current_row
from ._requests import GRADIENT, SYSTEM, TRIAL, VALUE, Requests
from ._results import OptimizeResult
from ._tensors import loss_at

__all__ = [
    "Answer",
    "AuxRows",
    "BatchDriver",
    "Deferred",
    "PhaseProgram",
    "Reply",
    "Rows",
    "ScalarReply",
    "rows_of",
]


def rows_of(args: tuple, rows: list[int]) -> tuple:
    """The rows ``rows`` of every tensor in ``args``, in that order."""
    index: dict[torch.device, torch.Tensor] = {}

    def take(leaf: torch.Tensor) -> torch.Tensor:
        if leaf.device not in index:
            index[leaf.device] = torch.tensor(rows, dtype=torch.long, device=leaf.device)
        return leaf.index_select(0, index[leaf.device])

    return pytree.tree_map(take, args)


@dataclass(frozen=True)
class Rows:
    """Some of the problems of a batch: their numbers, on the CPU and on the solve device.

    :meth:`take` and :meth:`put` read and write their rows of a tensor with one row per problem, with the numbers on
    that tensor's device.
    """

    idx: torch.Tensor
    on_solve: torch.Tensor

    @classmethod
    def of(cls, idx: torch.Tensor, solve_device: str | torch.device) -> Rows:
        return cls(idx, idx.to(solve_device))

    def __len__(self) -> int:
        return self.idx.numel()

    def where(self, mask: torch.Tensor) -> Rows:
        """The rows for which ``mask`` (a boolean tensor with one entry per row, on the CPU) holds."""
        return Rows(self.idx[mask], self.on_solve[mask.to(self.on_solve.device)])

    def keep(self, mask: torch.Tensor, *values: torch.Tensor) -> tuple[Any, ...]:
        """The rows for which ``mask`` holds, then the same rows of each of ``values`` (one row per row of these)."""
        return (self.where(mask), *(v[mask] for v in values))

    def _index(self, t: torch.Tensor) -> torch.Tensor:
        return self.idx if t.device == self.idx.device else self.on_solve

    def take(self, t: torch.Tensor) -> torch.Tensor:
        return t[self._index(t)]

    def put(self, t: torch.Tensor, value: Any) -> None:
        t[self._index(t)] = value

    def tolist(self) -> list[int]:
        return self.idx.tolist()


@dataclass
class AuxRows:
    """The auxiliary output of a call for some of its rows: the user's tree of tensors, and the rows' numbers in it.

    :meth:`row` takes a row's own copy. The tree is the user's, who may write into the same tensors at the next call:
    take the rows before it.
    """

    tree: Any
    size: int  # the rows of the call, the leading dimension of every tensor in the tree
    index: torch.Tensor

    def where(self, mask: torch.Tensor) -> AuxRows:
        return AuxRows(self.tree, self.size, self.index[mask])

    def part(self, start: int, stop: int) -> AuxRows:
        return AuxRows(self.tree, self.size, self.index[start:stop])

    def row(self, j: int) -> Any:
        return _slice_tree(self.tree, int(self.index[j]), self.size)


@dataclass
class Reply:
    """The output of a least-squares call for some problems.

    Their losses (on the state device) and, from the system, ``g`` and ``H`` (on the solve side) and ``aux`` (with
    ``has_aux``).
    """

    kind: str
    loss: torch.Tensor
    g: torch.Tensor | None = None
    H: torch.Tensor | None = None
    aux: AuxRows | None = None

    def where(self, mask: torch.Tensor) -> Reply:
        """The replies of the rows for which ``mask`` (on the CPU) holds."""
        if self.g is None or self.H is None:
            return Reply(self.kind, self.loss[mask])
        aux = None if self.aux is None else self.aux.where(mask)
        return Reply(self.kind, self.loss[mask], self.g[mask.to(self.g.device)], self.H[mask.to(self.H.device)], aux)

    def part(self, start: int, stop: int) -> Reply:
        if self.g is None or self.H is None:
            return Reply(self.kind, self.loss[start:stop])
        aux = None if self.aux is None else self.aux.part(start, stop)
        return Reply(self.kind, self.loss[start:stop], self.g[start:stop], self.H[start:stop], aux)

    def row(self, j: int) -> Any:
        """Row ``j`` as a generator's request expects it: ``(loss, g, H)`` from the system, else the loss."""
        if self.kind == SYSTEM:
            assert self.g is not None and self.H is not None  # a system reply has them
            if self.aux is not None:
                return self.loss[j], self.g[j], self.H[j], self.aux.row(j)
            return self.loss[j], self.g[j], self.H[j]
        return self.loss[j]


@dataclass
class ScalarReply:
    """The output of a call of a scalar objective for some problems.

    Their losses (on the state device), their gradients for a :data:`~piazzi._requests.FUN_GRAD` call (``(k, n)``, on
    the state device), the auxiliary output of each (with ``has_aux``, else ``None``), and for a call of
    :data:`~piazzi._requests.TRIAL` requests the object that marks the call, whose rows' gradients come from its graph.
    """

    kind: str
    loss: torch.Tensor
    g: torch.Tensor | None = None
    aux: list[Any] | None = None
    call: object | None = None

    def part(self, start: int, stop: int) -> ScalarReply:
        g = None if self.g is None else self.g[start:stop]
        return ScalarReply(self.kind, self.loss[start:stop], g, None if self.aux is None else self.aux[start:stop])

    def handle(self, j: int) -> tuple[object | None, int]:
        """The handle of row ``j``'s trial, from which :data:`Deferred` takes its gradient."""
        return self.call, j

    def row(self, j: int) -> Any:
        """Row ``j`` as a generator's request expects it: ``(loss, aux, g)``, ``(loss, aux, handle)`` or the loss."""
        if self.kind == VALUE:
            return self.loss[j]
        aux = None if self.aux is None else self.aux[j]
        if self.kind == TRIAL:
            return self.loss[j], aux, self.handle(j)
        assert self.g is not None  # a value-and-gradient reply has them
        return self.loss[j], aux, self.g[j]


Request = tuple[str, Rows, torch.Tensor]  # (kind, the problems, their points, one flat row each)

Deferred = Callable[[list[Any]], torch.Tensor]
"""The gradients of some rows of a call of trials, from one backward through its graph: their handles -> ``(m, n)``."""

Answer = Callable[[str, torch.Tensor, tuple], tuple["Reply | ScalarReply", "Deferred | None"]]
"""How a batched run answers a group of requests of one kind: ``answer(kind, x, args) -> (replies, deferred)``.

``x`` holds the points of the call, of shape ``(k, *shape)`` on the device of ``x0``, and ``args`` the rows of ``args``
for them; ``replies`` is a :class:`Reply` (least squares) or a :class:`ScalarReply` (a scalar objective), whose rows a
phase program takes as they are and a generator one at a time. ``deferred`` is ``None``, or, for a call of
:data:`~piazzi._requests.TRIAL` requests, the function that answers the :data:`~piazzi._requests.GRADIENT` requests
of some of the call's rows with one backward through the call's graph, given the handles that the trials' replies
carried (:meth:`ScalarReply.handle`, sent back as ``Evaluation.pending``): it refuses a handle from another call.
"""


class PhaseProgram(Protocol):
    """A solver's vectorised phases, as :class:`BatchDriver` runs them."""

    def start(self) -> list[Request]:
        """The first evaluations (of every problem at its start)."""
        ...

    def requests(self, live: Rows) -> list[Request]:
        """Advance the problems ``live`` (in the phases, not finished) to their next evaluations, and ask for them."""
        ...

    def receive(self, rows: Rows, reply: Any) -> torch.Tensor | None:
        """Take the reply of an evaluation that ``rows`` asked for.

        For a call of trials, the rows (a boolean mask) that ask for their trial's gradient, else ``None``.
        """
        ...

    def receive_gradients(self, rows: Rows, g: torch.Tensor) -> None:
        """Take the gradients ``g``, of shape ``(len(rows), n)``, of the trials of ``rows`` that asked for them."""
        ...

    def columns(self) -> dict[str, Any]:
        """The fields of each problem's result, stacked."""
        ...


class BatchDriver:
    """Drives the generators of a batch's problems, or a :class:`PhaseProgram` on all of them.

    ``answer`` answers a group of requests (see :data:`Answer`) at points of shape ``(k, *shape)`` on ``device``, with
    the rows of ``args`` of the problems in the call. Without a program, :meth:`adopt` gives each problem its generator.
    """

    def __init__(
        self,
        batch: int,
        answer: Answer,
        *,
        args: tuple,
        shape: torch.Size,
        device: torch.device,
        max_batch: int | None,
        run_id: int,
        solve_device: str | torch.device = "cpu",
    ):
        self.batch, self._answer, self._args, self._shape, self._device = batch, answer, args, shape, device
        self.max_batch, self.solve_device = max_batch, solve_device
        self.run_id = run_id  # the ``run`` field of the batched run's log records
        self.done = torch.zeros(batch, dtype=torch.bool, device="cpu")
        self.converged = torch.zeros(batch, dtype=torch.bool, device="cpu")
        self.n_iter = torch.zeros(batch, dtype=torch.long, device="cpu")
        self.messages: list[str] = [""] * batch
        self.ended: list[int] = []  # the problems that ended since the last round's record
        self.results: dict[int, OptimizeResult] = {}
        self._rows: dict[int, Requests[OptimizeResult]] = {}  # each problem's generator, without a program
        self._pending: dict[int, Any] = {}  # its pending request

    def rows(self, idx: torch.Tensor) -> Rows:
        return Rows.of(idx, self.solve_device)

    def finish(self, rows: Rows, converged: bool, message: str, iterations: torch.Tensor | int) -> None:
        """Record that each problem of ``rows`` ended after ``iterations``, with ``converged`` and ``message``."""
        if not len(rows):
            return
        self.done[rows.idx], self.converged[rows.idx], self.n_iter[rows.idx] = True, converged, iterations
        for i in rows.tolist():
            self.messages[i] = message
        if BATCHED.isEnabledFor(logging.DEBUG):
            self.ended.extend(rows.tolist())
        if BATCHED.isEnabledFor(logging.INFO):
            counts = iterations if isinstance(iterations, int) else iterations.tolist()
            for k, i in enumerate(rows.tolist()):
                n_iter = counts[k] if isinstance(counts, list) else counts
                BATCHED.info(
                    "problem %d: %s after %s iterations: %s",
                    i,
                    "converged" if converged else "stopped",
                    n_iter,
                    message,
                    extra={
                        "event": "problem_ended",
                        "run": self.run_id,
                        "problem": i,
                        "converged": converged,
                        "verdict": message,
                        "n_iter": n_iter,
                    },
                )

    def finish_by_code(
        self, rows: Rows, codes: torch.Tensor, messages: dict[int, str], iterations: torch.Tensor | int
    ) -> None:
        """Record that the problems of ``rows`` whose verdict codes are keys of ``messages`` ended, as converged.

        Each ends with the message of its code (``codes`` has one per row), after its entry of ``iterations`` (or after
        ``iterations`` if it is a number).
        """
        for code, message in messages.items():
            mask = codes == code
            count = iterations if isinstance(iterations, int) else iterations[mask]
            self.finish(rows.where(mask), True, message, count)

    def adopt(self, i: int, gen: Requests[OptimizeResult]) -> None:
        """Run problem ``i`` in its generator ``gen``."""
        self._rows[i] = gen
        self._advance(i, None, first=True)

    def _advance(self, i: int, reply: Any, first: bool = False) -> None:
        """Send ``reply`` to problem ``i``'s generator (or start it), and take its next request or its result.

        Its pending request keeps its place in the order of the problems' requests.
        """
        # The problem's solver takes them for its records when it starts; no other step makes a run of the batch.
        token = current_row.set((self.run_id, i) if first else None)
        try:
            self._pending[i] = next(self._rows[i]) if first else self._rows[i].send(reply)
        except StopIteration as stop:
            self.results[i] = stop.value
            self._pending.pop(i, None)
        finally:
            current_row.reset(token)

    def run(self, program: PhaseProgram | None = None) -> tuple[dict[str, Any] | None, dict[int, OptimizeResult]]:
        """Run every problem to its end: the program's stacked columns (or None), and the generators' results.

        Each round, the groups (by kind) of the requests pending at its start are answered in turn; a request that a
        generator makes during the round waits for the next one.
        """
        everyone = torch.arange(self.batch, device="cpu")
        requests = [] if program is None else program.start()
        rounds = 0
        while requests or self._pending:
            theirs: dict[str, list[int]] = {}
            for i, request in self._pending.items():
                theirs.setdefault(request.kind, []).append(i)
            if GRADIENT in theirs:
                raise RuntimeError("a gradient request must come right after its trial")  # pragma: no cover
            for kind in dict.fromkeys([r[0] for r in requests] + list(theirs)):
                self._call(kind, [r for r in requests if r[0] == kind], theirs.get(kind, []), program)
            requests = [] if program is None else program.requests(self.rows(everyone[~self.done]))
            rounds += 1
            if BATCHED.isEnabledFor(logging.DEBUG):
                # One record per round, for the whole batch, from the host state: the rows that ended in it, not one
                # record (or one read) per row of every iteration.
                active = len(self._pending) if program is None else int((~self.done).sum())
                BATCHED.debug(
                    "round %d: %d problems running, %d ended",
                    rounds,
                    active,
                    len(self.ended),
                    extra={
                        "event": "round",
                        "run": self.run_id,
                        "round": rounds,
                        "active": active,
                        "ended": list(self.ended),
                    },
                )
            self.ended.clear()
        return (None if program is None else program.columns()), self.results

    def _call(self, kind: str, requests: list[Request], theirs: list[int], program: PhaseProgram | None) -> None:
        """One call of ``kind`` per chunk, on the program's problems ``requests`` and the generators ``theirs``."""
        mine = torch.cat([r[1].idx for r in requests]) if requests else torch.zeros(0, dtype=torch.long, device="cpu")
        points = [r[2] for r in requests] + ([torch.stack([self._pending[i].x for i in theirs])] if theirs else [])
        if not points:
            return
        members, everything = mine.tolist() + theirs, torch.cat(points)
        step = len(members) if self.max_batch is None else self.max_batch
        for start in range(0, len(members), step):
            chunk = members[start : start + step]
            x = everything[start : start + len(chunk)].reshape(len(chunk), *self._shape).to(self._device)
            replies, deferred = self._answer(kind, x, rows_of(self._args, chunk))
            replies.loss = loss_at(everything[start : start + len(chunk)], replies.loss)
            n_mine = max(0, min(len(chunk), len(mine) - start))
            ours, wants = None, None
            if n_mine:
                assert program is not None  # only a program's requests are in ``mine``
                ours = self.rows(mine[start : start + n_mine])
                wants = program.receive(ours, replies.part(0, n_mine))
            generators = chunk[n_mine:]
            for j, i in enumerate(generators, start=n_mine):
                self._advance(i, replies.row(j))
            if deferred is None:
                continue
            # One backward through the call's graph for the trials whose gradients are asked for: the program's first.
            assert isinstance(replies, ScalarReply)  # a call of trials is of a scalar objective
            handles = [] if wants is None else [replies.handle(j) for j in wants.nonzero().reshape(-1).tolist()]
            n_ours = len(handles)
            asking = [i for i in generators if i in self._pending and self._pending[i].kind == GRADIENT]
            handles += [self._pending[i].pending for i in asking]
            if handles:
                g = deferred(handles)
                if n_ours:
                    assert program is not None and ours is not None and wants is not None
                    program.receive_gradients(ours.where(wants), g[:n_ours])
                for j, i in enumerate(asking, start=n_ours):
                    self._advance(i, g[j])
            del deferred  # the call's graph goes with it
