"""Structured logging of solver runs, through the standard :mod:`logging` module.

The loggers are named ``piazzi.<solver>`` (``piazzi.lm``, ``piazzi.gn``, ``piazzi.dogleg``, ``piazzi.trf``,
``piazzi.lbfgs``, ``piazzi.bfgs``, ``piazzi.hzcg``) and ``piazzi.batched``, all children of ``piazzi``, which has a
:class:`logging.NullHandler` and so prints nothing until the application configures it.

A record that is not enabled costs nothing: the solvers test :meth:`logging.Logger.isEnabledFor` before they build
the fields of a record, and no field is read from a device. The loss, which lives on the device, goes into a record as
a :class:`LazyScalar`, which reads it only when a handler formats the record (``%s``) or a formatter converts it
(``float(record.fun)``). The other fields are Python numbers the run already holds.
"""

from __future__ import annotations

import contextlib
import contextvars
import logging
from collections.abc import Iterator
from typing import Any

import torch

__all__ = [
    "BATCHED",
    "LazyScalar",
    "current_problem",
    "log_batch_path",
    "log_batch_result",
    "quiet",
    "resumed",
    "run_logger",
    "silence",
]

logging.getLogger("piazzi").addHandler(logging.NullHandler())

BATCHED = logging.getLogger("piazzi.batched")  # the batched runs as a whole, and the problems that the phases end

# Where a run is being made, for the records of its solver (the solver does not know). All three are set by the batched
# driver around the steps of a problem's generator, and are false or ``None`` for a single run.
current_problem: contextvars.ContextVar[int | None] = contextvars.ContextVar("piazzi_problem", default=None)
resumed: contextvars.ContextVar[bool] = contextvars.ContextVar("piazzi_resumed", default=False)  # handed off to it
quiet: contextvars.ContextVar[bool] = contextvars.ContextVar("piazzi_quiet", default=False)  # not a run: no records


@contextlib.contextmanager
def silence() -> Iterator[None]:
    """Log nothing about the generators started inside: a batched run starts one only to check the options."""
    token = quiet.set(True)
    try:
        yield
    finally:
        quiet.reset(token)


def run_logger(solver: str) -> logging.Logger:
    """The logger of ``solver``'s runs: ``piazzi.<solver>``."""
    return logging.getLogger(f"piazzi.{solver}")


class LazyScalar:
    """A scalar tensor that is read from its device only when it is formatted or converted.

    It is the value of a log field that no handler may ever read: ``str``, ``float`` and ``int`` read it (a host
    synchronisation on a GPU), constructing it does not. It formats as a float (``.6e``), or with ``integer=True``
    as an integer (a count).
    """

    __slots__ = ("integer", "tensor")

    def __init__(self, tensor: torch.Tensor, integer: bool = False):
        self.tensor, self.integer = tensor, integer

    def __float__(self) -> float:
        return float(self.tensor.item())

    def __int__(self) -> int:
        return int(self.tensor.item())

    def __format__(self, spec: str) -> str:
        return format(int(self), spec or "d") if self.integer else format(float(self), spec or ".6e")

    def __str__(self) -> str:
        return format(self, "")

    __repr__ = __str__


def log_batch_path(method: str, batch: int, in_phases: bool, reason: str | None) -> None:
    """``INFO`` record of how a batched run goes: in vectorised phases, or one generator per problem and why."""
    if not BATCHED.isEnabledFor(logging.INFO):
        return
    path = "vectorised phases" if in_phases else "one generator per problem"
    why = "" if in_phases or reason is None else f" (the phases do not cover it: {reason})"
    BATCHED.info(
        "%s: %d problems in %s%s",
        method,
        batch,
        path,
        why,
        extra={"solver": method, "batch_size": batch, "vectorised": in_phases, "reason": reason},
    )


def log_batch_result(method: str, converged: torch.Tensor) -> None:
    """``INFO`` record of how many problems of a batched run converged, read from the device only when formatted."""
    if not BATCHED.isEnabledFor(logging.INFO):
        return
    count = LazyScalar(converged.sum(), integer=True)
    BATCHED.info(
        "%s: %s of %d problems converged",
        method,
        count,
        converged.numel(),
        extra={"solver": method, "n_converged": count, "batch_size": converged.numel()},
    )


def fields(extra: dict[str, Any]) -> dict[str, Any]:
    """``extra`` for a record, with the ``problem`` of a batched run if there is one."""
    problem = current_problem.get()
    return extra if problem is None else {**extra, "problem": problem}
