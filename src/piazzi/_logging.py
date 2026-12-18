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

import contextvars
import logging
from typing import Any

import torch

__all__ = ["LazyScalar", "current_problem", "log_batch_path", "log_batch_result", "run_logger", "silenced"]

logging.getLogger("piazzi").addHandler(logging.NullHandler())

# The problem whose generator a batched run is advancing, which the records of a single-problem solver run inside it
# carry as ``problem``. Set by the batched driver around each step of a problem; ``None`` outside a batched run.
current_problem: contextvars.ContextVar[int | None] = contextvars.ContextVar("piazzi_problem", default=None)


# Whether the records of a run are suppressed: the checks of a batched run start a generator of a single run only to
# validate the options, and are not a run.
silenced: contextvars.ContextVar[bool] = contextvars.ContextVar("piazzi_silenced", default=False)


def run_logger(solver: str) -> logging.Logger:
    """The logger of ``solver``'s runs: ``piazzi.<solver>``."""
    return logging.getLogger(f"piazzi.{solver}")


class LazyScalar:
    """A scalar tensor that is read from its device only when it is formatted or converted.

    It is the value of a log field that no handler may ever read: ``str`` and ``float`` read it (a host
    synchronisation on a GPU), constructing it does not.
    """

    __slots__ = ("tensor",)

    def __init__(self, tensor: torch.Tensor):
        self.tensor = tensor

    def __float__(self) -> float:
        return float(self.tensor.item())

    def __format__(self, spec: str) -> str:
        return format(float(self), spec or ".6e")

    def __str__(self) -> str:
        return format(self, ".6e")

    __repr__ = __str__


def log_batch_path(method: str, batch: int, in_phases: bool, reason: str | None) -> None:
    """``INFO`` record of how a batched run goes: in vectorised phases, or one generator per problem and why."""
    log = logging.getLogger("piazzi.batched")
    if not log.isEnabledFor(logging.INFO):
        return
    path = "vectorised phases" if in_phases else "one generator per problem"
    why = "" if in_phases or reason is None else f" (the phases do not cover it: {reason})"
    log.info(
        "%s: %d problems in %s%s",
        method,
        batch,
        path,
        why,
        extra={"solver": method, "batch_size": batch, "vectorised": in_phases, "reason": reason},
    )


def log_batch_result(method: str, converged: torch.Tensor) -> None:
    """``INFO`` record of how many problems of a batched run converged, read from the device only when formatted."""
    log = logging.getLogger("piazzi.batched")
    if not log.isEnabledFor(logging.INFO):
        return
    count = LazyScalar(converged.sum())
    log.info(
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
