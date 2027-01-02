"""Structured logging of solver runs, through the standard :mod:`logging` module.

The loggers are named ``piazzi.<solver>`` (``piazzi.lm``, ``piazzi.gn``, ``piazzi.dogleg``, ``piazzi.trf``,
``piazzi.lbfgs``, ``piazzi.bfgs``, ``piazzi.hzcg``), ``piazzi.batched`` and ``piazzi.<backend>`` for the wrappers of
third-party solvers (:func:`logged_backend`), all children of ``piazzi``, which has a
:class:`logging.NullHandler` and so prints nothing until the application configures it.

A record that is not enabled costs nothing: the solvers test :meth:`logging.Logger.isEnabledFor` before they build
the fields of a record, and no field is read from a device. The loss, which lives on the device, goes into a record as
a :class:`LazyScalar`, which reads it only when a handler formats the record (``%s``) or a formatter converts it
(``float(record.fun)``). The other fields are Python numbers the run already holds.

Every record of a run carries its number, ``run`` (:func:`new_run`), which tells apart the runs of one solver that share
its logger: a field, not a logger per run, since :mod:`logging` keeps every named logger for the life of the process.
"""

from __future__ import annotations

import contextlib
import contextvars
import functools
import inspect
import itertools
import logging
from collections.abc import Callable, Iterator
from typing import TYPE_CHECKING, Any

import torch

if TYPE_CHECKING:  # _progress imports _results, which imports this module
    from ._progress import ProgressHandler

__all__ = [
    "BATCHED",
    "LazyScalar",
    "RunLog",
    "current_row",
    "iteration_record",
    "log_batch_path",
    "log_batch_result",
    "logged_backend",
    "new_run",
    "print_iteration",
    "quiet",
    "run_logger",
    "silence",
]

logging.getLogger("piazzi").addHandler(logging.NullHandler())

BATCHED = logging.getLogger("piazzi.batched")  # the batched runs as a whole, and the problems that the phases end

# Where a run is being made, for the records of its solver (the solver does not know). All three are set by the batched
# driver around the start of a problem's generator, and are false or ``None`` for a single run. ``current_row`` is the
# batched run's number and the problem's row: the problem's own RunLog takes it, so that a solver that the user's code
# (a callback, a linear solver) runs inside the generator is a run of its own.
current_row: contextvars.ContextVar[tuple[int, int] | None] = contextvars.ContextVar("piazzi_row", default=None)
quiet: contextvars.ContextVar[bool] = contextvars.ContextVar("piazzi_quiet", default=False)  # not a run: no records

_runs = itertools.count(1)


def new_run() -> int:
    """The number of a new run, the ``run`` field of its records: unique in the process, and increasing."""
    return next(_runs)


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


def iteration_record(
    base: dict[str, Any], iteration: int, f: Any, f_start: Any, accepted: bool, counts: dict[str, int]
) -> tuple[str, tuple[Any, ...], dict[str, Any]]:
    """The text, arguments and fields of an iteration's record, in a run whose records all carry ``base``.

    The two losses (tensors) are private copies, read when formatted.
    """
    fun, fun_start = LazyScalar(f.detach().clone()), LazyScalar(f_start.detach().clone())
    args = (base["solver"], iteration, fun, "accepted" if accepted else "rejected")
    fields = {"iteration": iteration, "accepted": accepted, "fun": fun, "fun_start": fun_start, **counts}
    return "%s: iteration %d, fun=%s, %s", args, {**base, **fields}


def print_iteration(progress: ProgressHandler, text: str, args: tuple[Any, ...], fields: dict[str, Any]) -> None:
    """Give an iteration's record (:func:`iteration_record`) to the run's own handler (``verbose``)."""
    record = {"name": run_logger(fields["solver"]).name, "levelno": logging.DEBUG, "levelname": "DEBUG"}
    progress.handle(logging.makeLogRecord({**record, "msg": text, "args": args, **fields}))


class RunLog:
    """The records of one run, to ``piazzi.<solver>``: the start, the iterations, the decisions and the end.

    A native solver's :class:`~piazzi._results.RunReport` and a wrapper of a third-party solver
    (:func:`logged_backend`) write the same records through it, so that every run has one shape: ``solver``, ``run``
    and ``problem`` (in a batched run, whose problems share its ``run``) in every record, ``event`` in all but the
    iterations. ``extra`` are fields for every record (a wrapper's ``method``).

    ``progress`` is the run's own handler (``verbose``, see :func:`piazzi._progress.progress_handler`). It gets the
    iteration records directly, not through the logger, so that ``verbose`` changes no level or handler that other runs
    or the application share, and prints whatever they are.

    Every field and argument is a Python number or a :class:`LazyScalar`: a record never reads a tensor. A caller that
    must build something first (the copies of the losses) tests :meth:`enabled` before it does.
    """

    def __init__(self, solver: str, progress: ProgressHandler | None = None, **extra: Any):
        self.solver, self.progress = solver, progress
        self.logger = run_logger(solver)
        row = current_row.get()
        self.base = {"solver": solver, **extra}
        if row is None:
            self.base["run"] = new_run()
        else:
            self.base["run"], self.base["problem"] = row
            current_row.set(None)  # taken: the driver resets it after the step

    def enabled(self, level: int) -> bool:
        """Whether a record of ``level`` would be handled."""
        return self.logger.isEnabledFor(level)

    def emit(self, level: int, text: str, *args: Any, **extra: Any) -> None:
        """Log ``text % args`` with ``extra`` and the run's own fields; nothing if not enabled."""
        if self.logger.isEnabledFor(level):
            self.logger.log(level, "%s: " + text, self.solver, *args, extra={**self.base, **extra})

    def event(self, name: str, text: str, *args: Any, level: int = logging.DEBUG, **extra: Any) -> None:
        """Log a decision of the run: ``name`` is the ``event`` field."""
        self.emit(level, text, *args, event=name, **extra)

    def start(self, size: int) -> None:
        """The first record of a run of ``size`` variables."""
        if quiet.get():
            return
        self.event("start", "start, %d variables", size, level=logging.INFO)

    def iteration(self, iteration: int, f: Any, f_start: Any, accepted: bool, counts: dict[str, int]) -> None:
        """The record of an iteration, with the two losses (tensors) as private copies that are read when formatted.

        It goes to the logger if ``DEBUG`` is enabled, and to the run's own handler (``verbose``) if it has one.
        """
        if self.progress is None and not self.enabled(logging.DEBUG):
            return
        text, args, fields = iteration_record(self.base, iteration, f, f_start, accepted, counts)
        if self.enabled(logging.DEBUG):
            self.logger.log(logging.DEBUG, text, *args, extra=fields)
        if self.progress is not None:
            print_iteration(self.progress, text, args, fields)

    def end(self, f: Any, n_iter: int, converged: bool, message: str, counts: dict[str, int]) -> None:
        """The last record of a run: the verdict (``message``), the iterations, the final loss and the counts."""
        if self.enabled(logging.INFO):
            self.event(
                "end",
                "%s after %d iterations (n_fun_grad=%d, n_fun=%d, n_system=%d): %s",
                "converged" if converged else "stopped",
                n_iter,
                counts["n_fun_grad"],
                counts["n_fun"],
                counts["n_system"],
                message,
                level=logging.INFO,
                converged=converged,
                verdict=message,
                n_iter=n_iter,
                fun=LazyScalar(f.detach().clone()),
                **counts,
            )


# The wrappers whose limits the log has said (backend, whether it reports iterations), once per process.
_warned: set[tuple[str, bool]] = set()


def logged_backend(backend: str, *, iterations: Callable[[], bool] = lambda: True) -> Callable:
    """Decorate the entry point of a third-party solver's wrapper so that its runs are logged to ``piazzi.<backend>``.

    The wrapper logs the start, the iterations that the solver reports to its ``callback`` (a ``callback`` of its own
    is added for the log, which only reads the :class:`~piazzi.IterationInfo` it gets) and the end, or an ``ERROR``
    record (``event="error"``) if the solver raises. The third-party
    solver evaluates and decides where piazzi cannot see, so its evaluations and decision points are not logged, and the
    start record says so in a ``WARNING``, once per process and backend. ``iterations()`` says whether the installed
    solver reports iterations at all. The table of the wrapper's ``verbose``, if it has that parameter, is printed here
    from the same records, so the wrapper itself ignores ``verbose``. With the logger disabled and no ``verbose`` the
    wrapper runs as if undecorated.
    """

    def decorate(wrapper: Callable) -> Callable:
        signature = inspect.signature(wrapper)

        @functools.wraps(wrapper)
        def logged(*args: Any, **kwargs: Any) -> Any:
            from ._progress import progress_handler  # here, not at the top: see TYPE_CHECKING

            # Keyword-only in every wrapper that has it; in the others, it is an option of the third-party solver.
            progress = progress_handler(kwargs.get("verbose", False) if "verbose" in signature.parameters else False)
            if progress is None and not run_logger(backend).isEnabledFor(logging.WARNING):  # no level of any record
                return wrapper(*args, **kwargs)
            try:
                bound = signature.bind(*args, **kwargs)
            except TypeError:
                return wrapper(*args, **kwargs)  # the wrapper reports the bad call itself
            arguments = bound.arguments
            method = arguments.get("method") or arguments.get("optimizer")
            label = getattr(method, "__name__", method)
            log = RunLog(backend, progress, method=None if label is None else str(label))
            x0 = arguments.get("x0")
            log.start(x0.numel() if isinstance(x0, torch.Tensor) else 0)
            reports = iterations() and "callback" in signature.parameters
            # Once per process: a loop of runs would repeat it.
            if log.enabled(logging.WARNING) and (backend, reports) not in _warned:
                _warned.add((backend, reports))
                log.emit(
                    logging.WARNING,
                    "a third-party solver: the log has its start, %s and its end, but not its evaluations or decisions "
                    "(said once per process)",
                    "the iterations it reports" if reports else "no iterations (this solver does not report them)",
                    event="limited",
                )
            # verbose needs the callback even if the solver takes none: the wrapper then says why it cannot print.
            if progress is not None or (reports and log.enabled(logging.DEBUG)):
                user = arguments.get("callback")

                def log_iteration(info: Any) -> Any:
                    log.iteration(
                        info.iteration,
                        info.fun,
                        info.fun_start,
                        info.accepted,
                        {
                            "n_fun_grad": info.n_fun_grad,
                            "n_fun": info.n_fun,
                            "n_system": info.n_system,
                            "n_linear_iter": info.n_linear_iter,
                        },
                    )
                    return None if user is None else user(info)

                arguments["callback"] = log_iteration
            try:
                result = wrapper(*bound.args, **bound.kwargs)
            except Exception as error:
                log.event(
                    "error",
                    "failed with %s: %s",
                    type(error).__name__,
                    error,
                    level=logging.ERROR,
                    error=type(error).__name__,
                    verdict=str(error),
                )
                raise
            log.end(
                result.fun,
                result.n_iter,
                result.converged,
                result.message,
                {
                    "n_fun_grad": result.n_fun_grad,
                    "n_fun": result.n_fun,
                    "n_system": result.n_system,
                    "n_linear_iter": result.n_linear_iter,
                },
            )
            return result

        return logged

    return decorate


def log_batch_path(method: str, batch: int, in_phases: bool, reason: str | None, run: int) -> None:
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
        extra={"solver": method, "run": run, "batch_size": batch, "vectorised": in_phases, "reason": reason},
    )


def log_batch_result(method: str, converged: torch.Tensor, run: int) -> None:
    """``INFO`` record of how many problems of a batched run converged, read from the device only when formatted."""
    if not BATCHED.isEnabledFor(logging.INFO):
        return
    count = LazyScalar(converged.sum(), integer=True)
    BATCHED.info(
        "%s: %s of %d problems converged",
        method,
        count,
        converged.numel(),
        extra={"solver": method, "run": run, "n_converged": count, "batch_size": converged.numel()},
    )
