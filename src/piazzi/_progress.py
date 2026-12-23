"""The table of a run's progress: a ready-made ``callback``, and the log handler behind ``verbose``."""

from __future__ import annotations

import logging
import math
import sys
from collections.abc import Callable
from typing import Any, TextIO

from ._results import Callback, IterationInfo

__all__ = ["ProgressHandler", "print_progress"]

_HEADER = (
    f"{'iter':>5}  {'fun':>13}  {'rel_decrease':>12}  {'step':>8}  {'n_fun_grad':>10}  {'n_fun':>6}  {'n_system':>8}"
)


def print_progress(every: int = 1, file: TextIO | None = None) -> Callable[[IterationInfo], None]:
    """Make a ``callback`` that prints a table of the solver's progress, one row per iteration.

    The columns are the iteration, the objective value after it, its relative decrease over
    the iteration, whether the step was accepted or rejected, and the evaluations so far by
    kind (see :class:`piazzi.IterationInfo`), in the spirit of Ceres Solver's per-iteration
    summary. A header is printed before the first iteration of each run, so the same
    callback can be reused. It never stops the run.

    In a batched run (:func:`piazzi.least_squares_batched`), each row is one problem's iteration, with the problem's
    row of ``x0`` (``info.problem``) in a first column, ``problem``, and ``every`` counts each problem's own
    iterations. The header is printed once per batched run, before its first row: the batched entry points tell the
    printer that a run starts (and a printer called from another callback tells a new run by a problem that has
    already printed starting over at iteration 0). A batch of many problems prints
    a row per problem per iteration, so pass ``every`` (``verbose=k``) to thin it. Every solver and wrapper also takes
    ``verbose=True`` (or ``verbose=k``), which prints the same table before calling its ``callback``
    (from the run's log records, see :class:`piazzi.ProgressHandler`); call ``print_progress`` yourself to print
    to another ``file``.

    Args:
        every (int, optional): print every ``every``-th iteration. Default: ``1``
        file (TextIO, optional): where to print. Default: ``None``, which prints to
            :data:`sys.stdout` (looked up at each call).

    Returns:
        Callable: ``callback(info)`` for any solver or wrapper's ``callback`` argument.

    Example::

        >>> t = torch.linspace(0, 1, 20, dtype=torch.float64)
        >>> y = 2 * torch.exp(-3 * t)
        >>> res = piazzi.least_squares(
        ...     lambda p: p[0] * torch.exp(-p[1] * t) - y,
        ...     torch.tensor([1.0, 1.0], dtype=torch.float64),
        ...     callback=piazzi.print_progress(every=2),
        ... )  # doctest: +ELLIPSIS
         iter            fun  rel_decrease      step  n_fun_grad   n_fun  n_system
            0   3.876612e-01     7.208e-01  accepted           0       0         2
            2   4.938297e-10     1.000e+00  accepted           0       0         4...
    """
    return _Printer(_check_every(every), file)


def _check_every(every: int) -> int:
    if not (isinstance(every, int) and every >= 1):
        raise ValueError(f"every must be a positive integer, got {every!r}")
    return every


def _header(problem: int | None) -> str:
    """The table's header, with a first column for the problem in a batched run."""
    return _HEADER if problem is None else f"{'problem':>7}  {_HEADER}"


def _row(
    iteration: int, fun: float, start: float, accepted: bool, counts: tuple[int, int, int], problem: int | None
) -> str:
    """The table's row for an iteration, from a callback's :class:`IterationInfo` or a log record."""
    rel = (start - fun) / abs(start) if start != 0 and math.isfinite(start) else math.nan
    step = "accepted" if accepted else "rejected"
    row = f"{iteration:>5}  {fun:>13.6e}  {rel:>12.3e}  {step:>8}  {counts[0]:>10}  {counts[1]:>6}  {counts[2]:>8}"
    return row if problem is None else f"{problem:>7}  {row}"


class _Printer:
    """The callback that :func:`print_progress` returns: it prints, and ``new_run()`` starts a batched run."""

    def __init__(self, every: int, file: TextIO | None):
        self.every, self.file = every, file
        self.seen: set[int] = set()  # the problems of the current batched run that have reported

    def new_run(self) -> None:
        """Start a batched run: its first row gets a header. The batched entry points call it before each run."""
        self.seen.clear()

    def __call__(self, info: IterationInfo) -> None:
        out = sys.stdout if self.file is None else self.file
        if info.problem is None:
            first = info.iteration == 0
        else:
            # Without new_run (a printer inside another callback): a problem that reported in this printer already and
            # starts over at iteration 0 is in a new run.
            if info.iteration == 0 and info.problem in self.seen:
                self.seen.clear()
            first = not self.seen
            self.seen.add(info.problem)
        if first:
            print(_header(info.problem), file=out)
        if info.iteration % self.every == 0:
            counts = info.n_fun_grad, info.n_fun, info.n_system
            print(
                _row(info.iteration, float(info.fun), float(info.fun_start), info.accepted, counts, info.problem),
                file=out,
            )


class ProgressHandler(logging.Handler):
    """A :class:`logging.Handler` that prints the table of :func:`print_progress` from the log records of a run.

    Every ``DEBUG`` iteration record of a solver (the loggers ``piazzi.lbfgs``, ``piazzi.lm``, ... of
    :doc:`the logging guide <../guide/logging>`) carries the fields of a row (the iteration, the loss, whether the
    step was accepted, the counts), and this handler prints them as :func:`print_progress` does. ``verbose=True`` uses
    it too: the run gives its records to a handler of its own, whatever the level of the loggers. To print the runs of
    code that you do not call yourself, add one to the ``piazzi`` logger and enable ``DEBUG`` there.

    A header is printed before the first row of each run (the ``run`` field of its records), once for a batched run,
    whose rows start with their problem. The handler reads one or two losses from the device per printed row, and
    never prints a record of another kind.

    Args:
        every (int, optional): print every ``every``-th iteration. Default: ``1``
        file (TextIO, optional): where to print. Default: ``None``, which prints to :data:`sys.stdout` (looked up at
            each record).

    Example::

        >>> import logging, io
        >>> out = io.StringIO()
        >>> logger = logging.getLogger("piazzi")
        >>> handler = piazzi.ProgressHandler(file=out)
        >>> logger.addHandler(handler)
        >>> logger.setLevel(logging.DEBUG)
        >>> t = torch.linspace(0, 1, 20, dtype=torch.float64)
        >>> y = 2 * torch.exp(-3 * t)
        >>> res = piazzi.least_squares(
        ...     lambda p: p[0] * torch.exp(-p[1] * t) - y, torch.tensor([1.0, 1.0], dtype=torch.float64)
        ... )
        >>> logger.removeHandler(handler)
        >>> logger.setLevel(logging.NOTSET)
        >>> out.getvalue().splitlines()[0].split()
        ['iter', 'fun', 'rel_decrease', 'step', 'n_fun_grad', 'n_fun', 'n_system']
    """

    def __init__(self, every: int = 1, file: TextIO | None = None):
        super().__init__(logging.DEBUG)
        self.every, self.file = _check_every(every), file
        self.batches: set[tuple[int | None, int]] = set()  # the batched runs (process, run) that have their header

    def emit(self, record: logging.LogRecord) -> None:
        row: Any = record
        if row.name.partition(".")[0] != "piazzi" or hasattr(row, "event") or not hasattr(row, "iteration"):
            return  # another library's record, or not an iteration's (which has no event)
        if row.iteration % self.every:
            return
        out = sys.stdout if self.file is None else self.file
        problem = getattr(row, "problem", None)
        if problem is None:
            first = row.iteration == 0
        else:  # the first row of any of the batch's problems
            first = (row.process, row.run) not in self.batches
            self.batches.add((row.process, row.run))
        if first:
            print(_header(problem), file=out)
        counts = row.n_fun_grad, row.n_fun, row.n_system
        print(_row(row.iteration, float(row.fun), float(row.fun_start), row.accepted, counts, problem), file=out)


def start_batched_run(callback: Callback | None) -> None:
    """Tell :func:`print_progress`, as the ``callback`` of a batched run, that the run starts.

    Only piazzi's own printer is told: a user's callback is left alone, whatever methods it has.
    """
    if isinstance(callback, _Printer):
        callback.new_run()


def with_printer(callback: Callback | None, progress: ProgressHandler) -> Callback:
    """``callback`` preceded by the table of ``progress``, for a method that piazzi does not pass ``verbose``.

    ``callback``'s return value still decides whether to stop the run.
    """
    printer = _Printer(progress.every, progress.file)

    def notify(info: IterationInfo) -> bool | None:
        printer(info)
        return None if callback is None else callback(info)

    return notify


def progress_handler(verbose: bool | int | ProgressHandler) -> ProgressHandler | None:
    """The handler that prints a run's table for its ``verbose`` argument, or None if it asks for none.

    Every solver and wrapper calls this on its ``verbose``: ``False`` or ``0`` prints nothing, ``True`` prints every
    iteration and an integer ``k`` every ``k``-th one. The run gives its iteration records to the handler itself
    (:class:`piazzi._logging.RunLog`), before it calls the user's ``callback``, whatever the level of its logger. A
    :class:`ProgressHandler` is returned as it is: an entry point that has checked ``verbose`` passes its handler on,
    and a batched run gives one to all its problems, for one table.
    """
    if isinstance(verbose, ProgressHandler):
        return verbose
    if isinstance(verbose, bool):
        every = int(verbose)
    elif isinstance(verbose, int) and verbose >= 0:
        every = verbose
    else:
        raise ValueError(f"verbose must be a bool or a non-negative integer, got {verbose!r}")
    return ProgressHandler(every) if every else None
