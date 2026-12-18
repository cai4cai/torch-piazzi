"""A ready-made progress printer for the solvers' ``callback``."""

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
    ``verbose=True`` (or ``verbose=k``), which runs this printer before its ``callback``; call
    ``print_progress`` yourself to print to another ``file``.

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
    if not (isinstance(every, int) and every >= 1):
        raise ValueError(f"every must be a positive integer, got {every!r}")

    return _Printer(every, file)


class _Printer:
    """The callback that :func:`print_progress` returns: it prints, and ``new_run()`` starts a batched run."""

    def __init__(self, every: int, file: TextIO | None):
        self.every, self.file = every, file
        self.seen: set[int] = set()  # the problems of the current batched run that have reported

    def new_run(self) -> None:
        """Start a batched run: its first row gets a header. The batched entry points call it before each run."""
        self.seen.clear()

    def __call__(self, info: IterationInfo) -> None:
        self.row(
            info.iteration,
            float(info.fun),
            float(info.fun_start),
            info.accepted,
            (info.n_fun_grad, info.n_fun, info.n_system),
            info.problem,
        )

    def row(
        self,
        iteration: int,
        fun: float,
        start: float,
        accepted: bool,
        counts: tuple[int, int, int],
        problem: int | None,
    ) -> None:
        """Print an iteration's row (and the header before a run's first): from a callback or from a log record."""
        out = sys.stdout if self.file is None else self.file
        if problem is not None:
            # Without new_run (a printer inside another callback): a problem that reported in this printer already and
            # starts over at iteration 0 is in a new run.
            if iteration == 0 and problem in self.seen:
                self.seen.clear()
            if not self.seen:
                print(f"{'problem':>7}  {_HEADER}", file=out)
            self.seen.add(problem)
        elif iteration == 0:
            print(_HEADER, file=out)
        if iteration % self.every:
            return
        rel = (start - fun) / abs(start) if start != 0 and math.isfinite(start) else math.nan
        step = "accepted" if accepted else "rejected"
        row = f"{iteration:>5}  {fun:>13.6e}  {rel:>12.3e}  {step:>8}  {counts[0]:>10}  {counts[1]:>6}  {counts[2]:>8}"
        print(f"{problem:>7}  {row}" if problem is not None else row, file=out)


class ProgressHandler(logging.Handler):
    """A :class:`logging.Handler` that prints the table of :func:`print_progress` from the log records of a run.

    Every ``DEBUG`` iteration record of a solver (the loggers ``piazzi.lbfgs``, ``piazzi.lm``, ... of
    :doc:`the logging guide <../guide/logging>`) carries the fields of a row (the iteration, the loss, whether the
    step was accepted, the counts), and this handler prints them with the code of :func:`print_progress`, so that
    ``verbose=True``, :func:`print_progress` and the log show one table. Add it to the ``piazzi`` logger and enable
    ``DEBUG`` there; a run in a batch prints the row of its problem as :func:`print_progress` does. It reads no more
    from a device than the printer does (one loss per printed row) and never prints a record of another kind.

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
        if not (isinstance(every, int) and every >= 1):
            raise ValueError(f"every must be a positive integer, got {every!r}")
        self.printer = _Printer(every, file)

    def emit(self, record: logging.LogRecord) -> None:
        row: Any = record
        if hasattr(row, "event") or not hasattr(row, "iteration"):
            return  # an iteration record has no event
        self.printer.row(
            row.iteration,
            float(row.fun),
            float(row.fun_start),
            row.accepted,
            (row.n_fun_grad, row.n_fun, row.n_system),
            getattr(row, "problem", None),
        )


class _Chained:
    """A printer followed by the user's callback, whose return value decides whether to stop."""

    def __init__(self, printer: _Printer, callback: Callback):
        self.printer, self.callback = printer, callback

    def new_run(self) -> None:
        self.printer.new_run()
        start_batched_run(self.callback)  # the user's callback may be a printer too (print_progress with verbose)

    def __call__(self, info: IterationInfo) -> bool | None:
        self.printer(info)
        return self.callback(info)


def start_batched_run(callback: Callback | None) -> None:
    """Tell a printer (``print_progress``, ``verbose``, or a chain of them) that a batched run starts.

    Only piazzi's own printers are told: a user's callback is left alone, whatever methods it has.
    """
    if isinstance(callback, (_Printer, _Chained)):
        callback.new_run()


def with_progress(callback: Callback | None, verbose: bool | int) -> Callback | None:
    """``callback``, preceded by :func:`print_progress` when ``verbose`` asks for it.

    Every solver and wrapper calls this on its ``callback`` and ``verbose`` arguments:
    ``False`` or ``0`` leaves ``callback`` as it is, ``True`` prints every iteration and an
    integer ``k`` every ``k``-th one. The user's callback still runs after the printer, and its
    return value still decides whether to stop the run.
    """
    if isinstance(verbose, bool):
        every = int(verbose)
    elif isinstance(verbose, int) and verbose >= 0:
        every = verbose
    else:
        raise ValueError(f"verbose must be a bool or a non-negative integer, got {verbose!r}")
    if every == 0:
        return callback
    printer = _Printer(every, None)
    if callback is None:
        return printer
    return _Chained(printer, callback)
