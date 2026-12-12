"""A ready-made progress printer for the solvers' ``callback``."""

from __future__ import annotations

import math
import sys
from collections.abc import Callable
from typing import TextIO

from ._results import Callback, IterationInfo

__all__ = ["print_progress"]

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
    iterations. The header is printed once per batched run: before the first row, and again when a problem that has
    already printed starts over at iteration 0 (a new run with the same callback). A batch of many problems prints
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

    seen: set[int] = set()  # the problems of the current batched run that have reported

    def callback(info: IterationInfo) -> None:
        out = sys.stdout if file is None else file
        problem = info.problem
        batched = problem is not None
        if problem is not None:
            if info.iteration == 0 and problem in seen:  # a new batched run with the same callback
                seen.clear()
            if not seen:
                print(f"{'problem':>7}  {_HEADER}", file=out)
            seen.add(problem)
        elif info.iteration == 0:
            print(_HEADER, file=out)
        if info.iteration % every:
            return
        fun, start = float(info.fun), float(info.fun_start)
        rel = (start - fun) / abs(start) if start != 0 and math.isfinite(start) else math.nan
        step = "accepted" if info.accepted else "rejected"
        row = (
            f"{info.iteration:>5}  {fun:>13.6e}  {rel:>12.3e}  {step:>8}  "
            f"{info.n_fun_grad:>10}  {info.n_fun:>6}  {info.n_system:>8}"
        )
        print(f"{problem:>7}  {row}" if batched else row, file=out)

    return callback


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
    printer = print_progress(every=every)
    if callback is None:
        return printer
    user_callback = callback

    def chained(info: IterationInfo) -> bool | None:
        printer(info)
        return user_callback(info)

    return chained
