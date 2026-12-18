"""What a run reports: the results, the callback's snapshots and the counts behind them.

- :class:`piazzi.IterationInfo` and :class:`piazzi.OptimizeResult`, which every solver and wrapper returns or passes to
  its callback.
- :class:`EvaluationCounts`: the evaluations of a native solver so far, by kind.
- :class:`RunReport`: the shape of ``x0``, the callback and the counts of one run, with the callback snapshots and the
  result built from the point that the solver passes (it keeps no copy of the solver's state).
"""

from __future__ import annotations

import logging
import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import torch

from ._logging import LazyScalar, fields, quiet, resumed, run_logger
from ._tensors import detach_tree


@dataclass
class IterationInfo:
    """State of a solver run, passed to ``callback`` after every iteration, accepted or not.

    Use the evaluation counts to plot progress against cost rather than iterations, which
    hide the evaluations a line search spends.

    Attributes:
        iteration (int): index of the iteration, from 0.
        x (Tensor): the current iterate, shaped like ``x0``: the new point after an accepted
            step, the unchanged point after a rejected one.
        fun (Tensor): the objective value at ``x`` (a scalar tensor).
        fun_start (Tensor): the objective value at the start of the iteration.
        aux (Any): the auxiliary output at ``x`` with ``has_aux=True``, detached, else
            ``None``.
        accepted (bool): whether the iteration's step was accepted.
        n_fun_grad (int): value-and-gradient evaluations so far, including this
            iteration's.
        n_fun (int): value-only evaluations so far: calls of the objective whose gradient is not
            computed (see :class:`piazzi.OptimizeResult`).
        n_system (int): evaluations of second-order information so far (see
            :class:`piazzi.OptimizeResult`).
        best_fun (Tensor): the lowest finite objective value evaluated so far (a scalar tensor),
            which :class:`piazzi.OptimizeResult` reports if the run stops now, for the
            :class:`torch.optim.Optimizer` methods of :func:`piazzi.minimize`, which are not
            monotone. The non-monotone GLL and Zhang-Hager searches of :func:`piazzi.lbfgs`,
            :func:`piazzi.bfgs` and :func:`piazzi.gauss_newton` report the loss of the point they
            would return, the lowest accepted loss up to rounding noise (``gll_memory=1`` and
            ``zh_eta=0`` recover ordinary Armijo and report ``fun``).
            Other solvers and wrappers report ``fun`` (some SciPy methods can be non-monotone).
        n_linear_iter (int): iterations reported by built-in iterative linear solves so far.
        problem (int or None): in a batched run (:func:`piazzi.least_squares_batched`), the row of ``x0`` of the
            problem this iteration belongs to, whose own iteration and counts the other fields give; ``None`` for a
            single problem.
    """

    iteration: int
    x: torch.Tensor
    fun: torch.Tensor
    fun_start: torch.Tensor
    aux: Any
    accepted: bool
    n_fun_grad: int = 0
    n_fun: int = 0
    n_system: int = 0
    best_fun: torch.Tensor | None = None
    n_linear_iter: int = 0
    problem: int | None = None

    def __post_init__(self):
        if self.best_fun is None:
            self.best_fun = self.fun

    def evaluation_cost(self, *, fun: float = 1.0, fun_grad: float = 2.0, system: float | None = None) -> float:
        """Weighted count of the evaluations so far, in units of one value-only evaluation.

        Returns ``fun * n_fun + fun_grad * n_fun_grad + system * n_system``, so that runs of
        solvers that ask for different kinds of evaluation compare at equal cost, as a curve
        of ``info.fun`` against the cost in a callback or as one number per result. The
        defaults count a value-and-gradient evaluation as two value-only ones (reverse-mode
        autograd adds about one forward pass) and an evaluation of second-order information
        as ``1 + n`` for ``n = x.numel()`` variables: the value and ``n`` derivative products,
        as for a Jacobian built by forward-mode autograd. Measure the weights for an
        expensive objective (rendering, for example) and pass them: ``system=2`` suits
        SciPy's Hessian-vector products, each about one value-and-gradient evaluation.

        Keyword Args:
            fun (float, optional): the cost of a value-only evaluation (``n_fun``). Default: ``1.0``
            fun_grad (float, optional): the cost of a value-and-gradient evaluation
                (``n_fun_grad``). Default: ``2.0``
            system (float, optional): the cost of an evaluation of second-order information
                (``n_system``); ``None`` means ``1 + x.numel()``. Default: ``None``

        Returns:
            float: the weighted count.

        Example::

            >>> info = piazzi.IterationInfo(
            ...     0, torch.zeros(3), torch.tensor(1.0), torch.tensor(2.0), None, True,
            ...     n_fun_grad=10, n_fun=4, n_system=2,
            ... )
            >>> info.evaluation_cost()  # 4 + 2 * 10 + (1 + 3) * 2
            32.0
            >>> info.evaluation_cost(fun=0.5, fun_grad=1.0, system=2.0)  # in value-and-gradient units
            16.0
        """
        return _evaluation_cost(self, fun, fun_grad, system)


@dataclass
class OptimizeResult:
    """Outcome of a solver run, returned by every solver and wrapper.

    Attributes:
        x (Tensor): the solution, with the shape, dtype and device of ``x0``. Non-monotone GLL
            and Zhang-Hager backtracking return the best accepted point (to rounding noise, see
            :func:`piazzi.lbfgs`). The :class:`torch.optim.Optimizer`
            methods of :func:`piazzi.minimize` return the best point evaluated, which may also
            be an earlier iterate. The other native solvers return the last iterate, and the
            SciPy wrappers return SciPy's own result.
        fun (Tensor): the objective value at ``x`` (for least squares, the cost, not the
            residuals).
        aux (Any): the auxiliary output at ``x`` with ``has_aux=True``, detached, else
            ``None``.
        n_iter (int): number of iterations.
        n_fun_grad (int): value-and-gradient evaluations.
        n_fun (int): value-only evaluations: calls of the objective whose gradient is not
            computed, such as the rejected trials of an Armijo line search (which skip the
            backward pass), finite differences, residual-only evaluations of least squares, and
            every call of the derivative-free methods of :func:`piazzi.scipy.minimize`
            (Nelder-Mead, Powell, COBYLA, COBYQA), which run the objective under
            ``torch.no_grad()``.
        n_system (int): evaluations of second-order information: the normal equations of
            Gauss-Newton / Levenberg-Marquardt, or SciPy's Hessian or Hessian-vector
            products. :meth:`evaluation_cost` weighs the three counts into one number.
        converged (bool): whether the run stopped at a minimiser to working precision or an enabled tolerance: on a
            step or decrease below tolerance (``step_tol``, rounding noise, or an
            optimiser's own tolerances), at a zero gradient or one below ``gtol``, or with no free parameters.
        message (str): why the run stopped.
        raw (Any): the backend's own result object for third-party wrappers
            (:mod:`piazzi.scipy`), or the optimiser for :class:`torch.optim.Optimizer`
            methods; ``None`` for the native solvers.
        n_linear_iter (int): iterations reported by built-in CG, iterative Schur and LSMR,
            including work on rejected trials, distance checks and CG breakdowns (counted by
            the operator products made). Direct solves and custom solvers do not add to this count.
        recorded_best_x (Tensor): the point with the lowest finite loss that the run evaluated, shaped like
            ``x0``: a record, which the run neither returns as ``x`` nor checks for convergence. Any
            evaluation counts, a rejected trial or a value-only one included (whose loss comes from
            ``value_fun``, which may differ from ``fun``'s code path by rounding noise), the earliest on
            ties. It can lie below ``fun``: a monotone solver accepts a rise of the loss within
            rounding noise, and rejects a trial whose decrease falls short of its model's prediction.
            The :class:`torch.optim.Optimizer` methods of :func:`piazzi.minimize` give the best point
            they evaluated, which is also ``x``. ``None`` for the third-party wrappers, and if no
            evaluated loss was finite.
        recorded_best_fun (Tensor): the loss at ``recorded_best_x`` (a scalar tensor), or ``None`` with it.
    """

    x: torch.Tensor
    fun: torch.Tensor
    aux: Any
    n_iter: int
    n_fun_grad: int = 0
    n_fun: int = 0
    n_system: int = 0
    converged: bool = False
    message: str = ""
    raw: Any = None
    n_linear_iter: int = 0
    recorded_best_x: torch.Tensor | None = None
    recorded_best_fun: torch.Tensor | None = None

    def evaluation_cost(self, *, fun: float = 1.0, fun_grad: float = 2.0, system: float | None = None) -> float:
        """Weighted count of the run's evaluations, in units of one value-only evaluation.

        The same as :meth:`piazzi.IterationInfo.evaluation_cost`, for the whole run:
        ``fun * n_fun + fun_grad * n_fun_grad + system * n_system``.

        Keyword Args:
            fun (float, optional): the cost of a value-only evaluation (``n_fun``). Default: ``1.0``
            fun_grad (float, optional): the cost of a value-and-gradient evaluation
                (``n_fun_grad``). Default: ``2.0``
            system (float, optional): the cost of an evaluation of second-order information
                (``n_system``); ``None`` means ``1 + x.numel()``. Default: ``None``

        Returns:
            float: the weighted count.
        """
        return _evaluation_cost(self, fun, fun_grad, system)


def _evaluation_cost(counts: Any, fun: float, fun_grad: float, system: float | None, size: int | None = None) -> Any:
    """``fun * n_fun + fun_grad * n_fun_grad + system * n_system`` of ``counts``.

    A float for one run's counts, a tensor for counts per problem. ``system=None`` is ``1 + size``, the entries of one
    point (``x.numel()`` by default).
    """
    if system is None:
        system = 1.0 + (counts.x.numel() if size is None else size)
    cost = fun * counts.n_fun + fun_grad * counts.n_fun_grad + system * counts.n_system
    return cost if isinstance(cost, torch.Tensor) else float(cost)


Callback = Callable[[IterationInfo], "bool | None"]


@dataclass
class EvaluationCounts:
    """The evaluations of a run so far, by kind.

    Attributes:
        n_fun_grad (int): value-and-gradient evaluations.
        n_fun (int): value-only evaluations.
        n_system (int): full evaluations of a system (loss, gradient and curvature).
        n_linear_iter (int): iterations reported by built-in iterative linear solves.
    """

    n_fun_grad: int = 0
    n_fun: int = 0
    n_system: int = 0
    n_linear_iter: int = 0

    def count_linear(self, iterations: int) -> None:
        """Add the iterations of a linear solve (the ``report_iterations`` hook of the linear solvers)."""
        self.n_linear_iter += iterations

    def fields(self) -> dict[str, int]:
        """The counts as the fields of a log record."""
        return {
            "n_fun_grad": self.n_fun_grad,
            "n_fun": self.n_fun,
            "n_system": self.n_system,
            "n_linear_iter": self.n_linear_iter,
        }


class RunReport:
    """The reporting side of a run: the shape of ``x0``, the callback, the counts and the log.

    The solver passes its current point to :meth:`notify` and :meth:`result`, so that there is one copy of its state.
    The callback receives its own copy of every tensor (``x``, ``fun``, ``fun_start``, ``aux`` and ``best_fun``): a
    callback that writes into them cannot change the run.

    The run is also logged, to ``piazzi.<solver>`` (:mod:`piazzi._logging`): ``INFO`` at the start and the end,
    ``DEBUG`` after every iteration. Every record is built only if its level is enabled, from numbers the run holds
    and the loss as a :class:`~piazzi._logging.LazyScalar`, so that a disabled logger costs no evaluation and no read
    from a device, and an enabled one reads only what a handler formats.
    """

    def __init__(self, shape: torch.Size, callback: Callback | None, solver: str = "piazzi"):
        self.shape = shape
        self.callback = callback
        self.solver = solver
        self.log = run_logger(solver)
        self.counts = EvaluationCounts()
        self.recorded_best: tuple[torch.Tensor, torch.Tensor, float] | None = None  # (x, loss, loss as a float)
        if not quiet.get():
            if resumed.get():  # a problem that the vectorised phases hand to this run, which they already started
                self._emit(logging.INFO, "resumed, %d variables", shape.numel(), event="resumed")
            else:
                self._emit(logging.INFO, "start, %d variables", shape.numel(), event="start")

    def _emit(self, level: int, text: str, *args: Any, **extra: Any) -> None:
        """Log ``text % args`` to the run's logger with ``extra`` as fields, and the problem of a batched run.

        Every field and argument must already be a Python number, or a :class:`~piazzi._logging.LazyScalar`: a record
        never reads a tensor. A caller that must build something first (a clone for a lazy field) tests
        :meth:`enabled` before it does.
        """
        if self.log.isEnabledFor(level):
            self.log.log(level, "%s: " + text, self.solver, *args, extra=fields({"solver": self.solver, **extra}))

    def enabled(self, level: int) -> bool:
        """Whether a record of ``level`` would be handled."""
        return self.log.isEnabledFor(level)

    def event(self, name: str, text: str, *args: Any, level: int = logging.DEBUG, **extra: Any) -> None:
        """Log a decision of the run: ``name`` is the ``event`` field, ``text % args`` the message.

        The arguments and ``extra`` must be Python numbers the solver already holds: a decision point never reads a
        tensor for its record. Nothing is built unless ``level`` is enabled.
        """
        self._emit(level, text, *args, event=name, **extra)

    def record(self, x: torch.Tensor, loss: torch.Tensor) -> None:
        """Note an evaluation: the lowest finite loss so far and its point (copied), the earliest on ties."""
        loss = loss.detach()  # a loss whose gradient is still to come (lbfgs) is read without its graph
        value = loss.item()
        counts = self.counts
        self.event(
            "evaluation",
            "evaluation %d, fun=%.6e",
            counts.n_fun_grad + counts.n_fun + counts.n_system,
            value,
            fun=value,
            **counts.fields(),
        )
        if math.isfinite(value) and (self.recorded_best is None or value < self.recorded_best[2]):
            self.recorded_best = x.reshape(self.shape).clone(), loss.clone(), value

    def notify(
        self,
        iteration: int,
        x: torch.Tensor,
        f: torch.Tensor,
        f_start: torch.Tensor,
        aux: Any,
        accepted: bool,
        best_fun: torch.Tensor | None = None,
    ) -> bool:
        """Log the iteration and call the callback; whether the callback asks to stop the run."""
        if self.enabled(logging.DEBUG):
            # The record owns its own copies of the two losses, which it reads only when a handler formats it.
            fun, fun_start = LazyScalar(f.clone()), LazyScalar(f_start.clone())
            self._emit(
                logging.DEBUG,
                "iteration %d, fun=%s, %s",
                iteration,
                fun,
                "accepted" if accepted else "rejected",
                iteration=iteration,
                accepted=accepted,
                fun=fun,
                fun_start=fun_start,
                **self.counts.fields(),
            )
        if self.callback is None:
            return False
        counts = self.counts
        info = IterationInfo(
            iteration,
            x.reshape(self.shape).clone(),
            f.clone(),
            f_start.clone(),
            detach_tree(aux, clone=True),
            accepted,
            n_fun_grad=counts.n_fun_grad,
            n_fun=counts.n_fun,
            n_system=counts.n_system,
            n_linear_iter=counts.n_linear_iter,
            best_fun=None if best_fun is None else best_fun.clone(),
        )
        return bool(self.callback(info))

    def result(
        self, x: torch.Tensor, f: torch.Tensor, aux: Any, n_iter: int, converged: bool, message: str
    ) -> OptimizeResult:
        """The result of a run that ends at ``x``."""
        counts = self.counts
        if self.enabled(logging.INFO):
            self._emit(
                logging.INFO,
                "%s after %d iterations (n_fun_grad=%d, n_fun=%d, n_system=%d): %s",
                "converged" if converged else "stopped",
                n_iter,
                counts.n_fun_grad,
                counts.n_fun,
                counts.n_system,
                message,
                event="end",
                converged=converged,
                verdict=message,
                n_iter=n_iter,
                fun=LazyScalar(f.detach().clone()),
                **counts.fields(),
            )
        return OptimizeResult(
            x=x.reshape(self.shape),
            fun=f,
            aux=aux,
            n_iter=n_iter,
            n_fun_grad=counts.n_fun_grad,
            n_system=counts.n_system,
            n_fun=counts.n_fun,
            converged=converged,
            message=message,
            n_linear_iter=counts.n_linear_iter,
            recorded_best_x=None if self.recorded_best is None else self.recorded_best[0],
            recorded_best_fun=None if self.recorded_best is None else self.recorded_best[1],
        )
