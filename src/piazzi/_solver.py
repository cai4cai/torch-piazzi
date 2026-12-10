"""Evaluation and reporting shared by the least-squares solvers.

What every solver on normal equations repeats, kept here once with its rules:

- :class:`EvaluationCounts`: the counts that :class:`piazzi.OptimizeResult` and :class:`piazzi.IterationInfo` report.
- :class:`SolverContext`: the shape of ``x0``, the callback and the counts, with the callback snapshots and the results
  built from the point that the solver passes (the context keeps no copy of the solver's state).
- :class:`SystemEvaluator`: full-system and value-only evaluations, with the model prepared for the solve.

The meaning of a step, its acceptance and the evidence of convergence stay with each solver.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import torch

from ._common import Callback, IterationInfo, OptimizeResult
from ._local_quadratic_model import LocalQuadraticModel


@dataclass
class EvaluationCounts:
    """The evaluations of a run so far, by kind.

    Attributes:
        n_system (int): full evaluations of the system (loss, gradient and curvature).
        n_fun (int): value-only evaluations (of ``value_fun``).
        n_linear_iter (int): iterations reported by built-in iterative linear solves.
    """

    n_system: int = 0
    n_fun: int = 0
    n_linear_iter: int = 0

    def count_linear(self, iterations: int) -> None:
        """Add the iterations of a linear solve (the ``report_iterations`` hook of the linear solvers)."""
        self.n_linear_iter += iterations


class SolverContext:
    """The reporting side of a run: the shape of ``x0``, the callback and the counts.

    The solver passes its current point to :meth:`notify` and :meth:`result`, so that there is one copy of its state.
    The callback receives its own copy of ``x`` and ``fun``: a callback that writes into them cannot change the run.
    """

    def __init__(self, shape: torch.Size, callback: Callback | None):
        self.shape = shape
        self.callback = callback
        self.counts = EvaluationCounts()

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
        """Call the callback after an iteration; whether it asks to stop the run."""
        if self.callback is None:
            return False
        counts = self.counts
        info = IterationInfo(
            iteration,
            x.reshape(self.shape).clone(),
            f.clone(),
            f_start,
            aux,
            accepted,
            n_fun=counts.n_fun,
            n_system=counts.n_system,
            n_linear_iter=counts.n_linear_iter,
            best_fun=best_fun,
        )
        return bool(self.callback(info))

    def result(
        self, x: torch.Tensor, f: torch.Tensor, aux: Any, n_iter: int, converged: bool, message: str
    ) -> OptimizeResult:
        """The result of a run that ends at ``x``."""
        counts = self.counts
        return OptimizeResult(
            x=x.reshape(self.shape),
            fun=f,
            aux=aux,
            n_iter=n_iter,
            n_system=counts.n_system,
            n_fun=counts.n_fun,
            converged=converged,
            message=message,
            n_linear_iter=counts.n_linear_iter,
        )


class SystemEvaluator:
    """Full-system and value-only evaluations of a ``system`` and its ``value_fun``.

    Both return ``(loss, aux, model)``. :meth:`system` counts an ``n_system`` evaluation and returns the model on the
    solve side, prepared for the solver: the normal equations formed (``normal``, which lets a Jacobian go) and ``H``
    required (``require_h``, for a solver that reads it rather than products). A tuple's ``g`` and ``H`` are copied,
    once, on the solve side: a system may write into the same output buffers at every call, and the solver keeps the
    model of the current point while it evaluates trial points. :meth:`trial` evaluates a point that is only compared:
    with a ``value_fun``, the loss alone (an ``n_fun`` evaluation, no model); without one, the full system, whose
    model the solver keeps if it accepts the trial, rather than evaluating the system a second time at the same point.
    Every user function gets its own copy of the point.
    """

    def __init__(
        self,
        system: Callable,
        value_fun: Callable | None,
        context: SolverContext,
        *,
        has_aux: bool,
        solve_device: str | torch.device,
        solve_dtype: torch.dtype,
        normal: bool = True,
        require_h: str | None = None,
    ):
        self._system = system
        self._value_fun = value_fun
        self._shape = context.shape
        self._counts = context.counts
        self._has_aux = has_aux
        self._solve_device = solve_device
        self._solve_dtype = solve_dtype
        self._normal = normal
        self._require_h = require_h

    def _point(self, xv: torch.Tensor) -> torch.Tensor:
        # User functions get their own copy: one that writes into its argument must not change the solver's point.
        return xv.reshape(self._shape).clone()

    def system(self, xv: torch.Tensor) -> tuple[torch.Tensor, Any, LocalQuadraticModel]:
        """Evaluate the system at ``xv``: its loss, aux and model on the solve side (one ``n_system``)."""
        with torch.no_grad():
            out = self._system(self._point(xv))
        self._counts.n_system += 1
        m = LocalQuadraticModel._from_system_output(out, self._has_aux, copy=False)
        if self._require_h is not None:
            m._require_h(self._require_h)
        if self._normal:
            m = m._as_normal()  # H is formed in the objective's dtype, as the system used to; J is let go
        model = m._to(self._solve_device, self._solve_dtype, copy=not isinstance(out, LocalQuadraticModel))
        return m.loss, m.aux, model

    def trial(self, xv: torch.Tensor) -> tuple[torch.Tensor, Any, LocalQuadraticModel | None]:
        """Evaluate a trial point that is only compared: ``(loss, aux, model)``, the model None if not known."""
        if self._value_fun is None:
            return self.system(xv)
        with torch.no_grad():
            loss = self._value_fun(self._point(xv))
        if isinstance(loss, tuple):  # a value_fun that also returns aux
            loss = loss[0]
        self._counts.n_fun += 1
        return loss.detach(), None, None
