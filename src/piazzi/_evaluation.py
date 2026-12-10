"""Full-system and value-only evaluations of a least-squares solver's ``system`` and ``value_fun``."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import torch

from ._local_quadratic_model import LocalQuadraticModel
from ._results import RunReport


class SystemEvaluator:
    """Full-system and value-only evaluations of a ``system`` and its ``value_fun``.

    Both return ``(loss, aux, model)``. :meth:`system` counts an ``n_system`` evaluation and returns the model on the
    solve side, prepared for the solver: the normal equations formed (``normal``, which lets a Jacobian go) and ``H``
    required (``require_h``, for a solver that reads it rather than products). A tuple's ``g`` and ``H`` are copied,
    once, on the solve side: a system may write into the same output buffers at every call, and the solver keeps the
    model of the current point while it evaluates trial points. :meth:`trial` evaluates a point that is only compared:
    with a ``value_fun``, the loss alone (an ``n_fun`` evaluation, no model); without one, the full system, whose
    model the solver keeps if it accepts the trial, rather than evaluating the system a second time at the same point.
    Every user function gets its own copy of the point, and every evaluation is recorded in the report
    (:meth:`RunReport.record`).
    """

    def __init__(
        self,
        system: Callable,
        value_fun: Callable | None,
        report: RunReport,
        *,
        has_aux: bool,
        solve_device: str | torch.device,
        solve_dtype: torch.dtype,
        normal: bool = True,
        require_h: str | None = None,
    ):
        self._system = system
        self._value_fun = value_fun
        self._report = report
        self._shape = report.shape
        self._counts = report.counts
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
        self._report.record(xv, m.loss)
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
        self._report.record(xv, loss)
        return loss.detach(), None, None
