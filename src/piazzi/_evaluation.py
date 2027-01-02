"""The evaluations of the solvers: a least-squares ``system`` and its ``value_fun``, a scalar minimiser's ``fun``."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import torch

from ._local_quadratic_model import LocalQuadraticModel
from ._requests import FUN_GRAD, GRADIENT, SYSTEM, TRIAL, VALUE, Evaluation, Requests
from ._results import RunReport
from ._tensors import detach_tree, loss_at, split_aux

Evaluated = tuple[torch.Tensor, Any, LocalQuadraticModel]
Trial = tuple[torch.Tensor, Any, LocalQuadraticModel | None]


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
    (:meth:`RunReport.record`). The loss at a point that is not finite is ``inf``, whatever the function returns
    (:func:`~piazzi._tensors.loss_at`).

    :meth:`request_system` and :meth:`request_trial` are the same evaluations for a solver written as a generator of
    requests (:mod:`piazzi._requests`): they yield an :class:`~piazzi._requests.Evaluation`, and turn the raw output
    that the driver sends back into ``(loss, aux, model)`` as :meth:`system` and :meth:`trial` do. In a batched run
    the driver calls the batched functions, and ``system`` and ``value_fun`` are never called (``value_fun`` only
    says whether there is one).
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

    def call(self, request: Evaluation) -> Any:
        """The raw output of the user's function for ``request``: the answer of a single-problem run."""
        with torch.no_grad():
            if request.kind == SYSTEM:
                return self._system(self._point(request.x))
            assert self._value_fun is not None  # a value request is only made with a value_fun
            return self._value_fun(self._point(request.x))

    def finish_system(self, xv: torch.Tensor, out: Any) -> Evaluated:
        """``(loss, aux, model)`` from the system's output ``out`` at ``xv``, counted and recorded."""
        self._counts.n_system += 1
        m = LocalQuadraticModel._from_system_output(out, self._has_aux, copy=False)
        if self._require_h is not None:
            m._require_h(self._require_h)
        if self._normal:
            m = m._as_normal()  # H is formed in the objective's dtype, as the system used to; J is let go
        model = m._to(self._solve_device, self._solve_dtype, copy=not isinstance(out, LocalQuadraticModel))
        loss = loss_at(xv, m.loss)
        self._report.record(xv, loss)
        return loss, m.aux, model

    def finish_value(self, xv: torch.Tensor, loss: Any) -> Trial:
        """``(loss, None, None)`` from ``value_fun``'s output at ``xv``, counted and recorded."""
        if isinstance(loss, tuple):  # a value_fun that also returns aux
            loss = loss[0]
        self._counts.n_fun += 1
        loss = loss_at(xv, loss.detach())
        self._report.record(xv, loss)
        return loss, None, None

    def system(self, xv: torch.Tensor) -> Evaluated:
        """Evaluate the system at ``xv``: its loss, aux and model on the solve side (one ``n_system``)."""
        return self.finish_system(xv, self.call(Evaluation(SYSTEM, xv, self)))

    def trial(self, xv: torch.Tensor) -> Trial:
        """Evaluate a trial point that is only compared: ``(loss, aux, model)``, the model None if not known."""
        if self._value_fun is None:
            return self.system(xv)
        return self.finish_value(xv, self.call(Evaluation(VALUE, xv, self)))

    def request_system(self, xv: torch.Tensor) -> Requests[Evaluated]:
        """:meth:`system`, as a request."""
        out = yield Evaluation(SYSTEM, xv, self)
        return self.finish_system(xv, out)

    def request_trial(self, xv: torch.Tensor) -> Requests[Trial]:
        """:meth:`trial`, as a request."""
        if self._value_fun is None:
            return (yield from self.request_system(xv))
        loss = yield Evaluation(VALUE, xv, self)
        return self.finish_value(xv, loss)


def tangent_leaf(
    x: torch.Tensor, manifold: Any, shape: torch.Size, batch: int | None = None
) -> tuple[torch.Tensor, torch.Tensor]:
    """The variable to differentiate a scalar objective with respect to, and the point to pass to it (its own copy).

    ``x`` is one problem's flat point, of shape ``(n,)``, or with ``batch=k`` the points of ``k`` problems, of shape
    ``(k, *shape)``. The variable is the point itself or, on a manifold, the tangent step ``delta = 0`` of
    ``manifold.plus(x, delta)`` (one batched ``plus`` for ``k`` points); the point has the shape ``shape`` (or
    ``(k, *shape)``). Shared by single runs (:class:`ScalarEvaluator`) and batched ones, so that both take the same
    gradient.
    """
    lead = () if batch is None else (batch,)
    base = x.detach().clone().reshape(*lead, -1)
    if manifold is None:
        var = base.reshape(*lead, *shape).requires_grad_(True)
        return var, var
    var = base.new_zeros(*lead, manifold.tangent_size(base if batch is None else base[0])).requires_grad_(True)
    return var, manifold.plus(base, var).reshape(*lead, *shape)


class ScalarEvaluator:
    """Evaluations of a scalar objective ``fun`` (with its gradient from autograd) and of its ``value_fun``.

    The evaluations of :func:`piazzi.lbfgs`, :func:`piazzi.bfgs` and :func:`piazzi.hzcg`, as requests
    (:mod:`piazzi._requests`), each a generator that yields an :class:`~piazzi._requests.Evaluation` and turns the raw
    output sent back into what the solver keeps, counted and recorded in the report (:meth:`RunReport.record`), with a
    loss of ``inf`` at a point that is not finite (:func:`~piazzi._tensors.loss_at`):

    - :meth:`request_fun_grad`: ``(loss, aux, g)``, one ``n_fun_grad``.
    - :meth:`request_trial`: ``(loss, aux, pending)``, the loss with its autograd graph kept (``pending``), so that the
      solver can ask for the gradient with :meth:`request_gradient` if it accepts the point (one ``n_fun_grad`` then),
      or count it as rejected with :meth:`reject` (one ``n_fun``).
    - :meth:`request_value`: the loss from ``value_fun``, one ``n_fun``.

    The gradient is taken with respect to ``x``, or on a manifold with respect to the tangent vector ``delta`` of
    ``fun(manifold.plus(x, delta))`` at ``delta = 0``, flattened to ``(n,)``. In a single-problem run :meth:`call`
    answers a request with the user's functions; ``fun`` and ``value_fun`` get their own copy of the point. In a batched
    run the driver evaluates the batched functions, and ``fun`` and ``value_fun`` are never called.
    """

    def __init__(self, fun: Callable, value_fun: Callable | None, report: RunReport, *, has_aux: bool, manifold):
        self._fun = fun
        self._value_fun = value_fun
        self._report = report
        self._shape = report.shape
        self._counts = report.counts
        self._has_aux = has_aux
        self._manifold = manifold

    def call(self, request: Evaluation) -> Any:
        """The raw output for ``request`` from the user's functions: the answer of a single-problem run."""
        if request.kind == GRADIENT:
            loss, var = request.pending
            return torch.autograd.grad(loss, var)[0]
        if request.kind == VALUE:
            assert self._value_fun is not None  # a value request is only made with a value_fun
            with torch.no_grad():
                return self._value_fun(request.x.reshape(self._shape).clone())
        with torch.enable_grad():
            var, point = tangent_leaf(request.x, self._manifold, self._shape)
            loss, aux = split_aux(self._fun(point), self._has_aux)
            if request.kind == TRIAL:
                return loss, aux, (loss, var)
            return loss, aux, torch.autograd.grad(loss, var)[0]

    @property
    def has_value_fun(self) -> bool:
        """Whether the solver has a ``value_fun`` for the trials that are only compared."""
        return self._value_fun is not None

    def reject(self, pending: Any) -> None:
        """Count a rejected trial whose handle is ``pending`` (one ``n_fun``).

        ``pending`` is ``None`` for a ``value_fun`` evaluation, already counted when it was made.
        """
        if pending is not None:
            self._counts.n_fun += 1

    def finish_fun_grad(self, xv: torch.Tensor, out: Any) -> tuple[torch.Tensor, Any, torch.Tensor]:
        """``(loss, aux, g)`` from the raw output ``out`` at ``xv``, counted and recorded."""
        loss, aux, grad = out
        self._counts.n_fun_grad += 1
        loss = loss_at(xv, loss.detach())
        self._report.record(xv, loss)
        return loss, detach_tree(aux, clone=True), grad.detach().reshape(-1).clone()

    def finish_trial(self, xv: torch.Tensor, out: Any) -> tuple[torch.Tensor, Any, Any]:
        """``(loss, aux, pending)`` from the raw output ``out`` at ``xv``, recorded; counted once the solver decides."""
        loss, aux, pending = out
        loss = loss_at(xv, loss.detach())
        self._report.record(xv, loss)
        return loss, detach_tree(aux, clone=True), pending

    def finish_gradient(self, grad: torch.Tensor) -> torch.Tensor:
        """The gradient of an accepted trial, flat, counted as the ``n_fun_grad`` of the trial."""
        self._counts.n_fun_grad += 1
        return grad.detach().reshape(-1).clone()

    def finish_value(self, xv: torch.Tensor, loss: Any) -> torch.Tensor:
        """The loss from ``value_fun``'s output at ``xv``, counted and recorded."""
        if isinstance(loss, tuple):  # value_fun=fun with has_aux: drop the aux
            loss = loss[0]
        self._counts.n_fun += 1
        loss = loss_at(xv, loss.detach())
        self._report.record(xv, loss)
        return loss

    def request_fun_grad(self, xv: torch.Tensor) -> Requests[tuple[torch.Tensor, Any, torch.Tensor]]:
        """The value, aux and gradient at ``xv`` (one ``n_fun_grad``), as a request."""
        out = yield Evaluation(FUN_GRAD, xv, self)
        return self.finish_fun_grad(xv, out)

    def request_trial(self, xv: torch.Tensor) -> Requests[tuple[torch.Tensor, Any, Any]]:
        """The value and aux at ``xv`` with the graph kept for :meth:`request_gradient`, as a request."""
        out = yield Evaluation(TRIAL, xv, self)
        return self.finish_trial(xv, out)

    def request_gradient(self, xv: torch.Tensor, pending: Any) -> Requests[torch.Tensor]:
        """The gradient of the trial at ``xv`` whose handle is ``pending``: the request right after that trial's."""
        grad = yield Evaluation(GRADIENT, xv, self, pending)
        return self.finish_gradient(grad)

    def request_value(self, xv: torch.Tensor) -> Requests[torch.Tensor]:
        """The loss at ``xv`` from ``value_fun`` (one ``n_fun``), as a request."""
        loss = yield Evaluation(VALUE, xv, self)
        return self.finish_value(xv, loss)
