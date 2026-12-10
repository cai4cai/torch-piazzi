"""The local quadratic model of an objective at a point: what ``system(x)`` returns to the solvers."""

from __future__ import annotations

from collections.abc import Callable
from functools import cache
from typing import Any

import torch

from ._linear_solvers import LinearSolver, cg_solver, dense_solver
from ._sparse import (
    Operator,
    all_finite,
    column_sq_norms,
    diagonal,
    is_sparse,
    matvec,
    product_matrix,
    scale_columns,
    scale_rows,
)
from ._tensors import detach_tree, transfer

__all__ = ["LocalQuadraticModel"]


class LocalQuadraticModel:
    """The quadratic model of an objective at one point: its loss, gradient and curvature.

    This is what ``system(x)`` gives :func:`piazzi.gauss_newton`, :func:`piazzi.dogleg` and
    :func:`piazzi.trf`: the loss ``F(x)``, its gradient ``g`` and a positive semi-definite curvature
    model ``H`` (usually ``J^T J`` for least squares), from which the solvers build the damped steps
    ``-(H + D) d = g``. A system may return a :class:`LocalQuadraticModel`, or the plain tuple
    ``(loss, g, H)`` (``(loss, g, H, aux)`` with ``has_aux=True``), which the solvers convert with
    :meth:`from_normal`; both mean the same except for memory: the solvers **copy** the tensors of a
    tuple, because a ``system`` may reuse its output buffers, but **keep** those of a model as they
    are. Return a model built with the constructor (which copies nothing) when ``system`` creates new
    tensors at every call, as the sparse ``H`` of a bundle adjustment does, and the solver saves a
    whole copy of ``H``; the tensors must then not be modified afterwards.

    A least-squares problem can instead give the Jacobian, with :meth:`from_jacobian`: the model then
    holds the (weighted) residuals ``r`` of shape ``(m,)`` and ``J`` of shape ``(m, n)``, so that
    ``g = J^T r`` and ``H = J^T J``, and ``H`` is only formed if something asks for it. That is what a
    linear solver that works on ``J`` (:func:`piazzi.qr_solver`) needs, which avoids squaring the
    condition number.

    When the problem is too large to hold even ``J`` or ``H``, the model can be matrix-free: :meth:`from_operator`
    gives ``H`` as a function ``v -> H v``, and :meth:`from_jacobian` accepts ``J`` as the products ``(jvp, vjp,
    shape)``. Such a model has no ``H`` (reading it raises a :class:`ValueError`) and works with the solvers that use
    products only: :func:`piazzi.cg_solver`, and :func:`piazzi.lsmr_solver` for a Jacobian. The diagonal of ``H`` costs
    ``n`` products to get, so it is optional (``diag=``): without it :func:`piazzi.gauss_newton` and
    :func:`piazzi.levenberg_marquardt` need ``damping="identity"`` (they estimate the scale of ``H`` once, from a few
    products), and :func:`piazzi.dogleg` and :func:`piazzi.trf`, which read ``H``, refuse the model.

    The model only holds data: damping, line searches and trust regions belong to the solver. It
    offers what a solver needs from the curvature without caring how it is stored: :meth:`diag` and
    :meth:`matvec`; the solvers also use private helpers that move the model to the solve device and
    dtype, check it for non-finite values and solve the damped system.

    Attributes:
        loss (Tensor): the loss at the point (a scalar tensor).
        g (Tensor): the gradient, of shape ``(n,)``.
        H (Tensor): the curvature model, of shape ``(n, n)``, dense or sparse (COO, CSR or CSC). For a
            model made by :meth:`from_jacobian`, ``J^T J``, formed the first time it is read.
        J (Tensor): the Jacobian, of shape ``(m, n)``, dense or sparse, or ``None`` for a model that has only ``H``
            (for a matrix-free Jacobian, an operator that only has products).
        r (Tensor): the residuals, of shape ``(m,)``, or ``None`` for a model that has only ``H``.
        aux (Any): the auxiliary output at the point (any tree of tensors), or ``None``.

    See Also:
        - :func:`piazzi.gauss_newton`: the solver that uses it, which documents ``system``.
    """

    __slots__ = ("J", "_H", "_cache", "_diag", "_op", "aux", "g", "loss", "r")

    def __init__(self, loss: torch.Tensor, g: torch.Tensor, H: torch.Tensor | None, aux: Any = None):
        self.loss, self.g, self._H, self.aux = loss, g, H, aux
        self.J: torch.Tensor | Operator | None = None
        self.r: torch.Tensor | None = None
        self._op: Operator | None = None  # a matrix-free H: its products
        self._diag: torch.Tensor | Callable[[], torch.Tensor] | None = None  # the diagonal of a matrix-free model
        self._cache: dict[str, Any] = {}  # what a linear solver keeps from one solve of this model to the next

    @property
    def _matrix_free(self) -> bool:
        """Whether ``H`` cannot be formed: a model made by :meth:`from_operator`, or with ``J`` as products."""
        return self._H is None and (self.J is None or isinstance(self.J, Operator))

    @property
    def H(self) -> torch.Tensor:
        if self._matrix_free:
            raise ValueError("this model is matrix-free: it has no H, only products (use a solver that works on them)")
        if self._H is None:
            assert self.J is not None and not isinstance(self.J, Operator)  # a model without H has a Jacobian
            if is_sparse(self.J):
                # sparse @ sparse: COO only (CSR is not implemented on the CPU), and no transpose of a CSR tensor
                J = self.J if self.J.layout == torch.sparse_coo else self.J.to_sparse_coo()
                self._H = J.T @ J
            else:
                self._H = self.J.T @ self.J
        return self._H

    @classmethod
    def from_jacobian(
        cls,
        loss: torch.Tensor,
        r: torch.Tensor,
        J: torch.Tensor | tuple[Callable, Callable, tuple[int, int]],
        aux: Any = None,
        *,
        diag: torch.Tensor | Callable[[], torch.Tensor] | None = None,
    ) -> LocalQuadraticModel:
        """Make the model of a least-squares problem from its residuals and Jacobian.

        ``g = J^T r`` is computed here; ``H = J^T J`` is only formed if a solver reads it. Nothing is
        copied: the model keeps ``r`` and ``J`` (see the class docstring on ownership). For a robust loss
        pass the weighted pair, ``sqrt(w) * J`` and the residuals that go with it, so that ``g = J^T r``
        and ``H = J^T J`` are the gradient and curvature model that you want.

        Args:
            loss (Tensor): the loss, a scalar tensor.
            r (Tensor): the residuals, of shape ``(m,)`` (or any shape with ``m`` entries).
            J (Tensor): the Jacobian of the residuals, of shape ``(m, n)``, dense or sparse (COO, CSR or CSC).
                A sparse ``J`` gives a sparse ``H``; only a solver that works on ``J`` through products
                (:func:`piazzi.lsmr_solver`) never forms it.
            aux (Any, optional): an auxiliary output (any tree of tensors). Default: ``None``

        Keyword Args:
            diag (Tensor or Callable, optional): for a matrix-free ``J``, the diagonal of ``J^T J`` (the squared
                column norms of ``J``), of shape ``(n,)``, or a function that returns it, called at most once. A fused
                kernel can often accumulate it at no extra cost; it is what ``damping="marquardt"`` and the
                Jacobi preconditioner need. Ignored when ``J`` is a tensor, which has it. Default: ``None``

        Returns:
            LocalQuadraticModel: the model, with capabilities ``"J"`` and ``"H"`` (a matrix-free ``J`` has ``"J"``
            only, with ``"diag"`` if ``diag`` is given).
        """
        r = r.detach().reshape(-1)
        if isinstance(J, tuple):
            jvp, vjp, shape = J
            op = Operator(jvp, vjp, shape, r.dtype, r.device)
            if shape[0] != r.numel():
                raise ValueError(f"J has {shape[0]} rows, r has {r.numel()} entries")
            model = cls(loss.detach(), vjp(r).detach().reshape(-1), None, detach_tree(aux))
            if shape[1] != model.g.numel():
                raise ValueError(f"J has {shape[1]} columns, vjp(r) has {model.g.numel()} entries")
            model.J, model.r = op, r
            model._diag = diag if diag is None or callable(diag) else _checked_diag(diag, shape[1])
            return model
        if is_sparse(J) and J.layout not in (torch.sparse_coo, torch.sparse_csr, torch.sparse_csc):
            raise ValueError(f"from_jacobian needs a dense, COO, CSR or CSC J, got {J.layout}")
        J = J.detach()
        model = cls(loss.detach(), torch.adjoint(J).matmul(r), None, detach_tree(aux))
        model.J, model.r = J, r
        return model

    @classmethod
    def from_operator(
        cls,
        loss: torch.Tensor,
        g: torch.Tensor,
        matvec: Callable[[torch.Tensor], torch.Tensor],
        diag: torch.Tensor | Callable[[], torch.Tensor] | None = None,
        aux: Any = None,
    ) -> LocalQuadraticModel:
        """Make a matrix-free model: the curvature ``H`` is only known through the products ``v -> H v``.

        For a problem too large to hold ``H`` or ``J``, where a fused kernel computes ``v -> J^T (J v)``. The model
        has no ``H`` (reading it raises a :class:`ValueError`), and nothing is copied. It works with
        :func:`piazzi.cg_solver` (the default for such a model) and a custom solver that uses
        :meth:`matvec`. ``H`` must be symmetric and positive semi-definite.

        The diagonal of ``H`` is optional. With it, every damping of :func:`piazzi.gauss_newton` works, and so does
        the Jacobi preconditioner of CG; without it, the solvers need ``damping="identity"`` and CG runs
        unpreconditioned (:meth:`diag` raises).

        Args:
            loss (Tensor): the loss, a scalar tensor.
            g (Tensor): the gradient, of shape ``(n,)`` (or any shape with ``n`` entries).
            matvec (Callable): ``matvec(v) -> H v`` for ``v`` of shape ``(n,)``, in the dtype and on the device of
                ``g``, returning a tensor of the same shape. It is called on detached tensors, without a graph.
            diag (Tensor or Callable, optional): the diagonal of ``H``, of shape ``(n,)``, or a function that returns
                it, called at most once. Default: ``None``
            aux (Any, optional): an auxiliary output (any tree of tensors). Default: ``None``

        Returns:
            LocalQuadraticModel: the model, with capability ``"matvec"`` (and ``"diag"`` if ``diag`` is given).
        """
        g = g.detach().reshape(-1)
        model = cls(loss.detach(), g, None, detach_tree(aux))
        model._op = Operator(matvec, None, (g.numel(), g.numel()), g.dtype, g.device)
        model._diag = diag if diag is None or callable(diag) else _checked_diag(diag, g.numel())
        return model

    @classmethod
    def from_normal(cls, loss: torch.Tensor, g: torch.Tensor, H: torch.Tensor, aux: Any = None) -> LocalQuadraticModel:
        """Make the model of pre-assembled normal equations, keeping its own copy of the data.

        The copies (of ``loss``, ``g``, ``H`` and the tensors of ``aux``) are detached: a ``system`` may write into
        the same output buffers at every call, while a solver keeps the model of the current point as it evaluates
        trial points.

        Args:
            loss (Tensor): the loss, a scalar tensor.
            g (Tensor): the gradient, of shape ``(n,)`` (or any shape with ``n`` entries).
            H (Tensor): the curvature model, of shape ``(n, n)``, dense or sparse.
            aux (Any, optional): an auxiliary output (any tree of tensors). Default: ``None``

        Returns:
            LocalQuadraticModel: the model, with ``g`` flattened to ``(n,)``.
        """
        g, H = g.detach().reshape(-1).clone(), H.detach().clone()
        return cls(loss.detach().clone(), g, H, detach_tree(aux, clone=True))

    @classmethod
    def _from_system_output(cls, out: Any, has_aux: bool, copy: bool = True) -> LocalQuadraticModel:
        """Convert what a ``system`` returned: a model, which is kept as it is, or a tuple, which is copied.

        A returned model owns its tensors (see the class docstring): only detached views are taken, no
        copy. The tuple ``(loss, g, H[, aux])`` goes through :meth:`from_normal`, which copies, unless ``copy`` is
        false (for a caller that makes new tensors of ``g`` and ``H`` at once): then only ``loss`` and ``aux``, which
        a caller keeps as they are, are copied.
        """
        if isinstance(out, LocalQuadraticModel):
            aux = detach_tree(out.aux) if has_aux else None
            # H is not read here: a Jacobian model only forms it if a solver asks for it.
            model = cls(out.loss.detach(), out.g.detach().reshape(-1), None if out._H is None else out._H.detach(), aux)
            if out.J is not None and out.r is not None:
                model.J = out.J if isinstance(out.J, Operator) else out.J.detach()
                model.r = out.r.detach()
            model._op, model._diag = out._op, out._diag
            return model
        if has_aux:
            loss, g, H, aux = out
        else:
            (loss, g, H), aux = out, None
        if not copy:
            return cls(loss.detach().clone(), g.detach().reshape(-1), H.detach(), detach_tree(aux, clone=True))
        return cls.from_normal(loss, g, H, aux)

    def _to(self, device: str | torch.device, dtype: torch.dtype, copy: bool = False) -> LocalQuadraticModel:
        """The model on ``device`` in ``dtype`` (``g`` and ``H``; ``loss`` and ``aux`` stay where they are).

        Casts on the side that supports the wider dtype, so that nothing is ever created in float64
        on a device without it (MPS). Returns a model sharing the tensors that need no change. The products of a
        matrix-free model keep running where the user's function does, the vectors crossing to it and back.
        With ``copy``, ``g`` and ``H`` are always new tensors: a cast or a move makes one, else they are cloned.
        """

        def move(t):
            moved = transfer(t, device, dtype)
            return moved.clone() if copy and moved is t else moved

        model = LocalQuadraticModel(
            self.loss,
            move(self.g),
            None if self._H is None else move(self._H),
            self.aux,
        )
        if self.J is not None and self.r is not None:
            model.J = self.J.to(device, dtype) if isinstance(self.J, Operator) else transfer(self.J, device, dtype)
            model.r = transfer(self.r, device, dtype)
        if self._op is not None:
            model._op = self._op.to(device, dtype)
        diag = self._diag
        if diag is not None:
            model._diag = (
                transfer(diag, device, dtype)
                if isinstance(diag, torch.Tensor)
                else (lambda: transfer(diag(), device, dtype))
            )
        return model

    def _scaled(self, scale: torch.Tensor) -> LocalQuadraticModel:
        """The model in the variables ``y`` with ``x = scale * y``: ``g`` and the columns of ``J`` times ``scale``.

        ``H`` becomes ``diag(scale) H diag(scale)``. ``scale`` is a scalar or a vector with one entry per
        variable. New tensors are made, nothing is modified.
        """
        g = self.g * scale
        diag = self._diag
        scaled_diag = None if diag is None else (lambda: _diag_of(diag) * scale * scale)
        if self.J is not None and self.r is not None:
            model = LocalQuadraticModel(self.loss, g, None, self.aux)
            if isinstance(self.J, Operator):
                model.J = self.J.scaled_columns(scale)
                model._diag = scaled_diag
            else:
                model.J = scale_columns(self.J, scale)
            model.r = self.r
            return model
        if self._op is not None:
            op = self._op
            model = LocalQuadraticModel(self.loss, g, None, self.aux)
            model._op = Operator(lambda v: scale * op.forward(scale * v), None, op.shape, op.dtype, op.device)
            model._diag = scaled_diag
            return model
        return LocalQuadraticModel(self.loss, g, scale_columns(scale_rows(self.H, scale), scale), self.aux)

    def _as_normal(self) -> LocalQuadraticModel:
        """The same model with only ``g`` and ``H``: ``H`` is formed, ``J`` and ``r`` are let go.

        For a solver that only needs the normal equations, so that a large Jacobian does not outlive
        the assembly of ``H``. A matrix-free model has no ``H`` to form and stays as it is.
        """
        return self if self.J is None or self._matrix_free else LocalQuadraticModel(self.loss, self.g, self.H, self.aux)

    def _norm_estimate(self, iterations: int = 10) -> float:
        """An estimate of the largest eigenvalue of ``H``, from power iterations started at the gradient.

        For a matrix-free model without a diagonal, whose scale the solvers need for identity damping. The products
        are not counted anywhere (see #77): ``iterations`` of them. It is a lower bound that converges from below,
        which is all a damping scale needs.
        """
        v = self.g / self.g.norm().clamp(min=torch.finfo(self.g.dtype).tiny)
        estimate = 0.0
        for _ in range(iterations):
            w = self.matvec(v)
            estimate = float(w.norm())
            if not estimate > 0:
                break
            v = w / estimate
        return estimate if estimate > 0 else 1.0

    def _mean_diag_estimate(self, probes: int = 10) -> float:
        """An estimate of ``mean(diag(H))``, by Hutchinson's method with ``probes`` fixed random sign vectors.

        For a matrix-free model without a diagonal, whose Gauss-Newton ridge is a fraction of the mean curvature:
        the largest eigenvalue would make it up to ``n`` times larger. ``z^T H z`` is non-negative for a positive
        semi-definite ``H``, so the estimate is. The probes are the same on every call (a fixed seed).
        """
        n = self.g.numel()
        gen = torch.Generator().manual_seed(0)
        total = 0.0
        for _ in range(probes):
            z = (torch.randint(0, 2, (n,), generator=gen) * 2 - 1).to(device=self.g.device, dtype=self.g.dtype)
            total += float(z @ self.matvec(z))
        estimate = total / (probes * n)
        return estimate if estimate > 0 else self._norm_estimate()

    def _require_h(self, who: str) -> None:
        """Raise a :class:`ValueError` unless ``H`` is available (for a solver that reads it, not only products)."""
        if self._matrix_free:
            raise ValueError(
                f"{who} reads H, which a matrix-free model (from_operator, or a Jacobian given as products) "
                "does not have: use method 'lm' or 'gn' with a linear solver that works on products"
            )

    def _is_finite(self) -> bool:
        """Whether every entry of ``g`` and of ``H`` is finite, or of ``J`` if ``H`` has not been formed.

        The products of a matrix-free model cannot be inspected: only ``g`` (and the diagonal, if given) is.
        """
        if self._matrix_free:
            return all_finite(self.g) and (self._diag is None or all_finite(self.diag()))  # diag(): called once
        curvature = self._H if self._H is not None else self.J
        assert curvature is not None and not isinstance(curvature, Operator)
        return all_finite(self.g) and all_finite(curvature)

    @property
    def has_diag(self) -> bool:
        """Whether :meth:`diag` can be computed: always, except for a matrix-free model without ``diag=``."""
        return not self._matrix_free or self._diag is not None

    def diag(self) -> torch.Tensor:
        """The diagonal of ``H``, of shape ``(n,)``.

        For a Jacobian model whose ``H`` is not formed, it is the squared column norms of ``J``. A matrix-free model
        has it only if it was given one (``diag=``): otherwise this raises a :class:`ValueError`, since getting it
        would cost ``n`` products.
        """
        if self._matrix_free:
            if self._diag is None:
                raise ValueError(
                    "this matrix-free model has no diagonal: pass diag= to from_operator or from_jacobian "
                    "(or use damping='identity' with a solver that does not need it)"
                )
            if not isinstance(self._diag, torch.Tensor):
                self._diag = _checked_diag(self._diag(), self.g.numel())  # the function is called once
            return self._diag
        if self._H is None:
            assert self.J is not None and not isinstance(self.J, Operator)
            # A pass over J, read several times per iteration: kept with the model.
            if "diag" not in self._cache:
                self._cache["diag"] = column_sq_norms(self.J)
            return self._cache["diag"]
        if "diag" not in self._cache:  # likewise: a pass over the entries of a sparse H
            self._cache["diag"] = diagonal(self._H)
        return self._cache["diag"]

    def matvec(self, v: torch.Tensor) -> torch.Tensor:
        """``H @ v`` for a vector ``v`` of shape ``(n,)``.

        For a Jacobian model whose ``H`` is not formed, it is ``J^T (J v)``; for a matrix-free model, the user's
        products.
        """
        if self._op is not None:
            return self._op.forward(v)
        if isinstance(self.J, Operator):
            return self.J.adjoint(self.J.forward(v))
        if self._H is None:
            assert self.J is not None
            return torch.adjoint(self.J).matmul(self.J.matmul(v))
        return matvec(product_matrix(self._H, self._cache), v)

    @property
    def _is_sparse(self) -> bool:
        """Whether ``H`` has a sparse layout."""
        return self._H is not None and is_sparse(self._H)

    @property
    def _kind(self) -> str:
        """Which default solver fits: ``"sparse"`` or ``"dense"`` ``H``, or a matrix-free ``"operator"``."""
        if self._matrix_free:
            return "operator" if self.has_diag else "operator-no-diag"
        return "sparse" if self._is_sparse else "dense"

    @property
    def capabilities(self) -> frozenset[str]:
        """What this model gives a linear solver, as a set.

        ``"matvec"`` always (products with ``H``). ``"H"`` (the curvature matrix, formed if need be) unless the model is
        matrix-free. ``"diag"`` when :meth:`diag` is available. A Jacobian model also gives ``"J"`` (products with
        the Jacobian and its transpose), and ``"J_dense"`` when the Jacobian is a dense matrix.
        """
        caps = {"matvec"}
        if not self._matrix_free:
            caps.add("H")
        if self.has_diag:
            caps.add("diag")
        if self.J is not None:
            caps.add("J")
            if not isinstance(self.J, Operator) and not is_sparse(self.J):
                caps.add("J_dense")
        return frozenset(caps)

    def _solve(
        self,
        damping: torch.Tensor,
        linear_solver: LinearSolver | None = None,
        *,
        report_iterations: Callable[[int], None] | None = None,
        tolerance: float | None = None,
    ) -> torch.Tensor:
        """The step ``d`` that solves ``(H + diag(damping)) d = -g``.

        The model chooses the algorithm unless ``linear_solver`` prescribes one: CG
        (:func:`piazzi.cg_solver`) for a sparse ``H``, :func:`piazzi.dense_solver` for a dense one. A
        solver whose ``requires`` attribute (a set of :attr:`capabilities`) names something this
        model cannot provide raises a :class:`ValueError` instead of running. The solve is never
        differentiated, so a custom solver cannot record a graph.

        The choice and the check are repeated on every call, which costs nothing measurable: a cached
        lookup and a comparison of two tiny sets take about 0.3 microseconds, against at least 10
        microseconds for the solve itself (about 1 ms for ``n = 441``). A nonlinear solver therefore
        passes its ``linear_solver`` on every call and need not select a strategy once per run.

        Args:
            damping (Tensor): diagonal damping of shape ``(n,)``, in the dtype and on the device of ``H``.
            linear_solver (LinearSolver, optional): ``solver(model, damping) -> d``, see
                :data:`piazzi.LinearSolver`. Default: ``None``, the model's own choice.
            report_iterations (Callable, optional): record the iteration count of a built-in iterative solve.
                Default: ``None``
            tolerance (float, optional): relax the relative tolerance of a built-in iterative solve.
                Default: ``None``

        Returns:
            Tensor: the step, of shape ``(n,)``.
        """
        solver = linear_solver if linear_solver is not None else _default_solver(self._kind)
        missing = frozenset(getattr(solver, "requires", ())) - self.capabilities
        if missing:
            raise ValueError(
                f"the linear solver needs {sorted(missing)}, which this model does not provide "
                f"(it provides {sorted(self.capabilities)})"
            )
        with_options = getattr(solver, "_solve_with_options", None)
        if tolerance is not None and with_options is None:
            raise ValueError("inexact_linear requires a built-in iterative linear solver")
        with torch.no_grad():
            if with_options is not None and (report_iterations is not None or tolerance is not None):
                return with_options(self, damping, report_iterations, tolerance)
            return solver(self, damping)


@cache
def _default_solver(kind: str) -> LinearSolver:
    if kind == "operator-no-diag":
        return cg_solver(preconditioner=None)
    return cg_solver() if kind in ("operator", "sparse") else dense_solver


def _diag_of(diag: torch.Tensor | Callable[[], torch.Tensor]) -> torch.Tensor:
    return diag if isinstance(diag, torch.Tensor) else diag().detach().reshape(-1)


def _checked_diag(diag: torch.Tensor, n: int) -> torch.Tensor:
    """The diagonal as a detached tensor of shape ``(n,)``, or a :class:`ValueError` if it has another size."""
    diag = diag.detach().reshape(-1)
    if diag.numel() != n:
        raise ValueError(f"diag has {diag.numel()} entries, the model has {n} variables")
    return diag
