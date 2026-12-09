"""Linear solvers for the damped normal equations ``(H + diag(damping)) d = -g`` of :func:`gauss_newton`.

``H`` is a dense tensor or a sparse COO/CSR tensor and ``damping`` a vector (n,) added to
its diagonal (``lam`` everywhere for identity damping, ``lam * diag(H)`` for Marquardt
damping). A solver is any callable ``solver(model, damping) -> d`` on a
:class:`~piazzi.LocalQuadraticModel`, which the solvers call to pick
:func:`dense_solver` for a dense ``H`` and :func:`cg_solver` for a sparse one, unless
``linear_solver`` says otherwise. A solver may set a ``requires`` attribute, a set of the
:attr:`~piazzi.LocalQuadraticModel.capabilities` it needs, which the model checks before the solver runs.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable
from typing import TYPE_CHECKING, Any, Protocol, cast, runtime_checkable

import torch

from ._sparse import MetalCSRTensor, Operator, diagonal, entries, is_sparse, product_matrix

if TYPE_CHECKING:
    from torchsparsegradutils.utils.linear_cg import CGInfo

    from ._local_quadratic_model import LocalQuadraticModel

__all__ = [
    "LinearSolver",
    "ModelPreconditioner",
    "cg_solver",
    "dense_solver",
    "iterative_schur_solver",
    "lsmr_solver",
    "qr_solver",
    "schur_solver",
]

#: Signature of a linear solver for :func:`piazzi.gauss_newton`: ``solver(model, damping) -> d``
#: solves ``(H + diag(damping)) d = -g`` for the :class:`~piazzi.LocalQuadraticModel` ``model``
#: (``model.H`` of shape ``(n, n)``, dense or sparse COO or CSR, and ``model.g`` of shape
#: ``(n,)``), with ``damping`` and ``d`` of shape ``(n,)``. The solver must not modify ``model`` or
#: ``damping``: the nonlinear solver reads both again after the solve (to judge the step, and to test
#: whether the damping is light).
LinearSolver = Callable[["LocalQuadraticModel", torch.Tensor], torch.Tensor]


@runtime_checkable
class ModelPreconditioner(Protocol):
    """Build a preconditioner from a model and the current diagonal damping.

    Pass one as the ``preconditioner`` of :func:`piazzi.cg_solver` or :func:`piazzi.iterative_schur_solver`. The
    solver calls :meth:`prepare` once per solve and checks every application of the action it returns: a
    non-finite result, or one with ``v^T M^-1 v <= 0``, stops CG, and the solver returns the gradient step scaled
    by ``diag(H) + damping`` (by ``damping`` alone for a model without a diagonal), which shrinks as the damping
    grows.

    Attributes:
        requires (frozenset of str): Model capabilities the preconditioner reads, for example
            ``frozenset({"matvec", "diag"})`` for a matrix-free preconditioner using products
            and the diagonal. The reduced Schur model supports these two capabilities.

    Example::

        >>> class Jacobi:
        ...     requires = frozenset({"matvec", "diag"})
        ...
        ...     def prepare(self, model, damping):
        ...         inv = 1.0 / (model.diag() + damping)
        ...         return lambda v: v * (inv if v.dim() == 1 else inv[:, None])
        >>> H = torch.tensor([[4.0, 1.0], [1.0, 3.0]], dtype=torch.float64)
        >>> g = torch.tensor([1.0, 2.0], dtype=torch.float64)
        >>> model = piazzi.LocalQuadraticModel.from_operator(g.new_zeros(()), g, lambda v: H @ v, diag=H.diagonal())
        >>> damping = torch.zeros(2, dtype=torch.float64)
        >>> print(Jacobi().prepare(model, damping)(g))
        tensor([0.2500, 0.6667], dtype=torch.float64)
        >>> step = piazzi.cg_solver(preconditioner=Jacobi())(model, damping)  # doctest: +SKIP
        >>> torch.allclose(step, -torch.linalg.solve(H, g))  # doctest: +SKIP
        True
    """

    requires: frozenset[str]

    def prepare(self, model: LocalQuadraticModel, damping: torch.Tensor) -> Callable[[torch.Tensor], torch.Tensor]:
        """Return ``v -> M^-1 v`` for the current damped model.

        Args:
            model (LocalQuadraticModel): the undamped model (the reduced model for Schur).
            damping (Tensor): diagonal damping of shape ``(n,)``.

        Returns:
            Callable: a symmetric positive-definite inverse action on vectors of shape
            ``(n,)`` or ``(n, k)`` in the model's dtype and device.
        """
        ...


class _InvalidPreconditioner(RuntimeError):
    """The inverse action was non-finite or did not give positive curvature."""


def _checked_preconditioner(action):
    # TODO(torchsparsegradutils#128): once https://github.com/cai4cai/torchsparsegradutils/pull/128 is released, raise
    # the `sparse` pin to that version and let `ModelPreconditioner.prepare` return its
    # `torchsparsegradutils.utils.Preconditioner`, whose `is_positive_definite` flag states what this check tests.
    def apply(v):
        z = action(v)
        if z.shape != v.shape:
            raise ValueError(f"preconditioner returned shape {tuple(z.shape)}, expected {tuple(v.shape)}")
        if not torch.isfinite(z).all():
            raise _InvalidPreconditioner
        # v^T M^-1 v > 0 for every nonzero column, tested on the columns scaled to a largest entry of 1 so that a
        # tiny residual (late in CG, or of an objective scaled by 1e-30 in float32) cannot underflow the product.
        tiny = torch.finfo(z.dtype).tiny
        v_max, z_max = v.abs().amax(0), z.abs().amax(0)
        curvature = ((v / v_max.clamp(min=tiny)) * (z / z_max.clamp(min=tiny))).sum(0)
        if bool(((v_max > 0) & ((z_max == 0) | (curvature <= 0))).any()):
            raise _InvalidPreconditioner
        return z

    return apply


def _diagonal_blocks(H: torch.Tensor, size: int) -> torch.Tensor:
    n = H.shape[0]
    if n % size:
        raise ValueError(f"model size {n} must be divisible by preconditioner block size {size}")
    if not is_sparse(H):
        index = torch.arange(n // size, device=H.device)
        return H.reshape(n // size, size, n // size, size)[index, :, index, :]
    rows, cols, values = entries(H)
    keep = rows // size == cols // size
    rows, cols = rows[keep], cols[keep]
    blocks = H.new_zeros((n // size, size, size), layout=torch.strided)
    return blocks.index_put_((rows // size, rows % size, cols % size), values[keep], accumulate=True)


def _factor_blocks(blocks: torch.Tensor, damping: torch.Tensor, reference: torch.Tensor | None = None):
    """``v -> M^-1 v`` for ``M`` the damped diagonal ``blocks``, or ``None`` if a Cholesky factorisation fails.

    ``reference`` (shape ``(n,)``) is the positive scale of the terms from which the blocks were computed as a
    difference (``diag(U) + damping`` for the blocks of a Schur complement). A block with a diagonal entry at or
    below ``eps * reference`` is rounding noise rather than curvature, and is replaced by ``diag(reference)``, as
    the scalar Jacobi preconditioner of the Schur solver does entry by entry.
    """
    # TODO(torchsparsegradutils#128): https://github.com/cai4cai/torchsparsegradutils/pull/128 adds a `Preconditioner`
    # base class and `JacobiPreconditioner`, and lists block Jacobi as a follow-up. When it lands, return the actions
    # here and in `_diagonal_preconditioner` as symmetric positive definite `Preconditioner`s (Jacobi needs
    # `diag(H) + damping`, which upstream does not take), and use an upstream block Jacobi once it exists.
    damped = blocks.clone()
    damped.diagonal(dim1=-2, dim2=-1).add_(damping.reshape(damped.shape[:2]))
    if reference is not None:
        reference = reference.reshape(damped.shape[:2])
        noise = (damped.diagonal(dim1=-2, dim2=-1) <= torch.finfo(damped.dtype).eps * reference).any(-1)
        damped[noise] = torch.diag_embed(reference[noise])
    factor, info = torch.linalg.cholesky_ex(damped)
    if bool(info.any()) or not torch.isfinite(factor).all():
        return None

    def apply(v):
        return torch.cholesky_solve(v.reshape(*factor.shape[:2], -1), factor).reshape_as(v)

    return apply


def _scaled_gradient_step(model: LocalQuadraticModel, damping: torch.Tensor) -> torch.Tensor:
    """The gradient step ``-g / (diag(H) + damping)``, or ``-g / damping`` for a model without a diagonal.

    It shrinks as the damping grows, so that Levenberg-Marquardt can still shorten it; ``-g`` when the scale is not
    positive.
    """
    scale = model.diag() + damping if "diag" in model.capabilities else damping
    return -model.g / scale if bool((scale > 0).all()) else -model.g


def _diagonal_preconditioner(inv_diag):
    def apply(v):
        return v * (inv_diag if v.dim() == 1 else inv_diag[:, None])

    return apply


def dense_solver(model: LocalQuadraticModel, damping: torch.Tensor) -> torch.Tensor:
    """Solve the damped normal equations directly, with :func:`torch.linalg.solve`.

    The default :data:`piazzi.LinearSolver` of :func:`piazzi.gauss_newton` for a dense ``H``.
    A sparse ``H`` is densified first.

    Args:
        model (LocalQuadraticModel): the model, with a curvature ``H`` of shape ``(n, n)``, dense or
            sparse, and a gradient ``g`` of shape ``(n,)``.
        damping (Tensor): diagonal damping of shape ``(n,)``.

    Returns:
        Tensor: the step ``d`` of shape ``(n,)`` that solves ``(H + diag(damping)) d = -g``.
    """
    # One (n, n) temporary, not two (torch.diag(damping), then the sum); to_dense is already a fresh copy.
    M = model.H.to_dense() if is_sparse(model.H) else model.H.clone()
    M.diagonal().add_(damping)
    return torch.linalg.solve(M, -model.g)


cast(Any, dense_solver).requires = frozenset({"H"})  # a matrix-free model has none


def qr_solver() -> LinearSolver:
    """Make a solver that works on the Jacobian by QR, without forming ``J^T J``.

    Forming the normal equations squares the condition number of the problem; solving the damped
    least-squares problem ``min ||J d + r||^2 + sum(damping * d^2)`` by QR does not, as in MINPACK's
    ``lmder`` (``method="lm"`` of :func:`scipy.optimize.least_squares`). It needs a model that has the
    Jacobian, made by :meth:`piazzi.LocalQuadraticModel.from_jacobian` (what :func:`piazzi.least_squares`
    gives); a model with only ``H`` makes the solve raise a :class:`ValueError`.

    The QR factorisation of ``J`` is done once per model, as the triangular factor ``R`` of ``[J, -r]``
    (a temporary copy of ``J`` with the extra column is factorised, and ``Q`` is never stored), and kept with the
    model. Each damping value then
    costs the QR of the small ``(k + n, n)`` matrix ``[R; diag(sqrt(damping))]``, with ``k = min(m, n)``, so a
    rejected trial that raises the damping needs no new pass over ``J``.

    Returns:
        LinearSolver: ``solver(model, damping) -> d``, for the ``linear_solver`` argument of
        :func:`piazzi.gauss_newton`, also selected by ``linear_solver="qr"``.
    """
    return _QRSolver()


class _QRSolver:
    """The solver of :func:`qr_solver`: a callable that says in ``requires`` what it needs from the model."""

    requires = frozenset({"J", "J_dense"})

    def __call__(self, model: LocalQuadraticModel, damping: torch.Tensor) -> torch.Tensor:
        J, r = model.J, model.r
        # the model has the "J" and "J_dense" capabilities: `requires` says so, and only a tensor is dense
        assert isinstance(J, torch.Tensor) and r is not None
        factor = model._cache.get("qr")
        if factor is None:
            m, n = J.shape
            k = min(m, n)
            # The triangular factor of [J, -r]: R in the first n columns, c = Q^T (-r) in the last one.
            R_aug = torch.linalg.qr(torch.cat([J, -r[:, None]], dim=1), mode="r").R
            factor = model._cache["qr"] = (R_aug[:k, :n], R_aug[:k, n])
        R, c = factor
        n = R.shape[1]
        A = torch.cat([R, torch.diag(damping.sqrt())])
        b = torch.cat([c, c.new_zeros(n)])
        Q, R2 = torch.linalg.qr(A)
        return torch.linalg.solve_triangular(R2, (Q.T @ b)[:, None], upper=True)[:, 0]


def _run_cg(
    linear_cg, matmul, rhs, tol, max_iter, precond, report_iterations, tolerance
) -> tuple[torch.Tensor | None, bool]:
    """Solve ``matmul(x) = rhs`` with the CG of torchsparsegradutils.

    Returns ``(step, False)``, or ``(None, invalid)`` if CG breaks down (``invalid``: because the preconditioner was
    not positive definite, see :func:`_checked_preconditioner`). ``tolerance`` (of ``inexact_linear``) loosens
    ``tol``; the iterations made go to ``report_iterations`` if given.
    """
    products = 0  # operator products so far: the first is the initial residual, each other one an iteration

    def counted(v):
        nonlocal products
        products += 1
        return matmul(v)

    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", "CG terminated", UserWarning)
        try:
            result = linear_cg(
                counted,
                rhs,
                tolerance=tol if tolerance is None else max(tol, tolerance),
                max_iter=max_iter,
                max_tridiag_iter=min(max_iter, 20),
                preconditioner=precond,
                return_info=report_iterations is not None,
            )
        except RuntimeError as err:
            invalid = isinstance(err, _InvalidPreconditioner)
            if not invalid and "breakdown" not in str(err):
                raise
            if report_iterations is not None:
                # The backend returns no statistics when it raises: the products it made are the work done.
                report_iterations(max(products - 1, 0))
            return None, invalid
    if report_iterations is None:
        return cast(torch.Tensor, result), False
    # return_info=True with the default n_tridiag=0 gives (step, info).
    step, info = cast("tuple[torch.Tensor, CGInfo]", result)
    report_iterations(info.iterations)
    return step, False


def cg_solver(
    tol: float = 1e-6,
    max_iter: int = 500,
    preconditioner: str | ModelPreconditioner | Callable[[torch.Tensor, torch.Tensor], Callable] | None = "jacobi",
    *,
    preconditioner_block_size: int | None = None,
) -> LinearSolver:
    """Make a preconditioned conjugate-gradient solver for large sparse normal equations.

    The returned :data:`piazzi.LinearSolver` is the default of :func:`piazzi.gauss_newton`
    for a sparse ``H``. It uses CG from `torchsparsegradutils`_, which needs the optional
    dependency (``pip install "piazzi[sparse]"``). ``H`` is only used through its diagonal
    and matrix-vector products, so it can be any sparse layout that ``H @ v`` supports. CG
    stops at a relative residual of ``tol`` or after ``max_iter`` iterations, without a
    warning: an inexact step is fine for Gauss-Newton and Levenberg-Marquardt, whose line
    search or gain ratio checks it. If CG breaks down (a numerically singular damped
    system), the solver returns the preconditioned gradient step ``-M^{-1} g`` instead,
    which is still a descent direction. If the action of a :class:`piazzi.ModelPreconditioner` is non-finite or
    gives ``v^T M^{-1} v <= 0``, it returns ``-g / (diag(H) + damping)`` (``-g / damping`` for a model without a
    diagonal), which shrinks as the damping grows.

    Args:
        tol (float, optional): relative residual at which CG stops; must be positive.
            Default: ``1e-6``
        max_iter (int, optional): maximum number of CG iterations per solve.
            Default: ``500``
        preconditioner (str or ModelPreconditioner or Callable, optional): ``"jacobi"`` divides by
            ``diag(H) + damping``. ``"block-jacobi"`` applies the inverse of each diagonal
            block of the damped ``H``, falling back to scalar Jacobi on a failed factorisation.
            A :class:`piazzi.ModelPreconditioner` can work from matrix-free model products.
            The existing callable ``preconditioner(H, damping) -> inverse_action`` receives
            the explicit ``H``. ``None`` disables preconditioning.
            Default: ``"jacobi"``

    Keyword Args:
        preconditioner_block_size (int, optional): size of each consecutive block of
            variables for ``"block-jacobi"``. Must divide the model size. Default: ``None``

    Returns:
        LinearSolver: ``solver(model, damping) -> d``, for the ``linear_solver`` argument of
        :func:`piazzi.gauss_newton`.

    .. _torchsparsegradutils: https://github.com/cai4cai/torchsparsegradutils
    """
    if not tol > 0:
        raise ValueError(f"tol must be positive, got {tol!r}")
    model_preconditioner = isinstance(preconditioner, ModelPreconditioner)
    if not (
        preconditioner is None
        or preconditioner in ("jacobi", "block-jacobi")
        or model_preconditioner
        or callable(preconditioner)
    ):
        raise ValueError(f"unknown CG preconditioner {preconditioner!r}")
    block_jacobi = preconditioner == "block-jacobi"
    if block_jacobi and (preconditioner_block_size is None or preconditioner_block_size < 1):
        raise ValueError("'block-jacobi' requires a positive preconditioner_block_size")
    if not block_jacobi and preconditioner_block_size is not None:
        raise ValueError("preconditioner_block_size is only used with 'block-jacobi'")
    try:
        from torchsparsegradutils.utils import linear_cg
    except ImportError as err:
        raise ImportError(
            'cg_solver needs torchsparsegradutils: pip install "piazzi[sparse]", '
            "or pass another linear_solver (for example piazzi.dense_solver)"
        ) from err

    def solve(model, damping, report_iterations=None, tolerance=None):
        g = model.g
        precond: Callable | None
        if preconditioner == "jacobi":
            inv_diag = 1.0 / (model.diag() + damping).clamp(min=torch.finfo(g.dtype).tiny)
            precond = _diagonal_preconditioner(inv_diag)
        elif block_jacobi:
            assert preconditioner_block_size is not None
            key = f"cg-block-jacobi:{preconditioner_block_size}"
            if key not in model._cache:
                model._cache[key] = _diagonal_blocks(model.H, preconditioner_block_size)
            precond = _factor_blocks(model._cache[key], damping)
            if precond is None:
                inv_diag = 1.0 / (model.diag() + damping).clamp(min=torch.finfo(g.dtype).tiny)
                precond = _diagonal_preconditioner(inv_diag)
        elif isinstance(preconditioner, ModelPreconditioner):
            precond = _checked_preconditioner(preconditioner.prepare(model, damping))
        elif preconditioner is None:
            precond = None
        else:
            assert callable(preconditioner)
            precond = preconditioner(model.H, damping)

        def matmul(v):
            if v.dim() == 1:
                return model.matvec(v) + damping * v
            # (n, k): one product for each column (k is 1 for CG) where the matrix is not a torch tensor, or one matrix
            # product with an explicit H (a sparse one through its cached CSR copy)
            if model._matrix_free:
                hv = torch.stack([model.matvec(c) for c in v.unbind(1)], 1)
            else:
                H = product_matrix(model.H, model._cache)
                hv = torch.stack([H @ c for c in v.unbind(1)], 1) if isinstance(H, MetalCSRTensor) else H @ v
            return hv + damping[:, None] * v

        step, invalid = _run_cg(linear_cg, matmul, -g, tol, max_iter, precond, report_iterations, tolerance)
        if step is not None:
            return step
        if invalid:
            return _scaled_gradient_step(model, damping)
        d = -(precond(g) if precond is not None else g)
        return d if torch.isfinite(d).all() else -g

    if isinstance(preconditioner, ModelPreconditioner):
        needs = {"matvec", *preconditioner.requires}
    elif preconditioner == "jacobi":
        needs = {"matvec", "diag"}
    else:
        needs = {"matvec"} if preconditioner is None else {"H"}
    cast(Any, solve).requires = frozenset(needs)
    cast(Any, solve)._solve_with_options = solve
    return solve


def lsmr_solver(atol: float = 1e-10, btol: float = 1e-10, conlim: float = 0.0, max_iter: int = 500) -> LinearSolver:
    """Make a solver that runs LSMR on the Jacobian, which is only used through products.

    LSMR (Fong and Saunders) minimises ``||J d + r||^2 + sum(damping * d^2)`` iteratively, from products with ``J``
    and ``J^T`` alone: ``J^T J`` is never formed, so the condition number is not squared, as with
    :func:`piazzi.qr_solver`. Nothing is factorised and ``J`` is not copied (QR makes one temporary copy and costs
    ``O(m n^2)``), so it suits a large ``J``, sparse (COO, CSR or CSC) or dense. Which of the two is faster on a dense
    ``J`` depends on ``n`` and on the conditioning of the damped problem, since LSMR needs more iterations the worse
    it is: for ``m = 30000`` and ``n = 1500``, one step takes 0.4 s with LSMR and 2.5 s with QR when ``J`` is well
    conditioned, but QR is 7 to 50 times faster when ``cond(J)`` is 1e2 to 1e3, and about 10 times faster at
    ``n = 40``, where QR is cheap (all on a CPU in float64, for a step with damping 1e-4 to 1e-2).
    It needs a model that has the Jacobian (:meth:`piazzi.LocalQuadraticModel.from_jacobian`); a model with only
    ``H`` makes the solve raise a :class:`ValueError`. It uses LSMR from `torchsparsegradutils`_, which needs the
    optional dependency (``pip install "piazzi[sparse]"``).

    Uniform damping (``damping="identity"``) is LSMR's own ``damp``. Otherwise the columns of ``J`` are scaled by
    ``1 / sqrt(damping)`` (with no copy of ``J``), which makes the damping uniform. The step is inexact, as with
    :func:`piazzi.cg_solver`: a Gauss-Newton or Levenberg-Marquardt step is checked by the line search or the gain
    ratio. Every solve starts from zero, since each damping value is a different problem.

    The tolerances are tight by default because the accuracy of the step is the accuracy of the fit: on the NIST
    benchmark, ``1e-10`` solves exactly the runs that the normal equations solve (52 and 45 of 54 for ``lm`` and
    ``gn``), where LSMR's usual ``1e-6`` loses digits on the ill-conditioned problems and solves 35 and 29. Loosen
    them for a large problem whose fit does not need that, as for :func:`piazzi.cg_solver`.

    Args:
        atol (float, optional): LSMR's ``atol``, for a problem whose residual is nearly zero.
            Default: ``1e-10``
        btol (float, optional): LSMR's ``btol``, the relative tolerance on the residual. Default: ``1e-10``
        conlim (float, optional): stop when the estimated condition number of the damped matrix exceeds this; ``0``
            switches the test off, since the damping already regularises. Default: ``0.0``
        max_iter (int, optional): maximum number of LSMR iterations per solve, as for :func:`piazzi.cg_solver`. In
            exact arithmetic ``n`` would do, but with rounding an ill-conditioned problem needs a few hundred
            more (``n`` iterations leave a step 90 % off on a ``J`` of condition number 1e3). Default: ``500``

    Returns:
        LinearSolver: ``solver(model, damping) -> d``, for the ``linear_solver`` argument of
        :func:`piazzi.gauss_newton`, also selected by ``linear_solver="lsmr"`` (with these defaults).

    .. _torchsparsegradutils: https://github.com/cai4cai/torchsparsegradutils
    """
    if not (atol >= 0 and btol >= 0 and conlim >= 0):
        raise ValueError(f"atol, btol and conlim must be non-negative, got {atol!r}, {btol!r} and {conlim!r}")
    if max_iter < 1:
        raise ValueError(f"max_iter must be at least 1, got {max_iter!r}")
    try:
        from torchsparsegradutils.utils import lsmr
    except ImportError as err:
        raise ImportError(
            'lsmr_solver needs torchsparsegradutils: pip install "piazzi[sparse]", '
            "or pass another linear_solver (for example piazzi.qr_solver)"
        ) from err
    return _LSMRSolver(lsmr, atol, btol, conlim, max_iter)


class _LSMRSolver:
    """The solver of :func:`lsmr_solver`: a callable that says in ``requires`` what it needs from the model."""

    requires = frozenset({"J"})

    def __init__(self, lsmr: Callable, atol: float, btol: float, conlim: float, max_iter: int):
        self.lsmr, self.atol, self.btol, self.conlim, self.max_iter = lsmr, atol, btol, conlim, max_iter

    def __call__(self, model: LocalQuadraticModel, damping: torch.Tensor) -> torch.Tensor:
        return self._solve_with_options(model, damping)

    def _solve_with_options(self, model, damping, report_iterations=None, tolerance=None):
        J, r = model.J, model.r
        assert J is not None and r is not None  # the model has the "J" capability: `requires` says so
        n = J.shape[1]
        if isinstance(J, Operator):  # a Jacobian given as products
            jv, jtu = J.forward, J.adjoint
        else:
            Jt = torch.adjoint(J)  # what lsmr itself does for a tensor: it also works for a CSR matrix
            jv, jtu = J.matmul, Jt.matmul
        if bool((damping == damping[0]).all()):  # uniform damping: LSMR's own `damp`, and it takes J as it is
            scale = None
            damp = float(damping[0].sqrt())
            A, Armat = (jv, jtu) if isinstance(J, Operator) else (J, None)
        else:  # d = y / scale makes the damping of y uniform; J is not copied, only its products are scaled
            scale = damping.clamp(min=torch.finfo(damping.dtype).tiny).sqrt()
            damp = 1.0
            A, Armat = (lambda v: jv(v / scale)), (lambda u: jtu(u) / scale)
        y, iterations = self.lsmr(
            A,
            -r,
            Armat=Armat,
            n=n,
            damp=damp,
            atol=self.atol if tolerance is None else max(self.atol, tolerance),
            btol=self.btol if tolerance is None else max(self.btol, tolerance),
            conlim=self.conlim,
            maxiter=self.max_iter,
        )
        if report_iterations is not None:
            report_iterations(iterations)
        return y if scale is None else y / scale


def _check_arrow(n_eliminate: int, block_size: int) -> None:
    """Raise a :class:`ValueError` unless ``n_eliminate`` is a positive multiple of a positive ``block_size``."""
    if block_size < 1:
        raise ValueError(f"block_size must be at least 1, got {block_size!r}")
    if n_eliminate < block_size or n_eliminate % block_size:
        raise ValueError(f"n_eliminate must be a positive multiple of block_size={block_size}, got {n_eliminate!r}")


def _damped_block_inverse(V: torch.Tensor, damping: torch.Tensor) -> torch.Tensor:
    """The inverses of the blocks ``V`` ``(n_p, b, b)`` with ``damping`` ``(n_p * b,)`` added to their diagonals."""
    n_p, b = V.shape[0], V.shape[1]
    V = V.clone()
    idx = torch.arange(b, device=V.device)
    V[:, idx, idx] += damping.reshape(n_p, b)
    return torch.linalg.inv(V)


def _read_arrow(H: torch.Tensor, n_e: int, b: int):
    """The entries of an arrow-shaped ``H`` as stored, the number of kept variables and the blocks ``V`` (summed).

    Raises a :class:`ValueError` when nothing is kept or when the eliminated part is not block diagonal.
    """
    n = H.shape[0]
    n_r = n - n_e
    if n_r < 1:
        raise ValueError(f"n_eliminate={n_e} leaves no variable to keep: H has {n}")
    rows, cols, values = entries(H if is_sparse(H) else H.to_sparse_coo())
    m = (rows >= n_r) & (cols >= n_r)
    rr, cc = rows[m] - n_r, cols[m] - n_r
    if not torch.equal(rr // b, cc // b):
        raise ValueError(
            f"the eliminated part of H (the last {n_e} variables) must be block diagonal, with blocks of {b}"
        )
    V = torch.zeros(n_e // b, b, b, dtype=H.dtype, device=H.device)
    V.index_put_((rr // b, rr % b, cc % b), values[m], accumulate=True)
    return rows, cols, values, n_r, V


def schur_solver(n_eliminate: int, block_size: int = 3) -> LinearSolver:
    """Make a solver that eliminates a block-diagonal part of ``H`` by a Schur complement.

    The normal equations of a bundle adjustment have an arrow shape: ``H = [[U, W], [W^T, V]]``, with ``U`` for the
    cameras, ``V`` for the points and ``W`` for their coupling, and ``V`` is block diagonal (one small block per
    point), so that it is cheap to invert. The solver eliminates the trailing ``n_eliminate`` parameters (the
    points) and solves the dense reduced system for the others (the cameras):
    ``S d_c = -g_c + W V^{-1} g_p`` with ``S = U - W V^{-1} W^T``, then ``d_p = -V^{-1} (g_p + W^T d_c)``. With
    ``(H + diag(damping))`` in place of ``H``, this is exactly the damped Gauss-Newton step, and an exact one,
    where :func:`piazzi.cg_solver` is only approximate; like Ceres Solver's ``SPARSE_SCHUR`` and ``DENSE_SCHUR``,
    it pays off when there are far fewer cameras than points.

    The variables must be ordered with the ones that are kept first and the eliminated ones last, in blocks of
    ``block_size``. ``H`` is symmetric, dense or sparse (the upper-right part is read as ``W``); the eliminated part
    must be block diagonal, which is checked once for each model and raises a :class:`ValueError` otherwise. The
    reduced matrix ``S`` is dense, ``(n - n_eliminate, n - n_eliminate)``, which limits the number of cameras,
    but the coupling ``W`` stays sparse: each point adds its ``(degree, degree)`` contribution to ``S`` only at
    the ``degree`` retained variables it couples, so no point-by-camera matrix is formed. The contributions are
    computed in batches of about a million entries (a point seen by very many cameras is split into tiles of
    rows), summed in a zero buffer and subtracted from ``U`` once, so that float32 keeps contributions below the
    resolution of ``U``. They are summed with :meth:`torch.Tensor.index_add_`, whose order of summation varies
    from run to run on CUDA unless :func:`torch.use_deterministic_algorithms` is on. ``S`` is factorised by
    Cholesky, and by LU when rounding makes it numerically indefinite (in float32). The blocks of ``H`` that do
    not depend on the damping are kept with the model, so a rejected trial that raises the damping does not read
    ``H`` again.

    Args:
        n_eliminate (int): the number of trailing variables to eliminate (the points: ``3`` per point in a bundle
            adjustment). It must be a multiple of ``block_size`` and smaller than the number of variables.
        block_size (int, optional): the size of the diagonal blocks of the eliminated part (``3`` for a 3D point).
            Default: ``3``

    Returns:
        LinearSolver: ``solver(model, damping) -> d``, for the ``linear_solver`` argument of
        :func:`piazzi.gauss_newton`.

    Example::

        >>> gen = torch.Generator().manual_seed(0)
        >>> J = torch.zeros(30, 6, dtype=torch.float64)  # 2 camera variables, then 2 points of 2 variables each
        >>> for k in range(2):  # the 15 residuals of point k see the cameras and that point only
        ...     J[15 * k : 15 * k + 15, :2] = torch.randn(15, 2, generator=gen, dtype=torch.float64)
        ...     J[15 * k : 15 * k + 15, 2 + 2 * k : 4 + 2 * k] = torch.randn(15, 2, generator=gen, dtype=torch.float64)
        >>> r = torch.randn(30, generator=gen, dtype=torch.float64)
        >>> model = piazzi.LocalQuadraticModel.from_normal(0.5 * r @ r, J.T @ r, (J.T @ J).to_sparse_coo())
        >>> damping = torch.full((6,), 0.1, dtype=torch.float64)
        >>> step = piazzi.schur_solver(n_eliminate=4, block_size=2)(model, damping)
        >>> exact = piazzi.dense_solver(model, damping)
        >>> torch.allclose(step, exact)
        True
    """
    _check_arrow(n_eliminate, block_size)
    return _SchurSolver(n_eliminate, block_size)


_SCHUR_SCRATCH_ENTRIES = 1 << 20
"""Entries of each batch of point products in :func:`piazzi.schur_solver` (read at each call, so tests can lower it)."""


def _point_couplings(W: torch.Tensor, block_size: int):
    """The coupling of each point with each retained variable it touches, from a coalesced sparse ``W``.

    Returns ``(cross, point, retained)``: ``cross[k]``, of shape ``(block_size,)``, is row ``retained[k]`` of ``W``
    restricted to the block of point ``point[k]``. The pairs are sorted by point, then by retained variable. Both
    Schur solvers read their products with ``W V^-1 W^T`` from these.
    """
    retained_rows, point_cols = W.indices()
    n_r = W.shape[0]
    pairs, inverse = torch.unique((point_cols // block_size) * n_r + retained_rows, return_inverse=True)
    cross = W.values().new_zeros((pairs.numel(), block_size))
    cross[inverse, point_cols % block_size] = W.values()
    return cross, pairs // n_r, pairs % n_r


def _group_by_degree(point: torch.Tensor):
    """``[(points, slots)]``: the points that couple the same number of retained variables, and their pairs."""
    points, degrees = torch.unique_consecutive(point, return_counts=True)
    offsets = degrees.cumsum(0) - degrees
    groups = []
    for degree in degrees.unique().tolist():
        keep = degrees == degree
        groups.append((points[keep], offsets[keep, None] + torch.arange(degree, device=point.device)))
    return groups


def _camera_graph(point: torch.Tensor, retained: torch.Tensor, size: int, n_cameras: int):
    """The weighted adjacency of the cameras: how many points each pair of distinct cameras sees together.

    ``point`` and ``retained`` are the pairs of :func:`_point_couplings`, and a retained variable belongs to the
    camera ``retained // size``. Returns ``(i, j, w)``: the pairs ``i != j``, sorted, and their counts. The cliques of
    the points are generated in batches of at most ``_SCHUR_SCRATCH_ENTRIES`` entries, as the point products of the
    Schur solvers are, and merged as they grow, so that the scratch does not depend on the number of cameras that see a
    point.
    """
    keys = torch.unique(point * n_cameras + retained // size)
    camera = keys % n_cameras
    budget = _SCHUR_SCRATCH_ENTRIES
    chunks: list[tuple[torch.Tensor, torch.Tensor]] = []
    held, floor = 0, 0

    def merge():
        nonlocal held, floor
        unique, inverse = torch.unique(torch.cat([k for k, _ in chunks]), return_inverse=True)
        counts = torch.zeros_like(unique).index_add_(0, inverse, torch.cat([c for _, c in chunks]))
        chunks[:] = [(unique, counts)]
        held = floor = unique.numel()

    for _, slots in _group_by_degree(keys // n_cameras):
        degree = slots.shape[1]
        n_points = max(1, budget // degree**2)
        n_rows = degree if degree**2 <= budget else max(1, budget // degree)
        for s in slots.split(n_points):
            members = camera[s]  # (points, degree)
            for start in range(0, degree, n_rows):
                rows = members[:, start : start + n_rows]
                pair = rows[:, :, None] * n_cameras + members[:, None, :]
                pair = pair[rows[:, :, None] != members[:, None, :]]
                unique, counts = torch.unique(pair, return_counts=True)
                chunks.append((unique, counts))
                held += unique.numel()
                if held > max(budget, 2 * floor):
                    merge()
    if not chunks:  # no camera shares a point with another: every camera is a cluster of its own
        empty = torch.empty(0, dtype=torch.int64, device=point.device)
        return empty, empty, empty
    merge()
    unique, counts = chunks[0]
    return unique // n_cameras, unique % n_cameras, counts


def _cluster_cameras(
    i: torch.Tensor, j: torch.Tensor, w: torch.Tensor, n_cameras: int, cluster_size: int
) -> list[torch.Tensor]:
    """Greedy clusters of at most ``cluster_size`` cameras from their weighted adjacency ``(i, j, w)``.

    A cluster grows from the unassigned camera of the largest weighted degree, then adds the unassigned neighbour
    with the largest total weight to the cluster, ties going to the lowest index: deterministic.
    """
    ends = torch.searchsorted(i, torch.arange(1, n_cameras + 1, device=i.device)).tolist()  # (i, j) are sorted
    js, ws = j.tolist(), w.tolist()
    neighbours = [list(zip(ws[a:b], js[a:b], strict=True)) for a, b in zip([0, *ends[:-1]], ends, strict=True)]
    degree = [sum(wk for wk, _ in nbrs) for nbrs in neighbours]
    assigned = [-1] * n_cameras
    clusters = []
    for seed in sorted(range(n_cameras), key=lambda c: (-degree[c], c)):
        if assigned[seed] >= 0:
            continue
        cluster = [seed]
        assigned[seed] = len(clusters)
        gain: dict[int, int] = {}
        for wk, k in neighbours[seed]:
            if assigned[k] < 0:
                gain[k] = gain.get(k, 0) + wk
        while len(cluster) < cluster_size and gain:
            c = min(gain, key=lambda k: (-gain[k], k))
            del gain[c]
            cluster.append(c)
            assigned[c] = len(clusters)
            for wk, k in neighbours[c]:
                if assigned[k] < 0:
                    gain[k] = gain.get(k, 0) + wk
        clusters.append(torch.tensor(sorted(cluster), dtype=torch.int64, device=i.device))
    return clusters


def _small_product(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """``a @ b.mT`` for ``a`` of shape ``(k, m, s)`` and ``b`` of shape ``(k, n, s)`` with a small ``s``."""
    out = a[:, :, None, 0] * b[:, None, :, 0]
    for i in range(1, a.shape[-1]):
        out.add_(a[:, :, None, i] * b[:, None, :, i])
    return out


def _point_contributions(out: torch.Tensor, V_inv: torch.Tensor, cross: torch.Tensor, retained: torch.Tensor, groups):
    """Accumulate ``W V^-1 W^T`` in the zero buffer ``out``, in batches of at most ``_SCHUR_SCRATCH_ENTRIES``.

    Points of the same degree are batched; a point whose ``degree**2`` products exceed the budget is split into
    tiles of rows, so the scratch stays bounded whatever the number of cameras that see a point.
    """
    flat = out.view(-1)
    n_r = out.shape[0]
    budget = _SCHUR_SCRATCH_ENTRIES
    for points, slots in groups:
        degree = slots.shape[1]
        n_points = max(1, budget // degree**2)
        n_rows = degree if degree**2 <= budget else max(1, budget // degree)
        for p, s in zip(points.split(n_points), slots.split(n_points), strict=True):
            block, columns = cross[s], retained[s]  # (k, degree, b) and (k, degree)
            # Products over the small b as b multiply-adds: batched matmuls with an inner size of 3 are ten times
            # slower on MPS.
            left = _small_product(block, V_inv[p].mT)  # (k, degree, b)
            for start in range(0, degree, n_rows):
                rows = slice(start, start + n_rows)
                correction = _small_product(left[:, rows], block)  # (k, rows, degree)
                indices = columns[:, rows, None] * n_r + columns[:, None, :]
                flat.index_add_(0, indices.reshape(-1), correction.reshape(-1))


class _SchurSolver:
    """The solver of :func:`schur_solver`: a callable that says in ``requires`` what it needs from the model."""

    requires = frozenset({"H"})

    def __init__(self, n_eliminate: int, block_size: int):
        self.n_eliminate, self.block_size = n_eliminate, block_size

    def _blocks(self, model: LocalQuadraticModel):
        """Undamped blocks and the point couplings, read once per model and kept with it."""
        key = f"schur:{self.n_eliminate}:{self.block_size}"  # another split of the same model has other blocks
        cached = model._cache.get(key)
        if cached is not None:
            return cached
        rows, cols, values, n_r, V = _read_arrow(model.H, self.n_eliminate, self.block_size)
        top, left = rows < n_r, cols < n_r
        # Duplicates of an uncoalesced COO matrix are summed by the accumulation.
        m = top & left
        U = torch.zeros(n_r, n_r, dtype=V.dtype, device=V.device).index_put_(
            (rows[m], cols[m]), values[m], accumulate=True
        )
        m = top & ~left
        # The indices come from a valid H, so the checks of PyTorch are opted out of (and its warning with them).
        W = torch.sparse_coo_tensor(
            torch.stack([rows[m], cols[m] - n_r]), values[m], (n_r, self.n_eliminate), check_invariants=False
        ).coalesce()
        Wt = W.t().coalesce()
        cross, point, retained = _point_couplings(W, self.block_size)
        blocks = model._cache[key] = (U, W, Wt, V, (cross, retained, _group_by_degree(point)))
        return blocks

    def __call__(self, model: LocalQuadraticModel, damping: torch.Tensor) -> torch.Tensor:
        U0, W, Wt, V0, (cross, retained, groups) = self._blocks(model)
        n_r, n_p, b = U0.shape[0], V0.shape[0], self.block_size
        g_c, g_p = model.g[:n_r], model.g[n_r:]
        U = U0 + torch.diag(damping[:n_r])
        V_inv = _damped_block_inverse(V0, damping[n_r:])  # n_p small blocks at once
        # Subtract once: individually subtracting many small terms from U loses them in float32.
        S = torch.zeros_like(U)
        _point_contributions(S, V_inv, cross, retained, groups)
        S.neg_().add_(U)
        v_inv_g = (V_inv @ g_p.reshape(n_p, b, 1)).reshape(-1, 1)
        rhs = -g_c + torch.sparse.mm(W, v_inv_g)[:, 0]
        L, info = torch.linalg.cholesky_ex(S)
        # In float32, rounding can make S numerically indefinite: fall back to LU then.
        d_c = torch.cholesky_solve(rhs[:, None], L)[:, 0] if info.item() == 0 else torch.linalg.solve(S, rhs)
        d_p = -(V_inv @ (g_p + torch.sparse.mm(Wt, d_c[:, None])[:, 0]).reshape(n_p, b, 1)).reshape(-1)
        return torch.cat([d_c, d_p])


def iterative_schur_solver(
    n_eliminate: int,
    block_size: int = 3,
    tol: float = 1e-6,
    max_iter: int = 500,
    preconditioner: str | ModelPreconditioner | None = "jacobi",
    *,
    preconditioner_block_size: int | None = None,
    cluster_size: int | None = None,
) -> LinearSolver:
    """Make a solver that runs conjugate gradients on the reduced (Schur) system of an arrow-shaped ``H``.

    Like :func:`piazzi.schur_solver`, it eliminates the trailing block-diagonal variables (the points of a bundle
    adjustment): ``S d_c = -g_c + W V^{-1} g_p`` with ``S = U - W V^{-1} W^T``, then
    ``d_p = -V^{-1} (g_p + W^T d_c)``. But ``S`` is neither formed nor factorised: CG (from `torchsparsegradutils`_,
    ``pip install "piazzi[sparse]"``) only needs products ``S v = U v - W (V^{-1} (W^T v))``, with ``U`` and ``W``
    kept sparse and ``V^{-1}`` as small blocks, so the memory is that of ``H`` and the solver reaches problems with
    far more cameras than :func:`piazzi.schur_solver`, whose dense ``S`` grows with the square of their number. This
    is the counterpart of Ceres Solver's ``ITERATIVE_SCHUR``. The step is approximate: CG stops at a relative residual
    of ``tol`` or after ``max_iter`` iterations, without a warning (the gain ratio or line search of the solver checks
    it), and if CG breaks down the solver returns the Jacobi-scaled gradient step ``-g / (diag(H) + damping)``, still
    a descent direction; so it does if the action of a :class:`piazzi.ModelPreconditioner` is non-finite or gives
    ``v^T M^{-1} v <= 0``. The layout of the variables, the checks of ``H`` (block diagonal eliminated part) and
    the reading of the blocks, once for each model, are those of :func:`piazzi.schur_solver`.

    Args:
        n_eliminate (int): the number of trailing variables to eliminate (``3`` per point in a bundle adjustment). It
            must be a multiple of ``block_size`` and smaller than the number of variables.
        block_size (int, optional): the size of the diagonal blocks of the eliminated part. Default: ``3``
        tol (float, optional): relative residual of the reduced system at which CG stops; must be positive.
            Default: ``1e-6``
        max_iter (int, optional): maximum number of CG iterations per solve. Default: ``500``
        preconditioner (str or ModelPreconditioner, optional): ``"jacobi"`` divides by the diagonal of ``S``.
            ``"schur-jacobi"`` applies the inverse of each diagonal block of ``S`` and falls back to
            scalar Jacobi if its block factorisation fails; a block with a diagonal entry within rounding of
            ``eps * (diag(U) + damping)`` is replaced by that diagonal, as scalar Jacobi does entry by entry.
            ``"cluster-jacobi"`` groups the blocks into clusters of cameras that see the same points, and
            applies the inverse of each cluster's block of ``S``, Ceres Solver's ``CLUSTER_JACOBI``; a camera
            whose block is rounding noise is replaced by its diagonal, and the preconditioner falls back to
            scalar Jacobi if a factorisation fails. A :class:`piazzi.ModelPreconditioner` gets
            a matrix-free reduced model (with the effects of eliminated-variable damping already
            included) and the retained-variable damping separately. ``None`` disables preconditioning.
            Default: ``"jacobi"``

    Keyword Args:
        preconditioner_block_size (int, optional): size of each consecutive block of retained variables
            for ``"schur-jacobi"`` and ``"cluster-jacobi"`` (a whole camera for a bundle adjustment: 9
            variables for ``bal.*``). Must divide the number of retained variables. Default: ``None``
        cluster_size (int, optional): the largest number of preconditioner blocks in a cluster for
            ``"cluster-jacobi"``: each cluster's dense block then has at most
            ``cluster_size * preconditioner_block_size`` variables. Larger clusters trade a setup that
            grows cubically for fewer CG iterations. Only for ``"cluster-jacobi"``. Default: ``None`` (8)

    Returns:
        LinearSolver: ``solver(model, damping) -> d``, for the ``linear_solver`` argument of
        :func:`piazzi.gauss_newton`.

    See Also:
        - :func:`piazzi.schur_solver`
        - :func:`piazzi.cg_solver`

    The example is skipped when the doctests run without the optional torchsparsegradutils.

    Example::

        >>> gen = torch.Generator().manual_seed(0)
        >>> J = torch.zeros(30, 6, dtype=torch.float64)  # 2 camera variables, then 2 points of 2 variables each
        >>> for k in range(2):  # the 15 residuals of point k see the cameras and that point only
        ...     J[15 * k : 15 * k + 15, :2] = torch.randn(15, 2, generator=gen, dtype=torch.float64)
        ...     J[15 * k : 15 * k + 15, 2 + 2 * k : 4 + 2 * k] = torch.randn(15, 2, generator=gen, dtype=torch.float64)
        >>> r = torch.randn(30, generator=gen, dtype=torch.float64)
        >>> model = piazzi.LocalQuadraticModel.from_normal(0.5 * r @ r, J.T @ r, (J.T @ J).to_sparse_coo())
        >>> damping = torch.full((6,), 0.1, dtype=torch.float64)
        >>> solver = piazzi.iterative_schur_solver(n_eliminate=4, block_size=2, tol=1e-12)  # doctest: +SKIP
        >>> step = solver(model, damping)  # doctest: +SKIP
        >>> torch.allclose(step, piazzi.dense_solver(model, damping))  # doctest: +SKIP
        True

    .. _torchsparsegradutils: https://github.com/cai4cai/torchsparsegradutils
    """
    _check_arrow(n_eliminate, block_size)
    if not tol > 0:
        raise ValueError(f"tol must be positive, got {tol!r}")
    if isinstance(preconditioner, ModelPreconditioner):
        if not preconditioner.requires <= {"matvec", "diag"}:
            raise ValueError("a reduced Schur preconditioner can only require 'matvec' and 'diag'")
    elif preconditioner is not None and preconditioner not in ("jacobi", "schur-jacobi", "cluster-jacobi"):
        raise ValueError(f"unknown Schur preconditioner {preconditioner!r}")
    if preconditioner in ("schur-jacobi", "cluster-jacobi"):
        if preconditioner_block_size is None or preconditioner_block_size < 1:
            raise ValueError(f"{preconditioner!r} requires a positive preconditioner_block_size")
    elif preconditioner_block_size is not None:
        raise ValueError("preconditioner_block_size is only used with 'schur-jacobi' or 'cluster-jacobi'")
    if cluster_size is None:
        cluster_size = 8
    elif preconditioner != "cluster-jacobi":
        raise ValueError("cluster_size is only used with 'cluster-jacobi'")
    elif cluster_size < 1:
        raise ValueError(f"cluster_size must be at least 1, got {cluster_size!r}")
    try:
        from torchsparsegradutils.utils import linear_cg
    except ImportError as err:
        raise ImportError(
            'iterative_schur_solver needs torchsparsegradutils: pip install "piazzi[sparse]", '
            "or pass another linear_solver (for example piazzi.schur_solver)"
        ) from err
    return _IterativeSchurSolver(
        n_eliminate,
        block_size,
        tol,
        max_iter,
        preconditioner,
        preconditioner_block_size,
        cluster_size,
        linear_cg,
    )


class _IterativeSchurSolver:
    """The solver of :func:`iterative_schur_solver`."""

    requires = frozenset({"H"})

    def __init__(
        self, n_eliminate, block_size, tol, max_iter, preconditioner, preconditioner_block_size, cluster_size, linear_cg
    ):
        self.n_eliminate, self.block_size, self.tol, self.max_iter = n_eliminate, block_size, tol, max_iter
        self.preconditioner, self.linear_cg = preconditioner, linear_cg
        self.preconditioner_block_size = preconditioner_block_size
        self.cluster_size = cluster_size
        self._memo = None

    def _blocks(self, model: LocalQuadraticModel):
        """``(U, W, W^T, V, pairs)`` of ``H`` before damping, all sparse or small, kept with the model."""
        key = f"iterative_schur:{self.n_eliminate}:{self.block_size}"
        cached = model._cache.get(key)
        if cached is not None:
            return cached
        b = self.block_size
        rows, cols, values, n_r, V = _read_arrow(model.H, self.n_eliminate, b)
        top, left = rows < n_r, cols < n_r
        m = top & left
        U = torch.sparse_coo_tensor(
            torch.stack([rows[m], cols[m]]), values[m], (n_r, n_r), check_invariants=False
        ).coalesce()
        m = top & ~left
        wr, wc = rows[m], cols[m] - n_r
        W = torch.sparse_coo_tensor(torch.stack([wr, wc]), values[m], (n_r, self.n_eliminate), check_invariants=False)
        W = W.coalesce()
        Wt = W.t().coalesce()
        # For the diagonal of W V^-1 W^T: each (point, retained) pair holds a row of W restricted to that point.
        pairs = _point_couplings(W, b)
        blocks = model._cache[key] = (U, W, Wt, V, pairs)
        return blocks

    def _block_preconditioner(self, model, U, W, V_inv, damping):
        size = self.preconditioner_block_size
        key = f"schur-jacobi:{self.n_eliminate}:{self.block_size}:{size}"
        if key not in model._cache:
            blocks = _diagonal_blocks(U, size)
            rows, cols = W.indices()
            n_points, point_size = V_inv.shape[:2]
            pair = (rows // size) * n_points + cols // point_size
            unique, inverse = torch.unique(pair, return_inverse=True)
            cross = V_inv.new_zeros((unique.numel(), size, point_size))
            cross[inverse, rows % size, cols % point_size] = W.values()
            model._cache[key] = blocks, cross, unique // n_points, unique % n_points
        blocks, cross, cameras, points = model._cache[key]
        correction = cross @ V_inv[points] @ cross.mT
        # The blocks of S are differences: guard them against cancellation as the scalar Jacobi path does.
        reference = (diagonal(U) + damping).clamp(min=torch.finfo(damping.dtype).tiny)
        return _factor_blocks(blocks.index_add(0, cameras, -correction), damping, reference)

    def _clusters(self, model):
        """The camera clusters and, per cluster, its local variables, couplings and undamped block of ``U``."""
        size = self.preconditioner_block_size
        assert size is not None  # 'cluster-jacobi' requires it, and iterative_schur_solver checks that
        key = f"cluster-jacobi:{self.n_eliminate}:{self.block_size}:{size}:{self.cluster_size}"
        cached = model._cache.get(key)
        if cached is not None:
            return cached
        U, _, _, _, (cross, point, retained) = self._blocks(model)
        if U.shape[0] % size:
            raise ValueError(f"model size {U.shape[0]} must be divisible by preconditioner block size {size}")
        n_cameras = U.shape[0] // size
        # The visibility graph depends on the sparsity only: a new model of the same problem reuses the clusters.
        memo = self._memo
        if (
            memo is not None
            and memo[0] == (n_cameras, size, self.cluster_size)
            and memo[1].shape == point.shape
            and memo[1].device == point.device
            and torch.equal(memo[1], point)
            and torch.equal(memo[2], retained)
        ):
            clusters = memo[3]
        else:
            clusters = _cluster_cameras(*_camera_graph(point, retained, size, n_cameras), n_cameras, self.cluster_size)
            self._memo = ((n_cameras, size, self.cluster_size), point, retained, clusters)
        device, n_clusters = U.device, len(clusters)
        # Where each camera sits: its cluster and its rank in it. Everything below is sorted by cluster once, so
        # that the work is linear in the entries, not the number of clusters times the number of entries.
        members = torch.cat(clusters)
        lengths = torch.tensor([len(c) for c in clusters], device=device)
        offsets = lengths.cumsum(0) - lengths
        cam_cluster = torch.empty(n_cameras, dtype=torch.int64, device=device)
        cam_rank = torch.empty(n_cameras, dtype=torch.int64, device=device)
        cam_cluster[members] = torch.repeat_interleave(torch.arange(n_clusters, device=device), lengths)
        cam_rank[members] = torch.arange(n_cameras, device=device) - torch.repeat_interleave(offsets, lengths)

        def local(v):  # the position of the retained variable v in the block of its cluster
            return cam_rank[v // size] * size + v % size

        # torch.bincount is slow on MPS (0.5 s for 1.8 million entries): the sizes come from the sorted ids instead.
        bounds = torch.arange(n_clusters + 1, device=device)

        def sort_by_cluster(camera):  # the order that groups entries by the cluster of their camera, and the sizes
            ids, order = torch.sort(cam_cluster[camera], stable=True)  # stable: keeps the order of the points
            return order, torch.diff(torch.searchsorted(ids, bounds)).tolist()

        order, pair_split = sort_by_cluster(retained // size)
        pair_cross, pair_point, pair_local = cross[order], point[order], local(retained)[order]
        rows, cols = U.indices()
        same = cam_cluster[rows // size] == cam_cluster[cols // size]
        rows, cols, values = rows[same], cols[same], U.values()[same]
        u_order, u_split = sort_by_cluster(rows // size)
        u_rows, u_cols, u_values = local(rows)[u_order], local(cols)[u_order], values[u_order]
        structure = []
        pa = ua = 0
        for cluster, n_pairs, n_u in zip(clusters, pair_split, u_split, strict=True):
            idx = (cluster[:, None] * size + torch.arange(size, device=device)).reshape(-1)
            U_local = torch.zeros((idx.numel(), idx.numel()), dtype=U.dtype, device=device)
            u = slice(ua, ua + n_u)
            U_local.index_put_((u_rows[u], u_cols[u]), u_values[u], accumulate=True)
            p = slice(pa, pa + n_pairs)
            structure.append((idx, pair_cross[p], pair_local[p], _group_by_degree(pair_point[p]), U_local))
            pa, ua = pa + n_pairs, ua + n_u
        model._cache[key] = structure
        return structure

    def _cluster_preconditioner(self, model, V_inv, damping):
        size = self.preconditioner_block_size
        assert size is not None
        eps, tiny = torch.finfo(damping.dtype).eps, torch.finfo(damping.dtype).tiny
        actions = []
        for idx, cross, local, groups, U_local in self._clusters(model):
            S = torch.zeros_like(U_local)
            _point_contributions(S, V_inv, cross, local, groups)
            S.neg_().add_(U_local)  # S = U - W V^-1 W^T
            d = damping[idx]
            reference = (U_local.diagonal() + d).clamp(min=tiny)
            # As for "schur-jacobi", but per camera: a camera whose reduced diagonal is rounding noise becomes
            # diag(reference) and is uncoupled from the others, instead of the whole cluster losing its coupling.
            noise = (S.diagonal() + d <= eps * reference).reshape(-1, size).any(-1).repeat_interleave(size)
            if bool(noise.any()):
                S[noise, :] = 0
                S[:, noise] = 0
                S.diagonal().copy_(torch.where(noise, reference - d, S.diagonal()))
            action = _factor_blocks(S[None], d, reference)
            if action is None:
                return None
            actions.append((idx, action))

        def apply(v):
            out = torch.empty_like(v)
            for idx, action in actions:
                out[idx] = action(v[idx])
            return out

        return apply

    def __call__(self, model: LocalQuadraticModel, damping: torch.Tensor) -> torch.Tensor:
        return self._solve_with_options(model, damping)

    def _solve_with_options(self, model, damping, report_iterations=None, tolerance=None):
        U, W, Wt, V0, (pair_values, pair_block, pair_row) = self._blocks(model)  # pair_block: the point
        n_r, n_p, b = U.shape[0], V0.shape[0], self.block_size
        g_c, g_p = model.g[:n_r], model.g[n_r:]
        d_c_damp = damping[:n_r]
        V_inv = _damped_block_inverse(V0, damping[n_r:])

        def v_inv(x):  # V^-1 x for x of shape (n_e,) or (n_e, k)
            y = x.reshape(n_p, b, -1)
            return torch.matmul(V_inv, y).reshape(x.shape)

        def mm(A, x):  # sparse @ dense for 1D or 2D x
            return torch.sparse.mm(A, x[:, None])[:, 0] if x.dim() == 1 else torch.sparse.mm(A, x)

        def S(x):
            d = d_c_damp if x.dim() == 1 else d_c_damp[:, None]
            return mm(U, x) + d * x - mm(W, v_inv(mm(Wt, x)))

        rhs = -g_c + mm(W, v_inv(g_p))
        precond: Callable | None = None
        diag_U = diagonal(U)

        def schur_diagonal(base):
            wvw = torch.einsum("pk,pkl,pl->p", pair_values, V_inv[pair_block], pair_values)
            return base.index_add(0, pair_row, -wvw)

        if self.preconditioner == "schur-jacobi":
            precond = self._block_preconditioner(model, U, W, V_inv, d_c_damp)
        elif self.preconditioner == "cluster-jacobi":
            precond = self._cluster_preconditioner(model, V_inv, d_c_damp)
        if self.preconditioner in ("jacobi", "schur-jacobi", "cluster-jacobi") and precond is None:
            base = (diag_U + d_c_damp).clamp(min=torch.finfo(diag_U.dtype).tiny)
            diag_S = schur_diagonal(base)
            # S is positive definite, but its diagonal is a difference: where rounding leaves it at (or below) the
            # noise of the terms, use the diagonal of U + damping, the scale of what was subtracted.
            inv_diag = 1.0 / torch.where(diag_S > torch.finfo(diag_U.dtype).eps * base, diag_S, base)
            precond = _diagonal_preconditioner(inv_diag)
        elif isinstance(self.preconditioner, ModelPreconditioner):
            from ._local_quadratic_model import LocalQuadraticModel

            reduced = LocalQuadraticModel.from_operator(
                model.loss,
                -rhs,
                lambda v: mm(U, v) - mm(W, v_inv(mm(Wt, v))),
                diag=lambda: schur_diagonal(diag_U),
            )
            precond = _checked_preconditioner(self.preconditioner.prepare(reduced, d_c_damp))
        # An invalid preconditioner and a breakdown take the same fallback below: the flag is not needed.
        d_c, _ = _run_cg(self.linear_cg, S, rhs, self.tol, self.max_iter, precond, report_iterations, tolerance)
        if d_c is None or not torch.isfinite(d_c).all():
            # CG broke down or gave a non-finite step: the Jacobi-scaled gradient step, a descent direction.
            diag_H = torch.cat([diag_U, torch.diagonal(V0, dim1=1, dim2=2).reshape(-1)]) + damping
            return -model.g / diag_H.clamp(min=torch.finfo(diag_H.dtype).tiny)
        d_p = -v_inv(g_p + mm(Wt, d_c))
        return torch.cat([d_c, d_p])


def resolve_linear_solver(linear_solver: LinearSolver | str | None) -> LinearSolver | None:
    """A solver given by name (``"dense"``, ``"cg"``, ``"qr"`` or ``"lsmr"``) as a callable; others as they are."""
    if linear_solver is None or callable(linear_solver):
        return linear_solver
    named = {"dense": lambda: dense_solver, "cg": cg_solver, "qr": qr_solver, "lsmr": lsmr_solver}
    if linear_solver not in named:
        raise ValueError(f"linear_solver must be a callable, None or one of {sorted(named)}, got {linear_solver!r}")
    return named[linear_solver]()
