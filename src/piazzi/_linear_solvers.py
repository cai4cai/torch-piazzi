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
from typing import TYPE_CHECKING, Any, cast

import torch

from ._sparse import Operator, diagonal, entries, is_sparse

if TYPE_CHECKING:
    from torchsparsegradutils.utils.linear_cg import CGInfo

    from ._local_quadratic_model import LocalQuadraticModel

__all__ = [
    "LinearSolver",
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
#: ``(n,)``), with ``damping`` and ``d`` of shape ``(n,)``.
LinearSolver = Callable[["LocalQuadraticModel", torch.Tensor], torch.Tensor]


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
    H = model.H.to_dense() if is_sparse(model.H) else model.H
    return torch.linalg.solve(H + torch.diag(damping), -model.g)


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


def cg_solver(
    tol: float = 1e-6,
    max_iter: int = 500,
    preconditioner: str | Callable[[torch.Tensor, torch.Tensor], Callable] | None = "jacobi",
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
    which is still a descent direction.

    Args:
        tol (float, optional): relative residual at which CG stops; must be positive.
            Default: ``1e-6``
        max_iter (int, optional): maximum number of CG iterations per solve.
            Default: ``500``
        preconditioner (str or Callable, optional): ``"jacobi"`` divides by
            ``diag(H) + damping``. A callable ``preconditioner(H, damping)`` returning
            ``v -> M^{-1} v`` supplies your own (for example block-Jacobi, inverting each
            parameter block's diagonal block). ``None`` disables preconditioning.
            Default: ``"jacobi"``

    Returns:
        LinearSolver: ``solver(model, damping) -> d``, for the ``linear_solver`` argument of
        :func:`piazzi.gauss_newton`.

    .. _torchsparsegradutils: https://github.com/cai4cai/torchsparsegradutils
    """
    if not tol > 0:
        raise ValueError(f"tol must be positive, got {tol!r}")
    if not (preconditioner is None or preconditioner == "jacobi" or callable(preconditioner)):
        raise ValueError(f"preconditioner must be 'jacobi', a callable or None, got {preconditioner!r}")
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

            def jacobi(v):
                return v * (inv_diag if v.dim() == 1 else inv_diag[:, None])

            precond = jacobi
        elif preconditioner is None:
            precond = None
        else:
            precond = preconditioner(model.H, damping)

        products = [0]  # operator products so far: the first is the initial residual, each other one an iteration

        def matmul(v):
            products[0] += 1
            if v.dim() == 1:
                return model.matvec(v) + damping * v
            # (n, k): one product for each column (k is 1 for CG), or one matrix product with an explicit H
            hv = model.H @ v if not model._matrix_free else torch.stack([model.matvec(c) for c in v.unbind(1)], 1)
            return hv + damping[:, None] * v

        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", "CG terminated", UserWarning)
            try:
                result = linear_cg(
                    matmul,
                    -g,
                    tolerance=tol if tolerance is None else max(tol, tolerance),
                    max_iter=max_iter,
                    max_tridiag_iter=min(max_iter, 20),
                    preconditioner=precond,
                    return_info=report_iterations is not None,
                )
                if report_iterations is not None:
                    # return_info=True with the default n_tridiag=0 gives (step, info).
                    step, info = cast("tuple[torch.Tensor, CGInfo]", result)
                    report_iterations(info.iterations)
                    return step
                return cast(torch.Tensor, result)
            except RuntimeError as err:
                if "breakdown" not in str(err):
                    raise
                if report_iterations is not None:
                    # The backend returns no statistics when it raises: the products it made are the work done.
                    report_iterations(max(products[0] - 1, 0))
                d = -(precond(g) if precond is not None else g)
                return d if torch.isfinite(d).all() else -g

    # What the model must give: products always, its diagonal for Jacobi, H itself for a callable preconditioner.
    needs = {"matvec", "diag"} if preconditioner == "jacobi" else {"matvec"} if preconditioner is None else {"H"}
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
    reduced matrix ``S`` is dense, ``(n - n_eliminate, n - n_eliminate)``, but the coupling stays sparse.
    Each point's contribution to ``S`` uses only its coupled variables, so no dense point-by-camera matrix is
    formed. ``S`` is factorised by Cholesky, and by LU when rounding makes it numerically indefinite (in
    float32). The blocks of ``H`` that do not depend on the damping are kept with the model, so a rejected
    trial that raises the damping does not read ``H`` again.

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
    if block_size < 1:
        raise ValueError(f"block_size must be at least 1, got {block_size!r}")
    if n_eliminate < block_size or n_eliminate % block_size:
        raise ValueError(f"n_eliminate must be a positive multiple of block_size={block_size}, got {n_eliminate!r}")
    return _SchurSolver(n_eliminate, block_size)


def _group_point_couplings(Wt, block_size):
    """Pack one point-block vector per coupled retained coordinate, in point order."""
    point_rows, retained_cols = Wt.indices()
    n_retained = Wt.shape[1]
    pair_key = (point_rows // block_size) * n_retained + retained_cols
    pairs, inverse = torch.unique(pair_key, return_inverse=True)
    cross = Wt.values().new_zeros((pairs.numel(), block_size))
    cross[inverse, point_rows % block_size] = Wt.values()
    points, degrees = torch.unique_consecutive(pairs // n_retained, return_counts=True)
    offsets = degrees.cumsum(0) - degrees
    groups = []
    for degree in degrees.unique().tolist():
        keep = degrees == degree
        slots = offsets[keep, None] + torch.arange(degree, device=Wt.device)
        groups.append((points[keep], slots))
    return cross, pairs % n_retained, groups


def _point_contributions(out, V_inv, cross_groups):
    """Accumulate ``W V^-1 W^T`` in a zero buffer, with bounded scratch for the point products."""
    cross, retained, groups = cross_groups
    flat = out.view(-1)
    n_retained = out.shape[0]
    max_chunk_entries = 1 << 20
    for points, slots in groups:
        degree = slots.shape[1]
        chunk_size = max(1, max_chunk_entries // degree**2)
        for p, s in zip(points.split(chunk_size), slots.split(chunk_size), strict=True):
            block = cross[s]
            correction = (block @ V_inv[p]) @ block.mT
            retained_indices = retained[s]
            indices = retained_indices[:, :, None] * n_retained + retained_indices[:, None, :]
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
        blocks = model._cache[key] = (U, W, Wt, V, _group_point_couplings(Wt, self.block_size))
        return blocks

    def __call__(self, model: LocalQuadraticModel, damping: torch.Tensor) -> torch.Tensor:
        U0, W, Wt, V0, cross_groups = self._blocks(model)
        n_r, n_p, b = U0.shape[0], V0.shape[0], self.block_size
        g_c, g_p = model.g[:n_r], model.g[n_r:]
        U = U0 + torch.diag(damping[:n_r])
        V = V0.clone()
        diagonal_of_blocks = torch.arange(b, device=V.device)
        V[:, diagonal_of_blocks, diagonal_of_blocks] += damping[n_r:].reshape(n_p, b)
        V_inv = torch.linalg.inv(V)  # n_p small blocks at once
        # Subtract once: individually subtracting many small terms from U loses them in float32.
        S = torch.zeros_like(U)
        _point_contributions(S, V_inv, cross_groups)
        S.neg_().add_(U)
        v_inv_g = (V_inv @ g_p.reshape(n_p, b, 1)).reshape(-1, 1)
        rhs = -g_c + torch.sparse.mm(W, v_inv_g)[:, 0]
        L, info = torch.linalg.cholesky_ex(S)
        # In float32, rounding can make S numerically indefinite: fall back to LU then.
        d_c = torch.cholesky_solve(rhs[:, None], L)[:, 0] if info.item() == 0 else torch.linalg.solve(S, rhs)
        d_p = -(V_inv @ (g_p + torch.sparse.mm(Wt, d_c[:, None])[:, 0]).reshape(n_p, b, 1)).reshape(-1)
        return torch.cat([d_c, d_p])


def iterative_schur_solver(
    n_eliminate: int, block_size: int = 3, tol: float = 1e-6, max_iter: int = 500, preconditioner: str | None = "jacobi"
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
    a descent direction. The layout of the variables, the checks of ``H`` (block diagonal eliminated part) and
    the reading of the blocks, once for each model, are those of :func:`piazzi.schur_solver`.

    Args:
        n_eliminate (int): the number of trailing variables to eliminate (``3`` per point in a bundle adjustment). It
            must be a multiple of ``block_size`` and smaller than the number of variables.
        block_size (int, optional): the size of the diagonal blocks of the eliminated part. Default: ``3``
        tol (float, optional): relative residual of the reduced system at which CG stops; must be positive.
            Default: ``1e-6``
        max_iter (int, optional): maximum number of CG iterations per solve. Default: ``500``
        preconditioner (str, optional): ``"jacobi"`` divides by the diagonal of ``S``, which is computed once per
            solve from the blocks (never forming ``S``); ``None`` disables preconditioning. Default: ``"jacobi"``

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
    if block_size < 1:
        raise ValueError(f"block_size must be at least 1, got {block_size!r}")
    if n_eliminate < block_size or n_eliminate % block_size:
        raise ValueError(f"n_eliminate must be a positive multiple of block_size={block_size}, got {n_eliminate!r}")
    if not tol > 0:
        raise ValueError(f"tol must be positive, got {tol!r}")
    if not (preconditioner is None or preconditioner == "jacobi"):
        raise ValueError(f"preconditioner must be 'jacobi' or None, got {preconditioner!r}")
    try:
        from torchsparsegradutils.utils import linear_cg
    except ImportError as err:
        raise ImportError(
            'iterative_schur_solver needs torchsparsegradutils: pip install "piazzi[sparse]", '
            "or pass another linear_solver (for example piazzi.schur_solver)"
        ) from err
    return _IterativeSchurSolver(n_eliminate, block_size, tol, max_iter, preconditioner, linear_cg)


class _IterativeSchurSolver:
    """The solver of :func:`iterative_schur_solver`."""

    requires = frozenset({"H"})

    def __init__(self, n_eliminate, block_size, tol, max_iter, preconditioner, linear_cg):
        self.n_eliminate, self.block_size, self.tol, self.max_iter = n_eliminate, block_size, tol, max_iter
        self.preconditioner, self.linear_cg = preconditioner, linear_cg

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
        # For the diagonal of W V^-1 W^T: each (row, point block) pair holds a row of W restricted to that block.
        wr, wc = W.indices()
        pair_key = wr * V.shape[0] + wc // b
        unique, inverse = torch.unique(pair_key, return_inverse=True)
        pair_values = torch.zeros(unique.numel(), b, dtype=V.dtype, device=V.device)
        pair_values[inverse, wc % b] = W.values()
        pairs = (pair_values, unique % V.shape[0], unique // V.shape[0])
        blocks = model._cache[key] = (U, W, Wt, V, pairs)
        return blocks

    def __call__(self, model: LocalQuadraticModel, damping: torch.Tensor) -> torch.Tensor:
        return self._solve_with_options(model, damping)

    def _solve_with_options(self, model, damping, report_iterations=None, tolerance=None):
        U, W, Wt, V0, (pair_values, pair_block, pair_row) = self._blocks(model)
        n_r, n_p, b = U.shape[0], V0.shape[0], self.block_size
        g_c, g_p = model.g[:n_r], model.g[n_r:]
        d_c_damp = damping[:n_r]
        V = V0.clone()
        idx = torch.arange(b, device=V.device)
        V[:, idx, idx] += damping[n_r:].reshape(n_p, b)
        V_inv = torch.linalg.inv(V)

        def v_inv(x):  # V^-1 x for x of shape (n_e,) or (n_e, k)
            y = x.reshape(n_p, b, -1)
            return torch.matmul(V_inv, y).reshape(x.shape)

        def mm(A, x):  # sparse @ dense for 1D or 2D x
            return torch.sparse.mm(A, x[:, None])[:, 0] if x.dim() == 1 else torch.sparse.mm(A, x)

        products = [0]  # operator products so far: the first is the initial residual, each other one an iteration

        def S(x):
            products[0] += 1
            d = d_c_damp if x.dim() == 1 else d_c_damp[:, None]
            return mm(U, x) + d * x - mm(W, v_inv(mm(Wt, x)))

        rhs = -g_c + mm(W, v_inv(g_p))
        precond: Callable | None = None
        diag_U = diagonal(U)
        if self.preconditioner == "jacobi":
            wvw = torch.einsum("pk,pkl,pl->p", pair_values, V_inv[pair_block], pair_values)
            base = (diag_U + d_c_damp).clamp(min=torch.finfo(wvw.dtype).tiny)
            diag_S = base.index_add(0, pair_row, -wvw)
            # S is positive definite, but its diagonal is a difference: where rounding leaves it at (or below) the
            # noise of the terms, use the diagonal of U + damping, the scale of what was subtracted.
            inv_diag = 1.0 / torch.where(diag_S > torch.finfo(wvw.dtype).eps * base, diag_S, base)

            def jacobi(v):
                return v * (inv_diag if v.dim() == 1 else inv_diag[:, None])

            precond = jacobi

        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", "CG terminated", UserWarning)
            try:
                result = self.linear_cg(
                    S,
                    rhs,
                    tolerance=self.tol if tolerance is None else max(self.tol, tolerance),
                    max_iter=self.max_iter,
                    max_tridiag_iter=min(self.max_iter, 20),
                    preconditioner=precond,
                    return_info=report_iterations is not None,
                )
                if report_iterations is not None:
                    d_c, info = result
                    report_iterations(info.iterations)
                else:
                    d_c = cast(torch.Tensor, result)
            except RuntimeError as err:
                if "breakdown" not in str(err):
                    raise
                if report_iterations is not None:
                    # The backend returns no statistics when it raises: the products it made are the work done.
                    report_iterations(max(products[0] - 1, 0))
                d_c = None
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
