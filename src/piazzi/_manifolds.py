"""Manifolds for the solvers' parameters, in the style of Ceres Solver's ``Manifold``.

A manifold tells a solver how to move on a constrained parameter set. ``plus(x, delta)``
(Ceres's ``Plus``, written x ⊞ δ) moves the point ``x`` by a tangent vector ``delta`` and
returns a point on the manifold again. The solvers then work in tangent coordinates:

- the Jacobian (or gradient) is taken with respect to ``delta`` at ``delta = 0``, by
  autodiff through ``plus``, so a pose stored as a 4 x 4 matrix gives 6 columns, not 16;
- each step is applied as ``x <- plus(x, step)``, so the chart is re-centred at the current
  iterate after every step and never drifts far from it.

Unlike Ceres, the solvers need no ``PlusJacobian`` (autodiff composes through ``plus``) and
no ``Minus`` (steps are already tangent vectors). The built-in manifolds still provide
``minus(y, x)`` (the tangent vector with ``plus(x, minus(y, x)) == y``), to measure errors
between points (for example pose errors) and to check the same invariants as Ceres's
``manifold_test_utils.h``.

Design choices, and how they relate to other libraries:

- Ceres Solver (https://ceres-solver.readthedocs.io/latest/nnls_modeling.html#manifold)
  attaches a ``Manifold`` (``Plus``/``Minus`` and their Jacobians) to each parameter block,
  and builds rigid transforms as a ``ProductManifold`` of a quaternion and a 3-vector; it
  leaves Lie groups such as SE(3) to Sophus. piazzi follows this design: a manifold is a
  retraction passed to the solver, and :class:`Product` combines blocks (for example a pose
  and camera intrinsics). It adds a dedicated :class:`SE3` for convenience, since a pose is
  the common case.
- PyPose (https://github.com/pypose/pypose/tree/main/pypose/lietensor) puts the group in
  the tensor type instead: ``LieTensor`` is a ``torch.Tensor`` subclass (SE3 stored as
  ``[t, q]``), updated by ``X <- Exp(delta) @ X``, with custom autograd functions that pad
  gradients to the 7 stored numbers. piazzi keeps parameters as plain tensors, so any
  PyTorch code (and forward-mode ``torch.func.jacfwd``) works on them unchanged, and the
  group lives only in ``plus``. Its tangent order ``(rho, omega)`` (translation first)
  matches PyPose and Sophus.
- GeoTorch (https://github.com/lezcano/geotorch) constrains ``nn.Module`` weights with
  ``torch.nn.utils.parametrize``: an unconstrained tensor is mapped onto the manifold
  (``matrix_exp`` or Cayley of a skew matrix for SO(n)). It targets first-order optimisers,
  stores SO(3) as a full 3 x 3 raw tensor (a rank-deficient 9-column Jacobian for
  Gauss-Newton) and has no SE(3). piazzi uses a minimal tangent chart instead, re-centred
  at every step, so Gauss-Newton sees exactly the manifold's degrees of freedom.

Two choices matter most in practice for pose problems:

- Which point rotations are about. Ceres's quaternion manifold and PyPose perturb on the
  left (about the world origin); for an object far from the origin a small rotation then
  also moves it a long way, which couples rotation and translation. :class:`SE3` perturbs
  on the right by default and takes a ``pivot`` (as nanodrr does about the isocentre).
- Decoupled vs screw retraction, and SE(3) vs ``Product(SO3, R^3)``. All of these describe
  the same set of poses, so they share minimisers. The decoupled and screw retractions have
  identical derivatives at ``delta = 0`` (``V(0) = I``), so they give the same Gauss-Newton
  step and differ only in the curve along which it is applied. A product with a
  world-frame translation has a Jacobian that differs by an invertible linear map (the
  translation columns are rotated by ``R``); Gauss-Newton steps are invariant to that, but
  Levenberg-Marquardt damping, L-BFGS scaling and ``max_step`` are not. The decoupled update
  (``rho`` added as a body-frame translation) is the simpler default; the true SE(3)
  exponential is available as ``retraction="exp"``.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import cast

import torch

from ._arguments import check_choice
from ._tensors import max_lane, transfer

__all__ = [
    "SE3",
    "SO3",
    "Euclidean",
    "Manifold",
    "Product",
    "Subset",
    "se3_exp",
    "se3_log",
    "so3_exp",
    "so3_hat",
    "so3_log",
]


class Manifold:
    """Base class for manifolds: a parameter set with a retraction ``plus``.

    The solvers take derivatives with respect to a tangent vector ``delta`` at
    ``delta = 0`` and apply each step as ``x <- plus(x, step)``, as Ceres Solver's
    ``Manifold`` does. Subclasses set ``ambient_shape`` and implement :meth:`tangent_size` and
    :meth:`plus`; :meth:`minus` is optional. ``plus`` must be differentiable in forward mode
    (:func:`torch.func.jacfwd`). Points may be passed flattened or in ``ambient_shape``, and
    ``plus`` returns the shape it was given.

    ``plus`` also takes a batch of points: ``delta`` of shape ``(*batch, tangent_size)`` moves ``x`` of shape
    ``(*batch, ambient_size)`` or ``(*batch, *ambient_shape)``, point by point, so a batched solve
    (:func:`piazzi.least_squares_batched`) or :class:`piazzi.ResidualBlocks` moves many points in one call. The
    leading dimensions of ``delta`` say which they are, so a single point is the case of a 1-D ``delta``.
    :meth:`minus` and :meth:`entry_scale`, where a manifold overrides them, take a batch of points of shape
    ``(*batch, *ambient_shape)`` or ``(*batch, ambient_size)`` too (:class:`piazzi.ResidualBlocks` calls them on the
    blocks of a group): the ``ambient_shape`` tells the batch apart from the point, and a manifold without one
    (:class:`piazzi.Euclidean` without a shape) measures a single point in :meth:`minus`.

    Attributes:
        ambient_shape (tuple of int or None): the shape a point is stored in, or ``None`` for
            any shape.
    """

    ambient_shape: tuple[int, ...] | None = None

    @property
    def ambient_size(self) -> int:
        if self.ambient_shape is None:
            raise ValueError(f"{type(self).__name__} has no fixed size; give it a shape")
        return math.prod(self.ambient_shape)

    def _batch_shape(self, x: torch.Tensor) -> tuple[int, ...]:
        """The leading dimensions of ``x``: a point in ``ambient_shape`` or flattened, or a batch of either."""
        shape = cast(tuple[int, ...], self.ambient_shape)  # set by every manifold that calls this
        dims = tuple(x.shape)
        if len(dims) >= len(shape) and dims[len(dims) - len(shape) :] == shape:
            return dims[: len(dims) - len(shape)]
        if dims and dims[-1] == self.ambient_size:
            return dims[:-1]
        if x.numel() == self.ambient_size:
            return ()
        raise ValueError(
            f"{type(self).__name__}: a point has shape {shape} or {self.ambient_size} entries, got shape {dims}"
        )

    def tangent_size(self, x: torch.Tensor) -> int:
        """Number of degrees of freedom at ``x``.

        Args:
            x (Tensor): a point on the manifold.

        Returns:
            int: the length of a tangent vector ``delta`` at ``x``.
        """
        raise NotImplementedError

    def plus(self, x: torch.Tensor, delta: torch.Tensor) -> torch.Tensor:
        """Move ``x`` by a tangent vector (the retraction); a zero vector leaves it unchanged.

        Args:
            x (Tensor): a point on the manifold, flattened or in ``ambient_shape``, or a batch of points of shape
                ``(*batch, ambient_size)`` or ``(*batch, *ambient_shape)``.
            delta (Tensor): a tangent vector of shape ``(tangent_size(x),)``, or one per point, of shape
                ``(*batch, tangent_size(x))``.

        Returns:
            Tensor: the new point or points, with the shape of ``x``.
        """
        raise NotImplementedError

    def minus(self, y: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        """Tangent vector at ``x`` that reaches ``y``: the inverse of :meth:`plus`.

        ``plus(x, minus(y, x)) == y``. Optional: the solvers do not use it, but it measures errors between points. Where
        ``plus`` wraps around (rotations by more than pi), ``minus`` returns the shortest such
        vector.

        Args:
            y (Tensor): the target point, or a batch of points, as ``x``.
            x (Tensor): the base point, or a batch of points, as for :meth:`plus`.

        Returns:
            Tensor: a tangent vector of shape ``(tangent_size(x),)``, or ``(*batch, tangent_size(x))``.
        """
        raise NotImplementedError

    def entry_scale(self, x: torch.Tensor) -> torch.Tensor:
        """The size each entry of the point ``x`` is computed at.

        The solvers treat a change of an entry by a few units in the last place of this size
        as rounding noise, when they decide that a Newton-like step no longer moves ``x``. The
        default, ``|x|``, suits independent coordinates. Structured points override it: the
        entries of a rotation matrix all carry an absolute error of about ``eps``, since its
        rows have norm 1. Optional: override it only for such points.

        Args:
            x (Tensor): a point on the manifold, or a batch of points, as for :meth:`plus`.

        Returns:
            Tensor: non-negative sizes, shaped like ``x``.
        """
        return x.abs()

    def project(self, x: torch.Tensor) -> torch.Tensor:
        """The point of the manifold nearest to ``x``: what the solvers start from when given ``x0 = x``.

        The solvers call it once, on ``x0``, before evaluating anything, so that a starting point that is only roughly
        on the manifold (a rotation rounded in float32 and refined in float64, say) does not make the first step
        jump back onto it, a jump that the step's model does not predict and that does not shrink with the step.
        ``plus`` then keeps the point on the manifold. A point already on it to working precision must come back
        unchanged, bit for bit. Optional: the default returns ``x``, which suits manifolds whose ``plus`` does not
        correct the point (:class:`piazzi.Euclidean`, :class:`piazzi.Subset`).

        Args:
            x (Tensor): a point, flattened or in ``ambient_shape``, or a batch of points of shape
                ``(n, *ambient_shape)``.

        Returns:
            Tensor: the projected point or points, with the shape of ``x``.

        Raises:
            ValueError: if ``x`` cannot be projected (for :class:`piazzi.SO3`, a matrix with a determinant that is not
                positive).
        """
        return x


class Euclidean(Manifold):
    """Plain vector space, with ``plus(x, delta) = x + delta``.

    This is what the solvers do without a manifold.

    Args:
        shape (int or sequence of int, optional): shape of a point. Only needed inside a
            :class:`piazzi.Product`, where each block must have a known size.
            Default: ``None`` (any shape)
    """

    def __init__(self, shape: int | Sequence[int] | None = None):
        self.ambient_shape = None if shape is None else ((shape,) if isinstance(shape, int) else tuple(shape))

    def tangent_size(self, x):
        if self.ambient_shape is not None and x.numel() != self.ambient_size:
            raise ValueError(
                f"Euclidean{self.ambient_shape} has points of {self.ambient_size} entries, got one of {x.numel()}"
            )
        return x.numel()

    def plus(self, x, delta):
        return x + delta.reshape(x.shape)  # entry by entry: a batch is no different

    def minus(self, y, x):
        # Without a shape, a point is the whole of x: a batch needs Euclidean(shape).
        return (y - x).reshape(-1) if self.ambient_shape is None else (y - x).reshape(*self._batch_shape(x), -1)


class Subset(Manifold):
    """A vector with some entries held fixed, like Ceres Solver's ``SubsetManifold``.

    The tangent vector holds the free entries, in order. Inside a :class:`piazzi.Product`
    this fixes part of a block, for example one camera intrinsic.

    Args:
        size (int): number of entries of a point, of shape ``(size,)``.
        constant (sequence of int): indices of the entries held fixed.

    Example::

        >>> M = piazzi.Subset(3, constant=[1])
        >>> M.plus(torch.zeros(3), torch.tensor([1.0, 2.0]))
        tensor([1., 0., 2.])
    """

    def __init__(self, size: int, constant: Sequence[int]):
        constant = list(constant)
        if any(i < 0 for i in constant):
            raise ValueError("constant indices must be greater than or equal to zero")
        if any(i >= size for i in constant):
            raise ValueError(f"constant indices must be less than the size ({size})")
        if len(set(constant)) != len(constant):
            raise ValueError("constant indices contain duplicates")
        self.ambient_shape = (size,)
        self.free = [i for i in range(size) if i not in set(constant)]

    def tangent_size(self, x):
        return len(self.free)

    def plus(self, x, delta):
        free = torch.as_tensor(self.free, dtype=torch.long, device=x.device)
        points = x.reshape(*delta.shape[:-1], self.ambient_size)
        return points.index_add(-1, free, delta.to(x.dtype)).reshape(x.shape)

    def minus(self, y, x):
        return (y - x).reshape(*self._batch_shape(x), self.ambient_size)[..., self.free]


# Taylor coefficients of A = sin(t)/t, B = (1 - cos t)/t^2, C = (t - sin t)/t^3 in powers of t^2.
_SERIES = {
    "A": (1.0, -1 / 6, 1 / 120, -1 / 5040, 1 / 362880),
    "B": (1 / 2, -1 / 24, 1 / 720, -1 / 40320, 1 / 3628800),
    "C": (1 / 6, -1 / 120, 1 / 5040, -1 / 362880, 1 / 39916800),
}
# Below this theta^2 the series are used: their truncation error (theta^10 / 11!) is below
# float64 rounding, and the closed forms (C especially) lose digits to cancellation.
_SMALL_THETA2 = 1e-2


def _horner(coeffs, z):
    out = torch.full_like(z, coeffs[-1])
    for c in reversed(coeffs[:-1]):
        out = out * z + c
    return out


def _exp_coeffs(omega: torch.Tensor):
    """``A, B, C`` of the SO(3)/SE(3) exponential for rotation vectors (..., 3), shaped (..., 1, 1).

    Both branches are evaluated with a safe angle, so values and derivatives (forward and
    reverse mode) are finite at ``omega = 0``.
    """
    # keepdim: in torch.func forward-mode AD (jvp, jacfwd; torch 2.15), a 0-dim float32 tensor
    # combined with a Python scalar gets a float64 tangent, which then breaks matmuls with float32
    # tensors (https://github.com/pytorch/pytorch/issues/207479). Remove once that is fixed.
    theta2 = (omega * omega).sum(-1, keepdim=True)
    small = theta2 < _SMALL_THETA2
    theta2_safe = torch.where(small, torch.ones_like(theta2), theta2)
    theta = theta2_safe.sqrt()
    sin_t = torch.sin(theta)
    half = torch.sin(0.5 * theta)
    A = torch.where(small, _horner(_SERIES["A"], theta2), sin_t / theta)
    B = torch.where(small, _horner(_SERIES["B"], theta2), 2 * half * half / theta2_safe)
    C = torch.where(small, _horner(_SERIES["C"], theta2), (theta - sin_t) / (theta2_safe * theta))
    return A[..., None], B[..., None], C[..., None]


def so3_hat(omega: torch.Tensor) -> torch.Tensor:
    """Skew-symmetric (cross-product) matrix of a vector, with ``hat(w) @ v == cross(w, v)``.

    Args:
        omega (Tensor): vectors of shape ``(..., 3)``.

    Returns:
        Tensor: skew-symmetric matrices of shape ``(..., 3, 3)``.
    """
    x, y, z = omega.unbind(-1)
    o = torch.zeros_like(x)
    return torch.stack([o, -z, y, z, o, -x, -y, x, o], -1).reshape(*omega.shape[:-1], 3, 3)


def so3_exp(omega: torch.Tensor) -> torch.Tensor:
    """SO(3) exponential: the rotation matrix of a rotation vector (Rodrigues' formula).

    Values and derivatives (forward and reverse mode) are finite everywhere, including at
    ``omega = 0``.

    Args:
        omega (Tensor): rotation vectors (axis times angle, in radians) of shape ``(..., 3)``.

    Returns:
        Tensor: rotation matrices of shape ``(..., 3, 3)``.

    Example::

        >>> R = piazzi.so3_exp(torch.tensor([0.0, 0.0, torch.pi / 2]))  # a quarter turn about z
        >>> torch.allclose(R @ torch.tensor([1.0, 0.0, 0.0]), torch.tensor([0.0, 1.0, 0.0]), atol=1e-6)
        True
    """
    A, B, _ = _exp_coeffs(omega)
    K = so3_hat(omega)
    eye = torch.eye(3, dtype=omega.dtype, device=omega.device)
    return eye + A * K + B * (K @ K)


def _orthonormalise(M: torch.Tensor, R: torch.Tensor) -> torch.Tensor:
    """One Newton-Schulz step of the polar decomposition: pulls a nearly orthogonal ``M`` back onto SO(3).

    ``1.5 M - 0.5 M M^T M``, computed as ``M - 0.5 M (M^T M - I)``: the correction is then computed from a small matrix,
    almost without rounding, and the step moves a rotation by at most half an ulp of jitter (2 ulps in the first
    form, enough to make float32 runs on MPS noisier near convergence). If ``M = Q (I + E)`` with ``Q`` orthogonal
    and ``E`` small and symmetric, the result is ``Q (I - 1.5 E^2 + O(E^3))``: the error is squared, so applied
    after every update it keeps a rotation orthogonal to working precision instead of letting rounding errors
    accumulate. At an orthogonal ``M`` its derivative is the orthogonal projection onto the tangent space (it keeps
    ``M S`` for skew ``S`` and removes ``M Y`` for symmetric ``Y``), so the derivative of ``plus`` at ``delta = 0``
    is unchanged. It commutes with rotations on either side and keeps the sign of the determinant. Unlike an SVD it
    has finite forward-mode derivatives at a rotation (whose singular values are all 1), no branches and no host
    sync, and costs two ``(3, 3)`` products. It converges only for singular values in ``(0, sqrt(3))``, so it is a
    correction for rounding, not a projection of arbitrary matrices.

    The step is not a fixed point to the last bit: applied to a rotation it may change it by up to half a unit in
    the last place. The solvers recognise a step that does not move ``x`` by ``torch.equal(plus(x, d), x)``, so ``M`` is
    returned unchanged when it equals ``R``, the rotation it was composed from (``plus(x, 0)`` is then ``x`` exactly).
    The choice is made with :func:`torch.where`, without a host sync and inside :func:`torch.vmap`; the derivative
    flows through ``M`` in both branches, and both have the same derivative at ``delta = 0``.
    """
    corrected = M - 0.5 * M @ (M.mT @ M - torch.eye(3, dtype=M.dtype, device=M.device))
    unchanged = (M == R).all(dim=-1, keepdim=True).all(dim=-2, keepdim=True)
    return torch.where(unchanged, M, corrected)


def _cross(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    ax, ay, az = a.unbind(-1)
    bx, by, bz = b.unbind(-1)
    return torch.stack([ay * bz - az * by, az * bx - ax * bz, ax * by - ay * bx], -1)


# A rotation is returned unchanged by _project_rotations when max abs(M^T M - I) is within this many eps: the
# Newton-Schulz step of plus then moves it by about half that, well below the solvers' resolution (RESOLUTION_ULPS).
_ORTHOGONAL_ULPS = 8
_POLAR_MAX_ITER = 30


def _project_rotations(M: torch.Tensor) -> torch.Tensor:
    """The nearest rotations (polar factors) of ``(n, 3, 3)`` matrices with positive determinants.

    Newton's iteration for the polar decomposition, ``X <- (g X + (g X)^-T) / 2``, with the determinant scaling
    ``g = abs(det X)^(-1/3)`` (Higham, *Functions of Matrices*, 2008, section 8.6): it converges quadratically from any
    nonsingular matrix, here in a few iterations. ``X^-T`` comes from cross products of the columns, so there is no
    inverse, SVD or float64 (MPS has neither float64 nor an SVD). Matrices already orthogonal to
    ``_ORTHOGONAL_ULPS`` eps come back unchanged. Runs once per solve (it syncs to test convergence).
    """
    eps = torch.finfo(M.dtype).eps
    if M.numel() == 0:
        return M
    if not bool(torch.isfinite(M).all()):
        raise ValueError("a rotation of x0 is not finite")
    c1, c2, c3 = M.unbind(-1)
    if not bool(((c1 * _cross(c2, c3)).sum(-1) > 0).all()):
        raise ValueError("a rotation of x0 has a determinant that is not positive: it is not near a rotation")
    eye = torch.eye(3, dtype=M.dtype, device=M.device)
    ok = (M.mT @ M - eye).abs().amax((-2, -1)) <= _ORTHOGONAL_ULPS * eps
    X = M
    for _ in range(_POLAR_MAX_ITER):
        c1, c2, c3 = X.unbind(-1)
        cof = torch.stack([_cross(c2, c3), _cross(c3, c1), _cross(c1, c2)], -1)  # det(X) X^-T
        det = (c1 * cof[..., 0]).sum(-1)[..., None, None]
        g = det.abs().pow(-1 / 3)
        X_new = 0.5 * (g * X + cof / (g * det))
        moved = (X_new - X).abs().max().item()
        X = X_new
        if moved <= 4 * eps:
            break
    return torch.where(ok[..., None, None], M, X)


def _se3_exp_parts(xi: torch.Tensor, screw: bool):
    rho, omega = xi[..., :3], xi[..., 3:]
    A, B, C = _exp_coeffs(omega)
    K = so3_hat(omega)
    K2 = K @ K
    eye = torch.eye(3, dtype=xi.dtype, device=xi.device)
    R = eye + A * K + B * K2
    t = ((eye + B * K + C * K2) @ rho[..., None])[..., 0] if screw else rho
    return R, t


def _vee(M):
    return torch.stack([M[..., 2, 1], M[..., 0, 2], M[..., 1, 0]], -1)


# Taylor coefficients of asin(s)/s in powers of s^2: theta/sin(theta) as a function of sin^2.
_ASIN_SERIES = (1.0, 1 / 6, 3 / 40, 5 / 112, 35 / 1152, 63 / 2816)
_SMALL_SIN2 = 1e-3


def so3_log(R: torch.Tensor) -> torch.Tensor:
    """SO(3) logarithm: the rotation vector of a rotation matrix; inverts :func:`piazzi.so3_exp`.

    Three branches, all evaluated with safe inputs so derivatives stay finite: a series
    near the identity, ``theta / sin(theta) * vee(R - R^T) / 2`` for moderate angles, and,
    for angles above ``2 pi / 3`` (where ``sin`` loses precision), the axis from the
    symmetric part ``(R + R^T) / 2 - cos(theta) I = (1 - cos(theta)) a a^T``.

    Args:
        R (Tensor): rotation matrices of shape ``(..., 3, 3)``.

    Returns:
        Tensor: rotation vectors of shape ``(..., 3)``, with angle in ``[0, pi]``.

    Example::

        >>> omega = torch.tensor([0.1, -0.2, 0.3], dtype=torch.float64)
        >>> torch.allclose(piazzi.so3_log(piazzi.so3_exp(omega)), omega)
        True
    """
    eye = torch.eye(3, dtype=R.dtype, device=R.device)
    v = 0.5 * _vee(R - R.mT)  # sin(theta) * axis
    cos = ((R.diagonal(dim1=-2, dim2=-1).sum(-1, keepdim=True) - 1) / 2).clamp(-1, 1)
    s2 = (v * v).sum(-1, keepdim=True)
    small = (s2 < _SMALL_SIN2) & (cos > 0)
    near_pi = cos < -0.5
    # Moderate angles (and the series near zero).
    s2_safe = torch.where(small | near_pi, torch.ones_like(s2), s2)
    sin = s2_safe.sqrt()
    factor = torch.where(small, _horner(_ASIN_SERIES, s2), torch.atan2(sin, cos) / sin)
    generic = factor * v
    # Near pi.
    one_minus_cos = torch.where(near_pi, 1 - cos, torch.ones_like(cos))
    S = (0.5 * (R + R.mT) - cos[..., None] * eye) / one_minus_cos[..., None]
    diag = S.diagonal(dim1=-2, dim2=-1)
    k = diag.argmax(-1, keepdim=True)
    col = torch.take_along_dim(S, k[..., None, :], dim=-1)[..., 0]  # a * a_k
    a_k = torch.take_along_dim(diag, k, dim=-1).clamp(min=torch.finfo(R.dtype).tiny).sqrt()
    axis = col / a_k
    axis = torch.where((axis * v).sum(-1, keepdim=True) < 0, -axis, axis)
    # Floor before the square root: at an exact half-turn s2 = 0, and sqrt's derivative there is
    # infinite, which would make the derivatives of so3_log (and se3_log) non-finite.
    sin_pi = torch.where(near_pi, s2, torch.ones_like(s2)).clamp(min=torch.finfo(R.dtype).tiny).sqrt()
    theta_pi = torch.where(near_pi, torch.atan2(sin_pi, cos), torch.zeros_like(cos))
    return torch.where(near_pi, theta_pi * axis, generic)


def _se3_V(omega):
    _, B, C = _exp_coeffs(omega)
    K = so3_hat(omega)
    return torch.eye(3, dtype=omega.dtype, device=omega.device) + B * K + C * (K @ K)


def se3_log(T: torch.Tensor) -> torch.Tensor:
    """SE(3) logarithm: the twist of a rigid transform; inverts :func:`piazzi.se3_exp`.

    Args:
        T (Tensor): rigid transforms ``[[R, t], [0, 1]]`` of shape ``(..., 4, 4)``.

    Returns:
        Tensor: twists ``(rho, omega)`` of shape ``(..., 6)``, translation part first.
    """
    omega = so3_log(T[..., :3, :3])
    rho = torch.linalg.solve(_se3_V(omega), T[..., :3, 3:])[..., 0]
    return torch.cat([rho, omega], -1)


def _apply(M: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """``M @ v`` for matrices ``(..., 3, 3)`` and vectors ``(..., 3)``, broadcast over the leading dimensions."""
    return M @ v if M.dim() == 2 and v.dim() == 1 else (M @ v[..., None])[..., 0]


def _rigid_inv(T):
    Rt = T[..., :3, :3].mT
    return _make_se3(Rt, -_apply(Rt, T[..., :3, 3]))


def _make_se3(R, t):
    top = torch.cat([R, t[..., None]], -1)
    bottom = torch.zeros(*R.shape[:-2], 1, 4, dtype=R.dtype, device=R.device)
    bottom[..., 0, 3] = 1
    return torch.cat([top, bottom], -2)


def se3_exp(xi: torch.Tensor) -> torch.Tensor:
    """SE(3) exponential: the rigid transform of a twist.

    The rotation is ``so3_exp(omega)`` and the translation ``V(omega) @ rho`` (a screw
    motion), as in Sophus and PyPose.

    Args:
        xi (Tensor): twists ``(rho, omega)`` of shape ``(..., 6)``, translation part first.

    Returns:
        Tensor: rigid transforms ``[[R, t], [0, 1]]`` of shape ``(..., 4, 4)``.

    Example::

        >>> xi = torch.tensor([0.1, 0.2, 0.3, 0.0, 0.0, 0.5], dtype=torch.float64)
        >>> torch.allclose(piazzi.se3_log(piazzi.se3_exp(xi)), xi)
        True
    """
    return _make_se3(*_se3_exp_parts(xi, screw=True))


class SO3(Manifold):
    """Rotations, stored as ``(3, 3)`` matrices, with 3 degrees of freedom.

    ``plus`` composes the rotation with ``so3_exp(delta)`` and then applies one Newton-Schulz step of the polar
    decomposition, ``R <- R - 0.5 R (R^T R - I)``, so that rounding errors do not accumulate over the updates: the
    result stays orthogonal to working precision however many times ``plus`` is called, in float32 as in float64.
    The step does not change the derivative of ``plus`` at ``delta = 0``. It only corrects rounding errors, so the
    solvers first move ``x0`` to the nearest rotation with :meth:`project` (a float32 rotation refined in float64,
    for example, is only orthogonal to about ``1e-7``); a rotation that is orthogonal to working precision is left
    unchanged.

    Args:
        side (str, optional): ``"right"`` gives ``plus(R, w) = R @ so3_exp(w)``, a rotation
            in the body frame. ``"left"`` gives ``so3_exp(w) @ R``, a rotation in the world
            frame (the convention of Ceres Solver's ``QuaternionManifold`` and PyPose).
            Default: ``"right"``
    """

    ambient_shape = (3, 3)

    def __init__(self, side: str = "right"):
        check_choice("side", side, ("right", "left"))
        self.side = side

    def tangent_size(self, x):
        return 3

    def plus(self, x, delta):
        R, dR = x.reshape(*delta.shape[:-1], 3, 3), so3_exp(delta)
        return _orthonormalise(R @ dR if self.side == "right" else dR @ R, R).reshape(x.shape)

    def minus(self, y, x):
        batch = self._batch_shape(x)
        Rx, Ry = x.reshape(*batch, 3, 3), y.reshape(*batch, 3, 3)
        return so3_log(Rx.mT @ Ry if self.side == "right" else Ry @ Rx.mT)

    def project(self, x):
        """The nearest rotation (the polar factor), or ``x`` itself if it is orthogonal to working precision.

        Raises:
            ValueError: if a matrix is not finite or its determinant is not positive.
        """
        return _project_rotations(x.reshape(-1, 3, 3)).reshape(x.shape)

    def entry_scale(self, x):
        return torch.ones_like(x)  # rows of norm 1


class SE3(Manifold):
    """Rigid transforms, stored as ``(4, 4)`` matrices ``[[R, t], [0, 1]]``, with 6 degrees of freedom.

    The tangent vector is ``delta = (rho, omega)``: translation first, then a rotation
    vector, as in Sophus and PyPose. It builds an increment
    ``D = [[so3_exp(omega), u], [0, 1]]``. As in :class:`piazzi.SO3`, the rotation block of the result is
    re-orthonormalised by one Newton-Schulz step, so that rounding errors do not accumulate over the updates.

    Args:
        side (str, optional): ``"right"`` composes ``T @ D``: the increment is expressed in
            the body frame (the frame ``T`` maps from). ``"left"`` composes ``D @ T``, in the
            world frame. Default: ``"right"``
        retraction (str, optional): ``"decoupled"`` uses ``u = rho``, so rotation and
            translation update independently. ``"exp"`` uses the true SE(3) exponential,
            ``u = V(omega) @ rho`` (a screw motion). Both give the same Jacobian at
            ``delta = 0`` and the same Gauss-Newton step; they differ only at second order.
            Default: ``"decoupled"``
        pivot (Tensor or sequence of float, optional): a point ``c`` of shape ``(3,)`` that
            ``omega`` rotates about, in the frame of the increment (the body frame for
            ``side="right"``). The increment becomes ``C @ D @ C^-1``, with ``C`` the
            translation by ``c``. For registration, put it at the centre of the object (the
            isocentre): rotating about a far-away origin couples rotation and translation
            and slows convergence. Default: ``None`` (the origin)

    Example::

        >>> P = torch.randn(10, 3, dtype=torch.float64, generator=torch.Generator().manual_seed(0))
        >>> T_true = piazzi.se3_exp(torch.tensor([0.5, -0.2, 0.1, 0.1, 0.2, -0.3], dtype=torch.float64))
        >>> Q = P @ T_true[:3, :3].T + T_true[:3, 3]
        >>> res = piazzi.least_squares(
        ...     lambda T: P @ T[:3, :3].T + T[:3, 3] - Q,
        ...     torch.eye(4, dtype=torch.float64),
        ...     manifold=piazzi.SE3(pivot=P.mean(0)),
        ... )
        >>> torch.allclose(res.x, T_true)
        True
    """

    ambient_shape = (4, 4)

    def __init__(self, side: str = "right", retraction: str = "decoupled", pivot=None):
        check_choice("side", side, ("right", "left"))
        check_choice("retraction", retraction, ("decoupled", "exp"))
        self.side, self.retraction = side, retraction
        self.pivot = None if pivot is None else torch.as_tensor(pivot).reshape(3)

    def tangent_size(self, x):
        return 6

    def plus(self, x, delta):
        T = x.reshape(*delta.shape[:-1], 4, 4)
        dR, dt = _se3_exp_parts(delta, screw=self.retraction == "exp")
        if self.pivot is not None:
            c = self.pivot.to(dtype=x.dtype, device=x.device)
            dt = dt + c - _apply(dR, c)
        R, t = T[..., :3, :3], T[..., :3, 3]
        if self.side == "right":
            R_new, t_new = R @ dR, _apply(R, dt) + t
        else:
            R_new, t_new = dR @ R, _apply(dR, t) + dt
        R_new = _orthonormalise(R_new, R)
        return torch.cat([torch.cat([R_new, t_new[..., None]], -1), T[..., 3:, :]], -2).reshape(x.shape)

    def minus(self, y, x):
        batch = self._batch_shape(x)
        Tx, Ty = x.reshape(*batch, 4, 4), y.reshape(*batch, 4, 4)
        inc = _rigid_inv(Tx) @ Ty if self.side == "right" else Ty @ _rigid_inv(Tx)
        dR, dt = inc[..., :3, :3], inc[..., :3, 3]
        omega = so3_log(dR)
        if self.pivot is not None:
            c = self.pivot.to(dtype=x.dtype, device=x.device)
            dt = dt - c + _apply(dR, c)
        if self.retraction == "exp":
            dt = torch.linalg.solve(_se3_V(omega), dt[..., None])[..., 0]
        return torch.cat([dt, omega], -1)

    def project(self, x):
        """``x`` with its rotation block replaced by the nearest rotation and its last row by ``[0, 0, 0, 1]``.

        A rotation block that is orthogonal to working precision, and a last row that is already ``[0, 0, 0, 1]``, are
        left unchanged.

        Raises:
            ValueError: if a rotation block is not finite or its determinant is not positive.
        """
        T = x.reshape(-1, 4, 4)
        R = _project_rotations(T[:, :3, :3])
        last = torch.zeros_like(T[:, 3:])
        last[..., 3] = 1
        return torch.cat([torch.cat([R, T[:, :3, 3:]], -1), last], -2).reshape(x.shape)

    def entry_scale(self, x):
        # Rotation entries (and the constant bottom row) at 1; the translation at the size of
        # the vectors it is computed from: t itself, and the pivot it rotates about.
        batch = self._batch_shape(x)
        scale = torch.ones_like(x).reshape(*batch, 4, 4)
        size = x.reshape(*batch, 4, 4)[..., :3, 3].norm(dim=-1, keepdim=True)
        if self.pivot is not None:
            size = torch.maximum(size, self.pivot.to(dtype=x.dtype, device=x.device).norm())
        scale[..., :3, 3] = size
        return scale.reshape(x.shape)


class Product(Manifold):
    """Cartesian product of manifolds, stored as one flat vector with the blocks concatenated.

    Use :meth:`join` to build ``x0`` and :meth:`split` inside the objective to unpack ``x``,
    for example a pose plus camera intrinsics.

    Args:
        *manifolds (Manifold): the factors. Each needs a fixed ``ambient_shape`` (give
            :class:`piazzi.Euclidean` a shape).

    Example::

        >>> M = piazzi.Product(piazzi.SE3(), piazzi.Euclidean(1))
        >>> x0 = M.join(torch.eye(4), torch.ones(1))
        >>> x0.shape
        torch.Size([17])
        >>> pose, scale = M.split(x0)
        >>> pose.shape, scale.shape
        (torch.Size([4, 4]), torch.Size([1]))
    """

    def __init__(self, *manifolds: Manifold):
        if not manifolds:
            raise ValueError("Product needs at least one manifold")
        self.manifolds = manifolds
        self.sizes = [m.ambient_size for m in manifolds]
        self.ambient_shape = (sum(self.sizes),)

    def tangent_size(self, x):
        return sum(m.tangent_size(b) for m, b in zip(self.manifolds, self._blocks(x), strict=True))

    def _blocks(self, x):
        return x.reshape(-1).split(self.sizes)

    def split(self, x: torch.Tensor) -> list[torch.Tensor]:
        """Unpack a flat point into its blocks.

        Args:
            x (Tensor): a point of shape ``ambient_shape``.

        Returns:
            list of Tensor: one block per factor, each in its factor's ``ambient_shape``.
        """
        # Every factor has a fixed ambient_shape: __init__ checks it (ambient_size).
        shapes = [cast(tuple[int, ...], m.ambient_shape) for m in self.manifolds]
        return [b.reshape(s) for s, b in zip(shapes, self._blocks(x), strict=True)]

    def join(self, *blocks: torch.Tensor) -> torch.Tensor:
        """Pack one block per factor into a flat point.

        Args:
            *blocks (Tensor): one block per factor, of any shape with the factor's number of
                elements.

        Returns:
            Tensor: the flat point, of shape ``ambient_shape``.
        """
        if len(blocks) != len(self.manifolds):
            raise ValueError(f"expected {len(self.manifolds)} blocks, got {len(blocks)}")
        for m, b, n in zip(self.manifolds, blocks, self.sizes, strict=True):
            if b.numel() != n:
                raise ValueError(f"block for {type(m).__name__} has {b.numel()} elements, expected {n}")
        return torch.cat([b.reshape(-1) for b in blocks])

    def _batched_blocks(self, x, batch):
        return x.reshape(*batch, self.ambient_size).split(self.sizes, dim=-1)

    def _tangent_sizes(self, blocks):
        """The tangent size of one point of each factor, from blocks of shape ``(*batch, size)``."""

        def one(b, n):
            return b.reshape(-1, n)[0] if b.numel() else b.new_zeros(n)

        return [m.tangent_size(one(b, n)) for m, b, n in zip(self.manifolds, blocks, self.sizes, strict=True)]

    def plus(self, x, delta):
        batch = delta.shape[:-1]
        blocks = self._batched_blocks(x, batch)
        deltas = delta.split(self._tangent_sizes(blocks), dim=-1)
        out = [m.plus(b, d) for m, b, d in zip(self.manifolds, blocks, deltas, strict=True)]
        return torch.cat(out, -1).reshape(x.shape)

    def minus(self, y, x):
        batch = self._batch_shape(x)
        pairs = zip(self.manifolds, self._batched_blocks(y, batch), self._batched_blocks(x, batch), strict=True)
        return torch.cat([m.minus(by, bx).reshape(*batch, -1) for m, by, bx in pairs], -1)

    def project(self, x):
        # x is one flat point or a batch (n, ambient_size): project each factor's block over the batch.
        points = x.reshape(-1, self.ambient_size)
        shapes = [cast(tuple[int, ...], m.ambient_shape) for m in self.manifolds]  # fixed: checked in __init__
        blocks = points.split(self.sizes, dim=-1)
        out = [
            m.project(b.reshape(-1, *s)).reshape(b.shape)
            for m, b, s in zip(self.manifolds, blocks, shapes, strict=True)
        ]
        return torch.cat(out, -1).reshape(x.shape)

    def entry_scale(self, x):
        batch = self._batch_shape(x)
        blocks = zip(self.manifolds, self._batched_blocks(x, batch), strict=True)
        return torch.cat([m.entry_scale(b).reshape(*batch, -1) for m, b in blocks], -1).reshape(x.shape)


XScale = float | torch.Tensor | Sequence[float]
"""The type of ``x_scale``: a float, or one entry per variable (per tangent coordinate with a manifold)."""


def rescales_vectors(manifold: Manifold | None) -> bool:
    """Whether ``manifold`` is plain vectors, or what ``x_scale`` makes of them: ``plus(x, s) = x + scale * s``.

    The bounded solvers take such a manifold: their iterates stay in ``x``, where the bounds are, and only the step and
    the gradient are in the scaled coordinates.
    """
    if type(manifold) is Euclidean:  # plain vectors, with a scale of 1
        return True
    return isinstance(manifold, (Scaled, JacobianScaled)) and type(manifold.manifold) is Euclidean


def coordinate_scale(manifold: Manifold, x: torch.Tensor, like: torch.Tensor) -> torch.Tensor:
    """The scale of each coordinate at ``x`` of a manifold for which :func:`rescales_vectors` holds, shaped ``(n,)``.

    In the dtype and on the device of ``like``. For ``x_scale="jac"``, the scale of the model at ``x``, which the system
    has been evaluated at; ``x`` becomes the point that the next steps start from, as with :meth:`JacobianScaled.plus`,
    so that the scale of their trial points is at least that of ``x``. Call it from the solver's current point.
    """
    n = x.numel()
    probe = x.detach().reshape(-1)  # on the side of x: the scale is cast there, then moved (MPS has no float64)
    if type(manifold) is Euclidean:
        scale = torch.ones_like(probe)
    elif isinstance(manifold, JacobianScaled):
        scale = manifold._scale_at(x, probe)
    else:
        assert isinstance(manifold, Scaled)  # rescales_vectors holds
        scale = manifold.scale_for(x, probe)
    scale = scale.expand(n) if scale.ndim == 0 else scale.reshape(n)
    return transfer(scale, like.device, like.dtype).clone()


def point_size(manifold: Manifold | None, x: torch.Tensor, *, batch: bool = False) -> torch.Tensor:
    """The largest entry of ``x`` in magnitude, on the CPU in float64: the size that Gauss-Newton's step cap follows.

    With the numbers of an ``x_scale`` on plain vectors, of ``x / x_scale``, the coordinates that the steps are in.
    Otherwise, of the stored point: the tangent coordinates of a manifold are those of a step and give the point no
    size, and ``x_scale="jac"`` measures the coordinates in the units of the residuals. ``x`` is one point, or with
    ``batch`` one per row (``(B, N)``).
    """
    flat = x if batch else x.reshape(-1)
    if isinstance(manifold, Scaled) and rescales_vectors(manifold):
        flat = flat / manifold.scale_for(x, flat)
    return max_lane(flat)


def step_units(manifold: Manifold | None, x: torch.Tensor, step: torch.Tensor) -> torch.Tensor | None:
    """What a unit of each coordinate of ``step`` is, in the units that :func:`point_size` measures ``x`` in.

    The scale of the tangent coordinates for ``x_scale="jac"``, and for the numbers of an ``x_scale`` on a manifold;
    None where the step is in those units already. Shaped to multiply ``step``, a tangent vector (or one per row).
    """
    if isinstance(manifold, JacobianScaled):
        return manifold._scale_at(x, step, moving=False)
    if isinstance(manifold, Scaled) and not rescales_vectors(manifold):
        return manifold.scale_for(x, step)
    return None


def vector_scale(x_scale: XScale, like: torch.Tensor) -> torch.Tensor:
    """``x_scale`` for the plain vector ``like`` (``(n,)``), validated (positive and finite) and sized.

    A tensor in the dtype and on the device of ``like``: zero-dimensional for a scalar ``x_scale``, else of ``n``
    entries.
    """
    return Scaled(Euclidean(), x_scale).scale_for(like, like)


def unscaled_gradient(manifold: Manifold | None, x: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
    """A gradient ``g`` in the tangent coordinates of ``x_scale``, shaped ``(..., t)``, in the manifold's own units.

    With ``x_scale`` the solver's gradient is ``x_scale`` times the gradient with respect to the manifold's own tangent
    coordinates; without it, ``g`` is returned as it is.
    """
    return g if not isinstance(manifold, Scaled) else g / manifold.scale_for(x, g)


def scaled_manifold(manifold: Manifold | None, x_scale: XScale | None) -> Manifold | None:
    """The manifold for ``x_scale=``: ``manifold`` (or plain vectors) with scaled tangent coordinates."""
    return manifold if x_scale is None else Scaled(Euclidean() if manifold is None else manifold, x_scale)


class Scaled(Manifold):
    """Another manifold with its tangent coordinates rescaled: ``plus(x, y) = manifold.plus(x, scale * y)``.

    What the ``x_scale`` argument of :func:`piazzi.least_squares`, :func:`piazzi.lbfgs`, :func:`piazzi.minimize` and
    :func:`piazzi.finite_difference` builds; an internal class, not exported. For a :class:`piazzi.Product`, ``x_scale``
    has one entry per tangent coordinate of all the blocks, in order.

    The solvers work in the tangent coordinates ``y``, and several of their ingredients depend on how those are scaled:
    the identity Hessian that L-BFGS starts from, the identity damping of Levenberg-Marquardt, ``max_step`` and
    ``step_tol``, and the step of :func:`piazzi.finite_difference`. The solution does not change, only the path to it.
    The stopping tolerances that look at the gradient or the step of the tangent coordinates (``gtol``, ``step_tol``)
    are measured in the scaled coordinates too.

    Args:
        manifold (Manifold): the manifold to rescale. Its ``ambient_shape`` is kept.
        scale (float or Tensor): the size, in the manifold's own tangent units, of a unit change of each coordinate: a
            float for all of them, or a tensor of shape ``(tangent_size,)``. Entries must be positive and finite. It is
            cast to the dtype and device of the tangent vector when used.
    """

    def __init__(self, manifold: Manifold, scale: XScale):
        if isinstance(scale, str):
            raise ValueError(
                f"x_scale must be a number or an array of numbers, got {scale!r}; "
                "x_scale='jac' is supported by least_squares and least_squares_system with method 'lm', 'gn' or "
                "'dogleg'; damping='marquardt' is the nearest thing elsewhere"
            )
        if isinstance(scale, torch.Tensor):
            scale = scale.detach().clone()  # the solver keeps it for the whole run: no aliasing of the caller's tensor
        else:
            scale = torch.as_tensor(scale, dtype=torch.float64)  # not float32: 0.1 or 1e50 must survive in float64
        if not scale.is_floating_point():
            scale = scale.to(torch.get_default_dtype())
        if scale.ndim > 1:
            raise ValueError(f"scale must be a float or a vector, got shape {tuple(scale.shape)}")
        if not bool(((scale > 0) & torch.isfinite(scale)).all()):
            raise ValueError("scale must be positive and finite")
        self.manifold = manifold
        self.scale = scale
        self.ambient_shape = manifold.ambient_shape

    def scale_for(self, x: torch.Tensor, like: torch.Tensor) -> torch.Tensor:
        """The scale in the dtype and on the device of ``like``, a tangent vector (or a batch of them, ``(..., t)``).

        For the solvers that work in the scaled coordinates (``x_scale``); :func:`vector_scale` validates and sizes an
        ``x_scale`` for plain vectors.
        """
        scale = transfer(self.scale, like.device, like.dtype)  # not one .to(): MPS has no float64
        if scale.ndim == 1 and scale.numel() != like.shape[-1]:
            raise ValueError(f"scale has {scale.numel()} entries, the tangent space has {like.shape[-1]}")
        return scale

    def tangent_size(self, x):
        return self.manifold.tangent_size(x)

    def plus(self, x, delta):
        return self.manifold.plus(x, self.scale_for(x, delta) * delta)

    def minus(self, y, x):
        delta = self.manifold.minus(y, x)
        return delta / self.scale_for(x, delta)

    def project(self, x):
        return self.manifold.project(x)

    def entry_scale(self, x):
        return self.manifold.entry_scale(x)


class JacobianScaled(Manifold):
    """Another manifold with tangent coordinates scaled by the Jacobian's column norms, as ``x_scale="jac"`` in SciPy.

    What ``x_scale="jac"`` of :func:`piazzi.least_squares` and :func:`piazzi.least_squares_system` builds; an internal
    class, not exported. ``plus(x, y) = manifold.plus(x, scale * y)`` with ``1 / scale = max(||J_i||)`` over the points
    the run has evaluated, as SciPy's ``trf``, ``dogbox`` and MINPACK's ``lm`` do: the scale only grows (a column of
    zeros counts as 1 at the first point). Its value is a function of the point: :meth:`observe` records, at each
    point the system is evaluated at, the scale of the coordinates that the model there is expressed in, and
    :meth:`plus` applies the scale of the point it moves from. A trial that is rejected thus leaves the coordinates of
    the current model as they were, with no signal from the solver, and an accepted one changes them from its own
    point on. The step that the solver takes from a point is always in that point's coordinates.

    Only a few points are remembered: the latest ones, and the point that the last step moved from (the solver's
    current point), which stays however many rejected trials are evaluated from it. A step from a point that was
    never evaluated raises a :class:`ValueError`. Its scale belongs to one run, so it moves one point at a time: it
    takes no batch.
    """

    _KEEP = 4

    def __init__(self, manifold: Manifold):
        self.manifold = manifold
        self.ambient_shape = manifold.ambient_shape
        self._points: list[tuple[torch.Tensor, torch.Tensor]] = []  # (flat point, 1 / scale), the latest last
        self._base: torch.Tensor | None = None  # 1 / scale at the point that the last step started from
        self._current: tuple[torch.Tensor, torch.Tensor] | None = None  # that point and its 1 / scale

    def _lookup(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor] | None:
        """The remembered ``(point, 1 / scale)`` of ``x``, or ``None`` before the first evaluation."""
        flat = x.detach().reshape(-1)
        entries = self._points if self._current is None else [*self._points, self._current]
        for entry in reversed(entries):
            point = entry[0]
            if point.dtype == flat.dtype and point.shape == flat.shape and torch.equal(point, flat):
                return entry
        if entries:
            raise ValueError("x_scale='jac': a step from a point that the system was not evaluated at")
        return None

    def observe(self, x: torch.Tensor, model) -> torch.Tensor:
        """Record the scale at ``x``, whose ``model`` is in the plain coordinates, and return ``scale``.

        ``1 / scale`` is the larger of the column norms of the model's Jacobian (``sqrt(diag(H))``) and of the
        scale at the point that the last step started from (none at the first point, where a zero norm counts
        as 1). A non-finite norm, which the solver will refuse, keeps the previous scale.
        """
        norms = model.diag().sqrt()
        base = self._base
        if base is None:
            inverse = torch.where(norms > 0, norms, torch.ones_like(norms))
        else:
            inverse = torch.maximum(norms, base.to(dtype=norms.dtype, device=norms.device))
        if not bool(torch.isfinite(inverse).all()):
            inverse = torch.ones_like(norms) if base is None else base.to(dtype=norms.dtype, device=norms.device)
        flat = x.detach().reshape(-1).clone()
        self._points = [*self._points, (flat, inverse)][-self._KEEP :]
        return 1 / inverse

    def _scale_at(self, x: torch.Tensor, like: torch.Tensor, *, moving: bool = True) -> torch.Tensor:
        """``scale`` at ``x``; with ``moving``, ``x`` becomes the point that the next evaluation is a trial from."""
        entry = self._lookup(x)
        if entry is None:
            return torch.ones_like(like)
        if moving:
            self._current = entry
            self._base = entry[1]
        return 1 / transfer(entry[1], like.device, like.dtype)  # not one .to(): MPS has no float64

    def tangent_size(self, x):
        return self.manifold.tangent_size(x)

    def plus(self, x, delta):
        delta = delta.reshape(-1)
        return self.manifold.plus(x, self._scale_at(x, delta) * delta)

    def minus(self, y, x):
        delta = self.manifold.minus(y, x)
        return delta / self._scale_at(x, delta, moving=False)

    def project(self, x):
        return self.manifold.project(x)

    def entry_scale(self, x):
        return self.manifold.entry_scale(x)
