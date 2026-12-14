"""NiftyMIC's slice-to-volume registration, as SimpleITK 1.2.4 and ITK 4.13 run it, batched over slices.

Ported from NiftyMIC 0.9 (``niftymic/application/reconstruct_volume.py``), simplereg 0.3.2
(``simple_itk_registration.py``), SimpleITK 1.2.4 (``sitkImageRegistrationMethod*.cxx``) and ITK 4.13
(``itkCorrelationImageToImageMetricv4``, ``itkVersorRigid3DTransform``, ``itkVersor``,
``itkConjugateGradientLineSearchOptimizerv4``, ``itkGradientDescentLineSearchOptimizerv4``,
``itkRegistrationParameterScalesFromJacobian``, ``itkWindowConvergenceMonitoringFunction``,
``itkBSplineScatteredDataPointSetToImageFilter``, ``itkImageMaskSpatialObject``, ``itkCenteredTransformInitializer``;
ITK is under the Apache License 2.0).

Each slice is the fixed image (one voxel thick, with its mask) and the volume the moving image (with its mask); the
transform is a ``VersorRigid3DTransform`` about the slice's geometric centre (``SelfGEOMETRY``), from the identity;
the metric is the negative squared correlation over the slice's pixels whose points pass the masks and buffers; the
optimiser is ITK's conjugate gradient with a golden-section line search, scales from the Jacobian, the learning rate
estimated once, a window convergence test and the best parameters returned. Every slice runs its own optimisation;
the batch only shares the evaluations. The arithmetic is PyTorch's in float64, so the results agree with ITK's to
rounding, not to the bit.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Generic, TypeVar

import torch
from torch import Tensor

from ._filters import gradient_recursive_gaussian
from ._image import Image, bounding_box, sample_linear
from ._itk_geometry import ItkGeometry, matvec, round_half_integer_up
from ._stacks import Stack

F64 = torch.float64
DBL_EPSILON = 2.220446049250313e-16
DBL_MAX = 1.7976931348623157e308

# NiftyMIC's settings (reconstruct_volume.py) and SimpleITK's defaults for SetOptimizerAsConjugateGradientLineSearch
ITERATIONS = 100
CONVERGENCE_MINIMUM = 1e-6
CONVERGENCE_WINDOW = 10
LINE_SEARCH_LOWER, LINE_SEARCH_UPPER, LINE_SEARCH_EPSILON, LINE_SEARCH_ITERATIONS = 0.0, 2.0, 0.01, 20
GOLDEN = 1.618034
RESPHI = 2 - GOLDEN
VERSOR_EPSILON = 1e-10  # VersorRigid3DTransform::SetParameters


# --- the masks ---------------------------------------------------------------------------------------------------


@dataclass
class MaskObject:
    """``ImageMaskSpatialObject::IsInside`` of a mask image, precomputed."""

    mask: Tensor  # (nz, ny, nx), bool
    size: Tensor  # (3,) the mask's size (x, y, z)
    geometry: ItkGeometry
    lo: Tensor  # (3,) the world bounding box of the mask's non-zero region
    hi: Tensor
    empty: bool

    @staticmethod
    def of(image: Image, mask: Tensor) -> MaskObject:
        """The mask object of ``mask`` on ``image``'s grid.

        ``ComputeLocalBoundingBox`` maps the corners ``index`` and ``index + size`` of the non-zero region.
        """
        geometry = ItkGeometry.of(image)
        device = mask.device
        nz, ny, nx = mask.shape
        size = torch.tensor([nx, ny, nz], dtype=F64, device=device)
        if not bool((mask != 0).any()):
            zero = torch.zeros(3, dtype=F64, device=device)
            return MaskObject(mask != 0, size, geometry, zero, zero, True)
        lo, hi = bounding_box(mask)  # hi = index + size of the non-zero region
        corners = torch.tensor(
            [[(hi if bit else lo)[d] for d, bit in enumerate(bits)] for bits in _corner_bits()],
            dtype=F64,
            device=device,
        )
        world = geometry.index_to_point(corners)
        return MaskObject(mask != 0, size, geometry, world.amin(0), world.amax(0), False)

    def inside(self, points: Tensor) -> Tensor:
        """``IsInside`` for world points of shape ``(..., 3)``.

        The bounding box (``p < lo`` or ``p > hi`` is outside); the buffered region (``RoundHalfIntegerUp(ci) >= 0``
        and ``ci <= n - 0.5``); the nearest voxel non-zero.
        """
        if self.empty:
            return torch.zeros(points.shape[:-1], dtype=torch.bool, device=points.device)
        in_box = ((points >= self.lo) & (points <= self.hi)).all(-1)
        ci = self.geometry.point_to_continuous_index(points)
        nearest = round_half_integer_up(ci)
        readable = in_box & ((nearest >= 0) & (ci <= self.size - 0.5) & (nearest < self.size)).all(-1)
        index = torch.where(readable[..., None], nearest, torch.zeros_like(nearest)).long()
        _, ny, nx = self.mask.shape
        flat = (index[..., 2] * ny + index[..., 1]) * nx + index[..., 0]
        return readable & self.mask.reshape(-1)[flat]


def _corner_bits() -> list[tuple[int, int, int]]:
    """The 8 corners of a box as bits ``(x, y, z)``, ``x`` fastest."""
    return [(a, b, c) for c in (0, 1) for b in (0, 1) for a in (0, 1)]


def _inside_buffer(ci: Tensor, size: Tensor) -> Tensor:
    """``ImageFunction::IsInsideBuffer`` of continuous indices: ``-0.5 <= ci < n - 0.5`` along every axis."""
    return ((ci >= -0.5) & (ci < size - 0.5)).all(-1)


# --- the transform -----------------------------------------------------------------------------------------------


def _versor_set(axis: Tensor) -> Tensor:
    """``Versor::Set(const VectorType &)``: ``(x, y, z, sqrt(1 - s s))`` with ``s`` the norm of ``axis``."""
    s = torch.linalg.vector_norm(axis, dim=-1)
    return torch.cat([axis, torch.sqrt(1.0 - s * s)[..., None]], -1)


def versor_rotation(q: Tensor) -> Tensor:
    """``Versor::GetMatrix`` of versors ``(..., 4)`` (``x, y, z, w``), of shape ``(..., 3, 3)``."""
    x, y, z, w = q.unbind(-1)
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, xw, yz, yw, zw = x * y, x * z, x * w, y * z, y * w, z * w
    return torch.stack(
        [
            torch.stack([1.0 - 2.0 * (yy + zz), 2.0 * (xy - zw), 2.0 * (xz + yw)], -1),
            torch.stack([2.0 * (xy + zw), 1.0 - 2.0 * (xx + zz), 2.0 * (yz - xw)], -1),
            torch.stack([2.0 * (xz - yw), 2.0 * (yz + xw), 1.0 - 2.0 * (xx + yy)], -1),
        ],
        -2,
    )


@dataclass
class TransformState:
    """A ``VersorRigid3DTransform`` after ``SetParameters``, batched."""

    versor: Tensor  # (n, 4) x, y, z, w
    rotation: Tensor  # (n, 3, 3)
    translation: Tensor  # (n, 3)
    offset: Tensor  # (n, 3)

    def parameters(self) -> Tensor:
        """``GetParameters``: the versor's vector part and the translation, of shape ``(n, 6)``."""
        return torch.cat([self.versor[:, :3], self.translation], -1)

    def apply(self, points: Tensor) -> Tensor:
        """``TransformPoint`` of points ``(n, P, 3)``: ``R p + offset``."""
        return matvec(self.rotation[:, None], points) + self.offset[:, None]


def set_parameters(p: Tensor, centre: Tensor) -> TransformState:
    """``VersorRigid3DTransform::SetParameters`` of parameters ``(n, 6)`` about centres ``(n, 3)``.

    A vector part of norm ``>= 1 - 1e-10`` is divided by ``norm + 1e-10 norm``; the offset is ``t + c - R c``.
    """
    axis = p[:, :3]
    norm = torch.linalg.vector_norm(axis, dim=-1)
    renormalise = norm >= 1.0 - VERSOR_EPSILON
    axis = torch.where(renormalise[:, None], axis / (norm + VERSOR_EPSILON * norm)[:, None], axis)
    versor = _versor_set(axis)
    r = versor_rotation(versor)
    t = p[:, 3:]
    return TransformState(versor, r, t, t + centre - matvec(r, centre))


def _hamilton(a: Tensor, b: Tensor) -> Tensor:
    """``Versor::operator*``: ``a * b`` for versors ``(..., 4)``."""
    x1, y1, z1, w1 = a.unbind(-1)
    x2, y2, z2, w2 = b.unbind(-1)
    x = w1 * x2 - z1 * y2 + y1 * z2 + x1 * w2
    y = z1 * x2 + w1 * y2 - x1 * z2 + y1 * w2
    z = -y1 * x2 + x1 * y2 + w1 * z2 + z1 * w2
    w = -x1 * x2 - y1 * y2 - z1 * z2 + w1 * w2
    return torch.stack([x, y, z, w], -1)


def update_parameters(base: Tensor, u: Tensor) -> Tensor:
    """``VersorRigid3DTransform::UpdateTransformParameters(u, 1)`` from a transform whose ``GetParameters`` is ``base``.

    The versor of ``base`` (``Versor::Set``) times the rotation by ``|u_rot|`` about ``u_rot`` (none if
    ``|u_rot| <= 0.1 eps``), and the translation plus ``u_trans``. Returns the new parameters, not normalised, as ITK
    passes them to ``SetParameters``.
    """
    current = _versor_set(base[:, :3])
    a = u[:, :3]
    norm = torch.linalg.vector_norm(a, dim=-1)
    zero = norm <= 0.1 * DBL_EPSILON
    # Set(axis, angle): factor = sin(angle / 2) / |axis|; for a zero update, Set((u0, u1, 1), 0)
    axis = torch.where(zero[:, None], torch.stack([a[:, 0], a[:, 1], torch.ones_like(norm)], -1), a)
    half = torch.where(zero, torch.zeros_like(norm), norm) / 2.0
    factor = torch.sin(half) / torch.linalg.vector_norm(axis, dim=-1)
    gradient = torch.cat([axis * factor[:, None], torch.cos(half)[:, None]], -1)
    new = _hamilton(current, gradient)
    return torch.cat([new[:, :3], base[:, 3:] + u[:, 3:]], -1)


def versor_jacobian(q: Tensor, p: Tensor) -> Tensor:
    """``VersorRigid3DTransform::ComputeJacobianWithRespectToParameters`` at offsets ``p = point - centre``.

    Args:
        q (Tensor): versors ``(x, y, z, w)``, of shape ``(B, 4)``.
        p (Tensor): offsets, of shape ``(B, P, 3)``.

    Returns:
        Tensor: of shape ``(B, P, 3, 6)``.
    """
    vx, vy, vz, vw = (c[:, None] for c in q.unbind(-1))
    px, py, pz = p.unbind(-1)
    vxx, vyy, vzz, vww = vx * vx, vy * vy, vz * vz, vw * vw
    vxy, vxz, vxw, vyz, vyw, vzw = vx * vy, vx * vz, vx * vw, vy * vz, vy * vw, vz * vw
    j = torch.zeros(*p.shape[:-1], 3, 6, dtype=p.dtype, device=p.device)
    j[..., 0, 0] = 2.0 * ((vyw + vxz) * py + (vzw - vxy) * pz) / vw
    j[..., 1, 0] = 2.0 * ((vyw - vxz) * px - 2 * vxw * py + (vxx - vww) * pz) / vw
    j[..., 2, 0] = 2.0 * ((vzw + vxy) * px + (vww - vxx) * py - 2 * vxw * pz) / vw
    j[..., 0, 1] = 2.0 * (-2 * vyw * px + (vxw + vyz) * py + (vww - vyy) * pz) / vw
    j[..., 1, 1] = 2.0 * ((vxw - vyz) * px + (vzw + vxy) * pz) / vw
    j[..., 2, 1] = 2.0 * ((vyy - vww) * px + (vzw - vxy) * py - 2 * vyw * pz) / vw
    j[..., 0, 2] = 2.0 * (-2 * vzw * px + (vzz - vww) * py + (vxw - vyz) * pz) / vw
    j[..., 1, 2] = 2.0 * ((vww - vzz) * px - 2 * vzw * py + (vyw + vxz) * pz) / vw
    j[..., 2, 2] = 2.0 * ((vxw + vyz) * px + (vyw - vxz) * py) / vw
    j[..., 0, 3] = 1.0
    j[..., 1, 4] = 1.0
    j[..., 2, 5] = 1.0
    return j


def _transform(x: Tensor, centre: Tensor, points: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    """``T(p) = R p + (t + c - R c)`` for parameters ``(B, 6)``: the points, the versors and the rotations.

    Differentiable, for piazzi's solvers; ITK's registration uses :func:`set_parameters`.
    """
    v = x[:, :3]
    w = torch.sqrt(1.0 - v.square().sum(-1))
    q = torch.cat([v, w[:, None]], -1)
    r = versor_rotation(q)
    offset = x[:, 3:] + centre - (r @ centre[..., None])[..., 0]
    return points @ r.transpose(-1, -2) + offset[:, None], q, r


# --- the fixed and moving sides ----------------------------------------------------------------------------------


@dataclass
class SliceBatch:
    """The fixed side of a batch of slices: their pixels, values, masks and centres."""

    points: Tensor  # (B, P, 3) world positions of the pixels, in raster order
    values: Tensor  # (B, P) fixed values (linear interpolation at the pixel centres)
    valid: Tensor  # (B, P) inside the fixed mask and buffer (and not padding)
    centre: Tensor  # (B, 3) the geometric centres
    corners: Tensor  # (B, 8, 3) world positions of the 8 index corners of the slice
    min_spacing: Tensor  # (B,)


def slice_batch(stacks: Sequence[Stack]) -> tuple[SliceBatch, list[tuple[int, int]]]:
    """The fixed side of every kept slice of ``stacks``, and ``(stack, plane)`` of each row.

    Args:
        stacks (list of Stack): the stacks.

    Returns:
        tuple: the batch and the rows.
    """
    rows, points, values, valid, centres, corners, spacing = [], [], [], [], [], [], []
    for s, stack in enumerate(stacks):
        _, ny, nx = stack.image.data.shape
        device = stack.image.data.device
        j, i = torch.meshgrid(
            torch.arange(ny, dtype=F64, device=device), torch.arange(nx, dtype=F64, device=device), indexing="ij"
        )
        index = torch.stack([i, j, torch.zeros_like(i)], -1).reshape(-1, 3)
        size = torch.tensor([nx, ny, 1], dtype=F64, device=device)
        corner_index = torch.tensor(
            [[a * (nx - 1), b * (ny - 1), c * 0] for a, b, c in _corner_bits()], dtype=F64, device=device
        )
        # CenteredTransformInitializer (GEOMETRY): the continuous index index + (size - 1) / 2
        centre_index = torch.tensor([(nx - 1) / 2.0, (ny - 1) / 2.0, 0.0], dtype=F64, device=device)
        for k in stack.kept.tolist():
            image = stack.slice_image(k)
            geometry = ItkGeometry.of(image)
            p = geometry.index_to_point(index)
            ci = geometry.point_to_continuous_index(p)
            in_buffer = _inside_buffer(ci, size)
            f = sample_linear(image.data, torch.where(in_buffer[:, None], ci, torch.zeros_like(ci)))
            inside = MaskObject.of(image, stack.mask[k : k + 1]).inside(p) & in_buffer
            rows.append((s, k))
            points.append(p)
            values.append(torch.where(inside, f, torch.zeros_like(f)))
            valid.append(inside)
            centres.append(geometry.continuous_index_to_point(centre_index))
            corners.append(geometry.index_to_point(corner_index))
            spacing.append(image.spacing.min())
    width = max(len(p) for p in points)

    def pad(t: list[Tensor], fill: float | bool) -> Tensor:
        return torch.stack([torch.cat([x, x.new_full((width - len(x), *x.shape[1:]), fill)]) for x in t])

    batch = SliceBatch(
        pad(points, 0.0),
        pad(values, 0.0),
        pad(valid, False),
        torch.stack(centres),
        torch.stack(corners),
        torch.stack(spacing),
    )
    return batch, rows


@dataclass
class Moving:
    """The moving side: the volume, its geometry, its gradient image (ITK's recursive Gaussian), its mask object."""

    image: Image
    geometry: ItkGeometry
    gradient: Tensor  # (nz, ny, nx, 3)
    mask: MaskObject
    size: Tensor  # (3,)

    @staticmethod
    def of(image: Image, mask: Tensor) -> Moving:
        """Precompute the gradient (sigma = the largest spacing) and the mask object."""
        sigma = float(image.spacing.max())
        g = gradient_recursive_gaussian(image.data, sigma, image.spacing, image.direction)
        nz, ny, nx = image.data.shape
        size = torch.tensor([nx, ny, nz], dtype=F64, device=image.data.device)
        return Moving(image, ItkGeometry.of(image), g, MaskObject.of(image, mask), size)


# --- the metric ----------------------------------------------------------------------------------------------------


def metric(
    batch: SliceBatch, moving: Moving, rows: Tensor, x: Tensor, derivative: bool
) -> tuple[Tensor, Tensor | None]:
    """``CorrelationImageToImageMetricv4``: value ``-fm^2 / (f2 m2)`` and its "derivative" (the negative gradient).

    Args:
        batch (SliceBatch): the slices.
        moving (Moving): the volume.
        rows (Tensor): which slices of ``batch``, of shape ``(n,)``.
        x (Tensor): the parameters the transforms were set to (``SetParameters``), of shape ``(n, 6)``.
        derivative (bool): whether to compute the derivative.

    Returns:
        tuple: the values, of shape ``(n,)``, and the derivatives, of shape ``(n, 6)``, or None.
    """
    centre = batch.centre[rows]
    state = set_parameters(x, centre)
    p = batch.points[rows]
    q = state.apply(p)
    ci = moving.geometry.point_to_continuous_index(q)
    valid = batch.valid[rows] & moving.mask.inside(q) & _inside_buffer(ci, moving.size)
    safe = torch.where(valid[..., None], ci, torch.zeros_like(ci))
    m = sample_linear(moving.image.data, safe)
    f = batch.values[rows]
    zero = torch.zeros_like(f)
    count = valid.sum(-1)
    nonzero = count > 0
    denominator = torch.where(nonzero, count, torch.ones_like(count)).to(F64)
    f1 = torch.where(valid, f - (torch.where(valid, f, zero).sum(-1) / denominator)[:, None], zero)
    m1 = torch.where(valid, m - (torch.where(valid, m, zero).sum(-1) / denominator)[:, None], zero)
    f2, m2, fm = f1.square().sum(-1), m1.square().sum(-1), (f1 * m1).sum(-1)
    m2f2 = m2 * f2
    degenerate = m2f2 <= DBL_EPSILON
    safe_m2f2 = torch.where(degenerate, torch.ones_like(m2f2), m2f2)
    value = torch.where(degenerate, torch.zeros_like(fm), -fm * fm / safe_m2f2)
    value = torch.where(nonzero, value, torch.full_like(value, DBL_MAX))
    if not derivative:
        return value, None
    grad = torch.stack([sample_linear(moving.gradient[..., d], safe) for d in range(3)], -1)
    jac = versor_jacobian(state.versor, p - centre[:, None])
    dot = torch.einsum("npi,npij->npj", grad, jac)  # (n, P, 6)
    fdm = (f1[..., None] * dot).sum(1)
    mdm = (m1[..., None] * dot).sum(1)
    safe_m2 = torch.where(degenerate, torch.ones_like(m2), m2)
    deriv = ((2.0 * fm) / (f2 * m2))[:, None] * (fdm - (fm / safe_m2)[:, None] * mdm)
    deriv = torch.where((degenerate | ~nonzero)[:, None], torch.zeros_like(deriv), deriv)
    return value, deriv


# --- the convergence monitor ---------------------------------------------------------------------------------------


def _bspline_fit(window: int) -> tuple[list[tuple[float, float]], list[float]]:
    """The data-independent part of ``WindowConvergenceMonitoringFunction``'s B-spline fit.

    ``BSplineScatteredDataPointSetToImageFilter`` with one level of order 1 and 2 control points: the points
    ``n / (w - 1)``, the last moved to ``1 - epsilon``; each point's weights ``t_k``, its factors ``t_k^3 / sum t^2``
    and the lattice weights ``omega_k = sum t_k^2``.

    Returns:
        tuple: each point's two factors and the two lattice weights ``omega``.
    """
    spacing, size, spans = 0.1, 11, 1
    r = spans / ((size - 1) * spacing)
    epsilon = r * spacing * 1e-3
    factors = []
    omega = [0.0, 0.0]
    for n in range(window):
        p = n / (window - 1) * r
        if abs(p - spans) <= epsilon:
            p = spans - epsilon
        t = [1.0 - abs(p - math.floor(p) - idx) for idx in (0, 1)]
        w2 = t[0] ** 2 + t[1] ** 2
        factors.append((t[0] ** 3 / w2, t[1] ** 3 / w2))
        omega = [omega[0] + t[0] ** 2, omega[1] + t[1] ** 2]
    return factors, omega


def convergence_value(window: Tensor, total: Tensor) -> Tensor:
    """``WindowConvergenceMonitoringFunction::GetConvergenceValue`` of full windows, batched.

    The energies divided by the total energy (of every value added so far, as ITK keeps it) are fitted by the
    B-spline of :func:`_bspline_fit` (``phi_k = sum z_n f_nk / omega_k``, 0 if not finite), and the value is minus its
    derivative at 1, ``phi_0 - phi_1``.

    Args:
        window (Tensor): the last values, oldest first, of shape ``(n, w)``.
        total (Tensor): the total energies, of shape ``(n,)``.

    Returns:
        Tensor: of shape ``(n,)``.
    """
    factors, omega = _bspline_fit(window.shape[-1])
    z = window / total[:, None]
    f = torch.tensor(factors, dtype=z.dtype, device=z.device)  # (w, 2)
    phi = (z @ f) / torch.tensor(omega, dtype=z.dtype, device=z.device)
    phi = torch.where(torch.isfinite(phi), phi, torch.zeros_like(phi))
    return phi[:, 0] - phi[:, 1]


# --- the optimiser -------------------------------------------------------------------------------------------------


R = TypeVar("R")


class RegistrationList(list[tuple[int, int, Tensor]], Generic[R]):
    """A list of ``(stack, plane, transform)`` with the solver's result attached as ``result``."""

    result: R


@dataclass
class RegistrationResult:
    """Per slice: the returned parameters, the transform as a world affine, and how the optimiser stopped."""

    x: Tensor  # (B, 6) GetParameters of the returned transform
    transform: Tensor  # (B, 4, 4)
    rotation: Tensor  # (B, 3, 3) GetMatrix
    centre: Tensor  # (B, 3) GetCenter; the translation is x[:, 3:]
    iterations: Tensor  # (B,)
    value: Tensor  # (B,) the best value (ITK's GetMetricValue)
    converged: Tensor  # (B,) stopped by the convergence test
    evaluations: Tensor  # (B,) metric evaluations (value and derivative, and value only)


def _scales(batch: SliceBatch) -> tuple[Tensor, Tensor, Tensor]:
    """``RegistrationParameterScalesFromJacobian::EstimateScales`` at the identity, from the 8 corner samples.

    Returns:
        tuple: the scales ``(B, 6)``, whether they are taken as identity ``(B,)`` (all within 0.01 of 1), and the
        Jacobians at the corners ``(B, 8, 3, 6)``.
    """
    b = batch.points.shape[0]
    identity = set_parameters(torch.zeros(b, 6, dtype=F64, device=batch.points.device), batch.centre)
    jac = versor_jacobian(identity.versor, batch.corners - batch.centre[:, None])
    scales = jac.square().sum(2).mean(1)
    identity_scales = ((1.0 - scales).abs() <= 0.01).all(-1)
    return scales, identity_scales, jac


def _step_scale(jac: Tensor, step: Tensor) -> Tensor:
    """``EstimateStepScale``: the mean over the corners of ``|J step|``."""
    return torch.linalg.vector_norm(torch.einsum("bcik,bk->bci", jac, step), dim=-1).mean(1)


def register_slices(
    batch: SliceBatch, moving: Moving, trace: list[tuple[Tensor, Tensor, Tensor, Tensor]] | None = None
) -> RegistrationResult:
    """Run ITK's registration of every slice of ``batch`` to ``moving``, each from the identity.

    Args:
        batch (SliceBatch): the slices.
        moving (Moving): the volume and its mask.
        trace (list, optional): if given, receives after each iteration what ITK's ``IterationEvent`` shows: the
            rows of the slices that stepped, the metric value at the start of the iteration, the learning rate and
            the new position (``GetCurrentPosition``). Default: ``None``

    Returns:
        RegistrationResult: per slice.
    """
    device = batch.points.device
    b = batch.points.shape[0]
    all_rows = torch.arange(b, device=device)
    x = torch.zeros(b, 6, dtype=F64, device=device)  # the parameters last passed to SetParameters

    scales, identity_scales, corner_jac = _scales(batch)
    factor = torch.where(identity_scales[:, None], torch.ones_like(scales), 1.0 / scales)

    best_value = torch.full((b,), DBL_MAX, dtype=F64, device=device)
    best_x = x.clone()
    conjugate = torch.zeros_like(x)
    last_gradient = torch.zeros_like(x)
    rate = torch.ones(b, dtype=F64, device=device)  # NiftyMIC's learningRate, replaced by the estimate
    window = torch.zeros(b, 0, dtype=F64, device=device)
    total = torch.zeros(b, dtype=F64, device=device)
    active = torch.ones(b, dtype=torch.bool, device=device)
    converged = torch.zeros(b, dtype=torch.bool, device=device)
    iterations = torch.zeros(b, dtype=torch.long, device=device)
    evaluations = torch.zeros(b, dtype=torch.long, device=device)

    for iteration in range(ITERATIONS):
        rows = all_rows[active]
        if len(rows) == 0:
            break
        value, deriv = metric(batch, moving, rows, x[rows], derivative=True)
        assert deriv is not None  # requested above
        evaluations[rows] += 1
        # the window convergence monitor
        full_window = torch.cat([window, torch.zeros(b, 1, dtype=F64, device=device)], 1)
        full_window[rows, -1] = value
        window = full_window[:, -CONVERGENCE_WINDOW:]
        total[rows] = total[rows] + value.abs()
        if window.shape[1] >= CONVERGENCE_WINDOW:
            check = convergence_value(window[rows], total[rows]) <= CONVERGENCE_MINIMUM
            converged[rows[check]] = True
            active[rows[check]] = False
            keep = ~check
            rows, value, deriv = rows[keep], value[keep], deriv[keep]
        if len(rows) == 0:
            break
        # AdvanceOneStep of the conjugate gradient
        g = deriv * factor[rows]
        if iteration == 0:
            step_scale = _step_scale(corner_jac[rows], g)
            rate[rows] = torch.where(
                step_scale <= DBL_EPSILON, torch.ones_like(step_scale), batch.min_spacing[rows] / step_scale
            )
        g_last = last_gradient[rows]
        den = (g_last * g_last).sum(-1)
        gamma = torch.where(
            den > DBL_EPSILON,
            ((g - g_last) * g).sum(-1) / torch.where(den > DBL_EPSILON, den, torch.ones_like(den)),
            torch.zeros_like(den),
        )
        gamma = torch.where((gamma < 0) | (gamma > 5), torch.zeros_like(gamma), gamma)
        last_gradient[rows] = g
        direction = g + conjugate[rows] * gamma[:, None]
        conjugate[rows] = direction
        base = set_parameters(x[rows], batch.centre[rows]).parameters()
        base_after = set_parameters(base, batch.centre[rows]).parameters()
        eta, count, evaluated = _golden_section(batch, moving, rows, base, base_after, direction, rate[rows])
        evaluations[rows] += count
        rate[rows] = eta
        start = torch.where(evaluated[:, None], base_after, base)
        x[rows] = update_parameters(start, direction * eta[:, None])
        position = set_parameters(x[rows], batch.centre[rows]).parameters()
        if trace is not None:
            trace.append((rows.clone(), value.clone(), eta.clone(), position.clone()))
        better = value < best_value[rows]
        best_value[rows[better]] = value[better]
        best_x[rows[better]] = position[better]
        iterations[rows] += 1

    final = set_parameters(best_x, batch.centre)
    transform = torch.eye(4, dtype=F64, device=device).repeat(b, 1, 1)
    transform[:, :3, :3] = final.rotation
    transform[:, :3, 3] = final.offset
    return RegistrationResult(
        final.parameters(),
        transform,
        final.rotation,
        batch.centre.clone(),
        iterations,
        best_value,
        converged,
        evaluations,
    )


def _golden_section(
    batch: SliceBatch,
    moving: Moving,
    rows: Tensor,
    base: Tensor,
    base_after: Tensor,
    direction: Tensor,
    rate: Tensor,
) -> tuple[Tensor, Tensor, Tensor]:
    """``GradientDescentLineSearchOptimizerv4::GoldenSectionSearch(0, rate, 2 rate)``, batched over slices.

    Each call that does not return evaluates the value at ``x``, then resets the transform to ``base`` (which
    ``SetParameters`` may renormalise into ``base_after``) and evaluates the value at ``b``; every update after the
    first reset starts from ``base_after``.

    Returns:
        tuple: the new learning rates, the number of value evaluations and whether any was made, each ``(n,)``.
    """
    n = len(rows)
    a = rate * LINE_SEARCH_LOWER
    b = rate.clone()
    c = rate * LINE_SEARCH_UPPER
    result = torch.zeros_like(rate)
    done = torch.zeros(n, dtype=torch.bool, device=rate.device)
    evaluated = torch.zeros(n, dtype=torch.bool, device=rate.device)
    count = torch.zeros(n, dtype=torch.long, device=rate.device)
    for calls in range(LINE_SEARCH_ITERATIONS + 2):
        if done.all():
            break
        if calls > LINE_SEARCH_ITERATIONS:
            result = torch.where(done, result, (c + a) / 2)
            break
        right = (c - b) > (b - a)
        xs = torch.where(right, b + RESPHI * (c - b), b - RESPHI * (b - a))
        small = (c - a).abs() < LINE_SEARCH_EPSILON * (b.abs() + xs.abs())
        stop = ~done & small
        result = torch.where(stop, (c + a) / 2, result)
        done = done | stop
        live = (~done).nonzero().flatten()
        if len(live) == 0:
            break
        first = torch.where(evaluated[live, None], base_after[live], base[live])
        d = direction[live]
        trial_x = update_parameters(first, d * xs[live, None])
        trial_b = update_parameters(base_after[live], d * b[live, None])
        values, _ = metric(batch, moving, rows[live].repeat(2), torch.cat([trial_x, trial_b]), derivative=False)
        count[live] += 2
        evaluated[live] = True
        fx, fb = values[: len(live)], values[len(live) :]
        lower = fx < fb
        r = right[live]
        a_l, b_l, c_l, x_l = a[live], b[live], c[live], xs[live]
        # fx < fb: (b, x, c) if right else (a, x, b); otherwise (a, b, x) if right else (x, b, c)
        new_a = torch.where(lower, torch.where(r, b_l, a_l), torch.where(r, a_l, x_l))
        new_b = torch.where(lower, x_l, b_l)
        new_c = torch.where(lower, torch.where(r, c_l, b_l), torch.where(r, x_l, c_l))
        a[live], b[live], c[live] = new_a, new_b, new_c
    return result, count, evaluated


def register(stacks: Sequence[Stack], volume: Image, volume_mask: Tensor) -> RegistrationList[RegistrationResult]:
    """Register every kept slice of ``stacks`` to ``volume`` and compose the results into the slices' poses.

    Args:
        stacks (list of Stack): the stacks; their kept slices are registered and moved.
        volume (Image): the volume.
        volume_mask (Tensor): its mask, of shape ``volume.data.shape``.

    Returns:
        list: ``(stack, plane, transform)`` per slice, with the world affines of shape ``(4, 4)``, and the
        :class:`RegistrationResult` as the attribute ``result`` of the list.
    """
    batch, rows = slice_batch(stacks)
    moving = Moving.of(volume, volume_mask)
    result = register_slices(batch, moving)
    out: RegistrationList[RegistrationResult] = RegistrationList(
        (s, k, result.transform[i]) for i, (s, k) in enumerate(rows)
    )
    out.result = result
    for s, stack in enumerate(stacks):
        picks = [i for i, (si, _) in enumerate(rows) if si == s]
        if picks:
            planes = torch.tensor([rows[i][1] for i in picks], device=stack.image.data.device)
            stack.move_slices(planes, result.rotation[picks], result.x[picks, 3:], result.centre[picks])
    return out
