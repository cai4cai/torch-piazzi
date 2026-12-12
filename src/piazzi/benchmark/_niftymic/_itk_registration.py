"""NiftyMIC's slice-to-volume registration, as SimpleITK 1.2.4 and ITK 4.13 run it, batched over slices.

Ported from NiftyMIC 0.9 (``niftymic/application/reconstruct_volume.py``), simplereg 0.3.2
(``simple_itk_registration.py``), SimpleITK 1.2.4 (``sitkImageRegistrationMethod*.cxx``) and ITK 4.13
(``itkCorrelationImageToImageMetricv4``, ``itkVersorRigid3DTransform``, ``itkVersor``,
``itkConjugateGradientLineSearchOptimizerv4``, ``itkGradientDescentLineSearchOptimizerv4``,
``itkRegistrationParameterScalesFromJacobian``, ``itkWindowConvergenceMonitoringFunction``,
``itkBSplineScatteredDataPointSetToImageFilter``, ``itkImageMaskSpatialObject``, ``itkCenteredTransformInitializer``,
``itkImageRegionSplitterSlowDimension``; ITK is under the Apache License 2.0).

Each slice is the fixed image (one voxel thick, with its mask) and the volume the moving image (with its mask); the
transform is a ``VersorRigid3DTransform`` about the slice's geometric centre (``SelfGEOMETRY``), from the identity;
the metric is the negative squared correlation over the slice's pixels whose points pass the masks and buffers; the
optimiser is ITK's conjugate gradient with a golden-section line search, scales from the Jacobian, the learning rate
estimated once, a window convergence test and the best parameters returned. Every slice runs its own optimisation;
the batch only shares the evaluations.

The port reproduces ITK's arithmetic, not only its algorithm, so that its result is ITK's to the last bit: points,
continuous indices and mask tests as ``_itk_geometry`` computes them; the metric's sums accumulated per thread over
the bands of rows that ITK's region splitter gives each thread, then combined in thread order, so that the result
depends on the number of threads as ITK's does (:func:`itk_default_threads`); every other sum in ITK's order; the
convergence value from the B-spline fit in the single precision ITK uses for it. Each sum is a sequence of tensor
additions, so no backend reorders or fuses it. The one difference: a mask point whose continuous index is exactly
``n - 0.5`` along an axis makes ITK read past the mask's buffer, and is taken here as outside.
"""

from __future__ import annotations

import math
import os
import struct
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Generic, TypeVar

import torch
from torch import Tensor

from . import _libm
from ._filters import gradient_recursive_gaussian
from ._image import Image, bounding_box, sample_linear
from ._itk_geometry import ItkGeometry, matvec, round_half_integer_up, vnl_matrix_inverse
from ._stacks import Stack

F64 = torch.float64
DBL_EPSILON = 2.220446049250313e-16
DBL_MAX = 1.7976931348623157e308
ITK_MAX_THREADS = 128  # itkThreadSupport.h with pthreads

# NiftyMIC's settings (reconstruct_volume.py) and SimpleITK's defaults for SetOptimizerAsConjugateGradientLineSearch
ITERATIONS = 100
CONVERGENCE_MINIMUM = 1e-6
CONVERGENCE_WINDOW = 10
LINE_SEARCH_LOWER, LINE_SEARCH_UPPER, LINE_SEARCH_EPSILON, LINE_SEARCH_ITERATIONS = 0.0, 2.0, 0.01, 20
GOLDEN = 1.618034
RESPHI = 2 - GOLDEN
VERSOR_EPSILON = 1e-10  # VersorRigid3DTransform::SetParameters


def itk_default_threads() -> int:
    """``ThreadPool::GetGlobalDefaultNumberOfThreads`` of ITK 4.13 on Linux.

    The last of the variables listed in ``ITK_NUMBER_OF_THREADS_ENV_LIST`` (by default ``NSLOTS``), then
    ``ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS``, that is set; if none is, or it is not positive, the number of online
    processors; at most ``ITK_MAX_THREADS``.
    """
    names = os.environ.get("ITK_NUMBER_OF_THREADS_ENV_LIST")
    names = (
        names + ":ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS"
        if names is not None
        else "NSLOTS:ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS"
    )
    count = 0
    for name in names.split(":"):
        if name and name in os.environ:
            count = _atoi(os.environ[name])
    if count < 0:
        count += 1 << 32  # ThreadIdType is unsigned
    if count <= 0:
        count = os.sysconf("SC_NPROCESSORS_ONLN")
    return max(min(count, ITK_MAX_THREADS), 1)


def _atoi(text: str) -> int:
    """C's ``atoi``: an optional sign and the leading digits, after leading white space; 0 if there are none."""
    text = text.lstrip()
    sign = -1 if text[:1] == "-" else 1
    if text[:1] in ("+", "-"):
        text = text[1:]
    digits = len(text) - len(text.lstrip("0123456789"))
    return sign * int(text[:digits]) if digits else 0


# --- the masks ---------------------------------------------------------------------------------------------------


@dataclass
class MaskObject:
    """``ImageMaskSpatialObject::IsInside`` of a mask image, precomputed."""

    mask: Tensor  # (nz, ny, nx), bool
    size: Tensor  # (3,) the mask's size (x, y, z)
    to_index: Tensor  # (3, 3) the inverse transform's matrix
    offset: Tensor  # (3,) the inverse transform's offset
    lo: Tensor  # (3,) the world bounding box of the mask's non-zero region
    hi: Tensor
    empty: bool

    @staticmethod
    def of(image: Image, mask: Tensor) -> MaskObject:
        """The mask object of ``mask`` on ``image``'s grid.

        ``ImageSpatialObject::SetImage`` probes the image's index-to-world map with the unit indices, so that its
        matrix has the columns ``(o + m_d) - o``; the inverse is vnl's; ``ComputeLocalBoundingBox`` maps the corners
        ``index`` and ``index + size`` of the non-zero region.
        """
        geometry = ItkGeometry.of(image)
        device = mask.device
        o = geometry.origin
        probes = geometry.index_to_point(torch.eye(3, dtype=F64, device=device))  # row d: the point of index e_d
        m = (probes - o).T  # m[i][d] = p_d[i] - o[i]
        inv = torch.tensor(vnl_matrix_inverse(m.cpu().tolist()), dtype=F64, device=device)
        offset = -matvec(inv, o)  # MatrixOffsetTransformBase::GetInverse: -(M^-1 o)
        nz, ny, nx = mask.shape
        size = torch.tensor([nx, ny, nz], dtype=F64, device=device)
        if not bool((mask != 0).any()):
            zero = torch.zeros(3, dtype=F64, device=device)
            return MaskObject(mask != 0, size, inv, offset, zero, zero, True)
        lo, hi = bounding_box(mask)  # hi = index + size of the non-zero region
        corners = torch.tensor(
            [[(hi if bit else lo)[d] for d, bit in enumerate(bits)] for bits in _corner_bits()],
            dtype=F64,
            device=device,
        )
        world = matvec(m, corners) + o  # the index-to-world transform: M p + o
        return MaskObject(mask != 0, size, inv, offset, world.amin(0), world.amax(0), False)

    def inside(self, points: Tensor) -> Tensor:
        """``IsInside`` for world points of shape ``(..., 3)``.

        The bounding box (``p < lo`` or ``p > hi`` is outside); the continuous index ``M^-1 p + offset``; the
        buffered region (``RoundHalfIntegerUp(ci) >= 0`` and ``ci <= n - 0.5``); the nearest voxel non-zero.
        """
        if self.empty:
            return torch.zeros(points.shape[:-1], dtype=torch.bool, device=points.device)
        in_box = ((points >= self.lo) & (points <= self.hi)).all(-1)
        ci = matvec(self.to_index, points) + self.offset
        nearest = round_half_integer_up(ci)
        in_region = ((nearest >= 0) & (ci <= self.size - 0.5)).all(-1)
        readable = in_box & in_region & (nearest < self.size).all(-1)  # ci == n - 0.5 reads past the buffer in ITK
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


def _norm(v: Tensor) -> Tensor:
    """``Vector::GetNorm`` of vectors ``(..., 3)``: ``sqrt(((0 + v0^2) + v1^2) + v2^2)``."""
    total = 0.0 + v[..., 0] * v[..., 0]
    total = total + v[..., 1] * v[..., 1]
    return _libm.sqrt(total + v[..., 2] * v[..., 2])


def _versor_set(axis: Tensor) -> Tensor:
    """``Versor::Set(const VectorType &)``: ``(x, y, z, sqrt(1 - s s))`` with ``s`` the norm of ``axis``."""
    s = _norm(axis)
    return torch.cat([axis, _libm.sqrt(1.0 - s * s)[..., None]], -1)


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


def _vnl_matmul(a: list[list[float]], b: list[list[float]]) -> list[list[float]]:
    """``vnl_matrix_fixed`` product: each entry ``a_i0 b_0j + a_i1 b_1j + a_i2 b_2j``, left to right."""
    out = []
    for i in range(3):
        row = []
        for j in range(3):
            total = a[i][0] * b[0][j]
            total += a[i][1] * b[1][j]
            total += a[i][2] * b[2][j]
            row.append(total)
        out.append(row)
    return out


def euler_matrix(rotation: Tensor) -> Tensor:
    """The matrix of ``sitk.Euler3DTransform`` after ``SetMatrix(rotation)``, as simplereg converts NiftyMIC's result.

    ``Euler3DTransform::ComputeMatrixParameters`` takes the angles from the matrix (``m_ComputeZYX`` off) and
    ``ComputeMatrix`` rebuilds it from them as ``(R_z R_x) R_y``, so the matrix that NiftyMIC composes is not the
    versor's but its round trip through the angles, with ``asin`` and ``atan2`` correctly rounded and ``sin`` and
    ``cos`` from :mod:`math`, as glibc 2.28 in NiftyMIC's image computes them (:mod:`._libm`).

    Args:
        rotation (Tensor): rotation matrices, of shape ``(n, 3, 3)``.

    Returns:
        Tensor: of shape ``(n, 3, 3)``, on the device of ``rotation``.
    """
    out = []
    for m in rotation.tolist():
        angle_x = _libm.asin(m[2][1])
        a = math.cos(angle_x)
        if abs(a) > 0.00005:
            angle_y = _libm.atan2(-m[2][0] / a, m[2][2] / a)
            angle_z = _libm.atan2(-m[0][1] / a, m[1][1] / a)
        else:
            angle_z = 0.0
            angle_y = _libm.atan2(m[1][0], m[0][0])
        cx, sx = math.cos(angle_x), math.sin(angle_x)
        cy, sy = math.cos(angle_y), math.sin(angle_y)
        cz, sz = math.cos(angle_z), math.sin(angle_z)
        rx = [[1.0, 0.0, 0.0], [0.0, cx, -sx], [0.0, sx, cx]]
        ry = [[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]]
        rz = [[cz, -sz, 0.0], [sz, cz, 0.0], [0.0, 0.0, 1.0]]
        out.append(_vnl_matmul(_vnl_matmul(rz, rx), ry))
    return torch.tensor(out, dtype=F64, device=rotation.device).reshape(rotation.shape)


def set_parameters(p: Tensor, centre: Tensor) -> TransformState:
    """``VersorRigid3DTransform::SetParameters`` of parameters ``(n, 6)`` about centres ``(n, 3)``.

    A vector part of norm ``>= 1 - 1e-10`` is divided by ``norm + 1e-10 norm``; the offset is ``ComputeOffset``'s
    ``(t_i + c_i) - m_i0 c_0 - m_i1 c_1 - m_i2 c_2``.
    """
    axis = p[:, :3]
    norm = axis[:, 0] * axis[:, 0]
    norm = norm + axis[:, 1] * axis[:, 1]
    norm = norm + axis[:, 2] * axis[:, 2]
    norm = torch.where(norm > 0, _libm.sqrt(norm), norm)
    renormalise = norm >= 1.0 - VERSOR_EPSILON
    axis = torch.where(renormalise[:, None], axis / (norm + VERSOR_EPSILON * norm)[:, None], axis)
    versor = _versor_set(axis)
    r = versor_rotation(versor)
    t = p[:, 3:]
    offset = t + centre
    for j in range(3):
        offset = offset - r[:, :, j] * centre[:, j : j + 1]
    return TransformState(versor, r, t, offset)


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
    ``|u_rot| <= 0.1 eps``, ``FloatAlmostEqual``), and the translation plus ``u_trans``. Returns the new parameters,
    not normalised, as ITK passes them to ``SetParameters``.
    """
    current = _versor_set(base[:, :3])
    a = u[:, :3]
    norm = _norm(a)
    zero = norm <= 0.1 * DBL_EPSILON
    # Set(axis, angle): factor = sin(angle / 2) / |axis|; for a zero update, Set((u0, u1, 1), 0)
    axis = torch.where(zero[:, None], torch.stack([a[:, 0], a[:, 1], torch.ones_like(norm)], -1), a)
    angle = torch.where(zero, torch.zeros_like(norm), 1.0 * norm)
    half = (angle / 2.0).tolist()  # the C library's sin and cos, as ITK's (torch's differ by an ulp at times)
    sin_half = torch.tensor([math.sin(a) for a in half], dtype=F64, device=angle.device)
    cos_half = torch.tensor([math.cos(a) for a in half], dtype=F64, device=angle.device)
    factor = sin_half / _norm(axis)
    gradient = torch.cat([axis * factor[:, None], cos_half[:, None]], -1)
    new = _hamilton(current, gradient)
    return torch.cat([new[:, :3], base[:, 3:] + u[:, 3:] * 1.0], -1)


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
    """The fixed side of a batch of slices: their pixels, values, masks, centres and ITK's thread bands."""

    points: Tensor  # (B, P, 3) world positions of the pixels, in raster order
    values: Tensor  # (B, P) fixed values (linear interpolation at the pixel centres)
    valid: Tensor  # (B, P) inside the fixed mask and buffer (and not padding)
    centre: Tensor  # (B, 3) the geometric centres
    corners: Tensor  # (B, 8, 3) world positions of the 8 index corners of the slice
    min_spacing: Tensor  # (B,)
    bands: Tensor  # (B, T, L) the raster indices each thread visits, in order, -1 as padding
    threads: int


def thread_bands(nx: int, ny: int, threads: int) -> list[list[int]]:
    """The pixels of a ``(nx, ny, 1)`` region that each of ``threads`` threads visits, in order.

    ``ImageRegionSplitterSlowDimension`` splits the outermost axis of size above 1 (``y``) into pieces of
    ``ceil(ny / threads)`` rows; each thread visits its rows in raster order.
    """
    per = math.ceil(ny / threads)
    pieces = math.ceil(ny / per)
    return [list(range(t * per * nx, min((t + 1) * per, ny) * nx)) for t in range(pieces)]


def slice_batch(stacks: Sequence[Stack], threads: int | None = None) -> tuple[SliceBatch, list[tuple[int, int]]]:
    """The fixed side of every kept slice of ``stacks``, and ``(stack, plane)`` of each row.

    Args:
        stacks (list of Stack): the stacks.
        threads (int, optional): ITK's number of threads, which sets the bands of the metric's sums. Default:
            :func:`itk_default_threads`

    Returns:
        tuple: the batch and the rows.
    """
    threads = itk_default_threads() if threads is None else threads
    rows, points, values, valid, centres, corners, spacing, bands = [], [], [], [], [], [], [], []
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
        # CenteredTransformInitializer (GEOMETRY): the continuous index index + (size - 1) / 2.0
        centre_index = torch.tensor(
            [0.0 + (nx - 1) / 2.0, 0.0 + (ny - 1) / 2.0, 0.0 + (1 - 1) / 2.0], dtype=F64, device=device
        )
        band = thread_bands(nx, ny, threads)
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
            bands.append(band)
    width = max(len(p) for p in points)
    n_threads = max(len(b) for b in bands)
    length = max(len(t) for b in bands for t in b)
    layout = torch.full((len(bands), n_threads, length), -1, dtype=torch.long)
    for r, band in enumerate(bands):
        for t, visit in enumerate(band):
            layout[r, t, : len(visit)] = torch.tensor(visit, dtype=torch.long)

    def pad(t: list[Tensor], fill: float | bool) -> Tensor:
        return torch.stack([torch.cat([x, x.new_full((width - len(x), *x.shape[1:]), fill)]) for x in t])

    batch = SliceBatch(
        pad(points, 0.0),
        pad(values, 0.0),
        pad(valid, False),
        torch.stack(centres),
        torch.stack(corners),
        torch.stack(spacing),
        layout.to(points[0].device),
        threads,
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


def _thread_sums(terms: Tensor, bands: Tensor) -> Tensor:
    """Sums of ``terms`` ``(n, P, K)`` as ITK's threads accumulate them: each over its band, in order, from 0.

    The skipped points hold ``-0.0``, which leaves any sum unchanged, signed zeros included; the threads' sums are
    then added in thread order, from 0. The sums run on the CPU, where :func:`torch.cumsum` adds one element after
    the other in float64 from 0, ITK's order (``tests/test_niftymic_port.py`` checks it bit for bit).

    Returns:
        Tensor: of shape ``(n, K)``, on the device of ``terms``.
    """
    n, threads, length = bands.shape
    k = terms.shape[-1]
    index = bands.clamp(min=0).reshape(n, threads * length, 1).expand(-1, -1, k)
    visit = torch.gather(terms, 1, index).reshape(n, threads, length, k)
    visit = torch.where((bands >= 0)[..., None], visit, torch.full_like(visit, -0.0)).to("cpu", F64)
    per_thread = visit.cumsum(2)[:, :, -1]
    return per_thread.cumsum(1)[:, -1].to(terms.device)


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
    bands = batch.bands[rows]
    skip = torch.full_like(f, -0.0)
    count = valid.sum(-1)
    nonzero = count > 0
    # the helper threader: the means
    sums = _thread_sums(torch.stack([torch.where(valid, f, skip), torch.where(valid, m, skip)], -1), bands)
    denominator = torch.where(nonzero, count, torch.ones_like(count)).to(F64)
    f1 = torch.where(valid, f - (sums[:, 0] / denominator)[:, None], skip)
    m1 = torch.where(valid, m - (sums[:, 1] / denominator)[:, None], skip)
    terms = [f1 * f1, m1 * m1, f1 * m1]
    if derivative:
        grad = torch.stack([sample_linear(moving.gradient[..., d], safe) for d in range(3)], -1)
        jac = versor_jacobian(state.versor, p - centre[:, None])
        dot = []
        for par in range(6):
            s = 0.0 + grad[..., 0] * jac[..., 0, par]
            s = s + grad[..., 1] * jac[..., 1, par]
            dot.append(s + grad[..., 2] * jac[..., 2, par])
        terms += [torch.where(valid, f1 * s, skip) for s in dot]
        terms += [torch.where(valid, m1 * s, skip) for s in dot]
    totals = _thread_sums(torch.stack(terms, -1), bands)
    f2, m2, fm = totals[:, 0], totals[:, 1], totals[:, 2]
    m2f2 = m2 * f2
    degenerate = m2f2 <= DBL_EPSILON
    safe_m2f2 = torch.where(degenerate, torch.ones_like(m2f2), m2f2)
    value = torch.where(degenerate, torch.zeros_like(fm), -1.0 * fm * fm / safe_m2f2)
    value = torch.where(nonzero, value, torch.full_like(value, DBL_MAX))
    if not derivative:
        return value, None
    fdm, mdm = totals[:, 3:9], totals[:, 9:15]
    safe_m2 = torch.where(degenerate, torch.ones_like(m2), m2)
    deriv = 0.0 + ((2.0 * fm) / (f2 * m2))[:, None] * (fdm - (fm / safe_m2)[:, None] * mdm)
    deriv = torch.where((degenerate | ~nonzero)[:, None], torch.zeros_like(deriv), deriv)
    return value, deriv


# --- the convergence monitor ---------------------------------------------------------------------------------------


def _f32(x: float) -> float:
    """``x`` rounded to float32 (a float32 operation of float32 operands is the double result rounded once)."""
    return struct.unpack("f", struct.pack("f", x))[0]


def _bspline_fit(window: int, threads: int) -> tuple[list[list[int]], list[tuple[float, float]], list[float]]:
    """The data-independent part of ``WindowConvergenceMonitoringFunction``'s B-spline fit.

    ``BSplineScatteredDataPointSetToImageFilter`` with one level of order 1 and 2 control points, its ``RealType``
    float32: the points ``n / (w - 1)`` (float32), the last moved to ``1 - epsilon``; each point's weights ``t_k``,
    its factors ``t_k^3 / sum t^2`` and the per-thread sums of ``t_k^2``, combined in thread order.

    Returns:
        tuple: the points of each thread, each point's two factors and the two lattice weights ``omega``.
    """
    f = _f32
    spacing, size, spans = 0.1, 11, 1
    r = f(f(spans) / (f(size - 1) * spacing))
    epsilon = f(r * spacing * f(1e-3))
    factors = []
    weights = []
    for n in range(window):
        p = f(f(f(n) / f(window - 1)) * r)
        if abs(f(p - spans)) <= epsilon:
            p = f(spans - epsilon)
        t = [f(1.0 - abs(f(f(p - math.floor(p)) - idx))) for idx in (0, 1)]
        w2 = 0.0
        for b in t:
            w2 = f(w2 + f(b * b))
        weights.append([f(b * b) for b in t])
        factors.append((f(f(f(f(t[0] * t[0]) * t[0]) * 1.0) / w2), f(f(f(f(t[1] * t[1]) * t[1]) * 1.0) / w2)))
    per = window // threads
    chunks = [list(range(i * per, window if i == threads - 1 else i * per + per)) for i in range(threads)]
    omega = [0.0, 0.0]
    for k in (0, 1):
        total = 0.0
        for chunk in chunks:
            part = 0.0
            for n in chunk:
                part = f(part + weights[n][k])
            total = f(total + part)
        omega[k] = total
    return chunks, factors, omega


def convergence_value(window: Tensor, total: Tensor, threads: int) -> Tensor:
    """``WindowConvergenceMonitoringFunction::GetConvergenceValue`` of full windows, batched.

    The energies divided by the total energy (of every value added so far, as ITK keeps it) are fitted by the
    B-spline of :func:`_bspline_fit` (the data in double: ``phi_k = (sum over threads of sum z_n f_nk) / omega_k``,
    0 if not finite), and the value is minus its derivative at 1, ``-((0 - phi_0) + phi_1)``.

    Args:
        window (Tensor): the last values, oldest first, of shape ``(n, w)``.
        total (Tensor): the total energies, of shape ``(n,)``.
        threads (int): the B-spline filter's number of threads.

    Returns:
        Tensor: of shape ``(n,)``.
    """
    chunks, factors, omega = _bspline_fit(window.shape[-1], threads)
    z = window / total[:, None]
    phi = []
    for k in (0, 1):
        delta = torch.zeros_like(total)
        for chunk in chunks:
            part = torch.zeros_like(total)
            for n in chunk:
                part = part + z[:, n] * factors[n][k]
            delta = delta + part
        value = _libm.divide(delta, omega[k])
        phi.append(torch.where(torch.isfinite(value), value, torch.zeros_like(value)))
    gradient = (0.0 + phi[0] * -1.0) + phi[1] * 1.0
    return -gradient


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


def _inner(a: Tensor, b: Tensor) -> Tensor:
    """``vnl inner_product`` of rows ``(n, k)``: ``ip = 0; ip += a_i b_i`` in order."""
    total = torch.zeros(a.shape[0], dtype=a.dtype, device=a.device)
    for i in range(a.shape[1]):
        total = total + a[:, i] * b[:, i]
    return total


def _scales(batch: SliceBatch) -> tuple[Tensor, Tensor, Tensor]:
    """``RegistrationParameterScalesFromJacobian::EstimateScales`` at the identity, from the 8 corner samples.

    Returns:
        tuple: the scales ``(B, 6)``, whether they are taken as identity ``(B,)`` (all within 0.01 of 1), and the
        Jacobians at the corners ``(B, 8, 3, 6)``.
    """
    b = batch.points.shape[0]
    identity = set_parameters(torch.zeros(b, 6, dtype=F64, device=batch.points.device), batch.centre)
    jac = versor_jacobian(identity.versor, batch.corners - batch.centre[:, None])
    norms = torch.zeros(b, 6, dtype=F64, device=jac.device)
    for c in range(8):
        square = 0.0 + jac[:, c, 0] * jac[:, c, 0]
        square = square + jac[:, c, 1] * jac[:, c, 1]
        norms = norms + (square + jac[:, c, 2] * jac[:, c, 2])
    scales = norms / 8
    identity_scales = ((1.0 - scales).abs() <= 0.01).all(-1)
    return scales, identity_scales, jac


def _step_scale(jac: Tensor, step: Tensor) -> Tensor:
    """``EstimateStepScale``: the mean over the corners of ``|J step|`` (vnl's sequential products and norm)."""
    total = torch.zeros(step.shape[0], dtype=F64, device=step.device)
    for c in range(jac.shape[1]):
        moved = []
        for i in range(3):
            acc = torch.zeros_like(total)
            for k in range(6):
                acc = acc + jac[:, c, i, k] * step[:, k]
            moved.append(acc)
        square = 0.0 + moved[0] * moved[0]
        square = square + moved[1] * moved[1]
        total = total + _libm.sqrt(square + moved[2] * moved[2])
    return total / jac.shape[1]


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
    factor = torch.where(identity_scales[:, None], torch.ones_like(scales), _libm.reciprocal(scales))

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
            check = convergence_value(window[rows], total[rows], batch.threads) <= CONVERGENCE_MINIMUM
            converged[rows[check]] = True
            active[rows[check]] = False
            keep = ~check
            rows, value, deriv = rows[keep], value[keep], deriv[keep]
        if len(rows) == 0:
            break
        # AdvanceOneStep of the conjugate gradient
        g = torch.where(identity_scales[rows, None], deriv, deriv * factor[rows])
        if iteration == 0:
            step_scale = _step_scale(corner_jac[rows], g)
            rate[rows] = torch.where(
                step_scale <= DBL_EPSILON, torch.ones_like(step_scale), batch.min_spacing[rows] / step_scale
            )
        g_last = last_gradient[rows]
        den = _inner(g_last, g_last)
        gamma = torch.where(
            den > DBL_EPSILON,
            _inner(g - g_last, g) / torch.where(den > DBL_EPSILON, den, torch.ones_like(den)),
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


def register(
    stacks: Sequence[Stack], volume: Image, volume_mask: Tensor, threads: int | None = None
) -> RegistrationList[RegistrationResult]:
    """Register every kept slice of ``stacks`` to ``volume`` and compose the results into the slices' poses.

    Args:
        stacks (list of Stack): the stacks; their kept slices are registered and moved.
        volume (Image): the volume.
        volume_mask (Tensor): its mask, of shape ``volume.data.shape``.
        threads (int, optional): ITK's number of threads. Default: :func:`itk_default_threads`

    Returns:
        list: ``(stack, plane, transform)`` per slice, with the world affines of shape ``(4, 4)``, and the
        :class:`RegistrationResult` as the attribute ``result`` of the list.
    """
    batch, rows = slice_batch(stacks, threads)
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
            # simplereg's Euler3DTransform of the result: its matrix, translation and centre
            stack.move_slices(planes, euler_matrix(result.rotation[picks]), result.x[picks, 3:], result.centre[picks])
    return out
