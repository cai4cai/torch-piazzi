"""Images in ITK's conventions: geometry, NIfTI input and output, and ITK's resampling and morphology.

An :class:`Image` holds its voxels as a ``(nz, ny, nx)`` tensor (the order of ``sitk.GetArrayFromImage``) and its
geometry as ITK does, in LPS millimetres: the world position of the voxel of index ``(i, j, k)`` (x fastest) is
``origin + direction @ diag(spacing) @ (i, j, k)``. The functions follow ITK 4.13 and SimpleITK 1.2.4, the versions in
NiftyMIC 0.9's Docker image, down to their tie rules: a point is inside an image's buffer iff its continuous index
``c`` has ``-0.5 <= c < n - 0.5`` on every axis, nearest-neighbour rounds half up, and linear interpolation clamps at
the edges (``itkImageFunction.h``, ``itkNearestNeighborInterpolateImageFunction.h``,
``itkLinearInterpolateImageFunction.h``).
"""

from __future__ import annotations

import gzip
import math
import struct
from dataclasses import dataclass, replace
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import Tensor

from . import _libm

# NIfTI's RAS world and ITK's LPS world differ by the sign of their first two axes.
LPS = (-1.0, -1.0, 1.0)


@dataclass
class Image:
    """Voxels and their geometry in ITK's conventions.

    Attributes:
        data (Tensor): the voxels, of shape ``(nz, ny, nx)``.
        origin (Tensor): the world position of voxel ``(0, 0, 0)``, of shape ``(3,)``, in LPS mm, float64.
        spacing (Tensor): the voxel size along ``x``, ``y`` and ``z``, of shape ``(3,)``, in mm, float64.
        direction (Tensor): the world directions of the index axes as columns, of shape ``(3, 3)``, float64.
    """

    data: Tensor
    origin: Tensor
    spacing: Tensor
    direction: Tensor

    @property
    def size(self) -> tuple[int, int, int]:
        """The number of voxels along ``x``, ``y`` and ``z`` (ITK's order)."""
        nz, ny, nx = self.data.shape
        return nx, ny, nz

    def index_to_world(self) -> Tensor:
        """``direction @ diag(spacing)``, of shape ``(3, 3)``."""
        return self.direction * self.spacing

    def world_to_index(self) -> Tensor:
        """The inverse of :meth:`index_to_world`, as ITK precomputes it (``m_PhysicalPointToIndex``)."""
        return torch.linalg.inv(self.index_to_world())

    def with_data(self, data: Tensor) -> Image:
        """The same geometry with other voxels."""
        return replace(self, data=data)

    def to(self, device: torch.device | str) -> Image:
        """A copy on ``device``."""
        return Image(self.data.to(device), self.origin.to(device), self.spacing.to(device), self.direction.to(device))


NIFTI_DTYPES = {  # the NIfTI datatype codes the reader supports
    2: torch.uint8,
    4: torch.int16,
    8: torch.int32,
    16: torch.float32,
    64: torch.float64,
    256: torch.int8,
    512: torch.uint16,
    768: torch.uint32,
}


def geometry_like(image: Image, data: Tensor) -> Image:
    """An image with ``image``'s geometry and ``data``'s voxels."""
    return Image(data, image.origin.clone(), image.spacing.clone(), image.direction.clone())


def index_grid(size: tuple[int, int, int], device: torch.device, dtype: torch.dtype = torch.float64) -> Tensor:
    """The indices ``(i, j, k)`` of every voxel of an image of ``size`` ``(nx, ny, nz)``, shaped ``(nz, ny, nx, 3)``."""
    nx, ny, nz = size
    k, j, i = torch.meshgrid(
        torch.arange(nz, device=device, dtype=dtype),
        torch.arange(ny, device=device, dtype=dtype),
        torch.arange(nx, device=device, dtype=dtype),
        indexing="ij",
    )
    return torch.stack([i, j, k], -1)


def voxel_centres(image: Image) -> Tensor:
    """The world positions of the voxel centres, of shape ``(nz, ny, nx, 3)``."""
    return index_grid(image.size, image.data.device) @ image.index_to_world().T + image.origin


def continuous_index(image: Image, points: Tensor) -> Tensor:
    """``(direction diag(spacing))^-1 (p - origin)`` for points of shape ``(..., 3)``."""
    return (points - image.origin) @ image.world_to_index().T


def inside_buffer(c: Tensor, size: tuple[int, int, int]) -> Tensor:
    """ITK's ``IsInsideBuffer`` for continuous indices ``c`` of shape ``(..., 3)``: ``-0.5 <= c < n - 0.5``."""
    n = torch.tensor(size, dtype=c.dtype, device=c.device)
    return ((c >= -0.5) & (c < n - 0.5)).all(-1)


def gather(volume: Tensor, index: Tensor) -> Tensor:
    """``volume[k, j, i]`` for integer indices ``(i, j, k)`` of shape ``(..., 3)``, which must be in range."""
    _, ny, nx = volume.shape
    flat = (index[..., 2] * ny + index[..., 1]) * nx + index[..., 0]
    return volume.reshape(-1)[flat.reshape(-1)].reshape(flat.shape)


def sample_nearest(volume: Tensor, c: Tensor, default: float = 0.0) -> Tensor:
    """ITK's nearest-neighbour resampling at continuous indices ``c``: ``floor(c + 0.5)`` inside, else ``default``."""
    nz, ny, nx = volume.shape
    inside = inside_buffer(c, (nx, ny, nz))
    index = torch.floor(c + 0.5).long()
    index = torch.where(inside[..., None], index, torch.zeros_like(index))
    values = gather(volume, index)
    return torch.where(inside, values, torch.full_like(values, default))


def sample_linear(volume: Tensor, c: Tensor) -> Tensor:
    """ITK's ``LinearInterpolateImageFunction`` at continuous indices ``c`` that are inside the buffer.

    Trilinear with the edges replicated, lerped along x, then y, then z, as ITK 4.13 does
    (``itkLinearInterpolateImageFunction.h``); the caller tests :func:`inside_buffer` first.
    """
    nz, ny, nx = volume.shape
    n = torch.tensor([nx, ny, nz], device=c.device)
    base = torch.floor(c).long().clamp(min=0)
    d = c - base.to(c.dtype)
    upper = base + 1 > n - 1
    d = torch.where((d <= 0) | upper, torch.zeros_like(d), d)
    step = torch.where(upper, torch.zeros_like(base), torch.ones_like(base))
    base = torch.minimum(base, n - 1)

    def v(a: int, b: int, e: int) -> Tensor:
        return gather(volume, base + step * torch.tensor([a, b, e], device=c.device))

    d0, d1, d2 = d.unbind(-1)
    x00 = v(0, 0, 0) + (v(1, 0, 0) - v(0, 0, 0)) * d0
    x10 = v(0, 1, 0) + (v(1, 1, 0) - v(0, 1, 0)) * d0
    xx0 = x00 + (x10 - x00) * d1
    x01 = v(0, 0, 1) + (v(1, 0, 1) - v(0, 0, 1)) * d0
    x11 = v(0, 1, 1) + (v(1, 1, 1) - v(0, 1, 1)) * d0
    xx1 = x01 + (x11 - x01) * d1
    return xx0 + (xx1 - xx0) * d2


def sample_linear_gradient(volume: Tensor, c: Tensor) -> Tensor:
    """The derivative of :func:`sample_linear` with respect to ``c``, of shape ``c.shape``, along x, y and z.

    Within a cell, each component is the difference across the cell along its axis, interpolated linearly along the
    two others. At a grid node, where linear interpolation has a kink, it is the one-sided difference towards the next
    node (the cell that :func:`sample_linear` uses there); it is zero where the edges are replicated, below index 0
    and from the last index on.
    """
    nz, ny, nx = volume.shape
    n = torch.tensor([nx, ny, nz], device=c.device)
    base = torch.floor(c).long().clamp(min=0)
    d = c - base.to(c.dtype)
    upper = base + 1 > n - 1
    d = torch.where((d <= 0) | upper, torch.zeros_like(d), d)
    step = torch.where(upper, torch.zeros_like(base), torch.ones_like(base))
    base = torch.minimum(base, n - 1)
    live = (c >= 0) & ~upper

    def v(a: int, b: int, e: int) -> Tensor:
        return gather(volume, base + step * torch.tensor([a, b, e], device=c.device))

    def lerp(lo: Tensor, hi: Tensor, t: Tensor) -> Tensor:
        return lo + (hi - lo) * t

    v000, v100, v010, v110 = v(0, 0, 0), v(1, 0, 0), v(0, 1, 0), v(1, 1, 0)
    v001, v101, v011, v111 = v(0, 0, 1), v(1, 0, 1), v(0, 1, 1), v(1, 1, 1)
    d0, d1, d2 = d.unbind(-1)
    gx = lerp(lerp(v100 - v000, v110 - v010, d1), lerp(v101 - v001, v111 - v011, d1), d2)
    gy = lerp(lerp(v010 - v000, v110 - v100, d0), lerp(v011 - v001, v111 - v101, d0), d2)
    gz = lerp(lerp(v001 - v000, v101 - v100, d0), lerp(v011 - v010, v111 - v110, d0), d1)
    return torch.stack([gx, gy, gz], -1) * live.to(c.dtype)


def resample(
    source: Image, target: Image, interpolator: str = "nearest", default: float = 0.0, threads: int | None = None
) -> Tensor:
    """``sitk.Resample(source, target, Euler3DTransform(), interpolator, default)``: ``source`` on ``target``'s grid.

    As ITK 4.13's ``ResampleImageFilter`` computes it for a linear transform (``LinearThreadedGenerateData``): the
    output is split into ``threads`` bands along its slowest axis of size above 1; each thread takes ``delta``, the
    difference of the continuous indices in ``source`` of its first pixel and of the next one along x, and along each
    row adds it to the continuous index of the row's first pixel, one pixel after the other. A pixel is inside if
    ``-0.5 <= c < n - 0.5`` (``IsInsideBuffer``); nearest neighbour rounds with ``RoundHalfIntegerUp``. The identity
    transform maps every point to itself exactly. The indices and points are ITK's
    (:class:`~piazzi.benchmark._niftymic._itk_geometry.ItkGeometry`).

    Args:
        source (Image): the image to resample.
        target (Image): the grid, whose voxels are ignored.
        interpolator (str, optional): ``"nearest"`` or ``"linear"``. Default: ``"nearest"``
        default (float, optional): the value outside ``source``'s buffer. Default: ``0.0``
        threads (int, optional): ITK's number of threads. Default: ITK's default

    Returns:
        Tensor: the resampled voxels, of shape ``target.data.shape``, in ``source.data``'s dtype.
    """
    from ._itk_geometry import ItkGeometry, round_half_integer_up
    from ._itk_registration import itk_default_threads

    threads = itk_default_threads() if threads is None else threads
    device = target.data.device
    nx, ny, nz = target.size
    t_geometry, s_geometry = ItkGeometry.of(target), ItkGeometry.of(source)

    def to_source(index: Tensor) -> Tensor:
        return s_geometry.point_to_continuous_index(t_geometry.index_to_point(index.to(torch.float64)))

    # the first pixel of every row, (nz, ny, 3), and each row's thread's delta
    k, j = torch.meshgrid(torch.arange(nz, device=device), torch.arange(ny, device=device), indexing="ij")
    first = torch.stack([torch.zeros_like(k), j, k], -1)
    axis = 2 if nz > 1 else (1 if ny > 1 else 0)
    length = (nx, ny, nz)[axis]
    per = math.ceil(length / threads)
    band_start = (first[..., axis] // per) * per if axis > 0 else torch.zeros_like(k)
    thread_first = first.clone()
    if axis > 0:
        thread_first[..., axis] = band_start
        thread_first[..., :axis] = 0
    step = thread_first.clone()
    step[..., 0] += 1
    delta = to_source(step) - to_source(thread_first)
    start = to_source(first)
    # c_i = c_{i-1} + delta, one addition after the other: cumsum on the CPU adds in order from the first term
    terms = torch.cat([start[..., None, :], delta[..., None, :].expand(nz, ny, nx - 1, 3)], 2)
    c = terms.cpu().cumsum(2).to(device)  # (nz, ny, nx, 3)
    n = torch.tensor(source.size, dtype=torch.float64, device=device)
    inside = ((c >= -0.5) & (c < n - 0.5)).all(-1)
    if interpolator == "nearest":
        index = torch.where(inside[..., None], round_half_integer_up(c).long(), torch.zeros_like(c, dtype=torch.long))
        values = gather(source.data, index)
        return torch.where(inside, values, torch.full_like(values, default))
    values = sample_linear(source.data.to(torch.float64), torch.where(inside[..., None], c, torch.zeros_like(c)))
    return torch.where(inside, values, torch.full_like(values, default)).to(source.data.dtype)


def bounding_box(mask: Tensor) -> tuple[list[int], list[int]]:
    """The half-open index ranges ``[lo, hi)`` along ``x``, ``y`` and ``z`` of the non-zero voxels of ``mask``."""
    nonzero = mask.nonzero()  # (n, 3) in (k, j, i)
    if len(nonzero) == 0:
        raise ValueError("the mask is empty")
    lo = nonzero.amin(0).flip(0).tolist()
    hi = (nonzero.amax(0).flip(0) + 1).tolist()
    return lo, hi


def crop(image: Image, lo: list[int], hi: list[int]) -> Image:
    """``image[x0:x1, y0:y1, z0:z1]`` in SimpleITK's slicing: the origin moves to the first voxel kept.

    ``SliceImageFilter`` places it with ``TransformIndexToPhysicalPoint``, ITK's arithmetic.
    """
    from ._itk_geometry import ItkGeometry  # imports this module

    data = image.data[lo[2] : hi[2], lo[1] : hi[1], lo[0] : hi[0]]
    shift = torch.tensor(lo, dtype=torch.float64, device=image.origin.device)
    origin = ItkGeometry.of(image).index_to_point(shift)
    return Image(data, origin, image.spacing.clone(), image.direction.clone())


def binary_dilate_ball1(mask: Tensor) -> Tensor:
    """SimpleITK's ``BinaryDilate`` with a Ball kernel of radius 1: the 3 x 3 x 3 cube without its 8 corners.

    ``FlatStructuringElement::Ball(1)`` keeps the offsets ``d`` with ``|d|^2 <= (1 + 0.5)^2``, 19 voxels; outside the
    image counts as background (``BoundaryToForeground`` off).
    """
    kernel = torch.ones(3, 3, 3, dtype=torch.float64, device=mask.device)
    for corner in [(a, b, c) for a in (0, 2) for b in (0, 2) for c in (0, 2)]:
        kernel[corner] = 0
    hit = F.conv3d(mask.to(torch.float64)[None, None], kernel[None, None], padding=1)[0, 0]
    return (hit > 0).to(torch.uint8)


def round_half_even(x: float) -> int:
    """NumPy's ``np.round``, which NiftyMIC uses for sizes and margins: half to even."""
    return round(x)


# ---------------------------------------------------------------------------------------------------------------
# NIfTI


def _qto_xyz(raw: bytes) -> Tensor:
    """``nifti_quatern_to_mat44``: the qform's matrix (RAS, spacing included), computed in double, stored in float32."""
    b, c, d = (float(v) for v in struct.unpack_from("<3f", raw, 256))
    qx, qy, qz = (float(v) for v in struct.unpack_from("<3f", raw, 268))
    pixdim = struct.unpack_from("<8f", raw, 76)
    a = 1.0 - (b * b + c * c + d * d)
    if a < 1.0e-7:  # renormalise: a rotation by 180 degrees
        a = 1.0 / math.sqrt(b * b + c * c + d * d)
        b, c, d, a = b * a, c * a, d * a, 0.0
    else:
        a = math.sqrt(a)
    xd, yd, zd = (float(v) if v > 0 else 1.0 for v in pixdim[1:4])
    if pixdim[0] < 0:
        zd = -zd
    m = [
        [(a * a + b * b - c * c - d * d) * xd, 2.0 * (b * c - a * d) * yd, 2.0 * (b * d + a * c) * zd, qx],
        [2.0 * (b * c + a * d) * xd, (a * a + c * c - b * b - d * d) * yd, 2.0 * (c * d - a * b) * zd, qy],
        [2.0 * (b * d - a * c) * xd, 2.0 * (c * d + a * b) * yd, (a * a + d * d - c * c - b * b) * zd, qz],
    ]
    return torch.tensor(m, dtype=torch.float32).to(torch.float64)


def read_nifti_itk(path: str | Path, pixel: str = "float64") -> Image:
    """Read a NIfTI-1 image as ``sitk.ReadImage`` in SimpleITK 1.2.4 (ITK 4.13) reads it.

    The voxels are ``float32(raw * scl_slope + scl_inter)`` when the scaling is not the identity (ITK promotes the
    pixel type to float32), then cast to ``pixel``; ``"uint8"`` is a C cast, as for a mask. The geometry is
    converted to LPS from the qform if it has one, else from the sform, as ITK 4.13 does.

    Args:
        path (str or Path): the ``.nii`` or ``.nii.gz`` file.
        pixel (str, optional): ``"float64"`` or ``"uint8"``. Default: ``"float64"``

    Returns:
        Image: the image, on the CPU.
    """
    path = Path(path)
    raw = path.read_bytes()
    if path.suffix == ".gz":
        raw = gzip.decompress(raw)
    if len(raw) < 348 or struct.unpack_from("<i", raw, 0)[0] != 348:
        raise ValueError(f"{path} is not a little-endian single-file NIfTI-1 image")
    ndim, *dims = struct.unpack_from("<8h", raw, 40)
    shape = tuple(dims[:ndim])
    while len(shape) > 3 and shape[-1] == 1:
        shape = shape[:-1]
    if len(shape) != 3:
        raise ValueError(f"{path} has shape {tuple(dims[:ndim])}; a 3D image is expected")
    code = struct.unpack_from("<h", raw, 70)[0]
    if code not in NIFTI_DTYPES:
        raise ValueError(f"{path} has the NIfTI datatype {code}, which is not supported")
    offset = int(struct.unpack_from("<f", raw, 108)[0])
    slope, intercept = struct.unpack_from("<2f", raw, 112)
    qform_code, sform_code = struct.unpack_from("<2h", raw, 252)
    data = torch.frombuffer(bytearray(raw), dtype=NIFTI_DTYPES[code], count=math.prod(shape), offset=offset)
    data = data.reshape(shape[::-1])
    scaled = slope != 0 and not (slope == 1 and intercept == 0)
    if scaled:
        data = (data.to(torch.float64) * float(slope) + float(intercept)).to(torch.float32)
    data = data.to(torch.float64) if pixel == "float64" else data.to(torch.int64).to(torch.uint8)

    # ITK 4.13 (NiftiImageIO::SetImageIOOrientationFromNIfTI) takes the qform when qform_code > 0, else the sform;
    # the direction is each float32 column of that matrix, normalised in double; the spacing is pixdim.
    if qform_code <= 0 and sform_code <= 0:
        raise ValueError(f"{path} has neither an sform nor a qform")
    if qform_code > 0:
        matrix = _qto_xyz(raw)
    else:
        matrix = torch.tensor(struct.unpack_from("<12f", raw, 280), dtype=torch.float64).reshape(3, 4)
    pixdim = struct.unpack_from("<8f", raw, 76)
    spacing = torch.tensor([float(p) for p in pixdim[1:4]], dtype=torch.float64)
    rotation = matrix[:, :3] / _libm.sqrt(matrix[:, :3].square().sum(0))
    translation = matrix[:, 3]
    flip = torch.tensor(LPS, dtype=torch.float64)
    return Image(data, flip * translation, spacing, flip[:, None] * rotation)


def write_nifti_itk(path: str | Path, image: Image, dtype: torch.dtype = torch.float32) -> None:
    """Write an image as a gzipped NIfTI-1 file, as ``sitk.WriteImage`` would, with its sform and qform set.

    Args:
        path (str or Path): the ``.nii.gz`` file to write.
        image (Image): the image.
        dtype (torch.dtype, optional): ``torch.float32`` or ``torch.uint8``. Default: ``torch.float32``
    """
    nz, ny, nx = image.data.shape
    flip = torch.tensor(LPS, dtype=torch.float64)
    direction = (flip[:, None] * image.direction.cpu()).double()
    spacing = image.spacing.cpu().double()
    origin = flip * image.origin.cpu().double()
    header = bytearray(352)
    struct.pack_into("<i", header, 0, 348)
    struct.pack_into("<8h", header, 40, 3, nx, ny, nz, 1, 1, 1, 1)
    code, bits = (16, 32) if dtype == torch.float32 else (2, 8)
    struct.pack_into("<2h", header, 70, code, bits)
    qfac = -1.0 if torch.linalg.det(direction) < 0 else 1.0
    struct.pack_into("<8f", header, 76, qfac, *spacing.tolist(), 1.0, 0.0, 0.0, 0.0)
    struct.pack_into("<f", header, 108, 352.0)
    struct.pack_into("<f", header, 112, 1.0)
    struct.pack_into("<b", header, 123, 10)  # xyzt_units: mm and seconds
    struct.pack_into("<2h", header, 252, 1, 1)
    r = direction.clone()
    r[:, 2] *= qfac
    trace = r.trace().item()
    a = 0.5 * math.sqrt(max(1.0 + trace, 0.0))
    if a > 1e-4:
        b = 0.25 * (r[2, 1] - r[1, 2]).item() / a
        c = 0.25 * (r[0, 2] - r[2, 0]).item() / a
        d = 0.25 * (r[1, 0] - r[0, 1]).item() / a
    else:  # rotation by about 180 degrees: take the largest diagonal term
        xd = math.sqrt(max(1.0 + r[0, 0].item() - r[1, 1].item() - r[2, 2].item(), 0.0))
        yd = math.sqrt(max(1.0 - r[0, 0].item() + r[1, 1].item() - r[2, 2].item(), 0.0))
        zd = math.sqrt(max(1.0 - r[0, 0].item() - r[1, 1].item() + r[2, 2].item(), 0.0))
        if xd > 1.0:
            b, c, d = 0.5 * xd, 0.25 * (r[0, 1] + r[1, 0]).item() / xd, 0.25 * (r[0, 2] + r[2, 0]).item() / xd
            a = 0.25 * (r[2, 1] - r[1, 2]).item() / xd
        elif yd > 1.0:
            c, b, d = 0.5 * yd, 0.25 * (r[0, 1] + r[1, 0]).item() / yd, 0.25 * (r[1, 2] + r[2, 1]).item() / yd
            a = 0.25 * (r[0, 2] - r[2, 0]).item() / yd
        else:
            d, b, c = 0.5 * zd, 0.25 * (r[0, 2] + r[2, 0]).item() / zd, 0.25 * (r[1, 2] + r[2, 1]).item() / zd
            a = 0.25 * (r[1, 0] - r[0, 1]).item() / zd
        if a < 0:
            b, c, d = -b, -c, -d
    struct.pack_into("<3f", header, 256, b, c, d)
    struct.pack_into("<3f", header, 268, *origin.tolist())
    rows = torch.cat([direction * spacing, origin[:, None]], 1)
    struct.pack_into("<12f", header, 280, *rows.flatten().tolist())
    struct.pack_into("<4s", header, 344, b"n+1\x00")
    values = bytes(image.data.detach().cpu().to(dtype).contiguous().view(torch.uint8).flatten().tolist())
    Path(path).write_bytes(gzip.compress(bytes(header) + values))
