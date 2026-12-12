"""NiftyReg 1.5.68's ``reg_aladin -rigOnly`` (symmetric block matching), as NiftyMIC runs it, in float32 as NiftyReg.

Ported from NiftyReg (commit ``7e2d5b69``: ``reg_aladin.cpp``, ``_reg_aladin.cpp``, ``_reg_aladin_sym.cpp``,
``cpu/_reg_blockMatching.cpp``, ``cpu/_reg_globalTrans.cpp``, ``cpu/_reg_resampling.cpp``, ``cpu/_reg_tools.cpp``,
``cpu/_reg_maths.cpp``, ``cpu/_reg_maths_eigen.cpp``, ``reg-io/nifti/nifti1_io.c``; BSD licence) and from ITK 4.13's
``itkNiftiImageIO.cxx`` (the header SimpleITK writes; Apache License 2.0). Values that NiftyReg stores in float32
are rounded to float32 at the same places, and its double computations are done in float64 in the same order.

NiftyMIC registers every stack (``-ref``, with its mask) to a copy of the target stack (``-flo``, with its mask):
three levels of an image pyramid, 10, 5 and 5 iterations, each matching the 50 % of 4x4x4 blocks with the largest
variance within 3 voxels by absolute NCC, both ways, fitting a rigid transform to the best half of the matches by
least trimmed squares, and averaging the forward and the inverted backward transform in the matrix logarithm.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import Tensor

from . import _libm
from ._eigen import expm, jacobi_svd, logm
from ._image import Image

F32 = torch.float32
F64 = torch.float64
NAN = float("nan")
FLT_MAX = 3.4028234663852886e38
BLOCK = 4
CAPTURE = 3
LEVELS = 3
MAX_IT = 5
PERCENT_BLOCKS = 50
PERCENT_INLIERS = 50
LTS_ITERATIONS = 30
LTS_TOLERANCE = 0.001
FLIP = torch.diag(torch.tensor([-1.0, -1.0, 1.0, 1.0], dtype=F64))


def f32(x: Tensor) -> Tensor:
    """Round to float32 and return float64 (a float32 value held in float64)."""
    return x.to(F32).to(F64)


def _mul3(m: Tensor, v: Tensor, translate: bool = True) -> Tensor:
    """``reg_mat44_mul(mat44, in, out)`` without the final rounding: ``m00 v0 + m01 v1 + m02 v2 + m03`` in float64."""
    rows = []
    for i in range(3):
        acc = m[i, 0] * v[..., 0] + m[i, 1] * v[..., 1]
        acc = acc + m[i, 2] * v[..., 2]
        if translate:
            acc = acc + m[i, 3]
        rows.append(acc)
    return torch.stack(rows, -1)


def mat44_mul(a: Tensor, b: Tensor) -> Tensor:
    """``reg_mat44_mul(mat44, mat44)``: double sums of float32 entries, rounded to float32."""
    out = torch.zeros(4, 4, dtype=F64, device=a.device)
    for i in range(4):
        for j in range(4):
            acc = a[i, 0] * b[0, j] + a[i, 1] * b[1, j]
            acc = acc + a[i, 2] * b[2, j]
            out[i, j] = acc + a[i, 3] * b[3, j]
    return f32(out)


def mat44_inverse(r: Tensor) -> Tensor:
    """``nifti_mat44_inverse``: cofactors in double, rounded to float32."""
    r11, r12, r13, v1 = r[0]
    r21, r22, r23, v2 = r[1]
    r31, r32, r33, v3 = r[2]
    deti = r11 * r22 * r33 - r11 * r32 * r23 - r21 * r12 * r33 + r21 * r32 * r13 + r31 * r12 * r23 - r31 * r22 * r13
    deti = torch.where(deti != 0, _libm.reciprocal(deti), deti)
    q = torch.zeros(4, 4, dtype=F64, device=r.device)
    q[0, 0] = deti * (r22 * r33 - r32 * r23)
    q[0, 1] = deti * (-r12 * r33 + r32 * r13)
    q[0, 2] = deti * (r12 * r23 - r22 * r13)
    q[0, 3] = deti * (
        -r12 * r23 * v3 + r12 * v2 * r33 + r22 * r13 * v3 - r22 * v1 * r33 - r32 * r13 * v2 + r32 * v1 * r23
    )
    q[1, 0] = deti * (-r21 * r33 + r31 * r23)
    q[1, 1] = deti * (r11 * r33 - r31 * r13)
    q[1, 2] = deti * (-r11 * r23 + r21 * r13)
    q[1, 3] = deti * (
        r11 * r23 * v3 - r11 * v2 * r33 - r21 * r13 * v3 + r21 * v1 * r33 + r31 * r13 * v2 - r31 * v1 * r23
    )
    q[2, 0] = deti * (r21 * r32 - r31 * r22)
    q[2, 1] = deti * (-r11 * r32 + r31 * r12)
    q[2, 2] = deti * (r11 * r22 - r21 * r12)
    q[2, 3] = deti * (
        -r11 * r22 * v3 + r11 * r32 * v2 + r21 * r12 * v3 - r21 * r32 * v1 - r31 * r12 * v2 + r31 * r22 * v1
    )
    q[3, 3] = 1.0 if float(deti) != 0 else 0.0
    return f32(q)


def _r32(x: float) -> float:
    """Round a Python float to float32."""
    return float(torch.tensor(x, dtype=F32))


def _mat33_inverse(r: Tensor) -> Tensor:
    """``nifti_mat33_inverse``: double, rounded to float32."""
    m = torch.zeros(4, 4, dtype=F64, device=r.device)
    m[:3, :3] = r
    m[3, 3] = 1.0
    return mat44_inverse(m)[:3, :3]


def _determ(r: Tensor) -> float:
    r11, r12, r13 = r[0].tolist()
    r21, r22, r23 = r[1].tolist()
    r31, r32, r33 = r[2].tolist()
    d = r11 * r22 * r33 - r11 * r32 * r23 - r21 * r12 * r33 + r21 * r32 * r13 + r31 * r12 * r23 - r31 * r22 * r13
    return float(torch.tensor(d, dtype=F32))


def _rownorm(a: Tensor) -> float:
    """``nifti_mat33_rownorm``: ``fabs`` returns double, so each row sum is rounded to float32 once."""
    b = a.abs()
    return float(f32((b[:, 0] + b[:, 1]) + b[:, 2]).max())


def _colnorm(a: Tensor) -> float:
    return _rownorm(a.T)


def _polar(a: Tensor) -> Tensor:
    """``nifti_mat33_polar`` in float32: the orthogonal matrix closest to ``a``."""
    x = a.clone()
    gam = _determ(x)
    while gam == 0.0:
        gam = _r32(0.00001 * (0.001 + _rownorm(x)))
        x = f32(x + gam * torch.eye(3, dtype=F64, device=a.device))
        gam = _determ(x)
    dif = 1.0
    k = 0
    while True:
        y = _mat33_inverse(x)
        if dif > 0.3:
            # float * float and float / float are float32 operations; sqrt and 1.0 / gam are double
            alp = _r32(math.sqrt(_r32(_rownorm(x) * _colnorm(x))))
            bet = _r32(math.sqrt(_r32(_rownorm(y) * _colnorm(y))))
            gam = _r32(math.sqrt(_r32(bet / alp)))
            gmi = _r32(1.0 / gam)
        else:
            gam = gmi = 1.0
        z = f32(0.5 * (f32(gam * x) + f32(gmi * y.T)))
        dif = _r32(sum(float(v) for v in f32(z - x).abs().flatten().tolist()))
        k += 1
        if k > 100 or dif < 3.0e-6:
            break
        x = z
    return z


@dataclass
class Header:
    """The qform of a NIfTI header as float32 values: quaternion ``(b, c, d)``, offset, pixdim and ``qfac``."""

    quatern: tuple[float, float, float]
    offset: tuple[float, float, float]
    pixdim: tuple[float, float, float]
    qfac: float

    def qto_xyz(self, device: torch.device | str = "cpu") -> Tensor:
        """``nifti_quatern_to_mat44``: double arithmetic, float32 result."""
        return quatern_to_mat44(*self.quatern, *self.offset, *self.pixdim, self.qfac).to(device)


def nifti_header(image: Image) -> Header:
    """The qform that SimpleITK 1.2.4 (ITK 4.13) writes for ``image``, which NiftyReg reads: it writes no sform.

    ITK negates the x and y components of the direction, orthogonalises it with ``nifti_make_orthog_mat44`` (rows
    normalised, then the polar factor, in float32), stores the origin, negated in x and y, in float32, and converts
    that matrix with ``nifti_mat44_to_quatern``; ``pixdim`` is the spacing in float32 and ``sform_code`` is 0.
    NiftyMIC's ``fslorient -copyqform2sform`` is not installed in its image, so the header stays so.
    """
    d = image.direction.to(F64).cpu()
    q = f32(torch.stack([d[:, 0], d[:, 1], d[:, 2]]) * torch.tensor([-1.0, -1.0, 1.0], dtype=F64))
    for i in range(3):
        val = float(f32(f32(f32(q[i, 0] * q[i, 0]) + f32(q[i, 1] * q[i, 1])) + f32(q[i, 2] * q[i, 2])))
        if val > 0:
            q[i] = f32(q[i] * (1.0 / math.sqrt(val)))
    r = _polar(q).T  # mat44_transpose of the orthogonal rows
    o = image.origin.to(F64).cpu().tolist()
    offset = (_r32(-o[0]), _r32(-o[1]), _r32(o[2]))
    # nifti_mat44_to_quatern
    rr = r.tolist()
    xd, yd, zd = (math.sqrt(sum(rr[k][j] ** 2 for k in range(3))) for j in range(3))
    cols = [[rr[k][j] / (xd, yd, zd)[j] for j in range(3)] for k in range(3)]
    p = _polar(f32(torch.tensor(cols, dtype=F64))).tolist()
    (r11, r12, r13), (r21, r22, r23), (r31, r32, r33) = p
    det = r11 * r22 * r33 - r11 * r32 * r23 - r21 * r12 * r33 + r21 * r32 * r13 + r31 * r12 * r23 - r31 * r22 * r13
    if det > 0:
        qfac = 1.0
    else:
        qfac = -1.0
        r13, r23, r33 = -r13, -r23, -r33
    a = r11 + r22 + r33 + 1.0
    if a > 0.5:
        a = 0.5 * math.sqrt(a)
        b = 0.25 * (r32 - r23) / a
        c = 0.25 * (r13 - r31) / a
        dd = 0.25 * (r21 - r12) / a
    else:
        xd = 1.0 + r11 - (r22 + r33)
        yd = 1.0 + r22 - (r11 + r33)
        zd = 1.0 + r33 - (r11 + r22)
        if xd > 1.0:
            b = 0.5 * math.sqrt(xd)
            c = 0.25 * (r12 + r21) / b
            dd = 0.25 * (r13 + r31) / b
            a = 0.25 * (r32 - r23) / b
        elif yd > 1.0:
            c = 0.5 * math.sqrt(yd)
            b = 0.25 * (r12 + r21) / c
            dd = 0.25 * (r23 + r32) / c
            a = 0.25 * (r13 - r31) / c
        else:
            dd = 0.5 * math.sqrt(zd)
            b = 0.25 * (r13 + r31) / dd
            c = 0.25 * (r23 + r32) / dd
            a = 0.25 * (r21 - r12) / dd
        if a < 0.0:
            b, c, dd = -b, -c, -dd
    sx, sy, sz = image.spacing.to(F64).cpu().tolist()
    return Header((_r32(b), _r32(c), _r32(dd)), offset, (_r32(sx), _r32(sy), _r32(sz)), qfac)


def quatern_to_mat44(
    qb: float, qc: float, qd: float, qx: float, qy: float, qz: float, dx: float, dy: float, dz: float, qfac: float
) -> Tensor:
    """``nifti_quatern_to_mat44``: the qform's matrix, computed in double from float32 inputs, stored in float32."""
    b, c, d = qb, qc, qd
    a = 1.0 - (b * b + c * c + d * d)
    if a < 1.0e-7:
        a = 1.0 / math.sqrt(b * b + c * c + d * d)
        b, c, d, a = b * a, c * a, d * a, 0.0
    else:
        a = math.sqrt(a)
    xd = dx if dx > 0.0 else 1.0
    yd = dy if dy > 0.0 else 1.0
    zd = dz if dz > 0.0 else 1.0
    if qfac < 0.0:
        zd = -zd
    m = [
        [(a * a + b * b - c * c - d * d) * xd, 2.0 * (b * c - a * d) * yd, 2.0 * (b * d + a * c) * zd, qx],
        [2.0 * (b * c + a * d) * xd, (a * a + c * c - b * b - d * d) * yd, 2.0 * (c * d - a * b) * zd, qy],
        [2.0 * (b * d - a * c) * xd, 2.0 * (c * d + a * b) * yd, (a * a + d * d - c * c - b * b) * zd, qz],
        [0.0, 0.0, 0.0, 1.0],
    ]
    return f32(torch.tensor(m, dtype=F64))


@dataclass
class Level:
    """One level of the pyramid: float32 values (held in float64), active mask, its header and its matrices."""

    data: Tensor  # (nz, ny, nx)
    mask: Tensor  # (nz, ny, nx), bool
    header: Header
    sto_xyz: Tensor  # the voxel-to-world matrix NiftyReg uses (the qto_xyz here: sform_code is 0)
    sto_ijk: Tensor

    @staticmethod
    def of(data: Tensor, mask: Tensor, header: Header) -> Level:
        """A level with its matrices from ``header``."""
        xyz = header.qto_xyz(data.device)
        return Level(data, mask, header, xyz, mat44_inverse(xyz))


def _kernel(device: torch.device) -> Tensor:
    """The 5 float32 taps of NiftyReg's Gaussian with sigma = 0.7355 voxel (radius ``int(0.7355 * 3.0f) = 2``)."""
    s = float(torch.tensor(0.7355, dtype=F32))
    taps = [math.exp(-(i * i) / (2.0 * s * s)) / (s * 2.506628274631) for i in range(-2, 3)]
    return f32(torch.tensor(taps, dtype=F64, device=device))


def _convolve_line(x: Tensor, kernel: Tensor) -> Tensor:
    """One pass of ``reg_tools_kernelConvolution_core`` (SSE3 build) along the last dimension, float32 values."""
    n = x.shape[-1]
    radius = 2
    out = []
    for i in range(n):
        pre, post = i - radius, i + radius + 1
        k0 = 0
        if pre < 0:
            k0 = -pre
            pre = 0
        post = min(post, n)
        k = pre
        kk = k0
        total: Tensor | float = 0.0
        if k < post - 3:
            # four float32 lanes, then two horizontal adds: (w3 x3 + w2 x2) + (w1 x1 + w0 x0)
            p = [f32(kernel[kk + a] * x[..., k + a]) for a in range(4)]
            total = f32(f32(p[3] + p[2]) + f32(p[1] + p[0]))
            k += 4
            kk += 4
        while k < post:
            total = total + f32(kernel[kk] * x[..., k])
            k += 1
            kk += 1
        out.append(f32(torch.as_tensor(total, dtype=F64, device=x.device).expand(x.shape[:-1])))
    return torch.stack(out, -1)


def _smooth(data: Tensor) -> Tensor:
    """``reg_tools_kernelConvolution(image, -0.7355, GAUSSIAN)``: x, y then z, intensity and density, then the ratio."""
    kernel = _kernel(data.device)
    finite = torch.isfinite(data)
    intensity = torch.where(finite, data, torch.zeros_like(data))
    density = finite.to(F64)
    for dim in (2, 1, 0):
        if data.shape[dim] > 1:
            intensity = _convolve_line(intensity.movedim(dim, -1), kernel).movedim(-1, dim)
            density = _convolve_line(density.movedim(dim, -1), kernel).movedim(-1, dim)
    return torch.where(finite, f32(intensity / density), torch.full_like(data, NAN))


def _downsample(level: Level, smooth: bool) -> Level:
    """``reg_downsampleImage(image, type, axes)``: every other voxel along the axes with ``n / 2 >= 32``."""
    nz, ny, nx = level.data.shape
    axes = [nx // 2 >= 32, ny // 2 >= 32, nz // 2 >= 32]
    data = _smooth(level.data) if smooth else level.data
    sl = tuple(slice(None, None, 2) if axes[2 - d] else slice(None) for d in range(3))
    h = level.header
    px, py, pz = (_r32(p * 2.0) if axes[i] and p > 0 else p for i, p in enumerate(h.pixdim))
    return Level.of(data[sl], level.mask[sl], Header(h.quatern, h.offset, (px, py, pz), h.qfac))


def pyramid(image: Tensor, mask: Tensor, header: Header, levels: int = LEVELS) -> list[Level]:
    """``reg_createImagePyramid`` and ``reg_createMaskPyramid``: levels from coarsest to finest."""
    out = [Level.of(f32(image.to(F64)), mask != 0, header)]
    for _ in range(levels - 1):
        fine = out[0]
        coarse = _downsample(fine, smooth=True)
        coarse_mask = _downsample(Level(fine.mask.to(F64), fine.mask, fine.header, fine.sto_xyz, fine.sto_ijk), False)
        out.insert(0, Level(coarse.data, coarse_mask.mask, coarse.header, coarse.sto_xyz, coarse.sto_ijk))
    return out


def _heap_sort(values: list[float], index: list[int]) -> None:
    """``reg_heapSort`` (Numerical Recipes' ``hpsort``), in place, ascending."""
    n = len(values)
    a = [0.0, *values]
    ix = [0, *index]
    ell = (n >> 1) + 1
    ir = n
    while True:
        if ell > 1:
            ell -= 1
            val = a[ell]
            ival = ix[ell]
        else:
            val = a[ir]
            ival = ix[ir]
            a[ir] = a[1]
            ix[ir] = ix[1]
            ir -= 1
            if ir == 1:
                a[1] = val
                ix[1] = ival
                break
        i = ell
        j = ell + ell
        while j <= ir:
            if j < ir and a[j] < a[j + 1]:
                j += 1
            if val < a[j]:
                a[i] = a[j]
                ix[i] = ix[j]
                i = j
                j <<= 1
            else:
                break
        a[i] = val
        ix[i] = ival
    values[:] = a[1:]
    index[:] = ix[1:]


def _block_values(data: Tensor, mask: Tensor, corners: Tensor, shift: Tensor | None = None) -> tuple[Tensor, Tensor]:
    """Values and validity (inside, finite, in the mask) of the 64 slots of blocks at ``corners`` (+ ``shift``).

    Returns:
        tuple: values and validity, of shape ``corners.shape[:-1] + (64,)``, slots in z, y, x order.
    """
    device = data.device
    r = torch.arange(BLOCK, device=device)
    offsets = torch.stack(torch.meshgrid(r, r, r, indexing="ij"), -1).reshape(-1, 3).flip(-1)  # (64, 3) as x, y, z
    pos = corners[..., None, :] + offsets
    if shift is not None:
        pos = pos + shift
    nz, ny, nx = data.shape
    size = torch.tensor([nx, ny, nz], device=device)
    inside = ((pos >= 0) & (pos < size)).all(-1)
    p = torch.where(inside[..., None], pos, torch.zeros_like(pos))
    flat = (p[..., 2] * ny + p[..., 1]) * nx + p[..., 0]
    values = data.reshape(-1)[flat]
    valid = inside & torch.isfinite(values) & mask.reshape(-1)[flat]
    return torch.where(inside, values, torch.full_like(values, NAN)), valid


@dataclass
class Blocks:
    """The active blocks of one level and direction: their corners (voxel x, y, z) in rank order."""

    corners: Tensor  # (A, 3) long


def active_blocks(level: Level) -> Blocks:
    """``initialise_block_matching_method`` and ``_reg_set_active_blocks`` (3D blocks)."""
    device = level.data.device
    nz, ny, nx = level.data.shape
    nb = [math.ceil(nx / BLOCK), math.ceil(ny / BLOCK), math.ceil(nz / BLOCK)]
    total = nb[0] * nb[1] * nb[2]
    active = int(float(total) * (PERCENT_BLOCKS / 100.0))
    k, j, i = torch.meshgrid(*(torch.arange(n, device=device) for n in reversed(nb)), indexing="ij")
    corners = torch.stack([i, j, k], -1).reshape(-1, 3) * BLOCK  # block index order: i fastest
    values, valid = _block_values(level.data, level.mask, corners)
    values32 = values.to(F32)
    finite = torch.isfinite(values32)
    mean = torch.zeros(total, dtype=F32, device=device)
    count = torch.zeros(total, dtype=F32, device=device)
    for s in range(BLOCK**3):
        mean = mean + torch.where(valid[:, s], values32[:, s], torch.zeros_like(mean))
        count = count + valid[:, s].to(F32)
    mean = mean / count
    variance = torch.zeros(total, dtype=F32, device=device)
    for s in range(BLOCK**3):
        d = mean - values32[:, s]
        variance = variance + torch.where(finite[:, s], d * d, torch.zeros_like(variance))
    variance = variance / count
    usable = (count > BLOCK**3 // 2) & (variance > 0)
    var_list = torch.where(usable, variance, torch.full_like(variance, -1.0)).tolist()
    unusable = int((~usable).sum())
    active = min(active, total - unusable)
    order = list(range(total))
    _heap_sort(var_list, order)
    ranked = order[::-1][:active]  # largest variance first
    if active < 2:
        raise RuntimeError("reg_aladin: fewer than 2 active blocks")
    return Blocks(corners[torch.tensor(ranked, device=device)])


def warp(floating: Level, reference: Level, transform: Tensor) -> Tensor:
    """``reg_affine_deformationField3D`` and trilinear ``ResampleImage3D`` with NaN padding, on the reference grid."""
    device = reference.data.device
    nz, ny, nx = reference.data.shape
    m = mat44_mul(transform, reference.sto_xyz)
    z, y, x = torch.meshgrid(*(torch.arange(n, dtype=F64, device=device) for n in (nz, ny, nx)), indexing="ij")
    voxel = torch.stack([x, y, z], -1)
    world = f32(_mul3(m, voxel))
    position = f32(_mul3(floating.sto_ijk, world))
    previous = torch.floor(position)
    relative = (position - previous).clamp(min=0.0)
    previous = previous.long()
    fz, fy, fx = floating.data.shape
    size = torch.tensor([fx, fy, fz], device=device)
    inside = ((previous >= 0) & (previous + 1 < size)).all(-1)
    p = torch.where(inside[..., None], previous, torch.zeros_like(previous))
    flat_data = floating.data.reshape(-1)
    intensity: Tensor = torch.zeros(nz, ny, nx, dtype=F64, device=device)
    for c in range(2):
        zb = relative[..., 2] if c else 1.0 - relative[..., 2]
        y_temp = torch.zeros_like(intensity)
        for b in range(2):
            yb = relative[..., 1] if b else 1.0 - relative[..., 1]
            x_temp = torch.zeros_like(intensity)
            for a in range(2):
                xb = relative[..., 0] if a else 1.0 - relative[..., 0]
                idx = ((p[..., 2] + c) * fy + p[..., 1] + b) * fx + p[..., 0] + a
                x_temp = x_temp + flat_data[idx] * xb
            y_temp = y_temp + x_temp * yb
        intensity = intensity + y_temp * zb
    out = torch.where(inside, f32(intensity), torch.full_like(intensity, NAN))
    return torch.where(reference.mask, out, torch.full_like(out, NAN))


def block_matching(reference: Level, warped: Tensor, blocks: Blocks, chunk: int = 1024) -> tuple[Tensor, Tensor]:
    """``block_matching_method3D``: the reference corner and the best match of each active block, in world mm.

    The 343 displacements of a block are evaluated together; the sums over the 64 voxels of a block run in NiftyReg's
    order, in float32, and the best displacement is chosen in its order (z outer, x inner), with its ``1e-7``
    hysteresis.

    Returns:
        tuple: ``refPos`` and ``warPos`` in rank order, of shape ``(A, 3)``, float32 values (``warPos`` NaN where no
        displacement was accepted).
    """
    device = reference.data.device
    r = torch.arange(-CAPTURE, CAPTURE + 1, device=device)
    nn, mm, ll = torch.meshgrid(r, r, r, indexing="ij")
    shifts = torch.stack([ll, mm, nn], -1).reshape(-1, 3)  # z outer, x inner
    hysteresis = torch.tensor(1.0e-7, dtype=F32, device=device)
    best_disp = []
    for start in range(0, len(blocks.corners), chunk):
        corners = blocks.corners[start : start + chunk]
        ref_values, ref_ov = _block_values(reference.data, reference.mask, corners)
        ref32 = ref_values.to(F32)[:, None].expand(-1, len(shifts), -1)  # (b, 343, 64)
        war_values, war_ov = _block_values(warped, reference.mask, corners[:, None, :] + shifts)
        war32 = war_values.to(F32)
        both = ref_ov[:, None] & war_ov
        zero = torch.zeros(both.shape[:2], dtype=F32, device=device)
        rmean, wmean, count = zero, zero, zero
        for a in range(BLOCK**3):
            use = both[..., a]
            rmean = rmean + torch.where(use, ref32[..., a], zero)
            wmean = wmean + torch.where(use, war32[..., a], zero)
            count = count + use.to(F32)
        enough = count > BLOCK**3 // 2
        rmean = rmean / count
        wmean = wmean / count
        rvar, wvar, cc = zero, zero, zero
        for a in range(BLOCK**3):
            use = both[..., a]
            rt = ref32[..., a] - rmean
            wt = war32[..., a] - wmean
            rvar = rvar + torch.where(use, rt * rt, zero)
            wvar = wvar + torch.where(use, wt * wt, zero)
            cc = cc + torch.where(use, rt * wt, zero)
        product = rvar * wvar
        local = torch.where(product > 0, (cc / _libm.sqrt(product)).abs(), zero)
        best_cc = torch.zeros(len(corners), dtype=F32, device=device)
        disp = torch.full((len(corners), 3), NAN, dtype=F64, device=device)
        for s_index in range(len(shifts)):
            better = enough[:, s_index] & (local[:, s_index] > best_cc)
            best_cc = torch.where(better, local[:, s_index] + hysteresis, best_cc)
            disp = torch.where(better[:, None], shifts[s_index].to(F64).expand_as(disp), disp)
        best_disp.append(disp)
    displacement = torch.cat(best_disp)
    corners = blocks.corners.to(F64)
    ref_pos = f32(_mul3(reference.sto_xyz, corners))
    war_pos = f32(_mul3(reference.sto_xyz, corners + displacement))
    return ref_pos, war_pos


def _distance(a: Tensor, b: Tensor) -> Tensor:
    """``get_square_distance3D``: the Euclidean distance, differences and squares in float32."""
    d = a.to(F32) - b.to(F32)
    s = (d[:, 0] * d[:, 0] + d[:, 1] * d[:, 1]) + d[:, 2] * d[:, 2]
    return _libm.sqrt(s).to(F64)  # sqrt(float): libstdc++'s float overload


def _sequential_sum(x: Tensor) -> Tensor:
    """Sums along the first axis, adding in order in float64 (``sum += x[j]``), as NiftyReg's loops."""
    return x.to(F64).cpu().cumsum(0)[-1].to(x.device)


def rigid_fit(p: Tensor, q: Tensor) -> Tensor:
    """``estimate_rigid_transformation3D(float**, float**, n, mat44*)``: Kabsch, as NiftyReg rounds it.

    The centroids are sequential double sums rounded to float32; the points are centred in double and stored in
    float32; ``u = p1^T q1`` (``reg_matrix2DMultiply``, sequential double sums) is stored in float32; Eigen's
    :func:`._eigen.jacobi_svd` of it, stored in float32; ``r = v u^T`` in double, stored in float32, with the last
    column of ``v`` negated if ``det(r) < 0``; and ``t = c_q - r c_p`` in double, stored in float32.
    """
    n = p.shape[0]
    cp = [_r32(c / n) for c in _sequential_sum(p).tolist()]
    cq = [_r32(c / n) for c in _sequential_sum(q).tolist()]
    p1 = f32(p - torch.tensor(cp, dtype=F64, device=p.device))
    q1 = f32(q - torch.tensor(cq, dtype=F64, device=q.device))
    products = (p1[:, :, None] * q1[:, None, :]).reshape(n, 9)  # exact: float32 values multiplied in double
    u = [[_r32(v) for v in row] for row in _sequential_sum(products).reshape(3, 3).tolist()]
    _, uu, vv = jacobi_svd(u)
    uu = [[_r32(x) for x in row] for row in uu]
    vv = [[_r32(x) for x in row] for row in vv]

    def v_ut(v: list[list[float]]) -> list[list[float]]:
        out = []
        for i in range(3):
            row = []
            for j in range(3):
                total = 0.0
                for k in range(3):
                    total += v[i][k] * uu[j][k]
                row.append(_r32(total))
            out.append(row)
        return out

    r = v_ut(vv)
    det = (
        (r[0][0] * (r[1][1] * r[2][2] - r[1][2] * r[2][1]))
        - (r[0][1] * (r[1][0] * r[2][2] - r[1][2] * r[2][0]))
        + (r[0][2] * (r[1][0] * r[2][1] - r[1][1] * r[2][0]))
    )
    if _r32(det) < 0.0:
        for row in vv:
            row[2] = -row[2]
        r = v_ut(vv)
    t = [_r32(cq[i] - (r[i][0] * cp[0] + r[i][1] * cp[1] + r[i][2] * cp[2])) for i in range(3)]
    return torch.tensor([r[0] + [t[0]], r[1] + [t[1]], r[2] + [t[2]], [0.0, 0.0, 0.0, 1.0]], dtype=F64, device=p.device)


def lts(p: Tensor, q: Tensor) -> Tensor:
    """``optimize_3D`` (rigid): least trimmed squares, the best half of the pairs, at most 30 fits."""
    fit = rigid_fit(p, q)
    keep = int(p.shape[0] * float(torch.tensor(PERCENT_INLIERS / 100.0, dtype=F32)))
    last_distance = 1.7976931348623157e308
    last = torch.zeros(4, 4, dtype=F64, device=p.device)
    for _ in range(LTS_ITERATIONS):
        moved = f32(_mul3(fit, p))
        distance = _distance(moved, q)
        order = torch.sort(distance, stable=True).indices[:keep]
        total = 0.0
        for value in distance[order].tolist():
            total += value
        if total > last_distance or (last_distance - total) < LTS_TOLERANCE:
            fit = last
            break
        last_distance = total
        last = fit
        fit = rigid_fit(p[order], q[order])
    return fit


def _optimise(transform: Tensor, ref_pos: Tensor, war_pos: Tensor) -> Tensor:
    """``optimize`` (3D, rigid): the defined matches, warped back through the current transform, then LTS."""
    defined = ~torch.isnan(war_pos[:, 0])
    if int(defined.sum()) < 4:
        raise RuntimeError("reg_aladin: not enough correspondences for a rigid transform")
    q = f32(_mul3(transform, war_pos[defined]))
    return lts(ref_pos[defined], q)


def avg2(a: Tensor, b: Tensor) -> Tensor:
    """``reg_mat44_avg2``: ``expm((logm A + logm B) / 2)`` with Eigen's ``log`` and ``exp``, as NiftyReg rounds it.

    ``reg_mat44_logm`` rounds the logarithm to float32 and NiftyReg zeroes its last row; the logs are added in double,
    rounded, halved and rounded again, and the exponential is rounded to float32.
    """
    la = [[_r32(v) for v in row] for row in logm(a.to(F64).tolist())]
    lb = [[_r32(v) for v in row] for row in logm(b.to(F64).tolist())]
    la[3] = [0.0] * 4
    lb[3] = [0.0] * 4
    half = [[_r32(_r32(x + y) * 0.5) for x, y in zip(ra, rb, strict=True)] for ra, rb in zip(la, lb, strict=True)]
    return torch.tensor([[_r32(v) for v in row] for row in expm(half)], dtype=a.dtype, device=a.device)


def reg_aladin(
    reference: Image,
    reference_mask: Tensor,
    floating: Image,
    floating_mask: Tensor,
    *,
    levels: int = LEVELS,
    levels_to_perform: int | None = None,
    max_it: int = MAX_IT,
    symmetric: bool = True,
) -> Tensor:
    """``reg_aladin -ref reference -flo floating -rmask -fmask -rigOnly``: the forward matrix (RAS, float32 values).

    Args:
        reference (Image): the stack registered (NiftyMIC's fixed image).
        reference_mask (Tensor): its mask, of shape ``reference.data.shape``.
        floating (Image): the target stack's copy (NiftyMIC's moving image).
        floating_mask (Tensor): its mask.

    Keyword Args:
        levels (int, optional): ``-ln``. Default: ``3``
        levels_to_perform (int, optional): ``-lp``. Default: ``None`` (all)
        max_it (int, optional): ``-maxit``; the first level performed runs twice as many. Default: ``5``
        symmetric (bool, optional): ``False`` for ``-noSym``. Default: ``True``

    Returns:
        Tensor: ``T``, of shape ``(4, 4)``, mapping reference world points to floating world points (RAS mm),
        rounded to the 7 significant digits that ``reg_aladin`` writes.
    """
    ref_levels = pyramid(reference.data, reference_mask, nifti_header(reference), levels)
    flo_levels = pyramid(floating.data, floating_mask, nifti_header(floating), levels)
    t = torch.eye(4, dtype=F64, device=reference.data.device)
    ref_input, flo_input = ref_levels[-1], flo_levels[-1]
    rn = reference.data.shape
    fn = floating.data.shape
    flo_centre = torch.tensor([fn[2] / 2.0, fn[1] / 2.0, fn[0] / 2.0], dtype=F64, device=t.device)
    ref_centre = torch.tensor([rn[2] / 2.0, rn[1] / 2.0, rn[0] / 2.0], dtype=F64, device=t.device)
    t[:3, 3] = f32(f32(_mul3(flo_input.sto_xyz, flo_centre)) - f32(_mul3(ref_input.sto_xyz, ref_centre)))
    b = mat44_inverse(t)
    for level in range(min(levels, levels_to_perform or levels)):
        ref_level, flo_level = ref_levels[level], flo_levels[level]
        forward_blocks = active_blocks(ref_level)
        backward_blocks = active_blocks(flo_level) if symmetric else None
        for _ in range(2 * max_it if level == 0 else max_it):
            forward_warped = warp(flo_level, ref_level, t)
            if backward_blocks is None:
                t = _optimise(t, *block_matching(ref_level, forward_warped, forward_blocks))
                continue
            backward_warped = warp(ref_level, flo_level, b)
            t_new = _optimise(t, *block_matching(ref_level, forward_warped, forward_blocks))
            b_new = _optimise(b, *block_matching(flo_level, backward_warped, backward_blocks))
            t_inv = mat44_inverse(t_new)
            b_inv = mat44_inverse(b_new)
            t = avg2(t_new, b_inv)
            b = avg2(t_inv, b_new)
            for m in (t, b):
                m[3, :3] = 0.0
                m[3, 3] = 1.0
    return round_significant(t)


def round_significant(m: Tensor, digits: int = 7) -> Tensor:
    """``fprintf("%.7g")`` and ``np.loadtxt``: each entry to ``digits`` significant digits."""
    return torch.tensor(
        [[float(f"{float(v):.{digits}g}") for v in row] for row in m.tolist()], dtype=F64, device=m.device
    )


def lps_transform(t_ras: Tensor) -> Tensor:
    """Simplereg's ``convert_regaladin_to_sitk_transform``: ``F T F`` with ``F = diag(-1, -1, 1)``, not inverted."""
    flip = FLIP.to(t_ras.device)
    return flip @ t_ras @ flip
