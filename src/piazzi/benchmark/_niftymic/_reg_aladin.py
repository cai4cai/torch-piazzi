"""NiftyReg 1.5.68's ``reg_aladin -rigOnly`` (symmetric block matching), as NiftyMIC runs it, in float64.

Ported from NiftyReg (commit ``7e2d5b69``: ``reg_aladin.cpp``, ``_reg_aladin.cpp``, ``_reg_aladin_sym.cpp``,
``cpu/_reg_blockMatching.cpp``, ``cpu/_reg_globalTrans.cpp``, ``cpu/_reg_resampling.cpp``, ``cpu/_reg_tools.cpp``,
``cpu/_reg_maths.cpp``, ``reg-io/nifti/nifti1_io.c``; BSD licence). NiftyReg stores most values in float32; this port
computes in float64, so its results agree with NiftyReg's to about float32's precision, not to the bit.

NiftyMIC registers every stack (``-ref``, with its mask) to a copy of the target stack (``-flo``, with its mask):
three levels of an image pyramid, 10, 5 and 5 iterations, each matching the 50 % of 4x4x4 blocks with the largest
variance within 3 voxels by absolute NCC, both ways, fitting a rigid transform to the best half of the matches by
least trimmed squares, and averaging the forward and the inverted backward transform in the matrix logarithm.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor

from ._image import Image

F64 = torch.float64
NAN = float("nan")
BLOCK = 4
CAPTURE = 3
LEVELS = 3
MAX_IT = 5
PERCENT_BLOCKS = 50
PERCENT_INLIERS = 50
LTS_ITERATIONS = 30
LTS_TOLERANCE = 0.001
FLIP = torch.diag(torch.tensor([-1.0, -1.0, 1.0, 1.0], dtype=F64))


def _mul3(m: Tensor, v: Tensor, translate: bool = True) -> Tensor:
    """``reg_mat44_mul(mat44, in, out)``: ``m[:3, :3] v + m[:3, 3]`` for points ``(..., 3)``."""
    out = v @ m[:3, :3].T
    return out + m[:3, 3] if translate else out


def _polar(a: Tensor) -> Tensor:
    """``nifti_mat33_polar``: the orthogonal matrix closest to ``a``."""
    u, _, vh = torch.linalg.svd(a)
    return u @ vh


@dataclass
class Header:
    """The qform of the NIfTI header SimpleITK writes: the rotation (RAS), the offset and the voxel size."""

    rotation: Tensor  # (3, 3)
    offset: Tensor  # (3,)
    pixdim: tuple[float, float, float]

    def qto_xyz(self, device: torch.device | str = "cpu") -> Tensor:
        """``nifti_quatern_to_mat44``: the voxel-to-world matrix, of shape ``(4, 4)``."""
        m = torch.eye(4, dtype=F64)
        m[:3, :3] = self.rotation * torch.tensor(self.pixdim, dtype=F64)
        m[:3, 3] = self.offset
        return m.to(device)


def nifti_header(image: Image) -> Header:
    """The qform that SimpleITK writes for ``image``, which NiftyReg reads (there is no sform).

    ITK negates the x and y components of the direction and origin (LPS to RAS) and orthogonalises the direction.
    """
    flip = FLIP[:3, :3]
    rotation = _polar(flip @ image.direction.to(F64).cpu())
    offset = flip @ image.origin.to(F64).cpu()
    sx, sy, sz = image.spacing.to(F64).cpu().tolist()
    return Header(rotation, offset, (sx, sy, sz))


@dataclass
class Level:
    """One level of the pyramid: values, active mask, its header and its matrices."""

    data: Tensor  # (nz, ny, nx)
    mask: Tensor  # (nz, ny, nx), bool
    header: Header
    sto_xyz: Tensor  # the voxel-to-world matrix NiftyReg uses (the qto_xyz here: sform_code is 0)
    sto_ijk: Tensor

    @staticmethod
    def of(data: Tensor, mask: Tensor, header: Header) -> Level:
        """A level with its matrices from ``header``."""
        xyz = header.qto_xyz(data.device)
        return Level(data, mask, header, xyz, torch.linalg.inv(xyz))


def _kernel(device: torch.device) -> Tensor:
    """The 5 taps of NiftyReg's Gaussian with sigma = 0.7355 voxel (radius ``int(0.7355 * 3) = 2``)."""
    s = 0.7355
    taps = [math.exp(-(i * i) / (2.0 * s * s)) / (s * 2.506628274631) for i in range(-2, 3)]
    return torch.tensor(taps, dtype=F64, device=device)


def _convolve_line(x: Tensor, kernel: Tensor) -> Tensor:
    """``reg_tools_kernelConvolution_core`` along the last dimension: the kernel truncated at the borders."""
    shape = x.shape
    out = F.conv1d(x.reshape(-1, 1, shape[-1]), kernel.flip(0).view(1, 1, -1), padding=len(kernel) // 2)
    return out.reshape(shape)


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
    return torch.where(finite, intensity / density, torch.full_like(data, NAN))


def _downsample(level: Level, smooth: bool) -> Level:
    """``reg_downsampleImage(image, type, axes)``: every other voxel along the axes with ``n / 2 >= 32``."""
    nz, ny, nx = level.data.shape
    axes = [nx // 2 >= 32, ny // 2 >= 32, nz // 2 >= 32]
    data = _smooth(level.data) if smooth else level.data
    sl = tuple(slice(None, None, 2) if axes[2 - d] else slice(None) for d in range(3))
    h = level.header
    px, py, pz = (p * 2.0 if axes[i] and p > 0 else p for i, p in enumerate(h.pixdim))
    return Level.of(data[sl], level.mask[sl], Header(h.rotation, h.offset, (px, py, pz)))


def pyramid(image: Tensor, mask: Tensor, header: Header, levels: int = LEVELS) -> list[Level]:
    """``reg_createImagePyramid`` and ``reg_createMaskPyramid``: levels from coarsest to finest."""
    out = [Level.of(image.to(F64), mask != 0, header)]
    for _ in range(levels - 1):
        fine = out[0]
        coarse = _downsample(fine, smooth=True)
        coarse_mask = _downsample(Level(fine.mask.to(F64), fine.mask, fine.header, fine.sto_xyz, fine.sto_ijk), False)
        out.insert(0, Level(coarse.data, coarse_mask.mask, coarse.header, coarse.sto_xyz, coarse.sto_ijk))
    return out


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
    """``initialise_block_matching_method`` and ``_reg_set_active_blocks`` (3D blocks): the largest variances."""
    device = level.data.device
    nz, ny, nx = level.data.shape
    nb = [math.ceil(nx / BLOCK), math.ceil(ny / BLOCK), math.ceil(nz / BLOCK)]
    total = nb[0] * nb[1] * nb[2]
    active = int(float(total) * (PERCENT_BLOCKS / 100.0))
    k, j, i = torch.meshgrid(*(torch.arange(n, device=device) for n in reversed(nb)), indexing="ij")
    corners = torch.stack([i, j, k], -1).reshape(-1, 3) * BLOCK  # block index order: i fastest
    values, valid = _block_values(level.data, level.mask, corners)
    zero = torch.zeros_like(values)
    count = valid.sum(-1).to(F64)
    mean = torch.where(valid, values, zero).sum(-1) / count
    finite = torch.isfinite(values)
    variance = torch.where(finite, (mean[:, None] - values).square(), zero).sum(-1) / count
    usable = (count > BLOCK**3 // 2) & (variance > 0)
    active = min(active, int(usable.sum()))
    if active < 2:
        raise RuntimeError("reg_aladin: fewer than 2 active blocks")
    ranked = torch.argsort(torch.where(usable, variance, torch.full_like(variance, -1.0)), descending=True, stable=True)
    return Blocks(corners[ranked[:active]])


def warp(floating: Level, reference: Level, transform: Tensor) -> Tensor:
    """``reg_affine_deformationField3D`` and trilinear ``ResampleImage3D`` with NaN padding, on the reference grid."""
    device = reference.data.device
    nz, ny, nx = reference.data.shape
    m = transform @ reference.sto_xyz
    z, y, x = torch.meshgrid(*(torch.arange(n, dtype=F64, device=device) for n in (nz, ny, nx)), indexing="ij")
    position = _mul3(floating.sto_ijk, _mul3(m, torch.stack([x, y, z], -1)))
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
        for b in range(2):
            for a in range(2):
                weight = (relative[..., 2] if c else 1.0 - relative[..., 2]) * (
                    (relative[..., 1] if b else 1.0 - relative[..., 1])
                    * (relative[..., 0] if a else 1.0 - relative[..., 0])
                )
                idx = ((p[..., 2] + c) * fy + p[..., 1] + b) * fx + p[..., 0] + a
                intensity = intensity + flat_data[idx] * weight
    out = torch.where(inside, intensity, torch.full_like(intensity, NAN))
    return torch.where(reference.mask, out, torch.full_like(out, NAN))


def block_matching(reference: Level, warped: Tensor, blocks: Blocks, chunk: int = 1024) -> tuple[Tensor, Tensor]:
    """``block_matching_method3D``: the reference corner and the best match of each active block, in world mm.

    The 343 displacements of a block are evaluated together, and the best is chosen in NiftyReg's order (z outer,
    x inner), with its ``1e-7`` hysteresis.

    Returns:
        tuple: ``refPos`` and ``warPos`` in rank order, of shape ``(A, 3)`` (``warPos`` NaN where no displacement was
        accepted).
    """
    device = reference.data.device
    r = torch.arange(-CAPTURE, CAPTURE + 1, device=device)
    nn, mm, ll = torch.meshgrid(r, r, r, indexing="ij")
    shifts = torch.stack([ll, mm, nn], -1).reshape(-1, 3)  # z outer, x inner
    best_disp = []
    for start in range(0, len(blocks.corners), chunk):
        corners = blocks.corners[start : start + chunk]
        ref_values, ref_ov = _block_values(reference.data, reference.mask, corners)
        ref = ref_values[:, None].expand(-1, len(shifts), -1)  # (b, 343, 64)
        war, war_ov = _block_values(warped, reference.mask, corners[:, None, :] + shifts)
        both = ref_ov[:, None] & war_ov
        zero = torch.zeros_like(war)
        count = both.sum(-1).to(F64)
        enough = count > BLOCK**3 // 2
        rt = torch.where(both, ref - (torch.where(both, ref, zero).sum(-1) / count)[..., None], zero)
        wt = torch.where(both, war - (torch.where(both, war, zero).sum(-1) / count)[..., None], zero)
        product = rt.square().sum(-1) * wt.square().sum(-1)
        cc = (rt * wt).sum(-1)
        local = torch.where(product > 0, (cc / product.clamp(min=1e-300).sqrt()).abs(), torch.zeros_like(cc))
        best_cc = torch.zeros(len(corners), dtype=F64, device=device)
        disp = torch.full((len(corners), 3), NAN, dtype=F64, device=device)
        for s_index in range(len(shifts)):
            better = enough[:, s_index] & (local[:, s_index] > best_cc)
            best_cc = torch.where(better, local[:, s_index] + 1.0e-7, best_cc)
            disp = torch.where(better[:, None], shifts[s_index].to(F64).expand_as(disp), disp)
        best_disp.append(disp)
    displacement = torch.cat(best_disp)
    corners = blocks.corners.to(F64)
    return _mul3(reference.sto_xyz, corners), _mul3(reference.sto_xyz, corners + displacement)


def rigid_fit(p: Tensor, q: Tensor) -> Tensor:
    """``estimate_rigid_transformation3D``: the rigid transform ``q ~ R p + t`` of least squares (Kabsch).

    ``u = p1^T q1`` of the centred points, ``u = U S V^T``, ``R = V U^T`` with the last column of ``V`` negated if
    ``det(R) < 0``, and ``t = c_q - R c_p``.
    """
    cp, cq = p.mean(0), q.mean(0)
    u, _, vh = torch.linalg.svd((p - cp).T @ (q - cq))
    v = vh.T
    r = v @ u.T
    if float(torch.linalg.det(r)) < 0.0:
        v = v * torch.tensor([1.0, 1.0, -1.0], dtype=F64, device=v.device)
        r = v @ u.T
    out = torch.eye(4, dtype=F64, device=p.device)
    out[:3, :3] = r
    out[:3, 3] = cq - r @ cp
    return out


def lts(p: Tensor, q: Tensor) -> Tensor:
    """``optimize_3D`` (rigid): least trimmed squares, the best half of the pairs, at most 30 fits."""
    fit = rigid_fit(p, q)
    keep = int(p.shape[0] * (PERCENT_INLIERS / 100.0))
    last_distance = math.inf
    last = torch.zeros(4, 4, dtype=F64, device=p.device)
    for _ in range(LTS_ITERATIONS):
        distance = torch.linalg.vector_norm(_mul3(fit, p) - q, dim=-1)
        order = torch.sort(distance, stable=True).indices[:keep]
        total = float(distance[order].sum())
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
    return lts(ref_pos[defined], _mul3(transform, war_pos[defined]))


def avg2(a: Tensor, b: Tensor) -> Tensor:
    """``reg_mat44_avg2``: ``expm((logm A + logm B) / 2)`` of rigid transforms.

    The matrix logarithm of a rigid transform is the hat of its twist, so this is :func:`piazzi.se3_exp` of the mean
    of the :func:`piazzi.se3_log`.
    """
    import piazzi

    return piazzi.se3_exp((piazzi.se3_log(a) + piazzi.se3_log(b)) / 2)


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
    """``reg_aladin -ref reference -flo floating -rmask -fmask -rigOnly``: the forward matrix (RAS).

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
    t[:3, 3] = _mul3(flo_input.sto_xyz, flo_centre) - _mul3(ref_input.sto_xyz, ref_centre)
    b = torch.linalg.inv(t)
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
            t_inv = torch.linalg.inv(t_new)
            b_inv = torch.linalg.inv(b_new)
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
