"""Stacks of slices and NiftyMIC's preprocessing: cropping, intensity correction and the reconstruction space.

Ported from NiftyMIC 0.9 (``niftymic/base/stack.py``, ``slice.py``, ``utilities/data_preprocessing.py``,
``intensity_correction.py``, ``joint_image_mask_builder.py``, ``application/reconstruct_volume.py``).

A slice is the plane ``z = k`` of its stack, a one-voxel-thick image with the stack's spacing; its geometry (origin
and direction) changes as motion corrections are composed on its left, while its voxels never move. Motion
corrections are 4 x 4 world affines in LPS mm, applied as ``x -> A x + t``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import torch
from torch import Tensor

from ._image import (
    Image,
    binary_dilate_ball1,
    bounding_box,
    crop,
    read_nifti_itk,
    resample,
    round_half_even,
)
from ._itk_geometry import ItkGeometry, matvec


@dataclass
class Stack:
    """A stack of slices, its mask, and the motion corrections of the stack and of each slice.

    Attributes:
        name (str): the file name without its extension, as NiftyMIC names stacks.
        image (Image): the voxels and the stack's current geometry (moved by volume-to-volume registration).
        mask (Tensor): the brain mask, of shape ``image.data.shape``, uint8, on the stack's grid.
        thickness (float): the slice thickness, in mm: the stack's z spacing as read, as NiftyMIC's default.
        numbers (list of int): the original slice number of each plane ``z = k``.
        slice_origin (Tensor): the current origin of each slice, of shape ``(nz, 3)``.
        slice_direction (Tensor): the current direction of each slice, of shape ``(nz, 3, 3)``.
        motion (Tensor): the stack's motion correction, of shape ``(4, 4)``.
        slice_motion (Tensor): each slice's motion correction, of shape ``(nz, 4, 4)``.
        deleted (Tensor): which slices outlier rejection removed, of shape ``(nz,)``, bool.
    """

    name: str
    image: Image
    mask: Tensor
    thickness: float
    numbers: list[int]
    slice_origin: Tensor = field(init=False)
    slice_direction: Tensor = field(init=False)
    motion: Tensor = field(init=False)
    slice_motion: Tensor = field(init=False)
    deleted: Tensor = field(init=False)

    def __post_init__(self) -> None:
        """``Stack.from_sitk_image``: the slices are ``sitk`` slices of the image."""
        nz = self.image.data.shape[0]
        device = self.image.data.device
        k = torch.arange(nz, dtype=torch.float64, device=device)
        index = torch.stack([torch.zeros_like(k), torch.zeros_like(k), k], -1)
        self.slice_origin = ItkGeometry.of(self.image).index_to_point(index)  # SliceImageFilter's origin
        self.slice_direction = self.image.direction.expand(nz, 3, 3).clone()
        self.motion = torch.eye(4, dtype=torch.float64, device=device)
        self.slice_motion = torch.eye(4, dtype=torch.float64, device=device).repeat(nz, 1, 1)
        self.deleted = torch.zeros(nz, dtype=torch.bool, device=device)

    def clone(self) -> Stack:
        """A copy of every field, sharing no tensor with this one (``Stack.from_stack``)."""
        image = Image(
            self.image.data.clone(), self.image.origin.clone(), self.image.spacing.clone(), self.image.direction.clone()
        )
        stack = Stack(self.name, image, self.mask.clone(), self.thickness, list(self.numbers))
        for name in ("slice_origin", "slice_direction", "motion", "slice_motion", "deleted"):
            setattr(stack, name, getattr(self, name).clone())
        return stack

    @property
    def kept(self) -> Tensor:
        """The planes ``k`` of the slices that are not deleted, in order."""
        return (~self.deleted).nonzero().flatten()

    def slice_image(self, k: int) -> Image:
        """Slice ``k`` as a one-voxel-thick image at its current pose."""
        return Image(self.image.data[k : k + 1], self.slice_origin[k], self.image.spacing, self.slice_direction[k])

    def move(self, matrix: Tensor, translation: Tensor, centre: Tensor) -> None:
        """Compose a motion correction on the left of the stack and of all its slices (``update_motion_correction``).

        The motion is a SimpleITK transform ``x -> A (x - c) + t + c``: it maps the stack's and each slice's direction
        ``D`` to ``A D`` and origin ``o`` to ``A (o - c) + t + c``, and composes with the last motions.

        Args:
            matrix (Tensor): ``A``, of shape ``(3, 3)``.
            translation (Tensor): ``t``, of shape ``(3,)``.
            centre (Tensor): ``c``, of shape ``(3,)``.
        """
        self.image.direction = matrix @ self.image.direction
        self.image.origin = _apply(matrix, translation, centre, self.image.origin)
        self.motion = _compose_motion((matrix, translation, centre), self.motion)
        planes = torch.arange(self.image.data.shape[0], device=matrix.device)
        n = len(planes)
        self.move_slices(planes, matrix.expand(n, 3, 3), translation.expand(n, 3), centre.expand(n, 3))

    def move_slices(self, planes: Tensor, matrix: Tensor, translation: Tensor, centre: Tensor) -> None:
        """Compose motion corrections on the left of some slices (``Slice.update_motion_correction``).

        Args:
            planes (Tensor): the planes ``k`` of the slices, of shape ``(n,)``.
            matrix (Tensor): their matrices, of shape ``(n, 3, 3)``.
            translation (Tensor): their translations, of shape ``(n, 3)``.
            centre (Tensor): their centres, of shape ``(n, 3)``.
        """
        self.slice_direction[planes] = matrix @ self.slice_direction[planes]
        self.slice_origin[planes] = _apply(matrix, translation, centre, self.slice_origin[planes])
        self.slice_motion[planes] = _compose_motion((matrix, translation, centre), self.slice_motion[planes])

    def to(self, device: torch.device | str) -> Stack:
        """A copy of the stack on ``device``."""
        stack = Stack(self.name, self.image.to(device), self.mask.to(device), self.thickness, list(self.numbers))
        for name in ("slice_origin", "slice_direction", "motion", "slice_motion", "deleted"):
            setattr(stack, name, getattr(self, name).to(device))
        return stack


def _apply(matrix: Tensor, translation: Tensor, centre: Tensor, points: Tensor) -> Tensor:
    """``A (x - c) + t + c`` of points ``(..., 3)``."""
    return matvec(matrix, points - centre) + translation + centre


def _compose_motion(outer: tuple[Tensor, Tensor, Tensor], motion: Tensor) -> Tensor:
    """The motion history's next entry: ``outer`` composed with motions ``(..., 4, 4)`` about the origin."""
    matrix, translation, centre = outer
    out = motion.clone()
    out[..., :3, :3] = matrix @ motion[..., :3, :3]
    out[..., :3, 3] = _apply(matrix, translation, centre, motion[..., :3, 3])
    return out


def stack_name(path: str | Path) -> str:
    """NiftyMIC's name of a stack: its file name without ``.nii.gz`` or ``.nii``."""
    name = Path(path).name
    for extension in (".nii.gz", ".nii"):
        if name.endswith(extension):
            return name[: -len(extension)]
    return name


def read_stack(path: str | Path, mask_path: str | Path) -> Stack:
    """Read a stack and its mask as ``Stack.from_filename`` does.

    The mask takes the image's geometry (``CopyInformation``) whatever its own header says, and must hold only 0 and
    1. Every slice is kept, even one whose mask is empty.

    Args:
        path (str or Path): the stack.
        mask_path (str or Path): its brain mask, of the same size.

    Returns:
        Stack: the stack, on the CPU.
    """
    image = read_nifti_itk(path, "float64")
    mask = read_nifti_itk(mask_path, "uint8").data
    if mask.shape != image.data.shape:
        raise ValueError(f"{mask_path} has shape {tuple(mask.shape)}, its stack {tuple(image.data.shape)}")
    if int(mask.max()) > 1:
        raise ValueError(f"{mask_path} holds values above 1; NiftyMIC requires a binary mask")
    return Stack(stack_name(path), image, mask, float(image.spacing[2]), list(range(image.data.shape[0])))


def crop_to_mask(stack: Stack, boundary: tuple[float, float, float] = (10.0, 10.0, 0.0)) -> Stack:
    """``Stack.get_cropped_stack_based_on_mask(10, 10, 0, unit="mm")``: the mask's bounding box plus a margin.

    The margin is ``np.round(boundary / spacing)`` voxels (half to even), the box is clamped to the stack, and the
    planes outside it are dropped; the slices keep their original numbers and start with no motion.

    Args:
        stack (Stack): a stack as read.
        boundary (tuple of float, optional): the margin along ``x``, ``y`` and ``z``, in mm. Default: ``(10, 10, 0)``

    Returns:
        Stack: the cropped stack.
    """
    lo, hi = bounding_box(stack.mask)
    spacing = stack.image.spacing.tolist()
    size = stack.image.size
    margin = [round_half_even(b / s) for b, s in zip(boundary, spacing, strict=True)]
    lo = [max(0, a - m) for a, m in zip(lo, margin, strict=True)]
    hi = [min(n, a + m) for a, n, m in zip(hi, size, margin, strict=True)]
    image = crop(stack.image, lo, hi)
    mask = stack.mask[lo[2] : hi[2], lo[1] : hi[1], lo[0] : hi[0]]
    return Stack(stack.name, image, mask, stack.thickness, [stack.numbers[k] for k in range(lo[2], hi[2])])


def intensity_correction(stack: Stack, target: Stack) -> float:
    """NiftyMIC's linear intensity correction of a stack against the target stack, in place.

    The target stack and its mask are resampled onto the stack's grid by nearest neighbour; ``c1 = x.y / x.x`` over
    the voxels in both masks, with ``x`` the stack's and ``y`` the target's intensities, and every voxel of the stack
    (inside the mask or not) is multiplied by ``c1`` (``IntensityCorrection.run_linear_intensity_correction`` with
    the reference and stack masks).

    Args:
        stack (Stack): the stack to correct, after volume-to-volume registration.
        target (Stack): the target stack, after volume-to-volume registration.

    Returns:
        float: ``c1``.
    """
    reference = resample(target.image, stack.image, "nearest")
    reference_mask = resample(target.image.with_data(target.mask), stack.image, "nearest")
    both = (reference_mask * stack.mask) > 0
    x = stack.image.data[both]
    y = reference[both]
    c1 = torch.dot(x, y) / torch.dot(x, x)
    stack.image.data = stack.image.data * c1
    return float(c1)


def reconstruction_space(
    reference: Image, stacks: list[Stack], resolution: float = 1.0, extra_frame: float = 10.0
) -> tuple[Image, Tensor]:
    """NiftyMIC's reconstruction grid: the target stack resampled isotropically, cropped to the stacks' masks.

    ``reference.get_isotropically_resampled_stack(resolution)`` keeps the target stack's origin and direction, with
    ``np.round(size * spacing / resolution)`` voxels; ``JointImageMaskBuilder(dilation_radius=1)`` takes the union of
    the stacks' masks (nearest neighbour) on that grid grown by 50 voxels on every side, dilates it with a ball of
    radius 1, and the grid is cropped to its bounding box plus ``extra_frame`` mm.

    Args:
        reference (Image): the target stack after cropping, before volume-to-volume registration.
        stacks (list of Stack): the stacks after registration and intensity correction.
        resolution (float, optional): the isotropic voxel size, in mm. Default: ``1.0``
        extra_frame (float, optional): the margin around the masks, in mm. Default: ``10.0``

    Returns:
        tuple: the grid (an :class:`Image` of zeros, float64) and its joint mask (uint8).
    """
    device = reference.data.device
    size = [
        round_half_even(n * s / resolution) for n, s in zip(reference.size, reference.spacing.tolist(), strict=True)
    ]
    spacing = torch.full((3,), float(resolution), dtype=torch.float64, device=device)
    # the grid grown by 50 mm on every side (get_isotropically_resampled_stack(extra_frame=50), unit mm;
    # simplereg's get_space_resampling_properties)
    axes = reference.direction * spacing
    offsets = [(reference.origin + axes[:, k] - reference.origin) for k in range(3)]
    offsets = [o / o.norm() for o in offsets]
    origin = reference.origin - 50.0 * sum(offsets)
    grown = [round_half_even(n + 2 * 50.0 / resolution) for n in size]
    grid = Image(
        torch.zeros(grown[2], grown[1], grown[0], dtype=torch.uint8, device=device),
        origin,
        spacing,
        reference.direction.clone(),
    )
    union = torch.zeros_like(grid.data, dtype=torch.int64)
    for stack in stacks:
        union = union + resample(stack.image.with_data(stack.mask), grid, "nearest").to(torch.int64)
    mask = binary_dilate_ball1((union > 0).to(torch.uint8))
    lo, hi = bounding_box(mask)
    margin = round_half_even(extra_frame / resolution)
    lo = [max(0, a - margin) for a in lo]
    hi = [min(n, a + margin) for a, n in zip(hi, grown, strict=True)]
    cropped = crop(grid.with_data(torch.zeros(grid.data.shape, dtype=torch.float64, device=device)), lo, hi)
    return cropped, mask[lo[2] : hi[2], lo[1] : hi[1], lo[0] : hi[0]]
