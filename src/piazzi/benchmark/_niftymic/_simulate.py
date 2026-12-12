"""Simulated acquisitions for NiftyMIC's pipeline: stacks of thick slices of a known volume, each slice moved.

A stack is planned around the brain, along one of three orthogonal orientations; each of its slices is then moved by
a rigid motion about its centre, and acquired from the volume through NiftyMIC's point spread function at that pose
(:class:`~piazzi.benchmark._niftymic._operators.SliceOperator`), with Gaussian noise. The stacks keep the planned
geometry, as a scanner records it: the reconstruction has to find the motion. The brain mask of each stack is the
volume's, resampled onto the planned stack by nearest neighbour.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import torch
from torch import Tensor

from ._image import Image, resample
from ._itk_geometry import ItkGeometry
from ._operators import SliceOperator
from ._stacks import Stack, crop_to_mask

# the in-plane axes and the normal of each stack, as columns, in the volume's axes
ORIENTATIONS = {
    "axial": ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
    "coronal": ((1.0, 0.0, 0.0), (0.0, 0.0, -1.0), (0.0, 1.0, 0.0)),
    "sagittal": ((0.0, 1.0, 0.0), (0.0, 0.0, -1.0), (-1.0, 0.0, 0.0)),
}


def plan_stacks(
    volume: Image,
    mask: Tensor,
    spacing: float,
    thickness: float,
    margin: float = 10.0,
    names: Sequence[str] = ("axial", "coronal", "sagittal"),
) -> list[Stack]:
    """Empty stacks covering the brain of ``volume``, with ``margin`` mm around it in plane, one per orientation.

    Args:
        volume (Image): the volume, for its geometry.
        mask (Tensor): its brain mask, of shape ``volume.data.shape``.
        spacing (float): the in-plane spacing of the stacks, in mm.
        thickness (float): their slice thickness and spacing, in mm.
        margin (float, optional): the margin around the brain in plane, in mm. Default: ``10.0``
        names (list of str, optional): the orientations, keys of :data:`ORIENTATIONS`. Default: all three

    Returns:
        list of Stack: the stacks, with zero voxels and the brain mask.
    """
    geometry = ItkGeometry.of(volume)
    nonzero = mask.nonzero().flip(-1).to(torch.float64)  # (n, 3) as x, y, z
    brain = geometry.index_to_point(nonzero)  # world points of the brain
    stacks = []
    for name in names:
        axes = volume.direction @ torch.tensor(ORIENTATIONS[name], dtype=torch.float64, device=brain.device).T
        local = brain @ axes  # coordinates along the stack's axes
        lo, hi = local.amin(0), local.amax(0)
        size = [
            math.ceil((float(hi[0] - lo[0]) + 2 * margin) / spacing) + 1,
            math.ceil((float(hi[1] - lo[1]) + 2 * margin) / spacing) + 1,
            math.ceil(float(hi[2] - lo[2]) / thickness) + 1,
        ]
        step = torch.tensor([spacing, spacing, thickness], dtype=torch.float64, device=brain.device)
        half = (torch.tensor(size, dtype=torch.float64, device=brain.device) - 1) / 2 * step
        origin = axes @ ((lo + hi) / 2 - half)
        nx, ny, nz = size
        image = Image(
            torch.zeros(nz, ny, nx, dtype=torch.float64, device=brain.device), origin, step, axes.contiguous()
        )
        stack_mask = (resample(volume.with_data(mask.to(torch.uint8)), image, "nearest") > 0).to(torch.uint8)
        stacks.append(Stack(name, image, stack_mask, thickness, list(range(nz))))
    return stacks


def random_motion(n: int, max_rotation: float, max_translation: float, generator: torch.Generator) -> Tensor:
    """``n`` random rigid motions, as ``(n, 4, 4)`` affines about the origin.

    Each rotates by up to ``max_rotation`` degrees about a random axis and translates by up to ``max_translation`` mm
    along each axis, uniformly.
    """
    angle = math.radians(max_rotation) * (2 * torch.rand(n, generator=generator, dtype=torch.float64) - 1)
    axis = torch.nn.functional.normalize(torch.randn(n, 3, generator=generator, dtype=torch.float64), dim=-1)
    shift = max_translation * (2 * torch.rand(n, 3, generator=generator, dtype=torch.float64) - 1)
    k = torch.zeros(n, 3, 3, dtype=torch.float64)
    k[:, 0, 1], k[:, 0, 2], k[:, 1, 2] = -axis[:, 2], axis[:, 1], -axis[:, 0]
    k = k - k.transpose(1, 2)
    eye = torch.eye(3, dtype=torch.float64)
    rotation = eye + angle.sin()[:, None, None] * k + (1 - angle.cos())[:, None, None] * (k @ k)
    out = torch.eye(4, dtype=torch.float64).repeat(n, 1, 1)
    out[:, :3, :3] = rotation
    out[:, :3, 3] = shift
    return out


def slice_centres(stack: Stack) -> Tensor:
    """The world position of the centre of each slice of ``stack``, of shape ``(nz, 3)``."""
    _, ny, nx = stack.image.data.shape
    pixel = torch.tensor([(nx - 1) / 2, (ny - 1) / 2, 0.0], dtype=torch.float64, device=stack.slice_origin.device)
    axes = stack.slice_direction * stack.image.spacing  # (nz, 3, 3): the columns scaled
    return stack.slice_origin + axes @ pixel


def move_slices(stack: Stack, motion: Tensor) -> Stack:
    """A copy of ``stack`` whose slice ``k`` is moved by ``motion[k]`` ``(nz, 4, 4)`` about its centre."""
    moved = stack.clone()
    motion = motion.to(stack.slice_origin.device)
    centre = slice_centres(stack)
    rotation, shift = motion[:, :3, :3], motion[:, :3, 3]
    moved.slice_direction = rotation @ stack.slice_direction
    moved.slice_origin = (rotation @ (stack.slice_origin - centre)[..., None])[..., 0] + centre + shift
    moved.reset_slice_affines()
    return moved


def with_stack_motion(stack: Stack, motion: Tensor, stack_motion: Tensor, centre: Tensor) -> Tensor:
    """The motion of each slice of ``stack`` when the whole stack also moves, for :func:`move_slices`.

    Each slice moves by ``motion[k]`` about its centre, then the stack by ``stack_motion`` about ``centre``; the
    result is that composition as a motion of each slice about its centre.

    Args:
        stack (Stack): the planned stack.
        motion (Tensor): the motion of each slice about its centre, of shape ``(nz, 4, 4)``.
        stack_motion (Tensor): the stack's motion about ``centre``, of shape ``(4, 4)``.
        centre (Tensor): the centre of the stack's motion, of shape ``(3,)``, in mm.

    Returns:
        Tensor: the composed motions, of shape ``(nz, 4, 4)``.
    """
    c = slice_centres(stack).to(motion.device)
    rotation, shift = stack_motion[:3, :3], stack_motion[:3, 3]
    out = motion.clone()
    out[:, :3, :3] = rotation @ motion[:, :3, :3]
    out[:, :3, 3] = ((c - centre) @ rotation.T) + centre - c + motion[:, :3, 3] @ rotation.T + shift
    return out


def acquire(
    stacks: Sequence[Stack],
    volume: Image,
    motion: Sequence[Tensor],
    noise: float,
    generator: torch.Generator,
    exact: bool = True,
) -> tuple[list[Stack], list[Stack]]:
    """Acquire each slice of ``stacks`` from ``volume`` at its pose moved by ``motion``, with Gaussian noise.

    Args:
        stacks (list of Stack): the planned stacks (:func:`plan_stacks`).
        volume (Image): the volume.
        motion (list of Tensor): per stack, the motion of each slice, of shape ``(nz, 4, 4)``.
        noise (float): the standard deviation of the noise, in the volume's intensities.
        generator (torch.Generator): the noise's generator, on the CPU.
        exact (bool, optional): glibc's ``exp`` in the operator (:class:`SliceOperator`). Default: ``True``

    Returns:
        tuple: the acquired stacks at the planned geometry, as read (:meth:`Stack.copied`), and the stacks with their
        slices at the true poses.
    """
    acquired, truth = [], []
    for stack, m in zip(stacks, motion, strict=True):
        moved = move_slices(stack, m)
        data = SliceOperator([moved], volume, exact=exact).forward(volume.data)[0]
        data = data + noise * torch.randn(data.shape, generator=generator, dtype=torch.float64).to(data.device)
        image = Image(data, stack.image.origin.clone(), stack.image.spacing.clone(), stack.image.direction.clone())
        acquired.append(Stack(stack.name, image, stack.mask.clone(), stack.thickness, list(stack.numbers)).copied())
        truth.append(moved)
    return acquired, truth


def signal_dropout(stack: Stack, k: int, depth: float = 0.9) -> None:
    """Darken slice ``k`` of ``stack`` in place over a Gaussian blob, as motion during a slice's readout does.

    The blob is centred half a brain radius from the centre of the slice's brain mask, along its first axis, with a
    standard deviation of half that radius; at its centre the intensities are multiplied by ``1 - depth``. Unlike a
    scaling of the whole slice, which leaves its correlation with the volume unchanged, this lowers it, so that
    NiftyMIC's rejection of outlier slices can find the slice.

    Args:
        stack (Stack): the stack, changed in place.
        k (int): the index of the slice, with brain in its mask.
        depth (float, optional): the fraction of the signal lost at the blob's centre. Default: ``0.9``
    """
    brain = stack.mask[k].nonzero().to(torch.float64)
    if brain.numel() == 0:
        raise ValueError(f"slice {k} of {stack.name} has no brain in its mask")
    centre = brain.mean(0)
    radius = math.sqrt(brain.shape[0] / math.pi)
    centre[1] += 0.5 * radius
    data = stack.image.data
    y = torch.arange(data.shape[1], dtype=torch.float64, device=data.device)[:, None]
    x = torch.arange(data.shape[2], dtype=torch.float64, device=data.device)[None, :]
    c = centre.to(data.device)
    blob = torch.exp(-((y - c[0]) ** 2 + (x - c[1]) ** 2) / (2 * (0.5 * radius) ** 2))
    data[k] = data[k] * (1 - depth * blob).to(data.dtype)


def pose_errors(estimated: Stack, truth: Stack) -> tuple[Tensor, Tensor]:
    """The errors of the poses of the kept slices of ``estimated`` against ``truth``.

    ``estimated`` is a stack as the pipeline leaves it, cropped to its mask (:func:`._stacks.crop_to_mask`) and
    moved; ``truth`` is the uncropped stack at the true poses (:func:`acquire`). Slices are matched by their original
    number, and pixels through the crop. The error of a slice's position is the mean distance between where its
    brain pixels are and where they should be.

    Returns:
        tuple: per kept slice, the mean distance over its brain pixels, in mm, and the angle between the estimated
        and true orientations, in degrees, each of shape ``(n,)``.
    """
    device = estimated.slice_origin.device
    cropped = crop_to_mask(truth)  # the crop that the pipeline made, from the same mask
    offset = torch.linalg.solve(truth.image.index_to_world(), cropped.image.origin - truth.image.origin).round()
    offset = offset.to(device)
    offset[2] = 0.0
    distances, angles = [], []
    for k in estimated.kept.tolist():
        n = estimated.numbers[k]
        pixels = estimated.mask[k].nonzero().flip(-1).to(torch.float64)  # (i, j) as x, y
        if len(pixels) == 0:
            pixels = torch.zeros(1, 2, dtype=torch.float64, device=device)
        points = torch.cat([pixels, torch.zeros_like(pixels[:, :1])], -1)
        spacing = estimated.image.spacing
        here = estimated.slice_origin[k] + points @ (estimated.slice_direction[k] * spacing).T
        true_direction = truth.slice_direction[n].to(device)
        there = truth.slice_origin[n].to(device) + (points + offset) @ (true_direction * spacing).T
        distances.append((here - there).norm(dim=-1).mean())
        relative = estimated.slice_direction[k] @ true_direction.T
        cosine = ((relative.diagonal().sum() - 1) / 2).clamp(-1, 1)
        angles.append(torch.rad2deg(torch.arccos(cosine)))
    return torch.stack(distances), torch.stack(angles)
