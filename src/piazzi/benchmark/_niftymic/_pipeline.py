"""NiftyMIC 0.9's ``niftymic_reconstruct_volume`` with its default settings, step by step, in PyTorch.

The steps and their order are those of ``niftymic/application/reconstruct_volume.py`` and
``utilities/volumetric_reconstruction_pipeline.py`` (two-step cycles 3, outlier rejection on, TK1 with LSMR,
``alpha`` 0.015 in the end, 1 mm isotropic): read the stacks and their masks, crop each to its mask, register every
stack to a copy of the first with ``reg_aladin``, correct the intensities of the others linearly, build the
reconstruction grid, a first volume and mask by scattered data approximation, then three cycles of slice-to-volume
registration and outlier rejection (with a Tikhonov reconstruction and a new mask after the first two), and a final
Tikhonov reconstruction and mask. Only the slice-to-volume registration has a choice: NiftyMIC's own optimiser
(ITK's conjugate gradient, ported) or :func:`piazzi.least_squares_batched` on the same objective.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import torch
from torch import Tensor

from ._image import Image
from ._itk_registration import Moving, slice_batch
from ._itk_registration import register as register_itk
from ._operators import reject_outliers, slice_ncc, tikhonov
from ._piazzi_registration import correlation, register_piazzi
from ._reg_aladin import lps_transform, reg_aladin
from ._sda import sda, sda_mask
from ._stacks import Stack, crop_to_mask, intensity_correction, read_stack, reconstruction_space

ALPHA_CYCLES = (0.2, 0.1075)
ALPHA_FINAL = 0.015
ITERATIONS_CYCLES = 5
ITERATIONS_FINAL = 10
THRESHOLDS = (0.5, 0.65, 0.8)
SIGMA = 1.0


@dataclass
class Reconstruction:
    """The result of :func:`reconstruct_volume`.

    Attributes:
        volume (Image): the reconstruction, float64 (NiftyMIC writes it as float32).
        mask (Tensor): its mask, uint8.
        stacks (list of Stack): the stacks with their final poses and deleted slices.
        reference (Image): the target stack's copy that the stacks were registered to.
        steps (dict): intermediate results by name, the time of each step in seconds under ``"time"``, and the
            objective evaluations of each slice in each registration under ``"evaluations"`` (ITK's metric
            evaluations, or piazzi's ``n_fun + n_system``), as tensors of shape ``(slices,)``, and the correlation
            with the volume at which each slice ends under ``"correlation"`` (measured after the registration by
            :func:`~piazzi.benchmark._niftymic._piazzi_registration.correlation`, the same for every optimiser, and
            not counted in the evaluations or the times).
    """

    volume: Image
    mask: Tensor
    stacks: list[Stack]
    reference: Image
    steps: dict = field(default_factory=dict)


def read_stacks(paths: Sequence[str | Path], masks: Sequence[str | Path], device: str | torch.device = "cpu"):
    """Read the stacks and their masks as NiftyMIC does, on ``device``."""
    return [read_stack(p, m).to(device) for p, m in zip(paths, masks, strict=True)]


def preprocess(stacks: Sequence[Stack]) -> tuple[list[Stack], Stack]:
    """Crop each stack to its mask (10, 10, 0 mm) and copy the first as the reference."""
    cropped = [crop_to_mask(s) for s in stacks]
    return cropped, cropped[0].copied()  # reconstruct_volume.py: reference = Stack.from_stack(stacks[0])


def register_volumes(stacks: Sequence[Stack], reference: Stack) -> list[Tensor]:
    """``VolumeToVolumeRegistration`` with ``RegAladin`` (rigid): every stack, the first included, to ``reference``.

    Returns:
        list of Tensor: the LPS transforms applied to the stacks, each of shape ``(4, 4)``.
    """
    out = []
    for stack in stacks:
        t_ras = reg_aladin(stack.image, stack.mask, reference.image, reference.mask)
        t = lps_transform(t_ras)
        stack.move(t[:3, :3], t[:3, 3], torch.zeros_like(t[:3, 3]))  # an AffineTransform about the origin
        out.append(t)
    for stack in stacks:  # VolumeToVolumeRegistration.get_stacks copies them: Slice.from_slice
        stack.reset_slice_affines()
    return out


def reconstruct_volume(
    stacks: Sequence[Stack],
    *,
    registration: str = "niftymic",
    registration_options: dict | None = None,
    threads: int | None = None,
    srr_solver: str = "scipy",
    exact: bool = True,
    record: bool = False,
    callback: Callable[[str, dict], None] | None = None,
) -> Reconstruction:
    """Run NiftyMIC's reconstruction on stacks as read (:func:`read_stacks`), on their device.

    Args:
        stacks (list of Stack): the stacks and their masks, the target stack first.

    Keyword Args:
        registration (str, optional): the slice-to-volume optimiser: ``"niftymic"`` (ITK's conjugate gradient with
            a golden-section line search, as NiftyMIC) or ``"piazzi"`` (:func:`piazzi.least_squares_batched`).
            Default: ``"niftymic"``
        registration_options (dict, optional): keyword arguments of the piazzi registration. Default: ``None``
        threads (int, optional): ITK's number of threads, which sets the order of the sums of the registration's
            metric, the adjoint operator and the resampling (ITK's default, as NiftyMIC runs it, if ``None``).
            Default: ``None``
        srr_solver (str, optional): the LSMR of the reconstructions: ``"scipy"`` (SciPy 1.3.0's, to the last bit,
            as NiftyMIC) or ``"piazzi"`` (:func:`piazzi.lsmr_solver`). Default: ``"scipy"``
        exact (bool, optional): glibc 2.28's ``exp`` in the acquisition operator, as NiftyMIC's image computes it
            (its tables are downloaded once); ``False`` uses :func:`torch.exp`, and the results then differ from
            NiftyMIC's in the last bits. Default: ``True``
        record (bool, optional): keep the intermediate volumes, masks and poses in ``steps``. Default: ``False``
        callback (Callable, optional): ``callback(step, info)`` after each step. Default: ``None``

    Returns:
        Reconstruction: the volume, its mask, the stacks with their poses, and the steps.
    """
    if registration not in ("niftymic", "piazzi"):
        raise ValueError(f"registration must be 'niftymic' or 'piazzi', got {registration!r}")
    steps: dict = {"time": {}, "evaluations": {}, "correlation": {}}
    clock = [time.perf_counter()]

    def done(name: str, **info) -> None:
        now = time.perf_counter()
        steps["time"][name] = now - clock[0]
        clock[0] = now
        if record:
            steps[name] = info
        if callback is not None:
            callback(name, info)

    stacks, reference = preprocess(stacks)
    done("preprocess")
    v2v = register_volumes(stacks, reference)
    done("volume_registration", transforms=v2v)
    c1 = [intensity_correction(stack, stacks[0]) for stack in stacks[1:]]
    done("intensity_correction", c1=c1)
    grid, joint = reconstruction_space(reference.image, stacks)
    done("reconstruction_space", grid=grid, joint_mask=joint)
    volume = grid.with_data(sda(stacks, grid, SIGMA))
    mask = sda_mask(stacks, grid, SIGMA)
    done("sda", volume=volume.data.clone(), mask=mask.clone())
    x_scale = float(volume.data.max())
    for cycle in range(3):
        batch, _ = slice_batch(stacks)  # the slices before they move, to measure where each optimiser ends
        clock[0] = time.perf_counter()  # not NiftyMIC's work: left out of the steps' times
        if registration == "niftymic":
            result = register_itk(stacks, volume, mask, threads).result
            evaluations = result.evaluations
        else:
            result = register_piazzi(stacks, volume, mask, **(registration_options or {})).result
            evaluations = result.n_fun + result.n_system
        steps["evaluations"][f"registration_{cycle + 1}"] = evaluations.cpu()
        done(
            f"registration_{cycle + 1}",
            result=result,
            poses=[s.slice_motion.clone() for s in stacks],
            origins=[s.slice_origin.clone() for s in stacks],
            directions=[s.slice_direction.clone() for s in stacks],
        )
        steps["correlation"][f"registration_{cycle + 1}"] = correlation(batch, Moving.of(volume, mask), result.x).cpu()
        clock[0] = time.perf_counter()
        ncc = slice_ncc(stacks, volume, mask, threads, exact)
        stacks = reject_outliers(list(stacks), ncc, THRESHOLDS[cycle])
        if not stacks:
            raise RuntimeError("outlier rejection removed every slice")
        done(f"rejection_{cycle + 1}", ncc=ncc, deleted=[s.deleted.clone() for s in stacks])
        if cycle < 2:
            data = tikhonov(
                stacks,
                grid,
                ALPHA_CYCLES[cycle],
                ITERATIONS_CYCLES,
                x_scale,
                threads=threads,
                solver=srr_solver,
                exact=exact,
            )
            volume = grid.with_data(data)
            mask = sda_mask(stacks, grid, SIGMA)
            done(f"reconstruction_{cycle + 1}", volume=volume.data.clone(), mask=mask.clone())
    x_scale = float(volume.data.max())
    data = tikhonov(
        stacks, grid, ALPHA_FINAL, ITERATIONS_FINAL, x_scale, threads=threads, solver=srr_solver, exact=exact
    )
    volume = grid.with_data(data)
    mask = sda_mask(stacks, grid, SIGMA)
    done("final", volume=volume.data.clone(), mask=mask.clone())
    return Reconstruction(volume, mask, list(stacks), reference.image, steps)
