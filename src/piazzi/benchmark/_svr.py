"""Slice-to-volume registration of fetal MRI, after NiftyMIC, written in PyTorch.

Fetal MRI is acquired as stacks of thick 2D slices, and the fetus moves between slices. NiftyMIC (Ebner et al.,
*An automated framework for localization, segmentation and super-resolution reconstruction of fetal brain MRI*,
NeuroImage 206, 116324, 2020) alternates two steps: a rigid slice-to-volume registration (SVR) of every slice to the
current volume, and a super-resolution reconstruction (SRR) of the volume from the registered slices. This module
has the forward model of both: a slice is the volume seen through a Gaussian point spread function (PSF) centred on
each pixel, at the slice's rigid pose. The PSF follows NiftyMIC's ``niftymic/base/psf.py``; nothing else is taken
from NiftyMIC, which is not a dependency.

``"svr.registration"`` is the SVR step on a synthetic phantom: one pose per slice, six parameters each (a twist of
:func:`piazzi.se3_exp` that moves the slice from its planned pose, in the slice's frame, so that rotations are about
the slice's centre), with residuals the simulated minus the observed intensities. The slices are independent given
the volume, so the problem is also a batch of small fits: ``metadata["slice_residual"]`` with
``metadata["slice_args"]`` is what :func:`piazzi.least_squares_batched` takes, and ``blocks`` gives
:func:`piazzi.least_squares_system` the same problem as one fit with block-diagonal normal equations.

The PSF covariance is ported from NiftyMIC, under its licence:

Copyright (c) 2017, University College London
All rights reserved.

Redistribution and use in source and binary forms, with or without modification,
are permitted provided that the following conditions are met:

1. Redistributions of source code must retain the above copyright notice, this
   list of conditions and the following disclaimer.

2. Redistributions in binary form must reproduce the above copyright notice,
   this list of conditions and the following disclaimer in the documentation
   and/or other materials provided with the distribution.

3. Neither the name of the copyright holder nor the names of its contributors
   may be used to endorse or promote products derived from this software without
   specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" AND
ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED
WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence

import torch
import torch.nn.functional as F
from torch import Tensor

from .._manifolds import Euclidean, se3_exp
from .._residual_blocks import ResidualBlocks
from ._problem import BenchmarkProblem, Builder

REFERENCE = (
    "Ebner et al., NeuroImage 206, 116324 (2020), and NiftyMIC (github.com/gift-surg/NiftyMIC, BSD-3-Clause): "
    "the slice acquisition model and its PSF, on a synthetic phantom"
)

# The full width at half maximum of NiftyMIC's in-plane PSF, in units of the in-plane spacing (psf.py).
IN_PLANE_FWHM = 1.2
# Random blobs of texture in the phantom: enough that a slice near the rim of the head has structure in every
# direction, without which it has local minima a few degrees from the truth.
BLOBS = 64
# Slice orientations as rotations whose columns are the world directions of the slice's (u, v, w) axes, w normal to
# the slice: axial, coronal and sagittal, each a proper rotation.
ORIENTATIONS = (
    ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
    ((1.0, 0.0, 0.0), (0.0, 0.0, -1.0), (0.0, 1.0, 0.0)),
    ((0.0, 1.0, 0.0), (0.0, 0.0, 1.0), (1.0, 0.0, 0.0)),
)


def psf_covariance(spacing: Sequence[float]) -> Tensor:
    """NiftyMIC's Gaussian PSF of a slice, as the covariance in the slice's frame, in mm^2.

    The in-plane FWHM is 1.2 times the in-plane spacing and the through-plane FWHM the slice thickness, and a FWHM
    ``s`` is a variance ``s^2 / (8 ln 2)``.

    Args:
        spacing (sequence of float): the in-plane spacings and the slice thickness, in mm.

    Returns:
        Tensor: the diagonal covariance, of shape ``(3, 3)``, in float64.
    """
    fwhm = torch.tensor([IN_PLANE_FWHM * spacing[0], IN_PLANE_FWHM * spacing[1], spacing[2]], dtype=torch.float64)
    return torch.diag(fwhm.square() / (8 * math.log(2)))


def _gauss_hermite(n: int) -> tuple[Tensor, Tensor]:
    """Nodes and weights of the n-point rule for a standard normal (Golub-Welsch), in float64."""
    off = torch.arange(1, n, dtype=torch.float64).sqrt()
    nodes, vectors = torch.linalg.eigh(torch.diag(off, 1) + torch.diag(off, -1))
    return nodes, vectors[0].square()


def psf_quadrature(spacing: Sequence[float], points: Sequence[int] = (3, 3, 5)) -> tuple[Tensor, Tensor]:
    """A Gauss-Hermite rule for :func:`psf_covariance`: offsets from a pixel's centre and their weights.

    The rule is exact for polynomials of degree up to ``2 * points - 1`` along each axis of the slice's frame.

    Args:
        spacing (sequence of float): the in-plane spacings and the slice thickness, in mm.
        points (sequence of int, optional): the number of nodes along u, v and w. Default: ``(3, 3, 5)``

    Returns:
        tuple of Tensor: offsets of shape ``(q, 3)`` in mm and weights of shape ``(q,)`` that sum to one, in float64.
    """
    sigma = psf_covariance(spacing).diagonal().sqrt()
    rules = [_gauss_hermite(n) for n in points]
    offsets = torch.cartesian_prod(*(s * nodes for s, (nodes, _) in zip(sigma, rules, strict=True)))
    weights = torch.cartesian_prod(*(w for _, w in rules)).prod(-1)
    return offsets.reshape(-1, 3), weights


def phantom(size: int, generator: torch.Generator) -> Tensor:
    """A smooth fetal-head-like volume of shape ``(size, size, size)`` with intensities in about ``[0, 1]``, float64.

    A head ellipsoid with a darker rim, a brain with two bright ventricles, and random smooth blobs of texture
    throughout the head, all with soft edges, so that every slice through the head has structure to register.
    """
    axis = torch.linspace(-1.0, 1.0, size, dtype=torch.float64)
    z, y, x = torch.meshgrid(axis, axis, axis, indexing="ij")
    p = torch.stack([x, y, z], -1)

    def ellipsoid(centre, radii, sharpness=12.0):
        rho = (((p - torch.tensor(centre, dtype=p.dtype)) / torch.tensor(radii, dtype=p.dtype)) ** 2).sum(-1).sqrt()
        return torch.sigmoid(sharpness * (1 - rho))

    head = ellipsoid((0.0, 0.0, 0.0), (0.85, 0.75, 0.8))
    brain = ellipsoid((0.0, 0.0, 0.0), (0.72, 0.62, 0.68))
    ventricles = ellipsoid((-0.18, 0.05, 0.0), (0.1, 0.25, 0.2)) + ellipsoid((0.18, 0.05, 0.0), (0.1, 0.25, 0.2))
    volume = 0.3 * head + 0.4 * brain + 0.3 * ventricles
    centres = 1.6 * torch.rand(BLOBS, 3, generator=generator, dtype=torch.float64) - 0.8
    widths = 0.05 + 0.07 * torch.rand(BLOBS, generator=generator, dtype=torch.float64)
    amplitudes = 0.5 * torch.rand(BLOBS, generator=generator, dtype=torch.float64) - 0.25
    d2 = ((p[..., None, :] - centres) ** 2).sum(-1)
    return volume + head * (amplitudes * torch.exp(-d2 / (2 * widths**2))).sum(-1)


def stack_poses(n_slices: int, thickness: float) -> Tensor:
    """Planned slice-to-world poses of three orthogonal stacks of ``n_slices`` contiguous slices, centred at 0.

    Returns:
        Tensor: rigid transforms of shape ``(3 * n_slices, 4, 4)`` in float64, the stacks in the order axial,
        coronal, sagittal, and the slices of a stack along their normal.
    """
    poses = []
    for columns in ORIENTATIONS:
        R = torch.tensor(columns, dtype=torch.float64).T
        for k in range(n_slices):
            T = torch.eye(4, dtype=torch.float64)
            T[:3, :3] = R
            T[:3, 3] = R[:, 2] * (k - (n_slices - 1) / 2) * thickness
            poses.append(T)
    return torch.stack(poses)


def slice_model(
    volume: Tensor, spacing: float, pixels: Tensor, offsets: Tensor, weights: Tensor
) -> Callable[[Tensor], Tensor]:
    """The intensities of one slice of ``volume`` at a pose, through the PSF.

    Args:
        volume (Tensor): the volume, of shape ``(D, H, W)``, with isotropic voxels of ``spacing`` mm centred at the
            origin; the world axes x, y and z run along W, H and D.
        spacing (float): the voxel size, in mm.
        pixels (Tensor): the pixel centres in the slice's frame, of shape ``(p, 3)``, in mm.
        offsets (Tensor): PSF offsets in the slice's frame, of shape ``(q, 3)``, in mm.
        weights (Tensor): PSF weights, of shape ``(q,)``.

    Returns:
        Callable: ``simulate(pose) -> y``, from a slice-to-world transform of shape ``(4, 4)`` to the intensities,
        of shape ``(p,)``: linear in ``volume`` and differentiable in ``pose``, and batched by :func:`torch.vmap`.
        Points outside the volume read zero.
    """
    D, H, W = volume.shape
    half = spacing * torch.tensor([(W - 1) / 2, (H - 1) / 2, (D - 1) / 2], dtype=volume.dtype, device=volume.device)
    grid_points = pixels[:, None, :] + offsets[None]
    image = volume[None, None]

    def simulate(pose: Tensor) -> Tensor:
        world = grid_points @ pose[:3, :3].T + pose[:3, 3]
        grid = (world / half).reshape(1, 1, 1, -1, 3)
        samples = F.grid_sample(image, grid, mode="bilinear", padding_mode="zeros", align_corners=True)
        return (samples.reshape(grid_points.shape[:2]) * weights).sum(-1)

    return simulate


def build_registration(
    dtype: torch.dtype,
    device: torch.device | str | None,
    size: int = 32,
    n_slices: int = 6,
    thickness: float = 3.0,
    max_rotation: float = 4.0,
    max_translation: float = 1.5,
    noise: float = 0.0,
    seed: int = 0,
) -> BenchmarkProblem:
    """Rigid registration of three orthogonal stacks of thick slices to a known phantom.

    The volume has ``size`` voxels of 1 mm along each axis; each slice has ``size`` by ``size`` pixels of 1 mm and is
    ``thickness`` mm thick, and the ``n_slices`` of a stack cover the middle of the volume. Each slice moved by a
    random twist ``(rho, omega)`` in its own frame, applied as ``pose @ se3_exp(twist)``: a rotation of at most
    ``max_rotation`` degrees about the slice's centre, and a translation part ``rho`` drawn uniformly in a cube of
    half-width ``max_translation`` mm (the slice's displacement is ``V(omega) @ rho``, which differs from ``rho`` by
    a few per cent at these angles). Without noise the minimum is zero at the true motion; with ``noise``, a Gaussian
    noise of that standard deviation (the brain is about 0.7) is added to the slices, and the optimum is not known.

    The slices are simulated with the same model that the fit uses, so the problem tests the solvers, not a model
    mismatch. Keep ``n_slices * thickness`` within the head (about 25 mm at ``size=32``): the outermost slices see
    little texture otherwise.
    """
    generator = torch.Generator().manual_seed(seed)
    volume = phantom(size, generator)
    poses = stack_poses(n_slices, thickness)
    k = poses.shape[0]
    axis = torch.arange(size, dtype=torch.float64) - (size - 1) / 2
    v, u = torch.meshgrid(axis, axis, indexing="ij")
    pixels = torch.stack([u, v, torch.zeros_like(u)], -1).reshape(-1, 3)
    offsets, weights = psf_quadrature((1.0, 1.0, thickness))
    angles = math.radians(max_rotation) * (2 * torch.rand(k, generator=generator, dtype=torch.float64) - 1)
    directions = F.normalize(torch.randn(k, 3, generator=generator, dtype=torch.float64), dim=-1)
    translations = max_translation * (2 * torch.rand(k, 3, generator=generator, dtype=torch.float64) - 1)
    motion = torch.cat([translations, angles[:, None] * directions], -1)
    observed = torch.vmap(slice_model(volume, 1.0, pixels, offsets, weights))(poses @ se3_exp(motion))
    if noise:
        observed = observed + noise * torch.randn(observed.shape, generator=generator, dtype=torch.float64)

    def to(t: Tensor) -> Tensor:
        return t.to(dtype).to(device)

    volume, poses, pixels, offsets, weights, observed, motion = map(
        to, (volume, poses, pixels, offsets, weights, observed, motion)
    )
    simulate = slice_model(volume, 1.0, pixels, offsets, weights)

    def slice_residual(xi: Tensor, pose: Tensor, y: Tensor) -> Tensor:
        return simulate(pose @ se3_exp(xi)) - y

    batched = torch.vmap(slice_residual)

    def residuals(x: Tensor) -> Tensor:
        return batched(x.reshape(k, 6), poses.to(x.dtype), observed.to(x.dtype)).reshape(-1)

    return BenchmarkProblem(
        name="svr.registration",
        title=f"Fetal slice-to-volume registration, 3 stacks of {n_slices} slices",
        fun=residuals,
        starts=(torch.zeros(6 * k, dtype=dtype, device=device),),
        x_star=None if noise else motion.reshape(-1),
        optimal_cost=None if noise else 0.0,
        blocks=ResidualBlocks(
            slice_residual,
            groups=[(Euclidean(6), k)],
            index=[torch.arange(k, device=poses.device)],
            data=(poses, observed),
        ),
        metadata={
            "parameters": {
                "size": size,
                "n_slices": n_slices,
                "thickness": thickness,
                "max_rotation": max_rotation,
                "max_translation": max_translation,
                "noise": noise,
                "seed": seed,
            },
            "volume": volume,
            "planned_poses": poses,
            "observed": observed,
            "true_motion": motion,
            "slice_residual": slice_residual,
            "slice_args": (poses, observed),
        },
        reference=REFERENCE,
    )


BUILDERS: dict[str, Builder] = {"svr.registration": build_registration}
