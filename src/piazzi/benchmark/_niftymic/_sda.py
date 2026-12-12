"""NiftyMIC's scattered data approximation (SDA): the first volume, and the volume's mask in every cycle.

Ported from NiftyMIC 0.9 (``niftymic/reconstruction/scattered_data_approximation.py``,
``utilities/binary_mask_from_mask_srr_estimator.py``, ``utilities/template_stack_estimator.py``).

Each kept slice is resampled onto the volume's grid by nearest neighbour (a voxel is covered when its centre lies in
the slice's slab, one z spacing thick); the covered voxels' values and counts are summed, an uncovered count is set
to 1, both sums are smoothed with ITK's Young-van Vliet Gaussian (sigma in mm), and the volume is their ratio
(Shepard's method). For the mask, the slices' masks are used instead, and the ratio is smoothed with a Deriche
Gaussian of 2 mm, thresholded to ``[0.5, 100]`` and reduced to the connected component that NiftyMIC keeps.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch
import torch.nn.functional as F
from torch import Tensor

from ._filters import smoothing_recursive_gaussian, smoothing_recursive_yvv
from ._image import Image, continuous_index, gather, inside_buffer, voxel_centres
from ._stacks import Stack


def scatter_slices(stacks: Sequence[Stack], grid: Image, masks: bool) -> tuple[Tensor, Tensor]:
    """The sums of values and of counts over the kept slices that cover each voxel of ``grid``.

    NiftyMIC adds 1 to the slice, resamples it with a default of 0 and counts the voxels above 0; the value added is
    ``(v + 1) - 1``, computed that way.
    """
    centres = voxel_centres(grid)
    numerator = torch.zeros(grid.data.shape, dtype=torch.float64, device=grid.data.device)
    count = torch.zeros_like(numerator)
    for stack in stacks:
        for k in stack.kept.tolist():
            image = stack.slice_image(k)
            source = stack.mask[k : k + 1].to(torch.float64) if masks else image.data
            c = continuous_index(image, centres)
            inside = inside_buffer(c, image.size)
            index = torch.floor(c + 0.5).long()
            index = torch.where(inside[..., None], index, torch.zeros_like(index))
            value = torch.where(inside, gather(source + 1, index), torch.zeros_like(numerator))
            covered = value > 0
            numerator = numerator + torch.where(covered, value - 1, torch.zeros_like(value))
            count = count + covered.to(torch.float64)
    return numerator, count


def sda(stacks: Sequence[Stack], grid: Image, sigma: float = 1.0, masks: bool = False) -> Tensor:
    """``ScatteredDataApproximation`` (``"Shepard-YVV"``) of the kept slices, or of their masks with ``masks=True``.

    Returns:
        Tensor: the volume (or, with ``masks``, the fraction of covering slices whose mask is set), of shape
        ``grid.data.shape``, float64.
    """
    numerator, count = scatter_slices(stacks, grid, masks)
    count = torch.where(count == 0, torch.ones_like(count), count)
    return smoothing_recursive_yvv(numerator, sigma, grid.spacing) / smoothing_recursive_yvv(count, sigma, grid.spacing)


def label_components(mask: Tensor) -> Tensor:
    """``skimage.measure.label`` of a 3D binary mask with full (26) connectivity.

    Components are numbered 1, 2, ... in the raster order (``z``, ``y``, ``x``, ``x`` fastest) of their first voxel,
    as scikit-image numbers them; the background is 0.

    Returns:
        Tensor: the labels, of shape ``mask.shape``, int64.
    """
    fg = mask > 0
    n = fg.numel()
    big = n + 1
    index = torch.arange(n, device=mask.device).reshape(mask.shape)
    root = torch.where(fg, index, torch.full_like(index, big))
    while True:
        # the smallest root among the 26 neighbours (min-pooling), then pointer jumping
        pooled = -F.max_pool3d(-root[None, None].to(torch.float64), 3, stride=1, padding=1)[0, 0].long()
        new = torch.where(fg, torch.minimum(root, pooled), root)
        flat = new.reshape(-1)
        jumped = torch.where(fg.reshape(-1), flat[flat.clamp(max=n - 1)], flat).reshape(mask.shape)
        jumped = torch.where(fg, torch.minimum(new, jumped), new)
        if torch.equal(jumped, root):
            break
        root = jumped
    roots = torch.unique(root[fg])  # sorted: raster order of each component's first voxel
    labels = torch.zeros_like(index)
    labels[fg] = torch.searchsorted(roots, root[fg]) + 1
    return labels


def keep_niftymic_component(mask: Tensor) -> Tensor:
    """NiftyMIC's "largest" connected component (``template_stack_estimator.py``), with its quirk.

    With more than one component, NiftyMIC ranks component ``i`` by ``labels[labels == i].sum()``, which is
    ``i * count_i``, not ``count_i``, and keeps the first maximum.
    """
    labels = label_components(mask)
    n = int(labels.max())
    if n <= 1:
        return mask
    counts = torch.bincount(labels.reshape(-1), minlength=n + 1)[1:]
    volumes = counts * torch.arange(1, n + 1, device=mask.device)
    keep = int(torch.argmax(volumes)) + 1  # torch.argmax returns the first maximum
    return (labels == keep).to(mask.dtype)


def sda_mask(stacks: Sequence[Stack], grid: Image, sigma: float = 1.0) -> Tensor:
    """The volume's mask from the slices' masks: SDA of the masks, then ``BinaryMaskFromMaskSRREstimator``.

    Returns:
        Tensor: the mask, of shape ``grid.data.shape``, uint8.
    """
    fraction = sda(stacks, grid, sigma, masks=True)
    smoothed = smoothing_recursive_gaussian(fraction, 2.0, grid.spacing)
    binary = ((smoothed >= 0.5) & (smoothed <= 100)).to(torch.uint8)
    return keep_niftymic_component(binary)
