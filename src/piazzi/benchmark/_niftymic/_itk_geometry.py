"""ITK 4.13's image geometry: index and world coordinates, and the rounding rules that decide which pixels are inside.

Pixels of a slice that lie on a voxel centre or half-way between two voxels of the volume (as the axial slices do,
since the reconstruction grid is built from the axial stack) are kept or dropped by tests such as
``RoundHalfIntegerUp(ci) >= 0`` and ``ci <= n - 0.5``, so the rounding follows ITK's.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor

from ._image import Image

F64 = torch.float64


def round_half_integer_up(x: Tensor) -> Tensor:
    """``Math::RoundHalfIntegerUp<long>``: halves round up."""
    return torch.floor(x + 0.5)


def floor(x: Tensor) -> Tensor:
    """``Math::Floor<long>``."""
    return torch.floor(x)


def matvec(m: Tensor, v: Tensor) -> Tensor:
    """``m v`` for matrices ``(..., 3, 3)`` and vectors ``(..., 3)``."""
    return (m @ v[..., None])[..., 0]


@dataclass
class ItkGeometry:
    """An image's ``m_IndexToPhysicalPoint`` (``D S``), ``m_PhysicalPointToIndex`` (its inverse) and origin."""

    origin: Tensor  # (3,)
    index_to_physical: Tensor  # (3, 3)
    physical_to_index: Tensor  # (3, 3)

    @staticmethod
    def of(image: Image) -> ItkGeometry:
        """``ImageBase::ComputeIndexToPhysicalPointMatrices``."""
        m = image.direction.to(F64) * image.spacing.to(F64)
        return ItkGeometry(image.origin.to(F64), m, torch.linalg.inv(m))

    def index_to_point(self, index: Tensor) -> Tensor:
        """``TransformIndexToPhysicalPoint`` of indices ``(..., 3)`` (x, y, z): ``o + M k``."""
        return self.origin + matvec(self.index_to_physical, index.to(F64))

    def continuous_index_to_point(self, ci: Tensor) -> Tensor:
        """``TransformContinuousIndexToPhysicalPoint``: ``o + M ci``."""
        return self.origin + matvec(self.index_to_physical, ci)

    def point_to_continuous_index(self, p: Tensor) -> Tensor:
        """``TransformPhysicalPointToContinuousIndex``: ``M^-1 (p - o)``."""
        return matvec(self.physical_to_index, p - self.origin)
