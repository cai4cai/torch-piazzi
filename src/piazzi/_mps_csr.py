"""``H @ v`` for a sparse matrix on MPS, with a Metal kernel.

PyTorch has no sparse CSR (or CSC, BSR, BSC) tensor on MPS yet, and its COO product there is slow: see the tracking
issue https://github.com/pytorch/pytorch/issues/196192. :class:`MetalCSRTensor` keeps the three arrays of a CSR matrix
in plain tensors instead, and a Metal kernel multiplies them by a vector.

Everything that is specific to Metal lives here; ``_sparse.product_matrix`` is the only caller. Remove this module,
and its two lines in ``_sparse.py``, once PyTorch multiplies a sparse matrix on MPS as fast as this kernel.
"""

from __future__ import annotations

from functools import cache

import torch

__all__ = ["MetalCSRTensor", "metal_library", "usable"]

SOURCE = """
#include <metal_stdlib>
using namespace metal;
// y = A x for a CSR matrix: one SIMD group of 32 threads for each row, summed with simd_sum.
kernel void csr_matvec(device const int* crow [[buffer(0)]], device const int* col [[buffer(1)]],
                       device const float* val [[buffer(2)]], device const float* x [[buffer(3)]],
                       device float* y [[buffer(4)]], uint gid [[thread_position_in_grid]],
                       uint lane [[thread_index_in_simdgroup]]) {
    uint i = gid / 32;
    float acc = 0.0f;
    for (int k = crow[i] + (int)lane; k < crow[i + 1]; k += 32) acc += val[k] * x[col[k]];
    acc = simd_sum(acc);
    if (lane == 0) y[i] = acc;
}
"""


@cache
def metal_library():
    """The compiled Metal kernel, or ``None`` where ``torch.mps.compile_shader`` is missing or fails."""
    try:
        return torch.mps.compile_shader(SOURCE)
    except Exception:  # an old torch, or a Metal compiler error: the caller keeps the COO product
        return None


def usable(H: torch.Tensor) -> bool:
    """Whether the kernel can multiply ``H``: a COO matrix on MPS, float32 (MPS has no float64), 1 to 2^31 entries."""
    return (
        H.layout == torch.sparse_coo
        and H.device.type == "mps"
        and H.dtype == torch.float32
        and 0 < H._nnz() < 2**31
        and metal_library() is not None
    )


class MetalCSRTensor:
    """A float32 sparse matrix on MPS in CSR layout, multiplied by a vector with a Metal kernel.

    PyTorch's COO product is about four times slower than this kernel (a 23,769-row matrix with 1.7M entries:
    0.55 ms against 0.14 ms on an Apple GPU).
    """

    __slots__ = ("col", "crow", "device", "dtype", "lib", "shape", "val")

    def __init__(self, H: torch.Tensor):
        """Convert ``H``, a coalesced COO matrix for which :func:`usable` is true; raise a ``ValueError`` otherwise."""
        if not usable(H):
            raise ValueError("MetalCSRTensor needs a float32 sparse COO matrix on MPS, with entries, and the kernel")
        if not H.is_coalesced():
            raise ValueError("MetalCSRTensor needs a coalesced matrix (sorted by row): call coalesce() first")
        rows, cols = H.indices()
        n = H.shape[0]
        self.crow = torch.zeros(n + 1, dtype=torch.int32, device=H.device)
        self.crow[1:] = torch.cumsum(torch.bincount(rows, minlength=n), 0).to(torch.int32)
        self.col = cols.to(torch.int32).contiguous()
        self.val = H.values().contiguous()
        lib = metal_library()
        assert lib is not None  # usable(H) checked that the kernel compiles
        self.shape, self.dtype, self.device, self.lib = H.shape, H.dtype, H.device, lib

    def __matmul__(self, v: torch.Tensor) -> torch.Tensor:
        """``self @ v`` for a vector ``v`` of shape ``(n,)`` on the matrix's device, in float32."""
        if v.dim() != 1 or v.shape[0] != self.shape[1]:
            raise ValueError(
                f"MetalCSRTensor multiplies a vector of shape ({self.shape[1]},), got shape {tuple(v.shape)}"
            )
        if v.dtype != self.dtype or v.device.type != "mps":
            raise ValueError(f"MetalCSRTensor needs a {self.dtype} vector on MPS, got {v.dtype} on {v.device}")
        y = torch.empty(self.shape[0], dtype=self.dtype, device=self.device)
        self.lib.csr_matvec(
            self.crow, self.col, self.val, v.contiguous(), y, threads=32 * self.shape[0], group_size=256
        )
        return y
