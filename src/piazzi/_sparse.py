"""Operations on a curvature matrix ``H`` that is dense or sparse (COO, CSR or CSC)."""

from __future__ import annotations

import warnings
from typing import Any

import torch

from . import _mps_csr
from ._mps_csr import MetalCSRTensor
from ._tensors import transfer

__all__ = [
    "Operator",
    "all_finite",
    "column_sq_norms",
    "diagonal",
    "entries",
    "is_sparse",
    "matvec",
    "product_matrix",
    "scale_columns",
    "scale_rows",
]


def is_sparse(H: torch.Tensor) -> bool:
    return H.layout != torch.strided


class Operator:
    """A matrix that is only known through its products: ``forward(v) = A v`` and ``adjoint(u) = A^T u``.

    ``v`` has shape ``(n,)``, ``u`` has shape ``(m,)``, both in the dtype and on the device of the operator. A
    symmetric matrix (the ``H`` of a matrix-free model) needs only ``forward``.
    """

    def __init__(self, forward, adjoint, shape: tuple[int, int], dtype: torch.dtype, device: torch.device):
        self.forward, self.adjoint = forward, forward if adjoint is None else adjoint
        self.shape, self.dtype, self.device = (int(shape[0]), int(shape[1])), dtype, torch.device(device)

    def to(self, device, dtype: torch.dtype) -> Operator:
        """The operator that takes and gives vectors on ``device`` in ``dtype``, calling this one on its own side.

        The products stay where the user's function runs (the vectors cross to it and back, casting on the side
        that supports the wider dtype), and nothing is created in a dtype that its device lacks.
        """
        device = torch.device(device)
        if device == self.device and dtype == self.dtype:
            return self
        own = (self.device, self.dtype)

        def wrap(fn):
            return lambda v: transfer(fn(transfer(v, *own)), device, dtype)

        return Operator(wrap(self.forward), wrap(self.adjoint), self.shape, dtype, device)

    def scaled_columns(self, scale: torch.Tensor) -> Operator:
        """``A diag(scale)``: the products with the scale applied to the vector (or to the result)."""
        return Operator(
            lambda v: self.forward(v * scale), lambda u: self.adjoint(u) * scale, self.shape, self.dtype, self.device
        )


def entries(A: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The stored entries ``(rows, cols, values)`` of a sparse (COO, CSR or CSC) matrix, as they are stored.

    A COO tensor is not coalesced (a sort and a copy), so its duplicates are not summed, and a compressed one is
    not converted to COO: only its compressed indices (the rows of CSR, the columns of CSC) are expanded. Any
    other layout is converted to COO first.
    """
    if A.layout == torch.sparse_coo:
        rows, cols = A._indices()
        return rows, cols, A._values()
    if A.layout == torch.sparse_csr:
        ptr, stored, size = A.crow_indices(), A.col_indices(), A.shape[0]
    elif A.layout == torch.sparse_csc:
        ptr, stored, size = A.ccol_indices(), A.row_indices(), A.shape[1]
    else:  # an exotic layout (block formats, say): the generic conversion to COO
        return entries(A.to_sparse_coo())
    expanded = torch.repeat_interleave(torch.arange(size, device=A.device), ptr[1:] - ptr[:-1])
    stored = stored.long()  # CSR and CSC may store int32 indices; index_add_ and comparisons want int64
    return (expanded, stored, A.values()) if A.layout == torch.sparse_csr else (stored, expanded, A.values())


def diagonal(H: torch.Tensor) -> torch.Tensor:
    """Diagonal of a dense or sparse (COO, CSR or CSC) square matrix.

    The entries are read as stored (see :func:`entries`); ``index_add_`` sums the duplicates of an uncoalesced
    COO tensor, as ``H @ v`` does.
    """
    if not is_sparse(H):
        return H.diagonal()
    rows, cols, values = entries(H)
    on_diag = rows == cols
    out = torch.zeros(H.shape[0], dtype=H.dtype, device=H.device)
    return out.index_add_(0, rows[on_diag], values[on_diag])


def column_sq_norms(A: torch.Tensor) -> torch.Tensor:
    """The squared 2-norm of every column of a dense or sparse (COO, CSR or CSC) matrix, shape ``(n,)``."""
    if not is_sparse(A):
        return torch.einsum("ij,ij->j", A, A)  # a sum of squares without the (m, n) temporary of (A * A).sum(dim=0)
    if A.layout == torch.sparse_coo and not A.is_coalesced():
        A = A.coalesce()  # the square of a sum is not the sum of the squares of duplicates
    _, cols, values = entries(A)
    return torch.zeros(A.shape[1], dtype=A.dtype, device=A.device).index_add_(0, cols, values * values)


def _rebuilt(H: torch.Tensor) -> torch.Tensor:
    """``H`` as a coalesced COO matrix with contiguous indices and values: ``H`` itself when it is, else a rebuilt copy.

    ``to_sparse_csr`` reads the indices of a COO matrix flagged as coalesced as if they were contiguous (PyTorch 2.15;
    fixed after it: https://github.com/pytorch/pytorch/issues/202122, so drop this function once the floor has the fix).
    The ``to_sparse_coo()`` of a dense MPS tensor has indices of strides ``(1, 2)``, and an entry of 10.09 came out
    as 1.20. Calling ``coalesce`` does not help, as the flag is set. The matrix is rebuilt from contiguous copies of
    its parts, which ``coalesce`` then sorts and sums. A matrix that is already fine is not copied.
    """
    indices, values = H._indices(), H._values()
    if H.is_coalesced() and indices.is_contiguous() and values.is_contiguous():
        return H
    return torch.sparse_coo_tensor(
        indices.contiguous(), values.contiguous(), H.shape, check_invariants=False
    ).coalesce()


def product_matrix(H: torch.Tensor, cache: dict[str, Any]) -> torch.Tensor | MetalCSRTensor:
    """``H`` in the form that is fastest for ``H @ v`` (use it with :func:`matvec`), converted once per ``cache``.

    A sparse COO matrix becomes CSR: PyTorch's COO kernel for a sparse-dense product is 30 to 40 times slower than
    its CSR kernel on a bundle adjustment-sized ``H`` on x86 Linux CPUs, about as fast on CUDA, and slightly faster than
    CSR on a CPU build without MKL such as macOS arm64 (measurements in the changelog). The conversion is cheap next to
    one COO product. The copy is kept in ``cache`` (a model's ``_cache``), so that every product with the
    same model reuses it; the COO matrix stays for what CSR does worse (``diagonal``). The two kernels sum each row
    in a different order, so a product may differ in the last bits.

    MPS has no CSR products, so a float32 COO matrix there becomes a ``MetalCSRTensor`` (``_mps_csr.py``), multiplied
    by a Metal kernel (about four times faster than the COO product). Where the kernel cannot be compiled, as in a torch
    without ``torch.mps.compile_shader``, or for another dtype, the COO matrix is kept, on MPS and only there. A dense
    ``H`` or another sparse layout is returned as it is.
    """
    if not is_sparse(H) or H.layout != torch.sparse_coo:
        return H
    if H.device.type == "mps":
        if "csr" not in cache:
            cache["csr"] = MetalCSRTensor(_rebuilt(H)) if _mps_csr.usable(H) else None
        return H if cache["csr"] is None else cache["csr"]
    if "csr" not in cache:
        with warnings.catch_warnings():
            # PyTorch 2.15 warns on every creation of a CSR tensor that "Sparse CSR tensor support is in beta state".
            # Drop this filter, and its row in docs/contributing.md, once a PyTorch release no longer warns.
            warnings.filterwarnings("ignore", r"Sparse CSR tensor support is in beta state", UserWarning)
            cache["csr"] = _rebuilt(H).to_sparse_csr()
    return cache["csr"]


def matvec(H: torch.Tensor | MetalCSRTensor, v: torch.Tensor) -> torch.Tensor:
    """``H @ v`` for a dense or sparse ``H`` (or a :func:`product_matrix`) and a vector ``v``."""
    if isinstance(H, MetalCSRTensor):
        return H @ v
    return (H @ v[:, None])[:, 0] if is_sparse(H) else H @ v


def all_finite(t: torch.Tensor) -> bool:
    """Whether every entry of a dense tensor, or every stored value of a sparse one, is finite."""
    if not is_sparse(t):
        return bool(torch.isfinite(t).all())
    # The stored values, as they are: a COO tensor is not coalesced (a sort and a copy) to look at them.
    values = t._values() if t.layout == torch.sparse_coo else t.values()
    return bool(torch.isfinite(values).all())


def scale_columns(A: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """``A @ diag(scale)`` for a dense or sparse matrix, ``scale`` a scalar or a vector with one entry per column.

    PyTorch multiplies a COO tensor by a broadcast dense one but not a CSR or CSC tensor, which are converted to COO
    first.
    """
    if is_sparse(A) and A.layout != torch.sparse_coo:
        A = A.to_sparse_coo()
    return A * scale


def scale_rows(A: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """``diag(scale) @ A`` for a dense or sparse matrix, ``scale`` a scalar or a vector with one entry per row."""
    if is_sparse(A) and A.layout != torch.sparse_coo:
        A = A.to_sparse_coo()
    return A * (scale[:, None] if scale.ndim else scale)
