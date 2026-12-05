"""Conversions between PyTorch tensors and the float64 NumPy arrays that NumPy-based backends work in.

Shared by :mod:`piazzi.scipy` (which exports them) and :mod:`piazzi.nlopt`; it imports neither SciPy nor NLopt.
"""

from __future__ import annotations

import numpy as np
import torch

__all__ = ["n2t", "t2n"]


def t2n(x: torch.Tensor) -> np.ndarray:
    """Convert a tensor to a float64 NumPy array, as the SciPy and NLopt wrappers do.

    Always an owned copy: for a CPU float64 tensor ``.numpy()`` alone would alias its storage.
    SciPy's robust-loss scaling is written to work in place (``f *= ...``, ``copy=False``);
    current versions copy first, but a view of PyTorch storage should never depend on that.

    Args:
        x (Tensor): a tensor on any device, of any dtype and shape.

    Returns:
        numpy.ndarray: a detached float64 copy, with the shape of ``x``.
    """
    # Move first, then cast: casting on the source device fails where it lacks float64 (MPS).
    return x.detach().cpu().to(torch.float64).numpy().copy()


def n2t(a, like: torch.Tensor) -> torch.Tensor:
    """Convert an array-like to a tensor, as the SciPy and NLopt wrappers do.

    Args:
        a (array_like): a NumPy array, scalar or nested sequence.
        like (Tensor): the tensor whose dtype and device the result takes.

    Returns:
        Tensor: a copy of ``a`` with the dtype and device of ``like``.
    """
    if np.iscomplexobj(a):
        raise TypeError("complex values are not supported (complex-step derivatives cannot pass through PyTorch)")
    # Cast on the CPU, then move, for the same reason as in t2n.
    return torch.from_numpy(np.array(a, dtype=np.float64)).to(like.dtype).to(like.device)
