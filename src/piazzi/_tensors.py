"""Tensor and device helpers shared by the solvers and wrappers."""

from __future__ import annotations

import contextlib
import warnings

import torch

# Pyright does not see this public re-export in the supported PyTorch versions.
LINALG_ERROR: type[Exception] = vars(torch.linalg)["LinAlgError"]


def split_aux(out, has_aux: bool):
    if has_aux:
        if not isinstance(out, tuple) or len(out) != 2:
            raise ValueError("with has_aux=True the function must return (value, aux)")
        return out
    return out, None


def detach_tree(aux, *, clone=False):
    """Detach every tensor in a nested dict, list or tuple, optionally copying it."""
    if isinstance(aux, torch.Tensor):
        return aux.detach().clone() if clone else aux.detach()
    if isinstance(aux, dict):
        return {k: detach_tree(v, clone=clone) for k, v in aux.items()}
    if isinstance(aux, (list, tuple)):
        items = (detach_tree(v, clone=clone) for v in aux)
        return type(aux)(*items) if isinstance(aux, tuple) and hasattr(aux, "_fields") else type(aux)(items)
    return aux


def check_x0(x0: torch.Tensor, manifold=None) -> tuple[torch.Tensor, torch.Size]:
    """An owned flat copy of ``x0`` and its shape; on a manifold, ``x0`` moved onto it with ``manifold.project``."""
    if not isinstance(x0, torch.Tensor) or not x0.is_floating_point():
        raise TypeError("x0 must be a floating-point tensor")
    x = x0.detach().reshape(-1).clone()
    if manifold is not None:
        x = manifold.project(x).reshape(-1)
    return x, x0.shape


def transfer(t: torch.Tensor, device, dtype: torch.dtype) -> torch.Tensor:
    """Move ``t`` to ``device`` and cast it to ``dtype``, casting on the side that supports the wider dtype.

    Narrowing (float64 -> float32) casts first, since the target device may lack float64 (MPS);
    widening moves first, since the source device may lack it.
    """
    if torch.finfo(dtype).bits < torch.finfo(t.dtype).bits:
        return t.to(dtype).to(device)
    return t.to(device).to(dtype)


def lane(t: torch.Tensor) -> torch.Tensor:
    """``t`` on the CPU in float64, where the decisions of a batched run are made: cast on the CPU (MPS has none)."""
    return transfer(t, "cpu", torch.float64)


def num(x: float | int) -> torch.Tensor:
    """A Python number as a zero-dimensional float64 tensor on the CPU: what a single run passes to a shared rule."""
    return torch.tensor(x, dtype=torch.float64, device="cpu")


def flag(x: bool) -> torch.Tensor:
    """A Python bool as a zero-dimensional boolean tensor on the CPU: what a single run passes to a shared rule."""
    return torch.tensor(bool(x), device="cpu")


def per_row(values: torch.Tensor, like: torch.Tensor) -> torch.Tensor:
    """One number per row (decided on the CPU) as a column on the device and in the dtype of ``like``.

    As a single run's float times a tensor: cast to the dtype of the tensor, then multiplied.
    """
    return transfer(values, like.device, like.dtype)[:, None]


def dot(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """``a^T b`` over the last dimension: of two vectors, or of each row of a batch.

    A product and a sum rather than ``torch.dot``, which takes vectors only and whose kernel no batched operator
    reproduces (not even ``torch.vmap(torch.dot)``): the generic minimisers use this one form in single runs and in
    their vectorised phases, so a problem rounds the same in both (on vectors of up to some tens of thousands of
    entries, beyond which the sum of one vector is split over threads). The Cauchy point and subspace step of
    L-BFGS-B (``_lbfgsb.py``, which the phases do not run) keep ``torch.dot``.
    """
    return (a * b).sum(-1)


def matvec(H: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """``H v``, of one matrix ``(n, n)`` and vector ``(n,)``, or of a batch ``(k, n, n)`` and ``(k, n)``.

    A batched matrix product, with a batch of one for a single matrix: the batched kernel rounds each product the same
    whatever the batch size (a plain ``H @ v`` does not), so single runs and the vectorised phases agree, and unlike a
    product and a sum it needs no temporary of the size of ``H`` and runs at the speed of ``H @ v``.
    """
    if H.dim() == 2:
        return torch.matmul(H[None], v[None, :, None])[0, :, 0]
    return torch.matmul(H, v[..., None])[..., 0]


def host_scalars(*values: torch.Tensor) -> list[float]:
    """Read scalar diagnostics with a single synchronisation on an accelerator."""
    return [v.item() for v in values] if values[0].device.type == "cpu" else stacked_scalars(values)


def stacked_scalars(values: tuple[torch.Tensor, ...]) -> list[float]:
    """The values, of one entry each, read together: the read of :func:`host_scalars` on an accelerator.

    Each is made 0-d first, as ``.item()`` would read it: a loss of shape ``(1,)`` stacks with a 0-d slope.
    """
    return torch.stack([v.reshape(()) for v in values]).tolist()


def retract(manifold, x: torch.Tensor, d: torch.Tensor) -> torch.Tensor:
    """``x + d`` on a flat point, or ``manifold.plus(x, d)`` when a manifold is given."""
    return x + d if manifold is None else manifold.plus(x, d)


@contextlib.contextmanager
def quiet_jvp_warnings():
    """Silence a spurious warning about ``torch.jit.script`` on forward-mode AD calls.

    Forward-mode AD makes torch load its JVP decompositions, which call ``torch.jit.script``
    internally in torch 2.15 and earlier. That warns that ``torch.jit.script`` is deprecated
    and, on Python 3.14 and later, that it "is not supported in Python 3.14+". Neither
    applies to piazzi, which never scripts anything itself. Fixed upstream by
    https://github.com/pytorch/pytorch/pull/203621 (landed 2026-11-09, after 2.15.0); drop
    this filter once the minimum torch version includes it, after checking that neither
    warning appears on the newest Python in CI.
    """
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            r"`torch\.jit\.script` is (deprecated|not supported in Python 3\.14\+)",
            FutureWarning,
            r"torch\.jit",
        )
        yield
