"""Tensor and device helpers shared by the solvers and wrappers."""

from __future__ import annotations

import contextlib
import math
import threading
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
    if t.dtype is torch.float64 and t.device.type == "cpu":  # the usual case, in every rule of a single run
        return t
    return transfer(t, "cpu", torch.float64)


def max_lane(t: torch.Tensor) -> torch.Tensor:
    """The max-norm of each row of ``t``, as :func:`lane` gives it: 0 for an empty row, where ``amax`` raises."""
    if not t.shape[-1]:
        return torch.zeros(t.shape[:-1], dtype=torch.float64, device="cpu")
    return lane(t.abs().amax(-1))


def num(x: float | int) -> torch.Tensor:
    """A Python number as a zero-dimensional float64 tensor on the CPU: what a single run passes to a shared rule."""
    return torch.tensor(x, dtype=torch.float64, device="cpu")


def nums(*xs: float | int) -> tuple[torch.Tensor, ...]:
    """Python numbers as zero-dimensional tensors, as :func:`num` one by one, with one allocation for all."""
    return torch.tensor(xs, dtype=torch.float64, device="cpu").unbind()


def flag(x: bool) -> torch.Tensor:
    """A Python bool as a zero-dimensional boolean tensor on the CPU: what a single run passes to a shared rule."""
    return torch.tensor(bool(x), device="cpu")


def safe_norm(v: torch.Tensor) -> torch.Tensor:
    """The 2-norm of ``v`` over the last dimension, scaled by its largest entry (see :func:`underflow_safe_norm`)."""
    top = v.abs().amax(-1)
    # the quotient is NaN for the zero vector, which ``where`` replaces by its norm, 0
    return torch.where(top == 0, top, top * (v / top[..., None]).norm(dim=-1))


def underflow_safe_norm(v: torch.Tensor) -> float:
    """The 2-norm of ``v`` as a float, scaled by its largest entry so that squaring cannot underflow or overflow.

    ``torch.linalg.norm`` squares the entries first, so it returns 0 for a nonzero vector whose entries are below about
    1e-162 (a gradient at the end of a zero-residual run) and the caller then divides by it. This returns 0 only for the
    zero vector. A vector with a non-finite entry gives a non-finite result, as the plain norm does.

    Args:
        v (Tensor): the vector, shape ``(n,)``.

    Returns:
        float: ``v``'s 2-norm.
    """
    return safe_norm(v).item()


def per_row(values: torch.Tensor, like: torch.Tensor) -> torch.Tensor:
    """One number per row (decided on the CPU) as a column on the device and in the dtype of ``like``.

    As a single run's float times a tensor: cast to the dtype of the tensor, then multiplied. A zero-dimensional number
    for a vector ``(n,)`` becomes ``(1,)``.
    """
    return transfer(values, like.device, like.dtype)[..., None]


def loss_at(x: torch.Tensor, loss: torch.Tensor) -> torch.Tensor:
    """``loss``, or ``inf`` for a finite one where its flat point ``x`` is not finite: one point, or one per row.

    A step that overflows the dtype of ``x`` puts a trial at infinity, where an objective that saturates still has a
    finite loss, possibly a lower one: every acceptance test refuses a loss of ``inf``.
    """
    keep = torch.isfinite(x).all(-1).to(loss.device) | ~torch.isfinite(loss)  # a NaN stays one
    return torch.where(keep, loss, torch.full_like(loss, math.inf))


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


def _identity_script(obj=None, *args, **kwargs):
    """A stand-in for ``torch.jit.script`` that returns what it is given, so a decorated function stays Python."""
    return obj


_JIT_LOCK = threading.Lock()
_jit_users = 0  # the ``with`` blocks of jit_script_disabled that are open now, in any thread
_jit_alias = False  # whether the stand-in below is the ``torch.jit.script`` that piazzi put there


@contextlib.contextmanager
def jit_script_disabled(package: str):
    """Give ``torch.jit.script`` a no-op while a third-party package is imported, if torch has none.

    PyTorch 2.16 removed ``torch.jit.script`` from the public ``torch.jit`` namespace. PyPose and
    pytorch-minimize decorate functions with ``@torch.jit.script`` when they are imported, so they
    fail to import on 2.16. For the duration of the ``with`` block, and only if the attribute is
    missing, ``torch.jit.script`` returns the function unchanged (no TorchScript, no private API),
    and then the attribute is removed again, so piazzi leaves ``torch.jit`` as it found it. On
    torch 2.15 and earlier this does nothing. Drop it once releases of both packages no longer
    use ``torch.jit.script``.

    The stand-in is one object on ``torch.jit``, shared by every thread: the first block to open makes it and the
    last to close removes it, so imports in two threads at once (PyPose and pytorch-minimize, say) each find it
    for as long as they need it.

    Args:
        package (str): The package being imported, named in the :class:`UserWarning` that says
            that its functions run as plain Python (the warning is issued only when the alias is made).
    """
    global _jit_users, _jit_alias
    with _JIT_LOCK:
        if _jit_users == 0 and not hasattr(torch.jit, "script"):
            # A warning turned into an error raises here, before anything is changed.
            warnings.warn(
                f"piazzi disabled torch.jit.script while importing {package}, since PyTorch 2.16 removed it: "
                f"the functions that {package} decorates with it run as plain Python, without TorchScript.",
                UserWarning,
                stacklevel=3,
            )
            # through the module dict: the attribute is missing for the type checker on 2.16 and later
            torch.jit.__dict__["script"] = _identity_script
            _jit_alias = True
        _jit_users += 1
    try:
        yield
    finally:
        with _JIT_LOCK:
            _jit_users -= 1
            if _jit_users == 0 and _jit_alias:
                del torch.jit.__dict__["script"]
                _jit_alias = False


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
            r"torch\.(jit|_decomp)",
        )
        yield
