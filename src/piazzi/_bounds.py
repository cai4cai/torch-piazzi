"""Box constraints ``lb <= x <= ub``, shared by the bounded solvers.

Reading bounds: :func:`parse_bounds`, the forms that :func:`piazzi.lbfgs`, :func:`piazzi.dogleg` and the NLopt and
CMA-ES wrappers take, and :func:`parse_strict_bounds`, the stricter ones of :func:`piazzi.trf`, whose interior
iterates :func:`make_strictly_feasible` keeps inside the box. The geometry of a box that the bounded solvers share:
:func:`in_box`; :func:`step_to_bound`, the step along a direction to the first bound; :func:`step_in_box`, a step kept
in the box (with ``x_scale``, exactly on a bound that the scaled step reaches); and :func:`projected_gradient_norm`,
the stationarity measure on a box.
"""

from __future__ import annotations

import math

import torch

__all__ = [
    "in_box",
    "make_strictly_feasible",
    "parse_bounds",
    "parse_strict_bounds",
    "projected_gradient_norm",
    "step_in_box",
    "step_to_bound",
]


def parse_bounds(bounds, x: torch.Tensor, shape: torch.Size) -> tuple[torch.Tensor, torch.Tensor]:
    """Flat ``(lb, ub)`` tensors like ``x`` from the ways ``minimize`` takes bounds, as in SciPy's wrappers.

    A ``(lb, ub)`` pair of floats or tensors of the shape of ``x0``; an ``(n, 2)`` tensor of ``(min, max)`` rows;
    or an object with ``lb`` and ``ub`` attributes (such as :class:`scipy.optimize.Bounds`, which need not be
    imported). ``-inf`` / ``inf`` mean no bound. A lower bound above its upper bound is an error.
    """
    if hasattr(bounds, "lb") and hasattr(bounds, "ub"):
        pair = (bounds.lb, bounds.ub)
    elif isinstance(bounds, torch.Tensor):
        if bounds.shape != (x.numel(), 2):
            raise ValueError(f"a tensor of bounds must have shape (n, 2) = {(x.numel(), 2)}, got {tuple(bounds.shape)}")
        pair = (bounds[:, 0].reshape(shape), bounds[:, 1].reshape(shape))
    elif isinstance(bounds, (tuple, list)) and len(bounds) == 2:
        pair = tuple(bounds)
    else:
        raise ValueError("bounds must be a (lb, ub) pair, an (n, 2) tensor or an object with lb and ub")
    if any(isinstance(b, (tuple, list)) for b in pair):
        # SciPy's per-variable [(min, max), ...] cannot be told apart from a (lb, ub) pair of lists when n = 2, and
        # would silently pin the variables: refuse every sequence (tensors, arrays and numbers are fine).
        raise ValueError(
            "bounds given as lists or tuples are ambiguous (a (lb, ub) pair, or SciPy's per-variable (min, max) "
            "pairs): pass (lb, ub) as tensors, or an (n, 2) tensor of (min, max) rows"
        )
    parts = []
    for b, none in zip(pair, (-math.inf, math.inf), strict=True):
        b = torch.as_tensor(none if b is None else b, dtype=x.dtype, device=x.device)  # None: no bound
        if b.dim() > 0 and b.shape != shape:
            raise ValueError(f"a bound must be a scalar or have the shape of x0, {tuple(shape)}; got {tuple(b.shape)}")
        parts.append(b.expand(shape).reshape(-1).clone())
    lb, ub = parts
    if not bool((lb <= ub).all()):
        raise ValueError("infeasible bound: a lower bound exceeds the upper bound")
    return lb, ub


def step_to_bound(
    x: torch.Tensor, d: torch.Tensor, lb: torch.Tensor, ub: torch.Tensor, *, skip_zero_gaps: bool = False
) -> tuple[float, torch.Tensor]:
    """The step ``t`` at which ``x + t d`` first reaches a bound, and the entries that reach theirs there.

    Each entry with ``d != 0`` reaches the bound it moves towards at ``(bound - x) / d``; ``t`` is the smallest of these
    (``inf`` if ``d`` is zero), not clamped: it is negative for an ``x`` outside the box that moves away from it. With
    ``skip_zero_gaps``, an entry already on the bound that it moves towards does not count, as one that stays clipped
    at every step of a projected search. The bounded solvers share it: the step that L-BFGS-B may take inside the box,
    and the faces that ``trf``'s reflection and dogleg's rectangular and projected steps reach.

    Returns:
        tuple: ``(t, faces)``, ``faces`` a boolean tensor of the shape of ``x``.
    """
    limit = torch.where(d > 0, ub, lb)
    reach = d != 0
    if skip_zero_gaps:
        reach = reach & (limit != x)
    strides = torch.where(reach, (limit - x) / d, math.inf)
    t = strides.min().item()
    return t, strides == t


def step_in_box(
    x: torch.Tensor, step: torch.Tensor, lb: torch.Tensor, ub: torch.Tensor, scale: torch.Tensor | None = None
) -> torch.Tensor:
    """``x + scale * step`` kept in ``[lb, ub]``: ``P(x + step)`` without a ``scale``.

    With a ``scale`` (``x_scale``), a coordinate whose step reaches a bound in the scaled coordinates, ``x / scale +
    step`` against ``lb / scale`` or ``ub / scale``, lands on it exactly, as it does without one: ``x + scale * step``
    can round to an ulp short of the bound, which a clamp does not correct, and the coordinate would not count as
    active at the next point.
    """
    moved = torch.minimum(torch.maximum(x + (step if scale is None else scale * step), lb), ub)
    if scale is None:
        return moved
    y = x / scale + step
    return torch.where(y <= lb / scale, lb, torch.where(y >= ub / scale, ub, moved))


def projected_gradient_norm(x: torch.Tensor, g: torch.Tensor, lb: torch.Tensor, ub: torch.Tensor) -> float:
    """Max-norm of the projected gradient ``P(x - g) - x`` (the optimality measure of L-BFGS-B)."""
    pg = g.clone()
    neg, pos = g < 0, g > 0
    pg[neg] = torch.maximum(x - ub, g)[neg]  # a step down the gradient stops at the upper bound
    pg[pos] = torch.minimum(x - lb, g)[pos]
    return pg.abs().max().item() if pg.numel() else 0.0


def parse_strict_bounds(bounds, x: torch.Tensor, shape: torch.Size) -> tuple[torch.Tensor, torch.Tensor]:
    """Flat ``(lb, ub)`` tensors like ``x`` for :func:`piazzi.trf`, as :func:`scipy.optimize.least_squares` takes them.

    ``bounds`` is ``None`` (no bounds: ``-inf`` and ``inf``) or a ``(lb, ub)`` pair, each a scalar or a tensor of the
    shape of ``x0``, and every lower bound must be strictly below its upper bound: the interior method keeps its
    iterates strictly inside the box, so it has no room for a fixed coordinate. :func:`parse_bounds`, for the solvers
    whose iterates may lie on a bound, takes more forms and lets ``lb == ub`` fix a coordinate.
    """
    if bounds is None:
        return torch.full_like(x, -math.inf), torch.full_like(x, math.inf)
    if not (isinstance(bounds, (tuple, list)) and len(bounds) == 2):
        raise ValueError("bounds must be a (lb, ub) pair")
    parts = []
    for b in bounds:
        b = torch.as_tensor(b, dtype=x.dtype, device=x.device)
        if b.dim() > 0 and b.shape != shape:  # like SciPy: a scalar, or exactly the shape of x0
            raise ValueError(f"a bound must be a scalar or have the shape of x0, {tuple(shape)}; got {tuple(b.shape)}")
        parts.append(b.expand(shape).reshape(-1).clone())
    lb, ub = parts
    if not bool((lb < ub).all()):
        raise ValueError("each lower bound must be strictly less than the upper bound")
    return lb, ub


def in_box(x: torch.Tensor, lb: torch.Tensor, ub: torch.Tensor) -> bool:
    """Whether every entry of ``x`` is within its bounds (a NaN is not)."""
    return bool(((x >= lb) & (x <= ub)).all())


def make_strictly_feasible(x, lb, ub, rstep=0.0):
    """Move entries at or beyond a bound (within ``rstep``, relative) just inside it, for :func:`piazzi.trf`.

    With ``rstep = 0`` an entry moves to the adjacent floating-point number inside the bound; with
    ``rstep > 0`` to ``rstep * max(1, |bound|)`` from it (SciPy's ``make_strictly_feasible``). Done on the
    CPU in ``x``'s dtype (``torch.nextafter`` is not available everywhere).
    """
    dev = x.device
    xc, lbc, ubc = x.cpu().clone(), lb.cpu(), ub.cpu()
    below = torch.isfinite(lbc) & (xc - lbc <= rstep * lbc.abs().clamp(min=1))
    above = torch.isfinite(ubc) & (ubc - xc <= rstep * ubc.abs().clamp(min=1))
    if rstep == 0:
        xc[below] = torch.nextafter(lbc, ubc)[below]
        xc[above] = torch.nextafter(ubc, lbc)[above]
    else:
        xc[below] = (lbc + rstep * lbc.abs().clamp(min=1))[below]
        xc[above] = (ubc - rstep * ubc.abs().clamp(min=1))[above]
    bad = (xc < lbc) | (xc > ubc)  # the bounds are one ulp apart: take the middle
    xc[bad] = 0.5 * (lbc[bad] + ubc[bad])
    return xc.to(dev)
