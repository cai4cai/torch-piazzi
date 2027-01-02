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
from typing import Any

import torch

from ._local_quadratic_model import LocalQuadraticModel
from ._manifolds import Manifold, coordinate_scale, rescales_vectors
from ._sparse import entries, is_sparse
from ._tensors import max_lane, transfer

__all__ = [
    "Box",
    "bound_rows",
    "in_box",
    "make_strictly_feasible",
    "parse_bounds",
    "parse_strict_bounds",
    "pin_coordinates",
    "pinned_model",
    "projected_gradient_norm",
    "projected_gradient_size",
    "step_in_box",
    "step_to_bound",
    "trial_in_box",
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
    t, faces = first_bound(x, d, lb, ub, skip_zero_gaps=skip_zero_gaps)
    return t.item(), faces


def first_bound(
    x: torch.Tensor, d: torch.Tensor, lb: torch.Tensor, ub: torch.Tensor, *, skip_zero_gaps: bool = False
) -> tuple[torch.Tensor, torch.Tensor]:
    """:func:`step_to_bound` over the last dimension, for one point or one per row, with ``t`` a tensor."""
    limit = torch.where(d > 0, ub, lb)
    reach = d != 0
    if skip_zero_gaps:
        reach = reach & (limit != x)
    strides = torch.where(reach, (limit - x) / d, math.inf)
    t = strides.amin(-1)
    return t, strides == t[..., None]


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
    return projected_gradient_size(x, g, lb, ub).item()


def projected_gradient_size(x: torch.Tensor, g: torch.Tensor, lb: torch.Tensor, ub: torch.Tensor) -> torch.Tensor:
    """:func:`projected_gradient_norm` over the last dimension, for one point or one per row (:func:`max_lane`)."""
    # a step down the gradient stops at the upper bound, or at the lower one
    down, up = torch.maximum(x - ub, g), torch.minimum(x - lb, g)
    return max_lane(torch.where(g < 0, down, torch.where(g > 0, up, g)))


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


def strict_bound_rows(bounds: list, x: torch.Tensor, shape: torch.Size) -> tuple[torch.Tensor, torch.Tensor]:
    """:func:`parse_strict_bounds` for the problems of a batch: flat ``(lb, ub)`` like ``x``, one row per problem.

    ``bounds`` has a ``(lb, ub)`` pair per problem, all of the same form (a shared bound is one object in every pair),
    whose first the caller has parsed: that checked the form. Also checks that ``x`` lies within them, as ``trf`` does.
    """
    lb, ub = (_side_rows(list(side), x, shape) for side in zip(*bounds, strict=True))
    if not bool((lb < ub).all()):
        raise ValueError("each lower bound must be strictly less than the upper bound")
    if not bool(rows_in_box(x, lb, ub).all()):
        raise ValueError("x0 is infeasible: it lies outside the bounds")
    return lb, ub


def bound_rows(bounds: list, x: torch.Tensor, shape: torch.Size) -> tuple[torch.Tensor, torch.Tensor]:
    """:func:`parse_bounds` for the problems of a batch: flat ``(lb, ub)`` like ``x``, one row per problem.

    ``bounds`` has each problem's bounds, all of the same form (a ``(lb, ub)`` pair, whose shared sides are one object
    in every pair, or a tensor of ``(min, max)`` rows, one object if shared), whose first the caller has parsed: that
    checked the form.
    """
    if isinstance(bounds[0], torch.Tensor):
        rows = _side_rows(bounds, x, bounds[0].shape)
        lb, ub = rows.reshape(*x.shape, 2).unbind(-1)
    else:
        sides = zip(zip(*bounds, strict=True), (-math.inf, math.inf), strict=True)
        # None: no bound
        lb, ub = (_side_rows([none if b is None else b for b in side], x, shape) for side, none in sides)
    if not bool((lb <= ub).all()):
        raise ValueError("infeasible bound: a lower bound exceeds the upper bound")
    return lb, ub


def _side_rows(values: list, x: torch.Tensor, shape: torch.Size) -> torch.Tensor:
    """A bound of each problem of a batch (a scalar or of ``shape``) as flat rows like ``x``, ``(B, n)``."""
    if all(v is values[0] for v in values):  # shared
        row = torch.as_tensor(values[0], dtype=x.dtype, device=x.device).expand(shape).reshape(-1)
        return row.expand(x.shape[0], -1)
    return torch.stack(values).to(x).reshape(x.shape[0], shape.numel())


def in_box(x: torch.Tensor, lb: torch.Tensor, ub: torch.Tensor) -> bool:
    """Whether every entry of ``x`` is within its bounds (a NaN is not)."""
    return bool(rows_in_box(x, lb, ub))


def rows_in_box(x: torch.Tensor, lb: torch.Tensor, ub: torch.Tensor) -> torch.Tensor:
    """:func:`in_box` over the last dimension: one answer per row of ``x``."""
    return ((x >= lb) & (x <= ub)).all(-1)


def make_strictly_feasible(x, lb, ub, rstep=0.0):
    """Move entries at or beyond a bound (within ``rstep``, relative) just inside it, for :func:`piazzi.trf`.

    With ``rstep = 0`` an entry moves to the adjacent floating-point number inside the bound; with
    ``rstep > 0`` to ``rstep * max(1, |bound|)`` from it (SciPy's ``make_strictly_feasible``). Done on the
    CPU in ``x``'s dtype (``torch.nextafter`` is not available everywhere). Of one point, or of one per row.
    """
    dev = x.device
    xc, lbc, ubc = x.cpu(), lb.cpu(), ub.cpu()
    lb_margin: Any = 0.0
    ub_margin: Any = 0.0
    if rstep > 0:
        lb_margin, ub_margin = rstep * lbc.abs().clamp(min=1), rstep * ubc.abs().clamp(min=1)
    below, above = xc - lbc <= lb_margin, ubc - xc <= ub_margin
    below, above = below & torch.isfinite(lbc), above & torch.isfinite(ubc)
    if not bool((below | above).any()):  # the usual trial: strictly inside
        return x
    if rstep == 0:
        lb_in, ub_in = torch.nextafter(lbc, ubc), torch.nextafter(ubc, lbc)
    else:
        lb_in, ub_in = lbc + lb_margin, ubc - ub_margin
    xc = torch.where(above, ub_in, torch.where(below, lb_in, xc))
    bad = (xc < lbc) | (xc > ubc)  # the bounds are one ulp apart: take the middle
    return torch.where(bad, 0.5 * (lbc + ubc), xc).to(dev)


def pin_coordinates(
    H: torch.Tensor, g: torch.Tensor, free: torch.Tensor, diag: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """``H``, ``g`` and ``diag(H)`` with the coordinates that are not free pinned: a zero step along them, at full size.

    Their rows and columns of ``H`` are zero but for a diagonal entry, and their entries of ``g`` are zero, so every
    step leaves them where they are. Removing them instead would change the layout that a structured linear solver
    relies on (the eliminated blocks of :func:`piazzi.schur_solver`). The diagonal entry is the largest free one, so
    that the floors and means relative to ``diag(H)`` are those of the free coordinates. A sparse ``H`` stays sparse.
    ``diag`` is ``diag(H)``, as the model caches it; the pinned diagonal is made from it, without a pass over ``H``.
    """
    pinned = ~free
    free_diag = diag[free].abs()
    pin = free_diag.max().item() if free_diag.numel() else 1.0
    pin = pin if pin > 0 else 1.0
    g = torch.where(pinned, torch.zeros_like(g), g)
    pinned_diag = torch.where(pinned, torch.full_like(diag, pin), diag)
    if not is_sparse(H):
        keep = (free[:, None] & free[None, :]).to(H.dtype)
        return H * keep + torch.diag(pinned.to(H.dtype) * pin), g, pinned_diag
    rows, cols, values = entries(H)
    keep = free[rows] & free[cols]
    where = pinned.nonzero().reshape(-1)
    indices = torch.cat((torch.stack((rows[keep], cols[keep])), torch.stack((where, where))), dim=1)
    values = torch.cat((values[keep], values.new_full((where.numel(),), pin)))
    return torch.sparse_coo_tensor(indices, values, H.shape, check_invariants=False).coalesce(), g, pinned_diag


def pinned_model(mc: LocalQuadraticModel, free: torch.Tensor) -> LocalQuadraticModel:
    """``mc`` with the coordinates that are not ``free`` pinned: a zero step along them in every solve.

    With ``H`` (dense or sparse), as :func:`pin_coordinates` does it; for a matrix-free model, through its products:
    ``v -> m * H (m * v) + pin * (1 - m) * v`` with ``m`` the mask of the free coordinates, and the pinned diagonal if
    the model has one. The pin is the largest free diagonal entry (1 without a diagonal). ``loss`` and ``aux`` are
    those of ``mc``.
    """
    if not mc._matrix_free:
        H, g, diag = pin_coordinates(mc.H, mc.g, free, mc.diag())
        pinned = LocalQuadraticModel(mc.loss, g, H, mc.aux)
        pinned._cache["diag"] = diag  # what diag() would compute, by another pass over H
        return pinned
    mask = free.to(mc.g.dtype)
    diag = mc.diag() if mc.has_diag else None
    free_diag = None if diag is None else diag[free].abs()
    pin = free_diag.max().item() if free_diag is not None and free_diag.numel() else 1.0
    pin = pin if pin > 0 else 1.0
    g = mc.g * mask

    def matvec(v):
        return mask * mc.matvec(mask * v) + pin * (1 - mask) * v

    pinned_diag = None if diag is None else torch.where(free, diag, torch.full_like(diag, pin))
    return LocalQuadraticModel.from_operator(mc.loss, g, matvec, diag=pinned_diag, aux=mc.aux)


def trial_in_box(
    x: torch.Tensor,
    step: torch.Tensor,
    lb: torch.Tensor,
    ub: torch.Tensor,
    scale: torch.Tensor | None = None,
    faces: torch.Tensor | None = None,
) -> tuple[torch.Tensor, bool]:
    """The trial point ``P(x + scale * step)`` of a projected search, and whether a bound cut it.

    :func:`step_in_box` keeps the point in the box; ``faces``, the coordinates that the step takes exactly to the
    bound it moves towards (from :func:`step_to_bound`), are put on that bound, so that rounding does not leave them a
    hair inside, where they would not count as active at the next point.
    """
    unclamped = x + (step if scale is None else scale * step)
    x_new = step_in_box(x, step, lb, ub, scale)
    clipped = not torch.equal(x_new, unclamped)
    if faces is not None:
        x_new = torch.where(faces, torch.where(step > 0, ub, lb), x_new)
    return x_new, clipped


class Box:
    """The bounds as a bounded solver sees them at one point ``x``: the shared state of a linearisation.

    ``x`` and the bounds ``lb`` and ``ub`` (flat, on the side of ``x``) stay in the units of ``x``; the step, the gaps
    to the bounds and the projected gradient are in the coordinates of ``g`` and ``H`` (divided by the scale of
    ``x_scale``, a ``manifold`` for which :func:`~piazzi._manifolds.rescales_vectors` holds), on the solve side
    (``device`` and ``dtype``). Used by :func:`piazzi.dogleg` and :func:`piazzi.gauss_newton`.

    Attributes:
        point (Tensor): ``x`` on the solve side, shaped ``(n,)``.
        lower (Tensor): ``lb - x`` in the coordinates of ``g``, shaped ``(n,)``: the step to each lower bound.
        upper (Tensor): ``ub - x``, likewise.
        scale (Tensor or None): the scale of each coordinate, with ``x_scale``.
        g_max (float): the max-norm of the projected gradient, ``P(x - g) - x``.
        free (Tensor or None): the coordinates that are neither fixed nor on a bound with the gradient pointing out of
            the box, or ``None`` when every one is.
    """

    def __init__(
        self,
        x: torch.Tensor,
        limits: tuple[torch.Tensor, torch.Tensor],
        g: torch.Tensor,
        manifold: Manifold | None,
        device: str | torch.device,
        dtype: torch.dtype,
    ):
        self.x, (self.lb, self.ub) = x, limits
        self.device, self.dtype = device, dtype
        point, lower, upper = self.host(x), self.host(self.lb), self.host(self.ub)
        self.scale = None if manifold is None else coordinate_scale(manifold, x, g)
        if self.scale is None:
            self.g_max = projected_gradient_norm(point, g, lower, upper)
        else:
            self.g_max = projected_gradient_norm(point / self.scale, g, lower / self.scale, upper / self.scale)
        self._scale_x = None if self.scale is None else transfer(self.scale, x.device, x.dtype)
        self.point = point
        self.lower, self.upper = self.to_tangent(lower - point), self.to_tangent(upper - point)
        active = (lower == upper) | ((point == lower) & (g > 0)) | ((point == upper) & (g < 0))
        self.free = ~active if bool(active.any()) else None

    def host(self, v: torch.Tensor) -> torch.Tensor:
        """``v`` on the solve side."""
        return transfer(v, self.device, self.dtype)

    def to_tangent(self, v: torch.Tensor) -> torch.Tensor:
        """A change of ``x``, on the solve side, in the coordinates of ``g`` (divided by the scale)."""
        return v if self.scale is None else v / self.scale

    def to_ambient(self, v: torch.Tensor) -> torch.Tensor:
        """A step in the coordinates of ``g`` as a change of ``x``, on the solve side."""
        return v if self.scale is None else v * self.scale

    def cut(self, step: torch.Tensor) -> torch.Tensor:
        """``step`` cut to the box, coordinate by coordinate: the feasible part of a distance estimate."""
        return torch.minimum(torch.maximum(step, self.lower), self.upper)

    def blocked(self, step: torch.Tensor) -> torch.Tensor:
        """The coordinates on a bound that ``step`` points out of: the projection clips them at every step."""
        return ((self.lower == 0) & (step < 0)) | ((self.upper == 0) & (step > 0))

    def first_bound(self, step: torch.Tensor) -> tuple[float, torch.Tensor]:
        """The step along ``step`` to the first bound it meets, not counting one it is already on, and its faces.

        The faces are on the side of ``x``, for :meth:`trial`.
        """
        stride, faces = step_to_bound(torch.zeros_like(step), step, self.lower, self.upper, skip_zero_gaps=True)
        return stride, faces.to(self.x.device)

    def trial(
        self, a: float, step_x: torch.Tensor, faces: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor, bool]:
        """The trial point ``P(x + a s)``, its step (coordinates of ``g``, solve side), and whether a bound cut it.

        ``step_x`` is ``s`` on the side of ``x``; ``faces``, the coordinates that ``a`` takes exactly to a bound (from
        :meth:`first_bound`).
        """
        x_a, clipped = trial_in_box(self.x, a * step_x, self.lb, self.ub, self._scale_x, faces)
        return x_a, self.to_tangent(self.host(x_a) - self.point), clipped


def check_bounds_manifold(manifold: Manifold | None) -> None:
    """Raise ``ValueError`` unless bounds can combine with ``manifold``: none, or plain vectors.

    A manifold that only rescales plain vectors (:class:`piazzi.Euclidean`, or the rescaling of ``x_scale``) keeps
    ``x``, where the bounds are: it scales the step alone.
    """
    if manifold is not None and not rescales_vectors(manifold):
        raise ValueError("bounds do not combine with a manifold other than plain vectors (Euclidean, or x_scale)")


def feasible_bounds(bounds, x: torch.Tensor, shape: torch.Size) -> tuple[torch.Tensor, torch.Tensor]:
    """The bounds parsed by :func:`parse_bounds`, checked to contain the flat point ``x``.

    Outside, not "not inside": a NaN in ``x0`` is neither, and reaches the check that the objective is finite at
    ``x0``.
    """
    limits = parse_bounds(bounds, x, shape)
    if bool(((x < limits[0]) | (x > limits[1])).any()):
        raise ValueError("x0 is outside bounds")
    return limits
