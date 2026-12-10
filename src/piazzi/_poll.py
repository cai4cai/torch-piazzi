"""The convergence check of the wrappers around derivative-free and third-party optimisers: a final poll.

A wrapper such as :mod:`piazzi.nlopt` stops when its optimiser says the search has settled, by tolerances
of its own on the change in the value or the point. Those tolerances are absolute, or relative to quantities the
optimiser chose, and they stop runs far from a minimiser (a stalled search satisfies them too). Before such a run
is reported as converged, the wrapper evaluates the objective at a small step either side of the final point
along each variable, as a pattern search polls its mesh: if none of these points is lower, beyond the rounding
noise of the value, the point is a minimiser to working precision along every variable. This evidence comes from
the objective alone, not from the optimiser's own state.

The step along variable ``i`` is ``eps ** (1/3) * max(abs(y_i), scale_i)``, with ``eps`` the machine epsilon of
the dtype of ``x0`` and ``scale`` the characteristic size of the variables (``x_scale``, 1 by default): about
``6e-6`` of the size of the variable in float64, ``5e-3`` in float32. A first-order change of the value larger than
its second-order change and its rounding noise shows as a lower point, so a point that passes the poll has a
gradient below about ``step * curvature`` along every variable. The check costs up to ``2 n`` value-only
evaluations, made once, at the end of a run that the optimiser reports as settled.
"""

from __future__ import annotations

import torch

from ._stopping import rounding_noise

__all__ = ["noise", "poll_points", "poll_step"]


def poll_step(dtype: torch.dtype) -> float:
    """The step of the poll relative to the size of each variable: ``eps ** (1/3)`` of ``dtype``."""
    return float(torch.finfo(dtype).eps) ** (1 / 3)


def poll_points(
    y: torch.Tensor,
    scale: torch.Tensor | None = None,
    box: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> torch.Tensor:
    """The points of the final poll around ``y``: a step either side along each variable, inside the box.

    Args:
        y (Tensor): the final point, of shape ``(n,)``, in the optimiser's variables.
        scale (Tensor, optional): the characteristic size of each variable, of shape ``(n,)``. Default: ``None``,
            which means 1.
        box (tuple of Tensor, optional): the bounds ``(lower, upper)`` on ``y``, each of shape ``(n,)``: the points
            are clamped into the box, and a point that the clamp brings back to ``y`` is left out. Default: ``None``

    Returns:
        Tensor: the points, of shape ``(k, n)`` with ``k <= 2 n``: ``y + step_i e_i`` for every ``i``, then
        ``y - step_i e_i``, with ``step_i = poll_step(y.dtype) * max(abs(y_i), scale_i)``.
    """
    size = y.abs().clamp_min(1.0) if scale is None else torch.maximum(y.abs(), scale.to(y))
    step = poll_step(y.dtype) * size
    eye = torch.diag(step)
    points = torch.cat([y + eye, y - eye])
    if box is not None:
        points = torch.minimum(torch.maximum(points, box[0].to(y)), box[1].to(y))
    keep = (points != y).any(dim=1)
    return points[keep]


def noise(value: torch.Tensor) -> float:
    """The rounding noise of an objective value, ``8 * eps * abs(value)``, as for piazzi's own solvers."""
    return rounding_noise(float(value), value.dtype)
