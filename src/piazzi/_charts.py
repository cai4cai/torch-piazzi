"""Charts that let a backend which optimises a flat vector of its own work on piazzi's points.

Third-party optimisers (SciPy, pytorch-minimize, ``torch.optim``, PyPose) see only the variables
they are given. Where one has no support of its own for a manifold or for ``x_scale``, a chart maps
its variables to the point that the user's function, callback and result receive:

- :class:`ScaledVariables`, for ``x_scale`` on plain vectors: the backend works in
  ``y = x / x_scale``, an exact linear change of variables everywhere;
- :class:`FixedAnchor`, for a manifold: the backend works in tangent coordinates about ``x0``,
  ``x = plus(x0, delta)``, a chart that is fixed for the whole run (a backend runs its own loop, so
  piazzi cannot re-centre it), undistorted at ``x0`` only; the ``torch.optim`` wrapper, which runs the loop
  itself, can move it to each new point instead (:meth:`FixedAnchor.recentre`).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace

import torch

from ._manifolds import Euclidean, Manifold, Scaled, XScale, scaled_manifold
from ._results import Callback, IterationInfo, OptimizeResult
from ._tensors import check_x0

__all__ = ["FixedAnchor", "ScaledVariables", "chart_for"]


class _Chart:
    """What every chart provides: the backend's starting variables ``x0`` and the map ``point``."""

    x0: torch.Tensor  # the backend's starting variables, flat
    shape: torch.Size  # the shape of the user's point

    def point(self, y: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def wrap_fun(self, fun: Callable) -> Callable:
        """``fun`` of the backend's variables: the user's ``fun`` at the point, with any extra arguments."""

        def wrapped(y, *args, **kwargs):
            return fun(self.point(y), *args, **kwargs)

        return wrapped

    def wrap_callback(self, callback: Callback | None) -> Callback | None:
        """The user's callback, given the point rather than the backend's variables."""
        if callback is None:
            return None

        def wrapped(info: IterationInfo) -> bool | None:
            with torch.no_grad():
                point = self.point(info.x)
            return callback(replace(info, x=point))

        return wrapped

    def result(self, result: OptimizeResult) -> OptimizeResult:
        """The result with ``x`` the point, without evaluating anything (``raw`` keeps the backend's variables)."""
        with torch.no_grad():
            best = None if result.recorded_best_x is None else self.point(result.recorded_best_x)
            return replace(result, x=self.point(result.x), recorded_best_x=best)


class ScaledVariables(_Chart):
    """``x_scale`` on plain vectors: ``x = x0 + x_scale * (y - y0)`` with ``y0 = x0 / x_scale``.

    The backend sees variables ``y`` of the size of ``x / x_scale`` (not an offset from ``x0``, which
    would start at zero), so that its tolerances relative to ``y``, its initial simplex and the like keep
    their meaning; ``x0`` itself is reproduced exactly at ``y = y0``. A box on ``x`` maps to one on ``y``
    (:meth:`box`).
    """

    def __init__(self, x0: torch.Tensor, x_scale: XScale):
        flat, self.shape = check_x0(x0)
        self.anchor = flat
        self.scale = Scaled(Euclidean(), x_scale)._scale_for(flat, flat)  # validated: positive, finite, sized
        self.x0 = flat / self.scale
        self._box: tuple[torch.Tensor, torch.Tensor] | None = None

    def point(self, y: torch.Tensor) -> torch.Tensor:
        x = self.anchor + self.scale * (y.reshape(-1) - self.x0)
        if self._box is not None:
            # A y on its converted bound can map an ulp outside the box on x (about 1 time in 16): clamp the value,
            # but keep the derivative of the map, which clamp would zero there (straight-through).
            x = x + (torch.clamp(x, *self._box) - x).detach()
        return x.reshape(self.shape).clone()

    def box(self, lower: torch.Tensor, upper: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """The box ``lower <= x <= upper`` as one on ``y``, by the chart's map; :meth:`point` then stays in it.

        ``lower`` and ``upper`` are flat, in the dtype and on the device of ``x0``, with ``-inf`` / ``inf`` for no
        bound. ``x0`` is reproduced exactly if it is in the box.
        """
        self._box = lower, upper
        return self.x0 + (lower - self.anchor) / self.scale, self.x0 + (upper - self.anchor) / self.scale

    def gradient(self, g: torch.Tensor) -> torch.Tensor:
        """A gradient with respect to ``x`` as one with respect to ``y``, flat: ``x_scale * g``."""
        return self.scale * g.reshape(-1)

    def direction(self, v: torch.Tensor) -> torch.Tensor:
        """A direction in ``y`` as one in ``x``, shaped like ``x``: ``x_scale * v``."""
        return (self.scale * v.reshape(-1)).reshape(self.shape)


class FixedAnchor(_Chart):
    """A manifold through a chart fixed at ``x0``: ``x = plus(x0, delta)``, with ``delta`` starting at zero.

    ``x0`` is first moved onto the manifold with ``manifold.project``. With ``x_scale``, the tangent coordinates are
    scaled as for the native solvers, ``delta = x_scale * y``.
    """

    def __init__(self, x0: torch.Tensor, manifold: Manifold | None, x_scale: XScale | None = None):
        chart = scaled_manifold(manifold, x_scale)
        assert chart is not None  # callers construct a chart only for manifold or scaled runs
        # On the manifold first, as for the native solvers: plus only corrects rounding, so an x0 that is only roughly
        # on it would be given to fun as it is, and the first step would jump onto the manifold unpredicted.
        self.anchor, self.shape = check_x0(x0, chart)
        self.manifold = chart
        self.x0 = self.anchor.new_zeros(chart.tangent_size(self.anchor))
        if self.x0.numel() == 0:
            raise ValueError("a fixed-anchor backend requires at least one free parameter")

    def point(self, y: torch.Tensor) -> torch.Tensor:
        return self.manifold.plus(self.anchor, y.reshape(-1)).reshape(self.shape).clone()

    def pullback(self, y: torch.Tensor, grad: torch.Tensor) -> torch.Tensor:
        """A gradient with respect to the point at ``point(y)`` as one with respect to ``y``: ``J^T grad``.

        ``J`` is the derivative of ``y -> point(y)``, by autodiff through ``plus``; ``fun`` is not evaluated.
        """
        y = y.detach().reshape(-1).requires_grad_(True)
        with torch.enable_grad():
            moved = self.manifold.plus(self.anchor, y)
            (g,) = torch.autograd.grad(moved, y, grad_outputs=grad.reshape(moved.shape), allow_unused=True)
        return torch.zeros_like(y) if g is None else g

    def recentre(self, y: torch.Tensor) -> None:
        """Move the chart's centre to ``point(y)``, where ``y = 0`` then is."""
        with torch.no_grad():
            self.anchor = self.manifold.plus(self.anchor, y.detach().reshape(-1)).clone()


def chart_for(
    x0: torch.Tensor, manifold: Manifold | None, x_scale: XScale | None
) -> ScaledVariables | FixedAnchor | None:
    """The chart for a backend with neither ``x_scale`` nor manifolds of its own, or ``None`` if none is needed.

    :class:`piazzi.Euclidean` counts as no manifold. ``x_scale`` alone is an exact change of variables
    (:class:`ScaledVariables`); a manifold needs a chart fixed at ``x0`` (:class:`FixedAnchor`), which ``x_scale``
    then scales.
    """
    if type(manifold) is Euclidean:
        manifold = None
    if manifold is None:
        return None if x_scale is None else ScaledVariables(x0, x_scale)
    return FixedAnchor(x0, manifold, x_scale)
