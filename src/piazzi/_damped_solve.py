"""The damped solves of Gauss-Newton and Levenberg-Marquardt, and the Gauss-Newton step that judges the distance.

:func:`piazzi.gauss_newton` runs Gauss-Newton (its own line-search loop) or Levenberg-Marquardt (a strategy of the
trust-region loop, :mod:`piazzi._levenberg_marquardt`). Both solve ``(H + diag(damping)) d = -g`` for a damping that
scales with the curvature, pin the coordinates that a bound blocks, and judge the distance to the minimiser by the
lightly ridged Gauss-Newton step: a :class:`DampedSolver`, made once per run, holds that shared part and its state
(the model of the current point, the pinned coordinates, Marquardt's memory of the curvature, the tolerance of an
inexact solve).
"""

from __future__ import annotations

import math
from typing import Any

import torch

from ._bounds import Box, pinned_model
from ._linear_solvers import LinearSolver
from ._local_quadratic_model import LocalQuadraticModel
from ._results import EvaluationCounts
from ._stopping import cut_by_cap, over, step_small, unmoved
from ._tensors import LINALG_ERROR, lane, max_lane, per_row, retract, transfer

__all__ = [
    "DISTANCE_RESIDUAL_TOLERANCE",
    "MAX_FORCING_TOLERANCE",
    "DampedSolver",
    "capped_rows",
    "distance_ridge",
    "marquardt_diagonal",
    "ridged_rows",
    "step_sizes",
]

# Allow coarse early steps without requiring a nearly exact linear solve far from a minimiser.
MAX_FORCING_TOLERANCE = 0.1
# A step with a larger relative normal-equation residual is not a reliable distance estimate.
DISTANCE_RESIDUAL_TOLERANCE = 1e-3


def distance_ridge(gn_ridge: float) -> tuple[float, bool]:
    """The ridge of the distance checks, and whether a step of ridge ``gn_ridge`` is itself a distance estimate.

    The Gauss-Newton step estimates the distance to the minimiser only when its ridge is light: the distance checks use
    their own (at most the default) ridge, and the Gauss-Newton method's shortcuts are skipped when a large ``gn_ridge``
    damps its step.
    """
    return min(gn_ridge, 1e-6), gn_ridge <= 1e-3


def marquardt_diagonal(diag: torch.Tensor, seen: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor, Any]:
    """Marquardt's damping matrix ``D``: the curvature ``diag(H)`` (with ``seen``, the largest seen so far), floored.

    ``diag`` is one problem's ``diag(H)``, ``(n,)``, or one per row, ``(B, n)``. Returns the curvature to remember,
    ``max(seen, diag)`` (or ``diag``); ``D``, that curvature floored at ``1e-12`` times its largest entry; and that
    largest entry (a Python float for one problem, read once; ``(B, 1)`` for a batch). The floor of a batch is computed
    in float64 where its device has it, as one problem's (from its largest entry as a Python float), then cast; in the
    solve dtype on MPS, which has no float64.
    """
    remembered = diag if seen is None else torch.maximum(seen, diag)
    if remembered.dim() == 1:
        scale = remembered.max().item()
        return remembered, remembered.clamp(min=1e-12 * scale), scale
    top = remembered.amax(-1, keepdim=True)
    wide = torch.float32 if remembered.device.type == "mps" else torch.float64  # MPS has no float64
    floor = (top.to(wide) * 1e-12).to(remembered.dtype)
    return remembered, torch.maximum(remembered, floor), top


def step_sizes(d: torch.Tensor, units: torch.Tensor | None) -> torch.Tensor:
    """The max-norm of each step of ``d``, in the units of its cap (:meth:`DampedSolver.step_size` of each row)."""
    return max_lane(d if units is None else d * units)


def capped_rows(d: torch.Tensor, max_step: float | torch.Tensor, units: torch.Tensor | None = None) -> torch.Tensor:
    """Each step of ``d`` shortened to a max-norm of ``max_step``, as :meth:`DampedSolver.solve_damped` does.

    ``max_step`` is one number, or one per row (float64, on the CPU), and the norms are those of ``d``, or of
    ``d * units`` with the ``units`` that ``max_step`` is in, a factor per coordinate. An infinite step becomes NaN, a
    failed solve. The factor is computed in float64 and then cast.
    """
    step_max = step_sizes(d, units)
    size = step_max.clamp(min=1e-12)
    factor = max_step / size if isinstance(max_step, torch.Tensor) else over(max_step, size)
    factor = torch.where(step_max == math.inf, 0.0, torch.where(factor < 1.0, factor, 1.0))
    return per_row(factor, d) * d


def ridged_rows(
    g: torch.Tensor, H: torch.Tensor, ridge: float, *, marquardt: bool, cap: tuple[Any, Any], mean: Any = None
) -> tuple[torch.Tensor, torch.Tensor]:
    """The Gauss-Newton step of relative ridge ``ridge`` of each model, capped, and whether its solve succeeded.

    ``cap`` is the largest step and its units, as :func:`capped_rows` takes them. ``mean`` is the mean curvature that
    identity damping takes the ridge relative to (default: of ``diag(H)``).
    """
    diag = H.diagonal(dim1=-2, dim2=-1)
    if marquardt:
        damp = ridge * marquardt_diagonal(diag)[1]
    else:
        damp = per_row(ridge * lane(diag.mean(-1) if mean is None else mean), g).expand_as(g)
    d, info = torch.linalg.solve_ex(H + torch.diag_embed(damp), -g)
    return capped_rows(d, *cap), (info == 0).cpu()


class DampedSolver:
    """The damped solves of one run of Gauss-Newton or Levenberg-Marquardt, and their state.

    ``damping`` is ``"identity"`` or ``"marquardt"``; ``remember_curvature`` (Levenberg-Marquardt) makes Marquardt's
    damping use the largest ``diag(H)`` seen so far, as MINPACK does. :meth:`linearise` takes the model of each new
    point, with the bounds as it sees them; the solves then pin the coordinates that the bounds block.
    """

    def __init__(
        self,
        *,
        damping: str,
        remember_curvature: bool,
        manifold,
        max_step: float,
        step_tol: float,
        xtol: float,
        gn_ridge: float,
        linear_solver: LinearSolver | None,
        inexact_linear: bool,
        counts: EvaluationCounts,
        solve_dtype: torch.dtype,
    ):
        self.damping, self.remember_curvature, self.manifold = damping, remember_curvature, manifold
        self.max_step, self.step_tol, self.xtol = max_step, step_tol, xtol
        self.units: torch.Tensor | None = None  # the units that max_step is in, a factor per coordinate (None: 1)
        self.linear_solver, self.inexact_linear, self.counts = linear_solver, inexact_linear, counts
        self.solve_info = torch.finfo(solve_dtype)
        self.check_ridge, light = distance_ridge(gn_ridge)
        self.gn_step_is_distance = light and not inexact_linear
        self.curvature_seen: torch.Tensor | None = (
            None  # the largest diag(H) seen so far (Marquardt, Levenberg-Marquardt)
        )
        # The scale of H for identity damping (tau * max diag(H), the ridge of Gauss-Newton). A matrix-free model
        # without a diagonal gets an estimate of the largest eigenvalue from a few products, made once, at the first
        # model.
        self.estimates: dict[str, float] = {}
        # The model of the current point; with bounds, the bounds as it sees them, the coordinates that are free (None:
        # all of them), and the model that the solves use, ms, with the others pinned (mc itself when none is).
        self.mc: LocalQuadraticModel | None = None
        self.ms: LocalQuadraticModel | None = None
        self.box: Box | None = None
        self.free: torch.Tensor | None = None
        self.initial_gradient: float | None = None
        self.tolerance: float | None = None  # of an inexact linear solve, from the gradient at each new point

    def linearise(self, mc: LocalQuadraticModel, box: Box | None, free: torch.Tensor | None, g_max: float) -> None:
        """Take the model ``mc`` of a new point, with the bounds ``box`` and the free coordinates ``free``."""
        self.mc, self.box, self.free = mc, box, free
        self.ms = mc if free is None else pinned_model(mc, free)
        if self.inexact_linear:
            if self.initial_gradient is None:
                self.initial_gradient = g_max
            self.tolerance = MAX_FORCING_TOLERANCE * math.sqrt(min(g_max / self.initial_gradient, 1.0))

    @property
    def pinned(self) -> LocalQuadraticModel:
        """The model that the solves use: the current one, with the coordinates that the bounds block pinned."""
        assert self.ms is not None  # set by linearise
        return self.ms

    def short(self, step: torch.Tensor, x: torch.Tensor) -> bool:
        """Whether a step is below ``step_tol`` (max-norm) or ``xtol`` (relative, 2-norm) from ``x``, and uncut.

        A step cut to ``max_step`` is no estimate of the distance to the minimiser (:func:`cut_by_cap`).
        """
        small = step_small(step, x, self.manifold, self.step_tol, self.xtol)
        return small and not cut_by_cap(self.step_size(step), self.max_step)

    def curvature_scale(self, mc: LocalQuadraticModel, kind: str) -> float:
        """``max(diag(H))`` or ``mean(diag(H))``, estimated once from products for a model without the diagonal."""
        if mc.has_diag:
            return (mc.diag().max() if kind == "max" else mc.diag().mean()).item()
        if kind not in self.estimates:
            self.estimates[kind] = mc._norm_estimate() if kind == "max" else mc._mean_diag_estimate()
        return self.estimates[kind]

    def damping_vector(self, mc: LocalQuadraticModel, lam: float, current: bool = False) -> torch.Tensor:
        """The damping ``lam * D`` of the solve, with ``D = I`` or Marquardt's ``diag(H)``."""
        if self.damping == "identity":
            return torch.full_like(mc.g, lam)
        diag = mc.diag()
        if self.remember_curvature and not current:
            # MINPACK's scaling: the largest curvature seen so far, so that a coordinate whose curvature
            # collapses (an exponential saturating, say) is not damped less and less. The ridge of
            # Gauss-Newton keeps the current curvature: the line search has no damping to adapt. So do
            # the lightly ridged steps that judge the distance to the minimiser (current=True): a ridge
            # scaled by a curvature that has since collapsed would shorten them and look like convergence.
            seen = self.curvature_seen
            remembered, diag, scale = marquardt_diagonal(
                diag, None if seen is None or seen.shape != diag.shape else seen
            )
            self.curvature_seen = remembered
        else:
            remembered, diag, scale = marquardt_diagonal(diag)
        if lam > self.solve_info.max:
            # The cap bounds lam * max(D). With small D, casting lam alone to the solve dtype can overflow.
            return diag if scale == 0 else (diag / scale) * (lam * scale)
        return lam * diag

    def curvature_seen_max(self) -> float:
        return 0.0 if self.curvature_seen is None else self.curvature_seen.max().item()

    def solve(self, mc, lam, current=False, tolerance=None, *, cap_step=True) -> torch.Tensor:
        """The step of damping ``lam`` (see :meth:`damping_vector`), capped at ``max_step`` unless ``cap_step``."""
        return self.solve_damped(mc, self.damping_vector(mc, lam, current), tolerance, cap_step=cap_step)

    def solve_damped(self, mc, damp, tolerance=None, *, cap_step=True) -> torch.Tensor:
        d = mc._solve(damp, self.linear_solver, report_iterations=self.counts.count_linear, tolerance=tolerance)
        if not cap_step:
            return d
        size = self.step_size(d)
        # An infinite step is a failed solve, whatever the cap: inf * 0 is NaN, which no solver takes for a direction.
        return d * (0.0 if size == math.inf else min(1.0, self.max_step / max(size, 1e-12)))

    def step_size(self, d: torch.Tensor) -> float:
        """The largest entry of the step ``d`` in magnitude, in the units of ``max_step``."""
        return (d if self.units is None else d * self.units).abs().max().item()

    def feasible(self, step: torch.Tensor) -> torch.Tensor:
        """``step`` cut to the box, coordinate by coordinate: the feasible part of a distance estimate."""
        return step if self.box is None else self.box.cut(step)

    def pinned_solve(self, do_solve) -> torch.Tensor:
        """``do_solve(ms)`` on the pinned model, again if the step points out of a bound that a coordinate is on.

        Such a coordinate is pinned too: it is clipped at every step of the search, and the rest of the step, solved
        with it free, no longer fits (MGH 7 with bounds took 273 evaluations instead of 108 without this, and
        dogleg's MGH 18 over 500 iterations of tiny steps): one more solve, no evaluation. The pinning holds for the
        rest of the linearisation.
        """
        d = do_solve(self.ms)
        if self.free is not None:
            d = torch.where(
                self.free, d, torch.zeros_like(d)
            )  # exactly zero, as an iterative solver may leave rounding
        if self.box is not None:
            blocked = self.box.blocked(d)
            if bool(blocked.any()):
                assert self.mc is not None  # set by linearise
                self.free = ~blocked if self.free is None else self.free & ~blocked
                self.ms = pinned_model(self.mc, self.free)
                d = torch.where(self.free, do_solve(self.ms), torch.zeros_like(d))
        return d

    @staticmethod
    def descent_or_none(gc: torch.Tensor, d: torch.Tensor) -> torch.Tensor | None:
        """``d`` if it is a descent direction, else None: no estimate of the distance."""
        return d if torch.dot(gc, d).item() < 0 else None

    def gauss_newton_step(self, mc: LocalQuadraticModel) -> torch.Tensor | None:
        """The lightly ridged Gauss-Newton descent step, or None if unavailable."""
        if self.inexact_linear:
            # Even a light ridge can hide a large error in a weakly constrained direction, so the undamped step is
            # tried first, and trusted only with a small normal-equation residual. Where it has none (a singular
            # or very ill-conditioned H), the lightly ridged step below, solved at the configured tolerance as
            # without inexact_linear, is the estimate.
            try:
                d = self.descent_or_none(mc.g, self.solve(mc, 0.0, cap_step=False))
            except LINALG_ERROR:
                d = None
            if d is not None:
                residual = torch.linalg.vector_norm(mc.matvec(d) + mc.g)
                if residual <= DISTANCE_RESIDUAL_TOLERANCE * torch.linalg.vector_norm(mc.g):
                    return d
        ridge = self.check_ridge * (self.curvature_scale(mc, "mean") if self.damping == "identity" else 1.0)
        try:
            d = self.solve(mc, ridge, current=True)
        except LINALG_ERROR:
            return None
        return self.descent_or_none(mc.g, d)

    def gauss_newton_unmoved(self, mc: LocalQuadraticModel, x: torch.Tensor) -> bool:
        """Whether the Gauss-Newton step from ``x`` (with bounds, cut to the box) leaves it unmoved."""
        d = self.gauss_newton_step(mc)
        if d is None:
            return False
        manifold = self.manifold
        if self.box is None:
            return unmoved(manifold, x, retract(manifold, x, transfer(d, x.device, x.dtype)))
        return unmoved(manifold, x, self.box.trial(1.0, transfer(self.feasible(d), x.device, x.dtype))[0])
