"""Levenberg-Marquardt: the damped step and Nielsen's damping update, a strategy of the trust-region loop.

:func:`piazzi.gauss_newton` (``method="lm"``) runs :class:`LevenbergMarquardt` in the loop of
:mod:`piazzi._trust_region` with the damped solves of :class:`piazzi._damped_solve.DampedSolver`. The damping updates
are functions of tensors with one entry per problem (:func:`damping_after_accept`,
:func:`damping_after_reject`), shared with the vectorised phases of batched runs (:class:`LevenbergMarquardtPhases`).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import torch

from ._damped_solve import DampedSolver, capped_rows, distance_ridge, marquardt_diagonal, ridged_rows
from ._local_quadratic_model import LocalQuadraticModel
from ._stopping import below_noise, gain_ratio, over, rounding_noise, unmoved
from ._tensors import LINALG_ERROR, lane, num, per_row, transfer
from ._trust_region import Step, Trial, predicted_decrease
from ._trust_region_phases import TrustRegionPhases

__all__ = [
    "LevenbergMarquardt",
    "LevenbergMarquardtPhases",
    "damping_after_accept",
    "damping_after_reject",
]


# A model that predicted the decrease to within this fraction is exact at the scale of the step: only the damping
# keeps the step short, and it then falls by EXACT_MODEL_FACTOR rather than by Nielsen's 1/3. In a nearly flat valley
# the steps grow as fast as the damping falls, and at 1/3 a run creeps, until rounding takes it out of the valley
# (MGH 9 from 100 x0 ended at another stationary point). At 1/100 the run still leaves that valley, and finds its way
# back after some 300 evaluations; 1e-3 loses MGH 10 from some starts, and takes 30 % more evaluations with a band of
# 5 %.
EXACT_MODEL = 0.01
EXACT_MODEL_FACTOR = 0.003


def damping_after_accept(lam: Any, rho: Any, floor: Any) -> Any:
    """The update of Levenberg-Marquardt's damping after a trial accepted with gain ratio ``rho``.

    Nielsen's ``lam * max(1/3, 1 - (2 rho - 1)^3)``, or ``0.003 lam`` where the model predicted the decrease to within
    1 % (``EXACT_MODEL``), but never below ``min(lam, floor)``. Tensors of shape ``(B,)``, as the rules of
    :mod:`piazzi._stopping`.
    """
    # pow with a tensor exponent, as Python's float ** 3: ``tensor ** 3`` is x * x * x, which rounds differently
    cube = torch.pow(2.0 * rho - 1.0, torch.full_like(rho, 3.0))
    factor = (1.0 - cube).clamp(min=1.0 / 3.0)
    factor = torch.where((rho - 1.0).abs() <= EXACT_MODEL, EXACT_MODEL_FACTOR, factor)
    return torch.maximum(torch.minimum(lam, floor), lam * factor)


def damping_after_reject(lam: Any, increased: Any, cap: Any) -> Any:
    """Levenberg-Marquardt's damping after a rejection: ``increased``, at most ``cap``, and never below ``lam``."""
    return torch.maximum(lam, torch.minimum(increased, cap))


def damping_cap(ridge_cap: float, diag_max: Any, seen_max: Any) -> Any:
    """The largest damping of Marquardt's ``D``: ``ridge_cap / max(diag_max, seen_max, 1e-300)``.

    ``ridge_cap`` is the largest ridge that ``H + ridge * D`` can hold; ``diag_max`` and ``seen_max`` are the largest
    current and remembered curvatures (float64 tensors with one entry per problem, zero-dimensional in a single run).
    """
    return over(ridge_cap, torch.maximum(diag_max, seen_max).clamp(min=1e-300))


class LevenbergMarquardt:
    """The damped step and Nielsen's damping update, for :func:`piazzi._trust_region.trust_region`.

    ``solver`` gives the damped solves and the Gauss-Newton step that judges the distance; ``tau`` sets the initial
    damping (relative to ``max(diag H)`` for identity damping); ``bounded`` says that the loop projects the steps onto
    bounds.
    """

    def __init__(self, solver: DampedSolver, *, tau: float, bounded: bool):
        self.solver, self.tau, self.bounded = solver, tau, bounded
        self.lam, self.nu = 0.0, 2.0
        self.x = torch.empty(0)
        self.mc: LocalQuadraticModel | None = None
        self.d = self.damp = torch.empty(0)  # the last step and the damping vector that it was solved with
        # Whether this trial, and the next, is the lightly damped Gauss-Newton step, and whether it has been tried
        # from the current point (see step_rejected).
        self.gn_trial = self.try_gn = self.gn_tried = False
        self.gn_lam = 0.0  # the damping of the last Gauss-Newton trial
        self.ridge_cap = solver.solve_info.max / 8.0  # the largest ridge that H + ridge * D can hold
        # The smallest damping that worked after a failed solve, relative to curvature_unit: a failure shows that
        # the damping is lost in the rounding of the solve, so accepted steps stop lowering it below this level.
        # Without a failure there is no floor: a fixed one (eps * curvature) over-damps the small-curvature coordinates
        # of badly scaled problems.
        self.floor_ratio = 0.0
        self.forget_first()

    def forget_first(self):
        # Evidence from the first trial at the current point. A failed first solve leaves it unset, so a later,
        # more heavily damped trial cannot establish convergence from its small prediction. The first trial's
        # point is kept, and whether it left x unmoved is found out on the first rejection that asks.
        self.pred_first: float = math.inf
        self.first_x: torch.Tensor | None = None
        self.first_unmoved: bool | None = None
        self.gn_checked: bool | None = None
        self.gn_pred: float | None = None

    def curvature_unit(self, mc):
        """What ``lam`` multiplies: ``max(diag H)`` for identity damping, 1 for Marquardt damping (``D = diag H``)."""
        return self.solver.curvature_scale(mc, "max") if self.solver.damping == "identity" else 1.0

    def lam_floor(self, mc):
        return self.floor_ratio * self.curvature_unit(mc) if self.floor_ratio > 0 else 0.0  # no read without a floor

    def raised_damping(self, mc, lam, nu, *, solve_failed=False):
        # Bound lam * max(D) so repeated rejections cannot overflow the solve dtype; never lower
        # an initial ridge already above the cap. A zero initial ridge can grow after a failed solve,
        # which jumps at least to the rounding level of the solve: less changes nothing in H + lam D.
        solver, info = self.solver, self.solver.solve_info
        if solver.damping == "identity":
            cap = num(self.ridge_cap / 1.0)
        else:
            cap = damping_cap(self.ridge_cap, num(mc.diag().max().item()), num(solver.curvature_seen_max()))
        increased = lam * nu
        if solve_failed:
            increased = max(increased, info.eps * self.curvature_unit(mc), info.tiny)
        return float(damping_after_reject(num(lam), num(increased), cap))

    def start(self, mc):
        self.lam = self.tau * self.curvature_unit(mc)

    def linearise(self, x, model, box, box_free, g_max):
        # The state that the solves read: the model, the bounds and the pinned coordinates.
        self.solver.linearise(model, box, box_free, g_max)
        self.x, self.mc = x, model

    def compute_step(self, first):
        mc, solver = self.mc, self.solver
        assert mc is not None  # set by linearise
        self.gn_trial, self.try_gn = self.try_gn, False
        try:
            # The damping of the full model: the pinned diagonal is no curvature to remember. The Gauss-Newton
            # trial has the light ridge of the distance checks, relative to the current curvature.
            if self.gn_trial:
                self.gn_tried = True
                identity = solver.damping == "identity"
                self.gn_lam = solver.check_ridge * (solver.curvature_scale(mc, "mean") if identity else 1.0)
                damp = solver.damping_vector(mc, self.gn_lam, current=True)
            else:
                damp = solver.damping_vector(mc, self.lam)
            tol = solver.tolerance
            d = solver.pinned_solve(lambda m, damp=damp, tol=tol: solver.solve_damped(m, damp, tol))
        except LINALG_ERROR:
            return None
        self.d, self.damp = d, damp
        return Step(d)

    def step_invalid(self, give_up):
        mc, info = self.mc, self.solver.solve_info
        assert mc is not None  # set by linearise
        next_lam = self.raised_damping(mc, self.lam, self.nu, solve_failed=True)
        if give_up or next_lam == self.lam:
            return "damped linear solve failed"
        self.floor_ratio = max(self.floor_ratio, next_lam / max(self.curvature_unit(mc), info.tiny))
        self.lam, self.nu = next_lam, self.nu * 2.0
        return None

    def step_accepted(self, trial: Trial):
        mc, x, d, mc_new, solver = self.mc, self.x, self.d, trial.model, self.solver
        assert mc is not None and mc_new is not None  # set by linearise, and evaluated by the loop
        # The damping follows the decrease against the prediction for the unprojected step, as in Ceres, with the
        # loss of the accepted point as the system gives it.
        rho = (trial.f_val - trial.fn) / max(trial.pred_path, 1e-20) if self.bounded else trial.rho
        lam = float(damping_after_accept(num(self.lam), num(rho), num(self.lam_floor(mc_new))))
        if self.gn_trial:
            # The damping had grown out of the scale of the step, and the lightly damped step was good: back to
            # that light damping, from which the gain ratio takes it up again where the model is not.
            lam = max(self.lam_floor(mc_new), self.gn_lam)
        self.lam, self.nu, self.gn_tried = lam, 2.0, False
        self.forget_first()
        converged = False
        if solver.short(solver.feasible(d), x):
            # The damped step is short, which may only mean that lam is large: the undamped
            # Gauss-Newton step from the same point (one extra solve, no evaluation, unless
            # the damping is light) is what estimates the distance to the minimiser. Without
            # a Gauss-Newton descent step there is no such estimate, and no convergence.
            # With light damping (at most 1e-3 of the curvature on every coordinate), the damped step
            # is already the Gauss-Newton step to within 0.1 %: no separate Gauss-Newton solve needed.
            # Without the diagonal of H there is no per-coordinate curvature to compare with: never lightly damped.
            lightly_damped = (
                not solver.inexact_linear and mc.has_diag and bool((self.damp <= 1e-3 * mc.diag().abs()).all())
            )
            d_gn = solver.descent_or_none(mc.g, d) if lightly_damped else solver.gauss_newton_step(solver.pinned)
            converged = d_gn is not None and solver.short(solver.feasible(d_gn), x)
        return converged, None

    def step_rejected(self, trial: Trial):
        mc, x, fn, f_val, dtype, solver = self.mc, self.x, trial.fn, trial.f_val, trial.dtype, self.solver
        assert mc is not None  # set by linearise
        if trial.first:
            # The prediction of the first trial from this point: rejections raise lam and shrink later
            # predictions, which must not pass for convergence far from a minimiser. The first trial is damped,
            # so its size alone does not estimate the distance to the minimiser: when it leaves x unmoved, the
            # Gauss-Newton step is checked as well, once.
            self.forget_first()
            self.pred_first, self.first_x = trial.pred_first, trial.x_first
        # A repeated trial point costs a solve but no evaluation, and does not count as a rejection while the
        # damping can still grow: from a damping far below the rounding of H + lam D (an accepted step lowers lam
        # by up to 333) the run spent max_rejections on the same point and ended "too many rejected steps in a
        # row". Jumping to the rounding level instead would skip dampings that the old scan tried, on which the
        # path of a far start can depend abruptly (MGH10 with tau=1e-20 in notebooks/nist_strd.ipynb).
        lam_before = self.lam
        self.lam = self.raised_damping(mc, self.lam, self.nu)
        self.nu *= 2.0
        # A repeated point that the line search ran from counts: the search costs evaluations, and without the
        # count a corner that clips every step to the same point would search at every iteration until lam
        # reached its cap.
        counts = not (trial.repeated and not trial.searched and self.lam > lam_before)
        if self.first_x is not None and math.isfinite(fn):
            if self.first_unmoved is None:  # x is unchanged since the first trial
                self.first_unmoved = unmoved(solver.manifold, x, self.first_x)
            if self.first_unmoved:
                if self.gn_checked is None:
                    self.gn_checked = solver.gauss_newton_unmoved(solver.pinned, x)
                if self.gn_checked:
                    return counts, (True, "step below the resolution of x")
        # With bounds, the magnitudes: a projected step can be predicted to go up, which is no small decrease.
        bounded = self.bounded
        if below_noise(num(abs(self.pred_first) if bounded else self.pred_first), num(fn), num(f_val), dtype):
            # The damped first trial's prediction may be small only because lam is large:
            # the undamped Gauss-Newton step's prediction must be below the noise too.
            if self.gn_pred is None:  # without a Gauss-Newton descent step, no evidence (inf)
                d_gn = solver.gauss_newton_step(solver.pinned)
                self.gn_pred = math.inf if d_gn is None else predicted_decrease(mc, solver.feasible(d_gn))
            if below_noise(num(abs(self.gn_pred) if bounded else self.gn_pred), num(fn), num(f_val), dtype):
                return counts, (True, "predicted decrease below rounding noise")
        # A trial that the model puts below the rounding noise, and whose loss did not measurably change, is too
        # short to measure anything: raising the damping again only shortens the next one, and the run would
        # spend its rejections there, at a minimiser or not. Try the lightly damped Gauss-Newton step instead,
        # once from this point (one more solve and one value evaluation).
        noise = rounding_noise(f_val, dtype)
        if self.gn_trial:
            # The lightly damped Gauss-Newton step, a descent step, failed too, and its loss is within the rounding
            # noise of the current one: neither the damped steps (too short to measure) nor the step of the model
            # itself change the loss measurably. A step that changes it measurably, up or down, is no such
            # evidence (from a far start it overshoots), nor is an uphill one.
            moved_by_noise = trial.moved and math.isfinite(fn) and abs(fn - f_val) <= noise
            if moved_by_noise and torch.dot(mc.g, trial.s).item() < 0:
                return counts, (True, "Gauss-Newton step below rounding noise")
        elif not self.gn_tried and math.isfinite(fn) and abs(trial.pred) <= noise and fn <= f_val + noise:
            self.try_gn = True
        return counts, None


# The verdicts of a rejected trial at the current point, by code (0: none).
REJECTION_VERDICTS = {
    1: "step below the resolution of x",
    2: "predicted decrease below rounding noise",
    3: "Gauss-Newton step below rounding noise",
}


@dataclass
class _PhaseDamping:
    """Each problem's Levenberg-Marquardt state: the attributes of :class:`LevenbergMarquardt`, as columns.

    The damping, its growth factor, Marquardt's memory of the curvature, and the step and damping vector of the current
    trial; the Gauss-Newton trials (whether the current trial is one, whether the next is, whether one was made from
    the current point, and its damping); the floor of the damping after a failed solve; and the first trial from the
    current point, with the evidence of the Gauss-Newton step there once asked for: whether it leaves ``x`` unmoved
    (``gn_checked``: 1, 0, or -1 for not asked) and its predicted decrease (``gn_pred``, NaN for not asked).
    """

    lam: torch.Tensor
    nu: torch.Tensor
    seen: torch.Tensor  # (B, n), on the solve side, as are d and damp; -inf until the first step
    d: torch.Tensor
    damp: torch.Tensor
    gn_trial: torch.Tensor
    try_gn: torch.Tensor
    gn_tried: torch.Tensor
    gn_lam: torch.Tensor
    floor_ratio: torch.Tensor
    pred_first: torch.Tensor  # inf without a first trial
    has_first: torch.Tensor
    first_x: torch.Tensor
    gn_checked: torch.Tensor
    gn_pred: torch.Tensor


class LevenbergMarquardtPhases(TrustRegionPhases):
    """Levenberg-Marquardt as vectorised phases (:class:`piazzi._batch_driver.PhaseProgram`), bounds included.

    The strategy of :class:`LevenbergMarquardt` in the loop of :class:`piazzi._trust_region_phases.TrustRegionPhases`:
    the damped step (one batched LU, and another where a bound blocks a coordinate of the step), Nielsen's damping
    updates (:func:`damping_after_accept`, :func:`damping_after_reject`), the damping raised after a failed solve and
    its floor, the convergence test of a short step (judged by the lightly ridged Gauss-Newton step unless the damping
    is light), and the evidence at a minimiser after a rejection, with the Gauss-Newton trial. Every rule is here: no
    problem is handed to its generator.

    ``settings`` are the keyword arguments of :func:`piazzi.gauss_newton` with their defaults.
    """

    # The options of piazzi.gauss_newton that the phases implement, with either method (each uses its own): any other
    # (inexact solves, a linear solver other than the dense one, ...) runs the generators.
    OPTIONS = frozenset(
        {
            "method",
            "max_iter",
            "max_step",
            "step_tol",
            "ftol",
            "gtol",
            "xtol",
            "tau",
            "max_rejections",
            "damping",
            "c1",
            "max_backtracks",
            "max_line_search_iter",
            "gn_ridge",
            "line_search",
            "gll_memory",
            "zh_eta",
        }
    )
    VERDICTS = REJECTION_VERDICTS

    def __init__(self, driver, x: torch.Tensor, *, solve_dtype, settings: dict[str, Any], bounds=None, **kwargs):
        super().__init__(
            driver,
            x,
            solve_dtype=solve_dtype,
            settings=settings,
            min_gain=0.0,
            projected=bounds is not None,
            bounds=bounds,
            **kwargs,
        )
        self.max_step = math.inf if settings["max_step"] is None else settings["max_step"]
        self.tau = settings["tau"]
        self.marquardt = settings["damping"] == "marquardt"
        self.check_ridge, _ = distance_ridge(settings["gn_ridge"])
        self.solve_info = torch.finfo(solve_dtype)
        self.ridge_cap = self.solve_info.max / 8.0
        batch, g, f64 = x.shape[0], self.point.g, torch.float64
        self.state = _PhaseDamping(
            lam=torch.zeros(batch, dtype=f64, device="cpu"),
            nu=torch.full((batch,), 2.0, dtype=f64, device="cpu"),
            seen=torch.full_like(g, -math.inf),
            d=torch.zeros_like(g),
            damp=torch.zeros_like(g),
            gn_trial=torch.zeros(batch, dtype=torch.bool, device="cpu"),
            try_gn=torch.zeros(batch, dtype=torch.bool, device="cpu"),
            gn_tried=torch.zeros(batch, dtype=torch.bool, device="cpu"),
            gn_lam=torch.zeros(batch, dtype=f64, device="cpu"),
            floor_ratio=torch.zeros(batch, dtype=f64, device="cpu"),
            pred_first=torch.full((batch,), math.inf, dtype=f64, device="cpu"),
            has_first=torch.zeros(batch, dtype=torch.bool, device="cpu"),
            first_x=x.clone(),
            gn_checked=torch.full((batch,), -1, dtype=torch.long, device="cpu"),
            gn_pred=torch.full((batch,), math.nan, dtype=f64, device="cpu"),
        )

    def _cap(self, rows, like):
        return self.max_step, None

    def _unit(self, H: torch.Tensor) -> torch.Tensor:
        """What each problem's ``lam`` multiplies (``curvature_unit``), for its curvature ``H``."""
        if self.marquardt:
            return torch.ones(len(H), dtype=torch.float64, device="cpu")
        return lane(H.diagonal(dim1=-2, dim2=-1).amax(-1))

    def _initial(self, rows):
        rows.put(self.state.lam, self.tau * self._unit(rows.take(self.point.H)))

    def _steps(self, rows, fresh):
        """The damped step of each problem, or its lightly damped Gauss-Newton step (``compute_step``)."""
        lm = self.state
        light = rows.take(lm.try_gn)
        rows.put(lm.gn_trial, light)
        rows.put(lm.try_gn, False)
        diag = rows.take(self.point.H).diagonal(dim1=-2, dim2=-1)
        lam = rows.take(lm.lam)
        if bool(light.any()):
            unit = 1.0 if self.marquardt else lane(diag.mean(-1))
            lam = torch.where(light, self.check_ridge * unit, lam)
            rows.where(light).put(lm.gn_tried, True)
            rows.where(light).put(lm.gn_lam, lam[light])
        damp = self._damping(rows, lam, diag, light)

        def solve(at, g, H):
            d, info = torch.linalg.solve_ex(H + torch.diag_embed(at.take(lm.damp)), -g)
            return capped_rows(d, *self._cap(at, d)), (info == 0).cpu()

        rows.put(lm.damp, damp)
        d, solved = self._pinned_solve(rows, solve)
        rows.put(lm.d, d)
        return solved, d, None

    def _damping(self, rows, lam: torch.Tensor, diag: torch.Tensor, light: torch.Tensor) -> torch.Tensor:
        """:meth:`DampedSolver.damping_vector`: ``lam * D``, with the current curvature for the ``light`` steps."""
        if not self.marquardt:
            return per_row(lam, diag).expand_as(diag)
        # MINPACK: the largest curvature seen so far.
        current = light.to(diag.device)[:, None]
        seen = rows.take(self.state.seen)
        remembered, D, top = marquardt_diagonal(diag, torch.where(current, -math.inf, seen))
        rows.put(self.state.seen, torch.where(current, seen, remembered))
        beyond = lam > self.solve_info.max
        if not bool(beyond.any()):
            return per_row(lam, diag) * D
        # The cap bounds lam * max(D): with a small D, casting lam alone to the solve dtype can overflow.
        scaled = torch.where(top == 0, D, (D / top) * per_row(lam * lane(top[:, 0]), diag))
        return torch.where(beyond.to(diag.device)[:, None], scaled, per_row(lam, diag) * D)

    def _raised(self, rows, *, solve_failed: bool = False) -> torch.Tensor:
        """Each problem's damping after a rejection (``raised_damping``)."""
        lm, H = self.state, rows.take(self.point.H)
        lam = rows.take(lm.lam)
        if self.marquardt:
            diag_max = lane(H.diagonal(dim1=-2, dim2=-1).amax(-1))
            cap = damping_cap(self.ridge_cap, diag_max, lane(rows.take(lm.seen).amax(-1)))
        else:
            cap = torch.full_like(lam, self.ridge_cap)
        increased = lam * rows.take(lm.nu)
        if solve_failed:
            increased = torch.maximum(increased, self.solve_info.eps * self._unit(H)).clamp(min=self.solve_info.tiny)
        return damping_after_reject(lam, increased, cap)

    def _invalid(self, rows, give_up):
        lm = self.state
        lam = self._raised(rows, solve_failed=True)
        ended = give_up | (lam == rows.take(lm.lam))
        unit = self._unit(rows.take(self.point.H)).clamp(min=self.solve_info.tiny)
        rows.put(lm.floor_ratio, torch.maximum(rows.take(lm.floor_ratio), lam / unit))
        rows.put(lm.lam, lam)
        rows.put(lm.nu, rows.take(lm.nu) * 2.0)
        return ended

    def _gauss_newton_step(self, rows) -> tuple[torch.Tensor, torch.Tensor]:
        """Each problem's lightly ridged Gauss-Newton step, and whether it is a descent step (``gauss_newton_step``)."""
        g, H = self._pinned(rows)
        d, solved = ridged_rows(g, H, self.check_ridge, marquardt=self.marquardt, cap=self._cap(rows, g))
        return d, solved & (self._dot(g, d) < 0)

    def _accepted(self, rows, reply):
        lm, t = self.state, self.trial
        lam, rho = rows.take(lm.lam), rows.take(t.rho)
        if self.box is not None:  # against the prediction for the unprojected step, with the system's loss
            rho = gain_ratio(rows.take(self.point.f_val) - rows.take(t.fn), rows.take(t.pred_path))
        ratio = rows.take(lm.floor_ratio)
        floor = torch.where(ratio > 0, ratio * self._unit(reply.H), 0.0)
        after = damping_after_accept(lam, rho, floor)
        # A good lightly damped step: back to its damping, from which the gain ratio takes it up again.
        after = torch.where(rows.take(lm.gn_trial), torch.maximum(floor, rows.take(lm.gn_lam)), after)
        for kept, value in ((lm.lam, after), (lm.nu, 2.0), (lm.gn_tried, False)):
            rows.put(kept, value)
        self._forget_first(rows)
        d = rows.take(lm.d)
        stops = self._short(rows, self._feasible(rows, d))
        if bool(stops.any()):  # a short step: the Gauss-Newton step from the same point estimates the distance
            at, d = rows.where(stops), d[stops.to(d.device)]
            diag = at.take(self.point.H).diagonal(dim1=-2, dim2=-1)
            lightly = (at.take(lm.damp) <= 1e-3 * diag.abs()).all(-1).cpu()
            converged = lightly & (self._dot(at.take(self.point.g), d) < 0)
            if not bool(lightly.all()):
                heavy = at.where(~lightly)
                d_gn, descends = self._gauss_newton_step(heavy)
                converged[~lightly] = descends & self._short(heavy, self._feasible(heavy, d_gn))
            stops = stops.masked_scatter(stops, converged)
        return stops, torch.zeros_like(stops)

    def _forget_first(self, rows) -> None:
        lm = self.state
        for kept, value in (
            (lm.has_first, False),
            (lm.pred_first, math.inf),
            (lm.gn_checked, -1),
            (lm.gn_pred, math.nan),
        ):
            rows.put(kept, value)

    def _rejected(self, rows):
        lm, t = self.state, self.trial
        first = rows.where(rows.take(self.rejected.rejections) == 0)
        self._forget_first(first)
        for kept, value in ((lm.has_first, True), (lm.pred_first, first.take(t.pred_first))):
            first.put(kept, value)
        first.put(lm.first_x, first.take(t.x_first))
        before, lam = rows.take(lm.lam), self._raised(rows)
        rows.put(lm.lam, lam)
        rows.put(lm.nu, rows.take(lm.nu) * 2.0)
        # A repeated point without a search cost no evaluation: it does not count while the damping can still grow.
        counts = ~(rows.take(t.repeated) & ~rows.take(t.searched) & (lam > before))
        fn, f_val = rows.take(t.fn), rows.take(self.point.f_val)
        finite, noise = torch.isfinite(fn), rounding_noise(f_val, self.loss_dtype)
        # The first trial left x unmoved, and so does the Gauss-Newton step.
        still = finite & rows.take(lm.has_first)
        still &= unmoved(self.manifold, rows.take(self.point.x), rows.take(lm.first_x), batch=True)
        ask = rows.where(still & (rows.take(lm.gn_checked) < 0))
        if len(ask):
            ask.put(lm.gn_checked, self._gauss_newton_unmoved(ask).long())
        codes = torch.where(still & (rows.take(lm.gn_checked) == 1), 1, 0)
        # The first trial predicted a decrease below the noise, and so does the Gauss-Newton step.
        noisy = (codes == 0) & self._below_noise(rows.take(lm.pred_first), fn, f_val)
        ask = rows.where(noisy & rows.take(lm.gn_pred).isnan())
        if len(ask):
            d_gn, descends = self._gauss_newton_step(ask)
            pred = self._predicted_decrease(*self._model(ask), self._feasible(ask, d_gn))
            ask.put(lm.gn_pred, torch.where(descends, pred, math.inf))
        codes = torch.where(noisy & self._below_noise(rows.take(lm.gn_pred), fn, f_val), 2, codes)
        # The lightly damped Gauss-Newton trial: as evidence, or as the next trial, once from a point.
        light = rows.take(lm.gn_trial)
        flat = light & rows.take(t.moved) & finite & ((fn - f_val).abs() <= noise)
        flat &= self._dot(rows.take(self.point.g), rows.take(t.s)) < 0
        codes = torch.where((codes == 0) & flat, 3, codes)
        flat = finite & (rows.take(t.pred).abs() <= noise) & (fn <= f_val + noise)
        rows.put(lm.try_gn, ~light & ~rows.take(lm.gn_tried) & flat)
        return counts, codes

    def _below_noise(self, pred: torch.Tensor, fn: torch.Tensor, f_val: torch.Tensor) -> torch.Tensor:
        # With bounds, the magnitudes: a projected step can be predicted to go up, which is no small decrease.
        return below_noise(pred if self.box is None else pred.abs(), fn, f_val, self.loss_dtype)

    def _gauss_newton_unmoved(self, rows) -> torch.Tensor:
        """Whether each problem's Gauss-Newton step leaves ``x`` unmoved (``DampedSolver.gauss_newton_unmoved``)."""
        d, descends = self._gauss_newton_step(rows)
        x = rows.take(self.point.x)
        if self.box is None:
            x_gn = self._retract(rows, x, d)
        else:
            dx = transfer(self._feasible(rows, d), x.device, x.dtype)
            x_gn = self.box.trial(rows, x, torch.ones(len(rows), dtype=torch.float64, device="cpu"), dx)[0]
        return descends & unmoved(self.manifold, x, x_gn, batch=True)
