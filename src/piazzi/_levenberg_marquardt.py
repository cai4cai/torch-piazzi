"""Levenberg-Marquardt: the damped step and Nielsen's damping update, a strategy of the trust-region loop.

:func:`piazzi.gauss_newton` (``method="lm"``) runs :class:`LevenbergMarquardt` in the loop of
:mod:`piazzi._trust_region` with the damped solves of :class:`piazzi._damped_solve.DampedSolver`. The damping updates
are functions of tensors with one entry per problem (:func:`damping_after_accept`,
:func:`damping_after_reject`), shared with the vectorised phases of batched runs, which hand a problem that meets a
rule they do not implement to its generator, resumed from a :class:`LevenbergMarquardtResume`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import torch

from ._damped_solve import DampedSolver, marquardt_diagonal
from ._local_quadratic_model import LocalQuadraticModel
from ._stopping import below_noise, cut_by_cap, over, rounding_noise, unmoved
from ._tensors import LINALG_ERROR, lane, num, per_row
from ._trust_region import Resume, Step, Trial, predicted_decrease
from ._trust_region_phases import TrustRegionPhases

__all__ = [
    "LevenbergMarquardt",
    "LevenbergMarquardtPhases",
    "LevenbergMarquardtResume",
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


@dataclass
class LevenbergMarquardtResume:
    """The state of a Levenberg-Marquardt run without bounds at the start of an iteration, from which it continues.

    What the vectorised phases of a batched run (:class:`LevenbergMarquardtPhases`) hand to the generator of a problem
    that meets a rule they leave to it: the run continues from there, as the uninterrupted generator would have.

    Attributes:
        loop (Resume): the state of the trust-region loop.
        lam (float): the damping. nu (float): its growth factor after a rejection.
        curvature_seen (Tensor, optional): with Marquardt damping, the largest ``diag(H)`` seen so far.
        pred_first (float): the predicted decrease of the first trial from the current point (``inf`` if unknown).
        first_x (Tensor, optional): that trial's point.
        step (Tensor, optional): the step of the next trial, already solved for (capped), in place of the solve.
        point (Tensor, optional): with ``step``, the trial point that it gives (flat): the point that was evaluated.
    """

    loop: Resume
    lam: float
    nu: float
    curvature_seen: torch.Tensor | None
    pred_first: float
    first_x: torch.Tensor | None
    step: torch.Tensor | None
    point: torch.Tensor | None


class LevenbergMarquardt:
    """The damped step and Nielsen's damping update, for :func:`piazzi._trust_region.trust_region`.

    ``solver`` gives the damped solves and the Gauss-Newton step that judges the distance; ``tau`` sets the initial
    damping (relative to ``max(diag H)`` for identity damping); ``bounded`` says that the loop projects the steps onto
    bounds; ``resume`` continues a run handed off by the vectorised phases.
    """

    def __init__(self, solver: DampedSolver, *, tau: float, bounded: bool, resume: LevenbergMarquardtResume | None):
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
        # A step solved before a hand-off, and its trial point, used in place of the solve.
        self.injected: tuple[torch.Tensor, torch.Tensor] | None = None
        if resume is not None:
            self.lam, self.nu = resume.lam, resume.nu
            if resume.step is not None:
                assert resume.point is not None  # given with the step
                self.injected = resume.step, resume.point
            self.pred_first, self.first_x = resume.pred_first, resume.first_x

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
            if self.injected is not None:
                # Solved with this damping before the hand-off: the trial point is the one evaluated then.
                (d, point), self.injected = self.injected, None
                self.d, self.damp = d, damp
                return Step(d, x=point, s=d)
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


@dataclass
class _PhaseDamping:
    """Each problem's Levenberg-Marquardt state.

    The damping, its growth factor, Marquardt's memory of the curvature, the damping vector of the current trial, and
    the first trial from the current point.
    """

    lam: torch.Tensor
    nu: torch.Tensor
    seen: torch.Tensor  # (B, n), on the solve side; -inf until the first step
    damp: torch.Tensor  # (B, n), on the solve side
    has_first: torch.Tensor
    pred_first: torch.Tensor
    first_x: torch.Tensor


class LevenbergMarquardtPhases(TrustRegionPhases):
    """Levenberg-Marquardt without bounds as vectorised phases (:class:`piazzi._batch_driver.PhaseProgram`).

    The strategy of :class:`LevenbergMarquardt` in the loop of :class:`piazzi._trust_region_phases.TrustRegionPhases`,
    for the common path: the damped step (one batched LU), Nielsen's damping updates (:func:`damping_after_accept`,
    :func:`damping_after_reject`) and the convergence test of a lightly damped short step. A problem whose iteration
    needs another rule is handed to its generator, resumed at the start of that iteration: a damping beyond the
    largest number of the solve dtype, a failed or non-finite solve (raising the damping and its floor), a step that
    does not move ``x`` or repeats the last rejected point, a short step that is not lightly damped, and the evidence
    at a minimiser after a rejection (the Gauss-Newton check, the noise-floor verdicts, the Gauss-Newton trial).

    ``settings`` are the keyword arguments of :func:`piazzi.gauss_newton` with their defaults.
    """

    # The options of piazzi.gauss_newton that the phases implement, with either method (each uses its own): any other
    # (bounds, a callback, inexact solves, a linear solver other than the dense one, ...) runs the generators.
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

    def __init__(self, driver, x: torch.Tensor, *, solve_device, solve_dtype, settings: dict[str, Any], **kwargs):
        super().__init__(
            driver, x, solve_device=solve_device, solve_dtype=solve_dtype, settings=settings, min_gain=0.0, **kwargs
        )
        self.max_step = math.inf if settings["max_step"] is None else settings["max_step"]
        self.tau = settings["tau"]
        self.marquardt = settings["damping"] == "marquardt"
        self.solve_max = torch.finfo(solve_dtype).max
        self.ridge_cap = self.solve_max / 8.0
        batch, g = x.shape[0], self.point.g
        self.state = _PhaseDamping(
            lam=torch.zeros(batch, dtype=torch.float64),
            nu=torch.full((batch,), 2.0, dtype=torch.float64),
            seen=torch.full_like(g, -math.inf),
            damp=torch.zeros_like(g),
            has_first=torch.zeros(batch, dtype=torch.bool),
            pred_first=torch.full((batch,), math.inf, dtype=torch.float64),
            first_x=x.clone(),
        )

    def _initial(self, rows):
        # tau times what lam multiplies: max(diag H) for identity damping, 1 for Marquardt's.
        unit = 1.0 if self.marquardt else lane(rows.take(self.point.H).diagonal(dim1=-2, dim2=-1).amax(-1))
        rows.put(self.state.lam, self.tau * unit)

    def _steps(self, rows, fresh):
        """The damped step of each problem (``compute_step``), with the damping capped by ``max_step``."""
        lm = self.state
        # A damping beyond the solve dtype, which the generator rescales (lam * max(D) stays finite) and a cast here
        # would turn into inf: its rule.
        self._hand_off(rows.where(rows.take(lm.lam) > self.solve_max), step_known=False)
        rows = rows.where(rows.take(lm.lam) <= self.solve_max)
        g, H = rows.take(self.point.g), rows.take(self.point.H)
        lam = per_row(rows.take(lm.lam), g)
        if self.marquardt:  # MINPACK: the largest curvature seen so far
            seen, diag, _ = marquardt_diagonal(H.diagonal(dim1=-2, dim2=-1), rows.take(lm.seen))
            rows.put(lm.seen, seen)
            damp = lam * diag
        else:
            damp = lam.expand_as(g)
        d, info = torch.linalg.solve_ex(H + torch.diag_embed(damp), -g)
        d, d_max = self._capped(d, self.max_step)
        solved = (info == 0).cpu() & torch.isfinite(d_max)
        rows.put(lm.damp, damp)
        self._hand_off(rows.where(~solved), step_known=False)  # the generator raises the damping and its floor
        return rows.where(solved), d[solved.to(d.device)]

    def _accepted(self, rows):
        lm = self.state
        lightly = (rows.take(lm.damp) <= 1e-3 * rows.take(self.point.H).diagonal(dim1=-2, dim2=-1).abs()).all(-1).cpu()
        x_new = rows.take(self.trial_x)
        short = self._step_small(rows.take(self.point.x), rows.take(self.trial.step_max), x_new)
        short &= ~cut_by_cap(rows.take(self.trial.step_max), self.max_step)
        gn_check = short & ~lightly  # the Gauss-Newton step must judge the distance: the generator's rule
        self._hand_off(rows.where(gn_check), step_known=True)
        stay = ~gn_check
        rows, short = rows.where(stay), short[stay]
        # A lightly damped descent step that is short ends the run.
        stops = short & ((rows.take(self.point.g) * rows.take(self.trial.d)).sum(-1) < 0).cpu()
        lam_rows = rows.take(lm.lam)
        lam = damping_after_accept(lam_rows, rows.take(self.trial.rho), torch.zeros_like(lam_rows))  # no floor here
        rows.put(lm.lam, lam)
        rows.put(lm.nu, 2.0)
        rows.put(lm.has_first, False)
        return stay, stops, torch.zeros_like(stops)

    def _rejected(self, rows, fn):
        lm = self.state
        first = rows.take(self.rejected.rejections) == 0
        pred_first = torch.where(first, rows.take(self.trial.pred), rows.take(lm.pred_first))
        first_x = torch.where(first[:, None], rows.take(self.trial_x), rows.take(lm.first_x))
        has_first = first | rows.take(lm.has_first)
        f_val, finite = rows.take(self.point.f_val), torch.isfinite(fn)
        noise = rounding_noise(f_val, self.loss_dtype)
        # The evidence at a minimiser, which the generator weighs with solves of its own.
        evidence = has_first & finite & unmoved(self.manifold, rows.take(self.point.x), first_x, batch=True)
        evidence |= below_noise(pred_first, fn, f_val, self.loss_dtype)
        # The Gauss-Newton trial.
        evidence |= finite & (rows.take(self.trial.pred).abs() <= noise) & (fn <= f_val + noise)
        self._hand_off(rows.where(evidence), step_known=True)
        stay = ~evidence
        rows = rows.where(stay)
        if not len(rows):
            return stay
        rows.put(lm.has_first, has_first[stay])
        rows.put(lm.pred_first, pred_first[stay])
        rows.put(lm.first_x, first_x[stay])
        if self.marquardt:
            diag_max = lane(rows.take(self.point.H).diagonal(dim1=-2, dim2=-1).amax(-1))
            cap = damping_cap(self.ridge_cap, diag_max, lane(rows.take(lm.seen).amax(-1)))
        else:
            cap = torch.full((len(rows),), self.ridge_cap / 1.0, dtype=torch.float64)
        lam = rows.take(lm.lam)
        rows.put(lm.lam, damping_after_reject(lam, lam * rows.take(lm.nu), cap))
        lm.nu[rows.idx] *= 2.0
        return stay

    def _resume_state(self, i: int, step_known: bool) -> LevenbergMarquardtResume:
        lm, has_first = self.state, bool(self.state.has_first[i])
        return LevenbergMarquardtResume(
            self._loop_resume(i),
            lam=float(lm.lam[i]),
            nu=float(lm.nu[i]),
            curvature_seen=lm.seen[i].clone() if self.marquardt else None,
            pred_first=float(lm.pred_first[i]) if has_first else math.inf,
            first_x=lm.first_x[i].clone() if has_first else None,
            step=self.trial.d[i].clone() if step_known else None,
            point=self.trial_x[i].clone() if step_known else None,
        )
