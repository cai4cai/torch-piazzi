"""The trust-region loop of :mod:`piazzi._trust_region` as vectorised phases, around a strategy's own phases.

A batched run of a trust-region method (Levenberg-Marquardt, dog-leg) advances the problems that are at the same stage
together, on tensors with one row per problem (a :class:`piazzi._batch_driver.PhaseProgram`). :class:`TrustRegionPhases`
holds what :func:`piazzi._trust_region.trust_region` does for every strategy: the evaluations (first trials of the full
system or of the value only, and the system at an accepted value-only trial), the acceptance test, the stops on a
non-finite start or model, a zero gradient, ``gtol``, ``ftol``, ``max_iter`` and ``max_rejections``, the counts, the
lowest loss evaluated, and the hand-off of a problem to its generator. A subclass gives the strategy's phases: its
initial state, its steps, and what an accepted or rejected trial does to its radius or damping, with the rules of the
strategy written once as functions of tensors. A problem whose iteration needs a rule that the phases do
not implement is handed to its generator, resumed at the start of that iteration, with the replies of that iteration's
evaluations kept to answer its requests for them again.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import torch

from ._local_quadratic_model import LocalQuadraticModel
from ._requests import SYSTEM, VALUE
from ._stopping import accept_trial, function_change_small, gain_ratio, rounding_noise, trial_small
from ._system_phases import CONFIRM, STEP, TRIAL, SystemPhases
from ._tensors import lane, max_lane
from ._trust_region import Resume

__all__ = ["TrustRegionPhases"]


@dataclass
class _PhaseRejected:
    """Each problem's rejections in a row and the last rejected trial: its point, step and loss."""

    rejections: torch.Tensor
    has_rejected: torch.Tensor
    x: torch.Tensor
    d: torch.Tensor
    f: torch.Tensor  # in float64
    by_system: torch.Tensor  # whether that loss came from the system (else from value_fun)


@dataclass
class _PhaseTrial:
    """Each problem's current trial (its point is the base's).

    Its step, the decrease predicted and the size of its step, and what its acceptance test saw: the gain ratio, the
    loss, and whether the step was small with no measurable rise.
    """

    d: torch.Tensor
    pred: torch.Tensor
    step_max: torch.Tensor
    rho: torch.Tensor
    fn_tested: torch.Tensor
    small: torch.Tensor


@dataclass
class _PhaseKept:
    """The replies of each problem's current iteration, which a handed-off problem's generator asks for again.

    Its trial's, and the system's at an accepted value-only trial; losses in float64.
    """

    trial_loss: torch.Tensor
    trial_g: torch.Tensor
    trial_H: torch.Tensor
    confirm_loss: torch.Tensor
    confirm_g: torch.Tensor
    confirm_H: torch.Tensor


class TrustRegionPhases(SystemPhases):
    """The loop of :func:`piazzi._trust_region.trust_region` without bounds as vectorised phases.

    A subclass implements the strategy (see the methods under "The strategy"). ``settings`` are the keyword arguments of
    the solver with their defaults; ``min_gain`` is the smallest gain ratio of an accepted trial.
    """

    # The strategy's state, among the attributes of its state object, that a hand-off reads as it was at the start of
    # the iteration (the rest is still that of the start when the problem is handed off).
    AT_START: tuple[str, ...] = ()

    def __init__(self, driver, x: torch.Tensor, *, min_gain: float, **kwargs):
        super().__init__(driver, x, **kwargs)
        self.min_gain = min_gain
        batch, f64, g, H = x.shape[0], torch.float64, self.point.g, self.point.H
        self.rejected = _PhaseRejected(
            rejections=torch.zeros(batch, dtype=torch.long),
            has_rejected=torch.zeros(batch, dtype=torch.bool),
            x=x.clone(),
            d=torch.zeros_like(g),
            f=torch.zeros(batch, dtype=f64),
            by_system=torch.zeros(batch, dtype=torch.bool),
        )
        self.trial = _PhaseTrial(
            d=torch.zeros_like(g),
            pred=torch.zeros(batch, dtype=f64),
            step_max=torch.zeros(batch, dtype=f64),
            rho=torch.zeros(batch, dtype=f64),
            fn_tested=torch.zeros(batch, dtype=f64),
            small=torch.zeros(batch, dtype=torch.bool),
        )
        self.kept = _PhaseKept(
            trial_loss=torch.zeros(batch, dtype=f64),
            trial_g=torch.zeros_like(g),
            trial_H=torch.zeros_like(H),
            confirm_loss=torch.zeros(batch, dtype=f64),
            confirm_g=torch.zeros_like(g),
            confirm_H=torch.zeros_like(H),
        )
        self.state: Any = None  # the strategy's, set by the subclass

    def receive(self, rows, reply):
        stage = self._arrived(rows, reply)
        trial = stage == TRIAL
        if bool(trial.any()):
            t, tr = rows.where(trial), reply.where(trial)
            self._keep(t, tr, "trial")
            self._judge(t, tr)
        confirm = stage == CONFIRM
        if bool(confirm.any()):
            c, cr = rows.where(confirm), reply.where(confirm)
            self._keep(c, cr, "confirm")
            fn = lane(cr.loss)
            ok = torch.isfinite(fn)
            self._accept(c.where(ok), c.take(self.trial.fn_tested)[ok], fn[ok], cr.where(ok))
            if not bool(ok.all()):  # the system has no value there: a non-finite trial from here on
                bad = c.where(~ok)
                rho = gain_ratio(bad.take(self.point.f_val) - fn[~ok], bad.take(self.trial.pred))
                bad.put(self.trial.rho, rho)
                bad.put(self.trial.fn_tested, fn[~ok])
                bad.put(self.trial.small, False)
                self._judged(bad, torch.zeros(len(bad), dtype=torch.bool))
                self._reject(bad, fn[~ok], cr.where(~ok))

    # The strategy, which a subclass implements.

    def _initial(self, rows) -> None:
        """Set the initial radius or damping of each problem of ``rows`` from its model at ``x0`` (``start``)."""
        raise NotImplementedError

    def _steps(self, rows, fresh) -> tuple[Any, torch.Tensor]:
        """Each problem's step (``linearise`` for the problems in ``fresh``, at a new point, then ``compute_step``).

        Returns the problems that have a step (the others are handed off) and their steps, on the solve side.
        """
        raise NotImplementedError

    def _first_full(self, rows) -> torch.Tensor:
        """Whether each problem's first trial from its current point evaluates the full system."""
        return torch.ones(len(rows), dtype=torch.bool)

    def _judged(self, rows, accepted: torch.Tensor) -> None:
        """Note the outcome of each problem's trial, before it is accepted or rejected."""

    def _accepted(self, rows) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Update each problem's radius or damping after its accepted trial (``step_accepted``), or hand it off.

        Returns which problems stay in the phases, and among them, those whose step ends the run (``step below
        step_tol``) and those whose evidence ends it (``predicted decrease below rounding noise``, after ``ftol``).
        """
        raise NotImplementedError

    def _rejected(self, rows, fn: torch.Tensor) -> torch.Tensor:
        """Update each problem's radius or damping after its rejected trial (``step_rejected``), or hand it off.

        Returns which problems stay in the phases.
        """
        raise NotImplementedError

    def _resume_state(self, i: int, step_known: bool) -> Any:
        """Problem ``i``'s state at the start of its current iteration, as its generator resumes from it."""
        raise NotImplementedError

    # The loop's phases.

    def _step(self, rows):
        """Check the new models, then compute each problem's step and make its trial point."""
        rows, fresh = self._check_new_models(self._continuing(rows))
        # The counts, the lowest loss and the strategy's state at the start of the iteration, for a hand-off in it.
        start = self.record.at_start
        for name in ("n_system", "n_fun", "best_val", "best_loss", "best_by_system", "best_x"):
            start.setdefault(name, getattr(self.record, name).clone())[rows.idx] = rows.take(getattr(self.record, name))
        for name in self.AT_START:
            start.setdefault(name, getattr(self.state, name).clone())[rows.idx] = rows.take(getattr(self.state, name))
        if not len(rows):
            return
        rows, d = self._steps(rows, fresh)
        if not len(rows):
            return
        rows.put(self.trial.d, d)
        rows.put(self.trial.pred, self._predicted_decrease(rows.take(self.point.g), rows.take(self.point.H), d))
        rows.put(self.trial.step_max, max_lane(d))
        x, x_new = rows.take(self.point.x), self._retract(rows.take(self.point.x), d.to("cpu"))
        rows.put(self.trial_x, x_new)
        moved = (x_new != x).any(-1)
        rejected = self.rejected
        repeated = moved & rows.take(rejected.has_rejected) & (x_new == rows.take(rejected.x)).all(-1)
        self._hand_off(rows.where(~moved | repeated), step_known=True)
        rows = rows.where(moved & ~repeated)
        first = rows.take(rejected.rejections) == 0
        rows.put(self.trial_system, (first & self._first_full(rows)) | (not self.has_value_fun))
        rows.put(self.stage, TRIAL)

    def _judge(self, rows, reply):
        """The acceptance test of each trial, on its loss (``trust_region``'s)."""
        fn, f_val, pred = lane(reply.loss), rows.take(self.point.f_val), rows.take(self.trial.pred)
        noise = rounding_noise(f_val, self.loss_dtype)
        rho = gain_ratio(f_val - fn, pred)
        small = trial_small(rows.take(self.trial.step_max), fn, f_val, noise, self.step_tol)
        ok = accept_trial(torch.ones_like(small), fn, f_val, pred, rho, small, self.min_gain)
        rows.put(self.trial.rho, rho)
        rows.put(self.trial.fn_tested, fn)
        rows.put(self.trial.small, small)
        self._judged(rows, ok)
        system_trial = rows.take(self.trial_system)
        if reply.g is not None:
            take = ok & system_trial
            self._accept(rows.where(take), fn[take], fn[take], reply.where(take))
        rows.where(ok & ~system_trial).put(self.stage, CONFIRM)  # an accepted value-only trial: its system next
        self._reject(rows.where(~ok), fn[~ok], reply.where(~ok))

    def _accept(self, rows, fn, f_next, reply):
        """Move each problem to its accepted trial.

        ``fn`` is the loss that the acceptance saw, ``f_next`` the system's.
        """
        if not len(rows):
            return
        stay, stops, verdicts = self._accepted(rows)
        rows, fn, f_next, reply = rows.where(stay), fn[stay], f_next[stay], reply.where(stay)
        if not len(rows):
            return
        ftol_hit = function_change_small(self.ftol, rows.take(self.point.f_val), fn)
        it = self._move(rows, f_next, reply)
        rows.put(self.rejected.rejections, 0)
        rows.put(self.rejected.has_rejected, False)
        self.driver.finish(rows.where(stops), True, "step below step_tol", it[stops])
        ftol_hit &= ~stops
        self.driver.finish(rows.where(ftol_hit), True, "function change below ftol", it[ftol_hit])
        verdicts &= ~stops & ~ftol_hit
        self.driver.finish(rows.where(verdicts), True, "predicted decrease below rounding noise", it[verdicts])
        rows.put(self.stage, STEP)

    def _reject(self, rows, fn, reply):
        """Update the strategy after each rejected trial, or hand it off on evidence at a minimiser."""
        if not len(rows):
            return
        stay = self._rejected(rows, fn)
        rows, reply = rows.where(stay), reply.where(stay)
        if not len(rows):
            return
        rejected = self.rejected
        rows.put(rejected.x, rows.take(self.trial_x))
        rows.put(rejected.f, lane(reply.loss))
        rows.put(rejected.by_system, reply.kind == SYSTEM)
        rows.put(rejected.d, rows.take(self.trial.d))
        rows.put(rejected.has_rejected, True)
        rejected.rejections[rows.idx] += 1
        self.point.it[rows.idx] += 1
        out = rows.where(rows.take(rejected.rejections) >= self.max_rejections)
        self.driver.finish(out, False, "too many rejected steps in a row", out.take(self.point.it))
        rows.put(self.stage, STEP)

    # The hand-off to the generators.

    def _hand_off(self, rows, *, step_known: bool) -> None:
        """Hand each problem of ``rows`` to its generator, resumed at the start of its current iteration.

        ``step_known`` says that the problem's trial step of this iteration is computed (Levenberg-Marquardt hands it
        on, in place of its solve); the
        evaluations of that iteration answer the generator's requests for them again.
        """
        for i in rows.tolist():
            state = self._resume_state(i, step_known)
            point, kept = self.trial_x[i].clone(), []
            if self.stage[i] in (TRIAL, CONFIRM):
                if bool(self.trial_system[i]):
                    loss = self._loss(self.kept.trial_loss, i, True)
                    kept.append((SYSTEM, point, (loss, self.kept.trial_g[i].clone(), self.kept.trial_H[i].clone())))
                else:
                    kept.append((VALUE, point, self._loss(self.kept.trial_loss, i, False)))
                if self.stage[i] == CONFIRM:
                    loss = self._loss(self.kept.confirm_loss, i, True)
                    confirm = (loss, self.kept.confirm_g[i].clone(), self.kept.confirm_H[i].clone())
                    kept.append((SYSTEM, point, confirm))
            self.driver.hand_off(i, state, kept)

    def _loop_resume(self, i: int, full_first: bool = True) -> Resume:
        """The state of problem ``i``'s trust-region loop at the start of its current iteration."""
        rejected = self.rejected
        last = self._loss(rejected.f, i, bool(rejected.by_system[i]))
        start = self.record.at_start
        model = LocalQuadraticModel(self.point.f[i].clone(), self.point.g[i].clone(), self.point.H[i].clone())
        best = math.isfinite(start["best_val"][i])
        return Resume(
            self.point.x[i].clone(),
            self.point.f[i].clone(),
            None,
            model,
            int(self.point.it[i]),
            int(rejected.rejections[i]),
            (rejected.x[i].clone(), last, rejected.d[i].clone()) if bool(rejected.has_rejected[i]) else None,
            full_first,
            int(start["n_system"][i]),
            int(start["n_fun"][i]),
            (start["best_x"][i].clone(), self._loss(start["best_loss"], i, bool(start["best_by_system"][i])))
            if best
            else None,
        )

    # Helpers.

    def _loss(self, losses: torch.Tensor, i: int, by_system: bool) -> torch.Tensor:
        """Problem ``i``'s loss in ``losses`` (kept in float64), in the dtype of the function that gave it."""
        return losses[i].to(self.loss_dtype if by_system else self.value_dtype)

    def _keep(self, rows, reply, which: str) -> None:
        """Keep the replies of this iteration's evaluations, for a hand-off later in it."""
        rows.put(getattr(self.kept, f"{which}_loss"), lane(reply.loss))
        if reply.g is not None:
            rows.put(getattr(self.kept, f"{which}_g"), reply.g)
            rows.put(getattr(self.kept, f"{which}_H"), reply.H)
