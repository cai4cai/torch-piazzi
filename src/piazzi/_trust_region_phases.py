"""The trust-region loop of :mod:`piazzi._trust_region` as vectorised phases, around a strategy's own phases.

A batched run of a trust-region method (Levenberg-Marquardt, dog-leg) advances the problems that are at the same stage
together, on tensors with one row per problem (a :class:`piazzi._batch_driver.PhaseProgram`). :class:`TrustRegionPhases`
holds what :func:`piazzi._trust_region.trust_region` does for every strategy: the evaluations (first trials of the full
system or of the value only, and the system at an accepted value-only trial), the trials that need none (a step that
does not move ``x``, or the last rejected point again), the projected line search with bounds, the acceptance test, the
stops on a non-finite start or model, a zero gradient, ``gtol``, ``ftol``, ``max_iter``, ``max_rejections`` and the
callback, the counts and the lowest loss evaluated. A subclass gives the strategy's phases: its initial state, its
steps, and what an accepted or rejected trial does to its radius or damping, with the rules of the strategy written once
as functions of tensors. Every rule of the loop is here: no problem is handed to its generator.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, ClassVar

import torch

from ._line_search import ceres_steps, ceres_sufficient
from ._stopping import accept_trial, function_change_small, gain_ratio, rounding_noise, trial_small
from ._system_phases import CONFIRM, STEP, TRIAL, SystemPhases
from ._tensors import lane, max_lane, transfer

__all__ = ["TrustRegionPhases"]


@dataclass
class _PhaseRejected:
    """Each problem's rejections in a row and the last rejected trial: its point (before the line search), step, loss.

    The loss is in float64, which holds the system's and ``value_fun``'s.
    """

    rejections: torch.Tensor
    has_rejected: torch.Tensor
    x: torch.Tensor
    d: torch.Tensor
    f: torch.Tensor


@dataclass
class _PhaseTrial:
    """Each problem's current trial (its point is the base's ``trial_x``): the fields of a single run's ``Trial``.

    ``d`` is the strategy's step and ``s`` the one taken, which a bound can cut (``clipped``); ``pred`` and
    ``pred_path`` the decreases predicted for them, and ``rho`` and ``rho_path`` the gain ratios. With bounds, the line
    search runs along ``d`` (``dx`` on the side of ``x``, of slope ``slope``, meeting its first bound at ``to_bound``,
    on ``faces``): ``a`` is the step of the current trial and ``searches`` the trials after the first. ``x_first``,
    ``pred_first`` and ``f_first`` are the first trial's; ``fn`` is the loss of the trial and ``fn_tested`` the one that
    the acceptance test saw.
    """

    d: torch.Tensor
    s: torch.Tensor
    dx: torch.Tensor
    pred: torch.Tensor
    pred_path: torch.Tensor
    slope: torch.Tensor
    to_bound: torch.Tensor
    faces: torch.Tensor
    a: torch.Tensor
    searches: torch.Tensor
    searched: torch.Tensor
    clipped: torch.Tensor
    moved: torch.Tensor
    repeated: torch.Tensor
    x_first: torch.Tensor
    pred_first: torch.Tensor
    f_first: torch.Tensor
    step_max: torch.Tensor
    rho: torch.Tensor
    rho_path: torch.Tensor
    fn: torch.Tensor
    fn_tested: torch.Tensor
    small: torch.Tensor


class TrustRegionPhases(SystemPhases):
    """The loop of :func:`piazzi._trust_region.trust_region` as vectorised phases.

    A subclass implements the strategy (see the methods under "The strategy"). ``settings`` are the keyword arguments of
    the solver with their defaults; ``min_gain`` is the smallest gain ratio of an accepted trial; ``projected`` says
    that the loop projects the steps onto the bounds and searches along them (else the strategy builds its trials).
    """

    # The verdicts of a strategy's _rejected, by code (0: none). Each ends the run as converged.
    VERDICTS: ClassVar[dict[int, str]] = {}

    def __init__(
        self, driver, x: torch.Tensor, *, min_gain: float, projected: bool, settings: dict[str, Any], **kwargs
    ):
        super().__init__(driver, x, settings=settings, **kwargs)
        self.min_gain, self.projected = min_gain, projected
        self.max_searches = settings["max_line_search_iter"]
        batch, g = x.shape[0], self.point.g

        def numbers() -> torch.Tensor:
            return torch.zeros(batch, dtype=torch.float64, device="cpu")

        def flags() -> torch.Tensor:
            return torch.zeros(batch, dtype=torch.bool, device="cpu")

        self.rejected = _PhaseRejected(
            rejections=torch.zeros(batch, dtype=torch.long, device="cpu"),
            has_rejected=flags(),
            x=x.clone(),
            d=torch.zeros_like(g),
            f=numbers(),
        )
        self.trial = _PhaseTrial(
            d=torch.zeros_like(g),
            s=torch.zeros_like(g),
            dx=torch.zeros(batch, self.n, dtype=x.dtype, device="cpu"),
            pred=numbers(),
            pred_path=numbers(),
            slope=numbers(),
            to_bound=numbers(),
            faces=torch.zeros(batch, self.n, dtype=torch.bool, device="cpu"),
            a=numbers(),
            searches=torch.zeros(batch, dtype=torch.long, device="cpu"),
            searched=flags(),
            clipped=flags(),
            moved=flags(),
            repeated=flags(),
            x_first=x.clone(),
            pred_first=numbers(),
            f_first=numbers(),
            step_max=numbers(),
            rho=numbers(),
            rho_path=numbers(),
            fn=numbers(),
            fn_tested=numbers(),
            small=flags(),
        )
        self.state: Any = None  # the strategy's, set by the subclass

    def receive(self, rows, reply):
        stage = self._arrived(rows, reply)
        trial, confirm = stage == TRIAL, stage == CONFIRM
        if bool(trial.any()):
            self._evaluated(rows.where(trial), lane(reply.loss)[trial], reply.where(trial))
        if bool(confirm.any()):
            self._confirm(rows.where(confirm), reply.where(confirm))

    # The strategy, which a subclass implements.

    def _initial(self, rows) -> None:
        """Set the initial radius or damping of each problem of ``rows`` from its model at ``x0`` (``start``)."""
        raise NotImplementedError

    def _steps(self, rows, fresh) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """Each problem's step (``linearise`` for the problems in ``fresh``, at a new point, then ``compute_step``).

        Returns which problems have a step (the solve of the others failed), the steps on the solve side, and the trial
        points where the strategy builds them, else ``None``.
        """
        raise NotImplementedError

    def _invalid(self, rows, give_up: torch.Tensor) -> torch.Tensor:
        """After a failed solve, raise the damping (``step_invalid``); returns the problems whose run it ends."""
        raise AssertionError("this strategy always has a step")  # pragma: no cover

    def _first_full(self, rows) -> torch.Tensor:
        """Whether each problem's first trial from its current point evaluates the full system."""
        return torch.ones(len(rows), dtype=torch.bool, device="cpu")

    def _bet(self, rows, accepted: torch.Tensor) -> None:
        """Note the outcome of each problem's first trial from a point (``accepted`` at ``a = 1``, or not)."""

    def _accepted(self, rows, reply) -> tuple[torch.Tensor, torch.Tensor]:
        """Update each problem's radius or damping after its accepted trial, whose system gave ``reply``.

        ``step_accepted``, before the problem moves. Returns which steps end the run (``step below step_tol``), and
        whose evidence ends it (``predicted decrease below rounding noise``, after ``ftol``).
        """
        raise NotImplementedError

    def _rejected(self, rows) -> tuple[torch.Tensor, torch.Tensor]:
        """Update each problem's radius or damping after its rejected trial (``step_rejected``).

        Returns which rejections count towards ``max_rejections``, and the codes of the verdicts at the current points
        (:attr:`VERDICTS`).
        """
        raise NotImplementedError

    # The loop's phases.

    def _step(self, rows):
        """Check the new models, then compute each problem's step and make its trial point.

        A failed solve, and a trial whose loss is known already, are judged at once, and the problem takes its next
        step.
        """
        while len(rows):
            rows, fresh = self._check_new_models(self._continuing(rows))
            if not len(rows):
                return
            solved, d, built = self._steps(rows, fresh)
            if not bool(solved.all()):
                self._failed(rows.where(~solved))
            on = solved.to(d.device)
            self._try(rows.where(solved), d[on], None if built is None else built[solved])
            rows = rows.where((self.stage[rows.idx] == STEP) & ~self.driver.done[rows.idx])

    def _failed(self, rows):
        """A solve that failed counts as a rejection, after which the strategy raises its damping."""
        self.point.it[rows.idx] += 1
        self.rejected.rejections[rows.idx] += 1
        it = rows.take(self.point.it)
        self._stop(rows, self._notify(rows, False, it), it)
        rows = rows.where(~self.driver.done[rows.idx])
        it = rows.take(self.point.it)
        give_up = (rows.take(self.rejected.rejections) >= self.max_rejections) | (it == self.max_iter)
        ended = self._invalid(rows, give_up)
        self.driver.finish(rows.where(ended), False, "damped linear solve failed", it[ended])

    def _try(self, rows, d: torch.Tensor, built: torch.Tensor | None):
        """Make each problem's trial from its step ``d``: to evaluate, or with a known loss, which is judged at once."""
        if not len(rows):
            return
        t, rejected, x, g, H = self.trial, self.rejected, rows.take(self.point.x), *self._model(rows)
        s, slope, clipped = (
            d,
            torch.zeros(len(rows), dtype=torch.float64, device="cpu"),
            torch.zeros(len(rows), dtype=torch.bool, device="cpu"),
        )
        if built is not None:
            x_new = built
        elif self.projected:
            assert self.box is not None  # the loop projects onto bounds
            slope, dx = self._dot(g, d), transfer(d, x.device, x.dtype)
            to_bound, faces = self.box.first_bound(rows, d)
            x_new, s, clipped = self.box.trial(rows, x, torch.ones_like(slope), dx)
            for kept, value in ((t.dx, dx), (t.to_bound, to_bound), (t.faces, faces)):
                rows.put(kept, value)
        else:
            x_new = self._retract(rows, x, d)
        pred = self._predicted_decrease(g, H, s)
        moved = (x_new != x).any(-1)
        repeated = moved & rows.take(rejected.has_rejected) & (x_new == rows.take(rejected.x)).all(-1)
        identical = repeated & (d == rows.take(rejected.d)).all(-1).cpu()
        searched = moved & ~identical & (slope < 0) & (self.projected and self.max_searches > 0)
        first = rows.take(rejected.rejections) == 0
        for kept, value in (
            (self.trial_x, x_new),
            (self.trial_system, (first & self._first_full(rows)) | (not self.has_value_fun)),
            (t.d, d),
            (t.s, s),
            (t.pred, pred),
            (t.pred_path, self._predicted_decrease(g, H, d) if self.projected else pred),
            (t.slope, slope),
            (t.a, 1.0),
            (t.searches, 0),
            (t.searched, searched),
            (t.clipped, clipped),
            (t.moved, moved),
            (t.repeated, repeated),
            (t.x_first, x_new),
            (t.pred_first, pred),
        ):
            rows.put(kept, value)
        known = ~moved | repeated
        rows.where(~known).put(self.stage, TRIAL)
        if bool(known.any()):
            at = rows.where(known)
            self._evaluated(at, torch.where(at.take(t.moved), at.take(rejected.f), at.take(self.point.f_val)), None)

    def _evaluated(self, rows, fn: torch.Tensor, reply):
        """Take the loss ``fn`` of each current trial: the line search goes on from it, or the trial is judged.

        ``reply`` is its evaluation's (``None`` for a loss that was known).
        """
        t = self.trial
        rows.put(t.fn, fn)
        first = rows.take(t.searches) == 0
        rows.where(first).put(t.f_first, fn[first])
        if self.projected:
            going = self._search(rows, fn)
            if bool(going.any()):
                rows, reply = rows.where(~going), None if reply is None else reply.where(~going)
        self._judge(rows, reply)

    def _search(self, rows, fn: torch.Tensor) -> torch.Tensor:
        """Ceres's projected Armijo search (:func:`piazzi._line_search.projected_search`), one trial further.

        Returns which problems have a new trial to evaluate; the search of the others has ended at their current one.
        """
        t, box = self.trial, self.box
        assert box is not None  # the loop projects onto bounds
        going = rows.take(t.searched) & (rows.take(t.searches) < self.max_searches - 1) & ~self._sufficient(rows, fn)
        if not bool(going.any()):
            return going
        rows, fn = rows.keep(going, fn)
        a, to_bound = rows.take(t.a), rows.take(t.to_bound)
        x, f_val = rows.take(self.point.x), rows.take(self.point.f_val)
        cut = (to_bound > 0) & (to_bound < a)
        a = torch.where(cut, to_bound, ceres_steps(a, f_val, rows.take(t.slope), fn))
        faces = rows.take(t.faces) & (a == to_bound)[:, None]
        x_a, s, clipped = box.trial(rows, x, a, rows.take(t.dx), faces)
        pred = self._predicted_decrease(*self._model(rows), s)
        # No evaluation where the model puts the change within the rounding noise, or rounding does not tell the point
        # apart from the last one or from x.
        tells = (x_a != rows.take(self.trial_x)).any(-1) & (x_a != x).any(-1)
        new = ~(pred.abs() <= rounding_noise(f_val, self.loss_dtype)) & tells
        at = rows.where(new)
        for kept, value in (
            (self.trial_x, x_a[new]),
            (self.trial_system, not self.has_value_fun),
            (t.s, s[new.to(s.device)]),
            (t.pred, pred[new]),
            (t.clipped, clipped[new]),
            (t.a, a[new]),
            (t.searches, at.take(t.searches) + 1),
            (self.stage, TRIAL),
        ):
            at.put(kept, value)
        return going.masked_scatter(going, new)

    def _sufficient(self, rows, fn: torch.Tensor) -> torch.Tensor:
        """Ceres's Armijo test of each current trial along its path."""
        t = self.trial
        return torch.isfinite(fn) & ceres_sufficient(
            fn, rows.take(self.point.f_val), rows.take(t.a), rows.take(t.slope)
        )

    def _judge(self, rows, reply):
        """The acceptance test of each trial, on its loss (``trust_region``'s)."""
        if not len(rows):
            return
        t, x_new = self.trial, rows.take(self.trial_x)
        fn, f_val, pred = rows.take(t.fn), rows.take(self.point.f_val), rows.take(t.pred)
        step_max = max_lane(rows.take(t.s))
        rho = gain_ratio(f_val - fn, pred)
        small = trial_small(step_max, fn, f_val, rounding_noise(f_val, self.loss_dtype), self.step_tol)
        # A repeated point is never accepted itself: only a new one that the search finds from it can be.
        known = rows.take(t.repeated) & (x_new == rows.take(t.x_first)).all(-1)
        ok = accept_trial(rows.take(t.moved) & ~known, fn, f_val, pred, rho, small, self.min_gain)
        if self.box is not None:  # a strict decrease, and Ceres's sufficient one after a search
            ok &= (fn < f_val) & (~rows.take(t.searched) | self._sufficient(rows, fn))
        for kept, value in (
            (t.step_max, step_max),
            (t.rho, rho),
            (t.rho_path, gain_ratio(f_val - fn, rows.take(t.pred_path)) if self.projected else rho),
            (t.fn_tested, fn),
            (t.small, small),
        ):
            rows.put(kept, value)
        if reply is not None and reply.g is not None:
            self._accept(rows.where(ok), fn[ok], reply.where(ok))
        else:
            rows.where(ok).put(self.stage, CONFIRM)  # an accepted value-only trial: its system next
        self._reject(rows.where(~ok))

    def _confirm(self, rows, reply):
        """The system at an accepted value-only trial: its loss must be finite and, with bounds, no measurable rise."""
        t, f_next = self.trial, lane(reply.loss)
        ok = finite = torch.isfinite(f_next)
        if self.box is not None:
            f_val = rows.take(self.point.f_val)
            ok = finite & (f_next <= f_val + rounding_noise(f_val, self.loss_dtype))
            rows.put(t.fn, f_next)
        if not bool(finite.all()):  # the system has no value there: a non-finite trial from here on
            bad, fn = rows.where(~finite), f_next[~finite]
            actual = bad.take(self.point.f_val) - fn
            rho = gain_ratio(actual, bad.take(t.pred))
            for kept, value in (
                (t.fn, fn),
                (t.fn_tested, fn),
                (t.small, False),
                (t.rho, rho),
                (t.rho_path, gain_ratio(actual, bad.take(t.pred_path)) if self.projected else rho),
            ):
                bad.put(kept, value)
            same = (bad.take(self.trial_x) == bad.take(t.x_first)).all(-1)
            bad.where(same).put(t.f_first, fn[same])
        self._accept(rows.where(ok), f_next[ok], reply.where(ok))
        self._reject(rows.where(~ok))

    def _accept(self, rows, f_next, reply):
        """Move each problem to its accepted trial, of loss ``f_next`` by the system, and the stops there."""
        if not len(rows):
            return
        self._bet(rows, rows.take(self.trial.a) == 1.0)
        stops, verdicts = self._accepted(rows, reply)
        ftol_hit = function_change_small(self.ftol, rows.take(self.point.f_val), rows.take(self.trial.fn))
        it = self._move(rows, f_next, reply)
        rows.put(self.rejected.rejections, 0)
        rows.put(self.rejected.has_rejected, False)
        rows.put(self.stage, STEP)
        stop = self._notify(rows, True, it)
        self.driver.finish(rows.where(stops), True, "step below step_tol", it[stops])
        ftol_hit &= ~stops
        self.driver.finish(rows.where(ftol_hit), True, "function change below ftol", it[ftol_hit])
        verdicts &= ~stops & ~ftol_hit
        self.driver.finish(rows.where(verdicts), True, "predicted decrease below rounding noise", it[verdicts])
        self._stop(rows, stop, it)

    def _reject(self, rows):
        """Update the strategy after each rejected trial, and the stops at the current point."""
        if not len(rows):
            return
        t, rejected = self.trial, self.rejected
        self._bet(rows, torch.zeros(len(rows), dtype=torch.bool, device="cpu"))
        at = rows.where(rows.take(t.moved))
        for kept, value in ((rejected.x, t.x_first), (rejected.f, t.f_first), (rejected.d, t.d)):
            at.put(kept, at.take(value))
        at.put(rejected.has_rejected, True)
        counts, codes = self._rejected(rows)
        rejected.rejections[rows.idx] += counts.long()
        self.point.it[rows.idx] += 1
        it = rows.take(self.point.it)
        rows.put(self.stage, STEP)
        stop = self._notify(rows, False, it)
        self.driver.finish_by_code(rows, codes, self.VERDICTS, it)
        out = (codes == 0) & (rows.take(rejected.rejections) >= self.max_rejections)
        self.driver.finish(rows.where(out), False, "too many rejected steps in a row", it[out])
        self._stop(rows, stop, it)

    def _model(self, rows) -> tuple[torch.Tensor, torch.Tensor]:
        """Each problem's ``g`` and ``H`` at its current point (with no coordinate pinned)."""
        return rows.take(self.point.g), rows.take(self.point.H)
