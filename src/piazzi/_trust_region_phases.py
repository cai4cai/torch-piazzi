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
from ._stopping import accept_trial, function_change_small, gain_ratio, relative_step_small, rounding_noise, trial_small
from ._tensors import lane, transfer
from ._trust_region import Resume

__all__ = ["TrustRegionPhases"]

# The stage of a problem in the vectorised phases: its step to compute, its trial waiting for its evaluation, an
# accepted value-only trial waiting for its system, or its start waiting for its first evaluation.
_STEP, _TRIAL, _CONFIRM, _START = range(4)


@dataclass
class _PhasePoint:
    """Each problem's current point (flat, the dtype of ``x0``), its loss and model, and its iteration."""

    x: torch.Tensor
    f: torch.Tensor  # (B,), the dtype of the system's losses
    f_val: torch.Tensor  # the same in float64, on the CPU: what the decisions read
    g: torch.Tensor  # (B, n), on the solve side
    H: torch.Tensor  # (B, n, n), on the solve side
    fresh: torch.Tensor  # a model not yet checked
    it: torch.Tensor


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
    """Each problem's current trial.

    Its point and step, the decrease predicted and the size of its step, whether it evaluates the system, and what its
    acceptance test saw: the gain ratio, the loss, and whether the step was small with no measurable rise.
    """

    x: torch.Tensor
    d: torch.Tensor
    pred: torch.Tensor
    step_max: torch.Tensor
    system: torch.Tensor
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


@dataclass
class _PhaseRecord:
    """Each problem's counts and lowest loss evaluated (with its point, and whether the system gave it).

    ``at_start`` holds their values, and the strategy's own of :attr:`TrustRegionPhases.AT_START`, at the start of the
    current iteration, from which a handed-off generator continues.
    """

    n_system: torch.Tensor
    n_fun: torch.Tensor
    best_val: torch.Tensor
    best_loss: torch.Tensor
    best_by_system: torch.Tensor
    best_x: torch.Tensor
    at_start: dict[str, torch.Tensor]


class TrustRegionPhases:
    """The loop of :func:`piazzi._trust_region.trust_region` without bounds as vectorised phases.

    A subclass implements the strategy (see the methods under "The strategy"). The state is on the CPU (points in the
    dtype of ``x0``, decisions in float64) and on the solve side (``g``, ``H`` and the steps, in ``solve_dtype``).
    ``settings`` are the keyword arguments of the solver with their defaults; ``min_gain`` is the smallest gain ratio of
    an accepted trial.
    """

    # The options of the solver that the phases implement: any other runs the generators.
    OPTIONS: frozenset[str] = frozenset()
    # The strategy's state, among the attributes of its state object, that a hand-off reads as it was at the start of
    # the iteration (the rest is still that of the start when the problem is handed off).
    AT_START: tuple[str, ...] = ()

    def __init__(
        self,
        driver,
        x: torch.Tensor,
        *,
        manifold,
        has_value_fun: bool,
        solve_device: str | torch.device,
        solve_dtype: torch.dtype,
        settings: dict[str, Any],
        min_gain: float,
    ):
        self.driver, self.manifold, self.has_value_fun, self.min_gain = driver, manifold, has_value_fun, min_gain
        self.max_iter, self.step_tol, self.ftol = settings["max_iter"], settings["step_tol"], settings["ftol"]
        self.gtol, self.xtol, self.max_rejections = settings["gtol"], settings["xtol"], settings["max_rejections"]
        batch = x.shape[0]
        self.n = x.shape[1] if manifold is None else manifold.tangent_size(x[0])
        self.everyone = driver.rows(torch.arange(batch))
        f64 = torch.float64
        self.stage = torch.full((batch,), _START, dtype=torch.long)
        # The dtypes of the system's losses (set by the first reply) and of value_fun's, which may differ: the losses of
        # either kind are kept in float64 (which holds both) and handed back in their own dtype.
        self.loss_dtype = self.value_dtype = torch.float64
        g = torch.zeros(batch, self.n, dtype=solve_dtype, device=solve_device)
        H = torch.zeros(batch, self.n, self.n, dtype=solve_dtype, device=solve_device)
        self.point = _PhasePoint(
            x=x,
            f=torch.empty(0),
            f_val=torch.zeros(batch, dtype=f64),
            g=g,
            H=H,
            fresh=torch.ones(batch, dtype=torch.bool),
            it=torch.zeros(batch, dtype=torch.long),
        )
        self.rejected = _PhaseRejected(
            rejections=torch.zeros(batch, dtype=torch.long),
            has_rejected=torch.zeros(batch, dtype=torch.bool),
            x=x.clone(),
            d=torch.zeros_like(g),
            f=torch.zeros(batch, dtype=f64),
            by_system=torch.zeros(batch, dtype=torch.bool),
        )
        self.trial = _PhaseTrial(
            x=x.clone(),
            d=torch.zeros_like(g),
            pred=torch.zeros(batch, dtype=f64),
            step_max=torch.zeros(batch, dtype=f64),
            system=torch.zeros(batch, dtype=torch.bool),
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
        self.record = _PhaseRecord(
            n_system=torch.zeros(batch, dtype=torch.long),
            n_fun=torch.zeros(batch, dtype=torch.long),
            best_val=torch.full((batch,), math.inf, dtype=f64),
            best_loss=torch.full((batch,), math.nan, dtype=f64),
            best_by_system=torch.zeros(batch, dtype=torch.bool),
            best_x=x.clone(),
            at_start={},
        )
        self.state: Any = None  # the strategy's, set by the subclass

    # The program, as the driver runs it.

    def start(self):
        return [(SYSTEM, self.everyone, self.point.x)]

    def requests(self, live):
        self._step(live.where(self.stage[live.idx] == _STEP))
        stage = self.stage[live.idx]
        trial, confirm = stage == _TRIAL, stage == _CONFIRM
        system_trial = self.trial.system[live.idx]
        systems, values = live.where((trial & system_trial) | confirm), live.where(trial & ~system_trial)
        out = []
        if len(systems):
            out.append((SYSTEM, systems, systems.take(self.trial.x)))
        if len(values):
            out.append((VALUE, values, values.take(self.trial.x)))
        return out

    def receive(self, rows, reply):
        if not self.point.f.numel():  # the first reply, of the system at x0: the dtype of its losses
            self.loss_dtype, self.point.f = reply.loss.dtype, torch.zeros(self.point.x.shape[0], dtype=reply.loss.dtype)
        if reply.kind == VALUE:
            self.value_dtype = reply.loss.dtype
        stage = self.stage[rows.idx]
        starting = stage == _START
        points = torch.where(starting[:, None], rows.take(self.point.x), rows.take(self.trial.x))
        self._record(rows, points, reply.loss, reply.kind == SYSTEM)
        (self.record.n_system if reply.kind == SYSTEM else self.record.n_fun)[rows.idx] += 1
        if bool(starting.any()):
            self._begin(rows.where(starting), reply.where(starting))
        trial = stage == _TRIAL
        if bool(trial.any()):
            t, tr = rows.where(trial), reply.where(trial)
            self._keep(t, tr, "trial")
            self._judge(t, tr)
        confirm = stage == _CONFIRM
        if bool(confirm.any()):
            c, cr = rows.where(confirm), reply.where(confirm)
            self._keep(c, cr, "confirm")
            self._accept(c, c.take(self.trial.fn_tested), lane(cr.loss), cr)

    def columns(self):
        none = ~torch.isfinite(self.record.best_val)
        driver, batch = self.driver, self.point.x.shape[0]
        return {
            "x": self.point.x.clone(),
            "fun": self.point.f.clone(),
            "aux": [None] * batch,
            "n_iter": driver.n_iter,
            "n_fun_grad": torch.zeros(batch, dtype=torch.long),
            "n_fun": self.record.n_fun,
            "n_system": self.record.n_system,
            "converged": driver.converged,
            "message": driver.messages,
            "n_linear_iter": torch.zeros(batch, dtype=torch.long),
            "recorded_best_x": self.record.best_x.masked_fill(none[:, None], math.nan),
            "recorded_best_fun": self.record.best_loss.masked_fill(none, math.nan).to(self.loss_dtype),
        }

    # The strategy, which a subclass implements.

    @staticmethod
    def refuses(settings: dict[str, Any]) -> str | None:
        """Why the phases do not cover a run with these ``settings`` (all among :attr:`OPTIONS`), or None if they do."""
        return None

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

    def _begin(self, rows, reply):
        """The start: the loss and model at ``x0``, the stops at the start, and the initial state."""
        rows.put(self.point.f, reply.loss)
        rows.put(self.point.f_val, lane(reply.loss))
        rows.put(self.point.g, reply.g)
        rows.put(self.point.H, reply.H)
        not_finite = ~torch.isfinite(rows.take(self.point.f_val))
        self.driver.finish(rows.where(not_finite), False, "objective is not finite at x0", 0)
        if self.n == 0:
            self.driver.finish(rows.where(~not_finite), True, "no free parameters", 0)
            return
        self._initial(rows)
        rows.put(self.stage, _STEP)

    def _step(self, rows):
        """Check the new models, then compute each problem's step and make its trial point.

        As in the generator's loop, ``max_iter`` ends a run before the model of its last point is checked.
        """
        out = rows.where(rows.take(self.point.it) >= self.max_iter)
        self.driver.finish(out, False, "max_iter reached", self.max_iter)
        rows, fresh = self._check_new_models(rows.where(rows.take(self.point.it) < self.max_iter))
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
        rows.put(self.trial.step_max, lane(d.abs().amax(-1)))
        x, x_new = rows.take(self.point.x), self._retract(rows.take(self.point.x), d.to("cpu"))
        rows.put(self.trial.x, x_new)
        moved = (x_new != x).any(-1)
        rejected = self.rejected
        repeated = moved & rows.take(rejected.has_rejected) & (x_new == rows.take(rejected.x)).all(-1)
        self._hand_off(rows.where(~moved | repeated), step_known=True)
        rows = rows.where(moved & ~repeated)
        first = rows.take(rejected.rejections) == 0
        rows.put(self.trial.system, (first & self._first_full(rows)) | (not self.has_value_fun))
        rows.put(self.stage, _TRIAL)

    def _check_new_models(self, rows):
        """The checks at a new point: a finite model, a zero gradient, ``gtol``.

        Returns the problems that go on, and those among them that are at a new point.
        """
        fresh = rows.where(rows.take(self.point.fresh))
        if len(fresh):
            g, H = fresh.take(self.point.g), fresh.take(self.point.H)
            finite = (torch.isfinite(g).all(-1) & torch.isfinite(H).flatten(1).all(-1)).cpu()
            it = fresh.take(self.point.it)
            self.driver.finish(fresh.where(~finite), False, "gradient or curvature is not finite", it[~finite])
            g_max = lane(g.abs().amax(-1))
            zero = finite & (g_max == 0)
            self.driver.finish(fresh.where(zero), True, "gradient is zero", it[zero])
            if self.gtol > 0:
                small = finite & (g_max != 0) & (g_max <= self.gtol)
                self.driver.finish(fresh.where(small), True, "gradient below gtol", it[small])
            fresh.put(self.point.fresh, False)
        done = self.driver.done
        return rows.where(~done[rows.idx]), fresh.where(~done[fresh.idx])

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
        system_trial = rows.take(self.trial.system)
        if reply.g is not None:
            take = ok & system_trial
            self._accept(rows.where(take), fn[take], fn[take], reply.where(take))
        rows.where(ok & ~system_trial).put(self.stage, _CONFIRM)  # an accepted value-only trial: its system next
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
        rows.put(self.point.x, rows.take(self.trial.x))
        rows.put(self.point.f, reply.loss)
        rows.put(self.point.f_val, f_next)
        rows.put(self.point.g, reply.g)
        rows.put(self.point.H, reply.H)
        rows.put(self.rejected.rejections, 0)
        rows.put(self.rejected.has_rejected, False)
        rows.put(self.point.fresh, True)
        self.point.it[rows.idx] += 1
        it = rows.take(self.point.it)
        self.driver.finish(rows.where(stops), True, "step below step_tol", it[stops])
        ftol_hit &= ~stops
        self.driver.finish(rows.where(ftol_hit), True, "function change below ftol", it[ftol_hit])
        verdicts &= ~stops & ~ftol_hit
        self.driver.finish(rows.where(verdicts), True, "predicted decrease below rounding noise", it[verdicts])
        rows.put(self.stage, _STEP)

    def _reject(self, rows, fn, reply):
        """Update the strategy after each rejected trial, or hand it off on evidence at a minimiser."""
        if not len(rows):
            return
        stay = self._rejected(rows, fn)
        rows, reply = rows.where(stay), reply.where(stay)
        if not len(rows):
            return
        rejected = self.rejected
        rows.put(rejected.x, rows.take(self.trial.x))
        rows.put(rejected.f, lane(reply.loss))
        rows.put(rejected.by_system, reply.kind == SYSTEM)
        rows.put(rejected.d, rows.take(self.trial.d))
        rows.put(rejected.has_rejected, True)
        rejected.rejections[rows.idx] += 1
        self.point.it[rows.idx] += 1
        out = rows.where(rows.take(rejected.rejections) >= self.max_rejections)
        self.driver.finish(out, False, "too many rejected steps in a row", out.take(self.point.it))
        rows.put(self.stage, _STEP)

    # The hand-off to the generators.

    def _hand_off(self, rows, *, step_known: bool) -> None:
        """Hand each problem of ``rows`` to its generator, resumed at the start of its current iteration.

        ``step_known`` says that the problem's trial step of this iteration is computed (Levenberg-Marquardt hands it
        on, in place of its solve); the
        evaluations of that iteration answer the generator's requests for them again.
        """
        for i in rows.tolist():
            state = self._resume_state(i, step_known)
            point, kept = self.trial.x[i].clone(), []
            if self.stage[i] in (_TRIAL, _CONFIRM):
                if bool(self.trial.system[i]):
                    loss = self._loss(self.kept.trial_loss, i, True)
                    kept.append((SYSTEM, point, (loss, self.kept.trial_g[i].clone(), self.kept.trial_H[i].clone())))
                else:
                    kept.append((VALUE, point, self._loss(self.kept.trial_loss, i, False)))
                if self.stage[i] == _CONFIRM:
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

    def _record(self, rows, points, losses, by_system: bool) -> None:
        """Note each evaluation's loss: the lowest finite one per problem and its point, the earliest on ties."""
        values = lane(losses)
        better = torch.isfinite(values) & (values < rows.take(self.record.best_val))
        if bool(better.any()):
            b = rows.where(better)
            b.put(self.record.best_val, values[better])
            b.put(self.record.best_loss, values[better])
            b.put(self.record.best_by_system, by_system)
            b.put(self.record.best_x, points[better])

    def _retract(self, points: torch.Tensor, d: torch.Tensor) -> torch.Tensor:
        d_x = transfer(d, points.device, points.dtype)
        return points + d_x if self.manifold is None else self.manifold.plus(points, d_x).reshape(points.shape)

    @staticmethod
    def _dot(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        """``a^T b`` for each row, in float64 on the CPU (``torch.dot(a, b).item()`` of a single run)."""
        return lane((a * b).sum(-1))

    @staticmethod
    def _product(H: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        """``H v`` for each row."""
        return (H @ v[..., None])[..., 0]

    def _predicted_decrease(self, g: torch.Tensor, H: torch.Tensor, d: torch.Tensor) -> torch.Tensor:
        """The decrease that each row's model predicts for its step ``d``, in float64 on the CPU."""
        return lane(-((g * d).sum(-1) + 0.5 * (d * self._product(H, d)).sum(-1)))

    def _step_small(self, x: torch.Tensor, step_max: torch.Tensor, x_new: torch.Tensor) -> torch.Tensor:
        """``step_small`` of steps of max-norm ``step_max`` from the points ``x`` to ``x_new`` (their retractions)."""
        return (step_max < self.step_tol) | relative_step_small(self.xtol, x, x_new, batch=True)
