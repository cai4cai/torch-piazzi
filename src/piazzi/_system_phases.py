"""What the vectorised phases of the least-squares solvers share, whatever their loop.

:class:`SystemPhases` is the base of a batched least-squares solver's phase program (a
:class:`piazzi._batch_driver.PhaseProgram`): :class:`piazzi._trust_region_phases.TrustRegionPhases` (Levenberg-Marquardt
and dog-leg), :class:`piazzi._gauss_newton.GaussNewtonPhases` and :class:`piazzi._trf.TrustRegionReflectivePhases`. It
holds the state that every problem has (its point, loss, model, iteration, counts and the lowest loss evaluated), the
first evaluation and its stops, the bounds as each model sees them, the checks at a new point, the evaluations of a
round, the reports of the iterations (``callback``, ``verbose``) and the columns of the results, as
:class:`piazzi._scalar_phases.ScalarPhases` does for the scalar minimisers.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import torch

from ._bounds import BoxRows, feasible_bound_rows, pin_rows
from ._damped_solve import step_sizes
from ._manifolds import coordinate_scale
from ._requests import SYSTEM, VALUE
from ._results import BatchReport, EvaluationCounts
from ._stopping import cut_by_cap, relative_step_small
from ._tensors import lane, max_lane, transfer

__all__ = ["CONFIRM", "START", "STEP", "TRIAL", "SystemPhases"]

# The stage of a problem in the vectorised phases: its step to compute, its trial waiting for its evaluation, an
# accepted value-only trial waiting for its system, or its start waiting for its first evaluation.
STEP, TRIAL, CONFIRM, START = range(4)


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
    f_start: torch.Tensor  # the loss before the last accepted step, in the dtype of f


@dataclass
class _PhaseRecord:
    """Each problem's counts and lowest loss evaluated, with its point."""

    n_system: torch.Tensor
    n_fun: torch.Tensor
    best_val: torch.Tensor
    best_x: torch.Tensor


class SystemPhases:
    """The base of a least-squares solver's vectorised phases, on a :class:`piazzi._batch_driver.BatchDriver`.

    The state is on the CPU (points in the dtype of ``x0``, decisions in float64) and on the solve side (``g``, ``H``
    and the steps, in ``solve_dtype``). ``settings`` are the keyword arguments of the solver with their defaults. A
    subclass sets the first state of its problems (:meth:`_initial`), computes their steps (:meth:`_step`), which leave
    the points to evaluate in ``trial_x`` and whether by the system in ``trial_system``, and takes the replies
    (``receive``, from :meth:`_arrived` on).

    ``bounds`` are the lower and upper bounds of problems that may lie on them, one flat row per problem (see
    :class:`piazzi._bounds.BoxRows`). ``x_scale`` is each problem's own scale of its tangent coordinates, of shape
    ``(B, n)``: a step is ``manifold.plus(x, x_scale * d)``, with ``manifold`` the unscaled one (a shared scale is part
    of ``manifold``). ``report`` tells the callback and ``verbose`` of each iteration, if there is either.
    """

    # The options of the solver that the phases implement: any other runs the generators.
    OPTIONS: frozenset[str] = frozenset()
    # How the solver reads bounds: the bounds of each problem, its starting points and their shape -> (lb, ub) rows.
    bound_rows: Callable[..., tuple[torch.Tensor, torch.Tensor]] = staticmethod(feasible_bound_rows)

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
        has_aux: bool = False,
        bounds: tuple[torch.Tensor, torch.Tensor] | None = None,
        x_scale: torch.Tensor | None = None,
        report: BatchReport | None = None,
    ):
        self.driver, self.manifold, self.has_value_fun = driver, manifold, has_value_fun
        self.max_iter, self.step_tol, self.ftol = settings["max_iter"], settings["step_tol"], settings["ftol"]
        self.gtol, self.xtol, self.max_rejections = settings["gtol"], settings["xtol"], settings["max_rejections"]
        batch = x.shape[0]
        self.n = x.shape[1] if manifold is None else manifold.tangent_size(x[0])
        self.everyone = driver.rows(torch.arange(batch, device="cpu"))
        f64 = torch.float64
        self.stage = torch.full((batch,), START, dtype=torch.long, device="cpu")
        # The dtypes of the system's losses (set by the first reply) and of value_fun's, which may differ: the losses of
        # either kind are kept in float64 (which holds both) and handed back in their own dtype.
        self.loss_dtype = self.value_dtype = torch.float64
        g = torch.zeros(batch, self.n, dtype=solve_dtype, device=solve_device)
        H = torch.zeros(batch, self.n, self.n, dtype=solve_dtype, device=solve_device)
        self.point = _PhasePoint(
            x=x,
            f=torch.empty(0, device="cpu"),
            f_val=torch.zeros(batch, dtype=f64, device="cpu"),
            g=g,
            H=H,
            fresh=torch.ones(batch, dtype=torch.bool, device="cpu"),
            it=torch.zeros(batch, dtype=torch.long, device="cpu"),
            f_start=torch.empty(0, device="cpu"),
        )
        self.report = report
        self.aux: list[Any] | None = [None] * batch if has_aux else None  # each problem's, at its point
        # The steps are scaled in the dtype of x, as a single run's (piazzi._manifolds.Scaled).
        self.x_scale = None if x_scale is None else transfer(x_scale, x.device, x.dtype)
        self.box: BoxRows | None = None
        if bounds is not None:
            scale = self.x_scale
            if scale is None and manifold is not None:
                scale = coordinate_scale(manifold, x[0], x[0]).expand_as(x)
            self.box = BoxRows(*bounds, scale, g)
        self.trial_x = x.clone()  # each problem's current trial point
        self.trial_system = torch.zeros(
            batch, dtype=torch.bool, device="cpu"
        )  # whether its system evaluates it, or value_fun
        self.record = _PhaseRecord(
            n_system=torch.zeros(batch, dtype=torch.long, device="cpu"),
            n_fun=torch.zeros(batch, dtype=torch.long, device="cpu"),
            best_val=torch.full((batch,), math.inf, dtype=f64, device="cpu"),
            best_x=x.clone(),
        )

    # The program, as the driver runs it.

    def start(self):
        return [(SYSTEM, self.everyone, self.point.x)]

    def requests(self, live):
        self._step(live.where(self.stage[live.idx] == STEP))
        stage = self.stage[live.idx]
        trial, confirm = stage == TRIAL, stage == CONFIRM
        system_trial = self.trial_system[live.idx]
        systems, values = live.where((trial & system_trial) | confirm), live.where(trial & ~system_trial)
        out = []
        if len(systems):
            out.append((SYSTEM, systems, systems.take(self.trial_x)))
        if len(values):
            out.append((VALUE, values, values.take(self.trial_x)))
        return out

    def columns(self):
        none = ~torch.isfinite(self.record.best_val)
        driver, batch = self.driver, self.point.x.shape[0]
        return {
            "x": self.point.x.clone(),
            "fun": self.point.f.clone(),
            "aux": [None] * batch if self.aux is None else self.aux,
            "n_iter": driver.n_iter,
            "n_fun_grad": torch.zeros(batch, dtype=torch.long, device="cpu"),
            "n_fun": self.record.n_fun,
            "n_system": self.record.n_system,
            "converged": driver.converged,
            "message": driver.messages,
            "n_linear_iter": torch.zeros(batch, dtype=torch.long, device="cpu"),
            "recorded_best_x": self.record.best_x.masked_fill(none[:, None], math.nan),
            "recorded_best_fun": self.record.best_val.masked_fill(none, math.nan).to(self.loss_dtype),
        }

    # What a subclass implements.

    def _initial(self, rows) -> None:
        """Set the first state of each problem of ``rows`` from its model at ``x0``."""
        raise NotImplementedError

    def _step(self, rows) -> None:
        """Start an iteration of each problem of ``rows``: check its model, compute its step and its trial point."""
        raise NotImplementedError

    def _gradient_size(self, rows) -> torch.Tensor:
        """The measure of optimality at each problem's new point, whose model is finite.

        The max-norm of the gradient; with bounds, of the projected one, and the active coordinates are pinned.
        """
        g = rows.take(self.point.g)
        return max_lane(g) if self.box is None else self.box.linearise(rows, rows.take(self.point.x), g)

    def _best_fun(self, i: int) -> torch.Tensor | None:
        """The loss of the point that problem ``i`` would return, for a non-monotone search."""
        return None

    # The phases that every loop has.

    def _arrived(self, rows, reply) -> torch.Tensor:
        """Record and count a reply, and begin the problems whose first evaluation it is.

        Returns each problem's stage when it asked.
        """
        if not self.point.f.numel():  # the first reply, of the system at x0: the dtype of its losses
            self.loss_dtype, self.point.f = (
                reply.loss.dtype,
                torch.zeros(self.point.x.shape[0], dtype=reply.loss.dtype, device="cpu"),
            )
            self.point.f_start = self.point.f.clone()
        if reply.kind == VALUE:
            self.value_dtype = reply.loss.dtype
        stage = self.stage[rows.idx]
        starting = stage == START
        points = torch.where(starting[:, None], rows.take(self.point.x), rows.take(self.trial_x))
        self._record(rows, points, reply.loss)
        (self.record.n_system if reply.kind == SYSTEM else self.record.n_fun)[rows.idx] += 1
        if bool(starting.any()):
            self._begin(rows.where(starting), reply.where(starting))
        return stage

    def _begin(self, rows, reply):
        """The start: the loss and model at ``x0``, the stops at the start, and the initial state."""
        rows.put(self.point.f, reply.loss)
        rows.put(self.point.f_val, lane(reply.loss))
        rows.put(self.point.g, reply.g)
        rows.put(self.point.H, reply.H)
        self._take_aux(rows, reply)
        not_finite = ~torch.isfinite(rows.take(self.point.f_val))
        self.driver.finish(rows.where(not_finite), False, "objective is not finite at x0", 0)
        fixed = torch.full_like(not_finite, self.n == 0)
        if self.box is not None:
            fixed |= (rows.take(self.box.lb) == rows.take(self.box.ub)).all(-1)
        self.driver.finish(rows.where(~not_finite & fixed), True, "no free parameters", 0)
        if self.n == 0:
            return
        self._initial(rows)
        rows.put(self.stage, STEP)

    def _continuing(self, rows):
        """The problems of ``rows`` with iterations left: ``max_iter`` ends the others.

        As in the generators' loops, that is before the model of their last point is checked.
        """
        out = rows.where(rows.take(self.point.it) >= self.max_iter)
        self.driver.finish(out, False, "max_iter reached", self.max_iter)
        return rows.where(rows.take(self.point.it) < self.max_iter)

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
            fresh, it = fresh.keep(finite, it)
            g_max = self._gradient_size(fresh)
            zero = g_max == 0
            message = "gradient is zero" if self.box is None else "projected gradient is zero"
            self.driver.finish(fresh.where(zero), True, message, it[zero])
            if self.gtol > 0:
                small = ~zero & (g_max <= self.gtol)
                self.driver.finish(fresh.where(small), True, "gradient below gtol", it[small])
            fresh.put(self.point.fresh, False)
        done = self.driver.done
        return rows.where(~done[rows.idx]), fresh.where(~done[fresh.idx])

    def _move(self, rows, f_next: torch.Tensor, reply) -> torch.Tensor:
        """Move each problem to its accepted trial, whose system gave ``reply``, of loss ``f_next`` in float64.

        Returns its iterations, this one included.
        """
        rows.put(self.point.x, rows.take(self.trial_x))
        rows.put(self.point.f_start, rows.take(self.point.f))
        rows.put(self.point.f, reply.loss)
        rows.put(self.point.f_val, f_next)
        rows.put(self.point.g, reply.g)
        rows.put(self.point.H, reply.H)
        rows.put(self.point.fresh, True)
        self._take_aux(rows, reply)
        self.point.it[rows.idx] += 1
        return rows.take(self.point.it)

    def _take_aux(self, rows, reply) -> None:
        """Keep each problem's own copy of its auxiliary output, now: the next call may overwrite the user's tensors."""
        if self.aux is not None and reply.aux is not None:
            for j, i in enumerate(rows.tolist()):
                self.aux[i] = reply.aux.row(j)

    def _notify(self, rows, accepted: bool, it: torch.Tensor) -> torch.Tensor:
        """Report the iteration that each problem of ``rows`` just made, its ``it``-th, accepted or not.

        To be called once the problem is at its new point, and before its run is ended. Returns which problems their
        callback stops: :meth:`_stop` ends them, after the other stops of the iteration.
        """
        stop = torch.zeros(len(rows), dtype=torch.bool, device="cpu")
        if self.report is None:
            return stop
        point, record = self.point, self.record
        for j, i in enumerate(rows.tolist()):
            counts = EvaluationCounts(n_fun=int(record.n_fun[i]), n_system=int(record.n_system[i]))
            f = point.f[i]
            stop[j] = self.report(
                i,
                int(it[j]) - 1,
                point.x[i],
                f,
                point.f_start[i] if accepted else f,
                None if self.aux is None else self.aux[i],
                accepted,
                counts,
                self._best_fun(i),
            )
        return stop

    def _stop(self, rows, stop: torch.Tensor, it: torch.Tensor) -> None:
        """End the problems that their callback stopped (``stop``), unless another rule ended them."""
        stop = stop & ~self.driver.done[rows.idx]
        self.driver.finish(rows.where(stop), False, "stopped by callback", it[stop])

    # Helpers.

    def _record(self, rows, points, losses) -> None:
        """Note each evaluation's loss: the lowest finite one per problem and its point, the earliest on ties."""
        values = lane(losses)
        better = torch.isfinite(values) & (values < rows.take(self.record.best_val))
        if bool(better.any()):
            b = rows.where(better)
            b.put(self.record.best_val, values[better])
            b.put(self.record.best_x, points[better])

    def _pinned(self, rows) -> tuple[torch.Tensor, torch.Tensor]:
        """Each problem's ``g`` and ``H`` as its solves use them: with bounds, the coordinates not free pinned."""
        g, H = rows.take(self.point.g), rows.take(self.point.H)
        if self.box is not None:
            H, g = pin_rows(H, g, rows.take(self.box.free))
        return g, H

    def _pinned_solve(self, rows, solve: Callable) -> tuple[torch.Tensor, torch.Tensor]:
        """Each problem's step, and whether its solve succeeded, as :meth:`DampedSolver.pinned_solve`.

        ``solve(rows, g, H)`` gives both for the pinned models. A coordinate on a bound that the step points out of is
        pinned too, for the rest of the linearisation, and the step solved again.
        """
        d, solved = solve(rows, *self._pinned(rows))
        if self.box is None:
            return d, solved
        d = torch.where(rows.take(self.box.free), d, 0.0)  # exactly zero
        blocked = self.box.blocked(rows, d)
        again = solved & blocked.any(-1).cpu()
        if bool(again.any()):
            on, at = again.to(d.device), rows.where(again)
            at.put(self.box.free, at.take(self.box.free) & ~blocked[on])
            d_again, solved_again = solve(at, *self._pinned(at))
            d[on] = torch.where(at.take(self.box.free), d_again, 0.0)
            solved = solved.masked_scatter(again, solved_again)
        return d, solved

    def _feasible(self, rows, d: torch.Tensor) -> torch.Tensor:
        """Each step ``d`` cut to the problem's bounds: the feasible part of a distance estimate."""
        return d if self.box is None else self.box.cut(rows, d)

    def _short(self, rows, d: torch.Tensor) -> torch.Tensor:
        """Whether each problem's step ``d`` from its current point is below ``step_tol`` or ``xtol``, and uncut."""
        x = rows.take(self.point.x)
        small = self._step_small(x, max_lane(d), self._retract(rows, x, d) if self.xtol > 0 else x)
        if bool(small.any()):  # the length of a step cut to the cap is no estimate of the distance
            cap, units = self._cap(rows, d)
            small &= ~cut_by_cap(step_sizes(d, units), cap)
        return small

    def _cap(self, rows, like: torch.Tensor) -> tuple[Any, torch.Tensor | None]:
        """The cap of each problem's step from its current point, and its units (see :func:`capped_rows`): none here.

        ``like`` is a tensor of the steps' dtype, device and shape.
        """
        return math.inf, None

    def _retract(self, rows, points: torch.Tensor, d: torch.Tensor) -> torch.Tensor:
        """``plus(points, d)`` for a step ``d`` of each problem of ``rows``."""
        d_x = transfer(d, points.device, points.dtype)
        if self.x_scale is not None:
            d_x = rows.take(self.x_scale) * d_x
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
