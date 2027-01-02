"""What the vectorised phases of the least-squares solvers share, whatever their loop.

:class:`SystemPhases` is the base of a batched least-squares solver's phase program (a
:class:`piazzi._batch_driver.PhaseProgram`): :class:`piazzi._trust_region_phases.TrustRegionPhases` (Levenberg-Marquardt
and dog-leg), :class:`piazzi._gauss_newton.GaussNewtonPhases` and :class:`piazzi._trf.TrustRegionReflectivePhases`. It
holds the state that every problem has (its point, loss, model, iteration, counts and the lowest loss evaluated), the
first evaluation and its stops, the checks at a new point, the evaluations of a round and the columns of the results, as
:class:`piazzi._scalar_phases.ScalarPhases` does for the scalar minimisers.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import torch

from ._requests import SYSTEM, VALUE
from ._stopping import over, relative_step_small
from ._tensors import lane, max_lane, per_row, transfer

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


@dataclass
class _PhaseRecord:
    """Each problem's counts and lowest loss evaluated (with its point, and whether the system gave it).

    ``at_start`` holds what a program that hands problems off keeps of the start of the current iteration, from which
    their generators continue: these values, and its own.
    """

    n_system: torch.Tensor
    n_fun: torch.Tensor
    best_val: torch.Tensor
    best_loss: torch.Tensor
    best_by_system: torch.Tensor
    best_x: torch.Tensor
    at_start: dict[str, torch.Tensor]


class SystemPhases:
    """The base of a least-squares solver's vectorised phases, on a :class:`piazzi._batch_driver.BatchDriver`.

    The state is on the CPU (points in the dtype of ``x0``, decisions in float64) and on the solve side (``g``, ``H``
    and the steps, in ``solve_dtype``). ``settings`` are the keyword arguments of the solver with their defaults. A
    subclass sets the first state of its problems (:meth:`_initial`), computes their steps (:meth:`_step`), which leave
    the points to evaluate in ``trial_x`` and whether by the system in ``trial_system``, and takes the replies
    (``receive``, from :meth:`_arrived` on).
    """

    # The options of the solver that the phases implement: any other runs the generators.
    OPTIONS: frozenset[str] = frozenset()
    BOUNDS = False  # whether they cover bounds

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
    ):
        self.driver, self.manifold, self.has_value_fun = driver, manifold, has_value_fun
        self.max_iter, self.step_tol, self.ftol = settings["max_iter"], settings["step_tol"], settings["ftol"]
        self.gtol, self.xtol, self.max_rejections = settings["gtol"], settings["xtol"], settings["max_rejections"]
        batch = x.shape[0]
        self.n = x.shape[1] if manifold is None else manifold.tangent_size(x[0])
        self.everyone = driver.rows(torch.arange(batch))
        f64 = torch.float64
        self.stage = torch.full((batch,), START, dtype=torch.long)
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
        self.trial_x = x.clone()  # each problem's current trial point
        self.trial_system = torch.zeros(batch, dtype=torch.bool)  # whether its system evaluates it, or value_fun
        self.record = _PhaseRecord(
            n_system=torch.zeros(batch, dtype=torch.long),
            n_fun=torch.zeros(batch, dtype=torch.long),
            best_val=torch.full((batch,), math.inf, dtype=f64),
            best_loss=torch.full((batch,), math.nan, dtype=f64),
            best_by_system=torch.zeros(batch, dtype=torch.bool),
            best_x=x.clone(),
            at_start={},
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

    @staticmethod
    def refuses(settings: dict[str, Any]) -> str | None:
        """Why the phases do not cover a run with these ``settings`` (all among :attr:`OPTIONS`), or None if they do."""
        return None

    # What a subclass implements.

    def _initial(self, rows) -> None:
        """Set the first state of each problem of ``rows`` from its model at ``x0``."""
        raise NotImplementedError

    def _step(self, rows) -> None:
        """Start an iteration of each problem of ``rows``: check its model, compute its step and its trial point."""
        raise NotImplementedError

    def _gradient_size(self, rows) -> torch.Tensor:
        """The measure of optimality at each problem's new point, whose model is finite: the gradient's max-norm."""
        return max_lane(rows.take(self.point.g))

    # The phases that every loop has.

    def _arrived(self, rows, reply) -> torch.Tensor:
        """Record and count a reply, and begin the problems whose first evaluation it is.

        Returns each problem's stage when it asked.
        """
        if not self.point.f.numel():  # the first reply, of the system at x0: the dtype of its losses
            self.loss_dtype, self.point.f = reply.loss.dtype, torch.zeros(self.point.x.shape[0], dtype=reply.loss.dtype)
        if reply.kind == VALUE:
            self.value_dtype = reply.loss.dtype
        stage = self.stage[rows.idx]
        starting = stage == START
        points = torch.where(starting[:, None], rows.take(self.point.x), rows.take(self.trial_x))
        self._record(rows, points, reply.loss, reply.kind == SYSTEM)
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
        not_finite = ~torch.isfinite(rows.take(self.point.f_val))
        self.driver.finish(rows.where(not_finite), False, "objective is not finite at x0", 0)
        if self.n == 0:
            self.driver.finish(rows.where(~not_finite), True, "no free parameters", 0)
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
            self.driver.finish(fresh.where(zero), True, "gradient is zero", it[zero])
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
        rows.put(self.point.f, reply.loss)
        rows.put(self.point.f_val, f_next)
        rows.put(self.point.g, reply.g)
        rows.put(self.point.H, reply.H)
        rows.put(self.point.fresh, True)
        self.point.it[rows.idx] += 1
        return rows.take(self.point.it)

    # Helpers.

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
    def _capped(
        d: torch.Tensor, max_step: float | torch.Tensor, units: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Each step of ``d`` shortened to a max-norm of ``max_step``, and its max-norm before (float64, on the CPU).

        ``max_step`` is one number, or one per row (float64, on the CPU), and the norms are those of ``d``, or of
        ``d * units`` with the ``units`` that ``max_step`` is in, a factor per coordinate. An infinite step
        becomes NaN, a failed solve.

        A single run's (``DampedSolver.solve_damped``), whose factor is computed in float64 and then cast.
        """
        step_max = max_lane(d if units is None else d * units)
        size = step_max.clamp(min=1e-12)
        factor = max_step / size if isinstance(max_step, torch.Tensor) else over(max_step, size)
        factor = torch.where(step_max == math.inf, 0.0, torch.where(factor < 1.0, factor, 1.0))
        return per_row(factor, d) * d, step_max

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
