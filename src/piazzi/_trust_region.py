"""The iteration loop of the trust-region least-squares solvers, around a step strategy.

Modelled on Ceres Solver's ``TrustRegionMinimizer`` (``internal/ceres/trust_region_minimizer.cc``): one loop owns the
evaluations, the trial point and its acceptance, the projected line search with bounds, the gain ratio and the stopping
rules; a :class:`TrustRegionStrategy` computes the step from each linearisation and updates its radius or damping, as
Ceres's ``TrustRegionStrategy`` does. :func:`piazzi.dogleg` and Levenberg-Marquardt (:func:`piazzi.gauss_newton` with
``method="lm"``) are the two strategies; the docstrings of those solvers describe the behaviour that this loop gives
them.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol

import torch

from ._bounds import Box
from ._evaluation import SystemEvaluator
from ._line_search import ProjectedTrial, ceres_armijo, projected_search
from ._local_quadratic_model import LocalQuadraticModel
from ._manifolds import Manifold
from ._requests import Requests
from ._results import OptimizeResult, RunReport
from ._stopping import (
    accept_trial,
    function_change_small,
    gain_ratio,
    gradient_verdict,
    rounding_noise,
    start_verdict,
    trial_small,
)
from ._tensors import dot, flag, lane, num, per_row, retract, transfer

__all__ = ["Step", "Subspace", "Trial", "TrustRegionStrategy", "predicted_decrease", "subspace_rows", "trust_region"]


def predicted_decrease(mc: LocalQuadraticModel, s: torch.Tensor) -> float:
    """The decrease of the loss that the quadratic model ``mc`` predicts for the step ``s``."""
    return -(torch.dot(mc.g, s) + 0.5 * torch.dot(s, mc.matvec(s))).item()


@dataclass
class Step:
    """A strategy's step from the current point.

    Attributes:
        direction (Tensor): the step, of shape ``(n,)``, on the solve side (in tangent coordinates on a manifold). With
            bounds, the loop projects it (``P(x + a d)``) and searches along it.
        x (Tensor, optional): a trial point that the strategy built itself (dogleg's rectangular region), on the side
            of ``x``, with ``s``, the step that it takes on the solve side. The loop then neither projects nor searches.
        s (Tensor, optional): see ``x``.
    """

    direction: torch.Tensor
    x: torch.Tensor | None = None
    s: torch.Tensor | None = None


@dataclass
class Trial:
    """What the loop knows about a trial when the strategy hears of its fate.

    Attributes:
        x (Tensor): the trial point, after the line search with bounds.
        s (Tensor): the step taken to it, on the solve side.
        direction (Tensor): the strategy's step (unprojected, with bounds).
        pred (float): the decrease that the model predicts for ``s``.
        pred_path (float): the predicted decrease of ``direction``: with bounds, what the radius or damping follows,
            as in Ceres (its ``model_cost_change``); ``pred`` otherwise.
        x_first (Tensor): the trial point before the line search.
        pred_first (float): ``pred`` before the line search.
        f (Tensor): the loss at ``x`` (that of the system, where it followed a value-only trial that passed the test).
        fn (float): the loss of the trial. Where the system followed a value-only trial, it is the system's loss with
            bounds or if that is not finite (the trial is then rejected), and ``value_fun``'s otherwise.
        fn_tested (float): the loss that the acceptance test saw first, before the system's; the system's too if that
            is not finite.
        model (LocalQuadraticModel, optional): the model at ``x``, if known.
        f_val (float): the loss of the current point.
        dtype (torch.dtype): the dtype of the loss, for its rounding noise.
        first (bool): whether this is the first trial from the current linearisation.
        moved (bool): whether the trial point differs from the current one.
        repeated (bool): whether the trial point (before the line search) is the last rejected one again: its loss is
            reused, not evaluated again, and the point is not accepted itself (only one that the search finds from it).
        identical (bool): whether its direction is the last rejected one's too: the same trial, rejected again without
            a line search. With bounds, a repeated point can come from another direction (one that the bounds
            clip to the same point), along which the search tries other points.
        searched (bool): whether the projected line search ran.
        clipped (bool): whether a bound cut the trial.
        a (float): the line search's step along the projected path (1 without a search).
        slope (float): the slope of the projected path at ``x``, ``g^T direction`` (0 without bounds).
        small (bool): whether the step is below ``step_tol`` (max-norm) with no measurable rise of the loss; never if
            the system's loss after a value-only trial is not finite.
        rho (float): the gain ratio of ``s``.
        rho_path (float): the gain ratio against ``pred_path``.
    """

    x: torch.Tensor
    s: torch.Tensor
    direction: torch.Tensor
    pred: float
    pred_path: float
    x_first: torch.Tensor
    pred_first: float
    f: torch.Tensor
    fn: float
    fn_tested: float
    model: LocalQuadraticModel | None
    f_val: float
    dtype: torch.dtype
    first: bool
    moved: bool
    repeated: bool
    identical: bool
    searched: bool
    clipped: bool
    a: float
    slope: float
    small: bool
    rho: float
    rho_path: float


class TrustRegionStrategy(Protocol):
    """How a trust-region method computes its step and adapts its radius or damping (Ceres's ``TrustRegionStrategy``).

    The loop calls :meth:`start` once, with the model at ``x0``; :meth:`linearise` at every new point; then
    :meth:`compute_step` for each trial, and :meth:`step_accepted` or :meth:`step_rejected` with its outcome.
    """

    def start(self, mc: LocalQuadraticModel) -> None:
        """Set the initial radius or damping from the model at ``x0``."""
        ...

    def linearise(
        self, x: torch.Tensor, mc: LocalQuadraticModel, box: Box | None, free: torch.Tensor | None, g_max: float, /
    ) -> None:
        """Take the model ``mc`` at the new point ``x``.

        With bounds, ``box`` holds the bounds as the model sees them and ``free`` the coordinates that are free
        (``None``: all of them); ``g_max`` is the max-norm of the (projected) gradient.
        """
        ...

    def compute_step(self, first: bool) -> Step | None:
        """The step of the next trial (``first``: the first from this linearisation), or None if the solve failed."""
        ...

    def step_invalid(self, give_up: bool) -> str | None:
        """After a failed solve (counted as a rejection): raise the damping, or the message that ends the run.

        ``give_up`` says that the loop has no rejection or iteration left.
        """
        ...

    def step_accepted(self, trial: Trial) -> tuple[bool, str | None]:
        """Update the radius or damping after an accepted trial, before the loop moves to it.

        Returns whether the step's estimate of the distance to the minimiser is below ``step_tol`` or ``xtol``
        (the run ends with ``step below step_tol``), and another message that ends the run as converged, checked
        after ``ftol``, or None.
        """
        ...

    def step_rejected(self, trial: Trial) -> tuple[bool, tuple[bool, str] | None]:
        """Update the radius or damping after a rejected trial.

        Returns whether the rejection counts towards ``max_rejections``, and ``(converged, message)`` if the evidence
        at the current point ends the run, else None.
        """
        ...


def trust_region(
    strategy: TrustRegionStrategy,
    run: RunReport,
    evaluator: SystemEvaluator,
    x: torch.Tensor,
    *,
    manifold: Manifold | None,
    limits: tuple[torch.Tensor, torch.Tensor] | None,
    projected: bool,
    max_iter: int,
    max_rejections: int,
    max_line_search_iter: int,
    first_trial: str,
    min_gain: float,
    step_tol: float,
    ftol: float,
    gtol: float,
    monotone: bool,
    solve_device: str | torch.device,
    solve_dtype: torch.dtype,
) -> Requests[OptimizeResult]:
    """Run a trust-region method from ``x`` (already checked against ``limits``) with ``strategy``.

    ``limits`` are the bounds (lower and upper, of the shape of ``x``) or None; ``projected`` says that the loop
    projects the strategy's steps onto them with Ceres's line search (else the strategy builds its trial points). A
    trial is accepted when its loss is finite and ``rho > min_gain``, or the model predicts no decrease and the loss did
    not rise, or the step is below ``step_tol`` and the loss rose by no more than the rounding noise; with bounds, only
    if the loss strictly falls (and passes Ceres's Armijo test after a search); with ``monotone``, only if the loss did
    not rise. The loss of the system that follows a value-only trial must be finite too. ``first_trial`` says what the
    first trial from a linearisation evaluates: ``"system"``, ``"value"``, or ``"auto"`` (the full system after a first
    trial that was accepted at ``a = 1``, without backtracking). A trial point equal to the last rejected one reuses its
    loss and is never accepted itself; the projected search still runs from it unless the direction repeats too.

    A generator of evaluation requests (:mod:`piazzi._requests`), which returns the result.
    """
    eval_sys, eval_trial = evaluator.request_system, evaluator.request_trial
    bounded = limits is not None
    f, aux, mc = yield from eval_sys(x)

    def result(n_iter: int, converged: bool, message: str) -> OptimizeResult:
        return run.result(x, f, aux, n_iter, converged, message)

    def notify(it: int, f_start: torch.Tensor, accepted: bool) -> bool:
        return run.notify(it, x, f, f_start, aux, accepted)

    rejections = 0
    # The last rejected trial: its point (before the line search), its loss there, and its direction.
    rejected: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None
    if (verdict := start_verdict(f, mc.g.numel(), limits)) is not None:
        return result(0, *verdict)
    strategy.start(mc)
    new_model = True
    box: Box | None = None  # with bounds, the bounds as the current model sees them
    # Whether the first trial from a linearisation evaluates the full system: a bet that it is accepted.
    full_first = first_trial != "value"
    aux_new = aux
    f_val = f.item()  # the loss of the current point, read once: kept until the point changes
    for it in range(max_iter):
        f_start = f
        if new_model:
            # Checks H (the evaluator formed it, and mc keeps it), not J: J^T J can overflow where J is finite.
            if not mc._is_finite():
                return result(it, False, "gradient or curvature is not finite")
            free = None
            if limits is None:
                g_max = mc.g.abs().max().item()
            else:
                # The gaps to the bounds, the projected gradient and the active set: fixed coordinates, and those on a
                # bound with the gradient pointing out of the box, are pinned (with x_scale, in the scaled coordinates).
                box = Box(x, limits, mc.g, manifold, solve_device, solve_dtype)
                g_max, free = box.g_max, box.free
            if (message := gradient_verdict(g_max, gtol, bounded)) is not None:
                return result(it, True, message)
            strategy.linearise(x, mc, box, free, g_max)
            new_model = False
        step = strategy.compute_step(rejections == 0)
        if step is None:  # the solve failed: a rejection, after which the strategy raises its damping
            if notify(it, f_start, False):
                return result(it + 1, False, "stopped by callback")
            rejections += 1
            message = strategy.step_invalid(rejections >= max_rejections or it + 1 == max_iter)
            if message is not None:
                return result(it + 1, False, message)
            continue
        d = step.direction
        # With bounds, the step along the projected path, whether a bound cut it, and the slope of the path at x.
        a, clipped, slope = 1.0, False, 0.0
        d_x = None
        to_bound, faces = math.inf, None  # the step to the first bound along d, and the coordinates that it reaches
        if step.x is not None:  # the strategy built the trial point
            assert step.s is not None  # given with step.x
            x_new, s = step.x, step.s
        elif projected:
            assert box is not None  # set with each new model when bounded
            slope = torch.dot(mc.g, d).item()
            d_x = transfer(d, x.device, x.dtype)  # in the scaled coordinates with x_scale
            to_bound, faces = box.first_bound(d)
            x_new, s, clipped = box.trial(1.0, d_x)
        else:
            s, x_new = d, retract(manifold, x, transfer(d, x.device, x.dtype))
        pred = predicted_decrease(mc, s)
        # The radius or damping follows the decrease against the prediction for the unprojected step, as in Ceres (its
        # model_cost_change): projected, the step can even be predicted to go uphill, and a step that the line search
        # cut says that the model was too optimistic.
        pred_path = predicted_decrease(mc, d) if projected else pred
        x_first, pred_first = x_new, pred
        moved = not torch.equal(x_new, x)
        # The last rejected point again (the damping or radius changed but not the point): its loss is known, and it is
        # not evaluated again. With the same direction too, it is the same trial, and it is rejected again.
        repeated = moved and rejected is not None and torch.equal(x_new, rejected[0])
        identical = repeated and rejected is not None and torch.equal(d, rejected[2])
        if not moved:  # a step that does not change x is never accepted: nothing to evaluate
            f_new, mc_new = f, None
        elif repeated:
            assert rejected is not None
            f_new, mc_new = rejected[1], None
        elif rejections == 0 and full_first:
            f_new, aux_new, mc_new = yield from eval_sys(x_new)
        else:
            f_new, aux_new, mc_new = yield from eval_trial(x_new)
        fn = f_new.item()
        if not math.isfinite(fn):  # the host float already read above: nothing more is read for the record
            run.event(
                "non_finite_trial", "non-finite trial value, rejected", level=logging.WARNING, iteration=it, fun=fn
            )
        trial_point = (x_new, f_new, d)  # before the line search: what a later trial is compared with
        searched = projected and moved and not identical and max_line_search_iter > 0 and slope < 0
        if searched:
            assert box is not None and d_x is not None  # set above whenever projected is
            # Ceres's projected Armijo search from the trial above (a = 1): every further point is a value evaluation.
            trial = ProjectedTrial(x_new, s, clipped, pred, f_new, aux_new, mc_new)
            a, fn = yield from projected_search(
                trial,
                box,
                f_val,
                rounding_noise(f_val, f.dtype),
                slope,
                d_x,
                to_bound,
                faces,
                lambda s_, mc=mc: predicted_decrease(mc, s_),
                eval_trial,
                max_line_search_iter,
            )
            x_new, s, clipped, pred, f_new, aux_new, mc_new = (
                trial.x,
                trial.s,
                trial.clipped,
                trial.pred,
                trial.f,
                trial.aux,
                trial.model,
            )
        # A repeated point is never accepted itself: its loss is known and was rejected, and accepting it now (on a new
        # prediction) would evaluate the system there a second time, its model having been let go. Only a new point
        # that the search finds from it can be.
        known = repeated and torch.equal(x_new, x_first)
        rho = float(gain_ratio(num(f_val - fn), num(pred)))
        rho_path = float(gain_ratio(num(f_val - fn), num(pred_path))) if projected else rho
        noise = rounding_noise(f_val, f.dtype)
        small = bool(trial_small(num(s.abs().max().item()), num(fn), num(f_val), num(noise), step_tol))
        # At a minimiser the model predicts no decrease (pred = 0), so the gain ratio is 0 and would reject the zero
        # step forever: accept it when the value did not go up. Likewise a step below step_tol whose decrease is lost
        # to rounding. A non-finite trial value is never accepted: -inf would give rho = +inf.
        accept = bool(
            accept_trial(flag(moved and not known), num(fn), num(f_val), num(pred), num(rho), flag(small), min_gain)
        )
        if accept and bounded:
            # A strict decrease of the trial's loss (after a search, Ceres's sufficient decrease too): no acceptance
            # on the noise floor with bounds.
            accept = fn < f_val and (not searched or ceres_armijo(fn, f_val, a, slope))
        if monotone:
            accept = accept and fn <= f_val
        fn_tested = fn
        f_next = fn
        if accept and mc_new is None:
            f_new, aux_new, mc_new = yield from eval_sys(x_new)
            f_next = f_new.item()
            if bounded:
                # The system computes the loss on another code path than value_fun: within the rounding noise it is the
                # same decrease, and rejecting it would throw away the evaluation of the system.
                fn = f_next
                accept = fn <= f_val + noise
            if not math.isfinite(f_next):
                # The system has no value where value_fun has one: a non-finite trial from here on, which is no
                # evidence of convergence either.
                run.event(
                    "non_finite_trial",
                    "non-finite trial value, rejected",
                    level=logging.WARNING,
                    iteration=it,
                    fun=f_next,
                )
                accept, small, fn, fn_tested = False, False, f_next, f_next
                rho = float(gain_ratio(num(f_val - fn), num(pred)))
                rho_path = float(gain_ratio(num(f_val - fn), num(pred_path))) if projected else rho
                if torch.equal(x_new, x_first):  # else the first point, with its own loss, is the one to know again
                    trial_point = (x_new, f_new, d)
        if first_trial == "auto" and rejections == 0:
            # Bet on the full system after a first trial that was accepted, else value-only.
            full_first = accept and a == 1.0
        outcome = Trial(
            x=x_new,
            s=s,
            direction=d,
            pred=pred,
            pred_path=pred_path,
            x_first=x_first,
            pred_first=pred_first,
            f=f_new,
            fn=fn,
            fn_tested=fn_tested,
            model=mc_new,
            f_val=f_val,
            dtype=f.dtype,
            first=rejections == 0,
            moved=moved,
            repeated=repeated,
            identical=identical,
            searched=searched,
            clipped=clipped,
            a=a,
            slope=slope,
            small=small,
            rho=rho,
            rho_path=rho_path,
        )
        if accept:
            assert mc_new is not None  # evaluated above
            converged, verdict = strategy.step_accepted(outcome)
            ftol_hit = bool(function_change_small(ftol, num(f_val), num(fn)))
            x, f, aux, f_val, mc = x_new, f_new, aux_new, f_next, mc_new
            new_model, rejections, rejected = True, 0, None
            stop = notify(it, f_start, True)
            if converged:
                return result(it + 1, True, "step below step_tol")
            if ftol_hit:
                return result(it + 1, True, "function change below ftol")
            if verdict is not None:
                return result(it + 1, True, verdict)
            if stop:
                return result(it + 1, False, "stopped by callback")
        else:
            run.event(
                "step_rejected",
                "iteration %d: step rejected, gain ratio %.3e (predicted decrease %.3e)",
                it,
                rho,
                pred,
                iteration=it,
                rho=rho,
                pred=pred,
                fun_trial=fn,
                fun_start=f_val,
            )
            mc_new = outcome.model = None  # a rejected trial's model is not kept through the next solve
            if moved:
                rejected = trial_point
            counts, verdict = strategy.step_rejected(outcome)
            rejections += counts
            stop = notify(it, f_start, False)
            if verdict is not None:
                return result(it + 1, *verdict)
            if rejections >= max_rejections:
                return result(it + 1, False, "too many rejected steps in a row")
            if stop:
                return result(it + 1, False, "stopped by callback")
    return result(max_iter, False, "max_iter reached")


Matrix2 = list[list[float]]  # a (2, 2) matrix, as nested lists


def _boundary_polynomial(B: Matrix2, g: list[float], radius: float) -> list[float] | None:
    """The polynomial whose roots give the stationary points of a model of two variables on a circle, or ``None``.

    Stationary points satisfy ``(B + y I) x = -g`` with ``|x| = radius``, which gives a polynomial of degree four in
    ``y`` (see Ceres's ``MakePolynomialForBoundaryConstrainedProblem``): its coefficients, the highest degree first.
    ``None`` if one is not finite.
    """
    (b00, b01), (b10, b11) = B
    g0, g1 = g
    det_b, tr_b, r2 = b00 * b11 - b01 * b10, b00 + b11, radius * radius
    adj = ((b11, -b01), (-b10, b00))
    adj_g = (adj[0][0] * g0 + adj[0][1] * g1, adj[1][0] * g0 + adj[1][1] * g1)
    poly = [
        r2,
        2.0 * r2 * tr_b,
        r2 * (tr_b * tr_b + 2.0 * det_b) - (g0 * g0 + g1 * g1),
        -2.0 * (g0 * adj_g[0] + g1 * adj_g[1] - r2 * det_b * tr_b),
        r2 * det_b * det_b - (adj_g[0] * adj_g[0] + adj_g[1] * adj_g[1]),  # not ** 2, which raises on overflow
    ]
    return poly if all(math.isfinite(c) for c in poly) else None


def _companion(polynomials: list[list[float]]) -> torch.Tensor:
    """The companion matrices of polynomials of degree four, whose eigenvalues are their roots: ``(k, 4, 4)``."""
    companion = torch.zeros(len(polynomials), 4, 4, dtype=torch.float64, device="cpu")
    companion[:, 1:, :-1] = torch.eye(3, dtype=torch.float64, device="cpu")
    coefficients = torch.tensor(polynomials, dtype=torch.float64, device="cpu")
    companion[:, :, -1] = -coefficients[:, 1:].flip(-1) / coefficients[:, :1]
    return companion


def _boundary_minimum(B: Matrix2, g: list[float], radius: float, roots: list[float]) -> tuple[float, float] | None:
    """The minimiser of the model on the circle of ``radius``, from the real parts of the polynomial's ``roots``."""
    (b00, b01), (b10, b11) = B
    g0, g1 = g
    best, best_value = None, math.inf
    for y in roots:
        det = (b00 + y) * (b11 + y) - b01 * b10
        if det == 0 or not math.isfinite(det):
            continue
        x0 = -((b11 + y) * g0 - b01 * g1) / det
        x1 = -(-b10 * g0 + (b00 + y) * g1) / det
        n = math.hypot(x0, x1)
        if not (n > 0 and math.isfinite(n)):
            continue
        x0, x1 = x0 * radius / n, x1 * radius / n  # project onto the boundary
        value = 0.5 * (x0 * (b00 * x0 + b01 * x1) + x1 * (b10 * x0 + b11 * x1)) + g0 * x0 + g1 * x1
        if value < best_value:
            best, best_value = (x0, x1), value
    return best


def _optimal_on_boundary(B: Matrix2, g: list[float], x: tuple[float, float]) -> bool:
    """First-order optimality on the circle: ``B x + g`` must point against ``x`` (Ceres checks the angle)."""
    (b00, b01), (b10, b11) = B
    grad = (b00 * x[0] + b01 * x[1] + g[0], b10 * x[0] + b11 * x[1] + g[1])
    denom = math.hypot(*x) * math.hypot(*grad)
    return denom > 0 and not -(x[0] * grad[0] + x[1] * grad[1]) / denom < COSINE_THRESHOLD


def _subspace_minima(B: list[Matrix2], g: list[list[float]], radius: list[float]) -> list[tuple[float, float] | None]:
    """The coordinates of each model's step on its circle, or ``None`` where the caller should take a traditional one.

    The eigenvalues of all the companion matrices come from one call.
    """
    polynomials = [_boundary_polynomial(*model) for model in zip(B, g, radius, strict=True)]
    solvable = [poly for poly in polynomials if poly is not None]
    if not solvable:
        return [None] * len(polynomials)
    roots = iter(torch.linalg.eigvals(_companion(solvable)).real.tolist())
    minima = []
    for poly, b, gradient, r in zip(polynomials, B, g, radius, strict=True):
        x = None if poly is None else _boundary_minimum(b, gradient, r, next(roots))
        minima.append(x if x is not None and _optimal_on_boundary(b, gradient, x) else None)
    return minima


COSINE_THRESHOLD = 0.99  # Ceres: kCosineThreshold
PARALLEL = 1e-10  # below this sine between them, the gradient and the Gauss-Newton step span a line


class Subspace:
    """The two-dimensional model on the span of the scaled gradient and the Gauss-Newton step.

    The subspace step of Ceres Solver's ``SUBSPACE_DOGLEG``, which :func:`piazzi.dogleg` (``dogleg_type="subspace"``)
    and :func:`piazzi.trf` take within their trust regions. :func:`subspace_rows` is its batched form.
    """

    def __init__(self, gs, gns, hess_scaled):
        self.one_dimensional = False
        g_norm = gs.norm().item()
        u1 = gs / g_norm
        u2 = gns - torch.dot(u1, gns) * u1
        n2 = u2.norm().item()
        if not n2 > PARALLEL * gns.norm().item():  # gradient and Gauss-Newton step coincide
            self.one_dimensional = True
            return
        u2 = u2 / n2
        self.basis = (u1, u2)
        self.g = [torch.dot(u, gs).item() for u in self.basis]
        hu = [hess_scaled(u) for u in self.basis]
        self.B = [[torch.dot(u, h).item() for h in hu] for u in self.basis]

    def step(self, gs, radius):
        """The subspace step on the boundary, or None when the caller should take a traditional one."""
        if self.one_dimensional:  # move along the gradient to the boundary
            return -(radius / gs.norm().item()) * gs
        (x,) = _subspace_minima([self.B], [self.g], [radius])
        return None if x is None else x[0] * self.basis[0] + x[1] * self.basis[1]


def subspace_rows(
    gs: torch.Tensor, gns: torch.Tensor, hess_scaled: Callable[[torch.Tensor], torch.Tensor], radius: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """:class:`Subspace` for each problem of a batch: its steps to ``radius``, and where there is one.

    ``gs`` and ``gns`` are the scaled gradients and Gauss-Newton steps, ``(k, n)``, and ``hess_scaled`` the products of
    each row with its scaled curvature. The rules on numbers are those of a single run, one problem at a time.
    """
    g_norm = lane(torch.linalg.vector_norm(gs, dim=-1))
    u1 = gs / per_row(g_norm, gs)
    u2 = gns - dot(u1, gns)[:, None] * u1
    n2 = lane(torch.linalg.vector_norm(u2, dim=-1))
    plane = n2 > PARALLEL * lane(torch.linalg.vector_norm(gns, dim=-1))
    u2 = u2 / per_row(n2, gs)
    h1, h2 = hess_scaled(u1), hess_scaled(u2)
    numbers = lane(torch.stack([dot(u1, gs), dot(u2, gs), dot(u1, h1), dot(u1, h2), dot(u2, h1), dot(u2, h2)], -1))
    k = plane.nonzero()[:, 0].tolist()
    models = [numbers[j].tolist() for j in k]
    minima = _subspace_minima(
        [[m[2:4], m[4:6]] for m in models], [m[:2] for m in models], [float(radius[j]) for j in k]
    )
    found = ~plane  # along the gradient to the boundary
    x = torch.zeros(len(gs), 2, dtype=torch.float64, device="cpu")
    for j, minimum in zip(k, minima, strict=True):
        if minimum is not None:
            found[j], x[j] = True, torch.tensor(minimum, dtype=torch.float64, device="cpu")
    steps = per_row(x[:, 0], gs) * u1 + per_row(x[:, 1], gs) * u2
    line = per_row(-(radius / g_norm), gs) * gs
    return torch.where(plane.to(gs.device)[:, None], steps, line), found
