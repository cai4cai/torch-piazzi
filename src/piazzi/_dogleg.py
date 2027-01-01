"""Powell's dog-leg trust-region method on user-supplied normal equations.

Modelled on Ceres Solver's ``DoglegStrategy`` (``internal/ceres/dogleg_strategy.cc``), with its traditional
(:func:`_traditional_step`) and subspace (:class:`piazzi._trust_region.Subspace`) variants of the step. Like Ceres's, it
is a strategy (``DoglegStrategy``) of the shared trust-region loop of :mod:`piazzi._trust_region`. The rules of the
step, of the radius and of the verdicts are functions of tensors with one entry per problem
(:func:`ridge_units`, :func:`cauchy_length`, :func:`dogleg_case`, :func:`boundary_stride`, :func:`radius_after_accept`,
:func:`radius_after_reject`, :func:`rejection_verdict`, ...), shared with the vectorised phases of batched runs
(:class:`DoglegPhases`).
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, ClassVar

import torch

from ._arguments import check_choice, check_integer, check_tolerances
from ._bounds import Box, check_bounds_manifold, feasible_bounds, first_bound, pin_coordinates, step_to_bound
from ._evaluation import SystemEvaluator
from ._line_search import ceres_step, ceres_steps
from ._linear_solvers import LinearSolver, resolve_linear_solver
from ._local_quadratic_model import LocalQuadraticModel
from ._manifolds import Manifold, rescales_vectors
from ._progress import progress_handler
from ._requests import Requests, solver
from ._results import Callback, OptimizeResult, RunReport
from ._sparse import all_finite, matvec
from ._stopping import NO_MEASURE, below_noise, noise_after_rejection, rounding_noise, step_small, unmoved
from ._tensors import check_x0, flag, lane, max_lane, num, per_row, retract, transfer
from ._trust_region import Step, Subspace, Trial, subspace_rows, trust_region
from ._trust_region_phases import TrustRegionPhases

__all__ = [
    "REJECTION_VERDICTS",
    "DoglegPhases",
    "boundary_stride",
    "cauchy_length",
    "dogleg",
    "dogleg_case",
    "model_stationary",
    "radius_after_accept",
    "radius_after_reject",
    "rejection_verdict",
    "ridge_after_accept",
    "ridge_after_failure",
    "ridge_units",
    "trial_stalled",
]

# Ridge of the Gauss-Newton solve, relative to the curvature (Ceres: kMinMu, kMaxMu, and the factor 10).
MIN_MU = 1e-8
MAX_MU = 1.0
MU_FACTOR = 10.0
# Above this ridge the Gauss-Newton step no longer estimates the distance to the minimiser.
MAX_DISTANCE_MU = 1e-3
# Expand a rectangular region only if the step used nearly all of its radius.
BOX_RADIUS_HIT = 0.9


def radius_after_accept(radius: Any, rho: Any, step_norm: Any, max_radius: float, may_expand: Any = True) -> Any:
    """Dog-leg's trust radius after a trial accepted with gain ratio ``rho`` and a step of scaled norm ``step_norm``.

    Halved for ``rho < 0.25``, raised to at least ``3 * step_norm`` for ``rho > 0.75`` (where ``may_expand``), and at
    most ``max_radius``, as in Ceres Solver. Tensors of shape ``(B,)``, as the rules of
    :mod:`piazzi._stopping`.
    """
    grown = torch.where((rho > 0.75) & may_expand, torch.maximum(radius, 3.0 * step_norm), radius)
    return torch.where(rho < 0.25, radius * 0.5, grown).clamp(max=max_radius)


def radius_after_reject(radius: Any, inside: Any, step_norm: Any, stationary: Any = None) -> Any:
    """Dog-leg's trust radius after a rejected trial: halved, as in Ceres Solver, and again until below the step.

    A rejected step inside the region (``inside``, the Gauss-Newton step of scaled norm ``step_norm``) stays the
    trial step of every radius at least its norm: halving once would only repeat that point, which counts as a
    rejection. The radius is halved as many times as it takes to fall below ``step_norm``, at once: the next trial is
    the one that the repeated halvings would have reached. An infinite radius, which no halving brings below the step,
    starts from the step's norm instead.

    At a point that the Gauss-Newton model says is its minimiser to the loss's rounding (``stationary``, see
    :func:`model_stationary`: a rejected trial there measures the loss's rounding, not a bad model) the radius is shrunk
    by ``STATIONARY_SHRINK`` more, so that the trials reach the scale of the Cauchy step, whose samples measure that
    rounding (:func:`piazzi._stopping.noise_after_rejection`), within the rejections allowed: halving from the
    Gauss-Newton step (7e-8) to the Cauchy step (1.5e-13), as at the float64 minimiser of NIST MGH10 on some CPUs,
    took more than the 20 of them. Tensors of shape ``(B,)``, as the rules of :mod:`piazzi._stopping`.
    """
    inside = inside & (step_norm > 0)
    radius = torch.where(inside & torch.isinf(radius), step_norm, radius) * 0.5
    while bool((again := inside & (radius >= step_norm)).any()):
        radius = torch.where(again, radius * 0.5, radius)
    if stationary is not None:
        radius = torch.where(stationary, radius * STATIONARY_SHRINK, radius)
    return radius


STATIONARY_SHRINK = 2.0**-8  # the further shrink of the radius at a point where the model predicts only rounding


def model_stationary(gn_pred: Any, fn: Any, f_val: Any, dtype: torch.dtype) -> Any:
    """Whether the Gauss-Newton model's minimiser is the current point to the loss's rounding, after a rejected trial.

    The model predicts a decrease ``gn_pred`` of at most the rounding noise of ``f_val`` (:func:`rounding_noise`), or
    of at most ``sqrt(eps) * abs(f_val)``, a decrease that no one wants, while the finite loss ``fn`` of the trial
    rose by more than the noise: where the model promises that little, the rise of a rejected trial is mostly the
    loss's rounding, which exceeds ``8 * eps * abs(f_val)`` for a sum of squares of residuals, each rounded at ``eps``
    times the values it is the difference of (NIST Lanczos2 at its minimum: a prediction of 4e-23, rises of 1e-21,
    against a noise of 2e-26). Tensors of shape ``(B,)``.

    The ``sqrt(eps)`` bound is the same relative bound in every dtype, hence coarse in float32 (3e-4 of the loss).
    On the 27 NIST problems from both starts in float32 it did no harm: with it 48 of 54 runs converged (39 with at
    least 3 correct digits) in 3520 evaluations, against 47 (39) in 3595 with the rounding-noise clause alone, and
    47 (39) in 3606 without the rule.
    """
    noise = rounding_noise(f_val, dtype)
    rise = fn - f_val
    measured = torch.isfinite(fn) & (rise > noise)
    small = gn_pred <= torch.finfo(dtype).eps ** 0.5 * abs(f_val)
    return (gn_pred <= noise) | (measured & small)


def ridge_after_accept(mu: Any) -> Any:
    """The ridge of the Gauss-Newton solve after an accepted step: lowered, but not below ``MIN_MU``."""
    return (2.0 * mu / MU_FACTOR).clamp(min=MIN_MU)


def trial_stalled(small: Any, fn_tested: Any, pred: Any, noise: Any) -> Any:
    """Whether a trial step below ``step_tol`` with no measurable rise (``small``) shows a collapsed trust region.

    Its loss ``fn_tested`` is finite and the model predicts a decrease ``pred`` of at most the rounding noise ``noise``:
    no step at that scale can improve the loss.
    """
    return small & torch.isfinite(fn_tested) & (pred <= noise)


def boundary_stride(c: Any, ba2: Any, a2: Any, radius: Any) -> Any:
    """The stride ``beta`` at which ``a + beta (b - a)`` leaves the ball of ``radius``, from a point ``a`` inside it.

    ``c = a^T (b - a)``, ``ba2 = |b - a|^2`` and ``a2 = |a|^2``; the form of the root that does not
    cancel. Tensors of shape ``(B,)``.
    """
    r2 = radius * radius
    d = torch.sqrt((c * c + ba2 * (r2 - a2)).clamp(min=0.0))
    return torch.where(c <= 0, (d - c) / ba2, (r2 - a2) / (d + c))


def ridge_units(diag: torch.Tensor, marquardt: bool) -> tuple[torch.Tensor, torch.Tensor]:
    """The unit of the Gauss-Newton ridge and the scaling of the trust region, from the diagonal of ``H``.

    The ridge is ``mu`` times each diagonal entry, as in Ceres (``mu * diag(J^T J)``), floored at ``1e-12`` times the
    largest magnitude (and at the smallest normal number); a negative entry (an indefinite ``H``, which ``J^T J`` never
    is) takes the mean magnitude instead, so that raising ``mu`` can make its pivot positive. The scaling is ``1``, or
    ``sqrt(abs(diag H))`` with the same floor for ``marquardt``. ``diag`` is of shape ``(n,)`` for one problem, the
    floor read as a float, or ``(B, n)`` for a batch, the floor computed in float64 on the CPU and cast to the dtype of
    ``diag``, as the float is.
    """
    magnitude = diag.abs()
    tiny = torch.finfo(diag.dtype).tiny
    if diag.dim() == 1:
        floor: Any = max(1e-12 * magnitude.max().item(), tiny)
        mean: Any = max(magnitude.mean().item(), floor)
    else:
        floor_rows = (1e-12 * lane(magnitude.amax(-1))).clamp(min=tiny)
        floor = transfer(floor_rows, diag.device, diag.dtype)[:, None]
        mean = transfer(torch.maximum(lane(magnitude.mean(-1)), floor_rows), diag.device, diag.dtype)[:, None]
    # A ridge of mu * mean(diag H) for every variable would swamp the curvature of a weakly curved one next to a stiff
    # one, and shorten every Gauss-Newton step along it. A ridge large enough for a negative entry that dominates the
    # diagonal would over-damp its step: measured, a unit of 20 * abs(diag_i) cost up to twice the evaluations of the
    # Cauchy steps that the run falls back to.
    unit = torch.where(diag < 0, mean, diag.clamp(min=floor))
    # The magnitude, not diag itself: the square root of a negative entry is NaN.
    scale = magnitude.clamp(min=floor).sqrt() if marquardt else torch.ones_like(diag)
    return unit, scale


def ridge_after_failure(mu: Any) -> Any:
    """The ridge after a solve that gave no finite descent step; from ``MAX_MU`` on, there is no Gauss-Newton step."""
    return mu * MU_FACTOR


def cauchy_length(g_norm2: Any, curvature: Any) -> Any:
    """The Cauchy step length ``|g|^2 / (g^T H g)`` (scaled), or ``inf`` for a direction of non-positive curvature."""
    return torch.where(curvature > 0, g_norm2 / curvature, math.inf)


# The trial steps of traditional dog-leg (see dogleg_case).
GAUSS_NEWTON, CAUCHY_CUT, CAUCHY_POINT, SEGMENT = range(4)


def dogleg_case(has_gn: Any, gn_norm: Any, alpha: Any, g_norm: Any, radius: Any) -> Any:
    """Where the path origin -> Cauchy point -> Gauss-Newton point leaves the ball of ``radius``.

    ``GAUSS_NEWTON``: the Gauss-Newton step is inside. ``CAUCHY_CUT``: the Cauchy point (``alpha`` times the scaled
    gradient, of norm ``g_norm``) is outside, or beyond the model's minimum, and the steepest-descent step is cut at the
    boundary. ``CAUCHY_POINT``: there is no Gauss-Newton step, and the Cauchy point is inside. ``SEGMENT``: the segment
    from the Cauchy point to the Gauss-Newton point crosses the boundary (:func:`boundary_stride`). Floats or tensors
    of shape ``(B,)``.
    """
    inside = has_gn & (gn_norm <= radius)
    cut = ~inside & (alpha * g_norm >= radius)
    case = torch.where(has_gn, SEGMENT, CAUCHY_POINT)
    return torch.where(inside, GAUSS_NEWTON, torch.where(cut, CAUCHY_CUT, case))


# The verdicts of a rejected trial at the current point, by the code that rejection_verdict gives (0: none).
REJECTION_VERDICTS = {
    1: "predicted decrease below rounding noise",  # the trial stalled
    2: "step below the resolution of x",
    3: "predicted decrease below rounding noise",  # the Gauss-Newton step's
    4: "step below step_tol",
    5: "predicted decrease below measured rounding noise",
}
FEASIBLE = 6  # with bounds, the code of the phases for the evidence of the feasible Gauss-Newton step
FEASIBLE_VERDICT = "feasible dogleg step below working precision"


def rejection_verdict(
    stalled: Any,
    measured: Any,
    gn_unmoved: Any,
    gn_pred: Any,
    gn_trial: Any,
    gn_small: Any,
    fn: Any,
    f_val: Any,
    dtype: torch.dtype,
    noise_seen: Any,
) -> Any:
    """The evidence at the current point that a rejected trial gives: a code of :data:`REJECTION_VERDICTS`, or 0.

    In order: the trial stalled (:func:`trial_stalled`); then, when the Gauss-Newton step estimates the distance to the
    minimiser and the trial's loss ``fn`` is finite (``measured``), that step leaves ``x`` unmoved (``gn_unmoved``),
    or predicts a decrease ``gn_pred`` below the rounding noise, or the trial was that step itself (``gn_trial``),
    below ``step_tol`` or ``xtol`` (``gn_small``), and its loss changed by no more than the model's own prediction and
    the rounding noise, which cannot tell the two points apart; or that step predicts a decrease of at most the
    rounding of the loss that the rejected trials measured (``noise_seen``, ``0`` for none, see
    :func:`noise_after_rejection`). Every verdict ends the run as converged. Tensors of shape ``(B,)``.
    """
    below = below_noise(gn_pred, fn, f_val, dtype)
    flat = fn - f_val <= rounding_noise(f_val, dtype) + abs(gn_pred)
    seen = (noise_seen > 0) & (gn_pred <= noise_seen)
    # The verdicts by code, in order: the first that holds is the run's.
    verdicts = (
        stalled,
        measured & gn_unmoved,
        measured & below,
        measured & gn_trial & flat & gn_small,
        measured & seen,
    )
    code = torch.zeros_like(fn, dtype=torch.long)
    for which in range(len(verdicts), 0, -1):
        code = torch.where(verdicts[which - 1], which, code)
    return code


def _bound_stride(start, direction, lower, upper):
    """The first nonnegative stride along a ray, the faces that it reaches, and their bounds."""
    stride, faces = step_to_bound(start, direction, lower, upper)
    return max(0.0, stride), faces, torch.where(direction > 0, upper, lower)


def _box_step(g, gn, alpha, lower, upper):
    """Intersect the Cauchy and Gauss-Newton segments with the feasible step box."""
    if gn is not None and bool(((lower <= gn) & (gn <= upper)).all()):
        return gn
    origin = torch.zeros_like(g)
    first_hit, faces, limits = _bound_stride(origin, -g, lower, upper)
    stride = min(alpha, first_hit)
    cauchy = (-stride * g).clamp(lower, upper) if math.isfinite(stride) else origin
    if math.isfinite(first_hit) and first_hit <= alpha:
        return torch.where(faces, limits, cauchy)
    if gn is None:
        return cauchy
    direction = gn - cauchy
    stride, faces, limits = _bound_stride(cauchy, direction, lower, upper)
    return torch.where(faces, limits, cauchy + stride * direction).clamp(lower, upper)


def _box_steps(
    g: torch.Tensor,
    gn: torch.Tensor,
    has_gn: torch.Tensor,
    alpha: torch.Tensor,
    lower: torch.Tensor,
    upper: torch.Tensor,
) -> torch.Tensor:
    """:func:`_box_step` for each problem of a batch (``has_gn``: whether it has a Gauss-Newton step)."""
    origin = torch.zeros_like(g)
    first_hit, faces = first_bound(origin, -g, lower, upper)
    first_hit = lane(first_hit).clamp(min=0.0)
    stride = torch.minimum(alpha, first_hit)
    path = torch.minimum(torch.maximum(per_row(-stride, g) * g, lower), upper)
    cauchy = torch.where(torch.isfinite(stride).to(g.device)[:, None], path, origin)
    hits = (torch.isfinite(first_hit) & (first_hit <= alpha)).to(g.device)[:, None]
    face = torch.where(faces, torch.where(-g > 0, upper, lower), cauchy)
    direction = gn - cauchy
    stride, faces = first_bound(cauchy, direction, lower, upper)
    path = cauchy + per_row(lane(stride).clamp(min=0.0), g) * direction
    segment = torch.where(faces, torch.where(direction > 0, upper, lower), path)
    segment = torch.minimum(torch.maximum(segment, lower), upper)
    has = has_gn.to(g.device)[:, None]
    inside = has & ((lower <= gn) & (gn <= upper)).all(-1, keepdim=True)
    return torch.where(inside, gn, torch.where(hits, face, torch.where(has, segment, cauchy)))


def _traditional_step(
    gs: torch.Tensor, gns: torch.Tensor | None, alpha: float, radius: float
) -> tuple[torch.Tensor, int]:
    """Where the path origin -> Cauchy point -> Gauss-Newton point leaves the ball of ``radius``, and its case.

    All vectors are in scaled coordinates (the trust region is a ball there). ``gns`` is the
    Gauss-Newton step or ``None``, ``alpha`` the Cauchy step length (``inf`` for a direction
    of non-positive curvature). The case is that of :func:`dogleg_case`; the step is ``gns`` itself in its case.
    """
    g_norm = gs.norm().item()
    gn_norm = math.inf if gns is None else gns.norm().item()
    case = int(dogleg_case(flag(gns is not None), num(gn_norm), num(alpha), num(g_norm), num(radius)))
    if case == CAUCHY_CUT:
        return -(radius / g_norm) * gs, case
    if case == CAUCHY_POINT:
        return -alpha * gs, case
    assert gns is not None  # the other cases have a Gauss-Newton step
    if case == GAUSS_NEWTON:
        return gns, case
    a = -alpha * gs
    ba = gns - a
    beta = boundary_stride(
        num(torch.dot(a, ba).item()), num(torch.dot(ba, ba).item()), num(torch.dot(a, a).item()), num(radius)
    )
    return a + float(beta) * ba, case


@solver
def dogleg(
    system: Callable,
    x0: torch.Tensor,
    *,
    dogleg_type: str = "traditional",
    region: str = "ellipsoid",
    bounds: tuple | torch.Tensor | None = None,
    has_aux: bool = False,
    manifold: Manifold | None = None,
    value_fun: Callable | None = None,
    max_iter: int = 100,
    step_tol: float = 1e-5,
    ftol: float = 0.0,
    gtol: float = 0.0,
    xtol: float = 0.0,
    initial_radius: float = 1.0,
    max_radius: float = 1e16,
    min_gain: float = 1e-3,
    max_rejections: int = 20,
    first_trial: str = "auto",
    max_line_search_iter: int = 20,
    damping: str = "identity",
    solve_dtype: torch.dtype = torch.float64,
    solve_device: str | torch.device = "cpu",
    linear_solver: LinearSolver | str | None = None,
    callback: Callback | None = None,
    verbose: bool | int = False,
) -> Requests[OptimizeResult]:
    """Powell's dog-leg trust-region method on user-supplied normal equations.

    Minimises a loss given its gradient ``g`` and a curvature model ``H`` (usually
    ``J^T J``) at each point, like :func:`piazzi.gauss_newton`, but globalises with a trust
    region instead of damping or a line search. The run is monotone: a step is accepted only if the loss is finite and
    falls (by the gain ratio ``min_gain`` below), or the model predicts no decrease and the loss does not rise. In
    practice that holds up to rounding errors: a step below ``step_tol`` may raise the loss by at most its rounding
    noise, ``8 * eps * |loss|``, where the two points cannot be told apart. A trial whose decrease falls short of
    ``min_gain`` is also rejected, so the point returned need not be the lowest evaluated (#99): ``recorded_best_x``
    and ``recorded_best_fun`` of the result record the lowest loss evaluated. Each linearisation solves the normal
    equations once, for the Gauss-Newton step (twice with bounds in the ellipsoid when a coordinate on a bound must be
    pinned, see below), and computes the Cauchy step (the minimiser of the model
    along the steepest-descent direction). The trial step follows the path origin, Cauchy
    point, Gauss-Newton point as far as the trust region allows. A rejected trial costs no
    further linear solve: the radius shrinks (it is halved, except with bounds in the ellipsoid, see below) and the
    same path is truncated again, which
    is the method's advantage over Levenberg-Marquardt when the linear solve is expensive.

    The trust region is the ellipsoid ``|D s| <= radius``, with ``D = I``, or
    ``D = sqrt(abs(diag(H)))`` with ``damping="marquardt"`` (floored at
    ``1e-12 * max(abs(diag H))``, as in Ceres Solver; the absolute value matters only for an
    indefinite ``H``). The gain ratio ``rho`` (actual over predicted decrease) drives the
    radius, as in Ceres: a trial is accepted when ``rho > min_gain``, the radius is halved
    after an accepted step with ``rho < 0.25`` and raised to at least three times the step
    after one with ``rho > 0.75``, and halved after a rejected one. When the rejected trial was the Gauss-Newton step
    inside the region, which a halved radius would only propose again, the radius is halved as many times as it takes
    to fall below that step, at once: the next trial is a new point, the one that the repeated halvings would have
    reached, and the rejections allowed (``max_rejections``) are spent on new points.

    Evaluations: the first trial from a linearisation either evaluates the full system (the
    bet that it is accepted, which saves a second evaluation at that point) or only the
    value (when rejections are common, a rejected full evaluation wastes the gradient and
    ``H``). ``first_trial="auto"`` bets on the full system after a first trial that was
    accepted, and on the value after one that was rejected. Every later trial from the same
    linearisation is value-only, and an accepted value-only trial is followed by a full
    evaluation at that point. That needs a ``value_fun``: without one every trial is a full
    evaluation (counted in ``n_system``), kept if the trial is accepted, so nothing is evaluated twice.

    The Gauss-Newton step is solved with a ridge of ``mu * diag(H)``, floored at
    ``1e-12 * max(abs(diag H))``, for both values of ``damping`` (Ceres's ``mu * diag(J^T J)``);
    a negative diagonal entry, which only an indefinite ``H`` has, takes ``mu * mean(abs(diag H))``
    instead, which makes its pivot positive at a large enough ``mu`` unless the entry dominates
    the diagonal; then the Cauchy step is used. The ridge starts from ``1e-8``: it is raised by
    a factor of 10 when the solve fails, returns a non-finite step or one that is not a descent
    direction (until it would reach ``1``, beyond
    which the Cauchy step alone is used), and lowered after every accepted step. Directions
    of non-positive curvature take the steepest-descent step to the trust-region boundary.

    With ``dogleg_type="subspace"`` the trial step minimises the model over the
    two-dimensional subspace spanned by the gradient and the Gauss-Newton step, inside the
    trust region (Ceres's ``SUBSPACE_DOGLEG``): it needs two extra products with ``H`` and the
    roots of a quartic, and predicts a larger decrease than the traditional step at the same
    radius.

    With ``region="box"``, traditional dogleg uses ``max(abs(s)) <= radius`` intersected
    with ``bounds - x``. Fixed coordinates, and coordinates on a bound whose gradient
    points out of the box, are pinned: their rows of ``H`` and entries of ``g`` are zeroed
    (with a diagonal entry), so the linear solver sees ``H`` at full size and layout.
    Trial points can land exactly on a bound. This
    mode accepts a trial only if its loss strictly decreases; when that loss came from
    ``value_fun``, the system evaluated at the accepted point may give a loss up to the
    rounding noise, ``8 * eps * |loss|``, above the previous one (another code path), the
    allowance that a small step of the ellipsoid also has. It
    expands the radius only for a successful step that reaches at least 90% of it, and
    checks the projected gradient for stationarity. Its estimate of the distance to the
    minimiser is the Gauss-Newton step on the free coordinates projected onto the bounds
    (not the dog-leg path, which stops at the first bound that it meets). After a
    rejection, it reports ``feasible dogleg step below working precision`` when that
    projected step leaves the point unmoved, or the model predicts a change below the
    rounding noise for it and the rejected value has not measurably increased. The rule for a
    collapsed trust region below (``predicted decrease below rounding noise``) applies only to
    a trial step that reaches at least 90% of the radius, not to one cut short by a bound.

    With ``bounds`` in the ellipsoid (the default region), the step is Ceres Solver's for a bounded problem: the
    dog-leg step ``s`` of the region above (traditional or subspace, either ``damping``), followed by a projected
    line search along ``a -> P(x + a s)``, where ``P`` clips to the bounds. The line search is Ceres's Armijo search
    with quadratic interpolation: it starts from ``a = 1``, accepts a point whose loss is at most
    ``loss + 1e-4 * a * g^T s`` (and strictly below ``loss``), and otherwise tries the minimiser of the quadratic
    through the loss and slope at ``0`` and the loss at ``a``, kept within ``[1e-3 a, 0.6 a]``, up to
    ``max_line_search_iter`` evaluations in all. It stops, without evaluating, at a point that the model predicts
    to change the loss by less than the rounding noise, ``8 * eps * |loss|``, or that rounding does not tell apart
    from the last one. The first point is evaluated as any first trial (see ``first_trial``), the others as
    value-only trials, so a line search costs ``n_fun`` (or, without a ``value_fun``, ``n_system``) evaluations and
    no linear solve, within one iteration. The point that the search ends at is accepted if it also passes the gain
    ratio test of the step actually taken, ``P(x + a s) - x``; the radius follows the gain ratio against the
    prediction for the unprojected step ``s``, as in Ceres. ``max_line_search_iter=0`` skips the line search, as in
    Ceres: the trial is ``P(x + s)``, judged by its gain ratio alone.

    Ceres's own source calls this search "not terribly effective"; four departures from it make it reliable here.
    The coordinates that are fixed, or on a bound with the gradient pointing out of the box, are pinned, as in the
    rectangular region: otherwise the projected path need not go downhill. So are those on a bound whose
    Gauss-Newton step points out of the box, with a second linear solve: otherwise the projection clips them at
    every step, and the rest of the step no longer fits. After a trial that a bound cut fails, the next one stops
    at the first bound along ``s`` rather than backtracking along the projected path, which from near a bound only
    creeps towards it. And after a rejection the radius becomes the step that the search would have tried next,
    ``a' |D s|`` with ``a'`` in ``[1e-3 a, 0.6 a]``, rather than half the radius (which
    ``max_line_search_iter=0`` keeps). As in the rectangular region, a
    trial is accepted only if its loss strictly decreases (up to the rounding noise for the system evaluated after
    ``value_fun``), the stationarity test uses the projected gradient, the distance estimate is the Gauss-Newton
    step projected onto the bounds, a trial cut by a bound does not trigger ``predicted decrease below rounding
    noise``, and a rejection can end the run with ``feasible dogleg step below working precision``.

    Bounds, in either region, do not combine with a ``manifold``, except plain vectors (:class:`piazzi.Euclidean`) and
    the rescaling that ``x_scale`` makes of them (:func:`piazzi.least_squares`): ``x`` then stays in its own units,
    where the bounds are, and the step, the gaps to the bounds and the projected gradient are in the scaled
    coordinates, so the run takes the steps of the rescaled problem with the bounds divided by the scale
    (``x_scale="jac"`` included). A coordinate whose scaled step reaches a bound lands on it exactly.

    ``gtol``, ``ftol`` and ``xtol`` (all off by default) add the stopping rules of the same names, with the
    messages ``gradient below gtol``, ``function change below ftol`` and, as for ``step_tol``,
    ``step below step_tol``. Both step tolerances use the Gauss-Newton step or, with bounds, the Gauss-Newton step
    projected onto the bounds.

    In the ellipsoid, the run stops as converged when the Gauss-Newton step from the current
    point is below ``step_tol`` (max-norm) and a step is accepted; when the gradient is exactly zero; or when
    a trial fails and either the Gauss-Newton step leaves ``x`` unmoved (every entry within 64
    units in the last place of its scale) or the model predicts less than the rounding noise,
    ``8 * eps * |loss|``, for it. These are the rules of :func:`piazzi.gauss_newton`, with the
    Gauss-Newton step as the estimate of the distance to the minimiser;
    they end a float32 run at its minimiser. A Gauss-Newton step with a ridge above ``1e-3`` is
    no such estimate and ends no run. Where the Gauss-Newton step is no distance estimate at
    all (a singular ``H`` at the minimiser, for example ``r = x^2 + 5``), the trust region
    collapses instead, and a trial step below ``step_tol`` with a predicted decrease below the
    rounding noise, whose value did not measurably rise, ends the run as converged (message
    ``predicted decrease below rounding noise``): no step at that scale can improve the loss.
    The rounding of a loss can exceed that bound by orders of magnitude (each residual the difference of much larger
    terms): then the rejected trials measure it. Two Cauchy steps cut at the radius, below ``step_tol``, that the model
    predicts to change the loss by at most ``8 * eps * |loss|``, whose loss rose by more, and the shorter of which rose
    at least twice as much per unit length, show rises that no loss smooth at that scale gives (along a ray, a
    quadratic's rise per unit length falls as the step shrinks, and a kink's stays): the smaller of the two measures
    the rounding, and a Gauss-Newton step (with the ridge above) predicting a decrease of at most that ends the run as
    converged (``predicted decrease below measured rounding noise``).
    A trial with a non-finite value, of ``value_fun`` or of the full system that follows it, is never accepted, and a
    non-finite value at ``x0`` stops the run at once.

    ``H`` may be a sparse COO or CSR tensor, as for :func:`piazzi.gauss_newton`.

    Args:
        system (Callable): ``system(x) -> model``, a :class:`piazzi.LocalQuadraticModel`, or the
            tuple ``(loss, g, H)`` (``(loss, g, H, aux)`` with ``has_aux=True``), as for
            :func:`piazzi.gauss_newton`. A Jacobian model is turned into its normal equations at
            once, since dog-leg works on ``H``. ``H`` should be positive semi-definite for the
            trust-region guarantees; an indefinite ``H`` is tolerated.
        x0 (Tensor): starting point, of any shape. ``n`` is its number of elements, or the
            tangent size of ``manifold``.

    Keyword Args:
        dogleg_type (str, optional): ``"traditional"`` (the path through the Cauchy and
            Gauss-Newton points) or ``"subspace"`` (the minimiser of the model in their span).
            Default: ``"traditional"``
        region (str, optional): ``"ellipsoid"`` or ``"box"``. A box requires traditional
            dogleg, identity damping and Euclidean coordinates (``x_scale`` allowed). Default: ``"ellipsoid"``
        bounds (tuple or Tensor, optional): a ``(lb, ub)`` pair of scalars or tensors of the shape of ``x0``, or
            ``(n, 2)`` tensor of pairs. Use ``-inf`` and ``inf`` for missing sides. ``x0`` must be feasible; equal
            endpoints fix a coordinate. In the ellipsoid, the step is projected onto them with a line search (see
            above); not with a ``manifold`` other than that of ``x_scale``. Default: ``None``
        has_aux (bool, optional): whether ``system`` also returns an auxiliary output (any
            tree of tensors), returned detached in ``result.aux`` and ``info.aux``.
            Default: ``False``
        manifold (Manifold, optional): keeps ``x`` on a manifold such as
            :class:`piazzi.SE3`; ``g`` and ``H`` are in tangent coordinates and the trust
            region bounds the tangent step. Default: ``None``
        value_fun (Callable, optional): a cheaper ``value_fun(x) -> loss`` (or
            ``(loss, aux)``) for the trial points that are only compared (counted in ``n_fun``).
            Default: ``None``, which evaluates the whole ``system`` at such a point (counted in
            ``n_system``) and keeps its result, so that a trial that is accepted is not evaluated
            again.
        max_iter (int, optional): maximum number of iterations, accepted or rejected.
            Default: ``100``
        step_tol (float, optional): max-norm of the Gauss-Newton step (in box mode, projected onto
            the bounds) below which an accepted step ends the run as converged. Default: ``1e-5``
        ftol (float, optional): stop, as converged, after an accepted step that changes the loss by
            at most ``ftol * max(|f_old|, |f_new|)`` (Ceres's ``function_tolerance``).
            Default: ``0.0``, which is off.
        gtol (float, optional): stop, as converged, once the max-norm of the gradient (in tangent
            coordinates on a manifold) is at most ``gtol``, checked at every point including ``x0``.
            A gradient that is exactly zero always stops the run. Default: ``0.0``
        xtol (float, optional): like ``step_tol`` but relative: the same distance estimate also counts as
            below tolerance when the 2-norm of the change of ``x`` along it is at most
            ``xtol * (xtol + |x|)``. The norms are those of the stored point: on a manifold, of the
            change of its entries, not of the tangent step. Default: ``0.0``
        initial_radius (float, optional): initial trust-region radius, in the units of ``x``
            (of ``D s`` with ``damping="marquardt"``). Default: ``1.0``
        max_radius (float, optional): largest trust-region radius. Default: ``1e16``
        min_gain (float, optional): smallest gain ratio of an accepted step (Ceres's
            ``min_relative_decrease``). Default: ``1e-3``
        max_rejections (int, optional): stop after this many rejected trials in a row.
            Default: ``20``
        first_trial (str, optional): what the first trial from a linearisation evaluates:
            ``"system"`` (the full system), ``"value"`` (the value only) or ``"auto"`` (see
            above). Default: ``"auto"``
        max_line_search_iter (int, optional): most evaluations of the projected line search, with ``bounds`` in
            the ellipsoid; ``0`` takes the projected trial without one (Ceres's
            ``max_num_line_search_step_size_iterations``). Default: ``20``
        damping (str, optional): ``"identity"`` (``D = I``) or ``"marquardt"``
            (``D = sqrt(diag(H))``). Default: ``"identity"``
        solve_dtype (torch.dtype, optional): dtype of the linear solve.
            Default: ``torch.float64``
        solve_device (str or torch.device, optional): device of the linear solve.
            Default: ``"cpu"``
        linear_solver (LinearSolver or str, optional): ``solver(model, damping) -> d``, as for
            :func:`piazzi.gauss_newton`. The Gauss-Newton step should be accurate, so use an
            exact solver (the default for a dense ``H``) or a tight ``tol`` for
            :func:`piazzi.cg_solver`. Default: ``None``
        callback (Callable, optional): called with an :class:`piazzi.IterationInfo` after
            every iteration, accepted or not; returning ``True`` stops the run.
            Default: ``None``
        verbose (bool or int, optional): print a table of the run's progress with
            :func:`piazzi.print_progress`. Default: ``False``

    Returns:
        OptimizeResult: as for :func:`piazzi.gauss_newton`.

    See Also:
        - :func:`piazzi.gauss_newton`: Gauss-Newton and Levenberg-Marquardt on the same systems.
        - :func:`piazzi.least_squares`: the high-level interface, which runs this method with
          ``method="dogleg"``.
        - :func:`piazzi.least_squares_batched` and :func:`piazzi.least_squares_system_batched`: many independent
          problems, each running this method, with ``method="dogleg"``.

    Example::

        >>> t = torch.linspace(0, 1, 20, dtype=torch.float64)
        >>> y = 2 * torch.exp(-3 * t)
        >>> system = piazzi.residual_model(lambda p: p[0] * torch.exp(-p[1] * t) - y)
        >>> res = piazzi.dogleg(system, torch.tensor([1.0, 1.0], dtype=torch.float64))
        >>> res.converged, torch.allclose(res.x, torch.tensor([2.0, 3.0], dtype=torch.float64))
        (True, True)
    """
    check_choice("region", region, ("ellipsoid", "box"))
    box_region = region == "box"
    # A manifold that only rescales plain vectors (x_scale) keeps x, where the bounds are: it scales the step alone.
    curved = manifold is not None and not rescales_vectors(manifold)
    if box_region and (dogleg_type != "traditional" or damping != "identity" or curved):
        raise ValueError("region='box' requires traditional dogleg, identity damping and Euclidean coordinates")
    if bounds is not None:
        check_bounds_manifold(manifold)
    check_integer("max_line_search_iter", max_line_search_iter, 0)
    check_choice("dogleg_type", dogleg_type, ("traditional", "subspace"))
    check_choice("damping", damping, ("identity", "marquardt"))
    check_choice("first_trial", first_trial, ("auto", "system", "value"))
    if not (initial_radius > 0 and max_radius > 0):
        raise ValueError("initial_radius and max_radius must be positive")
    check_tolerances(ftol, gtol, xtol)
    progress = progress_handler(verbose)
    linear_solver = resolve_linear_solver(linear_solver)
    x, shape = check_x0(x0, manifold)
    # Bounds in the rectangular region (where the region has them even without bounds) or in the ellipsoid.
    bounded = box_region or bounds is not None
    projected = bounded and not box_region  # the ellipsoid with bounds: Ceres's projected line search
    limits = feasible_bounds((None, None) if bounds is None else bounds, x, shape) if bounded else None
    run = RunReport(shape, callback, "dogleg", progress)
    evaluator = SystemEvaluator(
        system, value_fun, run, has_aux=has_aux, solve_device=solve_device, solve_dtype=solve_dtype, require_h="dogleg"
    )

    def host(t):
        """``t`` on the solve device in the solve dtype, where the box-mode step and its bounds are computed."""
        return transfer(t, solve_device, solve_dtype)

    def predicted_decrease(gc, product, d):
        return -(torch.dot(gc, d) + 0.5 * torch.dot(d, product(d))).item()

    def solve(mc, ridge):
        return mc._solve(ridge, linear_solver, report_iterations=run.counts.count_linear)

    mu_state = [MIN_MU]  # the ridge: lowered on acceptance, raised on a failed solve

    class Model:
        """What one linearisation gives, reused by every trial of the iteration."""

        def __init__(self, mc, free=None):
            Hc, gc = mc.H, mc.g
            self.mc = mc  # the unpinned model: its products are those of hess_scaled
            product = mc.matvec  # through the cached CSR copy of H
            if free is not None:  # box mode: the active and fixed coordinates do not move
                Hc, gc, pinned_diag = pin_coordinates(Hc, gc, free, mc.diag())
                mc = LocalQuadraticModel(mc.loss, gc, Hc, mc.aux)
                # The pinned H is used for two products only: not worth a CSR copy of its own for each linearisation.
                product = lambda v: matvec(Hc, v)  # noqa: E731
                mc._cache["diag"] = pinned_diag  # what mc.diag() would compute, by another pass over Hc
            ridge_unit, self.scale = ridge_units(mc.diag(), damping == "marquardt")  # in box mode, of the pinned model
            self.gs = gc / self.scale
            u = self.gs / self.scale
            self.alpha = float(
                cauchy_length(num(torch.dot(self.gs, self.gs).item()), num(torch.dot(u, product(u)).item()))
            )
            self.gn = self.gn_pred = self.gns = None
            self.case: int | None = None  # the dog-leg case of the last step(), None for a subspace step
            self.mu_used = math.inf
            while mu_state[0] < MAX_MU:
                d = solve(mc, mu_state[0] * ridge_unit)
                if free is not None:  # exactly zero, as an iterative solver may leave rounding there
                    d = torch.where(free, d, torch.zeros_like(d))
                if all_finite(d) and torch.dot(gc, d).item() < 0:
                    self.gn, self.mu_used = d, mu_state[0]
                    self.gns = d * self.scale
                    self.gn_pred = predicted_decrease(gc, product, d)
                    break
                mu_state[0] = ridge_after_failure(mu_state[0])
            self.subspace = None

        def box_step(self, radius, lower, upper):
            """The dog-leg step in the rectangular trust region intersected with the bounds."""
            step = _box_step(self.gs, self.gns, self.alpha, lower.clamp_min(-radius), upper.clamp_max(radius))
            return step, step.abs().max().item()

        def distance_step(self):
            """The Gauss-Newton step if its ridge is light enough to estimate the distance to the minimiser."""
            return self.gn if self.mu_used <= MAX_DISTANCE_MU else None

        def box_distance_step(self, state: Box | None):
            """The Gauss-Newton step projected onto the bounds: the distance estimate of the rectangular region.

            Not the dog-leg path: it stops at the first face that it meets, so from just inside a bound it is as short
            as the gap to that bound, however far the minimiser is along the other coordinates.
            """
            d = self.distance_step()
            if d is None:
                return None
            assert state is not None  # set with each new model when bounded
            return state.cut(d)

        def hess_scaled(self, v):
            return self.mc.matvec(v / self.scale) / self.scale

        def step(self, radius):
            """Trial step in ``x`` coordinates and its norm in scaled coordinates."""
            ss, self.case = None, None
            if dogleg_type == "subspace" and self.gns is not None:
                if self.gns.norm().item() <= radius:
                    ss, self.case = self.gns, GAUSS_NEWTON
                else:
                    if self.subspace is None:
                        self.subspace = Subspace(self.gs, self.gns, self.hess_scaled)
                    ss = self.subspace.step(self.gs, radius)
            if ss is None:
                ss, self.case = _traditional_step(self.gs, self.gns, self.alpha, radius)
            return ss / self.scale, ss.norm().item()

        @property
        def took_gn(self) -> bool:
            """Whether the last step() was the Gauss-Newton step itself, inside the region.

            Told by the case, not by comparing the tensors: ss / scale need not equal gn to the last bit with Marquardt
            damping.
            """
            return self.case == GAUSS_NEWTON

        def steepest_step(self, radius):
            """The Cauchy step, cut at the trust-region boundary: a descent direction whatever the curvature."""
            ss, _ = _traditional_step(self.gs, None, self.alpha, radius)
            return ss / self.scale, ss.norm().item()

    class DoglegStrategy:
        """The dog-leg step and its trust radius, for the loop of :func:`piazzi._trust_region.trust_region`."""

        def __init__(self):
            self.radius = min(initial_radius, max_radius)
            self.step_norm = 0.0  # the norm of the last step in scaled coordinates
            self.gn_unmoved: bool | None = None  # whether the Gauss-Newton step leaves x unmoved, once asked
            self.x = torch.empty(0)
            self.mc: LocalQuadraticModel | None = None
            self.model: Model | None = None
            self.box: Box | None = None
            # What the rejected trials from the current point measured (noise_after_rejection).
            self.noise = NO_MEASURE

        def start(self, mc):
            pass

        def linearise(self, x, mc, box, free, g_max):
            model = Model(mc, free)
            if projected and model.gn is not None:
                # A coordinate on a bound whose Gauss-Newton step points out of the box is clipped at every step of
                # the line search, and the rest of the step, solved with it free, no longer fits: pin it as well and
                # solve again, so that the step stays in the face (one more linear solve, no evaluation). Without
                # this, MGH 18 with bounds took over 500 iterations of tiny steps along its three active bounds.
                assert box is not None  # set with each new model when bounded
                blocked = box.blocked(model.gn)
                if bool(blocked.any()):
                    free = ~blocked if free is None else free & ~blocked
                    model = Model(mc, free)
            self.x, self.mc, self.box, self.model, self.gn_unmoved = x, mc, box, model, None

        def compute_step(self, first):
            model, radius, x, box = self.model, self.radius, self.x, self.box
            assert model is not None and self.mc is not None  # set by linearise
            if not bounded:
                s, self.step_norm = model.step(radius)
                return Step(s)
            if projected:
                path, self.step_norm = model.step(radius)  # zero along the pinned coordinates
                if not torch.dot(self.mc.g, path).item() < 0:
                    # An indefinite H can predict a decrease uphill; the line search needs to go down.
                    path, self.step_norm = model.steepest_step(radius)
                return Step(path)
            assert limits is not None and box is not None  # box is set with each new model
            lb, ub = limits
            lower_step, upper_step = box.lower, box.upper
            s, self.step_norm = model.box_step(radius, lower_step, upper_step)
            x_new = (x + transfer(box.to_ambient(s), x.device, x.dtype)).clamp(lb, ub)
            # Subtracting and adding back can round off the endpoint; retain exact active bounds.
            x_new = torch.where((s == lower_step).to(x.device), lb, x_new)
            x_new = torch.where((s == upper_step).to(x.device), ub, x_new)
            s = box.to_tangent(host(x_new) - box.point)
            return Step(s, x=x_new, s=s)

        def step_invalid(self, give_up):
            raise AssertionError("dogleg falls back to the Cauchy step: its step is never invalid")

        def stalled(self, trial: Trial) -> bool:
            """No measurable decrease from a trial step below step_tol: no step at that scale can improve the loss.

            This ends runs whose Gauss-Newton step is no distance estimate (a singular H at the minimiser), where the
            trust region collapses instead. In the box, only a step that the radius limits shows the collapse: a step
            cut short by a bound just ahead is small whatever the distance to the minimiser. In the bounded ellipsoid,
            likewise, only a trial that no bound cut.
            """
            return (
                (not box_region or self.step_norm >= BOX_RADIUS_HIT * self.radius)
                and not trial.clipped
                and bool(
                    trial_stalled(
                        flag(trial.small),
                        num(trial.fn_tested),
                        num(trial.pred),
                        num(rounding_noise(trial.f_val, trial.dtype)),
                    )
                )
            )

        def step_accepted(self, trial):
            stalled = self.stalled(trial)
            model, x = self.model, self.x
            assert model is not None  # set by linearise
            may_expand = not box_region or self.step_norm >= BOX_RADIUS_HIT * self.radius
            self.radius = float(
                radius_after_accept(
                    num(self.radius), num(trial.rho_path), num(self.step_norm), max_radius, flag(may_expand)
                )
            )
            mu_state[0] = float(ridge_after_accept(num(mu_state[0])))
            self.noise = NO_MEASURE  # a new point
            # A radius-limited step cannot establish proximity to the minimiser.
            distance = model.box_distance_step(self.box) if bounded else model.distance_step()
            converged = distance is not None and step_small(distance, x, manifold, step_tol, xtol)
            return converged, "predicted decrease below rounding noise" if stalled else None

        def step_rejected(self, trial):
            stalled = self.stalled(trial)
            model, x, mc, fn, f_val = self.model, self.x, self.mc, trial.fn, trial.f_val
            assert model is not None and mc is not None  # set by linearise
            if trial.searched:
                # The step that the line search would try next, from the losses it measured: a loss that rose far
                # above the prediction shrinks the radius by up to 1000 rather than 2. Halving took more than the 20
                # rejections allowed to come down from x = 3e-14 on r = x^2 + 5, where the Gauss-Newton model misses
                # the curvature and every trial at the radius raised the loss measurably.
                self.radius = ceres_step(trial.a, f_val, trial.slope, fn) * self.step_norm
            else:
                # A rejected Gauss-Newton step inside the region is skipped past, not repeated (radius_after_reject).
                inside = not trial.clipped and model.took_gn
                stationary = (
                    not bounded
                    and model.distance_step() is not None
                    and model.gn_pred is not None
                    and bool(model_stationary(num(model.gn_pred), num(fn), num(f_val), trial.dtype))
                )
                self.radius = float(
                    radius_after_reject(num(self.radius), flag(inside), num(self.step_norm), flag(stationary))
                )
            if not stalled and bounded and math.isfinite(fn):
                assert limits is not None and self.box is not None  # set with each new model when bounded
                full_step = model.box_distance_step(self.box)
                if full_step is not None:
                    full_point = (x + transfer(self.box.to_ambient(full_step), x.device, x.dtype)).clamp(*limits)
                    full_pred = predicted_decrease(mc.g, mc.matvec, full_step)
                    if unmoved(manifold, x, full_point) or bool(
                        below_noise(num(abs(full_pred)), num(fn), num(f_val), trial.dtype)
                    ):
                        return True, (True, FEASIBLE_VERDICT)
            if not bounded and model.case == CAUCHY_CUT:  # the trial's step is read for a cut only: a device read
                step_max = trial.s.abs().max().item()
                noise = rounding_noise(f_val, trial.dtype)
                measure = noise_after_rejection(
                    tuple(num(v) for v in self.noise),
                    flag(True),
                    num(self.step_norm),
                    num(step_max),
                    step_tol,
                    num(trial.pred),
                    num(fn),
                    num(f_val),
                    num(noise),
                )
                self.noise = tuple(float(v) for v in measure)
            d_gn = None if bounded else model.distance_step()
            measured = d_gn is not None and math.isfinite(fn)
            gn_unmoved, gn_small = False, False
            if measured:
                assert d_gn is not None and model.gn_pred is not None  # set with the Gauss-Newton step that d_gn is
                if self.gn_unmoved is None:
                    gn_x = retract(manifold, x, transfer(d_gn, x.device, x.dtype))
                    self.gn_unmoved = unmoved(manifold, x, gn_x)
                gn_unmoved = self.gn_unmoved
            # The last verdict: the trial was the Gauss-Newton step itself, inside the region, and that step, the
            # estimate of the distance to the minimiser, is below step_tol: the evidence that ends a run after an
            # accepted step, here at the current point, which is checked. Without it, every later trial was the same
            # point (it lies inside the shrinking radius) and the run spent max_rejections there: at a float64
            # minimiser whose Gauss-Newton step (1e-9) raised the loss by 2.8e-18 against a noise of 2.6e-18 and a
            # prediction of 3.3e-18, "too many rejected steps in a row", unconverged.
            gn_trial = not trial.clipped and model.took_gn
            # Read only for a rejected Gauss-Newton trial: not worth a device read (and with xtol, a retraction) else.
            if measured and gn_trial:
                assert d_gn is not None  # measured
                gn_small = step_small(d_gn, x, manifold, step_tol, xtol)
            gn_pred = model.gn_pred if model.gn_pred is not None else 0.0
            code = int(
                rejection_verdict(
                    flag(stalled),
                    flag(measured),
                    flag(bool(gn_unmoved)),
                    num(gn_pred),
                    flag(gn_trial),
                    flag(gn_small),
                    num(fn),
                    num(f_val),
                    trial.dtype,
                    num(self.noise[0]),
                )
            )
            return True, ((True, REJECTION_VERDICTS[code]) if code else None)

    return (
        yield from trust_region(
            DoglegStrategy(),
            run,
            evaluator,
            x,
            manifold=manifold,
            limits=limits,
            projected=projected,
            max_iter=max_iter,
            max_rejections=max_rejections,
            max_line_search_iter=max_line_search_iter,
            first_trial=first_trial,
            min_gain=min_gain,
            step_tol=step_tol,
            ftol=ftol,
            gtol=gtol,
            monotone=False,
            solve_device=solve_device,
            solve_dtype=solve_dtype,
        )
    )


@dataclass
class _PhaseRadius:
    """Each problem's dog-leg state.

    The trust radius, the ridge of the Gauss-Newton solve, and what the first trial from a linearisation evaluates;
    what the current linearisation gives (the scaling, the scaled gradient and its norm, the Cauchy step length, the
    Gauss-Newton step, scaled too, with its norm, predicted decrease and ridge); and the last trial step's scaled norm
    and its case (:func:`dogleg_case`); and what the rejected trials from the current point measured
    (:func:`noise_after_rejection`).
    """

    radius: torch.Tensor
    mu: torch.Tensor
    full_first: torch.Tensor
    scale: torch.Tensor  # (B, n), on the solve side, as are gs, gn and gns
    gs: torch.Tensor
    g_norm: torch.Tensor
    alpha: torch.Tensor
    has_gn: torch.Tensor
    gn: torch.Tensor
    gns: torch.Tensor
    gn_norm: torch.Tensor
    gn_pred: torch.Tensor
    mu_used: torch.Tensor
    step_norm: torch.Tensor
    case: torch.Tensor
    noise: tuple[torch.Tensor, torch.Tensor, torch.Tensor]


class DoglegPhases(TrustRegionPhases):
    """Dog-leg as vectorised phases (:class:`piazzi._batch_driver.PhaseProgram`), in both regions and with bounds.

    The strategy of :func:`piazzi.dogleg` in the loop of :class:`piazzi._trust_region_phases.TrustRegionPhases`: at
    each new point, the scaling, the Cauchy step and the Gauss-Newton step (batched LU solves, with the ridge raised
    where a solve gives no descent step; with bounds, solved again where a bound blocks a coordinate of the step); for
    each trial, the path through the Cauchy and Gauss-Newton points cut at the radius (:func:`boundary_stride`) or at
    the rectangular region (:func:`_box_steps`), or the subspace step (:func:`piazzi._trust_region.subspace_rows`),
    with no new solve after a rejection; the radius and ridge updates
    (:func:`radius_after_accept`, :func:`radius_after_reject`, :func:`ridge_after_accept`); value-only trials and
    ``first_trial``; and the stops after an accepted step (the Gauss-Newton step below ``step_tol`` or ``xtol``,
    :func:`trial_stalled`) and after a rejected one (:func:`rejection_verdict`). The rules of the step are those of a
    single run (:func:`ridge_units`, :func:`cauchy_length`, :func:`ridge_after_failure`, :func:`dogleg_case`). Every
    rule is here: no problem is handed to its generator. A singular solve raises, as in a single run.

    ``settings`` are the keyword arguments of :func:`piazzi.dogleg` with their defaults.
    """

    # The options of piazzi.dogleg that the phases implement: any other (a linear solver other than the dense one)
    # runs the generators.
    OPTIONS = frozenset(
        {
            "dogleg_type",
            "region",
            "max_iter",
            "step_tol",
            "ftol",
            "gtol",
            "xtol",
            "initial_radius",
            "max_radius",
            "min_gain",
            "max_rejections",
            "first_trial",
            "max_line_search_iter",
            "damping",
        }
    )
    VERDICTS: ClassVar[dict[int, str]] = {**REJECTION_VERDICTS, FEASIBLE: FEASIBLE_VERDICT}

    def __init__(self, driver, x: torch.Tensor, *, settings: dict[str, Any], bounds=None, **kwargs):
        self.box_region = settings["region"] == "box"
        if self.box_region and bounds is None:  # the rectangular region is a box of infinite bounds
            bounds = torch.full_like(x, -math.inf), torch.full_like(x, math.inf)
        super().__init__(
            driver,
            x,
            settings=settings,
            min_gain=settings["min_gain"],
            bounds=bounds,
            projected=bounds is not None and not self.box_region,
            **kwargs,
        )
        self.subspace = settings["dogleg_type"] == "subspace"
        self.initial_radius, self.max_radius = settings["initial_radius"], settings["max_radius"]
        self.first_trial, self.marquardt = settings["first_trial"], settings["damping"] == "marquardt"
        batch, g, f64 = x.shape[0], self.point.g, torch.float64
        self.state = _PhaseRadius(
            radius=torch.zeros(batch, dtype=f64, device="cpu"),
            mu=torch.full((batch,), MIN_MU, dtype=f64, device="cpu"),
            full_first=torch.full((batch,), self.first_trial != "value", device="cpu"),
            scale=torch.ones_like(g),
            gs=torch.zeros_like(g),
            g_norm=torch.zeros(batch, dtype=f64, device="cpu"),
            alpha=torch.zeros(batch, dtype=f64, device="cpu"),
            has_gn=torch.zeros(batch, dtype=torch.bool, device="cpu"),
            gn=torch.zeros_like(g),
            gns=torch.zeros_like(g),
            gn_norm=torch.zeros(batch, dtype=f64, device="cpu"),
            gn_pred=torch.zeros(batch, dtype=f64, device="cpu"),
            mu_used=torch.full((batch,), math.inf, dtype=f64, device="cpu"),
            step_norm=torch.zeros(batch, dtype=f64, device="cpu"),
            case=torch.full(
                (batch,), -1, dtype=torch.long, device="cpu"
            ),  # no step yet, or a subspace step: no case of dogleg_case
            noise=(
                torch.zeros(batch, dtype=f64, device="cpu"),
                torch.zeros(batch, dtype=f64, device="cpu"),
                torch.zeros(batch, dtype=f64, device="cpu"),
            ),
        )

    def _initial(self, rows):
        rows.put(self.state.radius, min(self.initial_radius, self.max_radius))

    def _steps(self, rows, fresh):
        self._linearise(fresh)
        if self.projected and len(fresh):
            # A coordinate on a bound whose Gauss-Newton step points out of the box is pinned as well, and the model
            # made again, so that the step stays in the face.
            assert self.box is not None  # the loop projects onto bounds
            blocked = self.box.blocked(fresh, fresh.take(self.state.gn))
            again = blocked.any(-1).cpu()
            if bool(again.any()):
                at = fresh.where(again)
                at.put(self.box.free, at.take(self.box.free) & ~blocked[again.to(blocked.device)])
                self._linearise(at)
        solved = torch.ones(len(rows), dtype=torch.bool, device="cpu")
        if self.box_region:
            return solved, *self._box_trial(rows)
        st = self.state
        ss, case = self._path(rows, rows.take(st.has_gn))
        if self.subspace:
            # The subspace step where the Gauss-Newton step does not fit, and a traditional one where it fails.
            cut = rows.take(st.has_gn) & ~(rows.take(st.gn_norm) <= rows.take(st.radius))
            if bool(cut.any()):
                at, on = rows.where(cut), cut.to(ss.device)
                H, scale = at.take(self.point.H), at.take(st.scale)
                steps, found = subspace_rows(
                    at.take(st.gs), at.take(st.gns), lambda v: self._product(H, v / scale) / scale, at.take(st.radius)
                )
                ss[on] = torch.where(found.to(ss.device)[:, None], steps, ss[on])
                case[cut] = torch.where(found, -1, case[cut])
        d = ss / rows.take(st.scale)
        if self.projected:
            # An indefinite H can predict a decrease uphill; the line search needs to go down.
            uphill = ~(self._dot(rows.take(self.point.g), d) < 0)
            if bool(uphill.any()):
                at, on = rows.where(uphill), uphill.to(ss.device)
                ss[on] = self._path(at, torch.zeros(len(at), dtype=torch.bool, device="cpu"))[0]
                d[on] = ss[on] / at.take(st.scale)
        rows.put(st.step_norm, lane(torch.linalg.vector_norm(ss, dim=-1)))
        rows.put(st.case, case)
        return solved, d, None

    def _path(self, rows, has_gn: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Each problem's traditional step in scaled coordinates, and its case (``_traditional_step``)."""
        st = self.state
        radius, gs, gns = rows.take(st.radius), rows.take(st.gs), rows.take(st.gns)
        alpha, g_norm = rows.take(st.alpha), rows.take(st.g_norm)
        case = dogleg_case(has_gn, rows.take(st.gn_norm), alpha, g_norm, radius)
        a = per_row(-alpha, gs) * gs  # the Cauchy point
        ba = gns - a
        beta = boundary_stride(self._dot(a, ba), self._dot(ba, ba), self._dot(a, a), radius)
        steps = {GAUSS_NEWTON: gns, CAUCHY_CUT: per_row(-(radius / g_norm), gs) * gs, CAUCHY_POINT: a}
        ss = a + per_row(beta, gs) * ba  # SEGMENT
        for which, step in steps.items():
            ss = torch.where((case == which).to(gs.device)[:, None], step, ss)
        return ss, case

    def _box_trial(self, rows) -> tuple[torch.Tensor, torch.Tensor]:
        """Each problem's step in the rectangular region intersected with the bounds, and the point that it gives."""
        st, box, x = self.state, self.box, rows.take(self.point.x)
        assert box is not None  # the region has bounds, if infinite ones
        lower, upper, radius = rows.take(box.lower), rows.take(box.upper), per_row(rows.take(st.radius), st.gs)
        limits = torch.maximum(lower, -radius), torch.minimum(upper, radius)
        d = _box_steps(rows.take(st.gs), rows.take(st.gns), rows.take(st.has_gn), rows.take(st.alpha), *limits)
        rows.put(st.step_norm, max_lane(d))
        rows.put(st.case, -1)
        x_new = box.clamped(rows, x, d)
        # Subtracting and adding back can round off the endpoint; retain exact active bounds.
        x_new = torch.where((d == lower).to(x.device), rows.take(box.lb), x_new)
        x_new = torch.where((d == upper).to(x.device), rows.take(box.ub), x_new)
        return box.step_to(rows, x_new), x_new

    def _linearise(self, fresh):
        """What each problem of ``fresh`` gets from its new model (``Model``). A singular solve raises."""
        if not len(fresh):
            return
        st = self.state
        g, H = self._pinned(fresh)
        ridge_unit, scale = ridge_units(H.diagonal(dim1=-2, dim2=-1), self.marquardt)
        gs = g / scale
        u = gs / scale
        alpha = cauchy_length(self._dot(gs, gs), self._dot(u, self._product(H, u)))
        # The Gauss-Newton step, the ridge raised where the solve gives no finite descent step, up to MAX_MU.
        mu, gn = fresh.take(st.mu), torch.zeros_like(g)
        has_gn = torch.zeros(len(fresh), dtype=torch.bool, device="cpu")
        mu_used = torch.full((len(fresh),), math.inf, dtype=torch.float64, device="cpu")
        pending = torch.ones_like(has_gn)
        while bool((active := pending & (mu < MAX_MU)).any()):
            on = active.to(g.device)
            ga, damped = g[on], H[on] + torch.diag_embed(per_row(mu[active], g) * ridge_unit[on])
            d, info = torch.linalg.solve_ex(damped, -ga)
            if bool(info.any()):
                j = int(info.nonzero()[0, 0])
                torch.linalg.solve(damped[j], -ga[j])  # raises, as in a single run
            if self.box is not None:
                d = torch.where(fresh.take(self.box.free)[on], d, 0.0)  # exactly zero
            ok = torch.isfinite(d).all(-1).cpu() & (self._dot(ga, d) < 0)
            idx = active.nonzero()[:, 0]
            gn[idx[ok].to(g.device)] = d[ok.to(g.device)]
            has_gn[idx[ok]], mu_used[idx[ok]] = True, mu[idx[ok]]
            failed = idx[~ok]
            mu[failed] = ridge_after_failure(mu[failed])
            pending[:] = False
            pending[failed] = True
        gns = gn * scale
        for name, value in (
            ("mu", mu),
            ("scale", scale),
            ("gs", gs),
            ("g_norm", lane(torch.linalg.vector_norm(gs, dim=-1))),
            ("alpha", alpha),
            ("has_gn", has_gn),
            ("gn", gn),
            ("gns", gns),
            ("gn_norm", lane(torch.linalg.vector_norm(gns, dim=-1))),
            ("gn_pred", self._predicted_decrease(g, H, gn)),
            ("mu_used", mu_used),
        ):
            fresh.put(getattr(st, name), value)

    def _first_full(self, rows):
        return rows.take(self.state.full_first)

    def _bet(self, rows, accepted):
        # Bet on the full system after a first trial that was accepted, else on the value.
        if self.first_trial == "auto":
            first = rows.take(self.rejected.rejections) == 0
            rows.where(first).put(self.state.full_first, accepted[first])

    def _accepted(self, rows, reply):
        st = self.state
        stalled = self._stalled(rows)
        radius, step_norm = rows.take(st.radius), rows.take(st.step_norm)
        may_expand = (step_norm >= BOX_RADIUS_HIT * radius) | (not self.box_region)
        rows.put(
            st.radius,
            radius_after_accept(radius, rows.take(self.trial.rho_path), step_norm, self.max_radius, may_expand),
        )
        rows.put(st.mu, ridge_after_accept(rows.take(st.mu)))
        for kept, value in zip(st.noise, NO_MEASURE, strict=True):  # a new point
            rows.put(kept, value)
        return self._is_distance(rows) & self._short(rows, self._feasible(rows, rows.take(st.gn))), stalled

    def _rejected(self, rows):
        st, t = self.state, self.trial
        fn, f_val, step_norm, radius = (
            rows.take(t.fn),
            rows.take(self.point.f_val),
            rows.take(st.step_norm),
            rows.take(st.radius),
        )
        case, distance, finite = rows.take(st.case), self._is_distance(rows), torch.isfinite(fn)
        counts, stalled = torch.ones(len(rows), dtype=torch.bool, device="cpu"), self._stalled(rows)
        inside = ~rows.take(t.clipped) & (case == GAUSS_NEWTON)
        if self.box is not None:
            after = radius_after_reject(radius, inside, step_norm)
            # After a line search, the step that it would try next, from the losses that it measured.
            searched = ceres_steps(rows.take(t.a), f_val, rows.take(t.slope), fn) * step_norm
            rows.put(st.radius, torch.where(rows.take(t.searched), searched, after))
            return counts, torch.where(stalled, 1, torch.where(self._feasible_small(rows) & distance, FEASIBLE, 0))
        gn_pred = rows.take(st.gn_pred)
        stationary = distance & model_stationary(gn_pred, fn, f_val, self.loss_dtype)
        rows.put(st.radius, radius_after_reject(radius, inside, step_norm, stationary))
        noise = noise_after_rejection(
            tuple(rows.take(kept) for kept in st.noise),
            case == CAUCHY_CUT,
            step_norm,
            rows.take(t.step_max),
            self.step_tol,
            rows.take(t.pred),
            fn,
            f_val,
            rounding_noise(f_val, self.loss_dtype),
        )
        for kept, value in zip(st.noise, noise, strict=True):
            rows.put(kept, value)
        x, gn = rows.take(self.point.x), rows.take(st.gn)
        gn_x = self._retract(rows, x, gn)
        code = rejection_verdict(
            stalled,
            distance & finite,
            unmoved(self.manifold, x, gn_x, batch=True),
            gn_pred,
            inside,
            self._step_small(x, max_lane(gn), gn_x),
            fn,
            f_val,
            self.loss_dtype,
            noise[0],
        )
        return counts, code

    def _feasible_small(self, rows) -> torch.Tensor:
        """With bounds, whether the feasible Gauss-Newton step is below the working precision, after a rejection."""
        assert self.box is not None
        fn, f_val, x = rows.take(self.trial.fn), rows.take(self.point.f_val), rows.take(self.point.x)
        step = self._feasible(rows, rows.take(self.state.gn))
        pred = self._predicted_decrease(*self._model(rows), step).abs()
        still = unmoved(self.manifold, x, self.box.clamped(rows, x, step), batch=True)
        return torch.isfinite(fn) & (still | below_noise(pred, fn, f_val, self.loss_dtype))

    def _stalled(self, rows) -> torch.Tensor:
        st, t = self.state, self.trial
        noise = rounding_noise(rows.take(self.point.f_val), self.loss_dtype)
        stalled = trial_stalled(rows.take(t.small), rows.take(t.fn_tested), rows.take(t.pred), noise)
        if self.box_region:  # only a step that the radius limits shows a collapsed region
            stalled &= rows.take(st.step_norm) >= BOX_RADIUS_HIT * rows.take(st.radius)
        return stalled & ~rows.take(t.clipped)

    def _is_distance(self, rows) -> torch.Tensor:
        """Whether each problem's Gauss-Newton step estimates the distance to the minimiser (``distance_step``)."""
        return rows.take(self.state.has_gn) & (rows.take(self.state.mu_used) <= MAX_DISTANCE_MU)
