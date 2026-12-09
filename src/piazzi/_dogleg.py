"""Powell's dog-leg trust-region method on user-supplied normal equations.

Modelled on Ceres Solver's ``DoglegStrategy`` (``internal/ceres/dogleg_strategy.cc``), with its
traditional (:func:`_traditional_step`) and subspace (:class:`_Subspace`) variants of the step.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass

import torch

from ._common import (
    Callback,
    IterationInfo,
    OptimizeResult,
    check_tolerances,
    check_x0,
    function_change_small,
    gradient_small,
    relative_step_small,
    retract,
    transfer,
    unmoved,
)
from ._lbfgsb import parse_bounds, projected_gradient_norm, step_in_box
from ._line_search import backtrack, quadratic_step
from ._linear_solvers import LinearSolver, resolve_linear_solver
from ._local_quadratic_model import LocalQuadraticModel
from ._manifolds import Manifold, coordinate_scale, rescales_vectors
from ._progress import with_progress
from ._sparse import all_finite, entries, is_sparse, matvec

__all__ = ["dogleg"]

# Ridge of the Gauss-Newton solve, relative to the curvature (Ceres: kMinMu, kMaxMu, and the factor 10).
MIN_MU = 1e-8
MAX_MU = 1.0
MU_FACTOR = 10.0
# Above this ridge the Gauss-Newton step no longer estimates the distance to the minimiser.
MAX_DISTANCE_MU = 1e-3
# Expand a rectangular region only if the step used nearly all of its radius.
BOX_RADIUS_HIT = 0.9
# The projected Armijo line search of the bounded ellipsoid (Ceres: line_search_sufficient_function_decrease,
# max_line_search_step_contraction and min_line_search_step_contraction): a trial step ``a`` that fails the sufficient
# decrease is followed by one in [1e-3 a, 0.6 a], the minimiser of the quadratic through the loss and slope at 0 and
# the loss at ``a``.
LS_SUFFICIENT_DECREASE = 1e-4
LS_MAX_CONTRACTION = 1e-3
LS_MIN_CONTRACTION = 0.6


def _pin(
    H: torch.Tensor, g: torch.Tensor, free: torch.Tensor, diag: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """``H``, ``g`` and ``diag(H)`` with the coordinates that are not free pinned: a zero step along them, at full size.

    Their rows and columns of ``H`` are zero but for a diagonal entry, and their entries of ``g`` are zero, so every
    step leaves them where they are. Removing them instead would change the layout that a structured linear solver
    relies on (the eliminated blocks of :func:`piazzi.schur_solver`). The diagonal entry is the largest free one, so
    that the floors and means relative to ``diag(H)`` are those of the free coordinates. A sparse ``H`` stays sparse.
    ``diag`` is ``diag(H)``, as the model caches it; the pinned diagonal is made from it, without a pass over ``H``.
    """
    pinned = ~free
    free_diag = diag[free].abs()
    pin = free_diag.max().item() if free_diag.numel() else 1.0
    pin = pin if pin > 0 else 1.0
    g = torch.where(pinned, torch.zeros_like(g), g)
    pinned_diag = torch.where(pinned, torch.full_like(diag, pin), diag)
    if not is_sparse(H):
        keep = (free[:, None] & free[None, :]).to(H.dtype)
        return H * keep + torch.diag(pinned.to(H.dtype) * pin), g, pinned_diag
    rows, cols, values = entries(H)
    keep = free[rows] & free[cols]
    where = pinned.nonzero().reshape(-1)
    indices = torch.cat((torch.stack((rows[keep], cols[keep])), torch.stack((where, where))), dim=1)
    values = torch.cat((values[keep], values.new_full((where.numel(),), pin)))
    return torch.sparse_coo_tensor(indices, values, H.shape, check_invariants=False).coalesce(), g, pinned_diag


def _bound_stride(start, direction, lower, upper):
    """The first nonnegative stride along a ray, and the faces that it reaches."""
    limit = torch.where(direction > 0, upper, lower)
    strides = torch.where(direction != 0, (limit - start) / direction, math.inf)
    stride = max(0.0, strides.min().item())
    return stride, strides == stride, limit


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


@dataclass
class _Trial:
    """The last point that the projected line search of the bounded ellipsoid evaluated.

    The point, its step on the solve side, whether a bound cut it, the model's predicted decrease, and what the
    evaluation gave (the model is ``None`` for a value-only one).
    """

    x: torch.Tensor
    s: torch.Tensor
    clipped: bool
    pred: float
    f: torch.Tensor
    aux: object
    model: LocalQuadraticModel | None


def _ceres_step(a, f0, slope, fa):
    """The step that the projected line search tries after the step ``a`` failed, with loss ``fa``.

    As Ceres's ``ArmijoLineSearch`` with quadratic interpolation: ``quadratic_step`` within ``[1e-3 a, 0.6 a]``, and
    half of ``a`` when ``fa`` is not finite (Ceres's invalid sample).
    """
    if not math.isfinite(fa):
        return 0.5 * a
    return quadratic_step(a, fa, f0, slope, (LS_MAX_CONTRACTION, LS_MIN_CONTRACTION))


def _traditional_step(gs, gns, alpha, radius):
    """The point where the path origin -> Cauchy point -> Gauss-Newton point leaves the ball of ``radius``.

    All vectors are in scaled coordinates (the trust region is a ball there). ``gns`` is the
    Gauss-Newton step or ``None``, ``alpha`` the Cauchy step length (``inf`` for a direction
    of non-positive curvature).
    """
    g_norm = gs.norm().item()
    if gns is not None:
        gn_norm = gns.norm().item()
        if gn_norm <= radius:  # case 1: the Gauss-Newton step is inside
            return gns
    if alpha * g_norm >= radius:  # case 2: the Cauchy point is outside (or beyond the model's minimum)
        return -(radius / g_norm) * gs
    if gns is None:  # no Gauss-Newton step: the Cauchy point, which is inside
        return -alpha * gs
    # Case 3: the segment from the Cauchy point a to the Gauss-Newton point b crosses the boundary.
    a = -alpha * gs
    ba = gns - a
    ba2 = torch.dot(ba, ba).item()
    c = torch.dot(a, ba).item()
    a2 = torch.dot(a, a).item()
    d = math.sqrt(max(c * c + ba2 * (radius * radius - a2), 0.0))
    beta = (d - c) / ba2 if c <= 0 else (radius * radius - a2) / (d + c)
    return a + beta * ba


class _Subspace:
    """The two-dimensional model on the span of the scaled gradient and the Gauss-Newton step."""

    COSINE_THRESHOLD = 0.99  # Ceres: kCosineThreshold

    def __init__(self, gs, gns, hess_scaled):
        self.one_dimensional = False
        g_norm = gs.norm().item()
        u1 = gs / g_norm
        u2 = gns - torch.dot(u1, gns) * u1
        n2 = u2.norm().item()
        if not n2 > 1e-10 * gns.norm().item():  # gradient and Gauss-Newton step coincide
            self.one_dimensional = True
            return
        u2 = u2 / n2
        self.basis = (u1, u2)
        self.g = [torch.dot(u, gs).item() for u in self.basis]
        hu = [hess_scaled(u) for u in self.basis]
        self.B = [[torch.dot(u, h).item() for h in hu] for u in self.basis]

    def boundary_minimum(self, radius):
        """Minimiser of the model on the circle of ``radius``, or None if the root finding fails.

        Stationary points satisfy ``(B + y I) x = -g`` with ``|x| = radius``, which gives a
        polynomial of degree four in ``y`` (see Ceres's ``MakePolynomialForBoundaryConstrainedProblem``).
        """
        (b00, b01), (b10, b11) = self.B
        g0, g1 = self.g
        det_b, tr_b, r2 = b00 * b11 - b01 * b10, b00 + b11, radius * radius
        adj = ((b11, -b01), (-b10, b00))
        adj_g = (adj[0][0] * g0 + adj[0][1] * g1, adj[1][0] * g0 + adj[1][1] * g1)
        poly = [
            r2,
            2.0 * r2 * tr_b,
            r2 * (tr_b * tr_b + 2.0 * det_b) - (g0 * g0 + g1 * g1),
            -2.0 * (g0 * adj_g[0] + g1 * adj_g[1] - r2 * det_b * tr_b),
            r2 * det_b * det_b - (adj_g[0] ** 2 + adj_g[1] ** 2),
        ]
        if not all(math.isfinite(c) for c in poly):
            return None
        companion = torch.zeros(4, 4, dtype=torch.float64)
        companion[1:, :-1] = torch.eye(3, dtype=torch.float64)
        companion[:, -1] = -torch.tensor(poly[:0:-1], dtype=torch.float64) / poly[0]
        best, best_value = None, math.inf
        for y in torch.linalg.eigvals(companion).real.tolist():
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

    def step(self, gs, radius):
        """The subspace step on the boundary, or None when the caller should take a traditional one."""
        if self.one_dimensional:  # move along the gradient to the boundary
            return -(radius / gs.norm().item()) * gs
        x = self.boundary_minimum(radius)
        if x is None:
            return None
        # First-order optimality on the boundary: B x + g must point against x (Ceres checks the angle).
        (b00, b01), (b10, b11) = self.B
        grad = (b00 * x[0] + b01 * x[1] + self.g[0], b10 * x[0] + b11 * x[1] + self.g[1])
        denom = math.hypot(*x) * math.hypot(*grad)
        if not denom > 0 or -(x[0] * grad[0] + x[1] * grad[1]) / denom < self.COSINE_THRESHOLD:
            return None
        return x[0] * self.basis[0] + x[1] * self.basis[1]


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
) -> OptimizeResult:
    """Powell's dog-leg trust-region method on user-supplied normal equations.

    Minimises a loss given its gradient ``g`` and a curvature model ``H`` (usually
    ``J^T J``) at each point, like :func:`piazzi.gauss_newton`, but globalises with a trust
    region instead of damping or a line search. The run is monotone: a step is accepted only if the
    loss is finite and falls, so the result is the best point evaluated. Each iteration solves the normal equations
    once, for the Gauss-Newton step, and computes the Cauchy step (the minimiser of the model
    along the steepest-descent direction). The trial step follows the path origin, Cauchy
    point, Gauss-Newton point as far as the trust region allows. A rejected trial costs no
    further linear solve: the radius is halved and the same path is truncated again, which
    is the method's advantage over Levenberg-Marquardt when the linear solve is expensive.

    The trust region is the ellipsoid ``|D s| <= radius``, with ``D = I``, or
    ``D = sqrt(abs(diag(H)))`` with ``damping="marquardt"`` (floored at
    ``1e-12 * max(abs(diag H))``, as in Ceres Solver; the absolute value matters only for an
    indefinite ``H``). The gain ratio ``rho`` (actual over predicted decrease) drives the
    radius, as in Ceres: a trial is accepted when ``rho > min_gain``, the radius is halved
    after an accepted step with ``rho < 0.25`` and raised to at least three times the step
    after one with ``rho > 0.75``, and halved after a rejected one.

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
    _Trial points can land exactly on a bound. This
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

    Bounds, in either region, do not combine with a ``manifold``, except the rescaling that ``x_scale`` makes of plain
    vectors (:func:`piazzi.least_squares`): ``x`` then stays in its own units, where the bounds are, and the step, the
    gaps to the bounds and the projected gradient are in the scaled coordinates, so the run takes the steps of the
    rescaled problem with the bounds divided by the scale (``x_scale="jac"`` included). A coordinate whose scaled
    step reaches a bound lands on it exactly.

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
    A trial with a non-finite value is never accepted, and a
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

    Example::

        >>> t = torch.linspace(0, 1, 20, dtype=torch.float64)
        >>> y = 2 * torch.exp(-3 * t)
        >>> system = piazzi.residual_model(lambda p: p[0] * torch.exp(-p[1] * t) - y)
        >>> res = piazzi.dogleg(system, torch.tensor([1.0, 1.0], dtype=torch.float64))
        >>> res.converged, torch.allclose(res.x, torch.tensor([2.0, 3.0], dtype=torch.float64))
        (True, True)
    """
    if region not in ("ellipsoid", "box"):
        raise ValueError(f"region must be 'ellipsoid' or 'box', got {region!r}")
    box = region == "box"
    # A manifold that only rescales plain vectors (x_scale) keeps x, where the bounds are: it scales the step alone.
    curved = manifold is not None and not rescales_vectors(manifold)
    if box and (dogleg_type != "traditional" or damping != "identity" or curved):
        raise ValueError("region='box' requires traditional dogleg, identity damping and Euclidean coordinates")
    if bounds is not None and curved:
        raise ValueError("bounds do not combine with a manifold other than the rescaling of x_scale")
    if not (isinstance(max_line_search_iter, int) and max_line_search_iter >= 0):
        raise ValueError(f"max_line_search_iter must be a nonnegative integer, got {max_line_search_iter!r}")
    if dogleg_type not in ("traditional", "subspace"):
        raise ValueError(f"dogleg_type must be 'traditional' or 'subspace', got {dogleg_type!r}")
    if damping not in ("identity", "marquardt"):
        raise ValueError(f"damping must be 'identity' or 'marquardt', got {damping!r}")
    if first_trial not in ("auto", "system", "value"):
        raise ValueError(f"first_trial must be 'auto', 'system' or 'value', got {first_trial!r}")
    if not (initial_radius > 0 and max_radius > 0):
        raise ValueError("initial_radius and max_radius must be positive")
    check_tolerances(ftol, gtol, xtol)
    callback = with_progress(callback, verbose)
    linear_solver = resolve_linear_solver(linear_solver)
    x, shape = check_x0(x0, manifold)
    # Bounds in the rectangular region (where the region has them even without bounds) or in the ellipsoid.
    bounded = box or bounds is not None
    projected = bounded and not box  # the ellipsoid with bounds: Ceres's projected line search
    limits = parse_bounds((None, None) if bounds is None else bounds, x, shape) if bounded else None
    # Outside, not "not inside": a NaN in x0 is neither, and reaches the check that the objective is finite at x0.
    if limits is not None and bool(((x < limits[0]) | (x > limits[1])).any()):
        raise ValueError("x0 is outside bounds")
    counts = {"sys": 0, "f": 0, "linear": 0}

    def count_linear(iterations):
        counts["linear"] += iterations

    def eval_sys(xv):
        with torch.no_grad():
            point = xv.reshape(shape)
            out = system(point.clone() if bounded else point)
        counts["sys"] += 1
        # A tuple's g and H are copied, once, on the solve side: a system may write into the same output buffers at
        # every call, and the solver keeps g and H of the current point while it evaluates trial points.
        m = LocalQuadraticModel._from_system_output(out, has_aux, copy=False)
        m._require_h("dogleg")
        m = m._as_normal()  # H is formed in the objective's dtype, as the system used to; J is let go
        return m.loss, m.aux, m._to(solve_device, solve_dtype, copy=not isinstance(out, LocalQuadraticModel))

    def eval_trial(xv):
        """Evaluate a trial point that is only compared: ``(loss, aux, model)``, the model None if not known.

        With a ``value_fun`` that is the loss alone (counted in ``n_fun``) and no model. Without one, the loss
        comes from a full evaluation of the system (counted in ``n_system``, as it is one), whose model is kept
        for the solver to use if it accepts the trial, rather than evaluating the system a second time at the same
        point.
        """
        if value_fun is None:
            return eval_sys(xv)
        with torch.no_grad():
            point = xv.reshape(shape)
            loss = value_fun(point.clone() if bounded else point)
        if isinstance(loss, tuple):  # a value_fun that also returns aux
            loss = loss[0]
        counts["f"] += 1
        return loss.detach(), None, None

    def host(t):
        """``t`` on the solve device in the solve dtype, where the box-mode step and its bounds are computed."""
        return transfer(t, solve_device, solve_dtype)

    def noise(f_val):
        return 8 * torch.finfo(f.dtype).eps * abs(f_val)

    def below_noise(pred, f_new, f_val):
        return pred <= noise(f_val) and math.isfinite(f_new) and f_new <= f_val + noise(f_val)

    def project(a, path_x, faces=None):
        """The trial point ``P(x + a s)``, its step on the solve side, and whether a bound cut it.

        ``faces`` are the coordinates that ``a`` takes exactly to a bound: rounding is not to leave them a hair inside,
        where they would not be pinned at the next iteration.
        """
        assert limits is not None and box_state is not None  # the bounded ellipsoid has both
        lb, ub = limits
        scale = None if coord_scale is None else transfer(coord_scale, x.device, x.dtype)
        unclamped = x + a * (path_x if scale is None else scale * path_x)
        x_a = step_in_box(x, a * path_x, lb, ub, scale)
        clipped = not torch.equal(x_a, unclamped)
        if faces is not None:
            x_a = torch.where(faces, torch.where(path_x > 0, ub, lb), x_a)
        return x_a, to_tangent(host(x_a) - box_state[0]), clipped

    def first_bound(path):
        """The step along ``path`` to the first bound that it meets, and the coordinates that reach it there.

        Coordinates already on a bound that the path points out of do not count: they stay clipped at every step.
        """
        assert box_state is not None  # the bounded ellipsoid has it
        _, lower, upper = box_state
        gap = torch.where(path > 0, upper, lower)
        strides = torch.where((path != 0) & (gap != 0), gap / path, math.inf)
        stride = strides.min().item()
        return stride, (strides == stride).to(x.device)

    def projected_search(
        trial: _Trial, f_first: float, path_x: torch.Tensor, slope: float, to_bound: float, faces: torch.Tensor | None
    ) -> tuple[float, float]:
        """Ceres's projected Armijo line search along ``a -> P(x + a s)``, from the trial at ``a = 1`` in ``trial``.

        Every point after the first is only compared, so it is a value evaluation. ``trial`` is updated to the last
        point evaluated; returns its step ``a`` and loss.
        """

        def next_step(a: float, fa: float) -> float:
            # After a trial that a bound cut, the step that stops at the first bound along s: its point is not
            # projected, so it keeps the direction of the dog-leg step, and the next iteration pins the bound if the
            # gradient points out of the box there. Ceres backtracks along the projected path alone, which from near
            # a bound creeps towards it: a tiny unprojected step at every iteration (MGH 18 with bounds).
            return to_bound if 0 < to_bound < a else _ceres_step(a, f_val, slope, fa)

        def evaluate(a: float) -> float | None:
            x_a, s_a, clipped_a = project(a, path_x, faces if a == to_bound else None)
            pred_a = predicted_decrease(mc.g, mc.matvec, s_a)
            # Nothing left to measure: a change that the model puts below the rounding noise of the loss, or a point
            # that rounding does not tell apart from the last one or from x.
            if abs(pred_a) <= noise(f_val) or torch.equal(x_a, trial.x) or torch.equal(x_a, x):
                return None
            trial.x, trial.s, trial.clipped, trial.pred = x_a, s_a, clipped_a, pred_a
            trial.f, trial.aux, trial.model = eval_trial(x_a)
            return trial.f.item()

        # Ceres's max_num_line_search_step_size_iterations counts every evaluation, the trial at a = 1 included.
        a, fa, _ = backtrack(
            1.0, f_first, lambda f, a: armijo(f, a, slope), next_step, evaluate, max_line_search_iter - 1
        )
        return a, fa

    def to_tangent(v):
        """A step of ``x``, on the solve side, in the coordinates of ``g`` and ``H`` (divided by ``x_scale``)."""
        return v if coord_scale is None else v / coord_scale

    def to_ambient(v):
        """A step in the coordinates of ``g`` and ``H`` as a change of ``x``, on the solve side."""
        return v if coord_scale is None else v * coord_scale

    def armijo(f_new, a, slope):
        """Ceres's sufficient decrease along the projected path, and a strict decrease, which rounding can hide."""
        return math.isfinite(f_new) and f_new < f_val and f_new <= f_val + LS_SUFFICIENT_DECREASE * a * slope

    def predicted_decrease(gc, product, d):
        return -(torch.dot(gc, d) + 0.5 * torch.dot(d, product(d))).item()

    def solve(mc, ridge):
        return mc._solve(ridge, linear_solver, report_iterations=count_linear)

    def result(n_iter, converged, message):
        return OptimizeResult(
            x=x.reshape(shape),
            fun=f,
            aux=aux,
            n_iter=n_iter,
            n_system=counts["sys"],
            n_linear_iter=counts["linear"],
            n_fun=counts["f"],
            converged=converged,
            message=message,
        )

    def notify(it, f_start, accepted):
        if callback is None:
            return False
        info = IterationInfo(
            it,
            x.reshape(shape),
            f,
            f_start,
            aux,
            accepted,
            n_fun=counts["f"],
            n_system=counts["sys"],
            n_linear_iter=counts["linear"],
        )
        return bool(callback(info))

    mu_state = [MIN_MU]  # the ridge: lowered on acceptance, raised on a failed solve

    class Model:
        """What one linearisation gives, reused by every trial of the iteration."""

        def __init__(self, mc, free=None):
            Hc, gc = mc.H, mc.g
            self.mc = mc  # the unpinned model: its products are those of hess_scaled
            product = mc.matvec  # through the cached CSR copy of H
            if free is not None:  # box mode: the active and fixed coordinates do not move
                Hc, gc, pinned_diag = _pin(Hc, gc, free, mc.diag())
                mc = LocalQuadraticModel(mc.loss, gc, Hc, mc.aux)
                # The pinned H is used for two products only: not worth a CSR copy of its own for each linearisation.
                product = lambda v: matvec(Hc, v)  # noqa: E731
                mc._cache["diag"] = pinned_diag  # what mc.diag() would compute, by another pass over Hc
            diag = mc.diag()  # in box mode, of the pinned model
            magnitude = diag.abs()
            floor = max(1e-12 * magnitude.max().item(), torch.finfo(gc.dtype).tiny)
            # The ridge is relative to each diagonal entry, as in Ceres (mu * diag(J^T J)), whatever the shape of the
            # trust region: a ridge of mu * mean(diag H) for every variable swamps the curvature of a weakly curved one
            # next to a stiff one, and shortens every Gauss-Newton step along it. A negative entry (an indefinite H,
            # which J^T J never is) takes the mean magnitude instead, so that raising mu can make its pivot positive.
            # A ridge large enough for an entry that dominates the diagonal would over-damp its step: measured, a
            # unit of 20 * abs(diag_i) cost up to twice the evaluations of the Cauchy steps that the run falls back to.
            ridge_unit = torch.where(diag < 0, max(magnitude.mean().item(), floor), diag.clamp(min=floor))
            if damping == "identity":
                self.scale = torch.ones_like(gc)
            else:
                # The magnitude, not diag itself: the square root of a negative entry is NaN.
                self.scale = magnitude.clamp(min=floor).sqrt()
            self.gs = gc / self.scale
            g_norm2 = torch.dot(self.gs, self.gs).item()
            u = self.gs / self.scale
            curvature = torch.dot(u, product(u)).item()
            self.alpha = g_norm2 / curvature if curvature > 0 else math.inf
            self.gn = self.gn_pred = self.gns = None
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
                mu_state[0] *= MU_FACTOR
            self.subspace = None

        def box_step(self, radius, lower, upper):
            """The dog-leg step in the rectangular trust region intersected with the bounds."""
            step = _box_step(self.gs, self.gns, self.alpha, lower.clamp_min(-radius), upper.clamp_max(radius))
            return step, step.abs().max().item()

        def distance_step(self):
            """The Gauss-Newton step if its ridge is light enough to estimate the distance to the minimiser."""
            return self.gn if self.mu_used <= MAX_DISTANCE_MU else None

        def box_distance_step(self, state):
            """The Gauss-Newton step projected onto the bounds: the distance estimate of the rectangular region.

            Not the dog-leg path: it stops at the first face that it meets, so from just inside a bound it is as short
            as the gap to that bound, however far the minimiser is along the other coordinates.
            """
            d = self.distance_step()
            if d is None:
                return None
            _, lower, upper = state
            return torch.minimum(torch.maximum(d, lower), upper)

        def hess_scaled(self, v):
            return self.mc.matvec(v / self.scale) / self.scale

        def step(self, radius):
            """_Trial step in ``x`` coordinates and its norm in scaled coordinates."""
            ss = None
            if dogleg_type == "subspace" and self.gns is not None:
                if self.gns.norm().item() <= radius:
                    ss = self.gns
                else:
                    if self.subspace is None:
                        self.subspace = _Subspace(self.gs, self.gns, self.hess_scaled)
                    ss = self.subspace.step(self.gs, radius)
            if ss is None:
                ss = _traditional_step(self.gs, self.gns, self.alpha, radius)
            return ss / self.scale, ss.norm().item()

        def steepest_step(self, radius):
            """The Cauchy step, cut at the trust-region boundary: a descent direction whatever the curvature."""
            ss = _traditional_step(self.gs, None, self.alpha, radius)
            return ss / self.scale, ss.norm().item()

    f, aux, mc = eval_sys(x)
    if not torch.isfinite(f):
        return result(0, False, "objective is not finite at x0")
    if mc.g.numel() == 0:
        return result(0, True, "no free parameters")
    if limits is not None and torch.equal(*limits):
        return result(0, True, "no free parameters")
    gc = mc.g
    _ = mc.H  # forms H now, so that _is_finite checks it and not J
    radius = min(initial_radius, max_radius)
    new_model, rejections = True, 0
    model: Model | None = None
    box_state: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None
    # With bounds and x_scale, the scale of each coordinate of the current model, on the solve side: the bounds are on
    # x, and its gaps to them, the step and the projected gradient are measured in the scaled coordinates.
    coord_scale: torch.Tensor | None = None
    gn_unmoved: bool | None = None
    # Whether the first trial from a linearisation evaluates the full system: a bet that it is accepted.
    full_first = first_trial != "value"
    aux_new, mc_new = aux, mc
    rejected: tuple[torch.Tensor, torch.Tensor] | None = None  # the last rejected trial point and its loss
    f_val = f.item()  # the loss of the current point, read once: kept until the point changes
    for it in range(max_iter):
        f_start = f
        if new_model:
            # Checks the H read above (mc caches it), not J: J^T J can overflow where J is finite.
            if not mc._is_finite():
                return result(it, False, "gradient or curvature is not finite")
            free = None
            if not bounded:
                g_max = gc.abs().max().item()
            else:
                assert limits is not None  # set whenever bounded is
                lb, ub = limits
                point, lower, upper = host(x), host(lb), host(ub)
                if manifold is not None:  # x_scale: the gaps and the gradient in the scaled coordinates
                    coord_scale = coordinate_scale(manifold, x, gc)
                    g_max = projected_gradient_norm(point / coord_scale, gc, lower / coord_scale, upper / coord_scale)
                else:
                    g_max = projected_gradient_norm(point, gc, lower, upper)
                box_state = point, to_tangent(lower - point), to_tangent(upper - point)
                active = (lower == upper) | ((point == lower) & (gc > 0)) | ((point == upper) & (gc < 0))
                if bool(active.any()):
                    free = ~active
            if g_max == 0:
                return result(it, True, "projected gradient is zero" if bounded else "gradient is zero")
            if gradient_small(gtol, g_max):
                return result(it, True, "gradient below gtol")
            model, gn_unmoved, new_model = Model(mc, free), None, False
            if projected and model.gn is not None:
                # A coordinate on a bound whose Gauss-Newton step points out of the box is clipped at every step of
                # the line search, and the rest of the step, solved with it free, no longer fits: pin it as well and
                # solve again, so that the step stays in the face (one more linear solve, no evaluation). Without
                # this, MGH 18 with bounds took over 500 iterations of tiny steps along its three active bounds.
                assert box_state is not None  # set with each new model when bounded
                _, lower, upper = box_state
                blocked = ((lower == 0) & (model.gn < 0)) | ((upper == 0) & (model.gn > 0))
                if bool(blocked.any()):
                    free = ~blocked if free is None else free & ~blocked
                    model = Model(mc, free)
        assert model is not None
        # The line search's step along the path, whether a bound cut the trial, and the slope of the path at x.
        a, clipped, slope = 1.0, False, 0.0
        path = path_x = None  # the bounded ellipsoid's dog-leg step, on the solve side and on the side of x
        to_bound, faces = math.inf, None  # the step to the first bound along it, and the coordinates that it reaches
        if not bounded:
            s, step_norm = model.step(radius)
            x_new = retract(manifold, x, transfer(s, x.device, x.dtype))
        elif projected:
            path, step_norm = model.step(radius)  # zero along the pinned coordinates
            slope = torch.dot(mc.g, path).item()
            if not slope < 0:  # an indefinite H can predict a decrease uphill; the line search needs to go down
                path, step_norm = model.steepest_step(radius)
                slope = torch.dot(mc.g, path).item()
            path_x = transfer(path, x.device, x.dtype)  # in the scaled coordinates with x_scale
            to_bound, faces = first_bound(path)
            x_new, s, clipped = project(1.0, path_x)
        else:
            assert limits is not None and box_state is not None  # box_state is set with each new model
            lb, ub = limits
            point, lower_step, upper_step = box_state
            s, step_norm = model.box_step(radius, lower_step, upper_step)
            x_new = (x + transfer(to_ambient(s), x.device, x.dtype)).clamp(lb, ub)
            # Subtracting and adding back can round off the endpoint; retain exact active bounds.
            x_new = torch.where((s == lower_step).to(x.device), lb, x_new)
            x_new = torch.where((s == upper_step).to(x.device), ub, x_new)
            s = to_tangent(host(x_new) - point)
        pred = predicted_decrease(mc.g, mc.matvec, s)
        moved = not torch.equal(x_new, x)
        if not moved:  # nothing to evaluate: a step that does not change x is never accepted
            f_new, mc_new = f, None  # nothing is evaluated: the model is not known
        elif rejected is not None and torch.equal(x_new, rejected[0]):
            # The radius shrank but the step is inside it, so this is the point that was just evaluated and rejected:
            # its loss is known, and it will be rejected again (the same step, the same prediction, the same loss).
            f_new, mc_new = rejected[1], None
        elif rejections == 0 and full_first:
            f_new, aux_new, mc_new = eval_sys(x_new)
        else:
            f_new, aux_new, mc_new = eval_trial(x_new)
        fn = f_new.item()
        # The radius follows the decrease against the prediction for the unprojected dog-leg step, as in Ceres (its
        # model_cost_change): projected, the step can even be predicted to go uphill, and a step that the line search
        # cut says that the model was too optimistic at this radius.
        pred_path = predicted_decrease(mc.g, mc.matvec, path) if projected else pred
        if projected and max_line_search_iter > 0 and moved:
            assert path_x is not None  # set above whenever projected is
            trial = _Trial(x_new, s, clipped, pred, f_new, aux_new, mc_new)
            a, fn = projected_search(trial, fn, path_x, slope, to_bound, faces)
            x_new, s, clipped, pred, f_new, aux_new, mc_new = (
                trial.x,
                trial.s,
                trial.clipped,
                trial.pred,
                trial.f,
                trial.aux,
                trial.model,
            )
        rho = (f_val - fn) / max(pred, 1e-20)
        rho_radius = (f_val - fn) / max(pred_path, 1e-20) if projected else rho
        small = s.abs().max().item() < step_tol and fn <= f_val + noise(f_val)
        # No measurable decrease from a trial step below step_tol: no step at that scale can improve
        # the loss. This ends runs whose Gauss-Newton step is no distance estimate (a singular H at the
        # minimiser), where the trust region collapses instead. In the box, only a step that the radius limits shows the
        # collapse: a step cut short by a bound just ahead is small whatever the distance to the minimiser. In the
        # bounded ellipsoid, likewise, only a trial that no bound cut.
        stalled = (
            (not box or step_norm >= BOX_RADIUS_HIT * radius)
            and not clipped
            and small
            and math.isfinite(fn)
            and pred <= noise(f_val)
        )
        accept = moved and math.isfinite(fn) and (rho > min_gain or (pred <= 0 and fn <= f_val) or small)
        if bounded and accept:
            accept = fn < f_val  # a strict decrease of the trial's loss
            if accept and projected and max_line_search_iter > 0:
                accept = armijo(fn, a, slope)
            if accept and mc_new is None:
                f_new, aux_new, mc_new = eval_sys(x_new)
                fn = f_new.item()
                # The system computes the loss on another code path than value_fun: within the rounding noise it is
                # the same decrease, and rejecting it would throw away the evaluation of the system.
                accept = math.isfinite(fn) and fn <= f_val + noise(f_val)
        if first_trial == "auto" and rejections == 0:
            # Bet on the full system after a first trial that was accepted, else value-only.
            full_first = accept and a == 1.0
        if accept:
            f_next = fn
            if mc_new is None:
                f_new, aux_new, mc_new = eval_sys(x_new)
                f_next = f_new.item()
            if rho_radius < 0.25:
                radius *= 0.5
            elif rho_radius > 0.75 and (not box or step_norm >= BOX_RADIUS_HIT * radius):
                radius = max(radius, 3.0 * step_norm)
            radius = min(radius, max_radius)
            mu_state[0] = max(MIN_MU, 2.0 * mu_state[0] / MU_FACTOR)
            # A radius-limited step cannot establish proximity to the minimiser.
            distance = model.box_distance_step(box_state) if bounded else model.distance_step()
            converged = distance is not None and (
                distance.abs().max().item() < step_tol
                or (
                    xtol > 0
                    and relative_step_small(xtol, x, retract(manifold, x, transfer(distance, x.device, x.dtype)))
                )
            )
            ftol_hit = function_change_small(ftol, f_val, fn)
            x, f, aux, f_val = x_new, f_new, aux_new, f_next
            mc = mc_new
            gc = mc.g
            _ = mc.H  # forms H now, so that _is_finite checks it and not J
            new_model, rejections, rejected = True, 0, None
            stop = notify(it, f_start, True)
            if converged:
                return result(it + 1, True, "step below step_tol")
            if ftol_hit:
                return result(it + 1, True, "function change below ftol")
            if stalled:
                return result(it + 1, True, "predicted decrease below rounding noise")
            if stop:
                return result(it + 1, False, "stopped by callback")
        else:
            if moved:
                rejected = (x_new, f_new)
            mc_new = None  # a rejected trial's model is not kept through the next solve
            if projected and max_line_search_iter > 0 and moved:
                # The step that the line search would try next, from the losses it measured: a loss that rose far
                # above the prediction shrinks the radius by up to 1000 rather than 2. Halving took more than the 20
                # rejections allowed to come down from x = 3e-14 on r = x^2 + 5, where the Gauss-Newton model misses
                # the curvature and every trial at the radius raised the loss measurably.
                radius = _ceres_step(a, f_val, slope, fn) * step_norm
            else:
                radius *= 0.5
            rejections += 1
            stop = notify(it, f_start, False)
            if stalled:
                return result(it + 1, True, "predicted decrease below rounding noise")
            d_gn = None if bounded else model.distance_step()
            if bounded and math.isfinite(fn):
                assert limits is not None
                full_step = model.box_distance_step(box_state)
                if full_step is not None:
                    full_point = (x + transfer(to_ambient(full_step), x.device, x.dtype)).clamp(*limits)
                    full_pred = predicted_decrease(mc.g, mc.matvec, full_step)
                    if unmoved(manifold, x, full_point) or below_noise(abs(full_pred), fn, f_val):
                        return result(it + 1, True, "feasible dogleg step below working precision")
            if d_gn is not None and math.isfinite(fn):
                if gn_unmoved is None:
                    gn_x = retract(manifold, x, transfer(d_gn, x.device, x.dtype))
                    gn_unmoved = unmoved(manifold, x, gn_x)
                if gn_unmoved:
                    return result(it + 1, True, "step below the resolution of x")
                if below_noise(model.gn_pred, fn, f_val):
                    return result(it + 1, True, "predicted decrease below rounding noise")
            if rejections >= max_rejections:
                return result(it + 1, False, "too many rejected steps in a row")
            if stop:
                return result(it + 1, False, "stopped by callback")
    return result(max_iter, False, "max_iter reached")
