"""Powell's dog-leg trust-region method on user-supplied normal equations.

Modelled on Ceres Solver's ``DoglegStrategy`` (``internal/ceres/dogleg_strategy.cc``), with its traditional
(:func:`_traditional_step`) and subspace (:class:`piazzi._trust_region.Subspace`) variants of the step. Like Ceres's, it
is a strategy (``DoglegStrategy``) of the shared trust-region loop of :mod:`piazzi._trust_region`.
"""

from __future__ import annotations

import math
from collections.abc import Callable

import torch

from ._arguments import check_choice, check_integer, check_tolerances
from ._bounds import Box, check_bounds_manifold, feasible_bounds, pin_coordinates, step_to_bound
from ._evaluation import SystemEvaluator
from ._line_search import ceres_step
from ._linear_solvers import LinearSolver, resolve_linear_solver
from ._local_quadratic_model import LocalQuadraticModel
from ._manifolds import Manifold, rescales_vectors
from ._progress import with_progress
from ._requests import Requests, run
from ._results import Callback, OptimizeResult, RunReport
from ._sparse import all_finite, matvec
from ._stopping import below_noise, rounding_noise, step_small, unmoved
from ._tensors import check_x0, retract, transfer
from ._trust_region import Step, Subspace, Trial, trust_region

__all__ = ["dogleg"]

# Ridge of the Gauss-Newton solve, relative to the curvature (Ceres: kMinMu, kMaxMu, and the factor 10).
MIN_MU = 1e-8
MAX_MU = 1.0
MU_FACTOR = 10.0
# Above this ridge the Gauss-Newton step no longer estimates the distance to the minimiser.
MAX_DISTANCE_MU = 1e-3
# Expand a rectangular region only if the step used nearly all of its radius.
BOX_RADIUS_HIT = 0.9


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
    return run(
        dogleg_requests(
            system,
            x0,
            dogleg_type=dogleg_type,
            region=region,
            bounds=bounds,
            has_aux=has_aux,
            manifold=manifold,
            value_fun=value_fun,
            max_iter=max_iter,
            step_tol=step_tol,
            ftol=ftol,
            gtol=gtol,
            xtol=xtol,
            initial_radius=initial_radius,
            max_radius=max_radius,
            min_gain=min_gain,
            max_rejections=max_rejections,
            first_trial=first_trial,
            max_line_search_iter=max_line_search_iter,
            damping=damping,
            solve_dtype=solve_dtype,
            solve_device=solve_device,
            linear_solver=linear_solver,
            callback=callback,
            verbose=verbose,
        )
    )


def dogleg_requests(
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
    """:func:`dogleg` as a generator of evaluation requests (:mod:`piazzi._requests`)."""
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
    callback = with_progress(callback, verbose)
    linear_solver = resolve_linear_solver(linear_solver)
    x, shape = check_x0(x0, manifold)
    # Bounds in the rectangular region (where the region has them even without bounds) or in the ellipsoid.
    bounded = box_region or bounds is not None
    projected = bounded and not box_region  # the ellipsoid with bounds: Ceres's projected line search
    limits = feasible_bounds((None, None) if bounds is None else bounds, x, shape) if bounded else None
    run = RunReport(shape, callback)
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
            ss = None
            if dogleg_type == "subspace" and self.gns is not None:
                if self.gns.norm().item() <= radius:
                    ss = self.gns
                else:
                    if self.subspace is None:
                        self.subspace = Subspace(self.gs, self.gns, self.hess_scaled)
                    ss = self.subspace.step(self.gs, radius)
            if ss is None:
                ss = _traditional_step(self.gs, self.gns, self.alpha, radius)
            return ss / self.scale, ss.norm().item()

        def steepest_step(self, radius):
            """The Cauchy step, cut at the trust-region boundary: a descent direction whatever the curvature."""
            ss = _traditional_step(self.gs, None, self.alpha, radius)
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
                and trial.small
                and math.isfinite(trial.fn_tested)
                and trial.pred <= rounding_noise(trial.f_val, trial.dtype)
            )

        def step_accepted(self, trial):
            stalled = self.stalled(trial)
            model, x = self.model, self.x
            assert model is not None  # set by linearise
            if trial.rho_path < 0.25:
                self.radius *= 0.5
            elif trial.rho_path > 0.75 and (not box_region or self.step_norm >= BOX_RADIUS_HIT * self.radius):
                self.radius = max(self.radius, 3.0 * self.step_norm)
            self.radius = min(self.radius, max_radius)
            mu_state[0] = max(MIN_MU, 2.0 * mu_state[0] / MU_FACTOR)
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
                self.radius *= 0.5
            if stalled:
                return True, (True, "predicted decrease below rounding noise")
            d_gn = None if bounded else model.distance_step()
            if bounded and math.isfinite(fn):
                assert limits is not None and self.box is not None  # set with each new model when bounded
                full_step = model.box_distance_step(self.box)
                if full_step is not None:
                    full_point = (x + transfer(self.box.to_ambient(full_step), x.device, x.dtype)).clamp(*limits)
                    full_pred = predicted_decrease(mc.g, mc.matvec, full_step)
                    if unmoved(manifold, x, full_point) or below_noise(abs(full_pred), fn, f_val, trial.dtype):
                        return True, (True, "feasible dogleg step below working precision")
            if d_gn is not None and math.isfinite(fn):
                if self.gn_unmoved is None:
                    gn_x = retract(manifold, x, transfer(d_gn, x.device, x.dtype))
                    self.gn_unmoved = unmoved(manifold, x, gn_x)
                if self.gn_unmoved:
                    return True, (True, "step below the resolution of x")
                assert model.gn_pred is not None  # set with the Gauss-Newton step that d_gn is
                if below_noise(model.gn_pred, fn, f_val, trial.dtype):
                    return True, (True, "predicted decrease below rounding noise")
                # The trial was the Gauss-Newton step itself, inside the region, and that step, the estimate of the
                # distance to the minimiser, is below step_tol: the evidence that ends a run after an accepted step,
                # here at the current point, which is checked. Its loss changed by no more than the model's own
                # prediction and the rounding noise, which cannot tell the two points apart. Without this, every later
                # trial was the same point (it lies inside the shrinking radius) and the run spent max_rejections
                # there: at a float64 minimiser whose Gauss-Newton step (1e-9) raised the loss by 2.8e-18 against a
                # noise of 2.6e-18 and a prediction of 3.3e-18, "too many rejected steps in a row", unconverged.
                gn_trial = not trial.clipped and torch.equal(trial.direction, d_gn)
                flat = fn - f_val <= rounding_noise(f_val, trial.dtype) + abs(model.gn_pred)
                if gn_trial and flat and step_small(d_gn, x, manifold, step_tol, xtol):
                    return True, (True, "step below step_tol")
            return True, None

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
