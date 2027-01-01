"""Gauss-Newton and Levenberg-Marquardt on user-supplied normal equations.

:func:`gauss_newton` checks its arguments and sets up the run. Levenberg-Marquardt is a strategy of the shared
trust-region loop of :mod:`piazzi._trust_region`, in :mod:`piazzi._levenberg_marquardt`; Gauss-Newton, a line-search
method, has its own loop here. Both solve through :class:`piazzi._damped_solve.DampedSolver`.
"""

from __future__ import annotations

import functools
import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Literal

import torch

from ._arguments import check_choice, check_integer, check_tolerances
from ._bounds import Box, check_bounds_manifold, feasible_bounds
from ._damped_solve import DampedSolver, capped_rows, distance_ridge, ridged_rows
from ._evaluation import SystemEvaluator
from ._levenberg_marquardt import LevenbergMarquardt, LevenbergMarquardtPhases
from ._line_search import (
    NONMONOTONE_SEARCHES,
    NonmonotoneRows,
    NonmonotoneTracker,
    armijo_ok,
    backtrack_steps,
    check_nonmonotone,
)
from ._linear_solvers import LinearSolver, resolve_linear_solver
from ._manifolds import Manifold, point_size, rescales_vectors, step_units
from ._progress import progress_handler
from ._requests import Requests, relay, solver
from ._results import Callback, OptimizeResult, RunReport
from ._stopping import (
    NO_MEASURE,
    below_noise,
    function_change_small,
    gradient_verdict,
    noise_after_rejection,
    rounding_noise,
    start_verdict,
    trial_small,
    unmoved,
)
from ._system_phases import CONFIRM, STEP, TRIAL, SystemPhases
from ._tensors import LINALG_ERROR, check_x0, flag, lane, max_lane, num, nums, per_row, retract, transfer
from ._trust_region import trust_region

__all__ = ["GaussNewtonPhases", "gauss_newton", "levenberg_marquardt"]

# How many times the measured rounding the last trial of a failed search may have risen for the step to count as
# below it: the measure is the smaller of two rises, and rounding varies about it (up to 2.3 times in a failing fit).
MEASURED_RISE = 4.0


def step_cap(
    max_step: float | None, manifold: Manifold | None, x: torch.Tensor, g: torch.Tensor, *, batch: bool = False
) -> tuple[Any, torch.Tensor | None]:
    """The largest change of a coordinate in one step of Gauss-Newton from ``x``: ``max_step``, if it is given.

    Returns the cap, and the units to measure a step in (a factor for each coordinate of a step, shaped like the
    gradient ``g`` or its last dimension), or None for the step's own.

    By default ``max(1, size)``, with the ``size`` of the largest entry of ``x`` (:func:`piazzi._manifolds.point_size`):
    the line search only shortens a step, and has no trust region or damping to keep the model's step from an
    ill-conditioned point to a plateau far away. The step is measured in the units of that size
    (:func:`piazzi._manifolds.step_units`). A tensor of shape ``(B,)`` with ``batch`` (one point per row).
    """
    if max_step is not None:
        return max_step, None
    return point_size(manifold, x, batch=batch).clamp(min=1.0), step_units(manifold, x, g)


def armijo_bound(f_val: Any, reference: Any, t: Any, gtd: Any, c1: float) -> Any:
    """The largest loss that the Armijo condition accepts (:func:`armijo_ok`) at ``t`` along a step of slope ``gtd``.

    The condition compares with the ``reference`` loss: the current one, ``f_val``, or that of a non-monotone search,
    but never less (a step accepted on the noise floor may rise above the Zhang-Hager average, which would then lie
    below the current loss and make the test stricter than monotone Armijo: Zhang and Hager's ``C_k >= f_k``). Tensors
    of shape ``(B,)``.
    """
    return torch.maximum(reference, f_val) + c1 * t * gtd


def at_noise_floor(fn: Any, f_val: Any, step_max: Any, step_tol: float, dtype: torch.dtype) -> Any:
    """Whether a trial that fails the Armijo condition is accepted all the same, as a minimiser to working precision.

    That is a full step (of max-norm ``step_max``) below ``step_tol``, with a trial whose finite loss ``fn`` went up by
    no more than rounding noise: the step counts as accepted (and converged). It looks at the full step, not at the
    trial's: backtracking shortens the step without the minimiser being closer, so a flat backtracked trial is no
    evidence of a minimiser (accepting it made the run repeat the same search until ``max_iter``). Tensors of shape
    ``(B,)``.
    """
    return torch.isfinite(fn) & trial_small(step_max, fn, f_val, rounding_noise(f_val, dtype), step_tol)


def measure_trial(
    measure: tuple, tracked: Any, t: Any, fn: Any, step_tol: float, d_max: Any, gtd: Any, f_val: Any, dtype: torch.dtype
) -> tuple:
    """The rounding of the loss that the trials along the Gauss-Newton step ``d`` measured, after the trial at ``t``.

    ``measure`` is that of :func:`piazzi._stopping.noise_after_rejection`, whose samples here are the trials of the
    backtracking search (every one lies on the ray of ``d``, of max-norm ``d_max`` and slope ``gtd``): ``fn`` is the
    loss at ``t``, ``f_val`` the current one. ``tracked`` says whether ``d`` is a Gauss-Newton step without bounds: no
    other step says, by its slope, that the model predicts no change at the scale of the trials. Tensors of shape
    ``(B,)``.
    """
    noise = rounding_noise(f_val, dtype)
    return noise_after_rejection(measure, tracked, t, t * d_max, step_tol, t * abs(gtd), fn, f_val, noise)


def predicts_no_change(pred: Any, fn: Any, f_val: Any, seen: Any, dtype: torch.dtype) -> Any:
    """Whether a step that predicts the decrease ``pred`` is below the rounding of the loss, after a failed search.

    That is the bound of :func:`piazzi._stopping.rounding_noise` (see :func:`piazzi._stopping.below_noise`), or the
    rounding ``seen`` that the trials measured (:func:`measure_trial`, ``0`` for none): a rise that does not shrink with
    the step, which the bound underestimates when the residuals are small against the data they are the difference of
    (#191). The last trial's own rise must be within ``MEASURED_RISE`` times that rounding, as the loss of a bound-based
    verdict must not have risen measurably: a rise far above what the trials measured is not rounding. Tensors of shape
    ``(B,)``.
    """
    measured = (seen > 0) & torch.isfinite(fn) & (pred <= seen) & (fn - f_val <= MEASURED_RISE * seen)
    return below_noise(pred, fn, f_val, dtype) | measured


class _Trials:
    """The rules above for the trials of a single run along one step from the current point, on Python numbers.

    ``f_val`` is the current loss, of dtype ``dtype``, and ``reference`` that of the Armijo test; ``gtd`` is the slope
    of the step and ``full`` its full length, ``(n,)``. Most searches accept their first trial by the Armijo condition:
    what the other rules need (the max-norm of the step, the rounding that the trials measure) is computed when one of
    them is asked for.
    """

    def __init__(
        self,
        f_val: float,
        reference: float,
        gtd: float,
        full: torch.Tensor,
        *,
        c1: float,
        step_tol: float,
        dtype: torch.dtype,
    ):
        self.numbers = (f_val, reference, gtd)
        self.full = full
        self.c1, self.step_tol, self.dtype = c1, step_tol, dtype
        self.samples: list[tuple[float, float]] = []  # the trials along a Gauss-Newton step without bounds: (t, loss)

    @functools.cached_property
    def step_max(self) -> torch.Tensor:
        return num(self.full.abs().max().item())

    def sufficient(self, fn: float, t: float) -> bool:
        """Whether the trial at ``t``, of loss ``fn``, ends the search, accepted."""
        f_new, t_new, f_val, reference, gtd = nums(fn, t, *self.numbers)
        return bool(armijo_ok(f_new, armijo_bound(f_val, reference, t_new, gtd, self.c1))) or bool(
            at_noise_floor(f_new, f_val, self.step_max, self.step_tol, self.dtype)
        )

    def no_change(self, pred: float, fn: float) -> bool:
        """:func:`predicts_no_change` for a step that predicts ``pred``, after a last trial of loss ``fn``."""
        f_val, _, gtd = nums(*self.numbers)
        measured: tuple = nums(*NO_MEASURE)
        for t, f_t in self.samples:
            measured = measure_trial(
                measured, flag(True), num(t), num(f_t), self.step_tol, self.step_max, gtd, f_val, self.dtype
            )
        return bool(predicts_no_change(num(pred), num(fn), f_val, measured[0], self.dtype))


@solver
def gauss_newton(
    system: Callable,
    x0: torch.Tensor,
    *,
    method: str = "lm",
    has_aux: bool = False,
    manifold: Manifold | None = None,
    bounds: tuple | torch.Tensor | None = None,
    value_fun: Callable | None = None,
    max_iter: int = 100,
    max_step: float | None = None,
    step_tol: float = 1e-5,
    ftol: float = 0.0,
    gtol: float = 0.0,
    xtol: float = 0.0,
    c1: float = 1e-4,
    max_backtracks: int = 10,
    max_line_search_iter: int = 20,
    line_search: Literal["armijo", "gll", "zh_average"] = "armijo",
    gll_memory: int = 10,
    zh_eta: float = 0.85,
    gn_ridge: float = 1e-6,
    tau: float = 1e-3,
    max_rejections: int = 20,
    damping: str = "identity",
    solve_dtype: torch.dtype = torch.float64,
    solve_device: str | torch.device = "cpu",
    linear_solver: LinearSolver | str | None = None,
    inexact_linear: bool = False,
    callback: Callback | None = None,
    verbose: bool | int = False,
) -> Requests[OptimizeResult]:
    """Gauss-Newton or Levenberg-Marquardt on user-supplied normal equations.

    Minimises a loss given its gradient ``g`` and a curvature model ``H`` (usually
    ``J^T W J``) at each point. Only the ``(n, n)`` system is moved to ``solve_device`` and
    solved in ``solve_dtype``: float64 on the CPU by default, which avoids float32 trouble and is cheap when ``n``
    is small. ``max_step`` caps the change of a coordinate in one step. By default Levenberg-Marquardt has no cap
    (its damping shortens a step that fails, but not one that reaches a lower plateau far away: set ``max_step`` then),
    and Gauss-Newton, which has only a line search, moves no coordinate by more than ``max(1, largest abs(x))`` from
    the point ``x``. The run is monotone: a step is accepted only if the
    loss is finite and does not rise. In practice that holds up to rounding errors: a step below ``step_tol`` may
    raise the loss by at most its rounding noise, ``8 * eps * |loss|`` in the loss's dtype, where the two points
    cannot be told apart, and with bounds the system's loss at an accepted value-only trial may lie as much above
    the previous one (another code path). The point returned need not be the lowest evaluated, then, by up to that
    much (#99): ``recorded_best_x`` and ``recorded_best_fun`` of the result record the lowest loss evaluated, a
    rejected trial's included. The exception is a
    non-monotone line search of Gauss-Newton (``line_search="gll"`` or ``"zh_average"``, below),
    which may accept a larger rise.

    - ``method="lm"`` (Levenberg-Marquardt): step ``-(H + lam D)^{-1} g``, with ``lam``
      initialised from ``tau`` and updated from the gain ratio (actual / predicted
      decrease) by Nielsen's rule, which divides it by 3 at most, or multiplied by 0.003 after a step
      whose decrease the model predicted to within 1 %. Damping grows after each rejection up to the largest
      ridge that ``solve_dtype`` can hold. If the solve fails (``torch.linalg.LinAlgError``:
      damping lost in the rounding of a singular ``H``), it grows at once to at least machine
      epsilon in the solve dtype times the largest curvature, and accepted steps no longer lower
      it below the level that worked, relative to the curvature of the current model. A damping
      out of the scale of the step is handled in two ways. A trial point equal to the last rejected
      one (a damping below the rounding of ``H + lam D``, as after many accepted steps) is not
      evaluated again, nor accepted itself, and, unless the line search runs from it (with bounds,
      when its direction changed), does not count towards ``max_rejections`` while the damping can
      still grow. The search is skipped when the direction repeats too. After a trial that the model puts
      within the rounding noise of the loss and whose loss did not measurably change (a damping
      too large to move ``x`` measurably), the lightly damped Gauss-Newton step is tried, once from
      that point: accepted, the damping drops to its light ridge; rejected, while it is a descent
      step that changes the loss by no more than the rounding noise, the run ends as converged with
      the message ``Gauss-Newton step below rounding noise`` (neither the damped steps nor the
      model's own step can change the loss measurably).
      After an accepted step the next trial evaluates the
      full system (it is usually accepted too); after a rejection the trial is
      value-only with a ``value_fun``, and a full evaluation, kept if the trial is accepted,
      without one.
    - ``method="gn"`` (Gauss-Newton): step ``-(H + ridge D)^{-1} g``, then Armijo
      backtracking (halving) whose trials are value-only with a ``value_fun`` (full
      evaluations, the last of which is kept, without one). If the solve raises
      ``torch.linalg.LinAlgError`` or does not return a descent step, the iteration falls back to
      steepest descent. A gradient step is no estimate of the distance to the minimiser, so
      such an iteration never ends the run as converged on the size of its step, on the change
      of the loss (``ftol``) or on a predicted decrease below the rounding noise: the run goes
      on, and ends as converged on a zero gradient or ``gtol``, and as not converged on a failed
      line search, on ``max_iter``, or after ``max_rejections`` gradient steps below ``step_tol``
      in a row (``"no descent direction from the curvature model"``).

      With ``line_search="gll"`` or ``"zh_average"`` the Armijo test is non-monotone, as in
      :func:`piazzi.lbfgs`, which documents both: a finite trial is accepted when
      ``f_trial <= C + c1 * t * g^T d``, where ``C`` is the largest of the last ``gll_memory``
      accepted losses (Grippo, Lampariello and Lucidi) or the Zhang-Hager weighted average of
      the accepted losses (weight ``zh_eta``; not the Hager-Zhang line search of
      :func:`piazzi.lbfgs`), and never less than the current loss (a step accepted on the
      rounding-noise floor above can rise above the average). A step may then raise the loss
      up to ``C``. The result is the
      latest accepted point whose loss is within rounding noise (``8 * eps * |loss|``) of the
      lowest accepted loss, with its ``aux``, and callbacks report its loss in ``best_fun``. A
      stopping rule met at another iterate (whose loss is higher) gives ``converged=False``, and
      its ``message`` ends with ``"at the last iterate, which is not the best accepted point"``.
      When a trial is accepted on a ``value_fun`` value, the loss of the full evaluation must
      satisfy the same bound, or the run stops with
      ``"value_fun disagrees with objective at accepted trial"`` (``converged=False``).
      ``gll_memory=1`` and ``zh_eta=0`` give the monotone Armijo search, which stops there only
      if the loss of the full evaluation is not finite.

    ``D`` is the identity, or with ``damping="marquardt"`` ``diag(H)``: for ``method="lm"`` the largest
    seen so far during the run, as in MINPACK's ``lmder`` (SciPy's ``x_scale="jac"`` for ``lm``), and for
    ``method="gn"`` the current one.

    Three optional tolerances (all off by default) add stopping rules, each with its own ``message``
    and ``converged=True``: ``gtol`` on the gradient (``gradient below gtol``), ``ftol`` on the change
    of the loss over an accepted step (``function change below ftol``), and ``xtol``, a relative
    version of ``step_tol`` that is judged on the same step (``step below step_tol``).

    The run stops, as converged, once a step is below ``step_tol`` (max-norm), when the
    gradient is exactly zero (a stationary point, where ``H`` may be singular), or when a
    step fails but the model predicted a decrease below the rounding noise of the loss,
    ``8 * eps * |loss|`` in the loss's dtype (for Levenberg-Marquardt, the prediction of
    the first trial from the current point). That last test ends a float32 objective at
    its minimiser, where rounding noise in the gradient keeps steps above ``step_tol``; it
    plays the role of Ceres Solver's ``function_tolerance``. Near a zero residual the loss's
    rounding noise is absolute and that test cannot see it, so a failed step also counts as
    converged when the Gauss-Newton step, which estimates the distance to the minimiser,
    leaves ``x`` unmoved: every entry within 64 units in the last place of its scale
    (``|x|``, or the manifold's :meth:`~piazzi.Manifold.entry_scale`). The loss cannot
    change measurably along such a step. Where the loss rounds far beyond that noise (a fit with small residuals
    against data of a larger size, each residual the difference of larger terms), Gauss-Newton without bounds also
    measures the rounding along a failed search: backtracked trials below ``step_tol`` that the model predicts to
    change the loss by less than the noise, and that raised it by more, with a rise per unit length that does not
    fall with the step, show rounding. A failed Gauss-Newton step that predicts no more than the rise they showed
    counts as converged too (``predicted decrease below rounding noise``), if the last trial did not rise by more than
    a few times it.
    For Levenberg-Marquardt, whose first trial from a
    point is damped, the undamped Gauss-Newton step is checked as well (one extra linear
    solve), and a trial with a non-finite value never counts. A trial point with a
    non-finite value, of ``value_fun`` or of the full system that follows it, is never accepted, and a non-finite
    value at ``x0`` stops the run at once.

    If the damped Levenberg-Marquardt solve raises ``torch.linalg.LinAlgError``, the
    iteration is rejected without a trial evaluation. The run reuses its current model and
    retries with more damping. If the solve still fails and the rejection or iteration budget
    is spent or damping cannot grow, the run stops without convergence (``damped linear solve failed``).
    A numerical failure in the optional lightly ridged distance check, used by both methods,
    provides no evidence of convergence.

    With ``bounds``, both methods keep every iterate in the box, as Ceres Solver does for a bounded problem (#185):
    the step is computed as above, then the trial points are ``P(x + a d)``, where ``P`` clips to the bounds.
    Fixed coordinates, and those on a bound with the gradient pointing out of the box, are pinned in the solve (their
    rows of ``H`` and entries of ``g`` zeroed, with a diagonal entry, so a sparse ``H`` and a structured linear
    solver keep their layout; a matrix-free model is pinned through its products); so is a coordinate on a bound
    whose step points out of the box, with one more solve, as in :func:`piazzi.dogleg`.

    - Levenberg-Marquardt runs Ceres's projected Armijo line search from ``a = 1``: a point whose loss is at most
      ``loss + 1e-4 * a * g^T d`` (and strictly below ``loss``) ends it; otherwise the next ``a`` is the minimiser of
      the quadratic through the losses, within ``[1e-3 a, 0.6 a]``, or, after a trial that a bound cut, the step to
      the first bound along ``d``. It stops, without evaluating, at a point that the model puts within the rounding
      noise of the loss, or that rounding does not tell apart from the last one, and after ``max_line_search_iter``
      evaluations (``0`` skips it, as in Ceres). The first trial is evaluated as without bounds; the others are
      value-only, without a linear solve. A trial is accepted if its loss strictly decreases (with the search,
      Ceres's sufficient decrease too) and the gain ratio of the step taken is positive, with no acceptance on the
      noise floor; the damping follows the gain ratio against the prediction for the unprojected step, as in Ceres.
    - Gauss-Newton keeps its own search (``c1``, ``max_backtracks``, halving, and the non-monotone tests), along the
      projected path, with the step to the first bound after a trial that a bound cut.

    The stationarity test is the projected gradient (``projected gradient is zero``, and for ``gtol``), and the
    estimates of the distance to the minimiser (``step_tol``, ``xtol``, and the rounding-noise rules) are the steps
    cut to the box. ``x0`` must be in the box. Bounds combine with ``x_scale`` (``x`` stays in its own units, and the
    step, the gaps to the bounds and the projected gradient are in the scaled coordinates) and with
    :class:`piazzi.Euclidean`, not with another ``manifold``, and need a linear solver on the normal equations (not
    ``"qr"`` or ``"lsmr"``, which work on ``J``).

    ``inexact_linear=True`` allows built-in iterative linear solvers to use looser early
    tolerances, tightened as the gradient decreases. Distance checks use an undamped solve
    at the configured tolerance, with a relative normal-equation residual check.
    ``n_linear_iter`` counts the iterations reported by
    the iterative solver, including work on rejected trials.

    ``H`` may be a sparse COO or CSR tensor, for problems with many parameters but few
    nonzeros in ``J^T J`` (bundle adjustment, for example). The solver then only needs its
    diagonal and matrix-vector products.

    Args:
        system (Callable): ``system(x) -> model``, a :class:`piazzi.LocalQuadraticModel`, or the
            tuple ``(loss, g, H)`` (``(loss, g, H, aux)`` with ``has_aux=True``). ``loss`` is a
            scalar tensor, ``g`` its gradient of shape ``(n,)`` and ``H`` a positive semi-definite
            curvature model of shape ``(n, n)``, dense or sparse. A model made with
            :meth:`~piazzi.LocalQuadraticModel.from_jacobian` gives the (weighted) residuals and the
            Jacobian instead, which ``linear_solver="qr"`` and ``"lsmr"`` need; a model is kept as it
            is (so a system that creates new tensors at every call saves a copy of ``H``), a tuple is
            copied. ``x`` has the shape of ``x0``. Called without gradient tracking.
            :func:`piazzi.residual_model` builds one from residuals.
        x0 (Tensor): starting point, of any shape. ``n`` is its number of elements, or the
            tangent size of ``manifold``.

    Keyword Args:
        method (str, optional): ``"lm"`` (Levenberg-Marquardt) or ``"gn"`` (Gauss-Newton).
            Default: ``"lm"``
        has_aux (bool, optional): whether ``system`` also returns an auxiliary output
            (any tree of tensors), returned detached in ``result.aux`` and
            ``info.aux``. Default: ``False``
        manifold (Manifold, optional): keeps ``x`` on a manifold such as
            :class:`piazzi.SE3`. ``g`` and ``H`` are then in tangent coordinates at ``x``
            (:func:`piazzi.residual_model` builds them that way when given the same
            manifold), each step is applied as ``x <- manifold.plus(x, step)``, and
            ``max_step`` and ``step_tol`` apply to the tangent step. Default: ``None``
        bounds (tuple or Tensor, optional): ``lb <= x <= ub`` (see above): a ``(lb, ub)`` pair of scalars or tensors of
            the shape of ``x0``, or an ``(n, 2)`` tensor of pairs, with ``-inf`` and ``inf`` for missing sides. Equal
            endpoints fix a coordinate. Default: ``None``
        value_fun (Callable, optional): a cheaper ``value_fun(x) -> loss`` (or
            ``(loss, aux)``) for the trial points that are only compared (counted in ``n_fun``).
            Default: ``None``, which evaluates the whole ``system`` at such a point (counted in
            ``n_system``) and keeps its result, so that a trial that is accepted is not evaluated
            again.
        max_iter (int, optional): maximum number of iterations, accepted or rejected.
            Default: ``100``
        max_step (float, optional): largest change of any coordinate in one step (in the
            units of ``x``, or of the tangent vector); ``math.inf`` for no cap. ``None`` is no cap for
            ``method="lm"``, and for ``method="gn"`` the larger of 1 and the largest entry of the current ``x`` in
            magnitude, so that the cap grows with the size of the variables. That is the entry of ``x / x_scale`` with
            the numbers of an ``x_scale`` on plain vectors, and of the stored point with a manifold, such as the matrix
            of a pose; with ``x_scale="jac"``, or an ``x_scale`` on a manifold, the cap is that without ``x_scale``.
            Default: ``None``
        step_tol (float, optional): stop, as converged, once an accepted step's max-norm is
            below this. The step must estimate the distance to the minimiser: the full
            Gauss-Newton step before any backtracking, and for Levenberg-Marquardt, when the
            damped step is that short, also the undamped Gauss-Newton step. A step shortened by
            backtracking or damping alone does not count, and a step that does not change ``x``
            at all is never accepted. Default: ``1e-5``
        ftol (float, optional): stop, as converged, after an accepted step that changes the loss by
            at most ``ftol * max(|f_old|, |f_new|)`` (Ceres's ``function_tolerance``). It is your
            own criterion: a heavily damped step of Levenberg-Marquardt can change the loss little far
            from a minimiser. Default: ``0.0``, which is off.
        gtol (float, optional): stop, as converged, once the max-norm of the gradient ``g`` (in
            tangent coordinates on a manifold) is at most ``gtol``, checked at every point
            including ``x0``. A gradient that is exactly zero always stops the run. Default: ``0.0``
        xtol (float, optional): like ``step_tol`` but relative: a step also counts as below
            tolerance when the 2-norm of the change of ``x`` is at most ``xtol * (xtol + |x|)`` (as in
            SciPy and Ceres). The norms are those of the stored point: on a manifold, of the change of
            its entries, not of the tangent step. The same safeguards apply as for ``step_tol``.
            Default: ``0.0``
        c1 (float, optional): Armijo sufficient-decrease constant (``method="gn"``).
            Default: ``1e-4``
        max_backtracks (int, optional): maximum number of step halvings in one line search
            (``method="gn"``). Default: ``10``
        max_line_search_iter (int, optional): most evaluations of the projected line search of
            ``method="lm"`` with ``bounds``; ``0`` takes the projected trial without one (Ceres's
            ``max_num_line_search_step_size_iterations``). Default: ``20``
        line_search (str, optional): the Armijo test of ``method="gn"``: ``"armijo"`` (monotone),
            ``"gll"`` or ``"zh_average"`` (non-monotone, see above). Any other value than ``"armijo"``
            with ``method="lm"`` raises a :class:`ValueError`: its projected search with ``bounds`` is Ceres's,
            set by ``max_line_search_iter``.
            Default: ``"armijo"``
        gll_memory (int, optional): number of accepted losses in the GLL window, at least 1.
            Default: ``10``
        zh_eta (float, optional): weight in ``[0, 1)`` of the earlier losses in the Zhang-Hager
            average. Default: ``0.85``
        gn_ridge (float, optional): ridge added to ``H`` for ``method="gn"``, relative to
            ``mean(diag H)`` (or to ``D`` with ``damping="marquardt"``). Default: ``1e-6``
        tau (float, optional): initial Levenberg-Marquardt damping, relative to
            ``max(diag H)`` (or to ``D`` with ``damping="marquardt"``). A tiny value such as ``1e-14``
            starts from an almost undamped Gauss-Newton trial and raises the damping, through rejected
            trials, until one is accepted: the first step is then a long one that still decreases the
            loss, which gets some far starts out of a valley that the default ends in (NIST's MGH10),
            at the price of several rejected trials (value-only with a ``value_fun``) in the first iteration
            (and of up to twice the evaluations on easy problems). The path depends on ``tau`` abruptly on such
            problems. Default: ``1e-3``
        max_rejections (int, optional): stop after this many rejected Levenberg-Marquardt
            steps in a row, or (``method="gn"``) this many gradient steps below ``step_tol`` in a
            row, which Gauss-Newton takes when the linear solve fails or does not give a descent direction.
            Default: ``20``
        damping (str, optional): ``"identity"`` (``D = I``) or ``"marquardt"``
            (``D = diag(H)``, floored at ``1e-12 * max(diag H)``; for ``method="lm"`` the largest
            one seen so far during the run, as in MINPACK). The Marquardt damping scales with each
            parameter's curvature, which helps when parameters have very different units; it
            is close to ``x_scale="jac"`` in :func:`scipy.optimize.least_squares`, which also changes the
            coordinates (``max_step``, ``step_tol``, ``gtol``): see ``x_scale`` of :func:`piazzi.least_squares`.
            Default: ``"identity"``
        solve_dtype (torch.dtype, optional): dtype of the linear solve.
            Default: ``torch.float64``
        solve_device (str or torch.device, optional): device of the linear solve.
            Default: ``"cpu"``
        linear_solver (LinearSolver or str, optional): ``solver(model, damping) -> d`` solving
            ``(H + diag(damping)) d = -g`` (see :data:`piazzi.LinearSolver`), or one of the names
            ``"dense"``, ``"cg"`` and ``"qr"`` for :func:`piazzi.dense_solver`, :func:`piazzi.cg_solver`
            and :func:`piazzi.qr_solver`. ``"qr"`` works on the Jacobian instead of the normal equations
            (no ``J^T J``, so a better conditioned solve), and needs a ``system`` that gives it:
            :func:`piazzi.residual_model` does, a ``(loss, g, H)`` tuple does not and raises a
            :class:`ValueError`. Default: ``None``, which uses :func:`piazzi.dense_solver` for a dense ``H``
            and :func:`piazzi.cg_solver` (Jacobi-preconditioned conjugate gradients, which needs
            ``torchsparsegradutils``) for a sparse one.
        inexact_linear (bool, optional): relax the built-in iterative solver's relative
            tolerance to ``0.1 * sqrt(min(1, g_max / initial_g_max))`` when that is looser
            than its configured tolerance (as the relative residual of CG and iterative Schur,
            and as ``atol`` and ``btol`` of LSMR); it never tightens a solve beyond that tolerance.
            Requires an explicit built-in iterative ``linear_solver``. Check distance with the
            uncapped undamped solve at the original tolerance, or, where that solve leaves a
            large normal-equation residual (a singular ``H``), with the lightly ridged one. In LM,
            reject a loss increase even at the rounding floor.
            Default: ``False``
        callback (Callable, optional): called with an :class:`piazzi.IterationInfo` after
            every iteration, accepted or not; returning ``True`` stops the run.
            Default: ``None``
        verbose (bool or int, optional): print a table of the run's progress with
            :func:`piazzi.print_progress` before calling ``callback``: ``True`` prints every
            iteration and an integer ``k`` every ``k``-th one. Default: ``False``

    Note:
        From a far start, ``method="lm"`` can end in a valley and creep until ``max_iter`` (``converged=False``,
        a loss that hardly decreases). Try a much smaller initial damping, ``tau=1e-14``, which makes the first
        trial an almost undamped Gauss-Newton step: the damping then rises until a trial is accepted. Try a few
        values (``1e-8``, ``1e-14``, ``1e-20``), since the path depends abruptly on ``tau``, and check ``converged``
        and the final loss. It costs rejected first trials, so it is not the default; see the solvers guide.

    Returns:
        OptimizeResult: the solution ``x`` (shaped like ``x0``), its loss ``fun`` and ``aux``: the
        last iterate's, or with ``line_search="gll"`` or ``"zh_average"`` the best accepted point's,
        which may be an earlier iterate (see above), ``n_iter``, the counts ``n_system`` (full
        system evaluations) and ``n_fun`` (value-only evaluations, which ``value_fun`` makes
        possible), and ``converged`` and ``message``.

    See Also:
        - :func:`piazzi.least_squares`: the high-level interface, which builds ``system`` from
          residuals with :func:`piazzi.residual_model` and passes its other keyword arguments
          here.
        - :func:`piazzi.dogleg`: a trust-region method on the same systems.
        - :func:`piazzi.least_squares_batched` and :func:`piazzi.least_squares_system_batched`: many independent
          problems, each running this method.

    Example::

        >>> t = torch.linspace(0, 1, 20, dtype=torch.float64)
        >>> y = 2 * torch.exp(-3 * t)
        >>> system = piazzi.residual_model(lambda p: p[0] * torch.exp(-p[1] * t) - y)
        >>> res = piazzi.gauss_newton(system, torch.tensor([1.0, 1.0], dtype=torch.float64))
        >>> res.x
        tensor([2., 3.], dtype=torch.float64)
    """
    if method not in ("gn", "lm"):
        raise ValueError("method must be 'gn' or 'lm'")
    check_choice("damping", damping, ("identity", "marquardt"))
    check_choice("line_search", line_search, ("armijo", *NONMONOTONE_SEARCHES))
    if method == "lm" and line_search != "armijo":
        raise ValueError(
            f"line_search={line_search!r} needs method='gn': the projected line search of Levenberg-Marquardt with "
            "bounds is Ceres's, set by max_line_search_iter"
        )
    check_nonmonotone(line_search, gll_memory, zh_eta)
    check_tolerances(ftol, gtol, xtol)
    progress = progress_handler(verbose)
    linear_solver = resolve_linear_solver(linear_solver)
    if inexact_linear and not callable(getattr(linear_solver, "_solve_with_options", None)):
        raise ValueError("inexact_linear requires a built-in iterative linear solver")
    # Only a solver that works on J (QR) needs the Jacobian of a least-squares system; for the others, H is
    # formed at once and J is let go, so that a large Jacobian does not outlive the assembly of H.
    needs_jacobian = "J" in getattr(linear_solver, "requires", ())
    check_integer("max_line_search_iter", max_line_search_iter, 0)
    bounded = bounds is not None
    if bounded:
        check_bounds_manifold(manifold)
    if bounded and needs_jacobian:
        # The active coordinates are pinned in H; a solver that works on J would not see that.
        raise ValueError("bounds need a linear solver on the normal equations, not one that works on J ('qr', 'lsmr')")
    x, shape = check_x0(x0, manifold)
    limits = feasible_bounds(bounds, x, shape) if bounded else None
    run = RunReport(shape, callback, method, progress)
    evaluator = SystemEvaluator(
        system,
        value_fun,
        run,
        has_aux=has_aux,
        solve_device=solve_device,
        solve_dtype=solve_dtype,
        normal=not needs_jacobian,  # a solver that works on J (QR, LSMR) keeps it; the others let it go
    )
    eval_sys, eval_trial = evaluator.request_system, evaluator.request_trial
    solves = DampedSolver(
        damping=damping,
        remember_curvature=method == "lm",
        manifold=manifold,
        max_step=math.inf if max_step is None else max_step,  # Gauss-Newton sets its default at each point
        step_tol=step_tol,
        xtol=xtol,
        gn_ridge=gn_ridge,
        linear_solver=linear_solver,
        inexact_linear=inexact_linear,
        counts=run.counts,
        solve_dtype=solve_dtype,
    )

    if method == "lm":
        return (
            yield from trust_region(
                LevenbergMarquardt(solves, tau=tau, bounded=bounded),
                run,
                evaluator,
                x,
                manifold=manifold,
                limits=limits,
                projected=bounded,
                max_iter=max_iter,
                max_rejections=max_rejections,
                max_line_search_iter=max_line_search_iter,
                first_trial="system",  # after an accepted step the trial is usually accepted too
                min_gain=0.0,
                step_tol=step_tol,
                ftol=ftol,
                gtol=gtol,
                monotone=inexact_linear,
                solve_device=solve_device,
                solve_dtype=solve_dtype,
            )
        )

    # Gauss-Newton: a line search along the lightly ridged Gauss-Newton step (or the gradient, where it fails).
    tracker: NonmonotoneTracker | None = None

    def result(n_iter, converged, message):
        bx, bf, baux = (x, f, aux) if tracker is None else tracker.point
        # As in piazzi.lbfgs: a stopping rule met at an iterate other than the point returned (whose loss is
        # lower by more than rounding noise, and which the run left without stopping) says nothing about it.
        if converged and tracker is not None and not torch.equal(bx, x):
            converged = False
            message = f"{message} at the last iterate, which is not the best accepted point"
        return run.result(bx, bf, baux, n_iter, converged, message)

    def notify(it, f_start, accepted):
        best_fun = None if tracker is None else tracker.point[1].clone()
        return run.notify(it, x, f, f_start, aux, accepted, best_fun)

    box_state: Box | None = None

    f, aux, mc = yield from eval_sys(x)
    if (verdict := start_verdict(f, mc.g.numel(), limits)) is not None:
        return result(0, *verdict)
    tracker = NonmonotoneTracker.create(line_search, gll_memory, zh_eta, x, f, aux)
    gc = mc.g
    short_fallbacks = 0  # gradient steps below step_tol in a row (see below)
    aux_new, mc_new = aux, mc
    f_val = f.item()  # the loss of the current point, read once: kept until the point changes
    checked = None  # the model last checked: a rejected trial or a failed solve leaves mc unchanged
    for it in range(max_iter):
        f_start = f
        if mc is not checked:
            checked = mc
            if not mc._is_finite():
                return result(it, False, "gradient or curvature is not finite")
            free = None
            if limits is None:
                g_max = gc.abs().max().item()
            else:
                # The gaps to the bounds, the projected gradient and the active set: fixed coordinates, and those on a
                # bound with the gradient pointing out of the box, are pinned (with x_scale, in the scaled coordinates).
                box_state = Box(x, limits, gc, manifold, solve_device, solve_dtype)
                g_max, free = box_state.g_max, box_state.free
            cap, solves.units = step_cap(max_step, manifold, x, gc)
            solves.max_step = float(cap)
            solves.linearise(mc, box_state, free, g_max)  # the pinned model, and an inexact solve's tolerance
            if (message := gradient_verdict(g_max, gtol, bounded)) is not None:
                return result(it, True, message)
        ridge = gn_ridge * (solves.curvature_scale(mc, "mean") if damping == "identity" else 1.0)
        try:
            tol = solves.tolerance
            gn_step = solves.pinned_solve(lambda m, r=ridge, tol=tol: solves.solve(m, r, tolerance=tol))
        except LINALG_ERROR:
            gn_step = None
        if gn_step is not None and (gtd := torch.dot(gc, gn_step).item()) < 0:
            d, newton = gn_step, True
        else:
            newton = False
            run.event(
                "gradient_step",
                "iteration %d: no Gauss-Newton descent step (%s), steepest descent",
                it,
                "solve failed" if gn_step is None else "not a descent direction",
                iteration=it,
            )
            gp = solves.pinned.g  # with bounds, zero along the pinned coordinates
            d = -gp * min(1.0, solves.max_step / max(solves.step_size(gp), 1e-12))  # zero if all are pinned
            gtd = torch.dot(gc, d).item()
        t = 1.0
        dx = transfer(d, x.device, x.dtype)
        to_bound, faces = math.inf, None
        if box_state is not None:
            to_bound, faces = box_state.first_bound(d)
            x_new, full, _ = box_state.trial(1.0, dx)  # full: the projected full step, which the noise floor judges
        else:
            x_new, full = retract(manifold, x, dx), d
        distance = newton and solves.gn_step_is_distance  # d estimates the distance to the minimiser
        if torch.equal(x_new, x):  # the step does not change x at all: nothing to evaluate
            stationary = distance or (inexact_linear and newton and solves.gauss_newton_unmoved(mc, x))
            notify(it, f_start, False)
            if stationary:
                return result(it + 1, True, "step below the resolution of x")
            return result(it + 1, False, "line search failed")
        f_new, aux_new, mc_new = yield from eval_sys(x_new)
        fn = f_new.item()
        full_unmoved = distance and math.isfinite(fn) and unmoved(manifold, x, x_new)
        trials = _Trials(
            f_val,
            f_val if tracker is None else tracker.reference,
            gtd,
            full,  # with bounds, the projected full step, which the noise floor judges
            c1=c1,
            step_tol=step_tol,
            dtype=f.dtype,
        )
        # The rounding of the loss that the trials along d measure (see measure_trial): only a Gauss-Newton step
        # without bounds, as in dogleg, says that the model predicts no change at the scale of the trials.
        tracked = newton and box_state is None
        if tracked:
            trials.samples.append((1.0, fn))

        def evaluate(
            t_next: float,
            x: torch.Tensor = x,
            dx: torch.Tensor = dx,
            to_bound: float = to_bound,
            faces: torch.Tensor | None = faces,
            box: Box | None = box_state,
            trials: _Trials = trials,
            tracked: bool = tracked,
        ) -> Requests[float | None]:
            nonlocal x_new, f_new, aux_new, mc_new
            if box is not None:
                x_new = box.trial(t_next, dx, faces if t_next == to_bound else None)[0]
            else:
                x_new = retract(manifold, x, t_next * dx)
            if torch.equal(x_new, x):  # backtracked to a step that does not change x: failure
                return None
            mc_new = None  # the model of the trial that failed is let go before the next one is evaluated
            f_new, aux_new, mc_new = yield from eval_trial(x_new)
            if tracked:
                trials.samples.append((t_next, f_new.item()))
            return f_new.item()

        t, fn, ok = yield from relay(
            backtrack_steps(
                t,
                fn,
                trials.sufficient,
                # Halving; with bounds, after a trial that a bound cut, first the step to the first bound along d (as
                # in the projected search of Levenberg-Marquardt and dogleg).
                lambda t_, _, to_bound=to_bound: to_bound if 0 < to_bound < t_ else 0.5 * t_,
                max_backtracks,
            ),
            evaluate,
        )
        if torch.equal(x_new, x) or not ok:
            if full_unmoved:
                notify(it, f_start, False)
                return result(it + 1, True, "step below the resolution of x")

            # Only a Gauss-Newton step says, by a predicted decrease below the noise, that the minimiser is
            # reached: the gradient step of the fallback does not (a small gradient is not a small distance).
            # With bounds, of the feasible step: the step's own prediction may be out of the box's reach.
            def pred_of(step_vec, gc=gc):
                return abs(torch.dot(gc, solves.feasible(step_vec)).item())

            at_noise = newton and trials.no_change(pred_of(d), fn)
            if at_noise and inexact_linear:
                strict_step = solves.gauss_newton_step(solves.pinned)
                at_noise = strict_step is not None and trials.no_change(pred_of(strict_step), fn)
            notify(it, f_start, False)
            if at_noise:
                return result(it + 1, True, "predicted decrease below rounding noise")
            return result(it + 1, False, "line search failed")
        if mc_new is None:
            f_new, aux_new, mc_new = yield from eval_sys(x_new)
            fn = f_new.item()
            # The system must have a value there too. And the bound of a non-monotone search allows a rise: the loss of
            # the full evaluation must keep to it, or a value_fun that disagrees with the system could take the run
            # uphill without limit.
            if not math.isfinite(fn) or (tracker is not None and not trials.sufficient(fn, t)):
                notify(it, f_start, False)
                return result(it + 1, False, "value_fun disagrees with objective at accepted trial")
        # The full step, not the backtracked t * d: backtracking shortens the step without the
        # minimiser being any closer, so only the full step estimates the distance to it. A
        # large gn_ridge damps the step itself: then the lightly ridged one is judged instead.
        step_vec = solves.feasible(d)
        if solves.short(step_vec, x) and newton and not solves.gn_step_is_distance:
            strict_step = solves.gauss_newton_step(solves.pinned)
            step_vec = None if strict_step is None else solves.feasible(strict_step)
        # A gradient step (the fallback of an indefinite H or a failed solve) is no estimate of the distance
        # to the minimiser, only of the size of the gradient: it never ends the run as converged. The run goes
        # on (the next solve may succeed) and ends on a zero gradient, `gtol`, `ftol` or `max_iter`.
        small_step = newton and step_vec is not None and solves.short(step_vec, x)
        # The change of the loss over a gradient step is as little an estimate of the distance as its length.
        ftol_hit = newton and bool(function_change_small(ftol, num(f_val), num(fn)))
        fallback_short = not newton and solves.short(d, x)
        x, f, aux, f_val = x_new, f_new, aux_new, fn
        if tracker is not None:
            tracker.accept(x, f, aux)
        mc = mc_new
        gc = mc.g
        stop = notify(it, f_start, True)
        if small_step:
            return result(it + 1, True, "step below step_tol")
        if ftol_hit:
            return result(it + 1, True, "function change below ftol")
        if stop:
            return result(it + 1, False, "stopped by callback")
        # A solve that keeps failing gives gradient steps that are not worth a full evaluation each: give up,
        # as not converged, after max_rejections of them in a row (one that goes on is not a short step).
        short_fallbacks = short_fallbacks + 1 if fallback_short else 0
        if short_fallbacks >= max_rejections:
            return result(it + 1, False, "no descent direction from the curvature model")
    return result(max_iter, False, "max_iter reached")


@dataclass
class _PhaseSearch:
    """Each problem's Gauss-Newton step and line search.

    The step ``d`` from the current point (the Gauss-Newton one, or a gradient step), on the solve side and as the
    points take it, its slope and max-norm; the length ``t`` of the current trial and the backtracks made; whether the
    first trial left ``x`` unmoved, and what the trials measured (:func:`measure_trial`); and the gradient steps below
    ``step_tol`` in a row. With bounds, ``step_max`` is that of the full step as projected, ``to_bound`` the length at
    which ``d`` meets its first bound (``inf`` without) and ``faces`` the coordinates that it reaches there.
    """

    d: torch.Tensor  # (B, n), on the solve side
    dx: torch.Tensor  # (B, n), on the CPU, in the dtype of x0
    newton: torch.Tensor
    gtd: torch.Tensor
    step_max: torch.Tensor
    t: torch.Tensor
    backtracks: torch.Tensor
    first_unmoved: torch.Tensor
    measure: tuple[torch.Tensor, torch.Tensor, torch.Tensor]
    short_fallbacks: torch.Tensor
    to_bound: torch.Tensor
    faces: torch.Tensor  # (B, n), on the CPU


class GaussNewtonPhases(SystemPhases):
    """Gauss-Newton as vectorised phases (:class:`piazzi._batch_driver.PhaseProgram`), bounds included.

    The loop of :func:`piazzi.gauss_newton` with ``method="gn"``, for the problems at the same stage together: the
    ridged Gauss-Newton step (one batched LU, and another where a bound blocks a coordinate of the step) or, where it
    fails or does not descend, the gradient step; the full step, evaluated by the system, then the backtracked ones
    (with bounds, along the projected path), by ``value_fun`` when there is one; the Armijo test against the
    current loss or a non-monotone reference (:class:`piazzi._line_search.NonmonotoneRows`); the verdicts after a
    failed search; and the stops after an accepted step. Every rule of the runs it covers is here, so no problem is
    handed to its generator: the rules are those of a single run (:func:`armijo_bound`, :func:`at_noise_floor`,
    :func:`measure_trial`, :func:`predicts_no_change`, :func:`piazzi._damped_solve.distance_ridge`,
    :func:`piazzi._damped_solve.marquardt_diagonal` and those of :mod:`piazzi._stopping`).

    ``settings`` are the keyword arguments of :func:`piazzi.gauss_newton` with their defaults.
    """

    OPTIONS = LevenbergMarquardtPhases.OPTIONS  # one solver function: each method uses its own of them

    def __init__(self, driver, x: torch.Tensor, *, settings: dict[str, Any], **kwargs):
        super().__init__(driver, x, settings=settings, **kwargs)
        self.max_step, self.c1, self.max_backtracks = settings["max_step"], settings["c1"], settings["max_backtracks"]
        self.gn_ridge, self.marquardt = settings["gn_ridge"], settings["damping"] == "marquardt"
        self.check_ridge, self.is_distance = distance_ridge(self.gn_ridge)
        self.tracker = NonmonotoneRows.create(settings["line_search"], settings["gll_memory"], settings["zh_eta"], x)
        batch, g, f64 = x.shape[0], self.point.g, torch.float64
        self.search = _PhaseSearch(
            d=torch.zeros_like(g),
            dx=torch.zeros(batch, self.n, dtype=x.dtype, device="cpu"),
            newton=torch.zeros(batch, dtype=torch.bool, device="cpu"),
            gtd=torch.zeros(batch, dtype=f64, device="cpu"),
            step_max=torch.zeros(batch, dtype=f64, device="cpu"),
            t=torch.ones(batch, dtype=f64, device="cpu"),
            backtracks=torch.zeros(batch, dtype=torch.long, device="cpu"),
            first_unmoved=torch.zeros(batch, dtype=torch.bool, device="cpu"),
            measure=(
                torch.zeros(batch, dtype=f64, device="cpu"),
                torch.zeros(batch, dtype=f64, device="cpu"),
                torch.zeros(batch, dtype=f64, device="cpu"),
            ),
            short_fallbacks=torch.zeros(batch, dtype=torch.long, device="cpu"),
            to_bound=torch.full((batch,), math.inf, dtype=f64, device="cpu"),
            faces=torch.zeros(batch, self.n, dtype=torch.bool, device="cpu"),
        )
        # The auxiliary output of the point that a non-monotone search returns.
        self.best_aux: list[Any] | None = None if self.tracker is None or self.aux is None else [None] * batch

    def receive(self, rows, reply):
        stage = self._arrived(rows, reply)
        trial, confirm = stage == TRIAL, stage == CONFIRM
        if bool(trial.any()):
            self._judge(rows.where(trial), reply.where(trial))
        if bool(confirm.any()):
            self._confirm(rows.where(confirm), reply.where(confirm))

    def columns(self):
        columns = super().columns()
        if self.tracker is not None:
            self.tracker.finish(columns, self.point.x, self.driver.converged, self.driver.messages)
            if self.best_aux is not None and self.aux is not None:
                # A problem that ended at its first evaluation, before any search, returns that point's.
                pairs = zip(self.tracker.started.tolist(), self.best_aux, self.aux, strict=True)
                columns["aux"] = [best if started else aux for started, best, aux in pairs]
        return columns

    def _best_fun(self, i):
        return None if self.tracker is None else self.tracker.point_f[i].to(self.loss_dtype)

    def _take_best_aux(self, rows) -> None:
        if self.best_aux is not None and self.aux is not None:
            for i in rows.tolist():
                self.best_aux[i] = self.aux[i]

    def _initial(self, rows):
        if self.tracker is not None:
            self.tracker.begin(rows, rows.take(self.point.x), rows.take(self.point.f_val))
            self._take_best_aux(rows)

    def _cap(self, rows, like):
        """See :func:`step_cap`, whose ``manifold`` is each problem's, with its own ``x_scale``."""
        x = rows.take(self.point.x)
        if self.max_step is not None or self.x_scale is None:
            return step_cap(self.max_step, self.manifold, x, like, batch=True)
        scale = rows.take(self.x_scale)
        if self.manifold is None or rescales_vectors(self.manifold):  # the size of x / x_scale, as the steps are
            return step_cap(None, None, x / scale, like, batch=True)
        return step_cap(None, self.manifold, x, like, batch=True)[0], transfer(scale, like.device, like.dtype)

    def _newton_step(self, rows, g: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Each problem's Gauss-Newton step, and where it is one: solved, and a descent direction for ``g``."""

        def solve(at, g, H):  # the ridge is relative to the curvature of the model with no coordinate pinned
            mean = at.take(self.point.H).diagonal(dim1=-2, dim2=-1).mean(-1)
            return ridged_rows(g, H, self.gn_ridge, marquardt=self.marquardt, cap=self._cap(at, g), mean=mean)

        d, solved = self._pinned_solve(rows, solve)
        return d, solved & (self._dot(g, d) < 0)

    def _step(self, rows):
        """Check the new models, then compute each problem's step and its first trial point, the full step."""
        rows, _ = self._check_new_models(self._continuing(rows))
        if not len(rows):
            return
        s, g, x = self.search, rows.take(self.point.g), rows.take(self.point.x)
        d, newton = self._newton_step(rows, g)
        if not bool(newton.all()):  # with bounds, zero along the pinned coordinates
            steepest = capped_rows(-self._pinned(rows)[0], *self._cap(rows, g))
            d = torch.where(newton.to(d.device)[:, None], d, steepest)
        dx = transfer(d, x.device, x.dtype)
        if self.box is None:
            x_new, full = self._retract(rows, x, dx), d
        else:
            to_bound, faces = self.box.first_bound(rows, d)
            rows.put(s.to_bound, to_bound)
            rows.put(s.faces, faces)
            x_new, full, _ = self.box.trial(rows, x, torch.ones_like(to_bound), dx)
        for kept, value in (
            (s.d, d),
            (s.dx, dx),
            (s.newton, newton),
            (s.gtd, self._dot(g, d)),
            (s.step_max, max_lane(full)),
            (s.t, 1.0),
            (s.backtracks, 0),
            *zip(s.measure, NO_MEASURE, strict=True),
            (self.trial_x, x_new),
            (self.trial_system, True),
        ):
            rows.put(kept, value)
        still, it = (x_new == x).all(-1), rows.take(self.point.it) + 1
        rows.where(~still).put(self.stage, TRIAL)  # where the step does not change x, there is nothing to evaluate
        self._notify(rows.where(still), False, it[still])
        at_minimiser = still & newton & self.is_distance
        self.driver.finish(rows.where(at_minimiser), True, "step below the resolution of x", it[at_minimiser])
        failed = still & ~at_minimiser
        self.driver.finish(rows.where(failed), False, "line search failed", it[failed])

    def _sufficient(self, rows, fn: torch.Tensor) -> torch.Tensor:
        """The acceptance test of each problem's trial, of loss ``fn``."""
        s, f_val = self.search, rows.take(self.point.f_val)
        reference = f_val if self.tracker is None else rows.take(self.tracker.ref)
        t, gtd, step_max = rows.take(s.t), rows.take(s.gtd), rows.take(s.step_max)
        armijo = armijo_ok(fn, armijo_bound(f_val, reference, t, gtd, self.c1))
        return armijo | at_noise_floor(fn, f_val, step_max, self.step_tol, self.loss_dtype)

    def _judge(self, rows, reply):
        """The Armijo test of each trial: accept it, halve the step, or end a search that failed."""
        s, x, x_new = self.search, rows.take(self.point.x), rows.take(self.trial_x)
        fn, t, backtracks = lane(reply.loss), rows.take(s.t), rows.take(s.backtracks)
        first = backtracks == 0
        if bool(first.any()):
            at, x_first = rows.where(first), x_new[first]
            still = torch.isfinite(fn[first]) & unmoved(self.manifold, x[first], x_first, batch=True)
            at.put(s.first_unmoved, still & at.take(s.newton) & self.is_distance)
        measure = measure_trial(
            tuple(rows.take(kept) for kept in s.measure),
            rows.take(s.newton) & (self.box is None),  # with bounds, the trials are not on one ray
            t,
            fn,
            self.step_tol,
            rows.take(s.step_max),
            rows.take(s.gtd),
            rows.take(self.point.f_val),
            self.loss_dtype,
        )
        for kept, value in zip(s.measure, measure, strict=True):
            rows.put(kept, value)
        ok, system_trial = self._sufficient(rows, fn), rows.take(self.trial_system)
        rows.where(ok & ~system_trial).put(self.stage, CONFIRM)  # an accepted value-only trial: its system next
        if reply.g is not None:
            self._accept(rows.where(ok), reply.where(ok))
        failed = ~ok
        if not bool(failed.any()):
            return
        rows, fn, x, t, backtracks = rows.keep(failed, fn, x, t, backtracks)
        dx, to_bound = rows.take(s.dx), rows.take(s.to_bound)
        # Halving; after a trial that a bound cut, first the step to the first bound along d.
        t = torch.where((to_bound > 0) & (to_bound < t), to_bound, 0.5 * t)
        if self.box is None:
            x_next = self._retract(rows, x, per_row(t, dx) * dx)
        else:
            x_next = self.box.trial(rows, x, t, dx, rows.take(s.faces) & (t == to_bound)[:, None])[0]
        # A step backtracked until it does not change x ends the search, as max_backtracks does.
        again = (backtracks < self.max_backtracks) & (x_next != x).any(-1)
        more = rows.where(again)
        more.put(s.t, t[again])
        more.put(s.backtracks, backtracks[again] + 1)
        more.put(self.trial_x, x_next[again])
        more.put(self.trial_system, not self.has_value_fun)
        self._fail(rows.where(~again), fn[~again])

    def _fail(self, rows, fn: torch.Tensor):
        """The verdict after a failed search, whose last trial had the loss ``fn``: at a minimiser, or not."""
        if not len(rows):
            return
        s, it = self.search, rows.take(self.point.it) + 1
        still = rows.take(s.first_unmoved)
        pred, seen = rows.take(s.gtd).abs(), rows.take(s.measure[0])
        if self.box is not None:  # of the feasible step: the step's own prediction may be out of the box's reach
            pred = self._dot(rows.take(self.point.g), self._feasible(rows, rows.take(s.d))).abs()
        at_noise = rows.take(s.newton) & predicts_no_change(
            pred, fn, rows.take(self.point.f_val), seen, self.loss_dtype
        )
        at_noise &= ~still
        failed = ~still & ~at_noise
        self._notify(rows, False, it)
        self.driver.finish(rows.where(still), True, "step below the resolution of x", it[still])
        self.driver.finish(rows.where(at_noise), True, "predicted decrease below rounding noise", it[at_noise])
        self.driver.finish(rows.where(failed), False, "line search failed", it[failed])

    def _confirm(self, rows, reply):
        """The system at an accepted value-only trial: its loss must be finite and pass a non-monotone search's test."""
        fn = lane(reply.loss)
        ok = torch.isfinite(fn) if self.tracker is None else self._sufficient(rows, fn)
        if not bool(ok.all()):
            it = rows.take(self.point.it)[~ok] + 1
            message = "value_fun disagrees with objective at accepted trial"
            self._notify(rows.where(~ok), False, it)
            self.driver.finish(rows.where(~ok), False, message, it)
            rows, reply = rows.where(ok), reply.where(ok)
        self._accept(rows, reply)

    def _accept(self, rows, reply):
        """Move each problem to its accepted trial, and the stops there."""
        if not len(rows):
            return
        s, fn = self.search, lane(reply.loss)
        newton, d = rows.take(s.newton), rows.take(s.d)
        small = newton & self._short(rows, self._feasible(rows, d))
        fallback_short = ~newton & self._short(rows, d)
        if not self.is_distance and bool(small.any()):  # a damped step: the lightly ridged one is judged instead
            check = rows.where(small)
            g, H = self._pinned(check)
            d, solved = ridged_rows(g, H, self.check_ridge, marquardt=self.marquardt, cap=self._cap(check, g))
            descends = solved & (self._dot(g, d) < 0)
            small = small.masked_scatter(small, descends & self._short(check, self._feasible(check, d)))
        ftol_hit = newton & function_change_small(self.ftol, rows.take(self.point.f_val), fn) & ~small
        it = self._move(rows, fn, reply)
        if self.tracker is not None:
            better = self.tracker.accept(rows, rows.take(self.point.x), fn, self.loss_dtype)
            self._take_best_aux(rows.where(better))
        fallbacks = torch.where(fallback_short, rows.take(s.short_fallbacks) + 1, 0)
        rows.put(s.short_fallbacks, fallbacks)
        rows.put(self.stage, STEP)
        stop = self._notify(rows, True, it)
        stuck = (fallbacks >= self.max_rejections) & ~small & ~ftol_hit & ~stop
        self.driver.finish(rows.where(small), True, "step below step_tol", it[small])
        self.driver.finish(rows.where(ftol_hit), True, "function change below ftol", it[ftol_hit])
        self._stop(rows, stop, it)
        self.driver.finish(rows.where(stuck), False, "no descent direction from the curvature model", it[stuck])


def levenberg_marquardt(system: Callable, x0: torch.Tensor, **kwargs) -> OptimizeResult:
    """Levenberg-Marquardt: :func:`piazzi.gauss_newton` with ``method="lm"``.

    Args:
        system (Callable): ``system(x) -> (loss, g, H)``, as for :func:`piazzi.gauss_newton`.
        x0 (Tensor): starting point.
        **kwargs: any other keyword argument of :func:`piazzi.gauss_newton`.

    Returns:
        OptimizeResult: as for :func:`piazzi.gauss_newton`.

    See Also:
        - :func:`piazzi.least_squares`: the high-level interface, which runs this method by default.
    """
    return gauss_newton(system, x0, method="lm", **kwargs)
