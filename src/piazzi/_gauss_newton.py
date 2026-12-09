"""Gauss-Newton and Levenberg-Marquardt on user-supplied normal equations."""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Literal

import torch

from ._common import (
    LINALG_ERROR,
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
from ._line_search import NONMONOTONE_SEARCHES, NonmonotoneTracker, backtrack, check_nonmonotone
from ._linear_solvers import LinearSolver, resolve_linear_solver
from ._local_quadratic_model import LocalQuadraticModel
from ._manifolds import Manifold
from ._progress import with_progress

__all__ = ["gauss_newton", "levenberg_marquardt"]

# Allow coarse early steps without requiring a nearly exact linear solve far from a minimiser.
MAX_FORCING_TOLERANCE = 0.1
# A step with a larger relative normal-equation residual is not a reliable distance estimate.
DISTANCE_RESIDUAL_TOLERANCE = 1e-3


def gauss_newton(
    system: Callable,
    x0: torch.Tensor,
    *,
    method: str = "lm",
    has_aux: bool = False,
    manifold: Manifold | None = None,
    value_fun: Callable | None = None,
    max_iter: int = 100,
    max_step: float = 1.0,
    step_tol: float = 1e-5,
    ftol: float = 0.0,
    gtol: float = 0.0,
    xtol: float = 0.0,
    c1: float = 1e-4,
    max_backtracks: int = 10,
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
) -> OptimizeResult:
    """Gauss-Newton or Levenberg-Marquardt on user-supplied normal equations.

    Minimises a loss given its gradient ``g`` and a curvature model ``H`` (usually
    ``J^T W J``) at each point. Only the ``(n, n)`` system is moved to ``solve_device`` and
    solved in ``solve_dtype``: float64 on the CPU by default, which avoids float32 trouble
    and is cheap when ``n`` is small. Steps are capped so that no coordinate moves more
    than ``max_step``. The run is monotone: a step is accepted only if the loss is finite and
    does not rise, so the result is the best point evaluated. The exception is a non-monotone
    line search of Gauss-Newton (``line_search="gll"`` or ``"zh_average"``, below), which may
    accept a rise.

    - ``method="lm"`` (Levenberg-Marquardt): step ``-(H + lam D)^{-1} g``, with ``lam``
      initialised from ``tau`` and updated from the gain ratio (actual / predicted
      decrease) by Nielsen's rule. Damping grows after each rejection up to the largest
      ridge that ``solve_dtype`` can hold. If the solve fails (``torch.linalg.LinAlgError``:
      damping lost in the rounding of a singular ``H``), it grows at once to at least machine
      epsilon in the solve dtype times the largest curvature, and accepted steps no longer lower
      it below the level that worked, relative to the curvature of the current model.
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
      ``gll_memory=1`` and ``zh_eta=0`` give the monotone Armijo search.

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
    change measurably along such a step. For Levenberg-Marquardt, whose first trial from a
    point is damped, the undamped Gauss-Newton step is checked as well (one extra linear
    solve), and a trial with a non-finite value never counts. A trial point with a
    non-finite value is never accepted, and a non-finite value at ``x0`` stops the run at
    once.

    If the damped Levenberg-Marquardt solve raises ``torch.linalg.LinAlgError``, the
    iteration is rejected without a trial evaluation. The run reuses its current model and
    retries with more damping. If the solve still fails and the rejection or iteration budget
    is spent or damping cannot grow, the run stops without convergence (``damped linear solve failed``).
    A numerical failure in the optional lightly ridged distance check, used by both methods,
    provides no evidence of convergence.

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
        value_fun (Callable, optional): a cheaper ``value_fun(x) -> loss`` (or
            ``(loss, aux)``) for the trial points that are only compared (counted in ``n_fun``).
            Default: ``None``, which evaluates the whole ``system`` at such a point (counted in
            ``n_system``) and keeps its result, so that a trial that is accepted is not evaluated
            again.
        max_iter (int, optional): maximum number of iterations, accepted or rejected.
            Default: ``100``
        max_step (float, optional): largest change of any coordinate in one step (in the
            units of ``x``, or of the tangent vector). Default: ``1.0``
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
        line_search (str, optional): the Armijo test of ``method="gn"``: ``"armijo"`` (monotone),
            ``"gll"`` or ``"zh_average"`` (non-monotone, see above). Any other value than ``"armijo"``
            with ``method="lm"``, which has no line search, raises a :class:`ValueError`.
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

    Example::

        >>> t = torch.linspace(0, 1, 20, dtype=torch.float64)
        >>> y = 2 * torch.exp(-3 * t)
        >>> system = piazzi.residual_model(lambda p: p[0] * torch.exp(-p[1] * t) - y)
        >>> res = piazzi.gauss_newton(system, torch.tensor([1.0, 1.0], dtype=torch.float64))
        >>> res.x
        tensor([2.0000, 3.0000], dtype=torch.float64)
    """
    if method not in ("gn", "lm"):
        raise ValueError("method must be 'gn' or 'lm'")
    if damping not in ("identity", "marquardt"):
        raise ValueError(f"damping must be 'identity' or 'marquardt', got {damping!r}")
    if line_search not in ("armijo", *NONMONOTONE_SEARCHES):
        raise ValueError(f"line_search must be 'armijo', 'gll' or 'zh_average', got {line_search!r}")
    if method == "lm" and line_search != "armijo":
        raise ValueError(f"line_search={line_search!r} needs method='gn': Levenberg-Marquardt has no line search")
    check_nonmonotone(line_search, gll_memory, zh_eta)
    check_tolerances(ftol, gtol, xtol)
    callback = with_progress(callback, verbose)
    linear_solver = resolve_linear_solver(linear_solver)
    if inexact_linear and not callable(getattr(linear_solver, "_solve_with_options", None)):
        raise ValueError("inexact_linear requires a built-in iterative linear solver")
    # Only a solver that works on J (QR) needs the Jacobian of a least-squares system; for the others, H is
    # formed at once and J is let go, so that a large Jacobian does not outlive the assembly of H.
    needs_jacobian = "J" in getattr(linear_solver, "requires", ())
    x, shape = check_x0(x0, manifold)
    counts = {"sys": 0, "f": 0, "linear": 0}

    def count_linear(iterations):
        counts["linear"] += iterations

    def eval_sys(xv):
        with torch.no_grad():
            out = system(xv.reshape(shape))
        counts["sys"] += 1
        # A tuple's g and H are copied, once, on the solve side: a system may write into the same output buffers at
        # every call, and the solver keeps g and H of the current point while it evaluates trial points.
        m = LocalQuadraticModel._from_system_output(out, has_aux, copy=False)
        if not needs_jacobian:
            m = m._as_normal()  # formed in the objective's dtype, as the system used to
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
            loss = value_fun(xv.reshape(shape))
        if isinstance(loss, tuple):  # a value_fun that also returns aux
            loss = loss[0]
        counts["f"] += 1
        return loss.detach(), None, None

    def noise(f_val):
        """Rounding noise of a loss value ``f_val`` in the objective's dtype."""
        return 8 * torch.finfo(f.dtype).eps * abs(f_val)

    def short(step_vec, x_at):
        """Whether a step is below ``step_tol`` (max-norm) or ``xtol`` (relative, 2-norm) from ``x_at``."""
        if step_vec.abs().max().item() < step_tol:
            return True
        return xtol > 0 and relative_step_small(
            xtol, x_at, retract(manifold, x_at, transfer(step_vec, x_at.device, x_at.dtype))
        )

    def at_noise_floor(f_new, f_val, step):
        # A step below step_tol whose value went up by no more than rounding noise: we are at a
        # minimiser to working precision, so the step counts as accepted (and converged).
        return step < step_tol and f_new <= f_val + noise(f_val)

    def below_noise(pred, f_new, f_val):
        # The model promises less than rounding noise and the value did not measurably go up:
        # a failed step here means we are at a minimiser to working precision.
        return pred <= noise(f_val) and math.isfinite(f_new) and f_new <= f_val + noise(f_val)

    def armijo_ok(fn, f_val, t, gtd, d):
        # A non-finite trial value (NaN, or -inf, which would pass `<=`) is never accepted. The
        # noise-floor acceptance looks at the full step d, not t * d: backtracking shortens the
        # step without the minimiser being closer, so a flat backtracked trial is no evidence
        # of a minimiser (accepting it made the run repeat the same search until max_iter).
        # A non-monotone search compares with its reference loss instead of the current one, but never with less:
        # a step accepted on the noise floor may rise above the Zhang-Hager average, which would then lie below
        # the current loss and make the test stricter than monotone Armijo (Zhang and Hager's C_k >= f_k).
        ref = f_val if tracker is None else max(tracker.reference, f_val)
        return math.isfinite(fn) and (fn <= ref + c1 * t * gtd or at_noise_floor(fn, f_val, d.abs().max().item()))

    curvature_seen: list[torch.Tensor | None] = [None]  # largest diag(H) seen so far (marquardt)

    # The scale of H for identity damping (tau * max diag(H), the ridge of Gauss-Newton). A matrix-free model without
    # a diagonal gets an estimate of the largest eigenvalue from a few products, made once, at the first model.
    estimates: dict[str, float] = {}

    def curvature_scale(mc, kind):
        """``max(diag(H))`` or ``mean(diag(H))``, estimated once from products for a model without the diagonal."""
        if mc.has_diag:
            return (mc.diag().max() if kind == "max" else mc.diag().mean()).item()
        if kind not in estimates:
            estimates[kind] = mc._norm_estimate() if kind == "max" else mc._mean_diag_estimate()
        return estimates[kind]

    def damping_vector(mc, lam, current=False):
        if damping == "identity":
            return torch.full_like(mc.g, lam)
        diag = mc.diag()
        if method == "lm" and not current:
            # MINPACK's scaling: the largest curvature seen so far, so that a coordinate whose curvature
            # collapses (an exponential saturating, say) is not damped less and less. The ridge of
            # Gauss-Newton keeps the current curvature: the line search has no damping to adapt. So do
            # the lightly ridged steps that judge the distance to the minimiser (current=True): a ridge
            # scaled by a curvature that has since collapsed would shorten them and look like convergence.
            seen = curvature_seen[0]
            diag = diag if seen is None or seen.shape != diag.shape else torch.maximum(seen, diag)
            curvature_seen[0] = diag
        max_diag = diag.max()
        scale = max_diag.item()
        diag = diag.clamp(min=1e-12 * scale)
        if lam > solve_info.max:
            # The cap bounds lam * max(D). With small D, casting lam alone to the solve dtype can overflow.
            return diag if scale == 0 else (diag / max_diag) * (lam * scale)
        return lam * diag

    def curvature_seen_max():
        seen = curvature_seen[0]
        return 0.0 if seen is None else seen.max().item()

    def predicted_decrease(mc, d):
        """Decrease of the loss that the quadratic model predicts for the step ``d``."""
        return -(torch.dot(mc.g, d) + 0.5 * torch.dot(d, mc.matvec(d))).item()

    # The Gauss-Newton step estimates the distance to the minimiser only when its ridge is light:
    # the distance checks use their own (at most the default) ridge, and the Gauss-Newton
    # method's shortcuts below are skipped when a large gn_ridge damps its step.
    check_ridge = min(gn_ridge, 1e-6)
    gn_step_is_distance = gn_ridge <= 1e-3 and not inexact_linear

    def descent_or_none(gc, d):
        """``d`` if it is a descent direction, else None: no estimate of the distance."""
        return d if torch.dot(gc, d).item() < 0 else None

    def gauss_newton_step(mc):
        """The lightly ridged Gauss-Newton descent step, or None if unavailable."""
        if inexact_linear:
            # Even a light ridge can hide a large error in a weakly constrained direction, so the undamped step is
            # tried first, and trusted only with a small normal-equation residual. Where it has none (a singular
            # or very ill-conditioned H), the lightly ridged step below, solved at the configured tolerance as
            # without inexact_linear, is the estimate.
            try:
                d = descent_or_none(mc.g, solve(mc, 0.0, cap_step=False))
            except LINALG_ERROR:
                d = None
            if d is not None:
                residual = torch.linalg.vector_norm(mc.matvec(d) + mc.g)
                if residual <= DISTANCE_RESIDUAL_TOLERANCE * torch.linalg.vector_norm(mc.g):
                    return d
        ridge = check_ridge * (curvature_scale(mc, "mean") if damping == "identity" else 1.0)
        try:
            d = solve(mc, ridge, current=True)
        except LINALG_ERROR:
            return None
        return descent_or_none(mc.g, d)

    def gauss_newton_unmoved(mc, x):
        """Whether the Gauss-Newton step from ``x`` leaves it unmoved."""
        d = gauss_newton_step(mc)
        return d is not None and unmoved(manifold, x, retract(manifold, x, transfer(d, x.device, x.dtype)))

    def solve(mc, lam, current=False, tolerance=None, *, cap_step=True):
        return solve_damped(mc, damping_vector(mc, lam, current), tolerance, cap_step=cap_step)

    def solve_damped(mc, damp, tolerance=None, *, cap_step=True):
        d = mc._solve(damp, linear_solver, report_iterations=count_linear, tolerance=tolerance)
        return d * min(1.0, max_step / max(d.abs().max().item(), 1e-12)) if cap_step else d

    tracker: NonmonotoneTracker | None = None

    def result(n_iter, converged, message):
        bx, bf, baux = (x, f, aux) if tracker is None else tracker.point
        # As in piazzi.lbfgs: a stopping rule met at an iterate other than the point returned (whose loss is
        # lower by more than rounding noise, and which the run left without stopping) says nothing about it.
        if converged and tracker is not None and not torch.equal(bx, x):
            converged = False
            message = f"{message} at the last iterate, which is not the best accepted point"
        return OptimizeResult(
            x=bx.reshape(shape),
            fun=bf,
            aux=baux,
            n_iter=n_iter,
            n_system=counts["sys"],
            n_fun=counts["f"],
            converged=converged,
            message=message,
            n_linear_iter=counts["linear"],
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
            best_fun=None if tracker is None else tracker.point[1].clone(),
        )
        return bool(callback(info))

    f, aux, mc = eval_sys(x)
    if not torch.isfinite(f):
        return result(0, False, "objective is not finite at x0")
    if mc.g.numel() == 0:  # a manifold with no degrees of freedom (e.g. Subset with every entry fixed)
        return result(0, True, "no free parameters")
    if method == "gn":
        tracker = NonmonotoneTracker.create(line_search, gll_memory, zh_eta, x, f, aux)
    gc = mc.g
    solve_info = torch.finfo(solve_dtype)
    initial_gradient = None

    def curvature_unit(mc):
        """What ``lam`` multiplies: ``max(diag H)`` for identity damping, 1 for Marquardt damping (``D = diag H``)."""
        return curvature_scale(mc, "max") if damping == "identity" else 1.0

    lam = tau * curvature_unit(mc)
    nu, rejections = 2.0, 0
    ridge_cap = solve_info.max / 8.0  # the largest ridge that H + ridge * D can hold

    # The smallest damping that worked after a failed solve, relative to curvature_unit: a failure shows that
    # the damping is lost in the rounding of the solve, so accepted steps stop lowering it below this level.
    # Without a failure there is no floor: a fixed one (eps * curvature) over-damps the small-curvature coordinates
    # of badly scaled problems.
    floor_ratio = 0.0

    def lam_floor(mc):
        return floor_ratio * curvature_unit(mc) if floor_ratio > 0 else 0.0  # no floor: no read of the curvature

    def raised_damping(mc, lam, nu, *, solve_failed=False):
        # Bound lam * max(D) so repeated rejections cannot overflow the solve dtype; never lower
        # an initial ridge already above the cap. A zero initial ridge can grow after a failed solve,
        # which jumps at least to the rounding level of the solve: less changes nothing in H + lam D.
        d_max = 1.0 if damping == "identity" else max(mc.diag().max().item(), curvature_seen_max(), 1e-300)
        increased = lam * nu
        if solve_failed:
            increased = max(increased, solve_info.eps * curvature_unit(mc), solve_info.tiny)
        return max(lam, min(increased, ridge_cap / d_max))

    short_fallbacks = 0  # Gauss-Newton: gradient steps below step_tol in a row (see below)
    # Evidence from LM's first trial at the current point. A failed first solve leaves it unset,
    # so a later, more heavily damped trial cannot establish convergence from its small prediction.
    # The first trial's point is kept, and whether it left x unmoved is found out on the first rejection that asks.
    pred_first, first_x, first_unmoved, gn_checked, gn_pred = math.inf, None, None, None, None
    aux_new, mc_new = aux, mc
    f_val = f.item()  # the loss of the current point, read once: kept until the point changes
    checked = None  # the model last checked: a rejected trial or a failed solve leaves mc unchanged
    tolerance = None
    for it in range(max_iter):
        f_start = f
        if mc is not checked:
            checked = mc
            if not mc._is_finite():
                return result(it, False, "gradient or curvature is not finite")
            g_max = gc.abs().max().item()
            if g_max == 0:  # stationary, and H may be singular (e.g. J = 0)
                return result(it, True, "gradient is zero")
            if gradient_small(gtol, g_max):
                return result(it, True, "gradient below gtol")
            if inexact_linear:
                if initial_gradient is None:
                    initial_gradient = g_max
                tolerance = MAX_FORCING_TOLERANCE * math.sqrt(min(g_max / initial_gradient, 1.0))
        if method == "gn":
            try:
                gn_step = solve(
                    mc, gn_ridge * (curvature_scale(mc, "mean") if damping == "identity" else 1.0), tolerance=tolerance
                )
            except LINALG_ERROR:
                gn_step = None
            if gn_step is not None and (gtd := torch.dot(gc, gn_step).item()) < 0:
                d, newton = gn_step, True
            else:
                newton = False
                d = -gc * min(1.0, max_step / gc.abs().max().item())
                gtd = torch.dot(gc, d).item()
            t = 1.0
            dx = transfer(d, x.device, x.dtype)
            x_new = retract(manifold, x, dx)
            distance = newton and gn_step_is_distance  # d estimates the distance to the minimiser
            if torch.equal(x_new, x):  # the step does not change x at all: nothing to evaluate
                stationary = distance or (inexact_linear and newton and gauss_newton_unmoved(mc, x))
                notify(it, f_start, False)
                if stationary:
                    return result(it + 1, True, "step below the resolution of x")
                return result(it + 1, False, "line search failed")
            f_new, aux_new, mc_new = eval_sys(x_new)
            fn = f_new.item()
            full_unmoved = distance and math.isfinite(fn) and unmoved(manifold, x, x_new)

            def evaluate(t_next, x=x, dx=dx):
                nonlocal x_new, f_new, aux_new, mc_new
                x_new = retract(manifold, x, t_next * dx)
                if torch.equal(x_new, x):  # backtracked to a step that does not change x: failure
                    return None
                mc_new = None  # the model of the trial that failed is let go before the next one is evaluated
                f_new, aux_new, mc_new = eval_trial(x_new)
                return f_new.item()

            t, fn, ok = backtrack(
                t,
                fn,
                lambda f, t_, f_val=f_val, gtd=gtd, d=d: armijo_ok(f, f_val, t_, gtd, d),
                lambda t_, _: 0.5 * t_,
                evaluate,
                max_backtracks,
            )
            if torch.equal(x_new, x) or not ok:
                if full_unmoved:
                    notify(it, f_start, False)
                    return result(it + 1, True, "step below the resolution of x")
                # Only a Gauss-Newton step says, by a predicted decrease below the noise, that the minimiser is
                # reached: the gradient step of the fallback does not (a small gradient is not a small distance).
                at_noise = newton and below_noise(-gtd, fn, f_val)
                if at_noise and inexact_linear:
                    strict_step = gauss_newton_step(mc)
                    at_noise = strict_step is not None and below_noise(-torch.dot(gc, strict_step).item(), fn, f_val)
                notify(it, f_start, False)
                if at_noise:
                    return result(it + 1, True, "predicted decrease below rounding noise")
                return result(it + 1, False, "line search failed")
            if mc_new is None:
                f_new, aux_new, mc_new = eval_sys(x_new)
                fn = f_new.item()
                # The bound of a non-monotone search allows a rise: the loss of the full evaluation must keep to it
                # too, or a value_fun that disagrees with the system could take the run uphill without limit.
                if tracker is not None and not armijo_ok(fn, f_val, t, gtd, d):
                    notify(it, f_start, False)
                    return result(it + 1, False, "value_fun disagrees with objective at accepted trial")
            # The full step, not the backtracked t * d: backtracking shortens the step without the
            # minimiser being any closer, so only the full step estimates the distance to it. A
            # large gn_ridge damps the step itself: then the lightly ridged one is judged instead.
            step_vec = d
            if short(d, x) and newton and not gn_step_is_distance:
                step_vec = gauss_newton_step(mc)
            # A gradient step (the fallback of an indefinite H or a failed solve) is no estimate of the distance
            # to the minimiser, only of the size of the gradient: it never ends the run as converged. The run goes
            # on (the next solve may succeed) and ends on a zero gradient, `gtol`, `ftol` or `max_iter`.
            small_step = newton and step_vec is not None and short(step_vec, x)
            # The change of the loss over a gradient step is as little an estimate of the distance as its length.
            ftol_hit = newton and function_change_small(ftol, f_val, fn)
            fallback_short = not newton and short(d, x)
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
            continue
        # Levenberg-Marquardt.
        try:
            damp = damping_vector(mc, lam)
            d = solve_damped(mc, damp, tolerance)
        except LINALG_ERROR:
            if notify(it, f_start, False):
                return result(it + 1, False, "stopped by callback")
            rejections += 1
            next_lam = raised_damping(mc, lam, nu, solve_failed=True)
            if rejections >= max_rejections or next_lam == lam or it + 1 == max_iter:
                return result(it + 1, False, "damped linear solve failed")
            floor_ratio = max(floor_ratio, next_lam / max(curvature_unit(mc), solve_info.tiny))
            lam, nu = next_lam, nu * 2.0
            continue
        pred = predicted_decrease(mc, d)
        if rejections == 0:
            # The prediction of the first trial from this point: rejections raise lam and shrink
            # later predictions, which must not pass for convergence far from a minimiser.
            pred_first = pred
        x_new = retract(manifold, x, transfer(d, x.device, x.dtype))
        if rejections == 0:
            # The first trial is damped, so its size alone does not estimate the distance to the
            # minimiser: when it leaves x unmoved, the Gauss-Newton step is checked as well, once.
            first_x, first_unmoved, gn_checked, gn_pred = x_new, None, None, None
        # A trial that does not change x at all (heavy damping) is rejected without evaluating
        # it: accepting it would count as a step below step_tol anywhere.
        moved = not torch.equal(x_new, x)
        if not moved:
            f_new, mc_new = f, None  # nothing is evaluated: the model is not known
        elif rejections == 0:  # after an accepted step the trial is usually accepted too
            f_new, aux_new, mc_new = eval_sys(x_new)
        else:
            f_new, aux_new, mc_new = eval_trial(x_new)
        fn = f_new.item()
        rho = (f_val - fn) / max(pred, 1e-20)
        # At a minimiser the model predicts no decrease (pred = 0), so the gain ratio is 0 and
        # would reject the zero step forever; accept it when the value did not go up. Likewise
        # a tiny step whose decrease is lost to rounding (pred ~ 1e-32) is accepted.
        # A non-finite trial value is never accepted: -inf would give rho = +inf.
        accept = rho > 0 or (pred <= 0 and fn <= f_val) or at_noise_floor(fn, f_val, d.abs().max().item())
        if inexact_linear:
            accept = accept and fn <= f_val
        if moved and math.isfinite(fn) and accept:
            f_next = fn
            if mc_new is None:
                f_new, aux_new, mc_new = eval_sys(x_new)
                f_next = f_new.item()
            lam = max(min(lam, lam_floor(mc_new)), lam * max(1.0 / 3.0, 1.0 - (2.0 * rho - 1.0) ** 3))
            nu, rejections = 2.0, 0
            pred_first, first_x, first_unmoved, gn_checked, gn_pred = math.inf, None, None, None, None
            converged = False
            if short(d, x):
                # The damped step is short, which may only mean that lam is large: the undamped
                # Gauss-Newton step from the same point (one extra solve, no evaluation, unless
                # the damping is light) is what estimates the distance to the minimiser. Without
                # a Gauss-Newton descent step there is no such estimate, and no convergence.
                # With light damping (at most 1e-3 of the curvature on every coordinate), the damped step
                # is already the Gauss-Newton step to within 0.1 %: no separate Gauss-Newton solve needed.
                # Without the diagonal of H there is no per-coordinate curvature to compare with: never lightly damped.
                lightly_damped = not inexact_linear and mc.has_diag and bool((damp <= 1e-3 * mc.diag().abs()).all())
                d_gn = descent_or_none(gc, d) if lightly_damped else gauss_newton_step(mc)
                converged = d_gn is not None and short(d_gn, x)
            ftol_hit = function_change_small(ftol, f_val, fn)
            x, f, aux, f_val = x_new, f_new, aux_new, f_next
            mc = mc_new
            gc = mc.g
            stop = notify(it, f_start, True)
            if converged:
                return result(it + 1, True, "step below step_tol")
            if ftol_hit:
                return result(it + 1, True, "function change below ftol")
            if stop:
                return result(it + 1, False, "stopped by callback")
        else:
            mc_new = None  # a rejected trial's model is not kept through the next solve
            lam = raised_damping(mc, lam, nu)
            nu *= 2.0
            rejections += 1
            if first_x is not None and math.isfinite(fn):
                if first_unmoved is None:  # x is unchanged since the first trial
                    first_unmoved = unmoved(manifold, x, first_x)
                if first_unmoved:
                    if gn_checked is None:
                        gn_checked = gauss_newton_unmoved(mc, x)
                    if gn_checked:
                        notify(it, f_start, False)
                        return result(it + 1, True, "step below the resolution of x")
            if below_noise(pred_first, fn, f_val):
                # The damped first trial's prediction may be small only because lam is large:
                # the undamped Gauss-Newton step's prediction must be below the noise too.
                if gn_pred is None:  # without a Gauss-Newton descent step, no evidence (inf)
                    d_gn = gauss_newton_step(mc)
                    gn_pred = math.inf if d_gn is None else predicted_decrease(mc, d_gn)
                if below_noise(gn_pred, fn, f_val):
                    notify(it, f_start, False)
                    return result(it + 1, True, "predicted decrease below rounding noise")
            stop = notify(it, f_start, False)
            if rejections >= max_rejections:
                return result(it + 1, False, "too many rejected steps in a row")
            if stop:
                return result(it + 1, False, "stopped by callback")
    return result(max_iter, False, "max_iter reached")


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
