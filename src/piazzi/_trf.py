"""Trust Region Reflective on user-supplied normal equations, with optional bounds.

After Branch, Coleman and Li, "A Subspace, Interior, and Conjugate Gradient Method for Large-Scale
Bound-Constrained Minimization Problems" (SIAM J. Sci. Comput. 21, 1999), and SciPy's
``scipy.optimize._lsq.trf``, rewritten for the ``(loss, g, H)`` systems of :func:`piazzi.gauss_newton`.

Without bounds this is a plain trust-region method that solves the subproblem accurately (More, as in
MINPACK). With bounds, the Coleman-Li scaling ``D = diag(v^0.5)`` reshapes the trust region so that
large steps towards a bound are not allowed, the iterates stay strictly feasible, and the best of the
trust-region step, its reflection from the first bound it meets and the Cauchy step is taken.

In the "hat" variables ``x = D x_h`` the model is ``0.5 p_h^T B_h p_h + g_h^T p_h`` with ``g_h = D g`` and
``B_h = D H D + diag(g * dv)``, where ``v`` and its derivative ``dv`` are defined in :func:`_cl_scaling`.
"""

from __future__ import annotations

import math
from collections.abc import Callable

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
from ._dogleg import _Subspace
from ._linear_solvers import LinearSolver, resolve_linear_solver
from ._local_quadratic_model import LocalQuadraticModel
from ._manifolds import Manifold
from ._progress import with_progress
from ._sparse import all_finite, diagonal, is_sparse, matvec

__all__ = ["trf"]

THETA_MIN = 0.995  # how far a step may go towards a bound (SciPy's theta)


def _cl_scaling(x, g, lb, ub):
    """Coleman-Li scaling vector ``v`` and its derivative ``dv`` (see SciPy's ``CL_scaling_vector``).

    ``v`` is the distance to the bound that the anti-gradient points at (if finite), else 1.
    """
    v = torch.ones_like(x)
    dv = torch.zeros_like(x)
    upper = (g < 0) & torch.isfinite(ub)
    v[upper], dv[upper] = (ub - x)[upper], -1.0
    lower = (g > 0) & torch.isfinite(lb)
    v[lower], dv[lower] = (x - lb)[lower], 1.0
    return v, dv


def _step_size_to_bound(x, s, lb, ub):
    """The positive ``t`` at which ``x + t s`` first reaches a bound, and which entries hit it (sign of ``s``)."""
    nonzero = s != 0
    steps = torch.full_like(x, math.inf)
    steps[nonzero] = torch.maximum((lb - x)[nonzero] / s[nonzero], (ub - x)[nonzero] / s[nonzero])
    min_step = steps.min().item()
    return min_step, (steps == min_step) * torch.sign(s)


def _in_bounds(x, lb, ub):
    return bool(((x >= lb) & (x <= ub)).all())


def _intersect_trust_region(x, s, radius):
    """The negative and positive ``t`` with ``|x + t s| = radius`` for ``x`` inside the ball."""
    a = torch.dot(s, s).item()
    b = torch.dot(x, s).item()
    c = torch.dot(x, x).item() - radius**2
    d = math.sqrt(max(b * b - a * c, 0.0))
    q = -(b + math.copysign(d, b))
    t1, t2 = q / a, (c / q if q != 0 else 0.0)
    return (t1, t2) if t1 < t2 else (t2, t1)


def _minimize_quadratic_1d(a, b, lo, hi, c=0.0):
    """Minimum ``(t, value)`` of ``a t^2 + b t + c`` on ``[lo, hi]``."""
    candidates = [lo, hi]
    if a != 0:
        extremum = -0.5 * b / a
        if lo < extremum < hi:
            candidates.append(extremum)
    values = [t * (a * t + b) + c for t in candidates]
    i = min(range(len(candidates)), key=values.__getitem__)
    return candidates[i], values[i]


def _make_strictly_feasible(x, lb, ub, rstep=0.0):
    """Move entries at or beyond a bound (within ``rstep``, relative) just inside it.

    With ``rstep = 0`` an entry moves to the adjacent floating-point number inside the bound; with
    ``rstep > 0`` to ``rstep * max(1, |bound|)`` from it (SciPy's ``make_strictly_feasible``). Done on the
    CPU in ``x``'s dtype (``torch.nextafter`` is not available everywhere).
    """
    dev = x.device
    xc, lbc, ubc = x.cpu().clone(), lb.cpu(), ub.cpu()
    below = torch.isfinite(lbc) & (xc - lbc <= rstep * lbc.abs().clamp(min=1))
    above = torch.isfinite(ubc) & (ubc - xc <= rstep * ubc.abs().clamp(min=1))
    if rstep == 0:
        xc[below] = torch.nextafter(lbc, ubc)[below]
        xc[above] = torch.nextafter(ubc, lbc)[above]
    else:
        xc[below] = (lbc + rstep * lbc.abs().clamp(min=1))[below]
        xc[above] = (ubc - rstep * ubc.abs().clamp(min=1))[above]
    bad = (xc < lbc) | (xc > ubc)  # the bounds are one ulp apart: take the middle
    xc[bad] = 0.5 * (lbc[bad] + ubc[bad])
    return xc.to(dev)


def _scale_inverse(H, damping, previous=None):
    """Inverse variable scale: 1, or with Marquardt damping the column norms ``sqrt(diag H)`` (the largest seen)."""
    if damping == "identity":
        return torch.ones(H.shape[0], dtype=H.dtype, device=H.device)
    norms = diagonal(H).clamp(min=0).sqrt()
    norms[norms == 0] = 1.0
    return norms if previous is None else torch.maximum(previous, norms)


def _default_radius(x, g, H, lb, ub, damping):
    """SciPy's initial radius: the norm of ``x`` in the scaled variables, or 1 if that is 0."""
    v, dv = _cl_scaling(x, g, lb, ub)
    scale_inv = _scale_inverse(H, damping)
    v[dv != 0] *= scale_inv[dv != 0]
    return (x * scale_inv / v.sqrt()).norm().item() or 1.0


def _solve_more(lam, V, gt, radius, alpha0, rtol=0.01, max_iter=10):
    """More's trust-region solve in the eigenbasis of ``B_h`` (SciPy's ``solve_lsq_trust_region``).

    ``lam`` are the (non-negative) eigenvalues, ``V`` the eigenvectors and ``gt = V^T g_h``. Returns
    ``(p_h, alpha)`` with ``(B_h + alpha I) p_h = -g_h`` and ``|p_h| = radius`` (or the Newton step, ``alpha = 0``).
    When the scaling is so extreme that the root finding under- or overflows (bounds near the largest float),
    it returns the steepest-descent step to the trust-region boundary and ``alpha = None``.
    """
    eps = torch.finfo(lam.dtype).eps
    full_rank = lam[-1].item() > 0 and lam[0].item() > eps * lam.numel() * lam[-1].item()  # ascending order

    def phi_and_derivative(alpha):
        denom = lam + alpha
        p_norm = (gt / denom).norm().item()
        slope = ((gt**2) / denom**3).sum().item()
        if not (p_norm > 0 and slope > 0 and math.isfinite(p_norm) and math.isfinite(slope)):
            raise ArithmeticError  # an under- or overflow
        return p_norm - radius, -slope / p_norm

    def iterate():
        if full_rank:
            p = -V @ (gt / lam)
            if p.norm().item() <= radius:
                return p, 0.0
        alpha_upper = gt.norm().item() / radius
        if full_rank:
            phi, phi_prime = phi_and_derivative(0.0)
            alpha_lower = -phi / phi_prime
        else:
            alpha_lower = 0.0
        if alpha0 is None or (not full_rank and alpha0 == 0):
            alpha = max(0.001 * alpha_upper, (alpha_lower * alpha_upper) ** 0.5)
        else:
            alpha = alpha0
        for _ in range(max_iter):
            if alpha < alpha_lower or alpha > alpha_upper:
                alpha = max(0.001 * alpha_upper, (alpha_lower * alpha_upper) ** 0.5)
            phi, phi_prime = phi_and_derivative(alpha)
            if phi < 0:
                alpha_upper = alpha
            ratio = phi / phi_prime
            alpha_lower = max(alpha_lower, alpha - ratio)
            alpha -= (phi + radius) * ratio / radius
            if abs(phi) < rtol * radius:
                break
        p = -V @ (gt / (lam + alpha))
        p_norm = p.norm().item()
        if not (p_norm > 0 and math.isfinite(p_norm)):
            raise ArithmeticError
        return p * (radius / p_norm), alpha

    try:
        return iterate()
    except ArithmeticError:
        return -V @ (gt / gt.norm()) * radius, None


def trf(
    system: Callable,
    x0: torch.Tensor,
    *,
    bounds: tuple | None = None,
    manifold: Manifold | None = None,
    tr_solver: str = "auto",
    has_aux: bool = False,
    value_fun: Callable | None = None,
    max_iter: int = 100,
    step_tol: float = 1e-5,
    ftol: float = 0.0,
    gtol: float = 0.0,
    xtol: float = 0.0,
    initial_radius: float | None = None,
    max_rejections: int = 20,
    first_trial: str = "auto",
    damping: str = "identity",
    solve_dtype: torch.dtype = torch.float64,
    solve_device: str | torch.device = "cpu",
    linear_solver: LinearSolver | str | None = None,
    callback: Callback | None = None,
    verbose: bool | int = False,
) -> OptimizeResult:
    """Trust Region Reflective on user-supplied normal equations, with optional bound constraints.

    Minimises a loss given its gradient ``g`` and a curvature model ``H`` (usually ``J^T J``) at each
    point, like :func:`piazzi.gauss_newton`, subject to ``lb <= x <= ub``. It is SciPy's ``method="trf"``
    of :func:`scipy.optimize.least_squares` (Branch, Coleman and Li, 1999) on normal equations.

    With ``bounds``, the Coleman-Li scaling ``D = diag(sqrt(v))`` of the trust region (``v`` is the
    distance to the bound that the anti-gradient points at, if finite, else 1) forbids large steps
    towards a bound, the iterates stay strictly inside the bounds, and the trial step is the best
    (by the model) of the constrained trust-region step, that step reflected from the first bound it
    meets, and the constrained Cauchy step. The optimality measure is the scaled gradient ``v * g``,
    which vanishes at a bound-constrained minimiser. Without bounds the method is a trust-region method
    whose subproblem is solved accurately: Levenberg-Marquardt's ``(H + alpha D^-2) p = -g`` with the
    ``alpha`` that puts the step on the trust-region boundary (More's algorithm, as in MINPACK), which
    needs no tuning of a damping parameter.

    Without bounds, ``manifold`` keeps ``x`` on a manifold: ``x0`` is first moved onto it with
    ``manifold.project``, and each tangent step is retracted with ``manifold.plus``. The system and
    value function see ambient points, while the trust region, ``g`` and ``H`` use tangent coordinates.
    The initial radius is measured from the local origin (so it defaults to 1), and the resolution test
    uses the manifold's entry scales. A value-only trial that would be accepted is then checked with the
    full system (counted in ``n_system``, and its model kept for the next iteration): it is accepted if the
    system's loss is finite and at most ``f + 8 * eps * |f|`` (the rounding noise of the current loss ``f``),
    since the two compute the loss on different code paths. Points on the manifold that were just rejected
    are not evaluated again.

    Two ways to solve the trust-region subproblem, ``tr_solver``:

    - ``"exact"``: eigendecomposition of the scaled curvature (``O(n^3)`` per linearisation) and More's
      root finding, which costs ``O(n)`` per trial. A dense ``H`` only.
    - ``"subspace"``: the minimiser of the model in the plane of the scaled gradient and an approximate
      Gauss-Newton step (``linear_solver``, with a ridge that grows as the trust region shrinks), as in
      SciPy's ``tr_solver="lsmr"`` and :func:`piazzi.dogleg`'s subspace variant. It needs only products
      with ``H`` and the linear solves, so it handles a sparse ``H``.

    ``"auto"`` picks ``"exact"`` for a dense ``H`` and ``"subspace"`` for a sparse one.

    The radius follows SciPy: a trial with gain ratio below 0.25 sets it to a quarter of the step, one above
    0.75 that hit the boundary doubles it, and a trial with a non-finite value sets it to a quarter of the
    step. A trial is accepted if the loss decreased. Evaluations follow :func:`piazzi.dogleg`: the first
    trial from a linearisation evaluates the full system or only the value (``first_trial``), later trials
    only the value, and an accepted value-only trial is followed by a full evaluation at that point. That
    needs a ``value_fun``: without one every trial is a full evaluation (counted in ``n_system``), kept if the
    trial is accepted.

    ``gtol``, ``ftol`` and ``xtol`` (all off by default) add the stopping rules of the same names, with the
    messages ``gradient below gtol``, ``function change below ftol`` and ``step below step_tol``. ``gtol`` is
    judged on the scaled gradient, as in SciPy.

    The run stops, as converged, when the scaled gradient is exactly zero; once a step is accepted from
    a point whose Gauss-Newton step (``p = -B^-1 g`` in the scaled model, which near a bound is of the
    order of the distance to it) is below ``step_tol`` in max-norm; when a trial fails and the
    Gauss-Newton step leaves ``x`` unmoved (64 units in the last place of each entry) or the model
    predicts less than the rounding noise ``8 * eps * |loss|`` for it; or when a trial step below
    ``step_tol`` has a predicted decrease below that noise and the radius has shrunk below its initial
    value (the trust region collapsed, as at a singular minimiser; a tiny initial radius, from an ``x0`` on a
    bound, is no collapse). A Gauss-Newton step from a heavily regularised subspace solve is no distance estimate
    and ends no run. A trial with a non-finite value is never accepted, and a non-finite value at ``x0``
    stops the run at once.

    Args:
        system (Callable): ``system(x) -> model``, a :class:`piazzi.LocalQuadraticModel`, or the tuple
            ``(loss, g, H)`` (``(loss, g, H, aux)`` with ``has_aux=True``), as for :func:`piazzi.gauss_newton`.
            A Jacobian model is turned into its normal equations at once, since this method works on ``H``.
        x0 (Tensor): starting point, of any shape. With ``bounds`` it must lie within them; entries on a
            bound are moved to the interior.

    Keyword Args:
        bounds (tuple, optional): ``(lb, ub)``, each a float or a tensor of the shape of ``x0``, with no
            broadcasting of other shapes (``-inf`` / ``inf`` for no bound). Every ``lb`` must be strictly less than the
            matching ``ub``. Default: ``None``, which is no bounds.
        manifold (Manifold, optional): retraction from tangent coordinates to ambient points of shape
            ``x0.shape``. Cannot be combined with ``bounds``. Default: ``None``
        tr_solver (str, optional): ``"auto"``, ``"exact"`` or ``"subspace"``. Default: ``"auto"``
        has_aux (bool, optional): whether ``system`` also returns an auxiliary output (any tree of
            tensors), returned detached in ``result.aux`` and ``info.aux``. Default: ``False``
        value_fun (Callable, optional): a cheaper ``value_fun(x) -> loss`` (or ``(loss, aux)``) for the
            trial points that are only compared (counted in ``n_fun``). Default: ``None``, which evaluates the
            whole ``system`` at such a point (counted in ``n_system``) and keeps its result, so that a trial that
            is accepted is not evaluated again.
        max_iter (int, optional): maximum number of iterations, accepted or rejected. Default: ``100``
        step_tol (float, optional): the Gauss-Newton step's max-norm below which an accepted step ends
            the run as converged. Default: ``1e-5``
        ftol (float, optional): stop, as converged, after an accepted step that changes the loss by at
            most ``ftol * max(|f_old|, |f_new|)``. Default: ``0.0``, which is off.
        gtol (float, optional): stop, as converged, once the max-norm of the scaled gradient ``v * g``
            (the plain gradient without ``bounds``) is at most ``gtol``, checked at every point including
            ``x0``. A scaled gradient that is exactly zero always stops the run. Default: ``0.0``
        xtol (float, optional): like ``step_tol`` but relative: the Gauss-Newton step also counts as below
            tolerance when the 2-norm of the change of ``x`` along it is at most ``xtol * (xtol + |x|)``.
            Default: ``0.0``
        initial_radius (float, optional): initial trust-region radius in the scaled variables.
            Default: ``None``, which is the norm of ``x0`` in the scaled variables, ``|x0 * scale_inv / sqrt(v)|``
            (``1`` if that is zero or a manifold is supplied), as in SciPy, with ``scale_inv`` the column
            norms ``sqrt(diag(H))`` for ``damping="marquardt"`` and 1 otherwise. An ``x0`` on a bound gives a tiny
            radius, which doubles with every good step.
        max_rejections (int, optional): stop after this many rejected trials in a row. Default: ``20``
        first_trial (str, optional): ``"system"``, ``"value"`` or ``"auto"``, as for :func:`piazzi.dogleg`.
            Default: ``"auto"``
        damping (str, optional): ``"identity"`` or ``"marquardt"``: with ``"marquardt"`` the variables are
            scaled by the inverse column norms ``sqrt(diag(H))`` (the largest seen so far), which is
            ``x_scale="jac"`` of :func:`scipy.optimize.least_squares`. Default: ``"identity"``
        solve_dtype (torch.dtype, optional): dtype of the linear algebra. Default: ``torch.float64``
        solve_device (str or torch.device, optional): device of the linear algebra. Default: ``"cpu"``
        linear_solver (LinearSolver or str, optional): ``solver(model, damping) -> d``, for ``tr_solver="subspace"``
            (see :func:`piazzi.gauss_newton`). Default: ``None``
        callback (Callable, optional): called with an :class:`piazzi.IterationInfo` after every iteration,
            accepted or not; returning ``True`` stops the run. Default: ``None``
        verbose (bool or int, optional): print a table of the run's progress with
            :func:`piazzi.print_progress`. Default: ``False``

    Returns:
        OptimizeResult: as for :func:`piazzi.gauss_newton`. With ``bounds``, ``x`` is strictly inside them.

    See Also:
        - :func:`piazzi.least_squares`: the high-level interface, which runs this method with
          ``method="trf"`` and ``bounds``.
        - :func:`piazzi.dogleg`: Powell's trust-region method, with bounds in rectangular mode.

    Example::

        >>> t = torch.linspace(0, 1, 20, dtype=torch.float64)
        >>> y = 2 * torch.exp(-3 * t)
        >>> system = piazzi.residual_model(lambda p: p[0] * torch.exp(-p[1] * t) - y)
        >>> res = piazzi.trf(system, torch.tensor([1.0, 1.0], dtype=torch.float64), bounds=(0.0, 2.5))
        >>> [round(v, 3) for v in res.x.tolist()]
        [1.845, 2.5]
    """
    if tr_solver not in ("auto", "exact", "subspace"):
        raise ValueError(f"tr_solver must be 'auto', 'exact' or 'subspace', got {tr_solver!r}")
    if damping not in ("identity", "marquardt"):
        raise ValueError(f"damping must be 'identity' or 'marquardt', got {damping!r}")
    if first_trial not in ("auto", "system", "value"):
        raise ValueError(f"first_trial must be 'auto', 'system' or 'value', got {first_trial!r}")
    if initial_radius is not None and not initial_radius > 0:
        raise ValueError("initial_radius must be positive")
    if manifold is not None and bounds is not None:
        raise ValueError("trf does not support bounds with a manifold")
    check_tolerances(ftol, gtol, xtol)
    callback = with_progress(callback, verbose)
    linear_solver = resolve_linear_solver(linear_solver)
    x, shape = check_x0(x0, manifold)
    if bounds is None:
        lb = torch.full_like(x, -math.inf)
        ub = torch.full_like(x, math.inf)
    else:
        if not (isinstance(bounds, (tuple, list)) and len(bounds) == 2):
            raise ValueError("bounds must be a (lb, ub) pair")
        parts = []
        for b in bounds:
            b = torch.as_tensor(b, dtype=x.dtype, device=x.device)
            if b.dim() > 0 and b.shape != shape:  # like SciPy: a scalar, or exactly the shape of x0
                raise ValueError(
                    f"a bound must be a scalar or have the shape of x0, {tuple(shape)}; got {tuple(b.shape)}"
                )
            parts.append(b.expand(shape).reshape(-1).clone())
        lb, ub = parts
        if not bool((lb < ub).all()):
            raise ValueError("each lower bound must be strictly less than the upper bound")
        if not _in_bounds(x, lb, ub):
            raise ValueError("x0 is infeasible: it lies outside the bounds")
        x = _make_strictly_feasible(x, lb, ub, rstep=max(1e-10, 8 * torch.finfo(x.dtype).eps))
    counts = {"sys": 0, "f": 0, "linear": 0}

    def count_linear(iterations):
        counts["linear"] += iterations

    def point(xv):
        # User functions get their own copy: one that writes into its argument must not change the solver's point.
        return xv.reshape(shape).clone()

    def eval_sys(xv):
        with torch.no_grad():
            out = system(point(xv))
        counts["sys"] += 1
        # _from_system_output copies: a system may write into the same output buffers at every call, and
        # the solver keeps g and H of the current point while it evaluates trial points.
        m = LocalQuadraticModel._from_system_output(out, has_aux)
        m._require_h("trf")
        m = m._as_normal()  # H is formed in the objective's dtype, as the system used to; J is let go
        # On the solve device, in the solve dtype, at once: the copy on the objective's side is not kept
        # (when nothing needs casting, ``to`` shares the tensors, so there is a single copy of H).
        return m.loss, m.aux, m._to(solve_device, solve_dtype)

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
            loss = value_fun(point(xv))
        if isinstance(loss, tuple):  # a value_fun that also returns aux
            loss = loss[0]
        counts["f"] += 1
        return loss.detach(), None, None

    def host(t):
        return transfer(t, solve_device, solve_dtype)

    def noise(f_val):
        return 8 * torch.finfo(f.dtype).eps * abs(f_val)

    def below_noise(pred, f_new, f_val):
        return pred <= noise(f_val) and math.isfinite(f_new) and f_new <= f_val + noise(f_val)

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
            x.reshape(shape).clone(),
            f,
            f_start,
            aux,
            accepted,
            n_fun=counts["f"],
            n_system=counts["sys"],
            n_linear_iter=counts["linear"],
        )
        return bool(callback(info))

    scale_inv_state: list[torch.Tensor | None] = [None]  # largest column norm seen so far (marquardt)

    class Model:
        """One linearisation in the scaled ("hat") variables, shared by every trial from it."""

        def __init__(self, mc, x_h, radius):
            Hc, gc = mc.H, mc.g
            n = gc.numel()
            self.H = Hc
            v, dv = _cl_scaling(x_h, gc, lb_h, ub_h)
            self.g_norm = (gc * v).abs().max().item()
            scale_inv = _scale_inverse(Hc, damping, scale_inv_state[0])
            scale_inv_state[0] = scale_inv
            scale = 1.0 / scale_inv
            v_s = v.clone()
            v_s[dv != 0] *= scale_inv[dv != 0]
            self.d = v_s.sqrt() * scale
            self.diag_h = gc * dv * scale
            self.g_h = self.d * gc
            self.theta = max(THETA_MIN, 1.0 - self.g_norm)
            self.exact = tr_solver == "exact" or (tr_solver == "auto" and not is_sparse(Hc))
            self.alpha: float | None = None
            self.gn_h = self.gn_pred = None
            self.distance = None  # the Gauss-Newton step in x coordinates, when it estimates the distance
            if self.exact:
                B = self.d[:, None] * Hc * self.d[None, :]
                B.diagonal().add_(self.diag_h)
                lam, self.V = torch.linalg.eigh((B + B.T) / 2)
                self.lam = lam.clamp(min=0)
                self.gt = self.V.T @ self.g_h
                eps = torch.finfo(lam.dtype).eps
                if self.lam[-1] > 0 and self.lam[0] > eps * n * self.lam[-1]:
                    self.gn_h = -self.V @ (self.gt / self.lam)
                    self.distance = self.d * self.gn_h
            else:
                bh_diag = self.d**2 * diagonal(Hc) + self.diag_h
                unit = max(bh_diag.mean().item(), torch.finfo(gc.dtype).tiny)
                reg = self._reg_term(radius)
                # A singular H (and no regularisation) makes the linear solve fail, or return a step that is
                # not a descent direction: retry with a ridge that grows from 1e-10 of the curvature.
                for extra in (0.0, *(unit * 10.0**k for k in range(-10, 1, 2))):
                    try:
                        gn = solve(mc, (self.diag_h + reg + extra) / self.d**2)
                    except LINALG_ERROR:
                        continue
                    if all_finite(gn) and torch.dot(gc, gn).item() < 0:
                        self.gn_h = gn / self.d
                        if reg + extra <= 1e-3 * unit:
                            self.distance = gn
                        break
                self.subspace = None
            if self.gn_h is not None:
                self.gn_pred = -self.value(self.gn_h)

        def bh(self, p):
            return self.d * matvec(self.H, self.d * p) + self.diag_h * p

        def value(self, p):
            return (torch.dot(self.g_h, p) + 0.5 * torch.dot(p, self.bh(p))).item()

        def quad_1d(self, s, s0=None):
            """``(a, b, c)`` of the model along ``s0 + t s``."""
            bs = self.bh(s)
            a, b = 0.5 * torch.dot(s, bs).item(), torch.dot(self.g_h, s).item()
            if s0 is None:
                return a, b, 0.0
            bs0 = self.bh(s0)
            return a, b + torch.dot(s0, bs).item(), 0.5 * torch.dot(s0, bs0).item() + torch.dot(self.g_h, s0).item()

        def _reg_term(self, radius):
            ag_h = -self.g_h
            if self.g_h.norm().item() == 0:  # a scaled gradient of zero: the run stops before using the model
                return 0.0
            a, b, _ = self.quad_1d(ag_h)
            to_tr = radius / ag_h.norm().item()
            _, ag_value = _minimize_quadratic_1d(a, b, 0.0, to_tr)
            return max(-ag_value / radius**2, 0.0)

        def tr_step(self, radius):
            """The trust-region step in the hat variables."""
            if self.exact:
                p_h, self.alpha = _solve_more(self.lam, self.V, self.gt, radius, self.alpha)
                return p_h
            if self.gn_h is None:  # no usable Gauss-Newton step: along the gradient to the boundary
                return -(radius / self.g_h.norm().item()) * self.g_h
            if self.gn_h.norm().item() <= radius:
                return self.gn_h
            if self.subspace is None:
                self.subspace = _Subspace(self.g_h, self.gn_h, self.bh)
            p_h = self.subspace.step(self.g_h, radius)
            return p_h if p_h is not None else -(radius / self.g_h.norm().item()) * self.g_h

        def select(self, x_h, radius):
            """The best of the trust-region, reflected and Cauchy steps: ``(step, step_h, predicted decrease)``."""
            p_h = self.tr_step(radius)
            p = self.d * p_h
            if manifold is not None or _in_bounds(x_h + p, lb_h, ub_h):
                return p, p_h, -self.value(p_h)
            theta, d = self.theta, self.d
            p_stride, hits = _step_size_to_bound(x_h, p, lb_h, ub_h)
            r_h = p_h.clone()
            r_h[hits != 0] *= -1
            r = d * r_h
            p, p_h = p * p_stride, p_h * p_stride  # restrict the step so that it hits the bound
            x_on_bound = x_h + p
            _, to_tr = _intersect_trust_region(p_h, r_h, radius)
            to_bound, _ = _step_size_to_bound(x_on_bound, r, lb_h, ub_h)
            r_stride = min(to_bound, to_tr)
            if r_stride > 0:
                r_stride_l = (1 - theta) * p_stride / r_stride
                r_stride_u = theta * to_bound if r_stride == to_bound else to_tr
            else:
                r_stride_l, r_stride_u = 0.0, -1.0
            if r_stride_l <= r_stride_u:  # the reflected step is available
                a, b, c = self.quad_1d(r_h, s0=p_h)
                r_stride, r_value = _minimize_quadratic_1d(a, b, r_stride_l, r_stride_u, c)
                r_h = r_h * r_stride + p_h
                r = r_h * d
            else:
                r_value = math.inf
            p, p_h = p * theta, p_h * theta  # make p strictly interior
            p_value = self.value(p_h)
            ag_h = -self.g_h
            ag = d * ag_h
            to_tr = radius / ag_h.norm().item()
            to_bound, _ = _step_size_to_bound(x_h, ag, lb_h, ub_h)
            ag_stride = theta * to_bound if to_bound < to_tr else to_tr
            a, b, _ = self.quad_1d(ag_h)
            ag_stride, ag_value = _minimize_quadratic_1d(a, b, 0.0, ag_stride)
            ag_h, ag = ag_h * ag_stride, ag * ag_stride
            if p_value < r_value and p_value < ag_value:
                return p, p_h, -p_value
            if r_value < p_value and r_value < ag_value:
                return r, r_h, -r_value
            return ag, ag_h, -ag_value

    f, aux, mc = eval_sys(x)
    if not torch.isfinite(f):
        return result(0, False, "objective is not finite at x0")
    if mc.g.numel() == 0:
        return result(0, True, "no free parameters")
    gc, Hc = mc.g, mc.H
    if tr_solver == "exact" and mc._is_sparse:  # the layout is only known once the system has been evaluated
        raise ValueError("tr_solver='exact' needs a dense H; use tr_solver='subspace' for a sparse one")
    tangent_origin = torch.zeros_like(gc) if manifold is not None else None
    if tangent_origin is None:
        x_h, lb_h, ub_h = host(x), host(lb), host(ub)
    else:
        x_h = tangent_origin
        lb_h, ub_h = torch.full_like(x_h, -math.inf), torch.full_like(x_h, math.inf)
    radius = initial_radius if initial_radius is not None else _default_radius(x_h, gc, Hc, lb_h, ub_h, damping)
    radius0 = radius
    new_model, rejections = True, 0
    model: Model | None = None
    gn_unmoved: bool | None = None
    full_first = first_trial != "value"
    aux_new, mc_new = aux, mc
    rejected: tuple[torch.Tensor, torch.Tensor] | None = None
    f_val = f.item()  # the loss of the current point, read once: kept until the point changes
    for it in range(max_iter):
        f_start = f
        x_h = host(x) if tangent_origin is None else tangent_origin
        if new_model:
            # Checks the H read into Hc above (mc caches it), not J: J^T J can overflow where J is finite.
            if not mc._is_finite():
                return result(it, False, "gradient or curvature is not finite")
            model, gn_unmoved, new_model = Model(mc, x_h, radius), None, False
            if model.g_norm == 0:
                return result(it, True, "gradient is zero")
            if gradient_small(gtol, model.g_norm):
                return result(it, True, "gradient below gtol")
        assert model is not None
        step, step_h, pred = model.select(x_h, radius)
        step_h_norm = step_h.norm().item()
        x_new = retract(manifold, x, transfer(step, x.device, x.dtype))
        if bounds is not None:
            x_new = _make_strictly_feasible(x_new, lb, ub)
        moved = not torch.equal(x_new, x)
        repeated = rejected is not None and torch.equal(x_new, rejected[0])
        if not moved:
            f_new, mc_new = f, None  # nothing is evaluated: the model is not known
        elif repeated:
            assert rejected is not None
            f_new, mc_new = rejected[1], None
        elif manifold is not None and not torch.isfinite(x_new).all():
            f_new, mc_new = f.new_full((), math.inf), None
        elif rejections == 0 and full_first:
            f_new, aux_new, mc_new = eval_sys(x_new)
        else:
            f_new, aux_new, mc_new = eval_trial(x_new)
        fn = f_new.item()
        finite = math.isfinite(fn)
        short = step.abs().max().item() < step_tol
        accept = (
            moved
            and not repeated
            and finite
            and (fn < f_val or (pred <= 0 and fn <= f_val) or (short and fn <= f_val + noise(f_val)))
        )
        if manifold is not None and accept and mc_new is None:
            # A value-only trial on a manifold is checked against the system's loss before it is accepted. The system
            # computes the loss on another code path than value_fun: within the rounding noise it is the same decrease,
            # and rejecting it would throw away the evaluation of the system.
            f_new, aux_new, mc_new = eval_sys(x_new)
            fn = f_new.item()
            finite = math.isfinite(fn)
            accept = finite and fn <= f_val + noise(f_val)
        actual = f_val - fn
        ratio = actual / pred if pred > 0 else (1.0 if pred == actual == 0 else 0.0)
        radius_before = radius
        small = short and fn <= f_val + noise(f_val)
        # No measurable decrease from a trial step below step_tol: no step at that scale can improve the loss
        # (a singular minimiser, where the Gauss-Newton step is no distance estimate and the radius collapses).
        # Only a radius that has shrunk below its initial value counts as collapsed: an x0 on a bound starts
        # with a radius of about 1e-10, whose tiny first steps say nothing about the minimiser.
        stalled = small and finite and pred <= noise(f_val) and radius_before < radius0
        if first_trial == "auto" and rejections == 0:
            full_first = accept
        # SciPy's radius rule, on every trial.
        if not finite or ratio < 0.25:
            radius = 0.25 * step_h_norm
        elif ratio > 0.75 and step_h_norm > 0.95 * radius:
            radius *= 2.0
        if model.alpha is not None and radius_before > 0 and radius > 0:
            model.alpha *= radius_before / radius  # SciPy keeps the multiplier in step with the radius
        if accept:
            f_next = fn
            if mc_new is None:
                f_new, aux_new, mc_new = eval_sys(x_new)
                f_next = f_new.item()
            d_gn = model.distance
            converged = d_gn is not None and (
                d_gn.abs().max().item() < step_tol
                or (xtol > 0 and relative_step_small(xtol, x, retract(manifold, x, transfer(d_gn, x.device, x.dtype))))
            )
            ftol_hit = function_change_small(ftol, f_val, fn)
            x, f, aux, f_val = x_new, f_new, aux_new, f_next
            mc = mc_new
            gc, Hc = mc.g, mc.H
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
            if manifold is not None and moved:
                rejected = (x_new, f_new)
            mc_new = None  # a rejected trial's model is not kept through the next solve
            rejections += 1
            stop = notify(it, f_start, False)
            if stalled:
                return result(it + 1, True, "predicted decrease below rounding noise")
            if model.distance is not None and finite:
                if gn_unmoved is None:
                    gn_x = retract(manifold, x, transfer(model.distance, x.device, x.dtype))
                    gn_unmoved = unmoved(manifold, x, gn_x)
                if gn_unmoved:
                    return result(it + 1, True, "step below the resolution of x")
                if model.gn_pred is not None and below_noise(model.gn_pred, fn, f_val):
                    return result(it + 1, True, "predicted decrease below rounding noise")
            if not radius > 0:
                return result(it + 1, False, "trust region collapsed")
            if rejections >= max_rejections:
                return result(it + 1, False, "too many rejected steps in a row")
            if stop:
                return result(it + 1, False, "stopped by callback")
    return result(max_iter, False, "max_iter reached")
