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
from dataclasses import dataclass
from typing import Any

import torch

from ._arguments import check_choice, check_tolerances
from ._bounds import first_bound, in_box, make_strictly_feasible, parse_strict_bounds, rows_in_box, strict_bound_rows
from ._evaluation import SystemEvaluator
from ._linear_solvers import LinearSolver, resolve_linear_solver
from ._manifolds import Manifold
from ._progress import progress_handler
from ._requests import Requests, solver
from ._results import Callback, OptimizeResult, RunReport
from ._sparse import all_finite, is_sparse
from ._stopping import (
    accept_trial,
    below_noise,
    function_change_small,
    gradient_verdict,
    rounding_noise,
    start_verdict,
    step_small,
    trial_small,
    unmoved,
)
from ._system_phases import CONFIRM, STEP, TRIAL, SystemPhases
from ._tensors import (
    LINALG_ERROR,
    check_x0,
    flag,
    lane,
    max_lane,
    num,
    nums,
    per_row,
    retract,
    safe_norm,
    transfer,
    underflow_safe_norm,
)
from ._trust_region import Subspace, subspace_rows

__all__ = ["TrustRegionReflectivePhases", "trf"]

THETA_MIN = 0.995  # how far a step may go towards a bound (SciPy's theta)


def _cl_scaling(x, g, lb, ub, size=None):
    """Coleman-Li scaling vector ``v`` and its derivative ``dv`` (see SciPy's ``CL_scaling_vector``).

    ``v`` is the distance to the bound that the anti-gradient points at, else 1. A bound counts as infinite if its
    distance is above the square root of the largest float, or if the scaled curvature could overflow: its entries are
    at most ``sqrt(v_i v_j) size``, with the ``size`` of :func:`_curvature_size`, and its eigenvalues ``n`` times that.
    A bound at a distance of 1 or less always counts: ``v = 1`` in its place would make the curvature no smaller.
    """
    v = torch.ones_like(x)
    dv = torch.zeros_like(x)
    largest = torch.finfo(x.dtype).max
    limit = largest / (4 * max(x.shape[-1], 1))  # 4: a margin for the sums of the eigendecomposition

    def near(distance):
        fits = distance < math.sqrt(largest)
        return fits if size is None else fits & ((distance <= 1) | (distance * size < limit))

    to_upper, to_lower = ub - x, x - lb
    upper = (g < 0) & near(to_upper)
    v[upper], dv[upper] = to_upper[upper], -1.0
    lower = (g > 0) & near(to_lower)
    v[lower], dv[lower] = to_lower[lower], 1.0
    return v, dv


def _curvature_size(H):
    """The largest entry of a dense ``H`` in absolute value, of shape ``(1,)`` (or one per row of a batch).

    One number for all the variables: with one each, :func:`_cl_scaling` could count one of two equally far bounds as
    infinite and not the other, which leaves a scaled curvature too badly conditioned to solve.
    """
    return H.abs().amax((-2, -1))[..., None] if H.shape[-1] else H.new_zeros((*H.shape[:-2], 1))


def _inner(a, b):
    """``a^T b`` of two vectors, or of each row of a batch.

    A single run keeps ``torch.dot``, and ``V @ v`` in :func:`_times`, whose kernels no batched operator reproduces: a
    batch may round differently in the last bits.
    """
    return torch.dot(a, b) if a.dim() == 1 else (a * b).sum(-1)


def _times(M, v):
    """``M v`` of a matrix and a vector, or of each row of a batch (see :func:`_inner`)."""
    return M @ v if v.dim() == 1 else (M @ v[..., None])[..., 0]


def _by_row(rule, *columns):
    """``rule``, a function of numbers, for each problem: ``columns`` are float64 tensors with one entry per problem.

    Returns its results as columns too (zero-dimensional in a single run). The searches along the reflected and Cauchy
    steps are such rules: only the problems whose step leaves the box need them, and on tensors their many branches
    would slow a single run down.
    """
    values = [c.tolist() for c in columns]
    single = columns[0].dim() == 0
    out = rule(*values) if single else [rule(*row) for row in zip(*values, strict=True)]
    return torch.tensor(out, dtype=torch.float64, device="cpu").unbind(-1)


def _reflected_range(p_stride, to_bound, ss, ps, pp, radius, theta):
    """The stretch ``(lo, hi)`` of the reflected step ``s`` from the step ``p`` cut at a bound; ``lo > hi`` for none.

    It goes up to the next bound (at ``to_bound``) or to the trust-region boundary, the positive ``t`` with
    ``|p + t s| = radius`` for ``p`` inside the ball: ``ss``, ``ps`` and ``pp`` are the products of ``s`` and ``p``.
    There is none either for a step so short that ``ss`` underflows to 0, or that nothing limits.
    """
    if ss == 0:
        return 0.0, -1.0
    c = pp - radius * radius  # not radius**2, which raises where this is -inf
    if math.isinf(c):  # a radius too large to square: no limit
        to_tr = math.inf
    else:
        d = math.sqrt(max(ps * ps - ss * c, 0.0))
        q = -(ps + math.copysign(d, ps))
        to_tr = max(q / ss, c / q if q != 0 else 0.0)
    stride = min(to_bound, to_tr)
    if not 0 < stride < math.inf:
        return 0.0, -1.0
    return (1 - theta) * p_stride / stride, theta * to_bound if stride == to_bound else to_tr


def _minimize_quadratic_1d(a, b, c, lo, hi):
    """Minimum ``(t, value)`` of ``a t^2 + b t + c`` on ``[lo, hi]``, on numbers; ``(0, inf)`` if ``lo > hi``."""
    if not lo <= hi:
        return 0.0, math.inf
    candidates = [lo, hi]
    if a != 0:
        extremum = -0.5 * b / a
        if lo < extremum < hi:
            candidates.append(extremum)
    values = [t * (a * t + b) + c for t in candidates]
    i = min(range(len(candidates)), key=values.__getitem__)
    return candidates[i], values[i]


def _minimize_cauchy(a, b, c, norm, to_bound, radius, theta):
    """The length along the scaled steepest descent, of 2-norm ``norm``, that minimises the model, and its value."""
    to_tr = radius / norm
    return _minimize_quadratic_1d(a, b, c, 0.0, theta * to_bound if to_bound < to_tr else to_tr)


def _best(p_value, r_value, ag_value):
    """Which step has the lowest value: 0 for ``p``, 1 for the reflected one, 2 for the Cauchy one, also on ties."""
    if p_value < r_value and p_value < ag_value:
        return (0,)
    return (1,) if r_value < p_value and r_value < ag_value else (2,)


def _scale_inverse(g, diag, previous=None):
    """Inverse variable scale: 1, or with Marquardt damping the column norms ``sqrt(diag H)`` (the largest seen).

    ``diag`` is the diagonal of ``H``, or ``None`` with identity damping.
    """
    if diag is None:
        return torch.ones_like(g)
    norms = diag.clamp(min=0).sqrt()
    norms = torch.where(norms == 0, 1.0, norms)
    return norms if previous is None else torch.maximum(previous, norms)


def _default_radius(x, g, lb, ub, scale_inv, size=None):
    """SciPy's initial radius: the norm of ``x`` in the scaled variables, or 1 if that is 0. Of one point or per row."""
    v, dv = _cl_scaling(x, g, lb, ub, size)
    v = torch.where(dv != 0, v * scale_inv, v)
    norm = lane((x * scale_inv / v.sqrt()).norm(dim=-1))
    return torch.where(norm == 0, 1.0, norm)


@dataclass
class _Scaled:
    """The model at a point in the scaled ("hat") variables, ``p = d p_h``, or at one point per row.

    ``product`` gives ``H v``; ``g_h = d g`` and ``B_h = d H d + diag(diag_h)``. Its numbers are float64 tensors on the
    CPU (:func:`piazzi._tensors.lane`), with one entry per problem: zero-dimensional in a single run.
    """

    d: torch.Tensor
    g_h: torch.Tensor
    diag_h: torch.Tensor
    product: Callable

    def bh(self, p):
        return self.d * self.product(self.d * p) + self.diag_h * p

    def value(self, p):
        """The change of the loss that the model predicts for ``p``."""
        return lane(_inner(self.g_h, p) + 0.5 * _inner(p, self.bh(p)))

    def along(self, s, s0=None):
        """``(a, b, c)`` of the model along ``s0 + t s``: ``a t^2 + b t + c``."""
        bs = self.bh(s)
        a, b = 0.5 * lane(_inner(s, bs)), lane(_inner(self.g_h, s))
        if s0 is None:
            return a, b, torch.zeros_like(a)
        bs0 = self.bh(s0)
        return a, b + lane(_inner(s0, bs)), 0.5 * lane(_inner(s0, bs0)) + lane(_inner(self.g_h, s0))


def _scale_model(x, g, lb, ub, scale_inv, bounded, size=None):
    """The scaling of the model at ``x``: ``(g_norm, d, diag_h, g_h)``, of one point or of one per row.

    ``g_norm`` is the max-norm of the scaled gradient ``v * g``, the optimality measure.
    """
    scale = 1.0 / scale_inv
    if not bounded:  # v = 1 and dv = 0 (see _cl_scaling)
        return max_lane(g), scale, torch.zeros_like(g), scale * g
    v, dv = _cl_scaling(x, g, lb, ub, size)
    d = torch.where(dv != 0, v * scale_inv, v).sqrt() * scale
    return max_lane(g * v), d, g * dv * scale, d * g


# The ridges that the subspace solver tries in turn, relative to the curvature.
RIDGES = (0.0, *(10.0**k for k in range(-10, 1, 2)))


def _reg_term(scaled, radius):
    """SciPy's regularisation of the subspace solver's Gauss-Newton step, for one problem or one per row.

    The decrease that the model predicts for the Cauchy step in the region, over the squared radius.
    """

    def rule(norm, a, b, c, radius):
        if norm == 0:  # a scaled gradient of zero: the run stops before using the model
            return (0.0,)
        _, ag_value = _minimize_quadratic_1d(a, b, c, 0.0, radius / norm)
        return (max(-ag_value / radius / radius, 0.0),)  # not radius**2, which underflows below about 1e-162

    ag_h = -scaled.g_h
    return _by_row(rule, lane(safe_norm(ag_h)), *scaled.along(ag_h), radius)[0]


def _eigenbasis(H, d, diag_h, g_h):
    """The eigendecomposition of ``B_h``: ``(lam, V, V^T g_h, full_rank)``, with ``lam`` ascending and clamped at 0."""
    B = d[..., :, None] * H * d[..., None, :]
    B.diagonal(dim1=-2, dim2=-1).add_(diag_h)
    lam, V = torch.linalg.eigh((B + B.mT) / 2)
    lam = lam.clamp(min=0)
    top = lam[..., -1]
    full_rank = (top > 0) & (lam[..., 0] > torch.finfo(lam.dtype).eps * lam.shape[-1] * top)
    return lam, V, _times(V.mT, g_h), full_rank.cpu()


def _constrained_step(model, x, lb, ub, p, p_h, radius, theta):
    """The best of the trust-region step ``p`` (``p_h`` scaled), which leaves the box, and its two alternatives.

    These are ``p`` cut at the first bound that it meets, that step reflected there, and the Cauchy step, each kept
    strictly inside the box by ``theta``. Returns ``(step, step_h, predicted decrease)``, for one point or one per row.
    """
    p_stride, faces = first_bound(x, p, lb, ub)
    r_h = torch.where(faces & (p != 0), -p_h, p_h)
    r = model.d * r_h
    p, p_h = p * p_stride[..., None], p_h * p_stride[..., None]  # restrict the step so that it hits the bound
    to_bound = lane(first_bound(x + p, r, lb, ub)[0])
    products = (lane(_inner(r_h, r_h)), lane(_inner(p_h, r_h)), lane(_inner(p_h, p_h)))
    lo, hi = _by_row(_reflected_range, lane(p_stride), to_bound, *products, radius, theta)
    if bool((lo <= hi).any()):  # the reflected step is available
        t, r_value = _by_row(_minimize_quadratic_1d, *model.along(r_h, p_h), lo, hi)
        r_h = r_h * per_row(t, r_h) + p_h
        r = r_h * model.d
    else:
        r_value = torch.full_like(lo, math.inf)
    p, p_h = p * per_row(theta, p), p_h * per_row(theta, p_h)  # make p strictly interior
    p_value = model.value(p_h)
    ag_h = -model.g_h
    ag = model.d * ag_h
    to_bound = lane(first_bound(x, ag, lb, ub)[0])
    t, ag_value = _by_row(_minimize_cauchy, *model.along(ag_h), lane(safe_norm(ag_h)), to_bound, radius, theta)
    ag_h, ag = ag_h * per_row(t, ag_h), ag * per_row(t, ag)
    (best,) = _by_row(_best, p_value, r_value, ag_value)
    if best.dim() == 0:
        k = int(best)
        return (p, r, ag)[k], (p_h, r_h, ag_h)[k], -(p_value, r_value, ag_value)[k]
    rows, k = torch.arange(len(best), device="cpu"), best.long()
    on, k_on = rows.to(p.device), k.to(p.device)
    steps, steps_h = torch.stack([p, r, ag]), torch.stack([p_h, r_h, ag_h])
    return steps[k_on, on], steps_h[k_on, on], -torch.stack([p_value, r_value, ag_value])[k, rows]


def _more_root(full_rank, gt_norm, radius, alpha0, rtol=0.01, max_iter=10):
    """The ``alpha`` that puts the step on the trust-region boundary (SciPy's ``solve_lsq_trust_region``), on numbers.

    A generator of questions: it yields an ``alpha`` and receives ``(|p|, sum(gt^2 / (lam + alpha)^3))``, with
    ``p = -gt / (lam + alpha)`` in the eigenbasis. A single run answers one search at a time (:func:`_solve_more`), the
    vectorised phases those of all their problems at once. Raises :class:`ArithmeticError` when the scaling is so
    extreme that the root finding under- or overflows.
    """

    def phi_and_derivative(p_norm, slope):
        if not (p_norm > 0 and slope > 0 and math.isfinite(p_norm) and math.isfinite(slope)):
            raise ArithmeticError  # an under- or overflow
        return p_norm - radius, -slope / p_norm

    alpha_upper = gt_norm / radius
    if full_rank:
        phi, phi_prime = phi_and_derivative(*(yield 0.0))
        if phi <= 0:  # the Newton step, which the caller's norm put just outside, reaches the boundary up to rounding
            return 0.0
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
        phi, phi_prime = phi_and_derivative(*(yield alpha))
        if phi < 0:
            alpha_upper = alpha
        ratio = phi / phi_prime
        alpha_lower = max(alpha_lower, alpha - ratio)
        alpha -= (phi + radius) * ratio / radius
        if abs(phi) < rtol * radius:
            break
    return alpha


def _solve_more(lam, V, gt, full_rank, radius, alpha0):
    """More's trust-region solve in the eigenbasis of ``B_h``, where the Newton step does not fit in the region.

    ``lam`` are the (non-negative) eigenvalues, ``V`` the eigenvectors and ``gt = V^T g_h``. Returns ``(p_h, alpha)``
    with ``(B_h + alpha I) p_h = -g_h`` and ``|p_h| = radius``. When the root finding under- or overflows (bounds near
    the largest float), it returns the steepest-descent step to the trust-region boundary and ``alpha = None``.
    """
    gt_norm = underflow_safe_norm(gt)
    try:
        search = _more_root(full_rank, gt_norm, radius, alpha0)
        alpha = next(search)
        while True:
            denom = lam + alpha
            try:
                alpha = search.send(((gt / denom).norm().item(), ((gt**2) / denom**3).sum().item()))
            except StopIteration as found:
                alpha = found.value
                break
        p = -V @ (gt / (lam + alpha))
        p_norm = underflow_safe_norm(p)
        if not (p_norm > 0 and math.isfinite(p_norm)):
            raise ArithmeticError
        return p * (radius / p_norm), alpha
    except ArithmeticError:
        return -V @ (gt / gt_norm) * radius, None


def confirmed(fn: Any, f_val: Any, noise: Any) -> Any:
    """Whether the system's loss ``fn`` at a trial accepted on ``value_fun``'s is no measurable rise either."""
    return torch.isfinite(fn) & (fn <= f_val + noise)


def radius_after_trial(fn: Any, f_val: Any, pred: Any, step_norm: Any, radius: Any) -> Any:
    """SciPy's radius rule, after a trial of loss ``fn`` that the model predicted to decrease ``f_val`` by ``pred``.

    A quarter of the step (``step_norm``, in the scaled variables) after a non-finite loss or a gain ratio below 0.25;
    twice the radius after one above 0.75 for a step that reached the boundary. Tensors of shape ``(B,)``.
    """
    actual = f_val - fn
    ratio = torch.where(pred > 0, actual / pred, torch.where((pred == 0) & (actual == 0), 1.0, 0.0))
    shrink = ~torch.isfinite(fn) | (ratio < 0.25)
    grow = (ratio > 0.75) & (step_norm > 0.95 * radius)
    return torch.where(shrink, 0.25 * step_norm, torch.where(grow, 2.0 * radius, radius))


def trial_stalled(fn: Any, pred: Any, noise: Any, radius: Any, radius0: Any) -> Any:
    """Whether a small trial shows that no step at its scale can improve the loss, as at a singular minimiser.

    A small trial is a step below ``step_tol`` without a measurable rise (:func:`piazzi._stopping.trial_small`); it does
    when its loss is finite and its predicted decrease ``pred`` is below the rounding ``noise`` (there the Gauss-Newton
    step is no distance estimate and the radius collapses). Only a ``radius`` that has shrunk below its initial value
    ``radius0`` counts as collapsed: an ``x0`` on a bound starts with a radius of about 1e-10, whose tiny first steps
    say nothing about the minimiser. Tensors of shape ``(B,)``.
    """
    return torch.isfinite(fn) & (pred <= noise) & (radius < radius0)


@solver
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
) -> Requests[OptimizeResult]:
    """Trust Region Reflective on user-supplied normal equations, with optional bound constraints.

    Minimises a loss given its gradient ``g`` and a curvature model ``H`` (usually ``J^T J``) at each
    point, like :func:`piazzi.gauss_newton`, subject to ``lb <= x <= ub``. It is SciPy's ``method="trf"``
    of :func:`scipy.optimize.least_squares` (Branch, Coleman and Li, 1999) on normal equations.

    With ``bounds``, the Coleman-Li scaling ``D = diag(sqrt(v))`` of the trust region (``v`` is the
    distance to the bound that the anti-gradient points at, or 1 without one) forbids large steps
    towards a bound, the iterates stay strictly inside the bounds, and the trial step is the best
    (by the model) of the constrained trust-region step, that step reflected from the first bound it
    meets, and the constrained Cauchy step. The optimality measure is the scaled gradient ``v * g``,
    which vanishes at a bound-constrained minimiser. ``v`` is also 1 for a finite bound so far that the
    scaled curvature could overflow: one whose distance is above the square root of the largest float of
    ``solve_dtype`` (about 1e154 in float64 and 2e19 in float32), or is above 1 and, times the largest entry
    of ``H`` (of its diagonal, if ``H`` is sparse), above the largest float divided by ``4 n``. The iterates
    stay inside such a bound all the same. Without bounds the method is a trust-region method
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
    step. A trial is accepted if the loss decreased, or the model predicts no decrease and the loss did not rise: the
    run is monotone. In practice that holds up to rounding errors: a step below ``step_tol`` may raise the loss by at
    most its rounding noise, ``8 * eps * |loss|``, where the two points cannot be told apart, so the point returned
    need not be the lowest evaluated, by up to that much (#99); ``recorded_best_x`` and ``recorded_best_fun`` of the
    result record the lowest loss evaluated. Evaluations follow
    :func:`piazzi.dogleg`: the first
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
    and ends no run. A trial with a non-finite value, of ``value_fun`` or of the
    full system that follows it, is never accepted, and a non-finite value at ``x0`` stops the run at once.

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
        - :func:`piazzi.least_squares_batched` and :func:`piazzi.least_squares_system_batched`: many independent
          problems, each running this method, with ``method="trf"``.

    Example::

        >>> t = torch.linspace(0, 1, 20, dtype=torch.float64)
        >>> y = 2 * torch.exp(-3 * t)
        >>> system = piazzi.residual_model(lambda p: p[0] * torch.exp(-p[1] * t) - y)
        >>> res = piazzi.trf(system, torch.tensor([1.0, 1.0], dtype=torch.float64), bounds=(0.0, 2.5))
        >>> [round(v, 3) for v in res.x.tolist()]
        [1.845, 2.5]
    """
    check_choice("tr_solver", tr_solver, ("auto", "exact", "subspace"))
    check_choice("damping", damping, ("identity", "marquardt"))
    check_choice("first_trial", first_trial, ("auto", "system", "value"))
    if initial_radius is not None and not initial_radius > 0:
        raise ValueError("initial_radius must be positive")
    if manifold is not None and bounds is not None:
        raise ValueError("trf does not support bounds with a manifold")
    check_tolerances(ftol, gtol, xtol)
    progress = progress_handler(verbose)
    linear_solver = resolve_linear_solver(linear_solver)
    x, shape = check_x0(x0, manifold)
    lb, ub = parse_strict_bounds(bounds, x, shape)
    if bounds is not None:
        if not in_box(x, lb, ub):
            raise ValueError("x0 is infeasible: it lies outside the bounds")
        x = make_strictly_feasible(x, lb, ub, rstep=max(1e-10, 8 * torch.finfo(x.dtype).eps))
    run = RunReport(shape, callback, "trf", progress)
    evaluator = SystemEvaluator(
        system, value_fun, run, has_aux=has_aux, solve_device=solve_device, solve_dtype=solve_dtype, require_h="trf"
    )
    eval_sys, eval_trial = evaluator.request_system, evaluator.request_trial

    def host(t):
        return transfer(t, solve_device, solve_dtype)

    def solve(mc, ridge):
        return mc._solve(ridge, linear_solver, report_iterations=run.counts.count_linear)

    def result(n_iter, converged, message):
        return run.result(x, f, aux, n_iter, converged, message)

    def notify(it, f_start, accepted):
        return run.notify(it, x, f, f_start, aux, accepted)

    def curvature(mc):  # the diagonal is the one mc caches, and is only read with Marquardt damping
        return mc.diag() if damping == "marquardt" else None

    def curvature_size(mc):  # what _cl_scaling reads of H, with bounds only
        if bounds is None:
            return None
        return mc.diag().abs().amax(-1, keepdim=True) if is_sparse(mc.H) else _curvature_size(mc.H)

    scale_inv_state: list[torch.Tensor | None] = [None]  # largest column norm seen so far (marquardt)

    class Model:
        """One linearisation in the scaled ("hat") variables, shared by every trial from it."""

        def __init__(self, mc, x_h, radius):
            Hc, gc = mc.H, mc.g
            self.mc = mc
            scale_inv = _scale_inverse(gc, curvature(mc), scale_inv_state[0])
            scale_inv_state[0] = scale_inv
            size = curvature_size(mc)
            g_norm, self.d, diag_h, g_h = _scale_model(x_h, gc, lb_h, ub_h, scale_inv, bounds is not None, size)
            self.g_norm = g_norm.item()
            self.scaled = _Scaled(self.d, g_h, diag_h, mc.matvec)
            self.theta = max(THETA_MIN, 1.0 - self.g_norm)
            self.exact = tr_solver == "exact" or (tr_solver == "auto" and not is_sparse(Hc))
            self.alpha: float | None = None
            self.gn_h = None
            self.gn_norm, self.gn_pred = math.inf, num(math.inf)  # of the Gauss-Newton step, where there is one
            self.distance = None  # the Gauss-Newton step in x coordinates, when it estimates the distance
            if self.exact:
                self.lam, self.V, self.gt, full_rank = _eigenbasis(Hc, self.d, diag_h, g_h)
                if full_rank:
                    self.gn_h = -self.V @ (self.gt / self.lam)
                    self.distance = self.d * self.gn_h
            else:
                bh_diag = self.d**2 * mc.diag() + diag_h
                unit = max(bh_diag.mean().item(), torch.finfo(gc.dtype).tiny)
                reg = _reg_term(self.scaled, num(radius)).item()
                # A singular H (and no regularisation) makes the linear solve fail, or return a step that is
                # not a descent direction: retry with a ridge that grows from 1e-10 of the curvature.
                for extra in (unit * factor for factor in RIDGES):
                    try:
                        gn = solve(mc, (diag_h + reg + extra) / self.d**2)
                    except LINALG_ERROR:
                        continue
                    if all_finite(gn) and torch.dot(gc, gn).item() < 0:
                        self.gn_h = gn / self.d
                        if reg + extra <= 1e-3 * unit:
                            self.distance = gn
                        break
                self.subspace = None
            if self.gn_h is not None:
                self.gn_norm = underflow_safe_norm(self.gn_h)
                self.gn_pred = -self.scaled.value(self.gn_h)

        def tr_step(self, radius):
            """The trust-region step in the hat variables."""
            if self.gn_h is not None and self.gn_norm <= radius:
                self.alpha = 0.0
                return self.gn_h
            if self.exact:
                p_h, self.alpha = _solve_more(self.lam, self.V, self.gt, self.gn_h is not None, radius, self.alpha)
                return p_h
            g_h = self.scaled.g_h
            if self.gn_h is None:  # no usable Gauss-Newton step: along the gradient to the boundary
                return -(radius / underflow_safe_norm(g_h)) * g_h
            if self.subspace is None:
                self.subspace = Subspace(g_h, self.gn_h, self.scaled.bh)
            p_h = self.subspace.step(g_h, radius)
            return p_h if p_h is not None else -(radius / underflow_safe_norm(g_h)) * g_h

        def select(self, x_h, radius):
            """The best of the trust-region, reflected and Cauchy steps.

            Returns ``(step, |step_h|, predicted decrease)``, ``step_h`` the step in the hat variables.
            """
            p_h = self.tr_step(radius)
            p = self.d * p_h
            if bounds is None or in_box(x_h + p, lb_h, ub_h):
                if p_h is self.gn_h:
                    return p, self.gn_norm, self.gn_pred.item()
                return p, underflow_safe_norm(p_h), -self.scaled.value(p_h).item()
            step, step_h, pred = _constrained_step(self.scaled, x_h, lb_h, ub_h, p, p_h, num(radius), num(self.theta))
            return step, underflow_safe_norm(step_h), pred.item()

    f, aux, mc = yield from eval_sys(x)
    if (verdict := start_verdict(f, mc.g.numel())) is not None:
        return result(0, *verdict)
    if tr_solver == "exact" and mc._is_sparse:  # the layout is only known once the system has been evaluated
        raise ValueError("tr_solver='exact' needs a dense H; use tr_solver='subspace' for a sparse one")
    tangent_origin = torch.zeros_like(mc.g) if manifold is not None else None
    if tangent_origin is None:
        x_h, lb_h, ub_h = host(x), host(lb), host(ub)
    else:
        x_h = tangent_origin
        lb_h, ub_h = torch.full_like(x_h, -math.inf), torch.full_like(x_h, math.inf)
    lb_cpu, ub_cpu = lb.cpu(), ub.cpu()  # make_strictly_feasible works on the CPU, at every trial
    if initial_radius is None:
        scale_inv0 = _scale_inverse(mc.g, curvature(mc))
        initial_radius = _default_radius(x_h, mc.g, lb_h, ub_h, scale_inv0, curvature_size(mc)).item()
    radius = radius0 = initial_radius
    new_model, rejections = True, 0
    model: Model | None = None
    gn_unmoved: bool | None = None
    full_first = first_trial != "value"
    aux_new, mc_new = aux, mc
    rejected: tuple[torch.Tensor, torch.Tensor] | None = None
    f_val = f.item()  # the loss of the current point, read once: kept until the point changes
    for it in range(max_iter):
        f_start = f
        if new_model:
            # Checks H (eval_sys formed it, and mc keeps it), not J: J^T J can overflow where J is finite.
            if not mc._is_finite():
                return result(it, False, "gradient or curvature is not finite")
            model, gn_unmoved, new_model = Model(mc, x_h, radius), None, False
            if (message := gradient_verdict(model.g_norm, gtol)) is not None:
                return result(it, True, message)
        assert model is not None
        step, step_h_norm, pred = model.select(x_h, radius)
        x_new = retract(manifold, x, transfer(step, x.device, x.dtype))
        if bounds is not None:
            x_new = make_strictly_feasible(x_new, lb_cpu, ub_cpu)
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
            f_new, aux_new, mc_new = yield from eval_sys(x_new)
        else:
            f_new, aux_new, mc_new = yield from eval_trial(x_new)
        fn = f_new.item()
        noise = rounding_noise(f_val, f.dtype)
        loss, current, predicted, step_max, step_norm, noise_, radius_, radius0_ = nums(
            fn, f_val, pred, step.abs().max().item(), step_h_norm, noise, radius, radius0
        )
        small = trial_small(step_max, loss, current, noise_, step_tol)
        accept = (moved and not repeated) and bool(
            accept_trial(flag(True), loss, current, predicted, current - loss, small, 0.0)
        )
        f_next = fn  # the loss of the next point if it is accepted: the system's
        if manifold is not None and accept and mc_new is None:
            # A value-only trial on a manifold is checked against the system's loss before it is accepted. The system
            # computes the loss on another code path than value_fun: within the rounding noise it is the same decrease,
            # and rejecting it would throw away the evaluation of the system.
            f_new, aux_new, mc_new = yield from eval_sys(x_new)
            f_next = fn = f_new.item()
            loss = num(fn)
            accept = bool(confirmed(loss, current, noise_))
            small = trial_small(step_max, loss, current, noise_, step_tol)
        elif accept and mc_new is None:
            f_new, aux_new, mc_new = yield from eval_sys(x_new)
            f_next = f_new.item()
            if not math.isfinite(f_next):  # the system has no value where value_fun has one: a non-finite trial
                accept, fn = False, f_next
                loss, small = num(fn), flag(False)
        radius_before = radius
        stalled = bool(small) and bool(trial_stalled(loss, predicted, noise_, radius_, radius0_))
        if first_trial == "auto" and rejections == 0:
            full_first = accept
        radius = radius_after_trial(loss, current, predicted, step_norm, radius_).item()
        if model.alpha is not None and radius_before > 0 and radius > 0:
            model.alpha *= radius_before / radius  # SciPy keeps the multiplier in step with the radius
        if accept:
            assert mc_new is not None  # evaluated above
            d_gn = model.distance
            converged = d_gn is not None and step_small(d_gn, x, manifold, step_tol, xtol)
            ftol_hit = bool(function_change_small(ftol, current, loss))
            x, f, aux, f_val = x_new, f_new, aux_new, f_next
            x_h = host(x) if tangent_origin is None else tangent_origin
            mc = mc_new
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
            if model.distance is not None and math.isfinite(fn):
                if gn_unmoved is None:
                    gn_x = retract(manifold, x, transfer(model.distance, x.device, x.dtype))
                    gn_unmoved = unmoved(manifold, x, gn_x)
                if gn_unmoved:
                    return result(it + 1, True, "step below the resolution of x")
                if bool(below_noise(model.gn_pred, loss, current, f.dtype)):
                    return result(it + 1, True, "predicted decrease below rounding noise")
            if not radius > 0:
                return result(it + 1, False, "trust region collapsed")
            if rejections >= max_rejections:
                return result(it + 1, False, "too many rejected steps in a row")
            if stop:
                return result(it + 1, False, "stopped by callback")
    return result(max_iter, False, "max_iter reached")


@dataclass
class _PhaseModel:
    """Each problem's linearisation in the scaled variables (:class:`_Scaled`), with ``H`` diagonalised.

    ``newton`` says whether there is a Gauss-Newton step (``B_h`` has full rank, or with the subspace solver a solve
    gave one), and ``gn_h``, its norm, its predicted decrease and ``distance`` (``d gn_h``, that step in ``x``) hold
    only there; ``is_distance`` whether it estimates the distance to the minimiser. ``alpha`` is the multiplier of the
    last step from the point, NaN for none (``lam``, ``V``, ``gt`` and ``alpha`` are those of the exact solver).
    """

    scale_inv: torch.Tensor
    d: torch.Tensor
    g_h: torch.Tensor
    diag_h: torch.Tensor
    lam: torch.Tensor
    V: torch.Tensor
    gt: torch.Tensor
    gn_h: torch.Tensor
    distance: torch.Tensor
    newton: torch.Tensor
    is_distance: torch.Tensor
    gn_norm: torch.Tensor
    gn_pred: torch.Tensor
    theta: torch.Tensor
    alpha: torch.Tensor


@dataclass
class _PhaseRegion:
    """Each problem's trust region, its current trial and its rejected ones."""

    radius: torch.Tensor
    radius0: torch.Tensor
    full_first: torch.Tensor
    pred: torch.Tensor
    step_max: torch.Tensor
    step_norm: torch.Tensor
    fn: torch.Tensor  # the loss that the trial was accepted on, while its system is evaluated
    rejections: torch.Tensor
    has_rejected: torch.Tensor  # on a manifold: the last rejected point, and its loss
    rejected_x: torch.Tensor
    rejected_f: torch.Tensor


class TrustRegionReflectivePhases(SystemPhases):
    """Trust Region Reflective as vectorised phases (:class:`piazzi._batch_driver.PhaseProgram`), bounds included.

    The loop of :func:`piazzi.trf` for the problems at the same stage together: the Coleman-Li scaling at each new
    point; the Gauss-Newton step, or the step on the trust-region boundary, with the exact subproblem solver (one
    batched eigendecomposition, and root findings, :func:`_more_root`, one generator per problem, that are answered
    together) or the subspace one (batched solves, and :func:`piazzi._trust_region.subspace_rows`); with bounds, the
    reflected and Cauchy steps; and the acceptance test, the radius update and the stops. Every rule of a single run is
    here, so no problem is handed to its generator. The rules are the functions of tensors of this module and of
    :mod:`piazzi._stopping`.

    ``bounds`` are the lower and upper bounds, one flat row per problem, or ``None``; ``settings`` the keyword arguments
    of :func:`piazzi.trf` with their defaults.
    """

    OPTIONS = frozenset(
        {
            "tr_solver",
            "max_iter",
            "step_tol",
            "ftol",
            "gtol",
            "xtol",
            "initial_radius",
            "max_rejections",
            "first_trial",
            "damping",
        }
    )
    bound_rows = staticmethod(strict_bound_rows)

    def __init__(self, driver, x: torch.Tensor, *, settings: dict[str, Any], bounds=None, **kwargs):
        self.bounded = bounds is not None
        self.lb, self.ub = (torch.full_like(x, end) for end in (-math.inf, math.inf)) if bounds is None else bounds
        if self.bounded:
            x = make_strictly_feasible(x, self.lb, self.ub, rstep=max(1e-10, 8 * torch.finfo(x.dtype).eps))
        super().__init__(driver, x, settings=settings, **kwargs)
        self.initial_radius, self.first_trial = settings["initial_radius"], settings["first_trial"]
        self.marquardt = settings["damping"] == "marquardt"
        self.subspace = settings["tr_solver"] == "subspace"
        g, H, batch, f64 = self.point.g, self.point.H, x.shape[0], torch.float64
        # The bounds on the solve side, where the steps are made (on a manifold these are tangent, without bounds).
        self.lb_h = transfer(self.lb, g.device, g.dtype) if self.bounded else torch.full_like(g, -math.inf)
        self.ub_h = transfer(self.ub, g.device, g.dtype) if self.bounded else torch.full_like(g, math.inf)
        self.model = _PhaseModel(
            scale_inv=torch.zeros_like(g),  # below any column norm: the first point's is taken
            d=torch.zeros_like(g),
            g_h=torch.zeros_like(g),
            diag_h=torch.zeros_like(g),
            lam=torch.zeros_like(g),
            V=torch.zeros_like(H),
            gt=torch.zeros_like(g),
            gn_h=torch.zeros_like(g),
            distance=torch.zeros_like(g),
            newton=torch.zeros(batch, dtype=torch.bool, device="cpu"),
            is_distance=torch.zeros(batch, dtype=torch.bool, device="cpu"),
            gn_norm=torch.zeros(batch, dtype=f64, device="cpu"),
            gn_pred=torch.zeros(batch, dtype=f64, device="cpu"),
            theta=torch.zeros(batch, dtype=f64, device="cpu"),
            alpha=torch.zeros(batch, dtype=f64, device="cpu"),
        )
        self.region = _PhaseRegion(
            radius=torch.zeros(batch, dtype=f64, device="cpu"),
            radius0=torch.zeros(batch, dtype=f64, device="cpu"),
            full_first=torch.full((batch,), self.first_trial != "value", device="cpu"),
            pred=torch.zeros(batch, dtype=f64, device="cpu"),
            step_max=torch.zeros(batch, dtype=f64, device="cpu"),
            step_norm=torch.zeros(batch, dtype=f64, device="cpu"),
            fn=torch.zeros(batch, dtype=f64, device="cpu"),
            rejections=torch.zeros(batch, dtype=torch.long, device="cpu"),
            has_rejected=torch.zeros(batch, dtype=torch.bool, device="cpu"),
            rejected_x=x.clone(),
            rejected_f=torch.zeros(batch, dtype=f64, device="cpu"),
        )

    def receive(self, rows, reply):
        stage = self._arrived(rows, reply)
        trial, confirm = stage == TRIAL, stage == CONFIRM
        if bool(trial.any()):
            t, tr = rows.where(trial), reply.where(trial)
            fn = lane(tr.loss)
            ok = self._accepts(t, fn)
            if tr.g is None:  # an accepted value-only trial: its system next
                t.where(ok).put(self.stage, CONFIRM)
                t.where(ok).put(self.region.fn, fn[ok])
                self._settle(t.where(~ok), fn[~ok], ok[~ok], None)
            else:
                self._settle(t, fn, ok, tr)
        if bool(confirm.any()):
            c, cr = rows.where(confirm), reply.where(confirm)
            fn = lane(cr.loss)
            if self.manifold is not None:  # checked against the system's loss
                f_val = c.take(self.point.f_val)
                ok = confirmed(fn, f_val, rounding_noise(f_val, self.loss_dtype))
            else:  # a non-finite loss of the system is that of the trial
                ok = torch.isfinite(fn)
                fn = torch.where(ok, c.take(self.region.fn), fn)
            self._settle(c, fn, ok, cr)

    def _scaled_point(self, rows) -> torch.Tensor:
        """Each problem's point on the solve side, where the bounds act: on a manifold, the origin of its tangent."""
        g = rows.take(self.point.g)
        return (
            torch.zeros_like(g) if self.manifold is not None else transfer(rows.take(self.point.x), g.device, g.dtype)
        )

    def _scale_inverse(self, rows, previous=None) -> torch.Tensor:
        diag = rows.take(self.point.H).diagonal(dim1=-2, dim2=-1) if self.marquardt else None
        return _scale_inverse(rows.take(self.point.g), diag, previous)

    def _curvature_size(self, rows) -> torch.Tensor | None:
        return _curvature_size(rows.take(self.point.H)) if self.bounded else None

    def _initial(self, rows):
        radius: Any = self.initial_radius
        if radius is None:
            limits = rows.take(self.lb_h), rows.take(self.ub_h)
            scale_inv = self._scale_inverse(rows)
            size = self._curvature_size(rows)
            radius = _default_radius(self._scaled_point(rows), rows.take(self.point.g), *limits, scale_inv, size)
        rows.put(self.region.radius, radius)
        rows.put(self.region.radius0, radius)

    def _gradient_size(self, rows):
        """Scale each new model, and return the max-norm of the scaled gradient."""
        m, g = self.model, rows.take(self.point.g)
        scale_inv = self._scale_inverse(rows, rows.take(m.scale_inv))
        limits = rows.take(self.lb_h), rows.take(self.ub_h)
        size = self._curvature_size(rows)
        g_norm, d, diag_h, g_h = _scale_model(self._scaled_point(rows), g, *limits, scale_inv, self.bounded, size)
        for kept, value in (
            (m.scale_inv, scale_inv),
            (m.d, d),
            (m.diag_h, diag_h),
            (m.g_h, g_h),
            (m.theta, (1.0 - g_norm).clamp(min=THETA_MIN)),
            (m.alpha, math.nan),
        ):
            rows.put(kept, value)
        return g_norm

    def _scaled(self, rows) -> _Scaled:
        H, m = rows.take(self.point.H), self.model
        return _Scaled(rows.take(m.d), rows.take(m.g_h), rows.take(m.diag_h), lambda v: self._product(H, v))

    def _linearise(self, rows):
        """Take each new model's Gauss-Newton step, where it has one; for the exact solver, diagonalise the model."""
        if not len(rows):
            return
        m, scaled = self.model, self._scaled(rows)
        if self.subspace:
            distance, newton, is_distance = self._solved_step(rows, scaled)
            self._put_newton(rows, scaled, distance / scaled.d, distance, newton, is_distance)
            return
        lam, V, gt, newton = _eigenbasis(rows.take(self.point.H), scaled.d, scaled.diag_h, scaled.g_h)
        gn_h = torch.where(newton.to(lam.device)[:, None], -_times(V, gt / lam), 0.0)
        for kept, value in (
            (m.lam, lam),
            (m.V, V),
            (m.gt, gt),
        ):
            rows.put(kept, value)
        self._put_newton(rows, scaled, gn_h, scaled.d * gn_h, newton, newton)

    def _put_newton(self, rows, scaled: _Scaled, gn_h, distance, newton, is_distance) -> None:
        m = self.model
        for kept, value in (
            (m.newton, newton),
            (m.is_distance, is_distance),
            (m.gn_h, gn_h),
            (m.distance, distance),
            (m.gn_norm, lane(safe_norm(gn_h))),
            (m.gn_pred, -scaled.value(gn_h)),
        ):
            rows.put(kept, value)

    def _solved_step(self, rows, scaled: _Scaled) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """The regularised Gauss-Newton step of each new model in ``x`` (0 without one), for the subspace solver.

        Also where there is one, and where its ridge is light enough to estimate the distance to the minimiser.
        """
        g, H = rows.take(self.point.g), rows.take(self.point.H)
        d2 = scaled.d**2
        mean = lane((d2 * H.diagonal(dim1=-2, dim2=-1) + scaled.diag_h).mean(-1))
        unit = mean.clamp(min=torch.finfo(g.dtype).tiny)
        reg = _reg_term(scaled, rows.take(self.region.radius))
        step = torch.zeros_like(g)
        newton, light = (
            torch.zeros(len(rows), dtype=torch.bool, device="cpu"),
            torch.zeros(len(rows), dtype=torch.bool, device="cpu"),
        )
        for factor in RIDGES:  # as a single run: the ridge grows while the solve fails or gives no descent step
            asking = ~newton
            if not bool(asking.any()):
                break
            on, ridge = asking.to(g.device), reg + unit * factor
            damp = (scaled.diag_h + per_row(reg, g) + per_row(unit * factor, g)) / d2
            d, info = torch.linalg.solve_ex(H[on] + torch.diag_embed(damp[on]), -g[on])
            ok = (info == 0).cpu() & torch.isfinite(d).all(-1).cpu() & (self._dot(g[on], d) < 0)
            found = asking.nonzero()[:, 0][ok]
            step[found.to(g.device)] = d[ok.to(g.device)]
            newton[found] = True
            light[found] = (ridge <= 1e-3 * unit)[found]
        return step, newton, light

    def _region_step(self, rows) -> torch.Tensor:
        """Each problem's step in its trust region: the Gauss-Newton step where it fits, or one on the boundary."""
        m, radius = self.model, rows.take(self.region.radius)
        newton = rows.take(m.newton)
        inside = newton & (rows.take(m.gn_norm) <= radius)
        p_h = rows.take(m.gn_h)
        rows.where(inside).put(m.alpha, 0.0)
        cut = rows.where(~inside)
        if len(cut):
            step = self._subspace_step if self.subspace else self._boundary_step
            p_h[(~inside).to(p_h.device)] = step(cut, newton[~inside], radius[~inside])
        return p_h

    def _subspace_step(self, rows, newton: torch.Tensor, radius: torch.Tensor) -> torch.Tensor:
        """Each problem's subspace step to the boundary, or the one along the gradient where there is none."""
        g_h = rows.take(self.model.g_h)
        p_h = per_row(-(radius / lane(safe_norm(g_h))), g_h) * g_h
        if bool(newton.any()):
            at, on = rows.where(newton), newton.to(g_h.device)
            steps, found = subspace_rows(g_h[on], at.take(self.model.gn_h), self._scaled(at).bh, radius[newton])
            p_h[on] = torch.where(found.to(g_h.device)[:, None], steps, p_h[on])
        return p_h

    def _boundary_step(self, rows, newton: torch.Tensor, radius: torch.Tensor) -> torch.Tensor:
        """:func:`_solve_more` for each problem, with the questions of their root findings answered together."""
        m = self.model
        lam, V, gt, alpha = rows.take(m.lam), rows.take(m.V), rows.take(m.gt), rows.take(m.alpha)
        gt_norm = lane(safe_norm(gt))
        settings = zip(newton.tolist(), gt_norm.tolist(), radius.tolist(), alpha.tolist(), strict=True)
        searches = [_more_root(full, norm, r, None if math.isnan(a) else a) for full, norm, r, a in settings]
        alpha = torch.full_like(alpha, math.nan)  # what a search that under- or overflows leaves
        answers: list[Any] = [None] * len(searches)
        asking = list(range(len(searches)))
        while asking:
            questions, still = [], []
            for j in asking:
                try:
                    questions.append(searches[j].send(answers[j]))
                    still.append(j)
                except StopIteration as found:
                    alpha[j] = found.value
                except ArithmeticError:
                    pass
            asking = still
            if asking:
                at = torch.tensor(asking, device=lam.device)
                denom = lam[at] + per_row(torch.tensor(questions, dtype=torch.float64, device="cpu"), lam)
                norms, slopes = (gt[at] / denom).norm(dim=-1), ((gt[at] ** 2) / denom**3).sum(-1)
                for j, norm, slope in zip(asking, lane(norms).tolist(), lane(slopes).tolist(), strict=True):
                    answers[j] = norm, slope
        p = -_times(V, gt / (lam + per_row(alpha, lam)))
        norm = lane(safe_norm(p))
        found = (norm > 0) & torch.isfinite(norm)
        rows.put(m.alpha, torch.where(found, alpha, math.nan))
        steepest = -_times(V, gt / per_row(gt_norm, gt)) * per_row(radius, gt)
        return torch.where(found.to(p.device)[:, None], p * per_row(radius / norm, p), steepest)

    def _step(self, rows):
        """Check the new models, then make each problem's trial: those that need no evaluation are judged at once."""
        while True:
            rows, fresh = self._check_new_models(self._continuing(rows))
            if not len(rows):
                return
            self._linearise(fresh)
            known, fn = self._try(rows)
            if not len(known):
                return
            self._settle(known, fn, torch.zeros(len(known), dtype=torch.bool, device="cpu"), None)
            rows = known.where(~self.driver.done[known.idx])  # rejected: a shorter step from the same point

    def _try(self, rows):
        """Each problem's step and trial point. Returns the trials that need no evaluation, and their losses.

        Those are the ones that leave ``x`` where it is, repeat the last rejected point, or leave the numbers.
        """
        region, scaled = self.region, self._scaled(rows)
        x, x_h = rows.take(self.point.x), self._scaled_point(rows)
        p_h = self._region_step(rows)
        p, pred = scaled.d * p_h, -scaled.value(p_h)
        if self.bounded:
            lb, ub = rows.take(self.lb_h), rows.take(self.ub_h)
            out = ~rows_in_box(x_h + p, lb, ub)
            if bool(out.any()):
                o = rows.where(out.cpu())
                radius, theta = o.take(region.radius), o.take(self.model.theta)
                step = _constrained_step(self._scaled(o), x_h[out], lb[out], ub[out], p[out], p_h[out], radius, theta)
                p[out], p_h[out], pred[out.cpu()] = step
        x_new = self._retract(rows, x, p)
        if self.bounded:
            x_new = make_strictly_feasible(x_new, rows.take(self.lb), rows.take(self.ub))
        first = rows.take(region.rejections) == 0
        for kept, value in (
            (region.pred, pred),
            (region.step_max, max_lane(p)),
            (region.step_norm, lane(safe_norm(p_h))),
            (self.trial_x, x_new),
            (self.trial_system, (first & rows.take(region.full_first)) | (not self.has_value_fun)),
        ):
            rows.put(kept, value)
        f_val = rows.take(self.point.f_val)
        still = (x_new == x).all(-1)
        fn, known = f_val, still
        if self.manifold is not None:
            repeated = ~still & rows.take(region.has_rejected) & (x_new == rows.take(region.rejected_x)).all(-1)
            lost = ~still & ~torch.isfinite(x_new).all(-1)
            fn = torch.where(repeated, rows.take(region.rejected_f), torch.where(lost, math.inf, f_val))
            known = still | repeated | lost
        rows.where(~known).put(self.stage, TRIAL)
        return rows.where(known), fn[known]

    def _accepts(self, rows, fn: torch.Tensor) -> torch.Tensor:
        """The acceptance test of each evaluated trial, on its loss ``fn``."""
        f_val, region = rows.take(self.point.f_val), self.region
        small = trial_small(
            rows.take(region.step_max), fn, f_val, rounding_noise(f_val, self.loss_dtype), self.step_tol
        )
        return accept_trial(flag(True), fn, f_val, rows.take(region.pred), f_val - fn, small, 0.0)

    def _settle(self, rows, fn: torch.Tensor, ok: torch.Tensor, reply):
        """After each trial, accepted (``ok``) on the loss ``fn`` or rejected: the radius, the move and the stops.

        ``reply`` is the system's at the accepted trials (``None`` where there is none).
        """
        if not len(rows):
            return
        region, m = self.region, self.model
        f_val, pred, radius = rows.take(self.point.f_val), rows.take(region.pred), rows.take(region.radius)
        noise = rounding_noise(f_val, self.loss_dtype)
        small = trial_small(rows.take(region.step_max), fn, f_val, noise, self.step_tol)
        stalled = small & trial_stalled(fn, pred, noise, radius, rows.take(region.radius0))
        if self.first_trial == "auto":
            first = rows.take(region.rejections) == 0
            rows.where(first).put(region.full_first, ok[first])
        after = radius_after_trial(fn, f_val, pred, rows.take(region.step_norm), radius)
        rows.put(region.radius, after)
        # SciPy keeps the multiplier in step with the radius
        rows.put(m.alpha, rows.take(m.alpha) * torch.where((radius > 0) & (after > 0), radius / after, 1.0))
        rows.put(self.stage, STEP)
        if reply is not None:
            self._accept(rows.where(ok), fn[ok], stalled[ok], reply.where(ok))
        self._reject(rows.where(~ok), fn[~ok], stalled[~ok], after[~ok])

    def _accept(self, rows, fn, stalled, reply):
        """Move each problem to its accepted trial, and the stops there."""
        if not len(rows):
            return
        distance = rows.take(self.model.distance)
        close = rows.take(self.model.is_distance) & self._short(rows, distance)
        ftol_hit = function_change_small(self.ftol, rows.take(self.point.f_val), fn) & ~close
        stalled = stalled & ~close & ~ftol_hit
        it = self._move(rows, lane(reply.loss), reply)
        rows.put(self.region.rejections, 0)
        rows.put(self.region.has_rejected, False)
        stop = self._notify(rows, True, it)
        self.driver.finish(rows.where(close), True, "step below step_tol", it[close])
        self.driver.finish(rows.where(ftol_hit), True, "function change below ftol", it[ftol_hit])
        self.driver.finish(rows.where(stalled), True, "predicted decrease below rounding noise", it[stalled])
        self._stop(rows, stop, it)

    def _reject(self, rows, fn, stalled, radius):
        """Count each rejected trial, and the stops after it."""
        if not len(rows):
            return
        region, m, x = self.region, self.model, rows.take(self.point.x)
        if self.manifold is not None:
            x_new = rows.take(self.trial_x)
            moved = (x_new != x).any(-1)
            at = rows.where(moved)
            at.put(region.rejected_x, x_new[moved])
            at.put(region.rejected_f, fn[moved])
            at.put(region.has_rejected, True)
        region.rejections[rows.idx] += 1
        self.point.it[rows.idx] += 1
        it = rows.take(self.point.it)
        stop = self._notify(rows, False, it)
        judged = rows.take(m.is_distance) & torch.isfinite(fn) & ~stalled
        still = judged & unmoved(self.manifold, x, self._retract(rows, x, rows.take(m.distance)), batch=True)
        noisy = judged & ~still & below_noise(rows.take(m.gn_pred), fn, rows.take(self.point.f_val), self.loss_dtype)
        going = ~stalled & ~still & ~noisy
        collapsed = going & ~(radius > 0)
        stuck = going & ~collapsed & (rows.take(region.rejections) >= self.max_rejections)
        self.driver.finish(
            rows.where(stalled | noisy), True, "predicted decrease below rounding noise", it[stalled | noisy]
        )
        self.driver.finish(rows.where(still), True, "step below the resolution of x", it[still])
        self.driver.finish(rows.where(collapsed), False, "trust region collapsed", it[collapsed])
        self.driver.finish(rows.where(stuck), False, "too many rejected steps in a row", it[stuck])
        self._stop(rows, stop, it)
