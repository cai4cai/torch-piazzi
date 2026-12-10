"""Dense Levenberg-Marquardt for independent least-squares problems."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from enum import IntEnum

import torch

from ._arguments import check_tolerances
from ._stopping import RESOLUTION_ULPS
from ._tensors import check_x0, transfer


@dataclass
class BatchedIterationInfo:
    """Snapshot passed to a batched least-squares callback after each round.

    All tensors are on the device of ``x0``. A finished row keeps its previous state and
    counts, and is not marked active or accepted in subsequent rounds.

    Attributes:
        iteration (int): index of this batch round, from zero.
        x (Tensor): current points, of shape ``(B, *point_shape)``.
        fun (Tensor): current losses, of shape ``(B,)``.
        fun_start (Tensor): losses before the round, of shape ``(B,)``.
        active (Tensor): boolean mask of shape ``(B,)`` for rows that entered the round.
        accepted (Tensor): boolean mask of shape ``(B,)`` for rows that accepted a step.
        n_iter (Tensor): number of iterations per row, of shape ``(B,)``.
        n_fun (Tensor): value-only evaluations per row, of shape ``(B,)``.
        n_system (Tensor): full system evaluations per row, of shape ``(B,)``.
        n_fun_grad (Tensor): value-and-gradient evaluations per row, of shape ``(B,)``; always zero.
    """

    iteration: int
    x: torch.Tensor
    fun: torch.Tensor
    fun_start: torch.Tensor
    active: torch.Tensor
    accepted: torch.Tensor
    n_iter: torch.Tensor
    n_fun: torch.Tensor
    n_system: torch.Tensor
    n_fun_grad: torch.Tensor


@dataclass
class BatchedOptimizeResult:
    """Per-problem outcome of :func:`piazzi.least_squares_batched`.

    All tensors are on the device of ``x0`` and in input order.

    Attributes:
        x (Tensor): last accepted points, of shape ``(B, *point_shape)`` and the dtype of ``x0``.
        fun (Tensor): losses at ``x``, of shape ``(B,)``.
        converged (Tensor): boolean convergence flags, of shape ``(B,)``.
        message (tuple of str): one stopping reason per problem, in input order.
        n_iter (Tensor): number of iterations per problem, of shape ``(B,)``.
        n_fun (Tensor): value-only evaluations per problem, of shape ``(B,)``.
        n_system (Tensor): full system evaluations per problem, of shape ``(B,)``.
        n_fun_grad (Tensor): value-and-gradient evaluations per problem, of shape ``(B,)``; always zero.
    """

    x: torch.Tensor
    fun: torch.Tensor
    converged: torch.Tensor
    message: tuple[str, ...]
    n_iter: torch.Tensor
    n_fun: torch.Tensor
    n_system: torch.Tensor
    n_fun_grad: torch.Tensor


class _Stop(IntEnum):
    ACTIVE = 0
    ZERO_GRADIENT = 1
    GRADIENT_TOL = 2
    SHORT_STEP = 3
    WORKING_PRECISION = 4
    FUNCTION_TOL = 5
    INVALID_START = -1
    INVALID_MODEL = -2
    REJECTIONS = -3
    CALLBACK = -4
    MAX_ITER = -5


_MESSAGES = {
    _Stop.ZERO_GRADIENT: "gradient is zero",
    _Stop.GRADIENT_TOL: "gradient below gtol",
    _Stop.SHORT_STEP: "step below step_tol",
    _Stop.WORKING_PRECISION: "at working precision",
    _Stop.FUNCTION_TOL: "function change below ftol",
    _Stop.INVALID_START: "point or objective is not finite at x0",
    _Stop.INVALID_MODEL: "gradient or curvature is not finite at x0",
    _Stop.REJECTIONS: "too many rejected steps in a row",
    _Stop.CALLBACK: "stopped by callback",
    _Stop.MAX_ITER: "max_iter reached",
}


def _dense_step(H: torch.Tensor, g: torch.Tensor, ridge: torch.Tensor) -> torch.Tensor:
    """Use Cholesky first and retry only failed rows with the usual dense LU solve."""
    A = H + torch.diag_embed(ridge.expand_as(g))
    rhs = -g.unsqueeze(-1)
    factor, info = torch.linalg.cholesky_ex(A)
    bad = (info != 0).nonzero(as_tuple=True)[0]
    if bad.numel():
        # Do not pass failed factors to cholesky_solve.
        step = torch.full_like(rhs, math.nan)
        good = (info == 0).nonzero(as_tuple=True)[0]
        if good.numel():
            step[good] = torch.cholesky_solve(rhs[good], factor[good])
        fallback, lu_info = torch.linalg.solve_ex(A[bad], rhs[bad])
        step[bad] = fallback.masked_fill((lu_info != 0)[:, None, None], math.nan)
    else:
        step = torch.cholesky_solve(rhs, factor)
    return step.squeeze(-1)


def _predicted_decrease(H: torch.Tensor, g: torch.Tensor, step: torch.Tensor) -> torch.Tensor:
    return -((g + 0.5 * (H @ step.unsqueeze(-1)).squeeze(-1)) * step).sum(dim=-1)


def least_squares_batched(
    fun: Callable[..., torch.Tensor],
    x0: torch.Tensor,
    *,
    jac: Callable[..., torch.Tensor],
    args: tuple[torch.Tensor, ...] = (),
    max_iter: int = 100,
    max_step: float = 1.0,
    step_tol: float = 1e-5,
    gtol: float = 0.0,
    xtol: float = 0.0,
    ftol: float = 0.0,
    tau: float = 1e-3,
    max_rejections: int = 20,
    damping: str = "identity",
    solve_dtype: torch.dtype = torch.float64,
    solve_device: str | torch.device = "cpu",
    callback: Callable[[BatchedIterationInfo], bool | None] | None = None,
) -> BatchedOptimizeResult:
    """Fit a batch of independent dense least-squares problems with Levenberg-Marquardt.

    Each item minimises ``0.5 * sum(r**2)`` with its own damping, rejection count and
    stopping rule. The objective runs in the dtype and on the device of ``x0``; the
    damped normal equations are solved in float64 on the CPU by default. Functions must
    work with :func:`torch.func.vmap`. Only active rows are evaluated; a residual used
    to build a system counts towards ``n_system``, and a residual evaluated without a
    Jacobian towards ``n_fun``. A trial point already evaluated for that row is not
    evaluated again. Only strictly decreasing, finite trials with finite models are accepted.

    A row converges at a zero gradient, on ``gtol``, when the damped and lightly ridged
    Gauss-Newton steps both meet the step tolerance, or (``"at working precision"``) when a
    rejected trial leaves the loss within its rounding noise ``8 * eps * |loss|`` and the
    lightly ridged Gauss-Newton step from the current point is a descent step that either
    predicts a decrease below that noise or moves no entry by more than 64 units in the last
    place of its scale. As in :func:`piazzi.levenberg_marquardt`, that step need not meet
    ``step_tol``: in float32, rounding noise in the gradient keeps it above ``step_tol`` at
    the minimiser of a problem with nonzero residuals. ``ftol``
    only applies after an accepted, lightly damped, uncapped step. Non-finite starting
    points or models, too many rejections, the iteration limit and a callback stop all
    report non-convergence for the affected rows.

    Args:
        fun (Callable): ``fun(x, *args) -> r`` for one problem, returning a non-empty
            residual vector of shape ``(m,)`` in the dtype and on the device of ``x``.
        x0 (Tensor): non-empty batch of starting points of shape ``(B, *point_shape)``.
            ``n`` is the number of entries in one point, with a scalar point allowed.

    Keyword Args:
        jac (Callable): ``jac(x, *args) -> J`` for one problem, returning the dense
            Jacobian of shape ``(m, n)`` in the dtype and on the device of ``x``.
            It supplies derivatives without calling ``fun`` again.
        args (tuple of Tensor, optional): per-problem data, each tensor with leading
            dimension ``B`` on the device of ``x0``. ``fun`` and ``jac`` receive one
            slice from each tensor. Default: ``()``.
        max_iter (int, optional): iteration limit per row, including rejections. Default: ``100``.
        max_step (float, optional): cap on the max-norm of the trial step. Default: ``1.0``.
        step_tol (float, optional): absolute tolerance on the max-norm of a step. Default: ``1e-5``.
        gtol (float, optional): absolute max-norm gradient tolerance. Default: ``0.0``.
        xtol (float, optional): relative 2-norm step tolerance, using ``xtol * (xtol + ||x||)``.
            Default: ``0.0`` (off).
        ftol (float, optional): tolerance on the relative change of loss. Default: ``0.0`` (off).
        tau (float, optional): initial damping, relative to the largest diagonal of ``J^T J``
            for identity damping. Default: ``1e-3``.
        max_rejections (int, optional): consecutive rejections allowed per row. Default: ``20``.
        damping (str, optional): ``"identity"`` or ``"marquardt"`` (largest diagonal of
            ``J^T J`` seen so far per coordinate). Default: ``"identity"``.
        solve_dtype (torch.dtype, optional): dtype of the linear solve. Default: ``torch.float64``.
        solve_device (str or torch.device, optional): device of the linear solve. Default: ``"cpu"``.
        callback (Callable, optional): receives a :class:`piazzi.BatchedIterationInfo` snapshot
            after each round, accepted or rejected. Returning ``True`` stops all unfinished rows.
            Default: ``None``.

    Returns:
        BatchedOptimizeResult: the fitted points and per-problem losses, counts and stopping reasons.

    See Also:
        - :func:`piazzi.least_squares`: the single-problem interface, which also supports autodiff and robust losses.
        - :func:`piazzi.levenberg_marquardt`: the single-problem solver on user-supplied normal equations.

    Example::

        >>> target = torch.tensor([[2.0], [3.0]])
        >>> result = piazzi.least_squares_batched(
        ...     lambda x, y: x - y, torch.zeros_like(target), jac=lambda x, y: x.new_ones(1, 1), args=(target,)
        ... )
        >>> torch.allclose(result.x, target)
        True
    """
    x, shape = check_x0(x0)
    if not shape or not x.numel():
        raise ValueError("x0 must contain a non-empty batch of non-empty points")
    B = shape[0]
    x = x.reshape(B, -1)
    n = x.shape[1]
    if any(not arg.ndim or arg.shape[0] != B or arg.device != x.device for arg in args):
        raise ValueError("each arg must have the leading dimension of x0 and be on the same device")
    check_tolerances(ftol, gtol, xtol)
    if max_iter < 0 or max_rejections < 1 or not (max_step > 0 and step_tol >= 0 and 0 < tau < math.inf):
        raise ValueError("invalid iteration limit, step tolerance, step cap or initial damping")
    if damping not in ("identity", "marquardt"):
        raise ValueError(f"damping must be 'identity' or 'marquardt', got {damping!r}")
    if solve_dtype not in (torch.float32, torch.float64):
        raise ValueError("solve_dtype must be torch.float32 or torch.float64")
    solve_device = torch.device(solve_device)
    if solve_device.type == "mps" and solve_dtype == torch.float64:
        raise ValueError("float64 linear solves are not supported on MPS")

    mapped_fun, mapped_jac = torch.func.vmap(fun), torch.func.vmap(jac)
    status = torch.zeros(B, dtype=torch.long, device=x.device)
    n_iter, n_fun, n_system, rejections = (torch.zeros_like(status) for _ in range(4))
    f = x.new_full((B,), math.nan)
    H = torch.zeros(B, n, n, dtype=solve_dtype, device=solve_device)
    g = H.new_zeros(B, n)
    lam = H.new_zeros(B)
    nu = H.new_full((B,), 2.0)
    seen = torch.zeros_like(g)
    eps = torch.finfo(x.dtype).eps
    ridge_cap = torch.finfo(solve_dtype).max / 8.0

    def evaluate(rows: torch.Tensor, points: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        with torch.no_grad():
            r = mapped_fun(points.reshape(-1, *shape[1:]).clone(), *(arg[rows] for arg in args)).detach().clone()
        if r.ndim != 2 or not r.shape[-1]:
            raise ValueError("fun must return a non-empty residual vector of shape (m,) for each problem")
        if r.device != x.device or r.dtype != x.dtype:
            raise ValueError("fun must return residuals on the device and in the dtype of x0")
        n_fun[rows] += 1
        return r, 0.5 * r.square().sum(dim=-1)

    def model(rows: torch.Tensor, points: torch.Tensor, r: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        with torch.no_grad():
            J = mapped_jac(points.reshape(-1, *shape[1:]).clone(), *(arg[rows] for arg in args)).detach()
        if J.shape != (*r.shape, n) or J.layout != torch.strided:
            raise ValueError("jac must return a dense Jacobian of shape (m, n) for each problem")
        if J.device != x.device or J.dtype != x.dtype:
            raise ValueError("jac must return Jacobians on the device and in the dtype of x0")
        n_fun[rows] -= 1
        n_system[rows] += 1
        JT = J.transpose(-2, -1)
        return transfer(JT @ J, solve_device, solve_dtype), transfer(
            (JT @ r.unsqueeze(-1)).squeeze(-1), solve_device, solve_dtype
        )

    def finite_model(curvature: torch.Tensor, gradient: torch.Tensor) -> torch.Tensor:
        return torch.isfinite(curvature).all(dim=(-1, -2)) & torch.isfinite(gradient).all(dim=-1)

    def check_gradient(rows: torch.Tensor) -> None:
        grad_max = g[rows.to(solve_device)].abs().amax(dim=-1)
        status[rows[(grad_max <= gtol).to(x.device)]] = _Stop.GRADIENT_TOL
        status[rows[(grad_max == 0).to(x.device)]] = _Stop.ZERO_GRADIENT

    def short(step: torch.Tensor, points: torch.Tensor) -> torch.Tensor:
        small = step.abs().amax(dim=-1) <= step_tol
        if xtol > 0:
            small |= torch.linalg.vector_norm(step, dim=-1) <= xtol * (xtol + torch.linalg.vector_norm(points, dim=-1))
        return small

    status[~torch.isfinite(x).all(dim=-1)] = _Stop.INVALID_START
    initial = (status == _Stop.ACTIVE).nonzero(as_tuple=True)[0]
    if initial.numel():
        r, f[initial] = evaluate(initial, x[initial])
        valid = torch.isfinite(f[initial])
        status[initial[~valid]] = _Stop.INVALID_START
        rows = initial[valid]
        if rows.numel():
            h0, g0 = model(rows, x[rows], r[valid])
            finite = finite_model(h0, g0)
            status[rows[~finite.to(x.device)]] = _Stop.INVALID_MODEL
            rows = rows[finite.to(x.device)]
            work = rows.to(solve_device)
            H[work], g[work] = h0[finite], g0[finite]
            seen[work] = H[work].diagonal(dim1=-2, dim2=-1)
            lam[work] = (tau * seen[work].amax(dim=-1)).clamp(max=ridge_cap) if damping == "identity" else tau
            check_gradient(rows)

    # A capped or rounded step can revisit a trial point. A previously evaluated
    # point cannot now improve a strictly decreasing run, or still has its invalid model.
    capacity = min(8, max_iter + 1)
    visited_x = x.new_full((capacity, B, n), math.nan)
    visited_f = f.new_full((capacity, B), math.nan)
    visited_x[0], visited_f[0] = x, f
    used = 1

    for iteration in range(max_iter):
        active = status == _Stop.ACTIVE
        rows = active.nonzero(as_tuple=True)[0]
        if not rows.numel():
            break
        f_start = f.clone() if callback is not None else None
        n_iter[rows] += 1
        work = rows.to(solve_device)
        h, grad, point, old = H[work], g[work], x[rows], f[rows]
        diag = h.diagonal(dim1=-2, dim2=-1)
        if damping == "identity":
            scale = torch.ones_like(diag[:, :1])
        else:
            scale = seen[work].clamp(min=1e-12 * seen[work].amax(dim=-1, keepdim=True))
        limit = (ridge_cap / scale.amax(dim=-1)).clamp(max=ridge_cap)
        ridge = lam[work].minimum(limit)[:, None] * scale
        d = _dense_step(h, grad, ridge)
        norm = d.abs().amax(dim=-1)
        uncapped = norm <= max_step
        if max_step < math.inf:
            capped = (d / norm.clamp(min=max_step)[:, None]) * max_step
            d = torch.where(uncapped[:, None], d, capped)
        trial = point + transfer(d, x.device, x.dtype)
        predicted = _predicted_decrease(h, grad, d)
        movable = (trial != point).any(dim=-1)
        finite_trial = torch.isfinite(trial).all(dim=-1)
        descent_model = torch.isfinite(predicted) & (predicted > 0)
        usable = finite_trial & descent_model.to(x.device)
        matches = (visited_x[:used, rows] == trial).all(dim=-1)
        repeated, slot = matches.to(torch.long).max(dim=0)
        repeated = repeated.bool()
        fresh = usable & movable & ~repeated
        trial_loss = torch.where(repeated, visited_f[slot, rows], math.nan)
        accepted = torch.zeros_like(fresh)
        if bool(fresh.any()):
            trial_rows = rows[fresh]
            r, losses = evaluate(trial_rows, trial[fresh])
            trial_loss[fresh] = losses
            if used == visited_f.shape[0]:
                growth = min(used, max_iter + 1 - used)
                visited_x = torch.cat((visited_x, x.new_full((growth, B, n), math.nan)))
                visited_f = torch.cat((visited_f, f.new_full((growth, B), math.nan)))
            visited_x[used, trial_rows], visited_f[used, trial_rows] = trial[fresh], losses
            used += 1
            improve = torch.isfinite(losses) & (losses < old[fresh])
            if bool(improve.any()):
                candidates = trial_rows[improve]
                points = trial[fresh][improve]
                new_H, new_g = model(candidates, points, r[improve])
                valid = finite_model(new_H, new_g)
                accepted[fresh.nonzero(as_tuple=True)[0][improve]] = valid.to(x.device)
                update = rows[accepted].to(solve_device)
                H[update], g[update] = new_H[valid], new_g[valid]
                seen[update] = torch.maximum(seen[update], new_H[valid].diagonal(dim1=-2, dim2=-1))

        moved = trial - point
        noise = (8 * eps) * old.abs()
        flat = finite_trial & ~accepted & torch.isfinite(trial_loss) & ((trial_loss - old).abs() <= noise)
        check = (accepted & short(moved, point)) | flat
        if bool(check.any()):
            sel = check.to(solve_device)
            # A scale from a stronger coordinate would hide motion along a weak one.
            # Only coordinates with no curvature need the row's scale to make the system solvable.
            gn_diag = diag[sel]
            gn_scale = torch.where(gn_diag > 0, gn_diag, gn_diag.amax(dim=-1, keepdim=True))
            gn = _dense_step(h[sel], grad[sel], 1e-6 * gn_scale)
            gn_pred = _predicted_decrease(h[sel], grad[sel], gn)
            descent = ((grad[sel] * gn).sum(dim=-1) < 0) & torch.isfinite(gn_pred) & (gn_pred > 0)
            gn_move = transfer(gn, x.device, x.dtype)
            p = point[check]
            entry_scale = p.abs().clamp(min=math.sqrt(eps) * p.abs().amax(dim=-1, keepdim=True))
            resolved = ((p + gn_move - p).abs() <= RESOLUTION_ULPS * eps * entry_scale).all(dim=-1)
            below_noise = (gn_pred <= transfer(noise[check], solve_device, solve_dtype)).to(x.device)
            stalled = resolved | below_noise
            close = torch.where(accepted[check], short(gn_move, p), stalled) & descent.to(x.device)
            status[rows[check][close]] = torch.where(accepted[check][close], _Stop.SHORT_STEP, _Stop.WORKING_PRECISION)

        accepted_rows = rows[accepted]
        x[accepted_rows], f[accepted_rows] = trial[accepted], trial_loss[accepted]
        if ftol > 0:
            light = (ridge <= 1e-3 * diag).all(dim=-1) & uncapped
            small_change = (old - trial_loss) <= ftol * old.abs()
            status[rows[accepted & light.to(x.device) & small_change & (status[rows] == _Stop.ACTIVE)]] = (
                _Stop.FUNCTION_TOL
            )
        check_gradient(accepted_rows[status[accepted_rows] == _Stop.ACTIVE])

        rejections[rows] = torch.where(accepted, 0, rejections[rows] + 1)
        accept_work = accepted.to(solve_device)
        actual = transfer((old - trial_loss)[accepted], solve_device, solve_dtype)
        rho = (actual / predicted[accept_work]).clamp(max=1.0)
        factor = (1.0 - (2.0 * rho - 1.0).pow(3)).clamp(min=1.0 / 3.0)
        lam[work[accept_work]] *= factor
        rejected = ~accept_work
        lam[work[rejected]] = (lam[work[rejected]] * nu[work[rejected]]).minimum(limit[rejected])
        nu[work] = torch.where(accept_work, 2.0, (2.0 * nu[work]).clamp(max=ridge_cap))
        status[(status == _Stop.ACTIVE) & (rejections >= max_rejections)] = _Stop.REJECTIONS

        if callback is not None:
            assert f_start is not None  # saved above when a callback is present
            flags = torch.zeros_like(active)
            flags[accepted_rows] = True
            if callback(
                BatchedIterationInfo(
                    iteration,
                    x.reshape(shape).clone(),
                    f.clone(),
                    f_start,
                    active,
                    flags,
                    n_iter.clone(),
                    n_fun.clone(),
                    n_system.clone(),
                    torch.zeros_like(n_fun),
                )
            ):
                status[status == _Stop.ACTIVE] = _Stop.CALLBACK
                break

    status[status == _Stop.ACTIVE] = _Stop.MAX_ITER
    return BatchedOptimizeResult(
        x.reshape(shape),
        f,
        status > 0,
        tuple(_MESSAGES[_Stop(code)] for code in status.tolist()),
        n_iter,
        n_fun,
        n_system,
        torch.zeros_like(n_fun),
    )
