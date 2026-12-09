"""The L-BFGS-B search direction: generalised Cauchy point and subspace minimisation.

After Byrd, Lu, Nocedal and Zhu, "A Limited Memory Algorithm for Bound Constrained Optimization" (SIAM J.
Sci. Comput. 16, 1995), with the direct primal subspace minimisation of section 5.1. The inverse-Hessian
approximation of :func:`piazzi.lbfgs` is the two-loop recursion; here the *Hessian* approximation is needed
(to minimise its quadratic model over the box), in the compact form ``B = theta I - W M W^T`` with
``W = [Y, theta S]`` and ``M = [[-D, L^T], [L, theta S^T S]]^-1``.

Everything here runs on the CPU in float64 (a few ``2m x 2m`` matrices and ``n x 2m`` vectors), whatever
the device and dtype of ``x``.
"""

from __future__ import annotations

import math

import torch

__all__ = ["bounded_direction", "parse_bounds", "projected_gradient_norm"]


def parse_bounds(bounds, x: torch.Tensor, shape: torch.Size) -> tuple[torch.Tensor, torch.Tensor]:
    """Flat ``(lb, ub)`` tensors like ``x`` from the ways ``minimize`` takes bounds, as in SciPy's wrappers.

    A ``(lb, ub)`` pair of floats or tensors of the shape of ``x0``; an ``(n, 2)`` tensor of ``(min, max)`` rows;
    or an object with ``lb`` and ``ub`` attributes (such as :class:`scipy.optimize.Bounds`, which need not be
    imported). ``-inf`` / ``inf`` mean no bound. A lower bound above its upper bound is an error.
    """
    if hasattr(bounds, "lb") and hasattr(bounds, "ub"):
        pair = (bounds.lb, bounds.ub)
    elif isinstance(bounds, torch.Tensor):
        if bounds.shape != (x.numel(), 2):
            raise ValueError(f"a tensor of bounds must have shape (n, 2) = {(x.numel(), 2)}, got {tuple(bounds.shape)}")
        pair = (bounds[:, 0].reshape(shape), bounds[:, 1].reshape(shape))
    elif isinstance(bounds, (tuple, list)) and len(bounds) == 2:
        pair = tuple(bounds)
    else:
        raise ValueError("bounds must be a (lb, ub) pair, an (n, 2) tensor or an object with lb and ub")
    if any(isinstance(b, (tuple, list)) for b in pair):
        # SciPy's per-variable [(min, max), ...] cannot be told apart from a (lb, ub) pair of lists when n = 2, and
        # would silently pin the variables: refuse every sequence (tensors, arrays and numbers are fine).
        raise ValueError(
            "bounds given as lists or tuples are ambiguous (a (lb, ub) pair, or SciPy's per-variable (min, max) "
            "pairs): pass (lb, ub) as tensors, or an (n, 2) tensor of (min, max) rows"
        )
    parts = []
    for b, none in zip(pair, (-math.inf, math.inf), strict=True):
        b = torch.as_tensor(none if b is None else b, dtype=x.dtype, device=x.device)  # None: no bound
        if b.dim() > 0 and b.shape != shape:
            raise ValueError(f"a bound must be a scalar or have the shape of x0, {tuple(shape)}; got {tuple(b.shape)}")
        parts.append(b.expand(shape).reshape(-1).clone())
    lb, ub = parts
    if not bool((lb <= ub).all()):
        raise ValueError("infeasible bound: a lower bound exceeds the upper bound")
    return lb, ub


def step_to_bound(
    x: torch.Tensor, d: torch.Tensor, lb: torch.Tensor, ub: torch.Tensor, *, skip_zero_gaps: bool = False
) -> tuple[float, torch.Tensor]:
    """The step ``t`` at which ``x + t d`` first reaches a bound, and the entries that reach theirs there.

    Each entry with ``d != 0`` reaches the bound it moves towards at ``(bound - x) / d``; ``t`` is the smallest of these
    (``inf`` if ``d`` is zero), not clamped: it is negative for an ``x`` outside the box that moves away from it. With
    ``skip_zero_gaps``, an entry already on the bound that it moves towards does not count, as one that stays clipped
    at every step of a projected search. The bounded solvers share it: the step that L-BFGS-B may take inside the box,
    and the faces that ``trf``'s reflection and dogleg's rectangular and projected steps reach.

    Returns:
        tuple: ``(t, faces)``, ``faces`` a boolean tensor of the shape of ``x``.
    """
    limit = torch.where(d > 0, ub, lb)
    reach = d != 0
    if skip_zero_gaps:
        reach = reach & (limit != x)
    strides = torch.where(reach, (limit - x) / d, math.inf)
    t = strides.min().item()
    return t, strides == t


def step_in_box(
    x: torch.Tensor, step: torch.Tensor, lb: torch.Tensor, ub: torch.Tensor, scale: torch.Tensor | None = None
) -> torch.Tensor:
    """``x + scale * step`` kept in ``[lb, ub]``: ``P(x + step)`` without a ``scale``.

    With a ``scale`` (``x_scale``), a coordinate whose step reaches a bound in the scaled coordinates, ``x / scale +
    step`` against ``lb / scale`` or ``ub / scale``, lands on it exactly, as it does without one: ``x + scale * step``
    can round to an ulp short of the bound, which a clamp does not correct, and the coordinate would not count as
    active at the next point.
    """
    moved = torch.minimum(torch.maximum(x + (step if scale is None else scale * step), lb), ub)
    if scale is None:
        return moved
    y = x / scale + step
    return torch.where(y <= lb / scale, lb, torch.where(y >= ub / scale, ub, moved))


def projected_gradient_norm(x: torch.Tensor, g: torch.Tensor, lb: torch.Tensor, ub: torch.Tensor) -> float:
    """Max-norm of the projected gradient ``P(x - g) - x`` (the optimality measure of L-BFGS-B)."""
    pg = g.clone()
    neg, pos = g < 0, g > 0
    pg[neg] = torch.maximum(x - ub, g)[neg]  # a step down the gradient stops at the upper bound
    pg[pos] = torch.minimum(x - lb, g)[pos]
    return pg.abs().max().item() if pg.numel() else 0.0


def _compact(S: list[torch.Tensor], Y: list[torch.Tensor], theta: float):
    """``W`` (n x 2k) and ``M`` (2k x 2k) of the compact representation ``B = theta I - W M W^T``."""
    s_mat, y_mat = torch.stack(S, dim=1), torch.stack(Y, dim=1)
    sy, ss = s_mat.T @ y_mat, s_mat.T @ s_mat
    top = torch.cat([-torch.diag(sy.diagonal()), torch.tril(sy, -1).T], dim=1)
    bottom = torch.cat([torch.tril(sy, -1), theta * ss], dim=1)
    M = torch.linalg.inv(torch.cat([top, bottom], dim=0))
    return torch.cat([y_mat, theta * s_mat], dim=1), M


def _cauchy_point(x, g, lb, ub, theta, W, M):
    """Generalised Cauchy point of the quadratic model along the projected gradient path (Algorithm CP).

    Returns ``xc`` and ``c = W^T (xc - x)`` (``None`` without memory).
    """
    inf = math.inf
    t = torch.full_like(x, inf)
    neg, pos = (g < 0) & torch.isfinite(ub), (g > 0) & torch.isfinite(lb)
    t[neg] = ((x - ub) / g)[neg]
    t[pos] = ((x - lb) / g)[pos]
    d = torch.where(t > 0, -g, torch.zeros_like(g))
    xc = x.clone()
    two_k = 0 if W is None else W.shape[1]
    p = x.new_zeros(two_k) if W is None else W.T @ d
    c = x.new_zeros(two_k)
    fp = -torch.dot(d, d).item()
    mp = x.new_zeros(two_k) if W is None else M @ p
    fpp = -theta * fp - torch.dot(p, mp).item()
    dt_min = -fp / fpp if fpp > 0 else inf
    t_old = 0.0
    order = torch.argsort(t)
    for i in order.tolist():
        t_i = t[i].item()
        if not math.isfinite(t_i) or t_i <= 0:
            continue
        dt = t_i - t_old
        if dt_min < dt:
            break
        xc[i] = ub[i] if d[i] > 0 else lb[i]
        z = (xc[i] - x[i]).item()
        gi = g[i].item()
        if W is not None:
            c = c + dt * p
            wi = W[i]
            mwi = M @ wi
            fp = fp + dt * fpp + gi * gi + theta * gi * z - gi * torch.dot(wi, M @ c).item()
            fpp = fpp - theta * gi * gi - 2 * gi * torch.dot(wi, M @ p).item() - gi * gi * torch.dot(wi, mwi).item()
            p = p + gi * wi
        else:
            fp = fp + dt * fpp + gi * gi + theta * gi * z
            fpp = fpp - theta * gi * gi
        d[i] = 0.0
        dt_min = -fp / fpp if fpp > 0 else inf
        t_old = t_i
    dt_min = max(dt_min, 0.0) if math.isfinite(dt_min) else 0.0
    t_old += dt_min
    moving = d != 0
    xc[moving] = x[moving] + t_old * d[moving]
    if W is not None:
        c = c + dt_min * p
    return xc, (c if W is not None else None)


def _subspace_minimisation(x, g, xc, c, theta, W, M, lb, ub):
    """Truncated Newton step of the model over the variables free at ``xc`` (direct primal method)."""
    free = (xc > lb) & (xc < ub)
    if not bool(free.any()):
        return xc
    if W is None:  # B = theta I
        r = (g + theta * (xc - x))[free]
        dhat = -r / theta
    else:
        r = (g + theta * (xc - x) - W @ (M @ c))[free]
        wf = W[free]
        v = M @ (wf.T @ r)
        N = torch.eye(W.shape[1], dtype=x.dtype, device=x.device) - (M @ (wf.T @ wf)) / theta
        v = torch.linalg.solve(N, v)
        dhat = -r / theta - (wf @ v) / theta**2
    xf, lf, uf = xc[free], lb[free], ub[free]
    alpha = 1.0
    up, down = dhat > 0, dhat < 0
    if bool(up.any()):
        alpha = min(alpha, ((uf - xf) / dhat)[up].min().item())
    if bool(down.any()):
        alpha = min(alpha, ((lf - xf) / dhat)[down].min().item())
    xbar = xc.clone()
    xbar[free] = xf + max(alpha, 0.0) * dhat
    return xbar


def bounded_direction(x, g, lb, ub, S, Y):
    """The L-BFGS-B direction ``xbar - x`` from the memory ``S``, ``Y`` (lists of flat float64 CPU tensors).

    ``xbar`` is the subspace minimiser reached from the generalised Cauchy point; ``x + t d`` is feasible for
    ``0 <= t <= 1``. Without memory (``S`` empty) the model is ``theta I`` with ``theta = 1``, so the direction is
    the projected steepest-descent step to the Cauchy point.
    """
    if S:
        theta = torch.dot(Y[-1], Y[-1]).item() / torch.dot(S[-1], Y[-1]).item()
        W, M = _compact(S, Y, theta)
    else:
        theta, W, M = 1.0, None, None
    xc, c = _cauchy_point(x, g, lb, ub, theta, W, M)
    return _subspace_minimisation(x, g, xc, c, theta, W, M, lb, ub) - x
