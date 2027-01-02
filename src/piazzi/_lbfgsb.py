"""The L-BFGS-B search direction: generalised Cauchy point and subspace minimisation.

After Byrd, Lu, Nocedal and Zhu, "A Limited Memory Algorithm for Bound Constrained Optimization" (SIAM J.
Sci. Comput. 16, 1995), with the direct primal subspace minimisation of section 5.1. The inverse-Hessian
approximation of :func:`piazzi.lbfgs` is the two-loop recursion; here the *Hessian* approximation is needed
(to minimise its quadratic model over the box), in the compact form ``B = theta I - W M W^T`` with
``W = [Y, theta S]`` and ``M = [[-D, L^T], [L, theta S^T S]]^-1``.

Everything here runs on the CPU in float64 (a few ``2k x 2k`` matrices and ``n x 2k`` vectors, for ``k`` stored pairs),
whatever the device and dtype of ``x``. The functions are written once, with a first dimension over ``b`` problems that
store the same number of pairs (:func:`bounded_directions`): a single run is a batch of one (:func:`bounded_direction`),
and the vectorised phases of batched runs call them for the problems that store ``k`` pairs, one ``k`` at a time.
"""

from __future__ import annotations

import math

import torch

from ._tensors import dot

__all__ = ["bounded_direction", "bounded_directions"]


# Up to this many multiplications per problem, the products of two matrices are sums that PyTorch computes itself: the
# BLAS would be faster, but it can round a problem differently in a batch.
_OWN_PRODUCT = 2**16

# The Cauchy point looks at the breakpoints in blocks, the first of this size and each later one twice as large.
_FIRST_BLOCK = 64


def _product(A: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """``A v`` of each problem: ``(b, m, n)`` and ``(b, n)`` to ``(b, m)``.

    Each entry is a :func:`piazzi._tensors.dot`, which rounds the same for a batch of one as for a row of a larger
    batch, as long as the sums are not split over threads (from some tens of thousands of entries of ``A``). A batched
    matrix product with a vector does not, from matrices of 400 entries: PyTorch hands a batch of one to another BLAS
    routine.
    """
    return dot(A, v[:, None])


def _matmul(A: torch.Tensor, B: torch.Tensor, rows: int | None = None) -> torch.Tensor:
    """``A B`` of each problem: ``(b, m, n)`` and ``(b, n, q)`` to ``(b, m, q)``, rounded as for a batch of one.

    The BLAS does not promise that: on some processors, products of 18 entries by 18 rounded differently in a batch. So
    the products are sums of elementwise products here, up to ``m n q = 2**16`` (163 variables with 10 pairs). Larger
    ones are left to the BLAS, which is many times faster for them, and may differ in the last bits. The choice depends
    on the shape of one problem only, so it is the same in a batch: where ``A`` holds some of the rows of a matrix, as
    many as the batch needs, ``rows`` is the number of rows of that matrix, which counts instead of ``m``.
    """
    inner = A.shape[2]
    if (A.shape[1] if rows is None else rows) * inner * B.shape[2] > _OWN_PRODUCT:
        return A @ B
    if 0 < inner <= 8:  # few terms: add them up one by one, without a temporary of (b, m, q, n)
        total = A[:, :, :1] * B[:, :1]
        for j in range(1, inner):
            total += A[:, :, j : j + 1] * B[:, j : j + 1]
        return total
    return dot(A.contiguous()[:, :, None], B.mT.contiguous()[:, None])


def _compact(S: torch.Tensor, Y: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """``theta`` ``(b,)``, ``W`` ``(b, n, 2k)`` and ``M`` ``(b, 2k, 2k)`` of ``B = theta I - W M W^T``.

    ``S`` and ``Y`` are the pairs, ``(b, k, n)``, the newest last. Without any (``k = 0``), ``B = I``.
    """
    if not S.shape[1]:
        return S.new_ones(S.shape[0]), S.new_zeros(S.shape[0], S.shape[2], 0), S.new_zeros(S.shape[0], 0, 0)
    theta = dot(Y[:, -1], Y[:, -1]) / dot(S[:, -1], Y[:, -1])
    scale = theta[:, None, None]
    sy, ss = _matmul(S, Y.mT), _matmul(S, S.mT)
    lower = torch.tril(sy, -1)
    top = torch.cat([-torch.diag_embed(sy.diagonal(dim1=-2, dim2=-1)), lower.mT], dim=-1)
    bottom = torch.cat([lower, scale * ss], dim=-1)
    M = torch.linalg.inv(torch.cat([top, bottom], dim=-2))
    return theta, torch.cat([Y.mT, scale * S.mT], dim=-1), M


def _cauchy_point(
    x: torch.Tensor,
    g: torch.Tensor,
    lb: torch.Tensor,
    ub: torch.Tensor,
    theta: torch.Tensor,
    W: torch.Tensor,
    M: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Generalised Cauchy point of the quadratic model along the projected gradient path (Algorithm CP).

    The first local minimiser of the model along ``P(x - t g)``, whose pieces end at the breakpoints, the ``t`` at
    which a coordinate reaches its bound. The paper visits them in order and updates the slope ``f'`` and the curvature
    ``f''`` of the model from one piece to the next; those updates are sums, so here they are cumulative sums over a
    block of sorted breakpoints, and the piece that holds the minimiser is picked afterwards. The problems whose
    minimiser is further on go on with the next block, from the sums so far, so the sums, and how they round, do not
    depend on the blocks. Returns ``xc`` ``(b, n)`` and ``c = W^T (xc - x)`` ``(b, 2k)``.
    """
    inf = math.inf
    bound = torch.where(g < 0, ub, lb)  # the one that -g moves towards
    t = torch.where((g != 0) & torch.isfinite(bound), (x - bound) / g, inf)
    d = torch.where(t > 0, -g, 0.0)  # a coordinate already on that bound stays there
    # The state at x: p = W^T d, and the slope and the curvature of the model along d.
    p0 = _product(W.mT, d)
    fp0 = -dot(d, d)
    fpp0 = -theta * fp0 - dot(p0, _product(M, p0))
    # The breakpoints ahead, in order, then padding (a slope of 0 at a distance of 0, which changes no sum). Where the
    # first piece holds its minimiser, as away from the bounds, none is needed.
    ahead = (t > 0) & torch.isfinite(t)
    first = torch.where(ahead, t, inf).amin(-1)
    stride0 = torch.where(fpp0 > 0, -fp0 / fpp0, inf)
    ahead &= ~(stride0 < first)[:, None]
    n_ahead = ahead.sum(-1)
    size = int(n_ahead.max())
    if not size:  # what the rest gives then
        last = torch.where(torch.isfinite(stride0), stride0, 0.0)[:, None]
        return torch.where(d != 0, x + last * d, x), last * p0
    t_sorted, order = torch.sort(torch.where(ahead, t, inf), dim=-1, stable=True)
    t_sorted, order = t_sorted[:, :size], order[:, :size]
    # The state of each problem after the breakpoints it has passed, with c = W^T (xc - x).
    p, c, fp, fpp = p0.clone(), torch.zeros_like(p0), fp0.clone(), fpp0.clone()
    t_old, passed = torch.zeros_like(fp0), torch.zeros_like(n_ahead)
    live = torch.arange(len(x))  # the problems that have not found their piece yet
    start, end = 0, min(_FIRST_BLOCK, size)
    while len(live):
        index, rows = order[live, start:end], torch.arange(len(live))
        valid = torch.arange(start, end) < n_ahead[live, None]
        times = torch.cat([t_old[live, None], t_sorted[live, start:end]], 1)
        dt = torch.where(valid, torch.diff(times, dim=-1), 0.0)
        g_b = torch.where(valid, g[live[:, None], index], 0.0)
        z_b = torch.where(valid, bound[live[:, None], index] - x[live[:, None], index], 0.0)
        w_b, theta_b = W[live[:, None], index], theta[live, None]
        wm_b = _matmul(w_b, M[live], rows=x.shape[1])
        # Entry j is the state after j breakpoints of the block.
        ps = torch.cat([p[live, None], g_b[..., None] * w_b], 1).cumsum(1)
        cs = torch.cat([c[live, None], dt[..., None] * ps[:, :-1]], 1).cumsum(1)
        bend = -theta_b * g_b * g_b - 2 * g_b * dot(wm_b, ps[:, :-1]) - g_b * g_b * dot(wm_b, w_b)
        fpps = torch.cat([fpp[live, None], bend], 1).cumsum(1)
        rise = dt * fpps[:, :-1] + g_b * g_b + theta_b * g_b * z_b - g_b * dot(wm_b, cs[:, 1:])
        fps = torch.cat([fp[live, None], rise], 1).cumsum(1)
        # The minimiser of each piece, from its start; the search stops in the first piece that holds its own.
        stops = valid & (torch.where(fpps > 0, -fps / fpps, inf)[:, :-1] < dt)
        # The breakpoints passed: those before the first stop, all of the block without one.
        now = (valid & (stops.cumsum(-1) == 0)).sum(-1)
        p[live], c[live], fp[live], fpp[live] = ps[rows, now], cs[rows, now], fps[rows, now], fpps[rows, now]
        t_old[live], passed[live] = times[rows, now], passed[live] + now
        live = live[~stops.any(-1) & (n_ahead[live] > end)]
        start, end = end, min(end + 2 * (end - start), size)
    last = torch.where(fpp > 0, -fp / fpp, inf)
    last = torch.where(torch.isfinite(last), last.clamp(min=0.0), 0.0)
    hit = torch.zeros_like(ahead).scatter(-1, order, torch.arange(size) < passed[:, None])
    xc = torch.where(hit, bound, torch.where(d != 0, x + (t_old + last)[:, None] * d, x))
    return xc, c + last[:, None] * p


def _subspace_minimisation(
    x: torch.Tensor,
    g: torch.Tensor,
    xc: torch.Tensor,
    c: torch.Tensor,
    theta: torch.Tensor,
    W: torch.Tensor,
    M: torch.Tensor,
    lb: torch.Tensor,
    ub: torch.Tensor,
) -> torch.Tensor:
    """Truncated Newton step of the model over the variables free at ``xc`` (direct primal method)."""
    free = (xc > lb) & (xc < ub)
    theta = theta[:, None]
    r = torch.where(free, g + theta * (xc - x) - _product(W, _product(M, c)), 0.0)
    wf = W * free[..., None]  # the rows of the other variables are 0: they add nothing to the products
    v = _product(M, _product(wf.mT, r))
    N = torch.eye(W.shape[-1], dtype=x.dtype) - _matmul(M, _matmul(wf.mT, wf)) / theta[..., None]
    v = torch.linalg.solve(N, v[..., None])[..., 0]
    dhat = -r / theta - _product(wf, v) / theta**2
    room = torch.where(dhat > 0, ub - xc, lb - xc)
    alpha = torch.where(free & (dhat != 0), room / dhat, math.inf).amin(-1).clamp(min=0.0, max=1.0)
    return torch.where(free, xc + alpha[:, None] * dhat, xc)


def bounded_directions(
    x: torch.Tensor, g: torch.Tensor, lb: torch.Tensor, ub: torch.Tensor, S: torch.Tensor, Y: torch.Tensor
) -> torch.Tensor:
    """The L-BFGS-B directions ``xbar - x`` of ``b`` problems that store ``k`` curvature pairs each, shaped ``(b, n)``.

    ``xbar`` is the subspace minimiser reached from the generalised Cauchy point; ``x + t d`` is feasible for
    ``0 <= t <= 1``. Without memory (``k = 0``) the model is ``theta I`` with ``theta = 1``, so the direction is
    the projected steepest-descent step to the Cauchy point.

    ``xbar`` is projected onto the box: the step that truncates the subspace minimiser at a bound can round to an ulp
    beyond it. For a coordinate of ``x`` already on that bound, the direction would point out of the box (by 1e-17),
    and the largest feasible step along it would be 0.

    Args:
        x (Tensor): the points, shape ``(b, n)``, on the CPU in float64 as everything here.
        g (Tensor): their gradients, shape ``(b, n)``.
        lb (Tensor): the lower bounds, shape ``(b, n)``.
        ub (Tensor): the upper bounds, shape ``(b, n)``.
        S (Tensor): the stored steps, shape ``(b, k, n)``, the newest last.
        Y (Tensor): the stored gradient changes, shape ``(b, k, n)``.
    """
    theta, W, M = _compact(S, Y)
    xc, c = _cauchy_point(x, g, lb, ub, theta, W, M)
    xbar = _subspace_minimisation(x, g, xc, c, theta, W, M, lb, ub)
    return torch.minimum(torch.maximum(xbar, lb), ub) - x


def bounded_direction(
    x: torch.Tensor,
    g: torch.Tensor,
    lb: torch.Tensor,
    ub: torch.Tensor,
    S: list[torch.Tensor],
    Y: list[torch.Tensor],
) -> torch.Tensor:
    """:func:`bounded_directions` of one problem: flat ``(n,)`` tensors, and lists of its steps and gradient changes."""
    pairs = (torch.stack(v)[None] if v else x.new_zeros(1, 0, x.numel()) for v in (S, Y))
    return bounded_directions(x[None], g[None], lb[None], ub[None], *pairs)[0]
