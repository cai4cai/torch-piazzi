"""Residuals with the linear parameters eliminated: variable projection and correlation.

Both are differentiable tensor functions, called inside the user's residual function, so the
solver, the manifolds and the evaluation counts stay unchanged. Their Jacobians come from
autodiff through the projection.
"""

from __future__ import annotations

import torch

from ._arguments import check_choice

__all__ = ["correlation_residual", "varpro_residual"]


def _check_weights(weights: torch.Tensor, like: torch.Tensor) -> torch.Tensor:
    """``weights`` in the dtype of ``like`` (an integer or boolean mask included), checked to be non-negative.

    The check needs a concrete value, which a weight that depends on the parameters lacks inside
    :func:`torch.func.jacfwd` (it is batched over the tangent directions); there it is skipped.
    """
    weights = weights.to(like.dtype)
    try:
        negative = bool((weights < 0).any())
    except RuntimeError:  # data-dependent control flow on a batched tensor, under torch.func transforms
        negative = False
    if negative:
        raise ValueError("weights must be non-negative")
    return weights


def _sqrt_weights(weights: torch.Tensor) -> torch.Tensor:
    """``sqrt(weights)``, with a zero derivative where a weight is zero.

    The derivative of ``sqrt`` is infinite at zero, so a weight that depends on the parameters
    and vanishes (a mask outside an overlap region) would give a NaN Jacobian. A vanishing
    weight removes its residual whatever its derivative, so the derivative is taken as zero.
    """
    positive = weights > 0
    return torch.where(positive, torch.where(positive, weights, 1).sqrt(), 0)


def _rank_deficient(R: torch.Tensor, n_rows: int) -> torch.Tensor:
    """Whether the triangular factor ``R`` of shape ``(..., k, k)`` is singular to working precision.

    Returns a boolean tensor of shape ``(..., 1)``. Without pivoting, QR of a rank-deficient
    matrix still returns an orthonormal ``Q``, whose extra columns span arbitrary directions, so
    the projected residual would be finite but wrong. The test is
    ``min |R_ii| <= eps * N * max |R_ii|``, as for the numerical rank in LAPACK's ``gelsy``.
    """
    d = torch.diagonal(R.detach(), dim1=-2, dim2=-1).abs()
    tol = torch.finfo(R.dtype).eps * n_rows * d.amax(-1, keepdim=True)
    return d.amin(-1, keepdim=True) <= tol


def varpro_residual(
    Phi: torch.Tensor,
    y: torch.Tensor,
    *,
    weights: torch.Tensor | None = None,
    jacobian: str = "full",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Residuals of a linear fit of ``y`` on the columns of ``Phi``, with the coefficients eliminated.

    For a separable model ``y ≈ Phi(theta) @ c``, whose ``k`` coefficients ``c`` enter
    linearly, this returns the residual of the best ``c`` for the given ``Phi``,
    ``r = W^(1/2) (y - Phi c)`` with ``c = argmin ||W^(1/2) (y - Phi c)||^2``, and ``c``
    itself. That is, ``r = P^⊥ W^(1/2) y``, the projection of ``y`` off the columns of
    ``W^(1/2) Phi``. Minimising ``0.5 * ||r||^2`` over ``theta`` alone is the variable
    projection (VarPro) method of Golub and Pereyra: the same minimiser as the joint fit over
    ``(theta, c)``, with fewer parameters and no starting guess for ``c``. Return
    ``(r, c)`` from the residual function and pass ``has_aux=True`` to
    :func:`piazzi.least_squares`, and ``result.aux`` holds the coefficients at the solution.

    The projection uses a QR factorisation of ``W^(1/2) Phi``, which needs full column rank
    (at least ``k`` rows with a positive weight, and independent columns). Where it is
    rank-deficient to working precision (``min |R_ii| <= eps * N * max |R_ii|`` for the
    triangular factor ``R``), the coefficients are not determined and ``r`` and ``c`` are NaN, so
    a solver rejects such a trial point (and stops if it is the starting point). Leading
    dimensions are batch dimensions, each with its own coefficients: ``Phi`` of shape
    ``(B, N, k)`` and ``y`` of shape ``(B, N)`` fit ``B`` independent blocks.

    The Jacobian of ``r`` with respect to ``theta`` comes from autodiff, in forward or reverse
    mode, through ``Phi`` (and ``y`` or ``weights`` if they depend on ``theta`` too):

    - ``jacobian="full"`` differentiates through the QR factorisation. The result is the
      exact Jacobian of Golub and Pereyra.
    - ``jacobian="kaufman"`` gives Kaufman's approximation ``-P^⊥ (dPhi) c``, which drops the
      term that vanishes when the fit is exact. It needs no derivative of the factorisation,
      and usually converges in as many iterations as ``"full"``; it can be slower when the
      residual at the solution is large. The values of ``r`` and ``c`` are the same for both.

    The two give the same gradient of ``0.5 * ||r||^2``, ``-(dPhi c)^T W^(1/2) r``, which is
    exact: the reduced cost is minimal in ``c``, so its derivative is that at fixed ``c``. They
    differ only in the curvature ``J^T J``. So the reduced cost ``0.5 * ||r||^2`` can also be
    minimised by :func:`piazzi.minimize` (L-BFGS), where the choice of ``jacobian`` has no effect.

    Parameters of ``theta`` that only rescale columns of ``Phi``, or mix them, change neither
    the span of the columns nor ``r``: they are null directions of the Jacobian and belong in
    ``c``, not in ``theta``. Levenberg-Marquardt copes with them, but the solution along them
    is arbitrary.

    Args:
        Phi (Tensor): the basis, of shape ``(..., N, k)`` with ``N >= k``, usually a
            function of ``theta``.
        y (Tensor): the data, of shape ``(..., N)``.

    Keyword Args:
        weights (Tensor, optional): non-negative weights of the squared residuals, of shape
            ``(..., N)`` or broadcastable to it, cast to the dtype of ``Phi`` (an integer or
            boolean mask works). Where a weight is zero, its residual is zero and so is its
            derivative, so a mask may depend on ``theta``. A negative weight raises a
            :class:`ValueError`, except inside :func:`torch.func.jacfwd` when the weights depend on
            ``theta``. ``None`` weighs every residual by 1. Default: ``None``
        jacobian (str, optional): ``"full"`` (Golub-Pereyra) or ``"kaufman"``.
            Default: ``"full"``

    Returns:
        tuple of Tensor: ``(r, c)``, the weighted residuals of shape ``(..., N)`` and the
        coefficients of shape ``(..., k)``.

    See Also:
        - :func:`piazzi.correlation_residual`: the special case of an unknown gain and offset,
          when both signals depend on ``theta``.
        - :func:`piazzi.least_squares`: the solver to minimise ``0.5 * ||r||^2``.

    Example::

        >>> t = torch.linspace(0, 4, 40, dtype=torch.float64)
        >>> y = 2.0 * torch.exp(-0.5 * t) + 1.0 * torch.exp(-3.0 * t) + 0.3
        >>> def residuals(rates):  # amplitudes and offset are eliminated
        ...     Phi = torch.stack([torch.exp(-rates[0] * t), torch.exp(-rates[1] * t), torch.ones_like(t)], -1)
        ...     return piazzi.varpro_residual(Phi, y)
        >>> res = piazzi.least_squares(residuals, torch.tensor([0.3, 1.5], dtype=torch.float64), has_aux=True)
        >>> print(res.x.round(decimals=4), res.aux.round(decimals=4))
        tensor([0.5000, 3.0000], dtype=torch.float64) tensor([2.0000, 1.0000, 0.3000], dtype=torch.float64)
    """
    check_choice("jacobian", jacobian, ("full", "kaufman"))
    if Phi.dim() < 2 or Phi.shape[-2] != y.shape[-1]:
        raise ValueError(f"Phi must have shape (..., N, k) and y (..., N), got {tuple(Phi.shape)} and {tuple(y.shape)}")
    if Phi.shape[-2] < Phi.shape[-1]:
        raise ValueError(f"Phi needs at least as many rows as columns, got shape {tuple(Phi.shape)}")
    if weights is None:
        A, b = Phi, y
    else:
        sw = _sqrt_weights(_check_weights(weights, Phi))
        A, b = sw.unsqueeze(-1) * Phi, sw * y
    nan = float("nan")
    if jacobian == "full":
        Q, R = torch.linalg.qr(A)
        Qtb = (Q.mT @ b.unsqueeze(-1)).squeeze(-1)
        c = torch.linalg.solve_triangular(R, Qtb.unsqueeze(-1), upper=True).squeeze(-1)
        r = b - (Q @ Qtb.unsqueeze(-1)).squeeze(-1)
        bad = _rank_deficient(R, A.shape[-2])
        return torch.where(bad, nan, r), torch.where(bad, nan, c)
    # Kaufman: with Q and c held constant, r0 = b - A c has derivative db - dA c, and projecting
    # it off the columns of A leaves its value unchanged (b - A c is already orthogonal to them)
    # and gives the derivative P^⊥ (db - dA c).
    Q, R = torch.linalg.qr(A.detach())
    c = torch.linalg.solve_triangular(R, Q.mT @ b.detach().unsqueeze(-1), upper=True)
    r0 = b - (A @ c).squeeze(-1)
    r = r0 - (Q @ (Q.mT @ r0.unsqueeze(-1))).squeeze(-1)
    bad = _rank_deficient(R, A.shape[-2])
    return torch.where(bad, nan, r), torch.where(bad, nan, c.squeeze(-1))


def correlation_residual(
    f: torch.Tensor,
    g: torch.Tensor,
    *,
    weights: torch.Tensor | None = None,
    absolute: bool = True,
) -> torch.Tensor:
    """Residuals whose squared norm decreases with the Pearson correlation ``rho`` of ``f`` and ``g``.

    With the weighted means ``mean(f) = sum(w f) / sum(w)``, the centred and normalised
    signals are ``u = W^(1/2) (f - mean(f)) / ||W^(1/2) (f - mean(f))||`` and ``v`` likewise
    from ``g``, so that ``rho = u^T v`` is the weighted correlation coefficient. Minimising
    ``0.5 * ||r||^2`` with :func:`piazzi.least_squares` maximises:

    - ``|rho|``, with the default ``absolute=True``: ``r = v - rho u``, the part of ``v``
      orthogonal to ``u``, whose cost is ``0.5 * ||r||^2 = 0.5 * (1 - rho^2)``. It is smooth
      everywhere, including at ``rho = 0``, and aligns signals whose contrast is inverted.
    - ``rho``, with ``absolute=False``: ``r = u - v``, whose cost is ``0.5 * ||r||^2 = 1 - rho``.

    The cost does not change when ``f`` or ``g`` is replaced by ``a f + b`` with ``a > 0`` (any
    ``a != 0`` with ``absolute=True``). This fits ``g ≈ a f + b`` with an unknown gain and
    offset, without making them parameters. Recover them afterwards with
    :func:`piazzi.varpro_residual`, or as
    ``a = rho * ||W^(1/2) (g - mean(g))|| / ||W^(1/2) (f - mean(f))||`` and
    ``b = mean(g) - a mean(f)``.

    Either signal, or both, may depend on the parameters, for example a moving signal warped by
    ``theta`` and a fixed one, and the Jacobian comes from autodiff. The reduction is over the
    last dimension: flatten images to ``(N,)``, or pass ``(B, N)`` for ``B`` blocks, each with
    its own gain and offset. A signal that is constant where the weights are positive has no
    correlation and gives non-finite residuals.

    With ``g`` fixed, ``absolute=True`` is the variable projection
    ``varpro_residual(stack([f, ones], -1), g)`` divided by the constant
    ``||W^(1/2) (g - mean(g))||``, so the two take the same steps. Far from a minimiser,
    Gauss-Newton models the cost ``1 - rho`` of ``absolute=False`` less well than
    ``0.5 * (1 - rho^2)``, and can take more iterations. Use ``absolute=False`` when the sign of
    the correlation matters (a negatively correlated alignment is wrong, not inverted), and the
    default otherwise.

    Parameters of ``theta`` that only rescale or offset ``f`` or ``g`` leave ``r`` unchanged:
    they are null directions of the Jacobian and should not be in ``theta``.
    Levenberg-Marquardt copes with them, but the solution along them is arbitrary.

    Args:
        f (Tensor): the first signal, of shape ``(..., N)``.
        g (Tensor): the second signal, of the same shape.

    Keyword Args:
        weights (Tensor, optional): non-negative weights, of shape ``(..., N)`` or
            broadcastable to it (one weight per block, of shape ``(B, 1)``, weighs every entry
            of the block alike), as in :func:`piazzi.varpro_residual`; a mask may depend on
            ``theta``. ``None`` weighs every entry by 1. Default: ``None``
        absolute (bool, optional): maximise ``|rho|`` (``True``) or ``rho`` (``False``).
            Default: ``True``

    Returns:
        Tensor: the residuals ``r`` of shape ``(..., N)``.

    See Also:
        - :func:`piazzi.varpro_residual`: eliminate any number of linear coefficients.
        - :func:`piazzi.least_squares`: the solver to minimise ``0.5 * ||r||^2``.

    Example::

        >>> t = torch.linspace(-3, 3, 200, dtype=torch.float64)
        >>> fixed = 5.0 - 2.0 * torch.exp(-((t - 0.4) ** 2))  # an inverted, offset bump
        >>> def residuals(p):  # p = (shift, width), gain and offset unknown
        ...     return piazzi.correlation_residual(torch.exp(-(((t - p[0]) / p[1]) ** 2)), fixed)
        >>> res = piazzi.least_squares(residuals, torch.tensor([0.0, 1.5], dtype=torch.float64))
        >>> print(res.x.round(decimals=4))
        tensor([0.4000, 1.0000], dtype=torch.float64)
    """
    if f.shape[-1:] != g.shape[-1:]:
        raise ValueError(f"f and g must have the same last dimension, got {tuple(f.shape)} and {tuple(g.shape)}")
    f, g = torch.broadcast_tensors(f, g)
    if weights is None:
        u = f - f.mean(-1, keepdim=True)
        v = g - g.mean(-1, keepdim=True)
    else:
        # Broadcast first: the weighted means sum the weights over all N entries.
        f, g, w = torch.broadcast_tensors(f, g, _check_weights(weights, f))
        sw = _sqrt_weights(w)
        total = w.sum(-1, keepdim=True)
        u = sw * (f - (w * f).sum(-1, keepdim=True) / total)
        v = sw * (g - (w * g).sum(-1, keepdim=True) / total)
    u = u / torch.linalg.vector_norm(u, dim=-1, keepdim=True)
    v = v / torch.linalg.vector_norm(v, dim=-1, keepdim=True)
    if absolute:
        return v - (u * v).sum(-1, keepdim=True) * u
    return u - v
