"""Slice-to-volume registration with piazzi's batched Levenberg-Marquardt on NiftyMIC's objective.

The objective is the one NiftyMIC's ITK registration maximises, the correlation of the slice with the volume
(linear interpolation, no PSF) over the slice's pixels that pass its mask and, once moved, the volume's mask and
buffer, written as least squares: ``r = f_hat - m_hat`` with ``f_hat`` and ``m_hat`` the centred values over those
pixels divided by their norms, so that ``||r||^2 = 2 - 2 corr``. Where the correlation is positive, as at any
registration worth the name, ``-corr^2`` (ITK's metric) and ``1 - corr`` have the same minimisers. Where
no pixel is left, or the versor's norm exceeds 1, the residuals are NaN, which the solvers reject (ITK's metric is
at its worst there). The parameters,
the transform about the slice's centre and the start (identity) are ITK's ``VersorRigid3DTransform``'s. The
Jacobian is the derivative of these residuals, through the linear interpolation of the volume; ITK's metric uses a
smoothed gradient image instead (``derivative="itk"``), which is not the derivative of the objective it evaluates, and
with which Levenberg-Marquardt's model disagrees with the residuals and rejects its steps.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import torch
from torch import Tensor

from ..._common import quiet_jvp_warnings
from ._image import Image, sample_linear, sample_linear_gradient
from ._itk_registration import Moving, RegistrationList, SliceBatch, _transform, euler_matrix, slice_batch
from ._stacks import Stack

if TYPE_CHECKING:
    from ..._batched_least_squares import BatchedOptimizeResult


def _residual_and_jacobian(
    moving: Moving, x: Tensor, points: Tensor, values: Tensor, valid: Tensor, centre: Tensor, derivative: str
):
    q_points, _, _ = _transform(x[None], centre[None], points[None])
    q_points = q_points[0]
    ci = moving.geometry.point_to_continuous_index(q_points)
    in_buffer = ((ci >= -0.5) & (ci < moving.size - 0.5)).all(-1)
    use = valid & moving.mask.inside(q_points) & in_buffer
    safe = torch.where(use[..., None], ci, torch.zeros_like(ci))
    m = sample_linear(moving.image.data, safe)
    w = use.to(torch.float64)
    count = w.sum().clamp(min=1.0)
    fc = (values - (values * w).sum() / count) * w
    mc = (m - (m * w).sum() / count) * w
    fs = fc.norm().clamp(min=1e-300)
    ms = mc.norm().clamp(min=1e-300)
    r = fc / fs - mc / ms

    # d(moved point)/dx by forward differentiation of the transform, then the volume's gradient in world space
    def moved(xx: Tensor) -> Tensor:
        return _transform(xx[None], centre[None], points[None])[0][0]

    with quiet_jvp_warnings():
        dpoint = torch.func.jacfwd(moved)(x)  # (P, 3, 6)
    if derivative == "itk":  # ITK's gradient image (recursive Gaussian), as NiftyMIC's metric uses
        grad = torch.stack([sample_linear(moving.gradient[..., d], safe) for d in range(3)], -1)
    else:  # the derivative of the linear interpolation itself, so that J is the Jacobian of r
        by_index = sample_linear_gradient(moving.image.data, safe)
        grad = by_index @ moving.geometry.physical_to_index  # dm/dq = dm/dc dc/dq
    dm = torch.einsum("pd,pdr->pr", grad, dpoint) * w[:, None]
    dmc = (dm - (dm.sum(0) / count)[None]) * w[:, None]
    mhat = mc / ms
    dmhat = dmc / ms - mhat[:, None] * (mhat @ dmc)[None] / ms
    # No pixel left (no overlap, or a versor of norm above 1, where the transform is not a rotation and the points
    # are NaN) gives r = 0, the best possible value: ITK's metric gives its worst there (NumericTraits::max(), with
    # a warning); here the residuals are NaN, so that the solvers reject the point rather than stop at it
    bad = (w.sum() == 0) | ~torch.isfinite(q_points).all()
    nan = torch.tensor(float("nan"), dtype=r.dtype, device=r.device)
    return torch.where(bad, nan, r), torch.where(bad, nan, -dmhat)


def register_piazzi(
    stacks: Sequence[Stack],
    volume: Image,
    volume_mask: Tensor,
    *,
    method: str = "batched",
    max_iter: int = 100,
    **kwargs,
) -> RegistrationList[BatchedOptimizeResult]:
    """Register every kept slice to ``volume`` with piazzi's least squares and move the slices.

    Args:
        stacks (list of Stack): the stacks; their kept slices are registered and moved.
        volume (Image): the volume.
        volume_mask (Tensor): its mask, of shape ``volume.data.shape``.

    Keyword Args:
        method (str, optional): ``"batched"`` (:func:`piazzi.least_squares_batched`) or ``"scipy"``
            (:func:`piazzi.scipy.least_squares`, slice after slice). Default: ``"batched"``
        max_iter (int, optional): iterations per slice, as ITK's 100 (SciPy's ``max_nfev``). Default: ``100``
        **kwargs: passed to :func:`solve` (``derivative``) and to the solver.

    Returns:
        list: ``(stack, plane, transform)`` per slice, as :func:`register`, and the solver's result as the attribute
        ``result`` of the list.
    """
    import piazzi

    batch, rows = slice_batch(stacks)
    moving = Moving.of(volume, volume_mask)
    if method == "scipy":
        kwargs.setdefault("max_nfev", max_iter)
    else:
        kwargs["max_iter"] = max_iter
    result = solve(batch, moving, method, **kwargs)
    transform = transforms(batch, result.x)
    out: RegistrationList[BatchedOptimizeResult] = RegistrationList(
        (s, k, transform[i]) for i, (s, k) in enumerate(rows)
    )
    out.result = result
    for s, stack in enumerate(stacks):
        picks = [i for i, (si, _) in enumerate(rows) if si == s]
        if picks:
            planes = torch.tensor([rows[i][1] for i in picks], device=stack.image.data.device)
            matrix = euler_matrix(transform[picks, :3, :3])  # simplereg's Euler3DTransform, as for NiftyMIC's
            stack.move_slices(planes, matrix, result.x[picks, 3:], batch.centre[picks])
    del piazzi
    return out


def residual_functions(moving: Moving, derivative: str = "interpolation"):
    """``fun`` and ``jac`` of one slice for :func:`piazzi.least_squares_batched` (``derivative`` as :func:`solve`)."""

    def fun(x: Tensor, points: Tensor, values: Tensor, valid: Tensor, centre: Tensor) -> Tensor:
        return _residual_and_jacobian(moving, x, points, values, valid, centre, derivative)[0]

    def jac(x: Tensor, points: Tensor, values: Tensor, valid: Tensor, centre: Tensor) -> Tensor:
        return _residual_and_jacobian(moving, x, points, values, valid, centre, derivative)[1]

    return fun, jac


def solve(
    batch: SliceBatch, moving: Moving, method: str = "batched", derivative: str = "interpolation", **kwargs
) -> BatchedOptimizeResult:
    """Fit every slice of ``batch`` from the identity.

    With ``method="batched"``, one call of :func:`piazzi.least_squares_batched` (Levenberg-Marquardt, each slice
    with its own damping and stopping rule); with ``method="scipy"``, :func:`piazzi.scipy.least_squares` (SciPy's
    trust-region reflective method) on each slice in turn, its result gathered into a
    :class:`piazzi.BatchedOptimizeResult`. The Jacobian is the derivative of the residuals, through the linear
    interpolation of the volume, with ``derivative="interpolation"``, or uses ITK's gradient image (a recursive
    Gaussian derivative of the volume, which NiftyMIC's metric uses for its own gradient) with ``"itk"``, which is
    not the derivative of the residuals. ``kwargs`` go to the solver.
    """
    import piazzi

    if derivative not in ("interpolation", "itk"):
        raise ValueError(f"derivative must be 'interpolation' or 'itk', got {derivative!r}")
    fun, jac = residual_functions(moving, derivative)
    x0 = torch.zeros(batch.points.shape[0], 6, dtype=torch.float64, device=batch.points.device)
    args = (batch.points, batch.values, batch.valid, batch.centre)
    if method == "batched":
        kwargs.setdefault("solve_device", batch.points.device)
        return piazzi.least_squares_batched(fun, x0, jac=jac, args=args, **kwargs)
    if method != "scipy":
        raise ValueError(f"method must be 'batched' or 'scipy', not {method!r}")
    import piazzi.scipy

    results = []
    for i in range(len(x0)):
        a = tuple(t[i] for t in args)
        if not torch.isfinite(fun(x0[i], *a)).all():  # SciPy refuses it; the slice stays where it is
            results.append(
                piazzi.OptimizeResult(
                    x=x0[i].clone(),
                    fun=torch.tensor(float("nan"), dtype=torch.float64, device=x0.device),
                    aux=None,
                    converged=False,
                    message="no pixel of the slice overlaps the volume at the start",
                    n_iter=0,
                    n_fun=1,
                    n_system=0,
                    n_fun_grad=0,
                )
            )
            continue
        results.append(
            piazzi.scipy.least_squares(
                lambda x, a=a: fun(x, *a), x0[i], jac=lambda x, a=a: jac(x, *a), method="trf", **kwargs
            )
        )

    def counts(name: str) -> Tensor:
        return torch.tensor([getattr(r, name) for r in results], device=x0.device)

    return piazzi.BatchedOptimizeResult(
        torch.stack([r.x for r in results]),
        torch.stack([torch.as_tensor(r.fun, dtype=torch.float64) for r in results]).to(x0.device),
        counts("converged"),
        tuple(r.message for r in results),
        counts("n_iter"),
        counts("n_fun"),
        counts("n_system"),
        counts("n_fun_grad"),
    )


def correlation(batch: SliceBatch, moving: Moving, x: Tensor) -> Tensor:
    """The correlation of each slice of ``batch`` with the volume at the parameters ``x``, of shape ``(B,)``.

    ``1 - ||r||^2 / 2`` with the residuals of :func:`residual_functions`, NaN where no pixel overlaps the volume: one
    measure for the parameters of any optimiser, ITK's (whose reported value is its best, not always at the
    parameters that it returns) as well as piazzi's.
    """
    fun, _ = residual_functions(moving)
    r = torch.vmap(fun)(x.to(batch.points.dtype), batch.points, batch.values, batch.valid, batch.centre)
    return 1 - 0.5 * r.square().sum(-1)


def transforms(batch: SliceBatch, x: Tensor) -> Tensor:
    """The world affines of parameters ``x``, of shape ``(B, 4, 4)``."""
    _, _, r = _transform(x, batch.centre, batch.points[:, :1])
    offset = x[:, 3:] + batch.centre - (r @ batch.centre[..., None])[..., 0]
    t = torch.eye(4, dtype=torch.float64, device=x.device).repeat(len(x), 1, 1)
    t[:, :3, :3] = r
    t[:, :3, 3] = offset
    return t
