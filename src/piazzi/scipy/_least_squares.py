"""PyTorch front end for ``scipy.optimize.least_squares``."""

from __future__ import annotations

import inspect
from collections.abc import Callable
from typing import Any

import numpy as np
import scipy.optimize
import torch

from .._charts import FixedAnchor
from .._logging import logged_backend
from .._losses import Loss, check_loss, rho_and_derivatives, robust_cost
from .._manifolds import Euclidean, Manifold, XScale
from .._progress import with_progress
from .._results import OptimizeResult
from .._tensors import check_x0, detach_tree, quiet_jvp_warnings, split_aux
from ._convert import bounds_limits, bounds_to_scipy, iteration_callback, n2t, t2n, to_scipy_array

__all__ = ["least_squares"]

UNBOUNDED = (-np.inf, np.inf)


def _bind(f, args, kwargs):
    """``f`` with SciPy-style extra arguments appended: ``f(*a, *args, **kwargs)``."""

    def bound(*a):
        return f(*a, *args, **kwargs)

    return bound


@logged_backend("scipy", iterations=lambda: "callback" in inspect.signature(scipy.optimize.least_squares).parameters)
def least_squares(
    fun: Callable,
    x0: torch.Tensor,
    *,
    jac: str | Callable = "autodiff",
    loss: Loss = "linear",
    f_scale: float = 1.0,
    bounds=UNBOUNDED,
    manifold: Manifold | None = None,
    x_scale: XScale | str | None = None,
    has_aux: bool = False,
    callback: Callable | None = None,
    verbose: bool | int = False,
    **kwargs,
) -> OptimizeResult:
    """Run :func:`scipy.optimize.least_squares` on a residual function written in PyTorch.

    ``fun`` runs in the dtype and on the device of ``x0``; SciPy itself works in float64 on
    the CPU, and the wrapper converts at each call. Unlike SciPy, the default Jacobian comes
    from forward-mode autodiff, as in :func:`piazzi.least_squares`, so the two run on the
    same derivatives.

    The result is SciPy's, which accepts only steps that lower the cost, so ``x`` is the best point
    evaluated.

    ``x_scale`` is SciPy's own, passed on unchanged, with or without a manifold.

    SciPy has no manifolds, and runs its own loop, so with ``manifold`` it optimises the tangent
    coordinates ``delta`` of a chart fixed at ``x0``, ``x = manifold.plus(x0, delta)``, for the whole
    run (piazzi's own solvers re-centre the chart at every step). Away from ``x0`` the chart distorts
    directions, which SciPy's model does not know about (see the manifolds guide).
    ``x_scale`` then scales the tangent coordinates, as for the native solvers, and ``xtol``, which
    SciPy measures relative to the size of its variables, is relative to ``delta``, the distance from
    ``x0``, so it is stricter near the start. The residual function, callback and ``result.x`` see
    points; ``raw.x`` and the other raw SciPy fields stay in tangent coordinates. Finite bounds,
    ``jac_sparsity`` and a callable ``jac`` (which would give the Jacobian with respect to the point,
    not ``delta``) are not supported with a manifold, which needs at least one degree of freedom.

    Args:
        fun (Callable): ``fun(x) -> r``, or ``(r, aux)`` with ``has_aux=True``, where ``x``
            has the shape of ``x0`` and ``r`` is a tensor of residuals of any shape.
        x0 (Tensor): starting point, of any shape.

    Keyword Args:
        jac (str or Callable, optional): ``"autodiff"`` for :func:`torch.func.jacfwd`; a
            callable ``jac(x) -> J`` returning a tensor of shape ``(m, n)``; or one of
            SciPy's finite-difference schemes, ``"2-point"`` or ``"3-point"`` (not
            ``"cs"``). Finite differences need a float64 ``x0``: in float32 their steps are
            lost to rounding. Default: ``"autodiff"``
        loss (str or Callable, optional): a SciPy loss name, or a callable ``rho(z)``
            written in PyTorch as for :func:`piazzi.least_squares`; the wrapper gives SciPy
            its derivatives from autograd. Default: ``"linear"``
        f_scale (float, optional): soft margin between inlier and outlier residuals, in the
            units of ``r``. Default: ``1.0``
        bounds (tuple or scipy.optimize.Bounds, optional): as in SciPy, a ``(lb, ub)`` pair
            or a :class:`scipy.optimize.Bounds`. Tensors and arrays in it are converted and
            flattened to match the flat ``x0``; 0-dim ones are scalars.
            Default: ``(-inf, inf)``
        manifold (Manifold, optional): keeps ``x`` on a manifold, through a chart fixed at ``x0``
            (see above). Default: ``None``
        x_scale (float or Tensor or str, optional): SciPy's ``x_scale``, passed on unchanged: a
            positive float, a tensor of shape ``(n,)`` (with ``n`` the size of ``x0``, or the number of
            tangent coordinates with a manifold), or ``"jac"`` for SciPy's scaling by the Jacobian's
            columns. SciPy works in ``x / x_scale``, as the native solvers do. Default: ``None``
            (SciPy's default: 1, or ``"jac"`` for ``method="lm"`` from SciPy 1.16)
        has_aux (bool, optional): whether ``fun`` also returns an auxiliary output (any tree
            of tensors), as for :func:`piazzi.least_squares` (the coefficients of
            :func:`piazzi.varpro_residual`, say). It comes from the last evaluation at SciPy's
            final ``x``; if SciPy did not evaluate there last, the wrapper evaluates ``fun``
            once more, which counts in ``n_fun``. Default: ``False``
        callback (Callable, optional): called after every iteration with an
            :class:`piazzi.IterationInfo`, as for the native solvers (``fun`` is the cost;
            ``aux`` is the auxiliary output when SciPy's last evaluation was at the iterate, else
            ``None``); returning ``True`` stops the run. Needs SciPy 1.16 or
            later. Default: ``None``
        verbose (bool or int, optional): print a table of the run's progress with
            :func:`piazzi.print_progress` before calling ``callback``: ``True`` prints every
            iteration and an integer ``k`` every ``k``-th one. It takes the place of SciPy's
            own ``verbose``, and like ``callback`` needs SciPy 1.16 or later. Default: ``False``
        **kwargs: other keyword arguments of :func:`scipy.optimize.least_squares`
            (``method``, ``ftol``, ``xtol``, ``gtol``, ``max_nfev``, ...). Unlike the native
            solvers' ``ftol``, ``xtol`` and ``gtol``, which are off by default, SciPy's are on at ``1e-8``.
            A tensor given as ``diff_step`` is converted like ``bounds``.
            As in SciPy, ``args=(...)`` and ``kwargs={...}`` hold extra positional and
            keyword arguments for ``fun`` and a callable ``jac`` (not options for SciPy);
            both are empty by default.

    Returns:
        OptimizeResult: ``x`` with the shape, dtype and device of ``x0``, ``fun`` the
        cost, and ``aux`` the auxiliary output at ``x`` with ``has_aux``. SciPy does not
        report iterations, so ``n_iter`` is its Jacobian evaluation count (``njev``), or
        ``nfev`` when ``njev`` is not reported. The counts are calls the
        wrapper made: ``n_fun`` residual evaluations (including those of finite
        differences, which SciPy's ``nfev`` leaves out for ``"trf"`` and ``"dogbox"``) and
        ``n_system`` Jacobian evaluations (``jac="autodiff"`` or a callable).
        ``converged`` is SciPy's ``success``, and ``raw`` is SciPy's own result.

    See Also:
        - :func:`piazzi.least_squares`: the native solver with the same calling convention.

    Example::

        >>> t = torch.linspace(0, 4, 40, dtype=torch.float64)
        >>> y = 2.5 * torch.exp(-1.3 * t)
        >>> x0 = torch.tensor([1.0, 0.5], dtype=torch.float64)
        >>> res = piazzi.scipy.least_squares(lambda p: p[0] * torch.exp(-p[1] * t) - y, x0)
        >>> res.x
        tensor([2.5000, 1.3000], dtype=torch.float64)
    """
    check_loss(loss, f_scale, curvature=None)
    callback = with_progress(callback, verbose)
    if type(manifold) is Euclidean:  # plain vectors: no chart, so SciPy's xtol and bounds keep their meaning
        manifold = None
    chart = None
    if manifold is None:
        like, shape = check_x0(x0)
    else:
        if bounds_limits(bounds, x0.numel(), pairs=False) is not None:
            raise ValueError("finite bounds are not supported with manifold=")
        if callable(jac):
            raise ValueError("use autodiff or finite differences with manifold=")
        if kwargs.get("jac_sparsity") is not None:
            raise ValueError("jac_sparsity is not supported with manifold=")
        chart = FixedAnchor(x0, manifold)
        like, shape = chart.x0, chart.x0.shape
        fun = chart.wrap_fun(fun)
        callback = chart.wrap_callback(callback)
        bounds = UNBOUNDED
    if jac == "cs":
        raise ValueError("jac='cs' (complex step) is not supported: use 'autodiff' or a finite-difference scheme")
    # SciPy's extra arguments are bound to the PyTorch functions, which the adapters call with x only.
    args, fun_kwargs = tuple(kwargs.pop("args", ())), dict(kwargs.pop("kwargs", None) or {})
    if args or fun_kwargs:
        fun = _bind(fun, args, fun_kwargs)
        if callable(jac):
            jac = _bind(jac, args, fun_kwargs)

    counts = {"fg": 0, "f": 0, "sys": 0}
    last: dict[str, Any] = {}  # the most recent residual evaluation, for aux and the callback

    def residual_tensor(out) -> tuple[torch.Tensor, Any]:
        """``(r, aux)`` from ``fun``'s output, with a clear error for a forgotten ``has_aux``."""
        r, aux = split_aux(tuple(out) if isinstance(out, list) else out, has_aux)
        if not isinstance(r, torch.Tensor):
            raise TypeError(
                f"the residual function returned a {type(r).__name__}, not a tensor; if it returns "
                "(residuals, aux), as piazzi.varpro_residual does, pass has_aux=True"
            )
        return r, aux

    def residuals(xn):
        counts["f"] += 1
        with torch.no_grad():
            r, aux = residual_tensor(fun(n2t(xn, like).reshape(shape)))
        r = r.reshape(-1)
        last.update(x=np.array(xn), fun=robust_cost(r, loss, f_scale), aux=detach_tree(aux))
        last.setdefault("start", last["fun"])
        return t2n(r)

    # What SciPy gets for jac and loss: a callable, or a name it understands.
    jacobian: Any = jac
    scipy_loss: Any = loss
    if jac == "autodiff":

        def autodiff_jacobian(xn):
            counts["sys"] += 1
            with quiet_jvp_warnings():
                J = torch.func.jacfwd(lambda xf: residual_tensor(fun(xf.reshape(shape)))[0].reshape(-1))(n2t(xn, like))
            return t2n(J)

        jacobian = autodiff_jacobian
    elif callable(jac):
        user_jac = jac

        def callable_jacobian(xn):
            counts["sys"] += 1
            with torch.no_grad():
                J = user_jac(n2t(xn, like).reshape(shape))
            return t2n(J.reshape(-1, like.numel()))

        jacobian = callable_jacobian

    if callable(loss):
        user_loss = loss

        def torch_loss(z):
            # Evaluated in the dtype and on the device of x0, as with piazzi.least_squares.
            return np.stack([t2n(v) for v in rho_and_derivatives(n2t(z, like), user_loss)])

        scipy_loss = torch_loss

    if x_scale is not None:  # SciPy's own default otherwise
        kwargs["x_scale"] = to_scipy_array(x_scale)
    if "diff_step" in kwargs:
        kwargs["diff_step"] = to_scipy_array(kwargs["diff_step"])
    if callback is not None:
        if "callback" not in inspect.signature(scipy.optimize.least_squares).parameters:
            raise TypeError("callback needs SciPy 1.16 or later for least_squares")
        kwargs["callback"] = iteration_callback(callback, like, shape, last, counts, lambda r: r.cost)

    res = scipy.optimize.least_squares(
        residuals,
        t2n(like),
        jac=jacobian,
        loss=scipy_loss,
        f_scale=f_scale,
        bounds=bounds_to_scipy(tuple(bounds) if isinstance(bounds, list) else bounds),
        **kwargs,
    )
    aux = None
    if has_aux:
        # SciPy's final x is usually the last point evaluated; otherwise evaluate it once more.
        if "x" not in last or not np.array_equal(last["x"], res.x):
            residuals(res.x)
        aux = last["aux"]
    result = OptimizeResult(
        x=n2t(res.x, like).reshape(shape),
        fun=n2t(res.cost, like),
        aux=aux,
        n_iter=res.njev if res.njev is not None else res.nfev,
        n_fun=counts["f"],
        n_system=counts["sys"],
        converged=bool(res.success),
        message=res.message,
        raw=res,
    )
    return result if chart is None else chart.result(result)
