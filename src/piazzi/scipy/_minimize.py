"""PyTorch front end for ``scipy.optimize.minimize``."""

from __future__ import annotations

import contextlib
import warnings
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import replace
from typing import Any, NamedTuple, cast

import numpy as np
import scipy.optimize
import torch

from .._charts import FixedAnchor, ScaledVariables
from .._logging import logged_backend
from .._manifolds import Euclidean, Manifold, XScale
from .._results import OptimizeResult
from .._tensors import check_x0, detach_tree, split_aux
from ._convert import bounds_limits, bounds_to_scipy, iteration_callback, n2t, t2n
from ._least_squares import _bind

__all__ = ["minimize"]

# What hess and hessp default to when the user gives neither: Hessian-vector products for the methods that
# need only those, the full Hessian for those that need the matrix, and SciPy's own default otherwise.
AUTO_HESSP = {"newton-cg", "trust-ncg", "trust-krylov"}
AUTO_HESS = {"trust-exact", "dogleg"}

# Methods that use no derivatives: SciPy warns if given a gradient, and computing one is waste.
GRADIENT_FREE = {"nelder-mead", "powell", "cobyla", "cobyqa"}
# Auxiliary outputs kept for the derivative-free methods besides the best and the reported point (see _EvaluationMemo).
RECENT_AUX_LIMIT = 8


@contextlib.contextmanager
def quiet_isfortran_warnings():
    """Silence SciPy's own use of ``numpy.isfortran``, which NumPy 2.6 deprecates.

    ``scipy.linalg.norm`` calls it for the 1 and infinity norms of a matrix, which ``trust-exact`` takes of the
    Hessian: an error where warnings are errors. Fixed upstream by https://github.com/scipy/scipy/pull/26590 (merged
    2026-11-02, not in 1.18.1); drop this filter once the minimum SciPy version includes it.
    """
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore", r"numpy\.isfortran is deprecated", DeprecationWarning, r"scipy\.linalg\._misc"
        )
        yield


@logged_backend("scipy")
def minimize(
    fun: Callable,
    x0: torch.Tensor,
    method: str | Callable | None = None,
    *,
    jac: str | Callable | None = "autodiff",
    hess: str | Callable | Any = "auto",
    hessp: str | Callable | None = "auto",
    bounds=None,
    manifold: Manifold | None = None,
    x_scale: XScale | None = None,
    has_aux: bool = False,
    callback: Callable | None = None,
    verbose: bool | int = False,  # its table is printed by logged_backend
    options: dict[str, Any] | None = None,
    **kwargs,
) -> OptimizeResult:
    """Run :func:`scipy.optimize.minimize` on a scalar function written in PyTorch.

    It has the calling convention of :func:`piazzi.minimize` (``fun``, ``x0``, ``method``,
    ``has_aux``, ``callback`` and ``options``), so you can swap backends to compare them;
    ``method`` and the keys of ``options`` are SciPy's. ``fun`` runs in the dtype and on the
    device of ``x0``; SciPy itself works in float64 on the CPU, and the wrapper converts at
    each call. Use a float64 ``x0`` for tight tolerances: SciPy's line searches and finite
    differences struggle with float32 noise.

    The result is SciPy's: ``x`` is the point the method ends at, which is its best point for the
    monotone methods (line-search and trust-region ones; Nelder-Mead returns its best vertex) but not
    guaranteed otherwise. To be sure of the best point evaluated, track it in ``callback``.

    SciPy's minimisers have no ``x_scale`` and no manifolds of their own, so the wrapper changes the
    variables SciPy sees; ``fun``, ``callback`` and ``result.x`` still see ``x``, and ``raw`` holds
    SciPy's own variables:

    - with ``x_scale`` alone, SciPy works in ``y = x / x_scale``, an exact change of variables:
      ``fun`` receives ``x0 + x_scale * (y - y0)``, so ``x0`` itself first. ``bounds`` are converted
      by the same map, and the points ``fun`` receives are clamped to the box, which rounding in the
      map could leave by an ulp; a callable ``jac``, ``hess`` or ``hessp`` (of ``x``) is converted by the chain
      rule, ``x_scale * g``, ``x_scale * H * x_scale`` and ``x_scale * H (x_scale * p)``. SciPy's
      tolerances, its line searches' first steps and the initial simplex of Nelder-Mead are then in
      the units of ``y``. ``constraints`` are not supported;
    - with ``manifold``, SciPy optimises the tangent coordinates ``delta`` of a chart fixed at ``x0``,
      ``x = manifold.plus(x0, delta)`` (scaled by ``x_scale``, as for the native solvers), for the
      whole run: piazzi's own solvers re-centre the chart at every step, SciPy runs its own loop. Away
      from ``x0`` the chart distorts directions (see the manifolds guide), and tolerances relative to
      SciPy's variables are relative to ``delta``, the distance from ``x0``. Nelder-Mead's first
      simplex is ``0.05`` along each tangent coordinate (SciPy's 5 % rule, applied to the
      coordinates' size of 1 rather than to ``delta = 0``), unless ``options`` gives an
      ``initial_simplex``. ``bounds``, ``constraints`` and callable derivatives (which would be
      with respect to ``x``, not ``delta``) are not supported, and the manifold needs at least one
      degree of freedom.

    The derivative-free methods (Nelder-Mead, Powell, COBYLA and COBYQA) call the objective
    under ``torch.no_grad()``, count each call in ``n_fun`` and expect a deterministic
    objective: a point SciPy asks for again gets its saved value without a new call. The
    wrapper keeps the auxiliary outputs of the eight most recent calls, of the lowest value
    and of the point SciPy last reported as its iterate, which ``callback`` receives (with
    the value in the dtype and on the device the objective returned it). Only a final point
    that was never evaluated, or whose auxiliary output was dropped, costs one more call,
    counted in ``n_fun``.

    Second-order information defaults to autograd, as the gradient does. With ``hess`` and
    ``hessp`` both left at ``"auto"``, ``"Newton-CG"``, ``"trust-ncg"`` and ``"trust-krylov"``
    use ``hessp="autodiff"``, ``"trust-exact"`` and ``"dogleg"`` (which need the matrix) use
    ``hess="autodiff"``, and every other method gets ``None``, as in SciPy. If either is given
    (``None`` included), the other ``"auto"`` becomes ``None``, so ``hess=None`` restores
    SciPy's behaviour.

    Autodiff second derivatives differentiate the gradient a second time, so they need an
    objective whose backward pass is itself differentiable. A custom
    :class:`torch.autograd.Function` without a double backward makes the default raise a
    ``RuntimeError``, and a piecewise-linear objective (``relu``, ``abs``) has a Hessian that is
    zero almost everywhere, which stalls the Newton-type methods. For Newton-CG, pass
    ``hess=None`` to approximate Hessian-vector products by finite differences of the gradient
    instead (or ``hess="2-point"`` for the trust-region methods that take a full Hessian).
    Autodiff Hessian-vector products reuse the graph of the gradient evaluation at the same
    ``x`` when ``jac="autodiff"``, keeping it in memory until the next evaluation.

    Args:
        fun (Callable): ``fun(x) -> loss``, or ``(loss, aux)`` with ``has_aux=True``, where
            ``x`` has the shape of ``x0`` and ``loss`` is a scalar tensor.
        x0 (Tensor): starting point, of any shape.
        method (str or Callable, optional): any SciPy method (``"BFGS"``, ``"L-BFGS-B"``,
            ``"Newton-CG"``, ``"trust-exact"``, ...). Default: ``None``, which lets SciPy
            choose.

    Keyword Args:
        jac (str or Callable, optional): ``"autodiff"`` computes the value and gradient
            together with autograd, in one evaluation; a callable ``jac(x) -> grad`` in
            PyTorch; or SciPy's finite differences (``"2-point"``, ``"3-point"``, or
            ``None``; not ``"cs"``). Methods that use no gradient (Nelder-Mead, Powell,
            COBYLA, COBYQA) get none. Default: ``"autodiff"``
        hess (str or Callable, optional): ``"auto"`` to choose by method (see above);
            ``"autodiff"`` for the exact Hessian from autograd; a callable ``hess(x) -> H`` in
            PyTorch returning a tensor of shape ``(n, n)``; or anything SciPy accepts
            (``"2-point"``, or a :class:`scipy.optimize.HessianUpdateStrategy` such as
            :class:`scipy.optimize.BFGS`). ``None`` is SciPy's own behaviour: Newton-CG
            approximates Hessian-vector products by finite differences of the gradient, and the
            trust-region methods raise an error. Only Newton-type and trust-region methods use
            it. Default: ``"auto"``
        hessp (str or Callable, optional): ``"auto"`` as for ``hess``; ``"autodiff"`` for
            Hessian-vector products from autograd (double backward, without forming ``H``); or a
            callable ``hessp(x, p) -> H @ p`` in PyTorch. Default: ``"auto"``
        bounds (scipy.optimize.Bounds or Tensor, optional): as in SciPy; a
            :class:`scipy.optimize.Bounds` holding tensors, or a tensor of shape ``(n, 2)``
            of ``(min, max)`` pairs, is converted. Default: ``None``
        manifold (Manifold, optional): keeps ``x`` on a manifold, through a chart fixed at ``x0``
            (see above). Default: ``None``
        x_scale (float or Tensor, optional): the characteristic size of each variable, as in
            :func:`piazzi.minimize`: a positive float, or a tensor of shape ``(n,)`` with ``n`` the
            size of ``x0`` (the number of tangent coordinates with a manifold). Default: ``None``
        has_aux (bool, optional): whether ``fun`` also returns an auxiliary output (any tree
            of tensors), returned detached in ``result.aux``. Default: ``False``
        callback (Callable, optional): called after every iteration with an
            :class:`piazzi.IterationInfo` (tensors, with the evaluation counts so far), as
            for the native solvers; returning ``True`` stops the run. ``aux`` is set when
            SciPy's last evaluation was at the iterate. TNC reports only ``x`` (``fun`` is
            then NaN unless known) and cannot be stopped. Default: ``None``
        verbose (bool or int, optional): print a table of the run's progress with
            :func:`piazzi.print_progress` before calling ``callback``: ``True`` prints every
            iteration and an integer ``k`` every ``k``-th one. Default: ``False``
        options (dict, optional): SciPy's method-specific options. Default: ``None``
        args (tuple, optional): as in SciPy, extra arguments for ``fun`` and callable
            ``jac``, ``hess`` and ``hessp``. Default: ``()``
        **kwargs: other keyword arguments of :func:`scipy.optimize.minimize` (``tol``,
            ``constraints``, ...). Constraint functions receive NumPy arrays.

    Returns:
        OptimizeResult: ``x`` with the shape, dtype and device of ``x0``, ``fun`` the final
        value and ``aux`` its auxiliary output (with ``has_aux``). ``n_iter`` is SciPy's
        ``nit``. The counts are calls the wrapper made, not SciPy's ``nfev`` / ``njev`` /
        ``nhev``: ``n_fun_grad`` counts value-and-gradient evaluations (``jac="autodiff"``)
        or calls to a callable ``jac``, ``n_fun`` value-only ones (including
        finite-difference ones), and ``n_system`` Hessian or Hessian-vector product
        evaluations. ``converged`` is SciPy's ``success``, and ``raw`` is SciPy's own
        result. ``fun`` and ``aux`` correspond to SciPy's final ``x``. For derivative-free
        methods saved values and retained auxiliary outputs are reused when available. For other
        methods, if SciPy did not evaluate there last, the wrapper evaluates ``fun`` once more,
        which the counts do not include.

    See Also:
        - :func:`piazzi.minimize`: the native interface with the same calling convention.

    Example::

        >>> def rosenbrock(x):
        ...     return (100 * (x[1:] - x[:-1] ** 2) ** 2 + (1 - x[:-1]) ** 2).sum()
        >>> res = piazzi.scipy.minimize(rosenbrock, torch.tensor([-1.2, 1.0], dtype=torch.float64), method="BFGS")
        >>> res.x
        tensor([1.0000, 1.0000], dtype=torch.float64)
    """
    if type(manifold) is Euclidean:  # plain vectors: no chart, so bounds and SciPy's tolerances keep their meaning
        manifold = None
    chart: FixedAnchor | ScaledVariables | None = None
    if manifold is None and x_scale is None:
        like, shape = check_x0(x0)
    elif manifold is None:
        assert x_scale is not None  # the branch above handles neither
        if kwargs.get("constraints"):
            raise ValueError("constraints are not supported with x_scale=")
        scaled = chart = ScaledVariables(x0, x_scale)
        if bounds is not None:
            limits = bounds_limits(bounds, scaled.x0.numel(), pairs=True)
            if limits is not None:  # by the chart's map, y = y0 + (x - x0) / x_scale
                lower, upper, keep = limits
                lower_y, upper_y = scaled.box(n2t(lower, scaled.anchor), n2t(upper, scaled.anchor))
                # Typed Any: SciPy's stubs declare scalars, but Bounds takes arrays as well.
                lb_y: Any = t2n(lower_y)
                ub_y: Any = t2n(upper_y)
                keep_y: Any = keep
                bounds = scipy.optimize.Bounds(lb_y, ub_y, keep_feasible=keep_y)
        # Derivatives of x by the chain rule: x = x0 + x_scale * (y - y0), so dx/dy = diag(x_scale).
        if callable(jac):
            jac = _chain_gradient(jac, scaled)
        if callable(hess) and not isinstance(hess, scipy.optimize.HessianUpdateStrategy):
            hess = _chain_hessian(cast(Callable, hess), scaled)
        if callable(hessp):
            hessp = _chain_hessp(hessp, scaled)
        like, shape = scaled.x0, scaled.x0.shape
        fun = scaled.wrap_fun(fun)
        callback = scaled.wrap_callback(callback)
    else:
        if bounds is not None or kwargs.get("constraints"):
            raise ValueError("bounds and constraints are not supported with manifold=")
        if callable(jac) or callable(hess) or callable(hessp):
            raise ValueError("use autodiff or finite differences with manifold=")
        anchored = chart = FixedAnchor(x0, manifold, x_scale)
        like, shape = anchored.x0, anchored.x0.shape
        if isinstance(method, str) and method.lower() == "nelder-mead" and "initial_simplex" not in (options or {}):
            # SciPy builds the first simplex from 5 % of each nonzero coordinate and 0.00025 for a zero one, and
            # the chart starts at delta = 0: a simplex that small stalls on rounding in float32. Use 5 % of the
            # characteristic size of the (scaled) tangent coordinates instead, which is 1.
            n_tangent = like.numel()
            options = {**(options or {}), "initial_simplex": np.vstack([np.zeros(n_tangent), 0.05 * np.eye(n_tangent)])}
        fun = anchored.wrap_fun(fun)
        callback = anchored.wrap_callback(callback)
    if jac == "cs" or hess == "cs":
        raise ValueError("complex-step derivatives ('cs') are not supported: use 'autodiff' or finite differences")
    # SciPy's extra arguments are bound to the PyTorch functions, which the adapters call without them.
    args = kwargs.pop("args", ())
    args = args if isinstance(args, tuple) else (args,)
    if args:
        fun = _bind(fun, args, {})
        jac = _bind(jac, args, {}) if callable(jac) else jac
        if callable(hess) and not isinstance(hess, scipy.optimize.HessianUpdateStrategy):
            hess = _bind(hess, args, {})
        hessp = _bind(hessp, args, {}) if callable(hessp) else hessp
    if hess == "auto" and hessp == "auto":
        name = method.lower() if isinstance(method, str) else ""
        hess, hessp = ("autodiff" if name in AUTO_HESS else None), ("autodiff" if name in AUTO_HESSP else None)
    else:
        hess = None if isinstance(hess, str) and hess == "auto" else hess
        hessp = None if isinstance(hessp, str) and hessp == "auto" else hessp
    if isinstance(method, str) and method.lower() in AUTO_HESS and hess is None and hessp is not None:
        raise ValueError(f"method {method!r} needs the Hessian matrix: pass hess (e.g. hess='autodiff'), not hessp")
    n = like.numel()
    last: dict[str, Any] = {}
    counts = {"fg": 0, "f": 0, "sys": 0}
    graph: dict[str, Any] = {}  # the last gradient with its graph, when Hessian-vector products will need it
    gradient_free = isinstance(method, str) and method.lower() in GRADIENT_FREE

    def to_torch(xn):
        return n2t(xn, like).reshape(shape)

    def record(xn, loss, aux):
        last.update(x=np.array(xn), fun=loss.detach(), aux=detach_tree(aux))
        last.setdefault("start", last["fun"])

    def value(xn, count=True):
        with torch.no_grad():
            loss, aux = split_aux(fun(to_torch(xn)), has_aux)
        record(xn, loss, aux)
        counts["f"] += count
        return loss.item()

    def counted_value(x):
        with torch.no_grad():
            out = split_aux(fun(x), has_aux)
        counts["f"] += 1
        return out

    memo = _EvaluationMemo(counted_value, like, shape, has_aux) if gradient_free else None

    def derivative_free_value(xn):
        assert memo is not None
        saved = memo(xn)
        if callback is not None:
            record(xn, saved.loss(), saved.aux)
        return saved.value

    def derivative_free_callback(info):
        assert callback is not None
        # Clone only when the snapshot is about to reach user code, not on every trial.
        return callback(
            replace(
                info,
                fun=info.fun.clone(),
                fun_start=info.fun_start.clone(),
                best_fun=None,
                aux=detach_tree(info.aux, clone=True),
            )
        )

    def value_and_grad(xn):
        xg = to_torch(xn).requires_grad_(True)
        with torch.enable_grad():
            loss, aux = split_aux(fun(xg), has_aux)
            (g,) = torch.autograd.grad(loss, xg, create_graph=hessp == "autodiff")
        if hessp == "autodiff":
            graph.update(x=np.array(xn), xg=xg, g=g)  # for autodiff_hessp, which then needs no new evaluation
        record(xn, loss, aux)
        counts["fg"] += 1
        return loss.item(), t2n(g).reshape(-1)

    def scalar(x):
        return split_aux(fun(x), has_aux)[0]

    # What SciPy gets for fun, jac, hess and hessp: callables, or values it understands.
    scipy_fun: Callable = derivative_free_value if gradient_free else value
    scipy_jac: Any = jac
    scipy_hess: Any = hess
    scipy_hessp: Any = hessp
    if gradient_free and jac == "autodiff":
        scipy_jac = None
    elif jac == "autodiff":
        scipy_fun, scipy_jac = value_and_grad, True
    elif callable(jac):
        user_jac: Callable[[torch.Tensor], torch.Tensor] = jac

        def callable_jac(xn):
            counts["fg"] += 1
            with torch.no_grad():
                return t2n(user_jac(to_torch(xn))).reshape(-1)

        scipy_jac = callable_jac

    if hess == "autodiff":

        def autodiff_hess(xn):
            counts["sys"] += 1
            hess_t = torch.autograd.functional.hessian(scalar, to_torch(xn))
            assert isinstance(hess_t, torch.Tensor)  # a tuple only for a tuple of inputs; the input is one tensor
            return t2n(hess_t).reshape(n, n)

        scipy_hess = autodiff_hess
    elif callable(hess) and not isinstance(hess, scipy.optimize.HessianUpdateStrategy):
        # callable() narrows hess to object; here it is a user's hess(x) -> H, not a HessianUpdateStrategy.
        user_hess = cast(Callable[[torch.Tensor], torch.Tensor], hess)

        def callable_hess(xn):
            counts["sys"] += 1
            with torch.no_grad():
                return t2n(user_hess(to_torch(xn))).reshape(n, n)

        scipy_hess = callable_hess

    if hessp == "autodiff":

        def autodiff_hessp(xn, pn):
            counts["sys"] += 1
            if "x" in graph and np.array_equal(graph["x"], xn):
                xg, g = graph["xg"], graph["g"]  # the gradient evaluation at this point left its graph
            else:
                xg = to_torch(xn).requires_grad_(True)
                with torch.enable_grad():
                    (g,) = torch.autograd.grad(scalar(xg), xg, create_graph=True)
            with torch.enable_grad():
                # An affine objective has a constant gradient with no graph: its Hessian is zero.
                hv = None
                if g.requires_grad:
                    (hv,) = torch.autograd.grad(g, xg, grad_outputs=to_torch(pn), allow_unused=True, retain_graph=True)
            if hv is None:
                hv = torch.zeros_like(xg)
            return t2n(hv).reshape(-1)

        scipy_hessp = autodiff_hessp
    elif callable(hessp):
        user_hessp: Callable[[torch.Tensor, torch.Tensor], torch.Tensor] = hessp

        def callable_hessp(xn, pn):
            counts["sys"] += 1
            with torch.no_grad():
                return t2n(user_hessp(to_torch(xn), to_torch(pn))).reshape(-1)

        scipy_hessp = callable_hessp

    user_callback = iteration_callback(
        derivative_free_callback if callback is not None and gradient_free else callback,
        like,
        shape,
        last,
        counts,
        lambda r: r.fun,
    )
    scipy_callback: Any = user_callback
    if memo is not None:

        def reporting_callback(intermediate_result):  # SciPy passes its OptimizeResult to a parameter of this name
            # The point SciPy reports is its iterate, which it returns if it stops now: keep its aux, and give the
            # callback its saved value and aux rather than SciPy's float64 copy of the value and no aux.
            xn = intermediate_result if isinstance(intermediate_result, np.ndarray) else intermediate_result.x
            saved = memo.report(xn)
            if user_callback is None:
                return None
            if saved is not None:
                record(xn, saved.loss(), saved.aux)
            return user_callback(intermediate_result)

        scipy_callback = reporting_callback

    with quiet_isfortran_warnings():
        res = scipy.optimize.minimize(
            scipy_fun,
            t2n(like),
            method=method,
            jac=scipy_jac,
            hess=scipy_hess,
            hessp=scipy_hessp,
            bounds=bounds_to_scipy(bounds),
            callback=scipy_callback,
            options=options,
            **kwargs,
        )
    # SciPy's final x is usually the last point evaluated; otherwise evaluate it once more.
    if memo is not None:
        saved = memo(res.x, final=True)
        record(res.x, saved.loss(), saved.aux)
    elif "x" not in last or not np.array_equal(last["x"], res.x):
        value(res.x, count=False)
    result = OptimizeResult(
        x=to_torch(res.x),
        fun=last["fun"],
        aux=last["aux"],
        n_iter=getattr(res, "nit", 0) or 0,
        n_fun_grad=counts["fg"],
        n_fun=counts["f"],
        n_system=counts["sys"],
        converged=bool(res.success),
        message=str(res.message),
        raw=res,
    )
    return result if chart is None else chart.result(result)


class _Saved(NamedTuple):
    """An evaluation saved by :class:`_EvaluationMemo`: the value, where the loss lived, and its aux if kept."""

    value: float
    dtype: torch.dtype
    device: torch.device
    aux: Any

    def loss(self) -> torch.Tensor:
        """The loss as a fresh scalar tensor, in the dtype and on the device the objective returned it."""
        return torch.tensor(self.value, dtype=self.dtype, device=self.device)


class _EvaluationMemo:
    """Saved evaluations of a deterministic objective, for the derivative-free methods.

    The value of every evaluated point is kept (a float). Auxiliary outputs, which may be large, are kept for the
    last ``RECENT_AUX_LIMIT`` evaluations, the lowest value and the point SciPy last reported as its iterate (its
    best point, which may not have the lowest value under constraints). Points are compared in the dtype the
    objective sees, with signed zeros merged.
    """

    def __init__(self, call: Callable[[torch.Tensor], tuple[torch.Tensor, Any]], like, shape, has_aux: bool):
        self._call = call  # runs the objective at a tensor point and counts the call
        self._like, self._shape, self._has_aux = like, shape, has_aux
        self._cpu_like = torch.empty(0, dtype=like.dtype, device="cpu")
        self._values: dict[bytes, tuple[float, torch.dtype, torch.device]] = {}
        self._recent: OrderedDict[bytes, Any] = OrderedDict()
        self._kept: dict[str, tuple[bytes, Any]] = {}  # "best" and "reported": (key, aux)
        self._best_value = float("inf")

    def _key(self, xn) -> tuple[torch.Tensor | None, bytes]:
        if self._like.dtype == torch.float64:
            return None, (np.asarray(xn, dtype=np.float64) + 0.0).tobytes()
        # Key the point in the dtype the objective sees, before transferring it to the device.
        point = n2t(xn, self._cpu_like)
        return point, (point + 0.0).view(torch.uint8).numpy().tobytes()

    def _aux(self, key: bytes) -> tuple[bool, Any]:
        for kept_key, aux in self._kept.values():
            if kept_key == key:
                return True, aux
        if key in self._recent:
            return True, self._recent[key]
        return False, None

    def _saved(self, key: bytes, aux: Any) -> _Saved:
        return _Saved(*self._values[key], aux)

    def __call__(self, xn, *, final: bool = False) -> _Saved:
        """The value at ``xn``, evaluating it only if it is new (or, with ``final``, if its aux is gone)."""
        point, key = self._key(xn)
        found, aux = self._aux(key)
        if key in self._values and (found or not (final and self._has_aux)):
            return self._saved(key, aux)
        x = n2t(xn, self._like) if point is None else point.to(self._like.device)
        loss, aux = self._call(x.reshape(self._shape))
        value = loss.item()
        self._values[key] = value, loss.dtype, loss.device
        if self._has_aux:
            aux = detach_tree(aux, clone=True)
            if value < self._best_value:
                self._best_value = value
                self._kept["best"] = key, aux
            self._recent[key] = aux
            self._recent.move_to_end(key)
            if len(self._recent) > RECENT_AUX_LIMIT:
                self._recent.popitem(last=False)
        return self._saved(key, aux)

    def report(self, xn) -> _Saved | None:
        """Keep the aux of the point SciPy reports as its iterate, and return its saved evaluation if any."""
        _, key = self._key(xn)
        if key not in self._values:
            return None
        found, aux = self._aux(key)
        if found:
            self._kept["reported"] = key, aux
        return self._saved(key, aux)


def _chain_gradient(jac: Callable, chart: ScaledVariables) -> Callable:
    """``jac(x, *args)`` as a gradient with respect to the chart's ``y``."""

    def jac_y(y, *args):
        return chart.gradient(jac(chart.point(y), *args))

    return jac_y


def _chain_hessian(hess: Callable, chart: ScaledVariables) -> Callable:
    """``hess(x, *args)`` as the Hessian with respect to the chart's ``y``: ``x_scale * H * x_scale``."""

    def hess_y(y, *args):
        n = chart.scale.numel()
        return chart.scale[:, None] * hess(chart.point(y), *args).reshape(n, n) * chart.scale[None, :]

    return hess_y


def _chain_hessp(hessp: Callable, chart: ScaledVariables) -> Callable:
    """``hessp(x, p, *args)`` as a product with the Hessian with respect to ``y``: ``x_scale * H (x_scale * p)``."""

    def hessp_y(y, p, *args):
        return chart.gradient(hessp(chart.point(y), chart.direction(p), *args))

    return hessp_y
