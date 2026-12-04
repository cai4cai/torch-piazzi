"""PyTorch front end for NLopt's ``minimize`` (the ``nlopt`` package)."""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any

import nlopt
import torch

from .._common import Callback, IterationInfo, OptimizeResult, check_x0, detach_tree, split_aux

__all__ = ["METHODS", "minimize"]

#: The NLopt algorithms this wrapper runs: the value-only ``LN_*`` and the gradient-based ``LD_*`` ones,
#: except the augmented Lagrangian (``*AUGLAG*``), which needs a local optimiser of its own.
METHODS = tuple(
    sorted(
        name
        for name in dir(nlopt)
        if name[:3] in ("LN_", "LD_") and "AUGLAG" not in name and isinstance(getattr(nlopt, name), int)
    )
)

# NLopt's result codes that mean "a minimiser was reached to the tolerance the user set".
_CONVERGED_CODES = {nlopt.SUCCESS, nlopt.STOPVAL_REACHED, nlopt.FTOL_REACHED, nlopt.XTOL_REACHED}
_RESULT_NAMES = {
    getattr(nlopt, name): name
    for name in (
        "SUCCESS",
        "STOPVAL_REACHED",
        "FTOL_REACHED",
        "XTOL_REACHED",
        "MAXEVAL_REACHED",
        "MAXTIME_REACHED",
        "ROUNDOFF_LIMITED",
        "FORCED_STOP",
        "FAILURE",
    )
    if hasattr(nlopt, name)
}


def minimize(
    fun: Callable,
    x0: torch.Tensor,
    method: str = "LN_BOBYQA",
    *,
    has_aux: bool = False,
    callback: Callback | None = None,
    options: dict[str, Any] | None = None,
) -> OptimizeResult:
    """Run NLopt's ``minimize`` on a scalar function written in PyTorch.

    It has the calling convention of :func:`piazzi.minimize` (``fun``, ``x0``, ``method``,
    ``has_aux``, ``callback`` and ``options``), with NLopt's algorithm names as ``method``.
    The objective runs on the device and in the dtype of ``x0``; NLopt works in float64 on
    a copy of the point. ``LD_*`` algorithms get the value and the gradient from autograd, in
    one evaluation counted in ``n_fun_grad``. ``LN_*`` algorithms get value-only evaluations
    under ``torch.no_grad()``, counted in ``n_fun``.

    This first version has no bounds, no manifolds and no ``x_scale``: NLopt's settings go
    in ``options``, and ``x0`` is used as it is.

    Args:
        fun (Callable): ``fun(x) -> loss``, or ``(loss, aux)`` with ``has_aux=True``, where
            ``x`` has the shape of ``x0`` and ``loss`` is a scalar tensor.
        x0 (Tensor): starting point, of any shape.
        method (str, optional): one of :data:`piazzi.nlopt.METHODS`, such as ``"LN_BOBYQA"``,
            ``"LN_NEWUOA"``, ``"LN_SBPLX"``, ``"LN_COBYLA"``, ``"LD_LBFGS"`` or ``"LD_SLSQP"``
            (case insensitive). Default: ``"LN_BOBYQA"``

    Keyword Args:
        has_aux (bool, optional): whether ``fun`` also returns an auxiliary output, returned
            detached in ``result.aux`` and ``info.aux``. Default: ``False``
        callback (Callable, optional): called once per evaluation that lowers the best value,
            with an :class:`piazzi.IterationInfo` (``iteration`` counts those evaluations).
            Returning ``True`` stops the run with ``nlopt.force_stop()``. Default: ``None``
        options (dict, optional): NLopt's settings, set by their ``set_<name>`` methods, such as
            ``maxeval``, ``maxtime``, ``xtol_rel``, ``xtol_abs``, ``ftol_rel``, ``ftol_abs``,
            ``stopval`` and ``initial_step``. If ``maxeval`` is absent it is ``1000 * x0.numel()``,
            and if neither ``xtol_rel`` nor ``xtol_abs`` is given, ``xtol_rel`` is the square root of
            the machine epsilon of the dtype of ``x0``, because NLopt's own defaults never stop
            on a tolerance. Default: ``None``

    Returns:
        OptimizeResult: ``x`` with the shape, dtype and device of ``x0``, the best point
        evaluated, and ``fun`` and ``aux`` there. ``n_iter`` counts the evaluations that lowered
        the best value. ``converged`` is true for NLopt's ``SUCCESS``, ``STOPVAL_REACHED``,
        ``FTOL_REACHED`` and ``XTOL_REACHED`` codes with a finite best value, and false for
        ``MAXEVAL_REACHED``, ``MAXTIME_REACHED``, ``ROUNDOFF_LIMITED``, a failure and a stop by
        ``callback``. A value that is not finite (or a gradient that is not) is returned to NLopt as
        ``inf``, an uphill step, and is never the best point. If no finite value is found, ``x``
        is ``x0`` and ``fun`` is ``nan``. ``raw`` is the :class:`nlopt.opt` object.

    An exception raised by ``fun`` or ``callback`` stops NLopt and is raised again by this function.

    See Also:
        - :func:`piazzi.minimize`: the native interface with the same calling convention.
        - :func:`piazzi.scipy.minimize`: the same problem with SciPy's methods.

    Example::

        >>> def bowl(x):
        ...     return ((x - torch.tensor([1.0, -2.0], dtype=x.dtype)) ** 2).sum()
        >>> x0 = torch.zeros(2, dtype=torch.float64)
        >>> res = piazzi.nlopt.minimize(bowl, x0, "LN_BOBYQA")
        >>> torch.allclose(res.x, torch.tensor([1.0, -2.0], dtype=torch.float64), atol=1e-5)
        True
    """
    if not isinstance(method, str) or method.upper() not in METHODS:
        raise ValueError(f"method must be one of {list(METHODS)}, got {method!r}")
    name = method.upper()
    algorithm = getattr(nlopt, name)
    options = dict(options or {})

    like, shape = check_x0(x0)  # an owned flat copy of x0
    dtype, device = x0.dtype, x0.device
    n = like.numel()
    gradient_based = name.startswith("LD_")

    opt = nlopt.opt(algorithm, n)
    # NLopt's defaults never stop on a tolerance (and LN_BOBYQA-style methods run to maxeval), so give
    # them a sensible stopping rule unless the caller set one.
    options.setdefault("maxeval", 1000 * n)
    if "xtol_rel" not in options and "xtol_abs" not in options:
        options["xtol_rel"] = math.sqrt(torch.finfo(dtype).eps)
    for key, value in options.items():
        setter = getattr(opt, f"set_{key}", None)
        if setter is None:
            raise ValueError(f"options[{key!r}] is not an nlopt setting (no set_{key} method on nlopt.opt)")
        setter(value)

    state: dict[str, Any] = {
        "n_fun": 0,
        "n_fun_grad": 0,
        "iteration": 0,
        "best": None,  # (value, x, aux) of the best finite value so far
        "start": None,  # the first finite value, the start of the run
        "stopped": False,  # the callback stopped the run
        "error": None,  # an exception from fun or callback, raised after NLopt returns
    }

    def objective(x_np, grad):
        if state["error"] is not None:  # NLopt is being stopped; do not evaluate again
            opt.force_stop()
            return math.inf
        needs_grad = gradient_based and grad.size > 0
        try:
            x = torch.tensor(x_np, dtype=dtype, device=device).reshape(shape)  # a copy: fun owns it
            g = None
            with torch.enable_grad() if needs_grad else torch.no_grad():
                x.requires_grad_(needs_grad)
                loss, aux = split_aux(fun(x), has_aux)
                if needs_grad:
                    (g,) = torch.autograd.grad(loss, x, allow_unused=True)
                    if g is None:  # the loss does not depend on x
                        g = torch.zeros_like(x)
            value = float(loss.detach())
            state["n_fun_grad" if needs_grad else "n_fun"] += 1
            if not math.isfinite(value) or (g is not None and not bool(torch.isfinite(g).all())):
                return math.inf  # uphill: NLopt rejects the step and never takes this point as best
            if g is not None:
                grad[:] = g.detach().reshape(-1).to(dtype=torch.float64, device="cpu").numpy()
            best = state["best"]
            if best is None or value < best[0]:
                x_best = x.detach().clone()
                aux_best = detach_tree(aux, clone=True)
                state["best"] = (value, x_best, aux_best)
                if state["start"] is None:
                    state["start"] = value
                info = IterationInfo(
                    iteration=state["iteration"],
                    x=x_best,
                    fun=torch.tensor(value, dtype=dtype, device=device),
                    fun_start=torch.tensor(state["start"], dtype=dtype, device=device),
                    aux=detach_tree(aux, clone=True),
                    accepted=True,
                    n_fun_grad=state["n_fun_grad"],
                    n_fun=state["n_fun"],
                    n_system=0,
                )
                state["iteration"] += 1
                if callback is not None and callback(info):
                    state["stopped"] = True
                    opt.force_stop()
            return value
        except BaseException as e:  # NLopt cannot carry a Python exception: stop it and re-raise afterwards
            state["error"] = e
            opt.force_stop()
            return math.inf

    opt.set_min_objective(objective)
    code = None
    try:
        opt.optimize(like.detach().cpu().numpy().astype("float64"))
    except (nlopt.ForcedStop, nlopt.RoundoffLimited, RuntimeError):
        pass  # the result code says why NLopt stopped; the exceptions NLopt raises for those are handled here
    finally:
        code = opt.last_optimize_result()
    if state["error"] is not None:
        raise state["error"]

    message = _RESULT_NAMES.get(code, f"NLopt result code {code}")
    best = state["best"]
    if best is None:
        x = x0.detach().reshape(-1).clone().reshape(shape)
        fun_value = torch.tensor(math.nan, dtype=dtype, device=device)
        aux = None
    else:
        fun_value = torch.tensor(best[0], dtype=dtype, device=device)
        x = best[1].reshape(shape)
        aux = best[2]
    converged = best is not None and code in _CONVERGED_CODES and not state["stopped"]
    if state["stopped"]:
        message = "stopped by callback"
    return OptimizeResult(
        x=x,
        fun=fun_value,
        aux=aux,
        n_iter=state["iteration"],
        n_fun_grad=state["n_fun_grad"],
        n_fun=state["n_fun"],
        n_system=0,
        converged=converged,
        message=message,
        raw=opt,
    )
