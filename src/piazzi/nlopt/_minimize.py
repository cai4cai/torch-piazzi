# pyright: reportMissingImports=false
# NLopt has no wheels for Python 3.15 yet: see the comment in __init__.py, and remove this line with that one.
"""PyTorch front end for ``nlopt.opt``: NLopt's algorithms on a scalar function written in PyTorch."""

from __future__ import annotations

import contextlib
import re
from collections.abc import Callable
from typing import Any

import nlopt
import torch

from .._common import Callback, IterationInfo, OptimizeResult, check_x0, detach_tree, split_aux

__all__ = ["minimize"]

# Algorithm names: LN_ and GN_ use values only, LD_ and GD_ also need the gradient (see minimize).
_ALGORITHM = re.compile(r"(LN|LD|GN|GD)_[A-Z0-9_]+")
# Stop codes that mean a minimiser was reached to working precision (the others are limits or user stops).
_CONVERGED = ("FTOL_REACHED", "XTOL_REACHED")
# What the result codes of nlopt.opt.last_optimize_result() are called, for the message.
_RESULT_NAMES = (
    "SUCCESS",
    "STOPVAL_REACHED",
    "FTOL_REACHED",
    "XTOL_REACHED",
    "MAXEVAL_REACHED",
    "MAXTIME_REACHED",
    "ROUNDOFF_LIMITED",
    "FAILURE",
    "INVALID_ARGS",
    "OUT_OF_MEMORY",
    "FORCED_STOP",
)
# nlopt's own default when the options set no limit: without one, nlopt runs until it decides to stop.
DEFAULT_OPTIONS = {"maxeval": 1000}


def minimize(
    fun: Callable,
    x0: torch.Tensor,
    method: str = "LN_BOBYQA",
    *,
    has_aux: bool = False,
    callback: Callback | None = None,
    verbose: bool = False,
    options: dict[str, Any] | None = None,
) -> OptimizeResult:
    """Minimise a scalar function with an NLopt algorithm, from ``x0``.

    The calling convention of :func:`piazzi.scipy.minimize` (without the manifold, bounds and
    SciPy-specific arguments). ``method`` is the name of an NLopt algorithm (``nlopt.LN_BOBYQA``,
    ``nlopt.LD_LBFGS``, ...). Algorithms named ``LD_*`` and ``GD_*`` get the value and the gradient
    from autograd, counted in ``n_fun_grad``. Algorithms named ``LN_*`` and ``GN_*`` get value-only
    evaluations under ``torch.no_grad()``, counted in ``n_fun``.

    NLopt has no iteration, so an iteration here is an evaluation that lowers the best value so far.
    ``callback`` is called only at those evaluations, and returning True stops the run. ``n_iter``
    counts them.

    A non-finite value or gradient at a trial point stops the run: NLopt cannot continue past it,
    and the best finite point is returned with ``converged=False``. An exception raised by ``fun``
    stops NLopt and is raised again after it returns.

    The options are NLopt's setters without the ``set_`` prefix (``maxeval``, ``xtol_rel``,
    ``ftol_rel``, ``xtol_abs``, ``initial_step``, ...). Default: ``maxeval=1000``. The run
    converged when NLopt reports ``FTOL_REACHED`` or ``XTOL_REACHED``; ``message`` gives NLopt's
    result name otherwise.

    Args:
        fun (Callable): the objective, ``fun(x)`` returning a scalar tensor, or ``(value, aux)``
            with ``has_aux=True``. It is called with a tensor shaped like ``x0``, in the dtype and on
            the device of ``x0``.
        x0 (Tensor): the starting point, a floating-point tensor of any shape.
        method (str, optional): the name of an NLopt algorithm. Default: ``"LN_BOBYQA"``
        has_aux (bool, optional): whether ``fun`` returns ``(value, aux)``. Default: ``False``
        callback (Callable, optional): called with a :class:`piazzi.IterationInfo` at each iteration,
            which is an evaluation that lowers the best value. Returning True stops the run.
            Default: ``None``
        verbose (bool, optional): print one line per iteration. Default: ``False``
        options (dict, optional): NLopt settings by name, applied to the ``nlopt.opt`` object.
            Default: ``None``, which gives ``maxeval=1000``

    Returns:
        OptimizeResult: the best point evaluated (``x``, ``fun``, ``aux``), the counts, ``converged``
        and ``message``. ``raw`` is the ``nlopt.opt`` object.

    Raises:
        ValueError: if ``method`` is not an NLopt algorithm, an option is unknown, ``fun`` does not
            return a scalar, or it is not finite at ``x0``.

    Example::

        >>> import piazzi.nlopt
        >>> def rosen(x):
        ...     return (1 - x[0]) ** 2 + 100 * (x[1] - x[0] ** 2) ** 2
        >>> res = piazzi.nlopt.minimize(rosen, torch.tensor([-1.0, 1.0], dtype=torch.float64), "LN_NEWUOA",
        ...                             options={"maxeval": 2000, "ftol_rel": 1e-12})
        >>> bool(res.fun < 1e-8)
        True
    """
    if (
        not isinstance(method, str)
        or _ALGORITHM.fullmatch(method) is None
        or not isinstance(getattr(nlopt, method, None), int)
    ):
        raise ValueError(f"unknown NLopt algorithm {method!r}: use a name such as 'LN_BOBYQA' or 'LD_LBFGS'")
    need_grad = method.startswith(("LD_", "GD_"))
    x, shape = check_x0(x0)
    dtype, device = x0.dtype, x0.device

    settings = DEFAULT_OPTIONS | dict(options or {})
    opt = nlopt.opt(getattr(nlopt, method), x.numel())
    for key, value in settings.items():
        setter = getattr(opt, f"set_{key}", None)
        if setter is None:
            raise ValueError(f"unknown NLopt option {key!r}: use the name of a set_* method of nlopt.opt")
        setter(value)

    # Run state, shared with the objective through nonlocal names.
    n_fun = n_fun_grad = n_iter = 0
    best_x: torch.Tensor | None = None
    best_fun: torch.Tensor | None = None
    best_aux: Any = None
    fun_start: torch.Tensor | None = None
    error: BaseException | None = None  # an exception raised by fun, re-raised after nlopt stops
    stop_message: str | None = None  # why the run stopped early (non-finite value, callback)

    def objective(xn, grad):
        nonlocal n_fun, n_fun_grad, n_iter, best_x, best_fun, best_aux, fun_start, error, stop_message
        try:
            point = torch.tensor(xn, dtype=dtype, device=device).reshape(shape)
            if need_grad:
                point.requires_grad_(True)
                value, aux = split_aux(fun(point), has_aux)
                n_fun_grad += 1
            else:
                with torch.no_grad():
                    value, aux = split_aux(fun(point), has_aux)
                n_fun += 1
            if value.numel() != 1:
                raise ValueError(f"fun must return a scalar, not a tensor of shape {tuple(value.shape)}")
            f = value.detach().reshape(())
            if not bool(torch.isfinite(f)):
                stop_message = "non-finite objective value at a trial point: NLopt stopped"
                opt.force_stop()
                return float("nan")
            if need_grad:
                value.backward()  # the gradient is needed only for a finite value, so not computed before the check
                g = point.grad if point.grad is not None else torch.zeros_like(point)
                if not bool(torch.isfinite(g).all()):
                    stop_message = "non-finite gradient at a trial point: NLopt stopped"
                    opt.force_stop()
                    return float("nan")
                grad[:] = g.detach().reshape(-1).cpu().numpy()
            start = f.clone() if fun_start is None else fun_start
            fun_start = start
            if best_fun is None or bool(f < best_fun):
                best = f.clone()
                best_x = point.detach().clone()
                best_fun = best
                best_aux = detach_tree(aux, clone=True)
                n_iter += 1
                if verbose:
                    print(f"iteration {n_iter - 1}: fun = {float(f):.6g} after {n_fun + n_fun_grad} evaluations")
                if callback is not None:
                    info = IterationInfo(
                        n_iter - 1,
                        best_x,
                        best,
                        start,
                        best_aux,
                        True,
                        n_fun_grad=n_fun_grad,
                        n_fun=n_fun,
                    )
                    if callback(info):
                        stop_message = "callback requested a stop"
                        opt.force_stop()
            return float(f)
        except BaseException as e:  # NLopt cannot carry the exception; it is raised once NLopt has stopped
            error = e
            opt.force_stop()
            return float("nan")

    opt.set_min_objective(objective)
    x_start = x.detach().to("cpu", torch.float64).numpy().copy()
    # ForcedStop after force_stop(), or one of NLopt's own failure codes, which last_optimize_result() reports.
    with contextlib.suppress(Exception):
        opt.optimize(x_start)
    if error is not None:
        raise error
    if best_x is None or best_fun is None:
        raise ValueError("fun is not finite at x0, so NLopt has no point to start from")

    code = opt.last_optimize_result()
    name = next((n for n in _RESULT_NAMES if getattr(nlopt, n, None) == code), str(code))
    if stop_message is not None:
        message, converged = stop_message, False
    else:
        message, converged = name, name in _CONVERGED
    return OptimizeResult(
        x=best_x,
        fun=best_fun,
        aux=best_aux,
        n_iter=n_iter,
        n_fun_grad=n_fun_grad,
        n_fun=n_fun,
        converged=converged,
        message=message,
        raw=opt,
    )
