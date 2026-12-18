# pyright: reportMissingImports=false
# NLopt has no wheels for Python 3.15 yet: see the comment in __init__.py, and remove this line with that one.
"""PyTorch front end for ``nlopt.opt``: NLopt's algorithms on a scalar function written in PyTorch."""

from __future__ import annotations

import re
from collections.abc import Callable
from typing import Any

import nlopt
import numpy as np
import torch

from .._bounds import parse_bounds
from .._charts import FixedAnchor, ScaledVariables, chart_for
from .._logging import logged_backend
from .._manifolds import Manifold, XScale
from .._numpy import n2t, t2n
from .._poll import noise, poll_points, poll_step
from .._progress import with_progress
from .._results import Callback, IterationInfo, OptimizeResult
from .._tensors import check_x0, detach_tree, split_aux

__all__ = ["minimize"]

# Algorithm names: LN_ and GN_ use values only, LD_ and GD_ also need the gradient (see minimize).
_ALGORITHM = re.compile(r"(LN|LD|GN|GD)_[A-Z0-9_]+")
# Stop codes that say the search has settled, by NLopt's own tolerances (the others are limits or user stops): the run
# converged, and with final_poll=True, if the poll confirms it (see minimize and piazzi._poll). With the poll,
# ROUNDOFF_LIMITED counts too: it comes at exact minimisers (a quadratic solved to the last bit), and only the poll can
# tell those from a failure. SUCCESS, the generic stop of the gradient-based algorithms, is left out: on the NIST
# problems it came at plateaus and in ill-conditioned valleys, where a poll along the variables sees no lower point
# (32 of its 70 runs passed the poll at a wrong answer).
_CONVERGED = ("FTOL_REACHED", "XTOL_REACHED")
_CONVERGED_IF_POLLED = (*_CONVERGED, "ROUNDOFF_LIMITED")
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


@logged_backend("nlopt")
def minimize(
    fun: Callable,
    x0: torch.Tensor,
    method: str = "LN_BOBYQA",
    *,
    bounds: Any = None,
    manifold: Manifold | None = None,
    x_scale: XScale | None = None,
    has_aux: bool = False,
    callback: Callback | None = None,
    verbose: bool | int = False,
    final_poll: bool = False,
    options: dict[str, Any] | None = None,
) -> OptimizeResult:
    """Minimise a scalar function with an NLopt algorithm, from ``x0``.

    The calling convention of :func:`piazzi.scipy.minimize` (without the SciPy-specific
    arguments). ``method`` is the name of an NLopt algorithm (``"LN_BOBYQA"``,
    ``"LD_LBFGS"``, ...). Algorithms named ``LD_*`` and ``GD_*`` get the value and the gradient
    from autograd, counted in ``n_fun_grad``, except where they ask for the value alone (SLSQP does in
    its line search). Those, and every evaluation of the algorithms named ``LN_*`` and ``GN_*``, are
    value-only evaluations under ``torch.no_grad()``, counted in ``n_fun``.

    NLopt has no iteration, so an iteration here is an evaluation that lowers the best value so far.
    ``callback`` is called only at those evaluations, and returning True stops the run. ``n_iter``
    counts them.

    A non-finite value or gradient at a trial point stops the run: NLopt cannot continue past it,
    and the best finite point is returned with ``converged=False``. An exception raised by ``fun``
    stops NLopt and is raised again after it returns.

    The options are NLopt's setters without the ``set_`` prefix (``maxeval``, ``xtol_rel``,
    ``ftol_rel``, ``xtol_abs``, ``initial_step``, ...). Default: ``maxeval=1000``. ``message`` is
    NLopt's result name (``"XTOL_REACHED"``, ``"MAXEVAL_REACHED"``, ...), or why the run stopped early.

    By default the run converged when NLopt reports ``FTOL_REACHED`` or ``XTOL_REACHED``. Those
    tolerances say that the search has settled, not that it reached a minimiser: they are absolute or
    relative to the last step, and a stalled search meets them too (on the NIST problems, 103 of the 272
    runs of NLopt's local algorithms reported as converged had a wrong answer). With
    ``final_poll=True``, the wrapper checks such a run with the objective alone, as a pattern search
    polls its mesh: it evaluates ``fun`` a step of ``eps ** (1/3)`` of the size of each variable either
    side of the final point (``max(abs(y_i), 1)`` in NLopt's variables, so ``x_scale`` sets the size,
    and on a manifold they are the tangent coordinates of the chart; ``eps`` of the dtype of ``x0``;
    inside the box), up to ``2 n`` value-only evaluations counted in ``n_fun`` (on top of ``maxeval``,
    since NLopt has already stopped), and stops at the first point lower than the final value by more
    than its rounding noise (``8 * eps * abs(fun)``). The run converged if there is none; otherwise the
    lower point is returned, with ``converged=False`` and a message that says so. A non-finite value in
    the poll counts as a higher one. ``ROUNDOFF_LIMITED``, which BOBYQA reports at an exact minimiser,
    is then polled and can converge too. Convergence then means a local minimiser along every variable
    to working precision, which need not be the global one (47 wrong answers of 217 converged runs on
    NIST). ``SUCCESS``, the generic stop of the gradient-based algorithms, is never converged: it also
    comes at plateaus and in ill-conditioned valleys, where a poll along the variables sees no lower
    point.

    ``bounds`` are NLopt's own: every algorithm but ``LN_NEWUOA`` (which would ignore them; use
    ``LN_BOBYQA``) keeps its evaluations inside the box, and the global ones (``GN_*``, ``GD_*``)
    need finite bounds on every variable. An ``x0`` outside the box is projected onto it, as in
    :func:`piazzi.lbfgs`, so ``fun`` receives the projected point first.

    NLopt has no ``x_scale`` and no manifolds of its own, so the wrapper changes the variables NLopt
    sees, as :func:`piazzi.scipy.minimize` does; ``fun``, ``callback`` and ``result.x`` still see ``x``:

    - with ``x_scale`` alone, NLopt works in ``y = x / x_scale``, an exact change of variables:
      ``fun`` receives ``x0 + x_scale * (y - y0)``, so ``x0`` itself first. ``xtol_rel`` keeps its
      meaning, since each ``y_i`` is ``x_i / x_scale_i``; ``xtol_abs`` and ``initial_step`` are in
      units of ``x_scale``. ``bounds`` are converted by the same map, and the points ``fun`` receives
      are clamped to the box, which rounding in the map could leave by an ulp;
    - with ``manifold``, NLopt optimises the tangent coordinates ``delta`` of a chart fixed at ``x0``,
      ``x = manifold.plus(x0, delta)`` (scaled by ``x_scale``, as for the native solvers), for the
      whole run: piazzi's own solvers re-centre the chart at every step, NLopt runs its own loop. Away
      from ``x0`` the chart distorts directions (see the manifolds guide), and ``xtol_rel`` is relative
      to ``delta``, the distance from ``x0``. ``bounds`` are not supported, and the manifold needs at
      least one degree of freedom.

    In both cases ``initial_step`` defaults to 1 in NLopt's variables, one ``x_scale`` along each
    coordinate, rather than NLopt's own default of ``abs(y0)``, which would undo ``x_scale``; with
    ``bounds``, it follows NLopt's own rule for a box, which keeps the step within it. NLopt's COBYLA
    and BOBYQA rescale their variables by the initial step, and the other local derivative-free
    algorithms start their search with it.

    Args:
        fun (Callable): the objective, ``fun(x)`` returning a scalar tensor, or ``(value, aux)``
            with ``has_aux=True``. It is called with a tensor shaped like ``x0``, in the dtype and on
            the device of ``x0``.
        x0 (Tensor): the starting point, a floating-point tensor of any shape.
        method (str, optional): the name of an NLopt algorithm. Default: ``"LN_BOBYQA"``

    Keyword Args:
        bounds (tuple or Tensor, optional): the box ``lb <= x <= ub``, as in :func:`piazzi.lbfgs`: a
            ``(lb, ub)`` pair, each a float or a tensor of the shape of ``x0`` (``-inf`` / ``inf`` for
            none), an ``(n, 2)`` tensor of ``(min, max)`` rows, or an object with ``lb`` and ``ub``
            attributes such as :class:`scipy.optimize.Bounds`. Default: ``None``
        manifold (Manifold, optional): keeps ``x`` on a manifold, through a chart fixed at ``x0``
            (see above). Default: ``None``
        x_scale (float or Tensor, optional): the characteristic size of each variable, as in
            :func:`piazzi.minimize`: a positive float, or a tensor of shape ``(n,)`` with ``n`` the
            size of ``x0`` (the number of tangent coordinates with a manifold). Default: ``None``
        has_aux (bool, optional): whether ``fun`` returns ``(value, aux)``. Default: ``False``
        callback (Callable, optional): called with a :class:`piazzi.IterationInfo` at each iteration,
            which is an evaluation that lowers the best value. Returning True stops the run.
            Default: ``None``
        verbose (bool or int, optional): print a table of the run's progress with :func:`piazzi.print_progress`
            before calling ``callback``: ``True`` prints every iteration, an integer ``k`` every ``k``-th.
            Default: ``False``
        final_poll (bool, optional): confirm convergence with a poll of ``fun`` around the final point
            (see above), at the cost of up to ``2 n`` evaluations. Default: ``False``
        options (dict, optional): NLopt settings by name, applied to the ``nlopt.opt`` object.
            Default: ``None``, which gives ``maxeval=1000``

    Returns:
        OptimizeResult: the best point evaluated (``x``, ``fun``, ``aux``), the counts, ``converged``
        and ``message``. ``raw`` is the ``nlopt.opt`` object.

    See Also:
        - :func:`piazzi.scipy.minimize`: the same calling convention for SciPy's minimisers.

    Raises:
        ValueError: if ``method`` is not an NLopt algorithm, an option is unknown, the bounds do not
            suit the algorithm or the manifold, NLopt rejects the problem before evaluating ``fun``,
            ``fun`` does not return a scalar, or it is not finite at ``x0``.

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
    box: tuple[torch.Tensor, torch.Tensor] | None = None
    if bounds is not None:
        flat, user_shape = check_x0(x0)
        lower, upper = parse_bounds(bounds, flat, user_shape)  # flat, like x0, as for piazzi.lbfgs
        if not bool(torch.isinf(lower).all() and torch.isinf(upper).all()):
            box = lower, upper
            x0 = torch.clamp(flat, lower, upper).reshape(user_shape)  # an x0 outside the box is projected onto it
    callback = with_progress(callback, verbose)  # before the chart wraps it: the table is in the units of x
    chart = chart_for(x0, manifold, x_scale)  # NLopt has neither x_scale nor manifolds of its own
    if box is not None and isinstance(chart, FixedAnchor):
        raise ValueError("bounds are not supported with manifold=")
    if box is not None and isinstance(chart, ScaledVariables):
        box = chart.box(*box)  # by the chart's map, y = y0 + (x - x0) / x_scale
    if chart is not None:
        fun, x0, callback = chart.wrap_fun(fun), chart.x0, chart.wrap_callback(callback)
    x, shape = check_x0(x0)
    if method.startswith("G") and (box is None or not bool(torch.isfinite(torch.cat(box)).all())):
        raise ValueError(f"the global algorithm {method} needs finite bounds on every variable")
    if method == "LN_NEWUOA" and box is not None:  # NLopt would ignore them and evaluate outside the box
        raise ValueError("LN_NEWUOA does not support bounds: use LN_BOBYQA (or LN_NEWUOA_BOUND)")

    settings = DEFAULT_OPTIONS | dict(options or {})
    if chart is not None and not {"initial_step", "default_initial_step"} & settings.keys():
        # NLopt's default step falls back on abs(y0): in a chart, a unit step is one x_scale.
        settings["initial_step"] = _unit_initial_step(t2n(x), *(t2n(b) for b in box) if box else (None, None))
    opt = nlopt.opt(getattr(nlopt, method), x.numel())
    if box is not None:
        opt.set_lower_bounds(t2n(box[0]))
        opt.set_upper_bounds(t2n(box[1]))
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
            point = n2t(xn, x).reshape(shape)
            # A gradient-based algorithm may ask for the value alone (SLSQP in its line search): grad is then empty.
            wants_grad = need_grad and grad.size > 0
            if wants_grad:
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
            if wants_grad:
                value.backward()  # the gradient is needed only for a finite value, so not computed before the check
                g = point.grad if point.grad is not None else torch.zeros_like(point)
                if not bool(torch.isfinite(g).all()):
                    stop_message = "non-finite gradient at a trial point: NLopt stopped"
                    opt.force_stop()
                    return float("nan")
                grad[:] = t2n(g).reshape(-1)
            start = f.clone() if fun_start is None else fun_start
            fun_start = start
            if best_fun is None or bool(f < best_fun):
                best = f.clone()
                best_x = point.detach().clone()
                best_fun = best
                best_aux = detach_tree(aux, clone=True)
                n_iter += 1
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
    x_start = t2n(x)
    # ForcedStop after force_stop(), or one of NLopt's own failure codes, which last_optimize_result() reports.
    failure: Exception | None = None
    try:
        opt.optimize(x_start)
    except Exception as e:
        failure = e
    if error is not None:
        raise error
    if failure is not None and n_fun + n_fun_grad == 0:  # NLopt rejected the problem before evaluating anything
        raise ValueError(f"NLopt did not start: {type(failure).__name__} {failure}".rstrip()) from failure
    if best_x is None or best_fun is None:
        raise ValueError("fun is not finite at x0, so NLopt has no point to start from")

    code = opt.last_optimize_result()
    name = next((n for n in _RESULT_NAMES if getattr(nlopt, n, None) == code), str(code))
    if stop_message is not None:
        message, converged = stop_message, False
    else:
        message, converged = name, name in (_CONVERGED_IF_POLLED if final_poll else _CONVERGED)
    if converged and final_poll:
        # NLopt's tolerances say the search has settled; the poll checks, from the objective alone, that no point a
        # small step away along a variable is lower (see piazzi._poll). A lower point becomes the result.
        reference = best_fun
        threshold = float(reference) - noise(reference)
        for point in poll_points(best_x.reshape(-1), None, box):
            stop_message = None
            objective(t2n(point), np.empty(0))
            if error is not None:
                raise error
            if stop_message == "callback requested a stop":
                message, converged = stop_message, False
                break
            # A non-finite value next to the final point counts as a higher one, as in a pattern search.
            if float(best_fun) < threshold:
                step = poll_step(x.dtype)
                message = f"{name}, but not converged: fun is lower at {step:.0e} of a variable's size"
                converged = False
                break
    result = OptimizeResult(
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
    return result if chart is None else chart.result(result)


def _unit_initial_step(x: np.ndarray, lower: np.ndarray | None, upper: np.ndarray | None) -> np.ndarray:
    """NLopt's default initial step at ``x`` in the box, but 1 where NLopt would fall back on ``abs(x)``.

    The rule of ``nlopt_set_default_initial_step`` (NLopt 2.7 to 2.11): a quarter of the box, or three quarters of
    the distance to a nearer bound, or 1.1 times the distance to the only finite bound. BOBYQA, for one, rejects a
    step wider than the box allows.
    """
    step = np.full(x.shape, np.inf)
    if lower is not None and upper is not None:
        width = upper - lower
        finite = np.isfinite(width) & (width > 0)
        step[finite] = 0.25 * width[finite]
        for room in (upper - x, x - lower):  # the distances to the upper and the lower bound
            near = np.isfinite(room) & (room > 0) & (room < step)
            step[near] = 0.75 * room[near]
        for room in (upper - x, x - lower):
            one_sided = np.isinf(step) & np.isfinite(room) & (np.abs(room) < np.abs(step))
            step[one_sided] = 1.1 * room[one_sided]
    step[~np.isfinite(step) | (np.abs(step) <= 1e-300)] = 1.0  # NLopt uses abs(x) here, which would undo x_scale
    return step
