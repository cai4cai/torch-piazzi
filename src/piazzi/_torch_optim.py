"""Run ``torch.optim`` optimisers with piazzi's calling convention."""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any, cast

import torch

from ._charts import FixedAnchor, chart_for
from ._logging import logged_backend
from ._manifolds import Manifold, XScale
from ._results import Callback, IterationInfo, OptimizeResult
from ._tensors import check_x0, detach_tree, split_aux

__all__ = ["torch_optimizer"]


@logged_backend("torch_optim")
def torch_optimizer(
    fun: Callable,
    x0: torch.Tensor,
    optimizer: type[torch.optim.Optimizer],
    *,
    has_aux: bool = False,
    max_iter: int = 100,
    max_eval: int | None = None,
    step_tol: float | None = None,
    callback: Callback | None = None,
    manifold: Manifold | None = None,
    x_scale: XScale | None = None,
    manifold_recentering: bool = False,
    **optimizer_options,
) -> OptimizeResult:
    """Minimise ``fun`` with a ``torch.optim`` optimiser; see :func:`piazzi.minimize`.

    Each iteration is one ``optimizer.step(closure)``. Evaluations are memoised by point, so
    an optimiser that evaluates the same ``x`` twice (``torch.optim.LBFGS`` re-evaluates
    the point its line search accepted at the start of the next step) is charged once.
    ``torch.optim.LBFGS`` is run one L-BFGS iteration per step, with ``max_iter`` and
    ``max_eval`` counted over the whole run and its ``tolerance_grad`` and
    ``tolerance_change`` tests applied after every iteration, so it follows the same path
    and stops at the same point as a single upstream ``step`` with those settings.

    The result is the best point evaluated (``x``, ``fun`` and ``aux``), which for the
    non-monotone optimisers (Adam, SGD, Rprop, ...) need not be the last iterate; ``IterationInfo``
    reports the current iterate, and its ``best_fun`` the value of that best point so far. Points with
    a non-finite value are never returned.

    A non-finite value or gradient is an uphill step for the optimiser: the closure reports a large finite
    value and a zero gradient, so that the line search of ``torch.optim.LBFGS`` shrinks the step (torch's own
    line search raises an ``IndexError`` on NaN, and loses its step on ``inf``). If the run ends on such a
    point, or an optimiser without a line search steps onto one, it stops with ``"non-finite value"`` at the
    best point; if the line search gives up without moving, with ``"line search failed: non-finite value"``.
    An exception raised by the optimiser after it met a non-finite point (torch's search can fail on one)
    ends the run with ``converged=False`` and a message, also at the best point; any other exception, and
    every exception raised by ``fun``, propagates.

    With a manifold, the optimiser works in the tangent coordinates ``delta`` of a chart at ``x0``,
    ``x = manifold.plus(x0, delta)``. With ``manifold_recentering=True``, the chart is moved to the new point
    after every iteration, as piazzi's own solvers do, and ``delta`` restarts at zero; the gradient there comes
    from the gradient with respect to ``x`` at the last evaluation, pulled back through ``plus``, so it costs no
    evaluation. The optimiser's state (L-BFGS's history, Adam's moments, momentum) is kept as it is from one
    chart to the next, without transport, as :func:`piazzi.lbfgs` keeps its curvature pairs.
    """
    chart = chart_for(x0, manifold, x_scale)  # torch.optim has neither x_scale nor manifolds of its own
    moving = isinstance(chart, FixedAnchor) and manifold_recentering
    if manifold_recentering and not moving:
        raise ValueError("manifold_recentering=True needs a manifold (other than piazzi.Euclidean)")
    user_fun = fun
    if chart is None:
        x, shape = check_x0(x0)
    else:
        x, shape = chart.x0, chart.x0.shape
        if not moving:  # a moving chart evaluates fun at the point itself, for its gradient with respect to it
            fun = chart.wrap_fun(fun)
        callback = chart.wrap_callback(callback)
    lbfgs = issubclass(optimizer, torch.optim.LBFGS)
    eval_budget = 0  # read only for LBFGS
    if lbfgs:
        eval_budget = max_iter * 5 // 4 if max_eval is None else max_eval
        optimizer_options["max_iter"] = 1
    elif max_eval is not None:
        raise ValueError("max_eval applies to torch.optim.LBFGS only")
    param = x.reshape(shape).clone().requires_grad_(True)
    opt = optimizer([param], **optimizer_options)
    # (x, value, gradient, aux, gradient with respect to the point when the chart moves, else None)
    cache: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, object, torch.Tensor | None]] = []
    counts = {"fg": 0, "bad": 0}  # evaluations, and those with a non-finite value or gradient
    # [(x, value, aux)] of the best finite point; x is the point itself when the chart moves
    best: list[tuple[torch.Tensor, torch.Tensor, object]] = []
    user_errors: list[Exception] = []  # exceptions raised by fun, which must reach the caller

    def usable(value, grad):
        """Whether a point can be stepped from: a finite value and a finite gradient."""
        return math.isfinite(value.item()) and bool(torch.isfinite(grad).all())

    def evaluate():
        """``(x, value, gradient, aux)`` at the current point, from the cache if possible."""
        xv = param.detach()
        if not bool(torch.isfinite(xv).all()):
            # The optimiser computed a non-finite step (torch's line searches do, from an infinite value):
            # fun is not called there, and no evaluation is counted.
            counts["bad"] += 1
            nan = torch.full((), math.nan, dtype=xv.dtype, device=xv.device)
            return (xv.clone(), nan, torch.zeros_like(xv), None, None)
        for entry in cache:
            if torch.equal(entry[0], xv):
                return entry
        # fun gets a copy: the optimiser updates param in place, which would change any aux
        # (or anything else fun keeps) that is a view of x.
        ambient = None
        try:
            with torch.enable_grad():
                if moving:
                    assert isinstance(chart, FixedAnchor)  # moving implies it
                    point = chart.point(xv).detach().requires_grad_(True)
                    loss, aux = split_aux(user_fun(point), has_aux)
                    (ambient,) = torch.autograd.grad(loss, point)
                    ambient = ambient.detach()
                    grad = chart.pullback(xv, ambient)  # with respect to delta, through plus: no evaluation
                else:
                    xg = xv.clone().requires_grad_(True)
                    loss, aux = split_aux(fun(xg), has_aux)
                    (grad,) = torch.autograd.grad(loss, xg)
        except Exception as e:
            user_errors[:] = [e]  # raised by the user's function: never swallowed, see below
            raise
        loss, grad = loss.detach(), grad.detach()
        counts["bad"] += not usable(loss, grad)
        entry = (xv.clone(), loss, grad, detach_tree(aux), ambient)
        cache.append(entry)
        counts["fg"] += 1
        # The best point evaluated, ties going to the later one; costs no evaluation.
        if usable(entry[1], entry[2]) and (not best or entry[1].item() <= best[0][1].item()):
            where = point_of(entry[0]) if moving else entry[0]
            best[:] = [(where, entry[1], entry[3])]
        return entry

    def point_of(xv):
        """The point at the optimiser's variables ``xv`` in the current chart (moving charts only)."""
        assert isinstance(chart, FixedAnchor)
        with torch.no_grad():
            return chart.point(xv)

    def closure():
        _, loss, grad, _, _ = evaluate()
        if not usable(loss, grad):
            # A non-finite value (or gradient) is an uphill step to the optimiser. Returned as it is, NaN
            # compares false everywhere, so torch's strong Wolfe search picks low_pos = 1 for a one-element
            # bracket and raises an IndexError (torch/optim/lbfgs.py, _strong_wolfe), and +inf makes its cubic
            # interpolation return a NaN step (https://github.com/pytorch/pytorch/issues/207480; remove this
            # once fixed). A large finite value above the current one, with a zero gradient, makes it shrink.
            param.grad = torch.zeros_like(param)
            # (Clamped, so that it cannot overflow to inf in float32.)
            return (f + 10 * (f.abs() + 1)).clamp(max=torch.finfo(f.dtype).max)
        param.grad = grad.clone()  # the optimiser may modify it in place
        return loss

    def current():
        entry = evaluate()
        cache[:] = [entry]  # the optimisers never return to earlier points
        return entry[1:4]

    def recentre_chart():
        """Move the chart to the current point; ``delta`` restarts at zero, with the gradient pulled back there."""
        assert isinstance(chart, FixedAnchor)
        _, loss, _, aux_, ambient = cache[0]
        assert ambient is not None  # the current point was evaluated with its gradient with respect to the point
        chart.recentre(param.detach())
        with torch.no_grad():
            param.zero_()
        grad = chart.pullback(param.detach(), ambient)
        cache[:] = [(param.detach().clone(), loss, grad, aux_, ambient)]
        return grad

    def result(n_iter, converged, message, tol=None):
        # The best point evaluated, which for a non-monotone optimiser need not be the last one.
        # best is empty only if no evaluated point had a finite value and gradient (then the result is x0 itself).
        here = point_of(param.detach()) if moving else param.detach()
        bx, bf, baux = best[0] if best else (here, f, aux)
        # The stopping test was judged at the last iterate, not at the point returned: it vouches for the
        # returned point only if that is within the test's own tolerance (``tol``, in x) of the iterate.
        if converged and not torch.equal(bx, here) and (tol is None or distance(bx, here) > tol):
            converged, message = False, f"{message} at the last iterate, which is not the best point evaluated"
        checked = OptimizeResult(
            x=bx.clone(),
            fun=bf.clone(),
            aux=baux,
            n_iter=n_iter,
            n_fun_grad=counts["fg"],
            converged=converged,
            message=message,
            raw=opt,
            # The best point evaluated is also the lowest (finite value and gradient): x itself.
            recorded_best_x=None if not best else bx.clone(),
            recorded_best_fun=None if not best else bf.clone(),
        )
        return checked if chart is None or moving else chart.result(checked)

    def distance(a, b):
        """Max-norm of the step from ``b`` to ``a`` in the optimiser's variables (tangent ones if the chart moves)."""
        if not moving:
            return (a - b).abs().max().item()
        assert isinstance(chart, FixedAnchor)
        try:
            return chart.manifold.minus(a.reshape(-1), b.reshape(-1)).abs().max().item()
        except NotImplementedError:  # a manifold without minus: the distance is unknown
            return math.inf

    f, g, aux = current()
    if not usable(f, g):
        return result(0, False, "objective is not finite at x0")
    group = opt.param_groups[0]
    if lbfgs and g.abs().max().item() <= group["tolerance_grad"]:
        return result(0, True, "gradient below tolerance_grad")
    for it in range(max_iter):
        if lbfgs:
            if counts["fg"] >= eval_budget:
                return result(it, False, "max_eval reached")
            # LBFGS counts the (memoised) evaluation at the start of the step against max_eval.
            group["max_eval"] = eval_budget - counts["fg"] + 1
        x_old, f_old, aux_old, bad_before = param.detach().clone(), f, aux, counts["bad"]
        try:
            # torch's stubs type the closure as returning a float; optimisers accept a tensor loss.
            opt.step(cast(Any, closure))
        except Exception as e:
            if any(e is u for u in user_errors) or counts["bad"] == bad_before:
                # The user's function failed, or the optimiser failed with no non-finite point involved (a wrong
                # option, say): that is theirs to see, not a result.
                raise
            # The optimiser failed after meeting a non-finite point (torch's strong Wolfe search raises an
            # IndexError on NaN): end the run with the best point, not an exception.
            with torch.no_grad():
                param.copy_(x_old)
            return result(it, False, f"optimiser raised {type(e).__name__}: {e}")
        f, g, aux = current()
        if not usable(f, g):
            with torch.no_grad():
                param.copy_(x_old)  # keeps the optimiser in ``raw`` at a finite point; the result is the best one
            if callback is not None:
                callback(
                    IterationInfo(
                        it, x_old, f_old, f_old, aux_old, False, n_fun_grad=counts["fg"], best_fun=best[0][1].clone()
                    )
                )
            return result(it + 1, False, "non-finite value")
        step = (param.detach() - x_old).abs().max().item()
        if moving:
            g = recentre_chart()  # the next iteration starts at delta = 0 in a chart at the new point
        info = IterationInfo(
            it, param.detach().clone(), f, f_old, aux, True, n_fun_grad=counts["fg"], best_fun=best[0][1].clone()
        )
        stop = callback is not None and bool(callback(info))
        if lbfgs:
            # Upstream's tests; a zero step means the directional derivative was above
            # -tolerance_change, and LBFGS stopped without moving.
            if g.abs().max().item() <= group["tolerance_grad"]:
                return result(it + 1, True, "gradient below tolerance_grad")
            if counts["bad"] > bad_before and (
                step <= group["tolerance_change"] or abs(f.item() - f_old.item()) < group["tolerance_change"]
            ):
                # The line search met a non-finite point and gave up, or crept along its edge: a tiny step or
                # change there is no sign of a minimiser (left alone it would pass the tests below).
                return result(it + 1, False, "line search failed: non-finite value")
            if step <= group["tolerance_change"]:
                return result(it + 1, True, "step below tolerance_change", group["tolerance_change"])
            if abs(f.item() - f_old.item()) < group["tolerance_change"]:
                return result(it + 1, True, "change in value below tolerance_change")
        if step_tol is not None and step <= step_tol:
            return result(it + 1, True, "step below step_tol", step_tol)
        if stop:
            return result(it + 1, False, "stopped by callback")
    return result(max_iter, False, "max_iter reached")
