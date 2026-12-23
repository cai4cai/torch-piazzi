"""``piazzi``-style front end for PyPose's Gauss-Newton and Levenberg-Marquardt optimisers."""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any, cast

import pypose as pp
import torch
from torch import nn

from .._arguments import check_choice
from .._charts import ScaledVariables
from .._logging import logged_backend
from .._manifolds import SE3, SO3, Euclidean, Manifold, XScale
from .._results import Callback, IterationInfo, OptimizeResult
from .._stopping import rounding_noise
from .._tensors import detach_tree, split_aux

__all__ = ["least_squares"]

_SOLVERS = {"pinv": "PINV", "lstsq": "LSTSQ", "cholesky": "Cholesky", "cg": "CG"}
_STRATEGIES = {"constant": "Constant", "adaptive": "Adaptive", "trust_region": "TrustRegion"}


def _plain(x: torch.Tensor) -> torch.Tensor:
    """The stored numbers of ``x`` as a plain tensor (a ``LieTensor`` keeps them in a tensor subclass)."""
    return (x.tensor() if isinstance(x, pp.LieTensor) else x).detach()


def _parametrise(x0: torch.Tensor, manifold: Manifold | None, x_scale: XScale | None):
    """What PyPose optimises, and how to get the user's point back from it.

    Returns ``(start, to_point)``: PyPose's starting parameter (a plain tensor or a ``LieTensor``) and the map from
    that parameter to the point ``fun`` receives. A piazzi manifold is handed to PyPose's own Lie group types only
    where PyPose's update, ``X <- Exp(delta) X``, is the manifold's ``plus``; anything else raises, rather than being
    emulated.
    """
    if isinstance(x0, pp.LieTensor):
        if manifold is not None or x_scale is not None:
            raise ValueError(
                "manifold= and x_scale= require a plain Tensor x0; a LieTensor x0 already uses PyPose's retraction"
            )
        return x0.detach().clone(), lambda x: x
    if manifold is not None and type(manifold) is not Euclidean:
        if x_scale is not None:
            raise ValueError(
                "x_scale= combines with manifold= only for piazzi.Euclidean in piazzi.pypose.least_squares: "
                "PyPose has no scaling of its Lie group updates"
            )
        ltype, n = _lie_type(manifold)
        shape = x0.shape
        if x0.numel() != n * n:
            raise ValueError(f"x0 must have {n * n} entries for {type(manifold).__name__}, got shape {tuple(shape)}")
        start = manifold.project(x0.detach().reshape(n, n))
        pivot = getattr(manifold, "pivot", None)
        if pivot is None:
            return pp.from_matrix(start, ltype=ltype, check=False), lambda X: X.matrix().reshape(shape)
        # A pivot c makes the update X <- C Exp(delta) C^-1 X, with C the translation by c. PyPose optimises
        # Y = C^-1 X instead, whose own update Y <- Exp(delta) Y is then exactly that update of X = C Y. Composing
        # with a translation on the left only moves the translation column of the 4 x 4 matrix.
        shift = torch.zeros_like(start)
        shift[:3, 3] = pivot.to(dtype=start.dtype, device=start.device)
        return pp.from_matrix(start - shift, ltype=ltype, check=False), lambda Y: (Y.matrix() + shift).reshape(shape)
    if x_scale is None:
        return x0.detach().clone(), lambda x: x
    # On plain vectors x_scale is an exact change of variables, y = x / x_scale; see ScaledVariables.
    chart = ScaledVariables(x0, x_scale)
    return chart.x0.clone(), chart.point


def _lie_type(manifold: Manifold):
    """PyPose's Lie type for ``manifold`` and the size of its matrices, when PyPose's left update is its ``plus``."""
    if isinstance(manifold, SE3):
        if manifold.side != "left" or manifold.retraction != "exp":
            raise ValueError(
                "PyPose updates an SE(3) pose as Exp(delta) @ T, which is piazzi.SE3(side='left', retraction='exp') "
                "(with or without a pivot), or piazzi.pypose.SE3(pivot=...); "
                f"got side={manifold.side!r}, retraction={manifold.retraction!r}"
            )
        return pp.SE3_type, 4
    if isinstance(manifold, SO3):
        if manifold.side != "left":
            raise ValueError(
                "PyPose updates a rotation as Exp(delta) @ R, which is piazzi.SO3(side='left') or piazzi.pypose.SO3(); "
                "got side='right'"
            )
        return pp.SO3_type, 3
    raise ValueError(
        f"piazzi.pypose.least_squares supports manifold=piazzi.SE3 and piazzi.SO3 (as PyPose LieTensors) and "
        f"piazzi.Euclidean, got {type(manifold).__name__}"
    )


class _Residual(nn.Module):
    """PyPose model wrapping ``fun``, which counts and memoises evaluations.

    PyPose's ``step`` evaluates the model at the current point to get the residuals, again
    inside the Jacobian computation, and again for the loss it compares with, so a
    plain evaluation at an already evaluated point is returned from a one-entry memo. An
    evaluation with gradients enabled is the Jacobian's (PyPose runs plain ones under
    ``torch.no_grad``) and always runs.
    """

    def __init__(self, fun: Callable, x0: torch.Tensor, has_aux: bool, to_point: Callable):
        super().__init__()
        self.fun, self.has_aux, self.to_point = fun, has_aux, to_point
        self.x = pp.Parameter(x0.detach().clone()) if isinstance(x0, pp.LieTensor) else nn.Parameter(x0.clone())
        self.n_fun = self.n_system = 0
        self.memo: tuple[torch.Tensor, torch.Tensor, Any] | None = None  # (x, r, aux) of the last plain evaluation

    def forward(self, _=None):
        if torch.is_grad_enabled():
            self.n_system += 1
            r, aux = split_aux(self.fun(self.to_point(self.x)), self.has_aux)
            return self._flat(r)
        key = _plain(self.x)
        if self.memo is not None and torch.equal(self.memo[0], key):
            return self.memo[1]
        self.n_fun += 1
        r, aux = split_aux(self.fun(self.to_point(self.x.detach().clone())), self.has_aux)
        r = self._flat(r).detach().clone()  # fun may reuse its output buffer
        self.memo = (key.clone(), r, detach_tree(aux))
        return r

    @staticmethod
    def _flat(r):
        return (r.tensor() if isinstance(r, pp.LieTensor) else r).reshape(-1)  # keeps the graph


class _RecordingSolver(nn.Module):
    """Wraps a PyPose linear solver, recording what the wrapper needs to judge a step.

    A failure is recorded (with its cause) and answered with a zero step: PyPose's Levenberg-Marquardt
    catches solver exceptions and prints them, and a zero step makes it stop the iteration the same way.
    ``grad_zero`` records that the Jacobian or the gradient ``J^T r`` was exactly zero, which for a nonzero cost
    usually means ``fun`` is not differentiable with respect to ``x``.
    """

    def __init__(self, solver):
        super().__init__()
        self.solver, self.failed, self.grad_zero = solver, "", False

    def reset(self):
        self.failed, self.grad_zero = "", False

    def forward(self, A, b, *args, **kwargs):
        # Gauss-Newton solves J d = -r (A is J); Levenberg-Marquardt solves (J^T J + damping) d = -J^T r.
        self.grad_zero = not bool(A.any()) or not bool(b.any())
        try:
            return self.solver(A, b, *args, **kwargs)
        except Exception as e:
            self.failed = f"{type(e).__name__}: {e}"
            return torch.zeros_like(b)


def _make(table: dict[str, str], module, kind: str, spec, options: dict | None):
    if spec is None or not isinstance(spec, str):
        if options:
            raise ValueError(f"{kind}_options only apply when {kind} is given by name")
        return spec
    key = spec.lower()
    if key not in table:
        raise ValueError(f"{kind} must be one of {sorted(table)} or a PyPose {kind} object, got {spec!r}")
    return getattr(module, table[key])(**(options or {}))


@logged_backend("pypose")
def least_squares(
    fun: Callable,
    x0: torch.Tensor,
    *,
    method: str = "lm",
    solver: str | Callable | None = None,
    strategy: str | Any | None = None,
    solver_options: dict | None = None,
    strategy_options: dict | None = None,
    reject: int | None = None,
    vectorize: bool = True,
    has_aux: bool = False,
    manifold: Manifold | None = None,
    x_scale: XScale | None = None,
    max_iter: int = 100,
    step_tol: float = 1e-5,
    callback: Callback | None = None,
    verbose: bool | int = False,  # its table is printed by logged_backend
) -> OptimizeResult:
    """Minimise a sum of squared residuals with PyPose's Gauss-Newton or Levenberg-Marquardt.

    Runs ``pypose.optim.GaussNewton`` (``method="gn"``) or
    ``pypose.optim.LevenbergMarquardt`` (``method="lm"``) on ``fun``, minimising
    ``0.5 * sum(r^2)`` with ``r = fun(x)``, the cost :func:`piazzi.least_squares` uses (PyPose's own
    loss is twice that). ``fun`` runs in the dtype and on the device of ``x0``, and so do PyPose's
    linear solves: unlike :func:`piazzi.gauss_newton`, which solves in float64 on the CPU, a float32
    ``x0`` is solved in float32.

    The wrapper follows piazzi's conventions, not PyPose's: ``x0``, the point ``fun`` receives,
    ``info.x`` and ``result.x`` are plain tensors in the stored form of the point (a ``(4, 4)``
    matrix for a pose), and the manifold is given as ``manifold=``. PyPose then applies its own
    updates:

    - with no manifold (or :class:`piazzi.Euclidean`), ``x`` is a plain tensor updated by addition;
    - with ``manifold=piazzi.SE3(side="left", retraction="exp")`` (with or without a ``pivot``) or
      ``piazzi.SO3(side="left")``,
      ``x0`` is moved onto the manifold with ``manifold.project`` and converted to a PyPose
      ``LieTensor`` (``pypose.SE3`` or ``pypose.SO3``, stored as a translation and a quaternion),
      which PyPose updates on the left, ``X <- Exp(delta) X``. That update is exactly the
      manifold's ``plus``. ``fun`` receives ``X.matrix()``, rebuilt from the quaternion, so it can
      differ from ``x0`` by rounding. With a ``pivot`` ``c``, PyPose optimises ``Y = C^-1 X``, with
      ``C`` the translation by ``c``, and ``fun`` receives ``X = C Y``: PyPose's update of ``Y`` is
      then the pivoted update ``X <- C Exp(delta) C^-1 X``. Other settings of :class:`piazzi.SE3` and
      :class:`piazzi.SO3` (the default ``side="right"``, ``retraction="decoupled"``) and other
      manifolds raise :class:`ValueError`: PyPose has no update for them;
    - with ``x_scale`` (and no manifold), PyPose works in ``y = x / x_scale``, an exact change of
      variables: ``fun`` receives ``x0 + x_scale * (y - y0)``. ``x_scale`` does not combine with a
      Lie group manifold, since PyPose cannot scale its updates.

    ``x0`` can also be a ``pypose.LieTensor``, without ``manifold`` or ``x_scale``: ``fun`` then
    receives a ``LieTensor`` and the result ``x`` is one, as in PyPose.

    PyPose has no stopping rules: its ``step`` takes one step and returns the loss. The wrapper
    runs up to ``max_iter`` steps and applies piazzi's rules to the loss each returns:

    - an iteration whose cost is below the previous one is accepted. The run converges when the
      step is below ``step_tol`` (max-norm, relative to ``max|x|``, or ``max|y|`` with ``x_scale``;
      absolute in the tangent space for a Lie group) and the cost fell by less than ``step_tol``
      times itself (a heavily damped step is small without being near a minimiser), or when the
      cost is exactly zero;
    - an iteration whose cost is not below the previous one is rejected (the previous point is
      restored), and the run converges if the step is below ``max(step_tol, sqrt(eps))`` (what the cost can
      resolve; ``eps`` is the machine epsilon of the dtype) and the cost rose by no
      more than rounding noise (``8 * eps * cost``), or if ``x`` moved by no more than
      ``8 * eps * max|x|``. Any other such step ends
      the run unconverged: Gauss-Newton takes full steps without a line search and can
      diverge, and Levenberg-Marquardt stops there after ``reject`` rejected trials. The run
      then returns the best point it accepted;
    - a non-finite cost ends the run unconverged, at the previous point.

    Evaluations are counted by the wrapper. PyPose evaluates the model at the current point for the
    residuals, inside the Jacobian computation and for its loss; plain evaluations at a point
    already evaluated are answered from a one-entry memo, so each trial point costs one
    ``n_fun`` and each iteration one ``n_system`` (the residuals and their Jacobian), plus one
    ``n_fun`` for ``x0`` at the start. The Jacobian evaluation is not memoised and repeats the
    residuals at its point, as PyPose's does. Levenberg-Marquardt counts every rejected trial in
    ``n_fun``. PyPose's reverse-mode ``jacobian`` needs ``fun`` to be differentiable by
    :mod:`torch.autograd`.

    Args:
        fun (Callable): ``fun(x) -> r``, or ``(r, aux)`` with ``has_aux=True``, where ``r`` is a
            tensor of residuals of any shape and ``x`` has the type and shape of ``x0``. ``fun``
            is called with a copy of the point (and with the parameter itself while PyPose
            differentiates, so it must not modify ``x`` in place).
        x0 (Tensor): starting point, a floating-point tensor of any shape (``(4, 4)`` or ``(16,)``
            for :class:`piazzi.SE3`, ``(3, 3)`` or ``(9,)`` for :class:`piazzi.SO3`), or a
            ``pypose.LieTensor``.

    Keyword Args:
        method (str, optional): ``"gn"`` or ``"lm"``. Default: ``"lm"``
        solver (str or Callable, optional): the linear solver for the normal equations: ``"pinv"``,
            ``"lstsq"``, ``"cholesky"`` or ``"cg"``, or a PyPose solver such as
            ``pypose.optim.solver.PCG``. Default: PyPose's: ``"pinv"`` for ``"gn"``,
            ``"cholesky"`` for ``"lm"``
        strategy (str or Any, optional): ``"lm"`` only: the damping strategy, ``"constant"``,
            ``"adaptive"`` or ``"trust_region"``, or a PyPose strategy object. Default: PyPose's
            ``"trust_region"``
        solver_options (dict, optional): constructor arguments of the solver chosen by name.
            Default: ``None``
        strategy_options (dict, optional): constructor arguments of the strategy chosen by name,
            for example ``{"damping": 1e-3}``. Default: ``None``
        reject (int, optional): ``"lm"`` only: how many unsuccessful trial steps PyPose tries in
            one iteration before it accepts a worse one (which the wrapper then undoes).
            Default: PyPose's ``16``
        vectorize (bool, optional): whether PyPose vectorises its Jacobian computation.
            Default: ``True``
        has_aux (bool, optional): whether ``fun`` also returns an auxiliary output (any tree of
            tensors), returned detached in ``result.aux`` and ``info.aux``. Default: ``False``
        manifold (Manifold, optional): :class:`piazzi.SE3` with ``side="left"`` and
            ``retraction="exp"`` (any ``pivot``), :class:`piazzi.SO3` with ``side="left"`` (which
            :class:`piazzi.pypose.SE3` and :class:`piazzi.pypose.SO3` build), or
            :class:`piazzi.Euclidean`; see above. Default: ``None``
        x_scale (float or Tensor, optional): the characteristic size of each variable, as in
            :func:`piazzi.least_squares`: a positive float, or a tensor of shape ``(n,)`` with
            ``n`` the size of ``x0``. Not with a Lie group manifold. Default: ``None``
        max_iter (int, optional): maximum number of PyPose steps. Default: ``100``
        step_tol (float, optional): convergence tolerance on the size of an accepted step, relative to
            ``max|x|`` (``max|y|`` with ``x_scale``; absolute in the tangent space of a Lie group).
            Default: ``1e-5``
        callback (Callable, optional): called after every iteration, accepted or not, with an
            :class:`piazzi.IterationInfo`; returning ``True`` stops the run. Default: ``None``
        verbose (bool or int, optional): print a table of the run's progress with
            :func:`piazzi.print_progress` before calling ``callback``: ``True`` prints every
            iteration and an integer ``k`` every ``k``-th one. Default: ``False``

    Returns:
        OptimizeResult: ``x`` with the type, shape, dtype and device of ``x0``, and ``fun`` the
        cost. ``n_fun_grad`` is always ``0``. ``raw`` is the PyPose optimiser.

    See Also:
        - :func:`piazzi.least_squares`: the native solver with the same calling convention.
        - :func:`piazzi.levenberg_marquardt`: the native Levenberg-Marquardt.

    Example::

        >>> t = torch.linspace(0, 4, 40, dtype=torch.float64)
        >>> y = 2.5 * torch.exp(-1.3 * t)
        >>> x0 = torch.tensor([1.0, 0.5], dtype=torch.float64)
        >>> res = piazzi.pypose.least_squares(lambda p: p[0] * torch.exp(-p[1] * t) - y, x0)
        >>> res.x
        tensor([2.5000, 1.3000], dtype=torch.float64)
    """
    if not isinstance(x0, torch.Tensor) or not x0.is_floating_point():
        raise TypeError("x0 must be a floating-point tensor")
    method = method.lower()
    check_choice("method", method, ("gn", "lm"))
    if method == "gn" and (strategy is not None or strategy_options or reject is not None):
        raise ValueError("strategy, strategy_options and reject apply to method='lm' only")
    if max_iter < 0:
        raise ValueError("max_iter must be non-negative")
    x0, to_point = _parametrise(x0, manifold, x_scale)

    pp_solver = _make(_SOLVERS, pp.optim.solver, "solver", solver, solver_options)
    if pp_solver is None:  # PyPose's default: PINV for Gauss-Newton, Cholesky for Levenberg-Marquardt
        pp_solver = pp.optim.solver.PINV() if method == "gn" else pp.optim.solver.Cholesky()
    pp_solver = _RecordingSolver(pp_solver)
    model = _Residual(fun, x0, has_aux, to_point)
    if method == "gn":
        reject = 0
        opt = pp.optim.GaussNewton(model, solver=pp_solver, vectorize=vectorize)
    else:
        pp_strategy = _make(_STRATEGIES, pp.optim.strategy, "strategy", strategy, strategy_options)
        reject = 16 if reject is None else reject
        opt = pp.optim.LevenbergMarquardt(
            model, solver=pp_solver, strategy=pp_strategy, reject=reject, vectorize=vectorize
        )

    is_lie = isinstance(x0, pp.LieTensor)
    eps = torch.finfo(x0.dtype).eps

    def current():
        return model.x.detach().clone()

    def point():
        """The user's point at the current parameter: a copy, so that nothing aliases the parameter."""
        with torch.no_grad():
            return to_point(current()).clone()

    def result(cost_t, aux, n_iter, converged, message):
        return _result(model, opt, cost_t, aux, n_iter, converged, message, point())

    def tangent_step(x_new, x_old):
        if is_lie:
            return (x_new @ x_old.Inv()).Log().tensor().abs().max().item()
        return (x_new - x_old).abs().max().item()

    with torch.no_grad():
        r0 = model()  # the residuals at x0, memoised: PyPose's first step reuses them
    assert model.memo is not None  # set by the evaluation above
    aux = model.memo[2]
    cost_t = 0.5 * r0.square().sum()
    cost = float(cost_t)
    n_iter, converged, message = 0, False, f"reached max_iter={max_iter}"
    if not math.isfinite(cost):
        return result(cost_t, aux, 0, False, "the cost at x0 is not finite")
    if cost == 0.0:
        return result(cost_t, aux, 0, True, "the cost is zero")

    for it in range(max_iter):
        x_old, cost_old, cost_old_t, aux_old = current(), cost, cost_t, aux
        pp_solver.reset()
        loss = opt.step(None)
        solver_failed = pp_solver.failed
        cost_t = (0.5 * torch.as_tensor(loss)).detach().clone()  # PyPose's stubs say float; it is a tensor
        cost = float(cost_t)
        x_new = current()
        n_iter = it + 1
        noise = rounding_noise(cost_old, x0.dtype)
        step = tangent_step(x_new, x_old) if math.isfinite(cost) else math.inf
        # Relative to the scale of x (a tangent step on a LieTensor is already scale free).
        scale = 1.0 if is_lie else max(float(x_old.abs().max()), float(x_new.abs().max()))
        small = step < step_tol * (step_tol + scale)
        # A step that did not lower the cost is at a minimiser when it is below what the cost can resolve:
        # the cost is flat to rounding in x to about sqrt(eps), which in float32 is above step_tol.
        unmoved = step <= 8 * eps * scale  # x barely moved: any change of the cost is rounding
        resolved = step < max(step_tol, math.sqrt(eps)) * (step_tol + scale)
        if not math.isfinite(cost):
            accepted, stop, converged, message = False, True, False, "the cost became non-finite"
        elif cost < cost_old:
            accepted, stop = True, False
            if model.memo is None or not torch.equal(model.memo[0], _plain(x_new)):
                with torch.no_grad():
                    model()  # not the last point evaluated (PyPose's undo drifted): evaluate it, counted
            aux = model.memo[2]
            # A small step must also lower the cost by little: a heavily damped step is small far from a minimiser.
            if cost == 0.0:
                stop, converged, message = True, True, "the cost is zero"
            elif small and cost_old - cost <= max(noise, step_tol * cost_old):
                stop, converged, message = True, True, "the step is below step_tol"
        elif ((resolved and cost <= cost_old + noise) or unmoved) and not solver_failed and not pp_solver.grad_zero:
            # No measurable decrease from a small step: a minimiser to working precision. Keep the previous point.
            accepted, stop, converged, message = False, True, True, "the step is below step_tol, with no decrease"
        else:
            accepted, stop, converged = False, True, False
            if solver_failed:
                message = f"PyPose's linear solver failed ({solver_failed})"
            elif pp_solver.grad_zero:
                message = "the gradient J^T r is exactly zero at a nonzero cost: is fun differentiable in x?"
            else:
                message = "PyPose's step did not decrease the cost" + (
                    f" after {reject} trial steps" if method == "lm" else " (no line search in Gauss-Newton)"
                )
        if not accepted:  # undo the step exactly (PyPose's own undo is only up to rounding)
            with torch.no_grad():
                model.x.copy_(x_old)
            if hasattr(opt, "loss"):
                cast(Any, opt).loss = 2 * cost_old_t  # PyPose's stubs infer int from its initial value
            cost, cost_t, aux = cost_old, cost_old_t, aux_old
        if callback is not None:
            info = IterationInfo(
                it, point(), cost_t.clone(), cost_old_t.clone(), aux, accepted, 0, model.n_fun, model.n_system
            )
            if callback(info):
                message = message if stop else "stopped by the callback"
                stop = True
        if stop:
            break
    return result(cost_t, aux, n_iter, converged, message)


def _result(model, opt, cost_t, aux, n_iter, converged, message, x):
    return OptimizeResult(
        x=x,
        fun=cost_t,
        aux=aux,
        n_iter=n_iter,
        n_fun_grad=0,
        n_fun=model.n_fun,
        n_system=model.n_system,
        converged=converged,
        message=message,
        raw=opt,
    )
