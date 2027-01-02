"""Batched scalar minimisation: many independent problems, each with its own ``lbfgs``, ``bfgs`` or ``hzcg``.

Each problem runs its own copy of the solver, written as a generator of evaluation requests (:mod:`piazzi._requests`),
with its own line search, curvature history, stopping rules, counts and message. The driver,
:class:`piazzi._batch_driver.BatchDriver`, groups the pending requests of a round by kind and answers each group with
one call of the user's batched function on just those rows. The gradient of a call comes from one reverse-mode pass on
the sum of its losses, which relies on the rows being independent. A call of Armijo trials keeps its graph, and the rows
that accept their trial get their gradients from one backward through it before the next call (deferred gradients).
With ``vectorised``, ``lbfgs`` (with or without bounds), ``bfgs`` and ``hzcg`` with any of their line searches run
instead in vectorised phases (:class:`piazzi._lbfgs.QuasiNewtonPhases`, :class:`piazzi._hzcg.ConjugateGradientPhases`),
on the same driver.
"""

from __future__ import annotations

import inspect
from collections.abc import Callable, Sequence
from typing import Any

import torch

from ._batch import _slice_tree
from ._batch_driver import BatchDriver, Deferred, ScalarReply
from ._batched import (
    PHASES_MIN_BATCH,
    BatchedOptimizeResult,
    _bounds_of_problems,
    _check_losses,
    _from_columns,
    _not_called,
    _ProblemScales,
    _scales_of_problems,
    _solve_batch,
    _start_batch,
    _value_losses,
)
from ._bounds import bound_rows
from ._evaluation import tangent_leaf
from ._hzcg import ConjugateGradientPhases, hzcg
from ._lbfgs import QuasiNewtonPhases, bfgs, lbfgs
from ._logging import log_batch_path, log_batch_result, new_run, silence
from ._manifolds import Manifold, XScale, scaled_manifold
from ._progress import ProgressHandler
from ._requests import FUN_GRAD, TRIAL, VALUE, requests_of
from ._results import Callback
from ._tensors import detach_tree, split_aux, transfer

__all__ = ["BATCHED_MINIMIZE_METHODS", "minimize_batched"]

# The most variables per problem with which vectorised="auto" runs problems with bounds in vectorised phases: for larger
# ones the generators are faster (see the batched-runs guide).
PHASES_MAX_BOUNDED = 4000

#: The methods of :func:`piazzi.minimize_batched`.
BATCHED_MINIMIZE_METHODS = ("lbfgs", "bfgs", "hzcg")
_SOLVERS = {"lbfgs": lbfgs, "bfgs": bfgs, "hzcg": hzcg}


class _ScalarAnswer:
    """The answers of a batched minimisation: values and gradients, trials with deferred gradients, and value_fun.

    ``fun`` and ``value_fun`` run on the device of ``x0``; the losses, gradients and auxiliary outputs of a call are
    split into one reply per row, the losses and gradients moved to ``state_device`` (where the problems' states are)
    in one transfer each. The gradient is taken with respect to the points, or on a manifold with respect to tangent
    steps from them (zero) through one batched ``plus`` (:func:`~piazzi._evaluation.tangent_leaf`, as single runs),
    and multiplied by each problem's ``x_scale``: the gradient in the scaled coordinates that each problem's solver
    works in.
    """

    def __init__(
        self,
        fun: Callable,
        value_fun: Callable | None,
        *,
        has_aux: bool,
        manifold: Manifold | None,
        shape: torch.Size,
        scales: _ProblemScales | None,
        state_device: torch.device,
    ):
        self.fun = fun
        self.value_fun = value_fun
        self.has_aux = has_aux
        self.manifold = manifold
        self.shape = shape
        self.scales = scales
        self.state_device = state_device

    def _gradients(self, grad: torch.Tensor, scale: torch.Tensor | None) -> torch.Tensor:
        g = grad.detach().reshape(grad.shape[0], -1)
        if scale is not None:
            g = g * transfer(scale, g.device, g.dtype)  # a scalar, (n,) shared, or (k, n) for the call's problems
        return g.to(self.state_device, copy=True)

    def _aux_rows(self, aux: Any, k: int) -> list[Any] | None:
        if not self.has_aux:
            return None
        aux = detach_tree(aux)
        return [_slice_tree(aux, i, k) for i in range(k)]

    def __call__(self, kind: str, x: torch.Tensor, chunk_args: tuple) -> tuple[ScalarReply, Deferred | None]:
        k = x.shape[0]
        user_args, scale = (chunk_args, None) if self.scales is None else self.scales.split(chunk_args)
        if kind == VALUE:
            assert self.value_fun is not None  # a value request is only made with a value_fun
            with torch.no_grad():
                return ScalarReply(VALUE, _value_losses(self.value_fun(x, *user_args), k, self.state_device)), None
        assert kind in (FUN_GRAD, TRIAL), kind
        with torch.enable_grad():
            var, point = tangent_leaf(x, self.manifold, self.shape, k)
            loss, aux = split_aux(self.fun(point, *user_args), self.has_aux)
            loss = _check_losses(loss, k, "fun")
            grad = torch.autograd.grad(loss.sum(), var)[0] if kind == FUN_GRAD else None
        # Copied: the losses stay in their dtype, on the side of the problems' states, and a function may reuse its
        # output buffer.
        losses = loss.detach().to(self.state_device, copy=True)
        auxes = self._aux_rows(aux, k)
        if grad is not None:
            return ScalarReply(FUN_GRAD, losses, self._gradients(grad, scale), auxes), None
        call = object()  # marks the trials of this call: their gradients come from its graph, before the next call

        def deferred(handles: list[Any]) -> torch.Tensor:
            if any(handle[0] is not call for handle in handles):
                raise RuntimeError("a gradient request must come right after its trial, in the same call")
            positions = [handle[1] for handle in handles]
            with torch.enable_grad():
                (grad,) = torch.autograd.grad(loss[positions].sum(), var)
            per_problem = self.scales is not None and self.scales.per_problem
            row_scale = scale[positions] if per_problem and scale is not None else scale
            return self._gradients(grad[positions], row_scale)

        return ScalarReply(TRIAL, losses, None, auxes, call), deferred


def minimize_batched(
    fun: Callable,
    x0: torch.Tensor,
    method: str = "lbfgs",
    *,
    args: Sequence = (),
    has_aux: bool = False,
    manifold: Manifold | None = None,
    x_scale: XScale | None = None,
    bounds: Any = None,
    callback: Callback | None = None,
    verbose: bool | int = False,
    max_batch: int | None = None,
    state_device: str | torch.device = "cpu",
    vectorised: bool | str = "auto",
    options: dict[str, Any] | None = None,
) -> BatchedOptimizeResult:
    """Minimise many independent scalar functions in batched calls, each with its own solver state.

    :func:`piazzi.minimize` for ``B`` independent problems at once: problem ``i`` minimises row ``i`` of
    ``fun(x, *args)`` from ``x0[i]`` with its own copy of the method (:func:`piazzi.lbfgs`, :func:`piazzi.bfgs` or
    :func:`piazzi.hzcg`): its own line search, curvature history or conjugate direction, stopping rules, evaluation
    counts and message, as if it were solved alone. A problem that has stopped is never evaluated again, and no
    problem's progress waits for another's: each round, the problems that need a value and gradient are evaluated by
    one call of ``fun`` on just their rows, those that need a value alone (a ``value_fun`` in ``options``) by one call
    of ``value_fun``.

    The gradients of a call come from one reverse-mode pass on the sum of its losses, which gives each row its own
    gradient because the rows are independent. With an Armijo search (``line_search="armijo"``, ``"gll"`` or
    ``"zh_average"`` of :func:`piazzi.lbfgs` and :func:`piazzi.bfgs`, without ``value_fun``), each trial is evaluated
    with its autograd graph kept, and the problems of the call that accept their trial get their gradients from one
    backward through the call's graph, which is then let go, before the next call. A backward for some of the rows of
    a call costs about as much as one for all of them: when most rows reject their trials, the deferred gradients save
    less than in single runs. Each accepted trial still counts one ``n_fun_grad`` and each rejected one ``n_fun``, as
    alone.

    Each problem's solver state (its point, loss, gradient, curvature history, bounds and scales) is kept on
    ``state_device``, the CPU by default, in the dtype of ``x0``; the points of a call move to the device of ``x0`` in
    one transfer, and its losses and gradients come back in one transfer each. Each problem's solver reads its own
    small tensors one at a time to decide (accept a trial, update its history, stop): on the CPU these reads never wait
    on an accelerator, which is faster than keeping the state on the device of ``x0`` in the cases measured (see the
    user guide). A problem may differ
    from its single-problem run in the last bits (a batched kernel can round differently from one point at a time),
    and its path can then diverge near a tolerance: compare batched and single runs to a tolerance, and rate-based
    sweeps by their failure rates.

    Args:
        fun (Callable): ``fun(x, *args) -> loss``, or ``(loss, aux)`` with ``has_aux=True``, for a batch ``x`` of
            shape ``(k, *shape)``: ``loss`` of shape ``(k,)``, differentiable with respect to ``x``, and every tensor
            of ``aux`` with a leading dimension of size ``k``. ``k`` changes from call to call. Rows must be
            independent: ``loss[j]`` depends only on row ``j`` of ``x`` and of ``args``, and nothing may be cached by
            position between calls. A function of one problem becomes one of a batch with :func:`torch.func.vmap`.
        x0 (Tensor): the starting points, of shape ``(B, *shape)``: one problem per row.
        method (str, optional): ``"lbfgs"``, ``"bfgs"`` or ``"hzcg"``. Default: ``"lbfgs"``

    Keyword Args:
        args (tuple, optional): per-problem data, tensors (or nested containers of tensors) with a leading dimension
            of size ``B``, passed to ``fun`` (and ``value_fun``) with the rows of the problems in the call, in the
            same order as ``x``. Data shared by all problems belongs in a closure. A caller that needs each row's
            problem number passes ``torch.arange(B)`` here. Default: ``()``
        has_aux (bool, optional): whether ``fun`` also returns an auxiliary output. Default: ``False``
        manifold (Manifold, optional): keeps each problem's ``x`` on a manifold; the gradients of a call are taken
            through one batched ``plus`` (see :class:`piazzi.Manifold`). Default: ``None``
        x_scale (float or Tensor, optional): the characteristic size of each variable (each tangent coordinate on a
            manifold), as in :func:`piazzi.lbfgs`: a float, a tensor (or sequence) of shape ``(n,)`` shared by all
            problems, or a tensor (or nested sequence) of shape ``(B, n)``, one row per problem. Default: ``None``
        bounds (tuple or Tensor, optional): the box of :func:`piazzi.lbfgs` (L-BFGS-B), shared or per problem, in the
            forms of :func:`piazzi.least_squares_system_batched`: ``(lb, ub)``, each a float, a tensor of shape
            ``shape`` or of shape ``(B, *shape)``; a tensor of ``(min, max)`` rows, ``(n, 2)`` or ``(B, n, 2)``; or an
            object with ``lb`` and ``ub``. Default: ``None``
        callback (Callable, optional): ``callback(info)``, called after every iteration of each problem with its own
            :class:`piazzi.IterationInfo` (its iteration and counts), whose ``problem`` is the problem's row of ``x0``;
            returning ``True`` stops that problem alone (``"stopped by callback"``). Default: ``None``
        verbose (bool or int, optional): print each problem's iterations (every ``k``-th with an integer ``k``) with
            :func:`piazzi.print_progress`, one header for the batch and the problem's row of ``x0`` in a first
            column, before ``callback``. Default: ``False``
        max_batch (int, optional): the most points in one call of ``fun`` or ``value_fun``: a larger group is split
            into several calls. ``None`` puts every pending problem of a kind in one call. Default: ``None``
        state_device (str or torch.device, optional): where each problem's solver state is kept, apart from the device
            of ``x0`` where ``fun`` runs. It must support the dtype of ``x0`` (MPS has no float64).
            Default: ``"cpu"``
        vectorised (bool or str, optional): whether ``method="lbfgs"``, ``"bfgs"`` or ``"hzcg"`` (with any line search)
            runs in vectorised phases: the problems at the same stage advance together in tensor operations (the
            directions from each problem's own curvature pairs, inverse Hessian or conjugate update, the trial steps,
            the line-search tests, the curvature updates and the stopping tests; the rules of the Hager-Zhang and
            strong Wolfe searches run per problem on numbers), with the rules of a single run and the same
            evaluations. This removes most of the per-problem Python work, which matters when
            the evaluations are cheap. The phases cover runs with or without ``bounds``, without ``callback``,
            ``verbose``, ``has_aux`` or ``value_fun``, with a shared ``manifold`` and ``x_scale`` and the state on the
            CPU; ``True`` refuses any other run, ``"auto"`` uses the phases for such a run of at least 16 problems (with
            ``bounds``, of at most 4,000 variables each: the phases are slower for larger ones), and ``False`` never
            does.
            Default: ``"auto"``
        options (dict, optional): the keyword arguments of the method's solver (``max_iter``, ``line_search``,
            ``history_size``, ``gtol``, ...), applied to every problem. ``value_fun``, if given, is batched like
            ``fun``: ``value_fun(x, *args) -> loss`` of shape ``(k,)``. Default: ``None``

    Returns:
        BatchedOptimizeResult: the result of each problem, stacked.

    See Also:
        - :func:`piazzi.minimize`: one problem.
        - :func:`piazzi.lbfgs`, :func:`piazzi.bfgs` and :func:`piazzi.hzcg`: the solvers each problem runs, which
          document the options.
        - :func:`piazzi.least_squares_batched`: the same for least-squares problems.

    Example::

        >>> targets = torch.tensor([[1.0, 2.0], [-1.0, 0.5], [3.0, -2.0]], dtype=torch.float64)
        >>> def fun(x, target):
        ...     return ((x - target) ** 2).sum(-1) + 0.1 * (x**4).sum(-1)
        >>> res = piazzi.minimize_batched(fun, torch.zeros(3, 2, dtype=torch.float64), args=(targets,))
        >>> res.converged
        tensor([True, True, True])
        >>> res.n_fun_grad.tolist() == [res.row(i).n_fun_grad for i in range(3)]
        True
    """
    if method not in BATCHED_MINIMIZE_METHODS:
        raise ValueError(f"method must be one of {BATCHED_MINIMIZE_METHODS} in a batched run, not {method!r}")
    options = dict(options or {})
    for name in ("fun", "x0", "args", "has_aux", "manifold", "x_scale", "bounds", "callback", "verbose"):
        if name in options:
            raise TypeError(f"pass {name} as an argument of minimize_batched, not in options")
    value_fun = options.pop("value_fun", None)
    if value_fun is not None and method == "hzcg":
        raise ValueError("hzcg does not take a value_fun")
    if bounds is not None and method != "lbfgs":
        raise ValueError(f"bounds need method='lbfgs' (L-BFGS-B), not {method!r}")
    progress, args, state_device = _start_batch(x0, args, max_batch, callback, verbose, state_device)
    batch, shape = x0.shape[0], x0.shape[1:]
    # Per-problem scales go to each problem's solver, which builds its own scaled manifold as a single run does, and
    # travel with args (as their last entry) so that a call's gradients are rescaled with its problems' scales.
    scales = None if x_scale is None else _scales_of_problems(x_scale, manifold, batch, state_device)
    if scales is not None:
        args = scales.with_args(args)
    problem_bounds = _bounds_of_problems(bounds, batch, shape, state_device)
    if value_fun is not None:
        options["value_fun"] = _not_called

    def row_options(i: int) -> dict[str, Any]:
        row: dict[str, Any] = {"x_scale": None if scales is None else scales.rows[i]}
        if bounds is not None:
            row["bounds"] = problem_bounds[i]
        return row

    if not (isinstance(vectorised, bool) or vectorised == "auto"):  # not 1 or 0, which equal True and False
        raise ValueError(f"vectorised must be True, False or 'auto', not {vectorised!r}")
    settings = _settings(method, options)
    reason = _not_in_phases(method, callback, progress, has_aux, value_fun, scales, state_device, settings)
    if vectorised is True and reason is not None:
        raise ValueError(f"vectorised=True: the vectorised phases do not cover this run ({reason})")
    large = bounds is not None and shape.numel() > PHASES_MAX_BOUNDED
    in_phases = reason is None and (
        vectorised is True or (vectorised == "auto" and batch >= PHASES_MIN_BATCH and not large)
    )
    answer = _ScalarAnswer(
        fun,
        value_fun,
        has_aux=has_aux,
        manifold=manifold,
        shape=shape,
        scales=scales,
        state_device=state_device,
    )
    run_id = new_run()
    log_batch_path(method, batch, in_phases, reason, run_id)
    if in_phases:
        row_scale = None if scales is None else scales.rows[0]
        result = _in_phases(
            method,
            x0,
            answer,
            manifold,
            row_scale,
            None if bounds is None else problem_bounds,
            args,
            max_batch,
            options,
            settings,
            run_id,
        )
    else:
        result = _solve_batch(
            _SOLVERS[method],
            x0,
            answer,
            row_options,
            args=args,
            callback=callback,
            verbose=progress or False,
            max_batch=max_batch,
            state_device=state_device,
            run_id=run_id,
            has_aux=has_aux,
            manifold=manifold,
            **options,
        )
    log_batch_result(method, result.converged, run_id)
    return result


# The vectorised phases of each method that has them.
_PHASES: dict[str, type[QuasiNewtonPhases] | type[ConjugateGradientPhases]] = {
    "lbfgs": QuasiNewtonPhases,
    "bfgs": QuasiNewtonPhases,
    "hzcg": ConjugateGradientPhases,
}


def _settings(method: str, options: dict[str, Any]) -> dict[str, Any]:
    """The keyword arguments of ``method``'s solver: its defaults, overridden by ``options``."""
    signature = inspect.signature(requests_of(_SOLVERS[method])).parameters
    defaults = {name: p.default for name, p in signature.items() if p.default is not p.empty}
    if method == "bfgs":
        defaults["history_size"] = None  # the dense inverse Hessian of quasi_newton
    return {**defaults, **options}


def _not_in_phases(
    method: str,
    callback: Callback | None,
    progress: ProgressHandler | None,
    has_aux: bool,
    value_fun: Callable | None,
    scales: _ProblemScales | None,
    state_device: torch.device,
    settings: dict[str, Any],
) -> str | None:
    """Why the vectorised phases do not cover a batched minimisation, or None if they do."""
    if callback is not None or progress is not None:
        return "a callback or verbose"
    if has_aux:
        return "has_aux=True"
    if value_fun is not None:
        return "a value_fun"
    if scales is not None and scales.per_problem:
        return "an x_scale per problem"
    if state_device.type != "cpu":
        return f"state_device={state_device.type!r}: the state must be on the CPU"
    return _PHASES[method].refuses(settings)


def _in_phases(
    method: str,
    x0: torch.Tensor,
    answer: _ScalarAnswer,
    manifold: Manifold | None,
    x_scale: Any,
    bounds: list | None,
    args: tuple,
    max_batch: int | None,
    options: dict[str, Any],
    settings: dict[str, Any],
    run_id: int,
) -> BatchedOptimizeResult:
    """Run ``method`` on every problem of ``x0`` in its vectorised phases (:data:`_PHASES`)."""
    batch, shape, device = x0.shape[0], x0.shape[1:], x0.device
    host = x0.detach().to("cpu")
    first = {} if bounds is None else {"bounds": bounds[0]}  # only lbfgs takes them
    primer = requests_of(_SOLVERS[method])(_not_called, host[0], manifold=manifold, x_scale=x_scale, **first, **options)
    with silence():  # a check of the options, not a run
        next(primer)  # the checks of a single run, with its messages, come before its first request
    primer.close()
    driver = BatchDriver(batch, answer, args=args, shape=shape, device=device, max_batch=max_batch, run_id=run_id)
    x = host.reshape(batch, -1).clone()
    if manifold is not None:  # as check_x0: onto the manifold
        x = torch.stack([manifold.project(row).reshape(-1) for row in x])
    limits = {} if bounds is None else {"bounds": bound_rows(bounds, x, shape)}
    program = _PHASES[method](driver, x, manifold=scaled_manifold(manifold, x_scale), settings=settings, **limits)
    columns, handed = driver.run(program)
    assert columns is not None and not handed  # every rule is in the phases: no problem leaves them
    columns["x"] = columns["x"].reshape(batch, *shape)
    columns["recorded_best_x"] = columns["recorded_best_x"].reshape(batch, *shape)
    return _from_columns(columns, handed, device)
