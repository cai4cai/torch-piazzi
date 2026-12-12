"""Batched runs: many independent problems, each with its own solver state, evaluated together.

Each problem runs its own copy of a solver written as a generator of evaluation requests (:mod:`piazzi._requests`):
:func:`piazzi.gauss_newton` (``method="lm"`` or ``"gn"``), :func:`piazzi.dogleg` or :func:`piazzi.trf`, the same code as
a single problem runs, with its own damping or radius, acceptance, line search, stopping rules, counts and message.
:func:`run_batched` collects the pending request of every unfinished problem, groups them by kind, and answers each
group with one call of the user's batched function on just those rows. Each problem's state lives on the CPU, in the
dtype of ``x0``; the points of a call move to the device of ``x0`` together, and the losses, gradients and curvatures of
a call come back together (``g`` and ``H`` to the solve device in the solve dtype), so that the solver's per-problem
decisions never wait on the device row by row.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, cast

import torch
import torch.utils._pytree as pytree

from ._batch import _slice_tree
from ._dogleg import dogleg_requests
from ._gauss_newton import gauss_newton_requests
from ._losses import Loss, check_loss, rho_and_derivatives
from ._manifolds import Euclidean, Manifold, Scaled, XScale
from ._progress import with_progress
from ._requests import SYSTEM, Requests
from ._results import Callback, IterationInfo, OptimizeResult
from ._tensors import quiet_jvp_warnings, split_aux, transfer
from ._trf import trf_requests

__all__ = ["BatchedOptimizeResult", "least_squares_batched", "least_squares_system_batched", "run_batched"]

BATCHED_METHODS = ("lm", "gn", "dogleg", "trf")


@dataclass
class BatchedOptimizeResult:
    """Outcome of a batched run: one :class:`piazzi.OptimizeResult` per problem, stacked along a leading dimension.

    Every field describes problem ``i`` in row ``i``, as if it had been solved alone (up to rounding, see
    :func:`piazzi.least_squares_batched`). :meth:`row` gives the :class:`piazzi.OptimizeResult` of one problem.

    Attributes:
        x (Tensor): the solutions, of shape ``(B, *shape)``, with the dtype and device of ``x0``.
        fun (Tensor): the loss at each solution, of shape ``(B,)``, on the device of ``x0``.
        aux (list): the auxiliary output of each problem at its solution with ``has_aux=True``, detached, else a
            list of ``None``.
        n_iter (Tensor): the iterations of each problem, of shape ``(B,)`` (``int64``, on the CPU).
        n_fun_grad (Tensor): value-and-gradient evaluations of each problem, of shape ``(B,)``.
        n_fun (Tensor): value-only evaluations of each problem, of shape ``(B,)``: rows of the calls of
            ``value_fun`` (or of the residuals alone) made for it.
        n_system (Tensor): full evaluations of each problem's system, of shape ``(B,)``: rows of the calls of
            ``system`` (or of the residuals and Jacobian) made for it.
        converged (Tensor): whether each problem stopped at a minimiser to working precision, of shape ``(B,)``
            (``bool``, on the CPU), as :attr:`piazzi.OptimizeResult.converged`.
        message (list of str): why each problem stopped.
        n_linear_iter (Tensor): iterations of built-in iterative linear solves, of shape ``(B,)``.
        recorded_best_x (Tensor): the point with the lowest finite loss that each problem evaluated, of shape
            ``(B, *shape)`` (NaN for a problem that evaluated none), as :attr:`piazzi.OptimizeResult.recorded_best_x`.
        recorded_best_fun (Tensor): the loss there, of shape ``(B,)`` (NaN likewise).
    """

    x: torch.Tensor
    fun: torch.Tensor
    aux: list
    n_iter: torch.Tensor
    n_fun_grad: torch.Tensor
    n_fun: torch.Tensor
    n_system: torch.Tensor
    converged: torch.Tensor
    message: list[str]
    n_linear_iter: torch.Tensor
    recorded_best_x: torch.Tensor
    recorded_best_fun: torch.Tensor

    def __len__(self) -> int:
        return self.x.shape[0]

    def row(self, i: int) -> OptimizeResult:
        """The :class:`piazzi.OptimizeResult` of problem ``i``."""
        best = self.recorded_best_fun[i]
        found = bool(torch.isfinite(best))
        return OptimizeResult(
            x=self.x[i],
            fun=self.fun[i],
            aux=self.aux[i],
            n_iter=int(self.n_iter[i]),
            n_fun_grad=int(self.n_fun_grad[i]),
            n_fun=int(self.n_fun[i]),
            n_system=int(self.n_system[i]),
            converged=bool(self.converged[i]),
            message=self.message[i],
            n_linear_iter=int(self.n_linear_iter[i]),
            recorded_best_x=self.recorded_best_x[i] if found else None,
            recorded_best_fun=best if found else None,
        )


def _not_called(*_args: Any) -> Any:
    raise RuntimeError("in a batched run, the batched driver evaluates the problems")  # pragma: no cover


def _check_args(args: Sequence, batch: int) -> tuple:
    """``args`` as a tuple, every tensor leaf of which has a leading dimension of size ``batch``."""
    if not isinstance(args, (tuple, list)):
        raise TypeError(f"args must be a tuple of per-problem tensors, not {type(args).__name__}")
    for leaf in pytree.tree_leaves(tuple(args)):
        if not isinstance(leaf, torch.Tensor):
            raise TypeError(
                f"args must hold tensors (or nested containers of tensors), one row per problem; got a "
                f"{type(leaf).__name__}: put data shared by all problems in a closure"
            )
        if leaf.dim() == 0 or leaf.shape[0] != batch:
            raise ValueError(
                f"every tensor in args must have a leading dimension of size {batch}, the number of problems; got "
                f"shape {tuple(leaf.shape)}"
            )
    return tuple(args)


def _rows_of(args: tuple, rows: list[int]) -> tuple:
    """The rows ``rows`` of every tensor in ``args``, in that order."""
    index: dict[torch.device, torch.Tensor] = {}

    def take(leaf: torch.Tensor) -> torch.Tensor:
        if leaf.device not in index:
            index[leaf.device] = torch.tensor(rows, dtype=torch.long, device=leaf.device)
        return leaf.index_select(0, index[leaf.device])

    return pytree.tree_map(take, args)


def _row_bounds(bounds, i: int, batch: int, shape: torch.Size):
    """Problem ``i``'s bounds: a bound of shape ``(B, *shape)`` is per problem, any other is shared."""
    if bounds is None:
        return None

    def pick(b):
        if isinstance(b, torch.Tensor) and b.dim() == len(shape) + 1 and b.shape[0] == batch:
            return b[i].detach().to("cpu")
        return b.detach().to("cpu") if isinstance(b, torch.Tensor) else b

    lb, ub = bounds
    return pick(lb), pick(ub)


def run_batched(
    rows: list[Requests[OptimizeResult]],
    system: Callable,
    value_fun: Callable | None,
    *,
    args: tuple,
    shape: torch.Size,
    device: torch.device,
    has_aux: bool,
    solve_device: str | torch.device,
    solve_dtype: torch.dtype,
    max_batch: int | None,
) -> list[OptimizeResult]:
    """Drive one solver generator per problem, answering each round's requests with one batched call per kind.

    Each round, every unfinished problem has exactly one pending request. The requests are grouped by kind
    (:data:`~piazzi._requests.SYSTEM` or :data:`~piazzi._requests.VALUE`), each group answered by one call of
    ``system(x, *args)`` or ``value_fun(x, *args)`` on its rows (split into calls of at most ``max_batch`` rows), and
    every reply is sent to its problem, which then makes its next request or returns its result. A problem that has
    finished is never evaluated again.
    """
    results: list[OptimizeResult | None] = [None] * len(rows)
    pending: dict[int, Any] = {}
    for i, gen in enumerate(rows):
        try:
            pending[i] = next(gen)
        except StopIteration as stop:
            results[i] = stop.value
    while pending:
        groups: dict[str, list[int]] = {}
        for i, request in pending.items():
            groups.setdefault(request.kind, []).append(i)
        replies: dict[int, Any] = {}
        for kind, members in groups.items():
            step = len(members) if max_batch is None else max_batch
            for start in range(0, len(members), step):
                chunk = members[start : start + step]
                x = torch.stack([pending[i].x for i in chunk]).reshape(len(chunk), *shape).to(device)
                chunk_args = _rows_of(args, chunk)
                with torch.no_grad():
                    if kind == SYSTEM:
                        out = _system_replies(system(x, *chunk_args), len(chunk), has_aux, solve_device, solve_dtype)
                    else:
                        assert value_fun is not None  # a value request is only made with a value_fun
                        out = _value_replies(value_fun(x, *chunk_args), len(chunk))
                replies.update(zip(chunk, out, strict=True))
        for i, reply in replies.items():
            try:
                pending[i] = rows[i].send(reply)
            except StopIteration as stop:
                results[i] = stop.value
                del pending[i]
    assert all(r is not None for r in results)
    return [r for r in results if r is not None]


def _system_replies(out: Any, k: int, has_aux: bool, solve_device, solve_dtype) -> list[tuple]:
    """Split a batched system's ``(loss, g, H[, aux])`` into one tuple per row, ``g`` and ``H`` on the solve side."""
    if not isinstance(out, (tuple, list)) or len(out) != (4 if has_aux else 3):
        raise ValueError(
            "a batched system must return (loss, g, H)" + (", aux)" if has_aux else "") + " with a leading batch "
            "dimension: loss of shape (k,), g of shape (k, n) and H of shape (k, n, n)"
        )
    loss, g, H = out[0], out[1], out[2]
    if not all(isinstance(t, torch.Tensor) for t in (loss, g, H)):
        raise TypeError("a batched system must return tensors loss, g and H")
    n = g.shape[-1] if g.dim() == 2 else -1
    if loss.shape != (k,) or g.dim() != 2 or g.shape[0] != k or H.shape != (k, n, n):
        raise ValueError(
            f"a batched system called on {k} points must return loss of shape ({k},), g of shape ({k}, n) and H of "
            f"shape ({k}, n, n); got {tuple(loss.shape)}, {tuple(g.shape)} and {tuple(H.shape)}"
        )
    # One transfer each: the losses stay in their dtype (their rounding noise is the objective's), on the CPU. They are
    # copied, as g and H are (by the evaluator): a system may write into the same output buffers at every call, and
    # each problem keeps its current loss across calls.
    losses = loss.detach().to("cpu", copy=True).unbind()
    gs = transfer(g.detach(), solve_device, solve_dtype).unbind()
    Hs = transfer(H.detach(), solve_device, solve_dtype).unbind()
    if not has_aux:
        return list(zip(losses, gs, Hs, strict=True))
    aux = out[3]
    return [(losses[i], gs[i], Hs[i], _slice_tree(aux, i, k)) for i in range(k)]


def _value_replies(out: Any, k: int) -> list[torch.Tensor]:
    """Split a batched ``value_fun``'s losses (or ``(losses, aux)``) into one 0-d tensor per row, on the CPU."""
    if isinstance(out, tuple):
        out = out[0]
    if not isinstance(out, torch.Tensor) or out.shape != (k,):
        shape = tuple(out.shape) if isinstance(out, torch.Tensor) else type(out).__name__
        raise ValueError(f"a batched value_fun called on {k} points must return losses of shape ({k},), not {shape}")
    return list(out.detach().to("cpu", copy=True).unbind())  # copied: value_fun may reuse its output buffer


def _stack(results: list[OptimizeResult], device: torch.device, shape: torch.Size, dtype: torch.dtype):
    def counts(name: str) -> torch.Tensor:
        return torch.tensor([getattr(r, name) for r in results], dtype=torch.long)

    nan_x = torch.full(shape, float("nan"), dtype=dtype)
    nan_f = torch.tensor(float("nan"))
    return BatchedOptimizeResult(
        x=torch.stack([r.x.reshape(shape) for r in results]).to(device),
        fun=torch.stack([r.fun.detach().reshape(()) for r in results]).to(device),
        aux=[r.aux for r in results],
        n_iter=counts("n_iter"),
        n_fun_grad=counts("n_fun_grad"),
        n_fun=counts("n_fun"),
        n_system=counts("n_system"),
        converged=torch.tensor([r.converged for r in results], dtype=torch.bool),
        message=[r.message for r in results],
        n_linear_iter=counts("n_linear_iter"),
        recorded_best_x=torch.stack(
            [nan_x if r.recorded_best_x is None else r.recorded_best_x.reshape(shape) for r in results]
        ).to(device),
        recorded_best_fun=torch.stack(
            [nan_f.to(r.fun.dtype) if r.recorded_best_fun is None else r.recorded_best_fun.reshape(()) for r in results]
        ).to(device),
    )


def _row_callback(callback: Callback | None, i: int, device: torch.device):
    if callback is None:
        return None

    def notify(info: IterationInfo) -> bool | None:
        # The problem's state is on the CPU: the callback sees it on the device of x0, as a single run would.
        info.x, info.fun, info.fun_start = info.x.to(device), info.fun.to(device), info.fun_start.to(device)
        if info.best_fun is not None:
            info.best_fun = info.best_fun.to(device)
        info.problem = i
        return callback(info)

    return notify


def _with_x_scale(
    x_scale: XScale,
    manifold: Manifold | None,
    batch: int,
    system: Callable,
    value_fun: Callable | None,
    args: tuple,
) -> tuple[list[Manifold | None], Callable, Callable | None, tuple]:
    """Each problem's scaled manifold, and the system that rescales the ``g`` and ``H`` of a call for its problems.

    ``x_scale`` is shared (a float, or a tensor of shape ``(n,)``) or per problem (shape ``(B, n)``), in which case the
    scales travel with ``args`` as their last entry, so that a call's rows get their own, and ``system`` and
    ``value_fun`` are called without it. ``g`` and ``H`` are rescaled as :meth:`LocalQuadraticModel._scaled` does a
    single problem's, ``g * s`` and ``(s H) s``, in the dtype and on the device of ``g``.
    """
    if isinstance(x_scale, str):
        raise ValueError(
            f"x_scale={x_scale!r} is not supported in a batched run: the scales of x_scale='jac' are observed along "
            "one run; pass a float or a tensor of scales (shared, or one row per problem)"
        )
    base = Euclidean() if manifold is None else manifold
    per_problem = isinstance(x_scale, torch.Tensor) and x_scale.dim() == 2
    if per_problem:
        assert isinstance(x_scale, torch.Tensor)  # per_problem says so
        if x_scale.shape[0] != batch:
            raise ValueError(f"x_scale of shape {tuple(x_scale.shape)}: a scale per problem needs ({batch}, n)")
        manifolds: list[Manifold | None] = [Scaled(base, x_scale[i]) for i in range(batch)]
    else:
        shared = Scaled(base, x_scale)  # validates the scale once
        manifolds = [shared] * batch
    scales = torch.stack([cast(Scaled, m).scale for m in manifolds]) if per_problem else None
    fixed = cast(Scaled, manifolds[0]).scale

    def split(chunk_args: tuple) -> tuple[tuple, torch.Tensor]:
        return (chunk_args[:-1], chunk_args[-1]) if per_problem else (chunk_args, fixed)

    def scaled_system(x, *chunk_args):
        user_args, scale = split(chunk_args)
        out = system(x, *user_args)
        if not isinstance(out, (tuple, list)) or len(out) < 3:
            return out  # _system_replies reports the problem
        loss, g, H = out[0], out[1], out[2]
        s = transfer(scale, g.device, g.dtype)  # a scalar, (n,) shared, or (k, n) for the call's problems
        rows, cols = (s, s) if s.dim() == 0 else (s[..., :, None], s[..., None, :])
        return (loss, g * s, (rows * H) * cols, *out[3:])

    def scaled_value(x, *chunk_args):
        assert value_fun is not None  # only wrapped when given
        return value_fun(x, *split(chunk_args)[0])

    new_args = (*args, scales) if per_problem else args
    return manifolds, scaled_system, None if value_fun is None else scaled_value, new_args


def least_squares_system_batched(
    system: Callable,
    x0: torch.Tensor,
    *,
    args: Sequence = (),
    method: str = "lm",
    has_aux: bool = False,
    manifold: Manifold | None = None,
    x_scale: XScale | None = None,
    bounds: tuple | None = None,
    value_fun: Callable | None = None,
    callback: Callback | None = None,
    max_batch: int | None = None,
    solve_dtype: torch.dtype = torch.float64,
    solve_device: str | torch.device = "cpu",
    **kwargs,
) -> BatchedOptimizeResult:
    """Solve many independent problems given as one batched system, each with its own solver state.

    :func:`piazzi.least_squares_system` for ``B`` independent problems at once. Problem ``i`` starts from ``x0[i]``
    and runs its own copy of the method (:func:`piazzi.gauss_newton`, :func:`piazzi.dogleg` or :func:`piazzi.trf`):
    its own damping or radius, step acceptance, line search, stopping rules, evaluation counts and message, as if it
    were solved alone.
    A problem that has stopped is never evaluated again, and no problem's progress waits for another's: each round,
    the problems that need a full evaluation are evaluated by one call of ``system`` on just their rows, and those
    that need a value-only evaluation by one call of ``value_fun``.

    Each problem's solver state is kept on the CPU in the dtype of ``x0``; the points of a call move to the device of
    ``x0`` in one transfer, and its results come back in one (``g`` and ``H`` to ``solve_device`` in
    ``solve_dtype``), so that the per-problem decisions do not synchronise with the device row by row. A problem may
    differ from its single-problem run in the last bits (a batched kernel can round differently from one point at a
    time, and its result can depend on which other problems share the call), and its path can then diverge near a
    tolerance: compare batched and single runs to a tolerance, and rate-based sweeps by their failure rates.

    Args:
        system (Callable): ``system(x, *args) -> (loss, g, H)``, or ``(loss, g, H, aux)`` with ``has_aux=True``,
            for a batch ``x`` of shape ``(k, *shape)``: ``loss`` of shape ``(k,)``, ``g`` of shape ``(k, n)`` and
            ``H`` of shape ``(k, n, n)``, in the tangent coordinates of ``manifold``, and every tensor of ``aux``
            with a leading dimension of size ``k``. ``k`` changes from call to call. Rows must be independent: row
            ``j`` of the output depends only on row ``j`` of ``x`` and of ``args``, and nothing may be cached by
            position between calls.
        x0 (Tensor): the starting points, of shape ``(B, *shape)``: one problem per row.

    Keyword Args:
        args (tuple, optional): per-problem data, tensors (or nested containers of tensors) with a leading dimension
            of size ``B``, passed to ``system`` and ``value_fun`` with the rows of the problems in the call, in the
            same order as ``x``. Data shared by all problems belongs in a closure. A caller that needs each row's
            problem number passes ``torch.arange(B)`` here. Default: ``()``
        method (str, optional): ``"lm"``, ``"gn"``, ``"dogleg"`` or ``"trf"``, as in
            :func:`piazzi.least_squares_system`.
            Default: ``"lm"``
        has_aux (bool, optional): whether ``system`` also returns an auxiliary output. Default: ``False``
        manifold (Manifold, optional): keeps each problem's ``x`` on a manifold; ``plus`` is applied to one point at
            a time. Default: ``None``
        x_scale (float or Tensor, optional): the characteristic size of each variable (each tangent coordinate on a
            manifold), as in :func:`piazzi.least_squares_system`: a float, a tensor of shape ``(n,)`` shared by all
            problems, or a tensor of shape ``(B, n)``, one row per problem. Each problem runs in its own scaled
            coordinates, and the ``g`` and ``H`` of a call are rescaled for the problems in it, as a single run's
            are. ``system`` stays in the variables ``x``. ``x_scale="jac"`` is not supported in batched runs (its
            scales are observed along one run), nor is ``x_scale`` with ``method="trf"``, as in single runs.
            Default: ``None``
        bounds (tuple, optional): ``(lb, ub)``, each a float, a tensor of shape ``shape`` shared by all problems, or
            a tensor of shape ``(B, *shape)``, one row per problem. Default: ``None``
        value_fun (Callable, optional): ``value_fun(x, *args) -> loss`` of shape ``(k,)``, the loss alone, for the
            trial points that are only compared, as in :func:`piazzi.least_squares_system`. Default: ``None``
        callback (Callable, optional): ``callback(info)``, called after every iteration of each problem with its own
            :class:`piazzi.IterationInfo` (its iteration and counts), whose ``problem`` is the problem's row of ``x0``;
            returning ``True`` stops that problem alone (``"stopped by callback"``). Default: ``None``
        max_batch (int, optional): the most points in one call of ``system`` or ``value_fun``: a larger group is
            split into several calls. ``None`` puts every pending problem of a kind in one call. Default: ``None``
        solve_dtype (torch.dtype, optional): the dtype of the normal equations. Default: ``torch.float64``
        solve_device (str or torch.device, optional): where the normal equations are solved. Default: ``"cpu"``
        **kwargs: other keyword arguments of the method's solver, :func:`piazzi.gauss_newton`,
            :func:`piazzi.dogleg` or :func:`piazzi.trf` (``max_iter``, ``step_tol``, ``tau``, ``damping``, ...),
            applied to every problem. ``verbose=True`` (or ``verbose=k``) prints each problem's iterations (every
            ``k``-th) with :func:`piazzi.print_progress`, one header for the batch and the problem's row of ``x0`` in
            a first column, before ``callback``.

    Returns:
        BatchedOptimizeResult: the result of each problem, stacked.

    See Also:
        - :func:`piazzi.least_squares_batched`: the same for batched residuals, with autodiff Jacobians.
        - :func:`piazzi.least_squares_system`: one problem.
        - :func:`piazzi.gauss_newton`, :func:`piazzi.dogleg` and :func:`piazzi.trf`: the solvers each problem runs,
          which document the other keyword arguments.

    Example::

        >>> A = torch.tensor([[1.0, 0.0], [1.0, 1.0], [1.0, 2.0]], dtype=torch.float64)
        >>> b = torch.tensor([[1.0, 2.0, 2.5], [0.0, 1.0, 2.0]], dtype=torch.float64)  # two problems
        >>> def system(x, b):
        ...     r = x @ A.T - b
        ...     return 0.5 * (r * r).sum(-1), r @ A, (A.T @ A).expand(len(x), 2, 2)
        >>> res = piazzi.least_squares_system_batched(system, torch.zeros(2, 2, dtype=torch.float64), args=(b,))
        >>> res.x.round(decimals=4), res.converged
        (tensor([[1.0833, 0.7500],
                [0.0000, 1.0000]], dtype=torch.float64), tensor([True, True]))
    """
    if method not in BATCHED_METHODS:
        raise ValueError(f"method must be one of {BATCHED_METHODS} in a batched run, not {method!r}")
    if method == "trf" and x_scale is not None:
        raise ValueError("x_scale is not supported by method='trf'; it scales its variables itself (see damping)")
    if not isinstance(x0, torch.Tensor) or not x0.is_floating_point() or x0.dim() < 1:
        raise TypeError("x0 must be a floating-point tensor of shape (B, *shape), one starting point per row")
    if x0.shape[0] == 0:
        raise ValueError("x0 must hold at least one problem (B >= 1)")
    if max_batch is not None and not (isinstance(max_batch, int) and max_batch >= 1):
        raise ValueError("max_batch must be a positive integer or None")
    # One printer for the whole batch, so that its header comes once; each problem's rows carry info.problem.
    callback = with_progress(callback, kwargs.pop("verbose", False))
    batch, shape, device = x0.shape[0], x0.shape[1:], x0.device
    args = _check_args(args, batch)
    manifolds: list[Manifold | None] = [manifold] * batch
    if x_scale is not None:
        manifolds, system, value_fun, args = _with_x_scale(x_scale, manifold, batch, system, value_fun, args)
    host = x0.detach().to("cpu")
    solver = {"dogleg": dogleg_requests, "trf": trf_requests}.get(method, gauss_newton_requests)
    options: dict[str, Any] = dict(kwargs)
    if method in ("lm", "gn"):
        options["method"] = method
    rows = [
        solver(
            _not_called,
            host[i],
            has_aux=has_aux,
            manifold=manifolds[i],
            bounds=_row_bounds(bounds, i, batch, shape),
            value_fun=None if value_fun is None else _not_called,
            callback=_row_callback(callback, i, device),
            solve_dtype=solve_dtype,
            solve_device=solve_device,
            **options,
        )
        for i in range(batch)
    ]
    results = run_batched(
        rows,
        system,
        value_fun,
        args=args,
        shape=shape,
        device=device,
        has_aux=has_aux,
        solve_device=solve_device,
        solve_dtype=solve_dtype,
        max_batch=max_batch,
    )
    return _stack(results, device, shape, x0.dtype)


def _batched_residuals(out: Any, has_aux: bool, k: int) -> tuple[torch.Tensor, Any]:
    r, aux = split_aux(out, has_aux)
    if not isinstance(r, torch.Tensor) or r.dim() < 1 or r.shape[0] != k:
        shape = tuple(r.shape) if isinstance(r, torch.Tensor) else type(r).__name__
        raise ValueError(f"fun called on {k} points must return residuals with a leading dimension of {k}, not {shape}")
    return r.reshape(k, -1), aux


def least_squares_batched(
    fun: Callable,
    x0: torch.Tensor,
    *,
    args: Sequence = (),
    jac: Callable | None = None,
    loss: Loss = "linear",
    f_scale: float = 1.0,
    curvature: str = "irls",
    method: str = "lm",
    has_aux: bool = False,
    manifold: Manifold | None = None,
    bounds: tuple | None = None,
    callback: Callback | None = None,
    max_batch: int | None = None,
    **kwargs,
) -> BatchedOptimizeResult:
    """Solve many independent least-squares problems in batched calls, each with its own solver state.

    :func:`piazzi.least_squares` for ``B`` independent problems at once: problem ``i`` minimises
    ``0.5 * sum(f_scale^2 * rho((r_i / f_scale)^2))`` with ``r_i`` row ``i`` of ``fun(x, *args)``, from ``x0[i]``.
    Each problem runs its own copy of the method, with its own damping or radius, acceptance, stopping rules, counts
    and message, as :func:`piazzi.least_squares_system_batched` describes; this builds the batched system from the
    residuals: ``g = J^T r`` and ``H = J^T J`` (weighted for a robust loss, as in :func:`piazzi.residual_model`)
    formed for a whole call with batched products, and the value-only evaluations from the residuals alone.

    Without ``jac``, the Jacobian comes from forward-mode autodiff with one call of ``fun`` on the batch repeated
    ``n`` times (``n`` the number of variables, or of tangent coordinates on a manifold), with the same tangent
    direction for every problem: this relies on the rows being independent, and needs no :func:`torch.func.vmap` of
    ``fun``, only that ``fun`` supports forward-mode autodiff. That call also gives the residuals, and counts as one
    ``n_system`` per problem. A problem may differ from its single-problem run in the last bits, as
    :func:`piazzi.least_squares_system_batched` explains.

    Args:
        fun (Callable): ``fun(x, *args) -> r``, or ``(r, aux)`` with ``has_aux=True``, for a batch ``x`` of shape
            ``(k, *shape)``: ``r`` of shape ``(k, ...)`` (flattened to ``(k, m)``), and every tensor of ``aux`` with
            a leading dimension of size ``k``. ``k`` changes from call to call. Rows must be independent: row ``j``
            of ``r`` depends only on row ``j`` of ``x`` and of ``args``, and nothing may be cached by position
            between calls. A function of one problem becomes one of a batch with :func:`torch.func.vmap`.
        x0 (Tensor): the starting points, of shape ``(B, *shape)``: one problem per row.

    Keyword Args:
        args (tuple, optional): per-problem data, tensors (or nested containers of tensors) with a leading dimension
            of size ``B``, sliced with the rows of each call, as in :func:`piazzi.least_squares_system_batched`.
            Default: ``()``
        jac (Callable, optional): ``jac(x, *args) -> J`` of shape ``(k, m, n)``, the Jacobians of the rows (in
            tangent coordinates on a manifold), in place of autodiff. ``fun`` is still called for the residuals.
            Default: ``None``
        loss (str or Callable, optional): a name from :data:`piazzi.LOSSES` or a callable ``rho(z)``, as in
            :func:`piazzi.least_squares`. Default: ``"linear"``
        f_scale (float, optional): soft margin between inlier and outlier residuals, in the units of ``r``.
            Default: ``1.0``
        curvature (str, optional): ``"irls"`` or ``"scipy"``, as in :func:`piazzi.residual_model`.
            Default: ``"irls"``
        method (str, optional): ``"lm"``, ``"gn"``, ``"dogleg"`` or ``"trf"``. Default: ``"lm"``
        has_aux (bool, optional): whether ``fun`` also returns an auxiliary output. Default: ``False``
        manifold (Manifold, optional): keeps each problem's ``x`` on a manifold; the autodiff Jacobian moves the
            points of a call with one batched ``plus`` (see :class:`piazzi.Manifold`). Default: ``None``
        bounds (tuple, optional): ``(lb, ub)``, shared or per problem, as in
            :func:`piazzi.least_squares_system_batched`. Default: ``None``
        callback (Callable, optional): ``callback(info)`` after every iteration of each problem, with
            ``info.problem`` its row of ``x0``, as in :func:`piazzi.least_squares_system_batched`. Default: ``None``
        max_batch (int, optional): the most problems in one call (the autodiff call then holds ``n`` times as many
            rows). Default: ``None``
        **kwargs: other keyword arguments of :func:`piazzi.least_squares_system_batched` (``x_scale``, shared or
            per problem: the Jacobian is taken in the variables ``x`` and the normal equations rescaled, which a
            single run does with ``jac``; ``verbose``, ``solve_dtype``, ...) and of the method's solver
            (``max_iter``, ``step_tol``, ``tau``, ``damping``, ...).

    Returns:
        BatchedOptimizeResult: the result of each problem, stacked.

    See Also:
        - :func:`piazzi.least_squares_system_batched`: the same for a batched system that you assemble yourself.
        - :func:`piazzi.least_squares`: one problem.
        - :func:`piazzi.gauss_newton`, :func:`piazzi.dogleg` and :func:`piazzi.trf`: the solvers each problem runs,
          which document the other keyword arguments.

    Example::

        >>> t = torch.linspace(0, 1, 20, dtype=torch.float64)
        >>> rates = torch.tensor([1.0, 2.0, 3.0], dtype=torch.float64)
        >>> y = 2 * torch.exp(-rates[:, None] * t)  # three curves to fit
        >>> def residuals(p, y):
        ...     return p[:, :1] * torch.exp(-p[:, 1:] * t) - y
        >>> res = piazzi.least_squares_batched(residuals, torch.ones(3, 2, dtype=torch.float64), args=(y,))
        >>> res.x.round(decimals=4)
        tensor([[2., 1.],
                [2., 2.],
                [2., 3.]], dtype=torch.float64)
    """
    check_loss(loss, f_scale, curvature=curvature)
    robust = loss != "linear"
    for name in ("jacobian_mode", "value_fun"):
        if name in kwargs:
            raise ValueError(f"{name} is not supported by least_squares_batched")
    point_shape = x0.shape[1:] if isinstance(x0, torch.Tensor) else torch.Size()

    def normal_equations(r: torch.Tensor, J: torch.Tensor):
        if not robust:
            return 0.5 * (r * r).sum(-1), (J.mT @ r[..., None])[..., 0], J.mT @ J
        z = (r / f_scale) ** 2
        rho, d1, d2 = rho_and_derivatives(z, loss)
        w = d1 if curvature == "irls" else (d1 + 2 * d2 * z).clamp(min=torch.finfo(r.dtype).eps)
        return 0.5 * f_scale**2 * rho.sum(-1), (J.mT @ (d1 * r)[..., None])[..., 0], J.mT @ (w[..., None] * J)

    def cost(r: torch.Tensor) -> torch.Tensor:
        if not robust:
            return 0.5 * (r * r).sum(-1)
        return 0.5 * f_scale**2 * rho_and_derivatives((r / f_scale) ** 2, loss)[0].sum(-1)

    def forward_jacobian(x: torch.Tensor, chunk_args: tuple):
        k = x.shape[0]
        flat = x.reshape(k, -1)
        n = flat.shape[1] if manifold is None else manifold.tangent_size(flat[0])
        if n == 0:
            r, aux = _batched_residuals(fun(x, *chunk_args), has_aux, k)
            return r.new_zeros(k, r.shape[1], 0), r, aux
        # The batch repeated n times, block j moving along coordinate j: one forward-mode call gives every column.
        repeated = flat.repeat(n, 1)
        rep_args = pytree.tree_map(lambda a: a.repeat(n, *([1] * (a.dim() - 1))), chunk_args)
        eye = torch.eye(n, dtype=x.dtype, device=x.device)
        tangent = eye.repeat_interleave(k, dim=0)  # (n * k, n): row j * k + i is e_j

        # Euclidean: the points themselves move; on a manifold, the tangent steps from them (zero, moving), one per
        # point of the batch through the manifold's batched plus.
        primal = repeated if manifold is None else repeated.new_zeros(n * k, n)

        def at(p):
            return (p if manifold is None else manifold.plus(repeated, p)).reshape(n * k, *point_shape)

        # jvp carries only tensors through has_aux: aux is split into its tensor leaves and the rest, kept here.
        static: dict[str, Any] = {}

        def residuals(p):
            r, aux = _batched_residuals(fun(at(p), *rep_args), has_aux, n * k)
            leaves, static["spec"] = pytree.tree_flatten(aux)
            static["leaves"] = leaves
            return r, [leaf for leaf in leaves if isinstance(leaf, torch.Tensor)]

        with quiet_jvp_warnings():
            evaluation = torch.func.jvp(residuals, (primal,), (tangent,), has_aux=True)
        assert len(evaluation) == 3  # jvp includes the auxiliary output when has_aux=True
        r_rep, jr, tensors = evaluation
        m = r_rep.shape[1]
        J = jr.reshape(n, k, m).permute(1, 2, 0)
        r = r_rep[:k]
        if J.dtype != r.dtype:  # pytorch/pytorch#207479, as in piazzi.residual_model (see docs/contributing.md)
            J = J.to(r.dtype)
        aux = None
        if has_aux:  # the first block's rows: the problems of the call at their own points
            it = iter(tensors)
            leaves = [next(it)[:k] if isinstance(leaf, torch.Tensor) else leaf for leaf in static["leaves"]]
            aux = pytree.tree_unflatten(leaves, static["spec"])
        return J, r, aux

    def system(x, *chunk_args):
        k = x.shape[0]
        if jac is None:
            J, r, aux = forward_jacobian(x, chunk_args)
        else:
            r, aux = _batched_residuals(fun(x, *chunk_args), has_aux, k)
            J = jac(x, *chunk_args)
            n = x[0].numel() if manifold is None else manifold.tangent_size(x[0].reshape(-1))
            if not isinstance(J, torch.Tensor) or tuple(J.shape) != (k, r.shape[1], n):
                shape = tuple(J.shape) if isinstance(J, torch.Tensor) else type(J).__name__
                raise ValueError(f"jac must return Jacobians of shape {(k, r.shape[1], n)}, got {shape}")
        loss_value, g, H = normal_equations(r, J)
        return (loss_value, g, H, aux) if has_aux else (loss_value, g, H)

    def value_fun(x, *chunk_args):
        return cost(_batched_residuals(fun(x, *chunk_args), has_aux, x.shape[0])[0])

    return least_squares_system_batched(
        system,
        x0,
        args=args,
        method=method,
        has_aux=has_aux,
        manifold=manifold,
        bounds=bounds,
        value_fun=value_fun,
        callback=callback,
        max_batch=max_batch,
        **kwargs,
    )
