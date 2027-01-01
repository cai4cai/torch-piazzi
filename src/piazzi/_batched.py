"""Batched runs: many independent problems, each with its own solver state, evaluated together.

Each problem runs its own copy of a solver written as a generator of evaluation requests (:mod:`piazzi._requests`):
:func:`piazzi.gauss_newton` (``method="lm"`` or ``"gn"``), :func:`piazzi.dogleg` or :func:`piazzi.trf`, the same code as
a single problem runs, with its own damping or radius, acceptance, line search, stopping rules, counts and message. The
driver, :class:`piazzi._batch_driver.BatchDriver`, collects the pending request of every unfinished problem, groups them
by kind, and answers each group with one call of the user's batched function on just those rows; it can also run the
vectorised phases of each method (:class:`piazzi._levenberg_marquardt.LevenbergMarquardtPhases` and
:class:`piazzi._dogleg.DoglegPhases`, on :class:`piazzi._trust_region_phases.TrustRegionPhases`,
:class:`piazzi._gauss_newton.GaussNewtonPhases` and :class:`piazzi._trf.TrustRegionReflectivePhases`). Each problem's
state lives on the state device (the CPU by default), in the dtype of ``x0``; the points of a call move to the device of
``x0`` together, and the losses, gradients and curvatures of a call come back together (``g`` and ``H`` to the solve
device in the solve dtype), so that the solver's per-problem decisions never wait on the device row by row.
"""

from __future__ import annotations

import dataclasses
import inspect
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import torch
import torch.utils._pytree as pytree

from ._batch_driver import Answer, AuxRows, BatchDriver, Reply
from ._dogleg import DoglegPhases, dogleg
from ._gauss_newton import GaussNewtonPhases, gauss_newton
from ._least_squares import AuxTensors, _check_x_scale, jacobian_in_dtype_of
from ._levenberg_marquardt import LevenbergMarquardtPhases
from ._linear_solvers import resolve_linear_solver
from ._logging import log_batch_path, log_batch_result, new_run, silence
from ._losses import Loss, check_loss, robust_cost_rows, robust_terms
from ._manifolds import Euclidean, Manifold, Scaled, XScale
from ._progress import ProgressHandler, progress_handler, start_batched_run
from ._requests import SYSTEM, VALUE, requests_of
from ._results import BatchReport, Callback, IterationInfo, OptimizeResult, _evaluation_cost
from ._tensors import detach_tree, quiet_jvp_warnings, split_aux, transfer
from ._trf import TrustRegionReflectivePhases, trf

__all__ = ["BatchedOptimizeResult", "least_squares_batched", "least_squares_system_batched"]

BATCHED_METHODS = ("lm", "gn", "dogleg", "trf")
# The smallest batch that vectorised="auto" runs in vectorised phases: below it, the fixed cost of the tensor operations
# of a round outweighs the per-problem work that they save (see the batched-runs guide).
PHASES_MIN_BATCH = 16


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
        values: dict[str, Any] = {}
        for name, kind in _FIELDS.items():
            value = getattr(self, name)[i]
            if kind == "count":
                value = int(value)
            elif kind == "flag":
                value = bool(value)
            elif kind == "optional":  # NaN where the problem had none
                value = value.clone() if bool(torch.isfinite(value).all()) else None
            elif kind == "tensor":
                value = value.clone()  # its own data: writing into the row's x must not change the batch's
            elif name == "aux":
                value = detach_tree(value, clone=True)
            values[name] = value
        return OptimizeResult(**values)

    def evaluation_cost(self, *, fun: float = 1.0, fun_grad: float = 2.0, system: float | None = None) -> torch.Tensor:
        """Weighted count of each problem's evaluations, as :meth:`piazzi.OptimizeResult.evaluation_cost`.

        Keyword Args:
            fun (float, optional): the cost of a value-only evaluation (``n_fun``). Default: ``1.0``
            fun_grad (float, optional): the cost of a value-and-gradient evaluation (``n_fun_grad``). Default: ``2.0``
            system (float, optional): the cost of an evaluation of second-order information (``n_system``);
                ``None`` means ``1 + n`` for the ``n`` entries of one problem's ``x``. Default: ``None``

        Returns:
            Tensor: the weighted count of each problem, of shape ``(B,)``.
        """
        return _evaluation_cost(self, fun, fun_grad, system, self.x[0].numel())


# How each field of OptimizeResult (but raw, the backend's own result, which native solvers leave None) is stacked: a
# tensor along a new first dimension, a count or flag in an int64 or bool tensor, an optional tensor with NaN for a
# problem without one, and anything else in a list. BatchedOptimizeResult declares the same fields; a field added to
# OptimizeResult must be added to both (the check below fails at import otherwise, and a test checks the types).
_FIELDS = {
    "x": "tensor",
    "fun": "tensor",
    "aux": "list",
    "n_iter": "count",
    "n_fun_grad": "count",
    "n_fun": "count",
    "n_system": "count",
    "converged": "flag",
    "message": "list",
    "n_linear_iter": "count",
    "recorded_best_x": "optional",
    "recorded_best_fun": "optional",
}
assert set(_FIELDS) == {f.name for f in dataclasses.fields(OptimizeResult)} - {"raw"}, "update _FIELDS"


def _check_normal_equations_solver(linear_solver: Any) -> None:
    """Refuse, before anything is evaluated, a linear solver that works on ``J`` or ``r``.

    A batched system gives the normal equations ``(loss, g, H)`` of each problem, with no Jacobian to solve with.
    """
    if linear_solver is None:
        return
    # "qr" and "lsmr" are named rather than resolved: resolving "lsmr" imports an optional dependency
    needs = linear_solver in ("qr", "lsmr")
    if not needs and not isinstance(linear_solver, str):
        needs = bool({"J", "J_dense", "r"} & set(getattr(resolve_linear_solver(linear_solver), "requires", ())))
    if needs:
        raise ValueError(
            "a batched run solves the normal equations (loss, g, H) of each problem: a linear solver that needs J or r "
            "(such as 'qr' or 'lsmr') is not supported; use the default dense solver, 'cg' or a solver on H"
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


def _per_problem(value: Any, batch: int, item_ndim: int, name: str) -> list[Any] | None:
    """The rows of a setting given one per problem, or None for a setting shared by all problems.

    A tensor with one more dimension than one problem's setting (``item_ndim``) is one row per problem, and its
    first dimension must be ``batch``; anything else (a float, a tensor of a problem's own shape) is shared.
    """
    if not (isinstance(value, torch.Tensor) and value.dim() == item_ndim + 1):
        return None
    if value.shape[0] != batch:
        raise ValueError(
            f"{name} of shape {tuple(value.shape)}: one row per problem needs a first dimension of {batch}"
        )
    return list(value.unbind())


def _to_state(t: torch.Tensor, state_device: torch.device) -> torch.Tensor:
    """A tensor of settings (bounds, scales) on ``state_device``, detached: float64 becomes float32 on MPS."""
    narrow = state_device.type == "mps" and t.dtype == torch.float64
    return transfer(t.detach(), state_device, torch.float32 if narrow else t.dtype)


def _bounds_of_problems(bounds, batch: int, shape: torch.Size, state_device: torch.device) -> list:
    """Each problem's bounds, on ``state_device`` where its state is, in the forms that a single run takes.

    A ``(lb, ub)`` pair (or an object with ``lb`` and ``ub``), each bound shared or of shape ``(B, *shape)``, one row
    per problem; or a tensor of ``(min, max)`` rows, of shape ``(n, 2)`` shared or ``(B, n, 2)`` per problem, which
    each problem's solver parses as a single run does. A tensor is never unpacked as a pair: ``lb, ub = bounds`` would
    read the rows of an ``(n, 2)`` tensor as the two bounds.
    """
    if bounds is None:
        return [None] * batch
    if hasattr(bounds, "lb") and hasattr(bounds, "ub"):  # scipy.optimize.Bounds, say
        bounds = (bounds.lb, bounds.ub)
    if isinstance(bounds, torch.Tensor):
        per = _per_problem(bounds, batch, 2, "bounds") if bounds.dim() == 3 else None
        if per is not None:
            return [_to_state(r, state_device) for r in per]
        return [_to_state(bounds, state_device)] * batch
    if not (isinstance(bounds, (tuple, list)) and len(bounds) == 2):
        raise ValueError("bounds must be a (lb, ub) pair, a tensor of (min, max) rows or an object with lb and ub")

    def rows(b, name):
        per = _per_problem(b, batch, len(shape), name)
        if per is not None:
            return [_to_state(r, state_device) for r in per]
        return [_to_state(b, state_device) if isinstance(b, torch.Tensor) else b] * batch

    lb, ub = bounds
    return list(zip(rows(lb, "lb"), rows(ub, "ub"), strict=True))


def _start_batch(
    x0: Any,
    args: Sequence,
    max_batch: Any,
    callback: Callback | None,
    verbose: bool | int,
    state_device: str | torch.device,
) -> tuple[ProgressHandler | None, tuple, torch.device]:
    """The checks of every batched entry point; its progress handler, checked ``args`` and state device."""
    if not isinstance(x0, torch.Tensor) or not x0.is_floating_point() or x0.dim() < 1:
        raise TypeError("x0 must be a floating-point tensor of shape (B, *shape), one starting point per row")
    if x0.shape[0] == 0:
        raise ValueError("x0 must hold at least one problem (B >= 1)")
    if max_batch is not None and not (isinstance(max_batch, int) and max_batch >= 1):
        raise ValueError("max_batch must be a positive integer or None")
    state_device = torch.device(state_device)
    if state_device.type == "mps" and x0.dtype == torch.float64:
        raise ValueError("state_device is MPS, which has no float64: pass x0 in float32, or keep the state elsewhere")
    # One handler for the whole batch, so that its header comes once; each problem's records carry its row.
    progress = progress_handler(verbose)
    start_batched_run(callback)  # a printer reused from an earlier run prints this run's header
    return progress, _check_args(args, x0.shape[0]), state_device


def _solve_batch(
    solver: Callable,
    x0: torch.Tensor,
    answer: Answer,
    row_options: Callable[[int], dict[str, Any]],
    *,
    args: tuple,
    callback: Callback | None,
    max_batch: int | None,
    state_device: torch.device,
    run_id: int,
    **options: Any,
) -> BatchedOptimizeResult:
    """Run ``solver`` on each problem of the batch, its state on ``state_device``, answered by ``answer``.

    Problem ``i`` runs ``solver(_, x0[i], callback=..., **options, **row_options(i))`` as a generator of requests,
    with its callback seeing its own row (:func:`_row_callback`); the results are stacked on the device of ``x0``.
    """
    batch, shape, device = x0.shape[0], x0.shape[1:], x0.device
    host = x0.detach().to(state_device)
    requests = requests_of(solver)
    driver = BatchDriver(batch, answer, args=args, shape=shape, device=device, max_batch=max_batch, run_id=run_id)
    for i in range(batch):
        row = requests(_not_called, host[i], callback=_row_callback(callback, i, device), **options, **row_options(i))
        driver.adopt(i, row)
    _, results = driver.run()
    return _stack([results[i] for i in range(batch)], device, state_device, shape, x0.dtype)


def _least_squares_answer(
    system: Callable, value_fun: Callable | None, has_aux: bool, state_device, solve_device, solve_dtype
) -> Answer:
    """The answers of a least-squares batched run: the system's ``(loss, g, H)`` rows, or ``value_fun``'s losses.

    The losses of the replies are on ``state_device``, with the problems' states.
    """

    def answer(kind: str, x: torch.Tensor, chunk_args: tuple) -> tuple[Reply, None]:
        k = x.shape[0]
        with torch.no_grad():
            if kind == SYSTEM:
                out = system(x, *chunk_args)
                loss, g, H = _system_batch(out, k, has_aux, state_device, solve_device, solve_dtype)
                aux = AuxRows(out[3], k, torch.arange(k, device="cpu")) if has_aux else None
                return Reply(SYSTEM, loss, g, H, aux), None
            assert value_fun is not None  # a value request is only made with a value_fun
            return Reply(VALUE, _value_losses(value_fun(x, *chunk_args), k, state_device)), None

    return answer


def _system_batch(
    out: Any, k: int, has_aux: bool, state_device, solve_device, solve_dtype
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """A batched system's ``(loss, g, H)``, checked: ``loss`` on ``state_device``, ``g`` and ``H`` on the solve side."""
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
    # One transfer each: the losses stay in their dtype (their rounding noise is the objective's), on the state device.
    # All are
    # copies here: a system may write into the same output buffers at every call, and the replies of a call wait
    # for the other calls of the round (max_batch splits a group) before the problems take them.
    losses = loss.detach().to(state_device, copy=True)
    gs = _owned(transfer(g.detach(), solve_device, solve_dtype), g)
    Hs = _owned(transfer(H.detach(), solve_device, solve_dtype), H)
    return losses, gs, Hs


def _owned(moved: torch.Tensor, original: torch.Tensor) -> torch.Tensor:
    """``moved`` as a tensor of its own: a transfer that changed nothing returns the user's tensor itself."""
    return moved.clone() if moved.data_ptr() == original.data_ptr() else moved


def _check_losses(loss: Any, k: int, what: str) -> torch.Tensor:
    """``loss``, checked to be the tensor of shape ``(k,)`` that the batched function ``what`` must return."""
    if not isinstance(loss, torch.Tensor) or loss.shape != (k,):
        shape = tuple(loss.shape) if isinstance(loss, torch.Tensor) else type(loss).__name__
        raise ValueError(f"{what} called on {k} points must return losses of shape ({k},), not {shape}")
    return loss


def _value_losses(out: Any, k: int, state_device: torch.device) -> torch.Tensor:
    """The losses of a batched ``value_fun``, of shape ``(k,)``, checked, on ``state_device``."""
    loss = _check_losses(out[0] if isinstance(out, tuple) else out, k, "a batched value_fun")
    return loss.detach().to(state_device, copy=True)  # copied: value_fun may reuse its output buffer


def _stack(
    results: list[OptimizeResult],
    device: torch.device,
    state_device: torch.device,
    shape: torch.Size,
    dtype: torch.dtype,
) -> BatchedOptimizeResult:
    """The results of the problems as one :class:`BatchedOptimizeResult`, tensors on the device of ``x0``.

    The columns are made on ``state_device``, where the problems' results are (NaN where a problem has no value), and
    filled row by row as :func:`_from_columns` fills them; counts and flags are on the CPU.
    """
    batch, loss_dtype = len(results), results[0].fun.dtype
    columns: dict[str, Any] = {}
    for name, kind in _FIELDS.items():
        if kind in ("count", "flag"):
            columns[name] = torch.zeros(batch, dtype=torch.long if kind == "count" else torch.bool, device="cpu")
        elif kind in ("tensor", "optional"):
            point = name == "x" or name.endswith("_x")  # the shape of a problem's x; a loss is a scalar
            size, fill_dtype = ((batch, *shape), dtype) if point else ((batch,), loss_dtype)
            columns[name] = torch.full(size, math.nan, dtype=fill_dtype, device=state_device)
        else:
            columns[name] = [None] * batch
    return _from_columns(columns, dict(enumerate(results)), device)


def _from_columns(columns: dict[str, Any], results: dict[int, OptimizeResult], device: torch.device):
    """The :class:`BatchedOptimizeResult` of stacked columns, with the rows of ``results`` filled from them.

    The one place where a problem's :class:`piazzi.OptimizeResult` becomes a row: a run without phases fills every row
    (:func:`_stack`); the columns of the vectorised phases are complete.
    """
    for i, result in results.items():
        for name, kind in _FIELDS.items():
            value = getattr(result, name)
            if kind == "optional" and value is None:
                columns[name][i] = math.nan
            elif kind in ("tensor", "optional"):
                columns[name][i] = value.detach().reshape(columns[name][i].shape)
            else:  # a count, a flag, or an entry of a list
                columns[name][i] = value
    for name, kind in _FIELDS.items():
        if kind in ("tensor", "optional"):
            columns[name] = columns[name].to(device)
    return BatchedOptimizeResult(**columns)


def _row_callback(callback: Callback | None, i: int, device: torch.device):
    if callback is None:
        return None

    def notify(info: IterationInfo) -> bool | None:
        # The problem's state is on the state device: the callback sees it on the device of x0, as a single run would.
        info.x, info.fun, info.fun_start = info.x.to(device), info.fun.to(device), info.fun_start.to(device)
        if info.best_fun is not None:
            info.best_fun = info.best_fun.to(device)
        info.problem = i
        return callback(info)

    return notify


@dataclass
class _ProblemScales:
    """The ``x_scale`` of a batched run: each problem's own, and the scale of the problems of a call.

    Attributes:
        rows (list): each problem's ``x_scale`` as its solver takes it (the shared scale, or the problem's row).
        manifolds (list of Scaled): each problem's scaled manifold, which validates its scale.
        per_problem (bool): whether each problem has its own row; the rows then travel with ``args`` as their last
            entry (:meth:`with_args`), so that a call's rows get their own.
        shared (Tensor): the validated shared scale, when not ``per_problem``.
    """

    rows: list[Any]
    manifolds: list[Scaled]
    per_problem: bool
    shared: torch.Tensor

    def with_args(self, args: tuple) -> tuple:
        """``args`` with the stacked per-problem scales as their last entry, when there is one row per problem."""
        return (*args, torch.stack([m.scale for m in self.manifolds])) if self.per_problem else args

    def split(self, chunk_args: tuple) -> tuple[tuple, torch.Tensor]:
        """The user's rows of ``args`` for a call, and the scale of its problems: shared, or of shape ``(k, n)``."""
        return (chunk_args[:-1], chunk_args[-1]) if self.per_problem else (chunk_args, self.shared)


def _scales_of_problems(
    x_scale: Any, manifold: Manifold | None, batch: int, state_device: torch.device
) -> _ProblemScales:
    """Each problem's ``x_scale`` and scaled manifold, its scales on ``state_device``.

    ``x_scale`` is shared (a float, or a tensor or sequence of shape ``(n,)``) or one row per problem (shape
    ``(B, n)``); a sequence becomes a float64 tensor, as :class:`Scaled` keeps a float's precision, and float64 becomes
    float32 on MPS, which has no float64.
    """
    base = Euclidean() if manifold is None else manifold
    if isinstance(x_scale, (list, tuple)):  # a sequence of numbers, or of rows of numbers (one per problem)
        x_scale = torch.as_tensor(x_scale, dtype=torch.float64)
    if isinstance(x_scale, torch.Tensor):
        # On the state device, once: each problem's steps are there, and a scale left elsewhere would be checked and
        # copied for every problem and every step, waiting on the device each time.
        x_scale = _to_state(x_scale, state_device)
    rows = _per_problem(x_scale, batch, 1, "x_scale")  # a scale is a vector of tangent coordinates
    if rows is not None:
        manifolds = [Scaled(base, row) for row in rows]
        return _ProblemScales(list(rows), manifolds, True, manifolds[0].scale)
    shared = Scaled(base, x_scale)  # validates the scale once
    return _ProblemScales([x_scale] * batch, [shared] * batch, False, shared.scale)


def _with_x_scale(
    x_scale: XScale,
    manifold: Manifold | None,
    batch: int,
    system: Callable,
    value_fun: Callable | None,
    args: tuple,
    state_device: torch.device,
) -> tuple[list[Manifold | None], Callable, Callable | None, tuple]:
    """Each problem's scaled manifold, and the system that rescales the ``g`` and ``H`` of a call for its problems.

    ``x_scale`` is shared or per problem (:func:`_scales_of_problems`); ``system`` and ``value_fun`` are called without
    the scales. ``g`` and ``H`` are rescaled as :meth:`LocalQuadraticModel._scaled` does a single problem's, ``g * s``
    and ``(s H) s``, in the dtype and on the device of ``g``.
    """
    if isinstance(x_scale, str):
        raise ValueError(
            f"x_scale={x_scale!r} is not supported in a batched run: the scales of x_scale='jac' are observed along "
            "one run; pass a float or a tensor of scales (shared, or one row per problem)"
        )
    scales = _scales_of_problems(x_scale, manifold, batch, state_device)
    split = scales.split

    def scaled_system(x, *chunk_args):
        user_args, scale = split(chunk_args)
        out = system(x, *user_args)
        if not isinstance(out, (tuple, list)) or len(out) < 3:
            return out  # _system_batch reports the problem
        loss, g, H = out[0], out[1], out[2]
        s = transfer(scale, g.device, g.dtype)  # a scalar, (n,) shared, or (k, n) for the call's problems
        rows, cols = (s, s) if s.dim() == 0 else (s[..., :, None], s[..., None, :])
        return (loss, g * s, (rows * H) * cols, *out[3:])

    def scaled_value(x, *chunk_args):
        assert value_fun is not None  # only wrapped when given
        return value_fun(x, *split(chunk_args)[0])

    manifolds: list[Manifold | None] = list(scales.manifolds)
    return manifolds, scaled_system, None if value_fun is None else scaled_value, scales.with_args(args)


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
    state_device: str | torch.device = "cpu",
    solve_dtype: torch.dtype = torch.float64,
    solve_device: str | torch.device = "cpu",
    vectorised: bool | str = "auto",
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

    Each problem's solver state (its point, loss, damping or radius, bounds and scales) is kept on ``state_device``,
    the CPU by default, in the dtype of ``x0``; the points of a call move to the device of ``x0`` in one transfer, and
    its results come back in one (``g`` and ``H`` to ``solve_device`` in ``solve_dtype``). Each problem's solver
    reads its own small tensors one at a time to decide (accept a step, change the damping, stop): on the CPU these
    reads never wait on an accelerator, which is faster than keeping the state on the device of ``x0`` in the cases
    measured (see the user guide). A problem may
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
            manifold), as in :func:`piazzi.least_squares_system`: a float, a tensor (or sequence) of shape ``(n,)``
            shared by all problems, or a tensor (or nested sequence) of shape ``(B, n)``, one row per problem. Each
            problem runs in its own scaled coordinates, and the ``g`` and ``H`` of a call are rescaled for the problems
            in it, as a single run's are. ``system`` stays in the variables ``x``. ``x_scale="jac"`` is not supported in
            batched runs (its scales are observed along one run), nor is ``x_scale`` with ``method="trf"``, as in single
            runs. Default: ``None``
        bounds (tuple or Tensor, optional): ``(lb, ub)``, each a float, a tensor of shape ``shape`` shared by all
            problems, or a tensor of shape ``(B, *shape)``, one row per problem; or, as single runs take them, a tensor
            of ``(min, max)`` rows of shape ``(n, 2)`` (``(B, n, 2)`` per problem) or an object with ``lb`` and ``ub``.
            Default: ``None``
        value_fun (Callable, optional): ``value_fun(x, *args) -> loss`` of shape ``(k,)``, the loss alone, for the
            trial points that are only compared, as in :func:`piazzi.least_squares_system`. Default: ``None``
        callback (Callable, optional): ``callback(info)``, called after every iteration of each problem with its own
            :class:`piazzi.IterationInfo` (its iteration and counts), whose ``problem`` is the problem's row of ``x0``;
            returning ``True`` stops that problem alone (``"stopped by callback"``). Default: ``None``
        max_batch (int, optional): the most points in one call of ``system`` or ``value_fun``: a larger group is
            split into several calls. ``None`` puts every pending problem of a kind in one call. Default: ``None``
        state_device (str or torch.device, optional): where each problem's solver state is kept, apart from the device
            of ``x0`` where ``system`` runs. It must support the dtype of ``x0`` (MPS has no float64).
            Default: ``"cpu"``
        solve_dtype (torch.dtype, optional): the dtype of the normal equations. Default: ``torch.float64``
        solve_device (str or torch.device, optional): where the normal equations are solved. Default: ``"cpu"``
        vectorised (bool or str, optional): whether the method runs in vectorised phases: the problems at the same stage
            advance together in tensor operations (the linear solves in one batched LU, or for ``trf`` one batched
            eigendecomposition, the trial steps, the acceptance tests and backtracking, the damping or radius updates
            and the stopping tests), with the rules of a single run. This removes most of the per-problem Python work,
            which matters when the evaluations are cheap. The phases cover every method with the default dense linear
            solver and the state on the CPU: with every ``dogleg_type``, ``region`` and ``tr_solver``, with bounds and
            an ``x_scale`` (shared or one row per problem), a ``manifold``, ``has_aux``, ``callback`` and ``verbose``
            (each problem still costs some Python work per iteration with either of the last two). They do not cover
            another ``linear_solver``, inexact solves or another ``state_device``. ``"auto"`` uses them when they cover
            the run and there are at least 16 problems; ``True`` requires them (a run that they do not cover raises a
            :class:`ValueError`); ``False`` runs every problem in its generator. The iterations of a run in phases are
            not logged (see :mod:`logging`): use ``False`` for a record of each. Default: ``"auto"``
        **kwargs: other keyword arguments of the method's solver, :func:`piazzi.gauss_newton`, :func:`piazzi.dogleg` or
            :func:`piazzi.trf` (``max_iter``, ``step_tol``, ``tau``, ``damping``, ...), applied to every problem. A
            ``linear_solver`` that works on ``J`` or ``r`` (``"qr"``, ``"lsmr"``) is refused: the system gives the
            normal equations. ``verbose=True`` (or ``verbose=k``) prints each problem's iterations (every ``k``-th) with
            :func:`piazzi.print_progress`, one header for the batch and the problem's row of ``x0`` in a first column,
            before ``callback``.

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
    _check_x_scale(x_scale, method, kwargs.get("damping"))  # the refusals of single runs, with their messages
    _check_normal_equations_solver(kwargs.get("linear_solver"))
    progress, args, state_device = _start_batch(
        x0, args, max_batch, callback, kwargs.pop("verbose", False), state_device
    )
    batch, shape = x0.shape[0], x0.shape[1:]
    problem_bounds = _bounds_of_problems(bounds, batch, shape, state_device)
    manifolds: list[Manifold | None] = [manifold] * batch
    if x_scale is not None:
        manifolds, system, value_fun, args = _with_x_scale(
            x_scale, manifold, batch, system, value_fun, args, state_device
        )
    options: dict[str, Any] = dict(kwargs)
    if method in ("lm", "gn"):
        options["method"] = method
    if not (isinstance(vectorised, bool) or vectorised == "auto"):  # not 1 or 0, which equal True and False
        raise ValueError(f"vectorised must be True, False or 'auto', not {vectorised!r}")
    reason = _not_in_phases(method, state_device, options)
    if vectorised is True and reason is not None:
        raise ValueError(f"vectorised=True: the vectorised phases do not cover this run ({reason})")
    in_phases = reason is None and (vectorised is True or (vectorised == "auto" and batch >= PHASES_MIN_BATCH))
    run_id = new_run()
    log_batch_path(method, batch, in_phases, reason, run_id)
    if in_phases:
        result = _in_phases(
            method,
            x0,
            _least_squares_answer(system, value_fun, has_aux, state_device, solve_device, solve_dtype),
            manifold=manifold,
            manifolds=manifolds,
            bounds=None if bounds is None else problem_bounds,
            has_aux=has_aux,
            has_value_fun=value_fun is not None,
            callback=callback,
            progress=progress,
            args=args,
            max_batch=max_batch,
            state_device=state_device,
            solve_device=solve_device,
            solve_dtype=solve_dtype,
            options=options,
            run_id=run_id,
        )
    else:
        result = _solve_batch(
            {"dogleg": dogleg, "trf": trf}.get(method, gauss_newton),
            x0,
            _least_squares_answer(system, value_fun, has_aux, state_device, solve_device, solve_dtype),
            lambda i: {"manifold": manifolds[i], "bounds": problem_bounds[i]},
            args=args,
            callback=callback,
            verbose=progress or False,
            max_batch=max_batch,
            state_device=state_device,
            run_id=run_id,
            has_aux=has_aux,
            value_fun=None if value_fun is None else _not_called,
            solve_dtype=solve_dtype,
            solve_device=solve_device,
            **options,
        )
    log_batch_result(method, result.converged, run_id)
    return result


# The solvers that run in vectorised phases, by method: the solver of a single run, and the program.
_PHASES: dict[str, tuple[Callable, Any]] = {
    "lm": (gauss_newton, LevenbergMarquardtPhases),
    "gn": (gauss_newton, GaussNewtonPhases),
    "dogleg": (dogleg, DoglegPhases),
    "trf": (trf, TrustRegionReflectivePhases),
}


def _in_phases(
    method: str,
    x0: torch.Tensor,
    answer: Answer,
    *,
    manifold: Manifold | None,
    manifolds: list[Manifold | None],
    bounds: list | None,
    has_aux: bool,
    has_value_fun: bool,
    callback: Callback | None,
    progress: ProgressHandler | None,
    args: tuple,
    max_batch: int | None,
    state_device: torch.device,
    solve_device: str | torch.device,
    solve_dtype: torch.dtype,
    options: dict[str, Any],
    run_id: int,
) -> BatchedOptimizeResult:
    """Run ``method`` on every problem of ``x0`` in vectorised phases.

    ``manifolds`` are the problems' manifolds: ``manifold`` itself, or its rescalings by ``x_scale``, one object if all
    problems share it.
    """
    solver, phases = _PHASES[method]
    batch, shape, device = x0.shape[0], x0.shape[1:], x0.device
    host = x0.detach().to(state_device)
    requests = requests_of(solver)
    primer = requests(
        _not_called,
        host[0],
        manifold=manifolds[0],
        bounds=None if bounds is None else bounds[0],
        value_fun=_not_called if has_value_fun else None,
        solve_dtype=solve_dtype,
        solve_device=solve_device,
        has_aux=has_aux,
        **options,
    )
    with silence():  # a check of the options, not a run
        next(primer)  # the checks of a single run, with its messages, come before its first request
    primer.close()

    driver = BatchDriver(
        batch,
        answer,
        args=args,
        shape=shape,
        device=device,
        max_batch=max_batch,
        run_id=run_id,
        solve_device=solve_device,
    )
    x_scale = None
    if any(m is not manifolds[0] for m in manifolds):  # a scale per problem: the phases scale each step by its row
        x_scale = torch.stack([m.scale for m in manifolds if isinstance(m, Scaled)])
        manifold = Euclidean() if manifold is None else manifold
    else:
        manifold = manifolds[0]
    x = host.reshape(batch, -1).clone()
    if manifold is not None:  # as check_x0: onto the manifold
        x = torch.stack([manifold.project(row).reshape(-1) for row in x])
    defaults = {n: p.default for n, p in inspect.signature(requests).parameters.items() if p.default is not p.empty}
    report = None
    if callback is not None or progress is not None:
        rows = [_row_callback(callback, i, device) for i in range(batch)]
        report = BatchReport(method, run_id, shape, progress, rows.__getitem__)
    program = phases(
        driver,
        x,
        bounds=None if bounds is None else phases.bound_rows(bounds, x, shape),
        manifold=manifold,
        x_scale=x_scale,
        has_value_fun=has_value_fun,
        has_aux=has_aux,
        report=report,
        solve_device=solve_device,
        solve_dtype=solve_dtype,
        settings={**defaults, **options},
    )
    columns, _ = driver.run(program)
    assert columns is not None  # a run with a program has its columns
    columns["x"] = columns["x"].reshape(batch, *shape)
    columns["recorded_best_x"] = columns["recorded_best_x"].reshape(batch, *shape)
    return _from_columns(columns, {}, device)


def _not_in_phases(method: str, state_device: torch.device, options: dict[str, Any]) -> str | None:
    """Why the vectorised phases do not cover a batched run, or None if they do."""
    if state_device.type != "cpu":
        return f"state_device={state_device.type!r}: the state must be on the CPU"
    if options.get("linear_solver") not in (None, "dense"):
        return "a linear solver other than the dense one"
    other = sorted(set(options) - _PHASES[method][1].OPTIONS - {"linear_solver"})
    return ", ".join(other) or None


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
        bounds (tuple or Tensor, optional): shared or per problem, in the forms of
            :func:`piazzi.least_squares_system_batched`. Default: ``None``
        callback (Callable, optional): ``callback(info)`` after every iteration of each problem, with
            ``info.problem`` its row of ``x0``, as in :func:`piazzi.least_squares_system_batched`. Default: ``None``
        max_batch (int, optional): the most problems in one call (the autodiff call then holds ``n`` times as many
            rows). Default: ``None``
        **kwargs: other keyword arguments of :func:`piazzi.least_squares_system_batched` (``x_scale``, shared or
            per problem: the Jacobian is taken in the variables ``x`` and the normal equations rescaled, which a
            single run does with ``jac``; ``verbose``, ``state_device``, ``vectorised``, ``solve_dtype``, ...) and of
            the method's solver (``max_iter``, ``step_tol``, ``tau``, ``damping``, ...).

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
        """The loss, ``g`` and ``H`` of each row of a call, from residuals ``(k, m)`` and Jacobians ``(k, m, n)``."""
        if not robust:
            return 0.5 * (r * r).sum(-1), (J.mT @ r[..., None])[..., 0], J.mT @ J
        loss_value, d1, w = robust_terms(r, loss, f_scale, curvature)  # one cost per row; g and H as residual_model
        return loss_value, (J.mT @ (d1 * r)[..., None])[..., 0], J.mT @ (w[..., None] * J)

    def cost(r: torch.Tensor) -> torch.Tensor:
        return 0.5 * (r * r).sum(-1) if not robust else robust_cost_rows(r, loss, f_scale)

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

        aux_tensors = AuxTensors()  # jvp passes only tensors through has_aux

        def residuals(p):
            r, aux = _batched_residuals(fun(at(p), *rep_args), has_aux, n * k)
            return r, aux_tensors.split(aux)

        with quiet_jvp_warnings():
            evaluation = torch.func.jvp(residuals, (primal,), (tangent,), has_aux=True)
        assert len(evaluation) == 3  # jvp includes the auxiliary output when has_aux=True
        r_rep, jr, tensors = evaluation
        r = r_rep[:k]
        J = jacobian_in_dtype_of(jr.reshape(n, k, r_rep.shape[1]).permute(1, 2, 0), r)
        # The first block's rows of aux: the problems of the call at their own points.
        aux = aux_tensors.join(tensors, lambda t: t[:k]) if has_aux else None
        return J, r, aux

    def system(x, *chunk_args):
        k = x.shape[0]
        if jac is None:
            J, r, aux = forward_jacobian(x, chunk_args)
        else:
            r, aux = _batched_residuals(fun(x.clone(), *chunk_args), has_aux, k)
            J = jac(x.clone(), *chunk_args)  # each user function gets its own copy of the points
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
