"""Shared types and helpers."""

from __future__ import annotations

import contextlib
import math
import sys
import warnings
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import torch

# Pyright does not see this public re-export in the supported PyTorch versions.
LINALG_ERROR: type[Exception] = vars(torch.linalg)["LinAlgError"]


@dataclass
class IterationInfo:
    """State of a solver run, passed to ``callback`` after every iteration, accepted or not.

    Use the evaluation counts to plot progress against cost rather than iterations, which
    hide the evaluations a line search spends.

    Attributes:
        iteration (int): index of the iteration, from 0.
        x (Tensor): the current iterate, shaped like ``x0``: the new point after an accepted
            step, the unchanged point after a rejected one.
        fun (Tensor): the objective value at ``x`` (a scalar tensor).
        fun_start (Tensor): the objective value at the start of the iteration.
        aux (Any): the auxiliary output at ``x`` with ``has_aux=True``, detached, else
            ``None``.
        accepted (bool): whether the iteration's step was accepted.
        n_fun_grad (int): value-and-gradient evaluations so far, including this
            iteration's.
        n_fun (int): value-only evaluations so far: calls of the objective whose gradient is not
            computed (see :class:`piazzi.OptimizeResult`).
        n_system (int): evaluations of second-order information so far (see
            :class:`piazzi.OptimizeResult`).
        best_fun (Tensor): the lowest finite objective value evaluated so far (a scalar tensor),
            which :class:`piazzi.OptimizeResult` reports if the run stops now, for the
            :class:`torch.optim.Optimizer` methods of :func:`piazzi.minimize`, which are not
            monotone. The non-monotone GLL and Zhang-Hager searches of :func:`piazzi.lbfgs`,
            :func:`piazzi.bfgs` and :func:`piazzi.gauss_newton` report the loss of the point they
            would return, the lowest accepted loss up to rounding noise (``gll_memory=1`` and
            ``zh_eta=0`` recover ordinary Armijo and report ``fun``).
            Other solvers and wrappers report ``fun`` (some SciPy methods can be non-monotone).
        n_linear_iter (int): iterations reported by built-in iterative linear solves so far.
    """

    iteration: int
    x: torch.Tensor
    fun: torch.Tensor
    fun_start: torch.Tensor
    aux: Any
    accepted: bool
    n_fun_grad: int = 0
    n_fun: int = 0
    n_system: int = 0
    best_fun: torch.Tensor | None = None
    n_linear_iter: int = 0

    def __post_init__(self):
        if self.best_fun is None:
            self.best_fun = self.fun

    def evaluation_cost(self, *, fun: float = 1.0, fun_grad: float = 2.0, system: float | None = None) -> float:
        """Weighted count of the evaluations so far, in units of one value-only evaluation.

        Returns ``fun * n_fun + fun_grad * n_fun_grad + system * n_system``, so that runs of
        solvers that ask for different kinds of evaluation compare at equal cost, as a curve
        of ``info.fun`` against the cost in a callback or as one number per result. The
        defaults count a value-and-gradient evaluation as two value-only ones (reverse-mode
        autograd adds about one forward pass) and an evaluation of second-order information
        as ``1 + n`` for ``n = x.numel()`` variables: the value and ``n`` derivative products,
        as for a Jacobian built by forward-mode autograd. Measure the weights for an
        expensive objective (rendering, for example) and pass them: ``system=2`` suits
        SciPy's Hessian-vector products, each about one value-and-gradient evaluation.

        Keyword Args:
            fun (float, optional): the cost of a value-only evaluation (``n_fun``). Default: ``1.0``
            fun_grad (float, optional): the cost of a value-and-gradient evaluation
                (``n_fun_grad``). Default: ``2.0``
            system (float, optional): the cost of an evaluation of second-order information
                (``n_system``); ``None`` means ``1 + x.numel()``. Default: ``None``

        Returns:
            float: the weighted count.

        Example::

            >>> info = piazzi.IterationInfo(
            ...     0, torch.zeros(3), torch.tensor(1.0), torch.tensor(2.0), None, True,
            ...     n_fun_grad=10, n_fun=4, n_system=2,
            ... )
            >>> info.evaluation_cost()  # 4 + 2 * 10 + (1 + 3) * 2
            32.0
            >>> info.evaluation_cost(fun=0.5, fun_grad=1.0, system=2.0)  # in value-and-gradient units
            16.0
        """
        return _evaluation_cost(self, fun, fun_grad, system)


@dataclass
class OptimizeResult:
    """Outcome of a solver run, returned by every solver and wrapper.

    Attributes:
        x (Tensor): the solution, with the shape, dtype and device of ``x0``. Non-monotone GLL
            and Zhang-Hager backtracking return the best accepted point (to rounding noise, see
            :func:`piazzi.lbfgs`). The :class:`torch.optim.Optimizer`
            methods of :func:`piazzi.minimize` return the best point evaluated, which may also
            be an earlier iterate. The other native solvers return the last iterate, and the
            SciPy wrappers return SciPy's own result.
        fun (Tensor): the objective value at ``x`` (for least squares, the cost, not the
            residuals).
        aux (Any): the auxiliary output at ``x`` with ``has_aux=True``, detached, else
            ``None``.
        n_iter (int): number of iterations.
        n_fun_grad (int): value-and-gradient evaluations.
        n_fun (int): value-only evaluations: calls of the objective whose gradient is not
            computed, such as the rejected trials of an Armijo line search (which skip the
            backward pass), finite differences, residual-only evaluations of least squares, and
            every call of the derivative-free methods of :func:`piazzi.scipy.minimize`
            (Nelder-Mead, Powell, COBYLA, COBYQA), which run the objective under
            ``torch.no_grad()``.
        n_system (int): evaluations of second-order information: the normal equations of
            Gauss-Newton / Levenberg-Marquardt, or SciPy's Hessian or Hessian-vector
            products. :meth:`evaluation_cost` weighs the three counts into one number.
        converged (bool): whether the run stopped at a minimiser to working precision or an enabled tolerance: on a
            step or decrease below tolerance (``step_tol``, rounding noise, or an
            optimiser's own tolerances), at a zero gradient or one below ``gtol``, or with no free parameters.
        message (str): why the run stopped.
        raw (Any): the backend's own result object for third-party wrappers
            (:mod:`piazzi.scipy`), or the optimiser for :class:`torch.optim.Optimizer`
            methods; ``None`` for the native solvers.
        n_linear_iter (int): iterations reported by built-in CG, iterative Schur and LSMR,
            including work on rejected trials, distance checks and CG breakdowns (counted by
            the operator products made). Direct solves and custom solvers do not add to this count.
    """

    x: torch.Tensor
    fun: torch.Tensor
    aux: Any
    n_iter: int
    n_fun_grad: int = 0
    n_fun: int = 0
    n_system: int = 0
    converged: bool = False
    message: str = ""
    raw: Any = None
    n_linear_iter: int = 0

    def evaluation_cost(self, *, fun: float = 1.0, fun_grad: float = 2.0, system: float | None = None) -> float:
        """Weighted count of the run's evaluations, in units of one value-only evaluation.

        The same as :meth:`piazzi.IterationInfo.evaluation_cost`, for the whole run:
        ``fun * n_fun + fun_grad * n_fun_grad + system * n_system``.

        Keyword Args:
            fun (float, optional): the cost of a value-only evaluation (``n_fun``). Default: ``1.0``
            fun_grad (float, optional): the cost of a value-and-gradient evaluation
                (``n_fun_grad``). Default: ``2.0``
            system (float, optional): the cost of an evaluation of second-order information
                (``n_system``); ``None`` means ``1 + x.numel()``. Default: ``None``

        Returns:
            float: the weighted count.
        """
        return _evaluation_cost(self, fun, fun_grad, system)


def _evaluation_cost(
    counts: IterationInfo | OptimizeResult, fun: float, fun_grad: float, system: float | None
) -> float:
    if system is None:
        system = 1.0 + counts.x.numel()
    return float(fun * counts.n_fun + fun_grad * counts.n_fun_grad + system * counts.n_system)


Callback = Callable[[IterationInfo], "bool | None"]


def split_aux(out, has_aux: bool):
    if has_aux:
        if not isinstance(out, tuple) or len(out) != 2:
            raise ValueError("with has_aux=True the function must return (value, aux)")
        return out
    return out, None


def detach_tree(aux, *, clone=False):
    """Detach every tensor in a nested dict, list or tuple, optionally copying it."""
    if isinstance(aux, torch.Tensor):
        return aux.detach().clone() if clone else aux.detach()
    if isinstance(aux, dict):
        return {k: detach_tree(v, clone=clone) for k, v in aux.items()}
    if isinstance(aux, (list, tuple)):
        items = (detach_tree(v, clone=clone) for v in aux)
        return type(aux)(*items) if isinstance(aux, tuple) and hasattr(aux, "_fields") else type(aux)(items)
    return aux


def check_x0(x0: torch.Tensor, manifold=None) -> tuple[torch.Tensor, torch.Size]:
    """An owned flat copy of ``x0`` and its shape; on a manifold, ``x0`` moved onto it with ``manifold.project``."""
    if not isinstance(x0, torch.Tensor) or not x0.is_floating_point():
        raise TypeError("x0 must be a floating-point tensor")
    x = x0.detach().reshape(-1).clone()
    if manifold is not None:
        x = manifold.project(x).reshape(-1)
    return x, x0.shape


def transfer(t: torch.Tensor, device, dtype: torch.dtype) -> torch.Tensor:
    """Move ``t`` to ``device`` and cast it to ``dtype``, casting on the side that supports the wider dtype.

    Narrowing (float64 -> float32) casts first, since the target device may lack float64 (MPS);
    widening moves first, since the source device may lack it.
    """
    if torch.finfo(dtype).bits < torch.finfo(t.dtype).bits:
        return t.to(dtype).to(device)
    return t.to(device).to(dtype)


def host_scalars(*values: torch.Tensor) -> list[float]:
    """Read scalar diagnostics with a single synchronisation on an accelerator."""
    return [v.item() for v in values] if values[0].device.type == "cpu" else stacked_scalars(values)


def stacked_scalars(values: tuple[torch.Tensor, ...]) -> list[float]:
    """The values, of one entry each, read together: the read of :func:`host_scalars` on an accelerator.

    Each is made 0-d first, as ``.item()`` would read it: a loss of shape ``(1,)`` stacks with a 0-d slope.
    """
    return torch.stack([v.reshape(()) for v in values]).tolist()


# How many units in the last place an entry of x may change by and still count as unmoved.
# Tuned on a float32 benchmark (Rosenbrock from random starts, SE(3) registration with data
# perturbed by an ulp, robust and far-off exponential fits, scaled objectives, runs capped by
# max_iter; see #19 and #25): there, it let every run that reached a minimiser report
# convergence, and no run that had not. 32 left an L-BFGS registration on 1 in 200 perturbed
# data sets one step short (45 ulps), so 64 leaves a margin. A heuristic, not a guarantee.
RESOLUTION_ULPS = 64


def entry_scales(manifold, x: torch.Tensor) -> torch.Tensor:
    """The scale of each entry of ``x``, floored at ``sqrt(eps)`` times the largest one.

    The scale is ``|x|``, or the manifold's :meth:`~piazzi.Manifold.entry_scale`. The floor
    gives entries at or near 0 (a parameter whose value is 0, a translation at the origin) a
    usable scale, and is small enough that a small parameter next to a large one still moves
    visibly.
    """
    scale = x.abs() if manifold is None else manifold.entry_scale(x)
    return scale.clamp(min=torch.finfo(x.dtype).eps ** 0.5 * scale.max().item())


def within(manifold, x: torch.Tensor, x_new: torch.Tensor, relative: float) -> bool:
    """Whether every entry of ``x_new`` is within ``relative`` times its scale of ``x``."""
    return bool(((x_new - x).abs() <= relative * entry_scales(manifold, x)).all())


def unmoved(manifold, x: torch.Tensor, x_new: torch.Tensor) -> bool:
    """Whether ``x_new`` is within the resolution of ``x``.

    That is, every entry is within ``RESOLUTION_ULPS`` units in the last place of its scale
    (see :func:`entry_scales`). A Newton-like step (the Gauss-Newton step, an L-BFGS step from its memory) estimates the
    distance to the minimiser, so when it leaves ``x`` unmoved in this sense, ``x`` is a
    minimiser to working precision and any change in the loss along the step is rounding
    noise. Comparing points entry by entry (rather than the step with ``max|x|``) keeps small
    parameters next to large ones from counting as converged early, and works on manifolds,
    where the step lives in tangent coordinates.
    """
    return within(manifold, x, x_new, RESOLUTION_ULPS * torch.finfo(x.dtype).eps)


def check_tolerances(ftol: float, gtol: float, xtol: float) -> None:
    """Raise ``ValueError`` unless ``ftol``, ``gtol`` and ``xtol`` are non-negative numbers."""
    for name, value in (("ftol", ftol), ("gtol", gtol), ("xtol", xtol)):
        if not value >= 0:
            raise ValueError(f"{name} must be non-negative, got {value!r}")


def function_change_small(ftol: float, f_old: float, f_new: float) -> bool:
    """Whether ``|f_old - f_new| <= ftol * max(|f_old|, |f_new|, tiny)``; never for ``ftol = 0``."""
    return ftol > 0 and abs(f_old - f_new) <= ftol * max(abs(f_old), abs(f_new), sys.float_info.min)


def rounding_noise(value: float, dtype: torch.dtype) -> float:
    """The rounding noise of a loss ``value`` computed in ``dtype``: ``8 * eps * abs(value)``.

    Two evaluations of the same loss on different code paths, or at points that rounding cannot tell apart, may differ
    by this much; the solvers treat a change of the loss within it as no change.
    """
    return 8 * torch.finfo(dtype).eps * abs(value)


def below_noise(pred: float, f_new: float, f_val: float, dtype: torch.dtype) -> bool:
    """Whether a model predicts less than the rounding noise of ``f_val`` and the loss did not measurably rise.

    ``pred`` is the predicted decrease, ``f_new`` the loss at the trial point and ``f_val`` the current one. A failed
    trial for which this holds says that the current point is a minimiser to working precision.
    """
    noise = rounding_noise(f_val, dtype)
    return pred <= noise and math.isfinite(f_new) and f_new <= f_val + noise


def gradient_small(gtol: float, g_max: float) -> bool:
    """Whether the max-norm of the gradient is at most ``gtol``; never for ``gtol = 0``."""
    return gtol > 0 and g_max <= gtol


def relative_step_small(xtol: float, x: torch.Tensor, x_new: torch.Tensor) -> bool:
    """Whether ``|x_new - x| <= xtol * (xtol + |x|)`` in the 2-norm; never for ``xtol = 0``.

    As in Ceres Solver, the norms are those of the stored point: for a point on a manifold the
    change of its entries (the matrix of a pose, say), not of the tangent step, whose units
    (radians next to lengths) have no common scale to compare with ``|x|``.
    """
    if not xtol > 0:
        return False
    return torch.linalg.vector_norm(x_new - x).item() <= xtol * (xtol + torch.linalg.vector_norm(x).item())


def retract(manifold, x: torch.Tensor, d: torch.Tensor) -> torch.Tensor:
    """``x + d`` on a flat point, or ``manifold.plus(x, d)`` when a manifold is given."""
    return x + d if manifold is None else manifold.plus(x, d)


@contextlib.contextmanager
def quiet_jvp_warnings():
    """Silence a spurious warning about ``torch.jit.script`` on forward-mode AD calls.

    Forward-mode AD makes torch load its JVP decompositions, which call ``torch.jit.script``
    internally in torch 2.15 and earlier. That warns that ``torch.jit.script`` is deprecated
    and, on Python 3.14 and later, that it "is not supported in Python 3.14+". Neither
    applies to piazzi, which never scripts anything itself. Fixed upstream by
    https://github.com/pytorch/pytorch/pull/203621 (landed 2026-11-09, after 2.15.0); drop
    this filter once the minimum torch version includes it, after checking that neither
    warning appears on the newest Python in CI.
    """
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            r"`torch\.jit\.script` is (deprecated|not supported in Python 3\.14\+)",
            FutureWarning,
            r"torch\.jit",
        )
        yield
