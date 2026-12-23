"""A ``scipy.optimize.minimize``-style front end for piazzi's scalar minimisers."""

from __future__ import annotations

import importlib
import inspect
from collections.abc import Callable
from typing import Any

import torch

from ._hzcg import hzcg
from ._lbfgs import bfgs, lbfgs
from ._manifolds import Manifold, XScale
from ._progress import progress_handler, with_printer
from ._results import Callback, OptimizeResult
from ._torch_optim import torch_optimizer

__all__ = ["MINIMIZE_METHODS", "minimize"]

#: Scalar minimisers available to :func:`piazzi.minimize` by name: ``"lbfgs"``, ``"bfgs"``, ``"hzcg"``, and
#: ``"torchmin-<method>"`` once :mod:`piazzi.torchmin` is imported (``piazzi.minimize`` does so
#: when it meets such a name). To add one, register a callable
#: ``method(fun, x0, *, has_aux, callback, **options)`` under a lower-case name.
#: :func:`piazzi.minimize` passes ``manifold=`` only when one is given, so a method that
#: doesn't support manifolds need not accept it.
MINIMIZE_METHODS: dict[str, Callable[..., OptimizeResult]] = {
    "lbfgs": lbfgs,
    "bfgs": bfgs,
    "hzcg": hzcg,
}

# Optional backends register their methods, under a prefix, when their module is imported;
# a prefixed name that isn't registered yet imports the module that owns the prefix.
_BACKEND_MODULES = {"torchmin-": "piazzi.torchmin"}


def minimize(
    fun: Callable,
    x0: torch.Tensor,
    method: str | type[torch.optim.Optimizer] = "lbfgs",
    *,
    has_aux: bool = False,
    manifold: Manifold | None = None,
    x_scale: XScale | None = None,
    bounds: Any = None,
    callback: Callback | None = None,
    verbose: bool | int = False,
    options: dict[str, Any] | None = None,
) -> OptimizeResult:
    """Minimise a scalar function of a tensor, like :func:`scipy.optimize.minimize`.

    Gradients come from autograd. As in SciPy, ``method`` names the solver and its settings
    go in ``options``. :func:`piazzi.scipy.minimize` has the same calling convention and runs
    SciPy's methods, so you can swap backends to compare them.

    ``method="hzcg"`` runs :func:`piazzi.hzcg`, Hager-Zhang nonlinear conjugate
    gradients with a fixed number of state vectors. It defaults to a Hager-Zhang
    line search and, with ``gtol=None``, to a gradient tolerance relative to the
    initial gradient and the rounding of the point, as :func:`piazzi.hzcg` describes.

    ``method`` can also be a :class:`torch.optim.Optimizer` subclass, such as
    :class:`torch.optim.LBFGS` or :class:`torch.optim.Adam`. ``options`` then holds its
    constructor arguments (``lr``, ``line_search_fn``, ...) plus piazzi's ``max_iter``
    (default ``100``), ``step_tol`` (stop once a step is below it in max-norm; off by
    default, since some optimisers, such as Rprop, skip steps) and, for LBFGS,
    ``max_eval``. Each iteration is one optimiser step, ``callback`` is called after each,
    and every evaluation computes the value and gradient together.
    Non-monotone GLL and Zhang-Hager backtracking return the best accepted point, as
    documented by :func:`piazzi.lbfgs`. Ordinary Armijo (including the degenerate GLL
    and Zhang-Hager settings) and strong Wolfe are monotone, so the last iterate is the
    best. Hager-Zhang returns the last iterate and may allow increases bounded by
    ``hz_epsilon``. The :class:`torch.optim.Optimizer` methods return the best point
    evaluated, which may be an earlier iterate.

    A non-finite value or gradient is treated as an uphill step: the line search of
    :class:`torch.optim.LBFGS` shrinks the step instead of failing, a run that ends on such a point
    stops with ``"non-finite value"`` at the best point, and one whose line search gives up without
    moving, or creeps along the edge of the undefined region, reports ``converged=False``. An exception
    raised by the optimiser after it met a non-finite point also ends the run at the best point, with
    ``converged=False`` and a message; any other exception, and every one raised by ``fun``, propagates.

    :class:`torch.optim.LBFGS` runs one L-BFGS iteration per step, with ``max_iter``,
    ``max_eval`` (default ``max_iter * 5 // 4``) and its ``tolerance_grad`` and
    ``tolerance_change`` tests applied to the whole run, so it follows the same path as a
    single upstream ``step`` call. The point its line search accepts is not evaluated twice.
    ``result.raw`` is the optimiser. :class:`torch.optim.Optimizer` methods have neither ``x_scale``
    nor manifolds of their own: with ``x_scale`` alone, the optimiser works in ``y = x / x_scale``, an
    exact change of variables; with ``manifold``, it works in the tangent coordinates of a chart at
    ``x0``, fixed by default, or moved to the new point after every iteration with
    ``options={"manifold_recentering": True}`` (see the manifolds guide). ``fun``, the callback and
    ``result.x`` see ``x``; the parameters in ``result.raw`` are the optimiser's own variables.

    The result and every :class:`piazzi.IterationInfo` count the evaluations by kind, since
    their costs differ: ``n_fun_grad`` for value-and-gradient evaluations and ``n_fun`` for
    value-only ones, whose gradient is not computed (the rejected trials of the default
    Armijo line search skip the backward pass). To compare with a derivative-free method,
    run :func:`piazzi.scipy.minimize` with ``method="Nelder-Mead"``, ``"Powell"``,
    ``"COBYLA"`` or ``"COBYQA"`` on the same ``fun``: it calls ``fun`` under
    ``torch.no_grad()`` and counts every call in ``n_fun``.
    :meth:`piazzi.OptimizeResult.evaluation_cost` (and the same method of ``info`` in a
    callback) weighs the counts into one number, so the runs compare at equal cost.

    Args:
        fun (Callable): ``fun(x) -> loss``, or ``(loss, aux)`` with ``has_aux=True``, where
            ``loss`` is a scalar tensor differentiable with respect to ``x`` and ``x`` has
            the shape of ``x0``.
        x0 (Tensor): starting point, of any shape, or a point on ``manifold``.
        method (str or type, optional): a name from :data:`piazzi.MINIMIZE_METHODS` (case
            insensitive; ``"lbfgs"``, that is :func:`piazzi.lbfgs`, ``"bfgs"``, that is :func:`piazzi.bfgs`,
            ``"hzcg"``, that is :func:`piazzi.hzcg`, or
            ``"torchmin-bfgs"``, ``"torchmin-trust-exact"``, ... for the methods of
            :func:`piazzi.torchmin.minimize`, which needs pytorch-minimize), or a
            :class:`torch.optim.Optimizer` subclass (the class, not an instance). Default: ``"lbfgs"``

    Keyword Args:
        has_aux (bool, optional): whether ``fun`` also returns an auxiliary output (any tree
            of tensors), returned detached in ``result.aux`` and ``info.aux``.
            Default: ``False``
        manifold (Manifold, optional): keeps ``x`` on a manifold such as
            :class:`piazzi.SE3`; see :func:`piazzi.lbfgs`. A :class:`torch.optim.Optimizer` and the
            pytorch-minimize methods work in a chart fixed at ``x0``. Default: ``None``
        x_scale (float or Tensor, optional): the characteristic size of each variable, as in
            :func:`scipy.optimize.least_squares`; see :func:`piazzi.lbfgs`.
            Supported by every method that takes the keyword: the native ``"lbfgs"``, ``"bfgs"``
            and ``"hzcg"``, the pytorch-minimize methods and :class:`torch.optim.Optimizer` methods
            (the last two by an exact change of variables, or in the chart with a manifold).
            With ``bounds`` (``"lbfgs"``), as in :func:`piazzi.lbfgs`. Default: ``None``
        bounds (tuple or Tensor, optional): as in :func:`piazzi.lbfgs`: ``(lb, ub)``, an ``(n, 2)`` tensor or a
            :class:`scipy.optimize.Bounds`, to
            minimise subject to ``lb <= x <= ub``. Only ``method="lbfgs"`` supports it (L-BFGS-B, see
            :func:`piazzi.lbfgs`); other methods and the ``torch.optim`` optimisers raise a
            :class:`ValueError`. Default: ``None``
        callback (Callable, optional): called with an :class:`piazzi.IterationInfo` after
            every iteration; returning ``True`` stops the run. Default: ``None``
        verbose (bool or int, optional): print a table of the run's progress with
            :func:`piazzi.print_progress` before calling ``callback``: ``True`` prints every
            iteration and an integer ``k`` every ``k``-th one. Default: ``False``
        options (dict, optional): settings for the method, for example
            ``{"max_iter": 500, "step_tol": 1e-8}``. Default: ``None``

    Returns:
        OptimizeResult: the method's result; see :func:`piazzi.lbfgs`.

    See Also:
        - :func:`piazzi.lbfgs`: the default method, which documents its ``options``.
        - :func:`piazzi.bfgs`: BFGS with a dense inverse Hessian, for problems with few variables.
        - :func:`piazzi.hzcg`: Hager-Zhang nonlinear conjugate gradients.
        - :func:`piazzi.scipy.minimize`: the same problem with SciPy's methods.
        - :func:`piazzi.minimize_batched`: many independent problems of one shape, in batched calls.

    Example::

        >>> def rosenbrock(x):
        ...     return (100 * (x[1:] - x[:-1] ** 2) ** 2 + (1 - x[:-1]) ** 2).sum()
        >>> x0 = torch.tensor([-1.2, 1.0], dtype=torch.float64)
        >>> piazzi.minimize(rosenbrock, x0).x
        tensor([1.0000, 1.0000], dtype=torch.float64)
        >>> res = piazzi.minimize(rosenbrock, x0, method=torch.optim.LBFGS, options={"line_search_fn": "strong_wolfe"})
        >>> res.x
        tensor([1.0000, 1.0000], dtype=torch.float64)
    """
    progress = progress_handler(verbose)
    if isinstance(method, type) and issubclass(method, torch.optim.Optimizer):
        if bounds is not None:
            raise ValueError("bounds= is not supported with torch.optim optimisers; use method='lbfgs'")
        if progress is not None:  # not as verbose=, which may be an option of the optimiser
            callback = with_printer(callback, progress)
        return torch_optimizer(
            fun, x0, method, has_aux=has_aux, callback=callback, manifold=manifold, x_scale=x_scale, **(options or {})
        )
    if not isinstance(method, str):
        raise TypeError(
            f"method must be a name from {sorted(MINIMIZE_METHODS)} or a torch.optim.Optimizer subclass"
            f" (the class, not an instance), got {method!r}"
        )
    key = method.lower()
    if key not in MINIMIZE_METHODS:
        for prefix, module in _BACKEND_MODULES.items():
            if key.startswith(prefix):
                importlib.import_module(module)  # registers its methods; raises if the backend is missing
    if key not in MINIMIZE_METHODS:
        raise ValueError(f"method must be one of {sorted(MINIMIZE_METHODS)}, got {method!r}")
    extra: dict[str, Any] = {} if manifold is None else {"manifold": manifold}  # methods need not know manifolds
    if x_scale is not None:
        # A method supports x_scale if it takes the keyword: the native ones and those of the backends do.
        if "x_scale" not in inspect.signature(MINIMIZE_METHODS[key]).parameters:
            raise ValueError(f"x_scale= is not supported with method={method!r}")
        extra["x_scale"] = x_scale
    if progress is not None:
        if f"{getattr(MINIMIZE_METHODS[key], '__module__', None)}.".startswith("piazzi."):
            if "verbose" in (options or {}):
                raise TypeError("pass verbose as an argument of minimize or in options, not both")
            extra["verbose"] = progress  # only piazzi's own methods take the handler
        else:  # a method registered by the user need not know verbose, or may mean something else by it
            callback = with_printer(callback, progress)
    if bounds is not None:
        if key != "lbfgs":
            raise ValueError(f"bounds= is only supported with method='lbfgs', got {method!r}")
        extra["bounds"] = bounds
    return MINIMIZE_METHODS[key](fun, x0, has_aux=has_aux, callback=callback, **extra, **(options or {}))
