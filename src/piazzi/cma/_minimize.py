"""PyTorch front end for ``cma.CMAEvolutionStrategy``: CMA-ES on a scalar function written in PyTorch."""

from __future__ import annotations

import math
import sys
import warnings
from collections.abc import Callable
from typing import Any

import cma
import numpy as np
import torch

from .._batch import evaluate_population
from .._bounds import parse_bounds
from .._charts import FixedAnchor, chart_for
from .._logging import logged_backend
from .._manifolds import Manifold, XScale, vector_scale
from .._numpy import n2t, t2n
from .._poll import noise, poll_points, poll_step
from .._progress import with_progress
from .._results import Callback, IterationInfo, OptimizeResult
from .._tensors import check_x0, detach_tree

__all__ = ["minimize"]

# The reasons of cma's stop() that say the search has settled: the spread of the values (tolfun, tolfunhist, tolfunrel)
# or of the samples (tolx), or the progress of the mean (tolstagnation, tolxstagnation), fell below a tolerance. The
# others are limits (maxfevals, maxiter, timeout), a target value (ftarget), signs of trouble (tolupsigma, tolfacupx,
# tolconditioncov, noeffectaxis, noeffectcoord), or tolflatfitness: a generation whose values are all equal, as on a
# plateau, or in float32 wherever the values round to the same number (on the NIST problems in float32, a third of the
# runs that stopped on it had fewer than two correct digits). cma's tolerances are absolute, so a settled run
# converged only if its final distribution is narrow and the final poll confirms it: see minimize and piazzi._poll.
_SETTLED = ("tolfun", "tolfunhist", "tolfunrel", "tolx", "tolstagnation", "tolxstagnation")
# Options the wrapper sets unless the user does: quiet (cma's own warnings still reach Python's warnings), no output
# files, and no signals file: by default cma reads options from cma_signals.in in the working directory at every
# iteration.
_QUIET = {"verbose": -1, "verb_disp": 0, "verb_log": 0, "signals_filename": ""}
# cma reports re-parametrising an ill-conditioned covariance matrix (its conditioncov_alleviate option) as a
# UserWarning, about solutions injected with es.inject, which the wrapper never uses: it is information, not a problem.
# Silenced for the run only. Remove the filter if cma stops reporting it as a warning.
_ALLEVIATE_MESSAGE = r"\s*geno-pheno transformation introduced based on the\s+current covariance matrix"
# Options that have an argument of their own in minimize.
_ARGUMENTS = {"bounds": "bounds=", "CMA_stds": "x_scale=", "randn": "options['seed']"}


@logged_backend("cma")
def minimize(
    fun: Callable,
    x0: torch.Tensor,
    *,
    sigma0: float = 0.5,
    bounds: Any = None,
    manifold: Manifold | None = None,
    x_scale: XScale | None = None,
    has_aux: bool = False,
    callback: Callback | None = None,
    verbose: bool | int = False,
    final_poll: bool = False,
    options: dict[str, Any] | None = None,
    fun_batch: Callable | None = None,
) -> OptimizeResult:
    """Minimise a scalar function with CMA-ES, the covariance matrix adaptation evolution strategy, from ``x0``.

    The calling convention of :func:`piazzi.scipy.minimize`, for the ``cma`` package's
    ``CMAEvolutionStrategy``: a derivative-free, population-based method, which samples a generation of
    points from a normal distribution centred at ``x0`` with standard deviation ``sigma0`` (times
    ``x_scale``), and adapts the distribution's mean, step size and covariance to the best of them. It
    searches more globally than a local method and is a baseline for problems with several nearby
    minima, at the cost of many more evaluations.

    Every evaluation is value-only, under ``torch.no_grad()``, and counted in ``n_fun``: ``x0`` first,
    then each point of each generation. ``fun_batch``, if given, evaluates a whole generation in one call
    and counts as one evaluation per point, so ``n_fun`` counts evaluations, not calls. An iteration is a
    generation: ``callback`` receives a :class:`piazzi.IterationInfo` after each one, with the best
    point evaluated so far (``accepted`` says whether the generation improved on it), and returning True
    stops the run. ``n_iter`` counts the generations.

    A non-finite value is never accepted: the point is ranked below every finite point of its
    generation (cma would replace a NaN by the median of the generation), and the run goes on. A
    generation with no finite value stops the run. An exception raised by ``fun`` propagates.

    The options are cma's (``popsize``, ``maxfevals``, ``maxiter``, ``tolx``, ``tolfun``,
    ``BoundaryHandler``, ...; see ``cma.CMAOptions()``), with its defaults, except that the run is
    quiet (no output files, no display, and no options read from a ``cma_signals.in`` file), and
    ``seed`` (Default: ``0``) seeds a NumPy generator of the run's own, so that a run is deterministic
    and leaves NumPy's global random state alone (cma's own ``seed`` reseeds ``numpy.random``). cma checks
    ``maxfevals`` and ``maxiter`` after each generation, so a run can exceed ``maxfevals`` by up to a
    generation, plus the evaluations of ``x0``, of the final mean and of the final poll. When cma stops on its own
    criteria, the mean of the final distribution, often better than every point sampled, is
    evaluated once more (cma's ``eval_final_mean``), unless the evaluations reached ``maxfevals``.

    cma's tolerances say that the search has settled, not that it reached a minimiser: they are
    absolute (``tolfun=1e-11`` in the units of ``fun``), so on a problem whose values are small they
    stop the run before ``x`` is resolved, and a stalled search meets them too. So a run converged
    only when cma stops because the search has settled (the spread of the values or of the samples,
    or the progress of the mean, fell below one of its tolerances: ``tolfun``, ``tolfunhist``,
    ``tolfunrel``, ``tolx``, ``tolstagnation`` or ``tolxstagnation``) and the checks below pass, with
    ``h = eps ** (1/3)`` (``6e-6`` in float64, ``5e-3`` in float32) and the size of each variable
    ``max(abs(y_i), x_scale_i)`` in cma's variables (``x_scale`` is 1 by default):

    - always, the final distribution must be narrow: its standard deviation in each variable is at
      most ``h`` times the size of the variable at the mean. This costs nothing, and sees an
      ill-conditioned valley, along which the distribution stays wide;
    - with ``final_poll=True``, the final poll, from the objective alone, as a pattern search polls
      its mesh: ``fun`` is evaluated a step of ``h`` times the size of each variable either side of the
      best point (inside the box), ``2 n`` value-only evaluations at most, in one batch through
      ``fun_batch`` when given, counted in ``n_fun``. None of these points may be lower than the best
      value by more than its rounding noise (``8 * eps * abs(fun)``); otherwise the lowest becomes the
      result. A non-finite value counts as a higher one. This catches a run that settled with a narrow
      distribution away from a minimiser, and is made only for a run that passed the first check.

    ``converged`` is True if the checks pass; otherwise ``message`` says which failed (smaller
    tolerances, such as ``tolfun`` and ``tolfunhist``, let such a run go on). Convergence means a local
    minimiser to working precision, which need not be the global one. A run stopped by a limit
    (``maxfevals``, ``maxiter``, ``timeout``), by ``ftarget``, by one of cma's signs of trouble
    (``tolupsigma``, ``tolfacupx``, ``tolconditioncov``, ``noeffectaxis``, ``noeffectcoord``) or by
    ``tolflatfitness`` (a generation of equal values: a plateau, or in float32 values that round to
    the same number) has not converged. ``message`` lists cma's reasons for stopping.

    ``bounds`` and ``x_scale`` are cma's own. With ``bounds``, cma's default ``BoundTransform`` maps
    every sample into the box, and ``BoundaryHandler=cma.BoundPenalty`` evaluates the nearest point in
    the box and adds a penalty to the value it ranks by; either way ``fun`` is only evaluated inside the
    box (``BoundPenalty`` can stop early on ``tolflatfitness`` when many samples land on the same
    corner; cma suggests ``tolflatfitness=10`` there). cma also caps each standard deviation at a third
    of the width of the box (``maxstd_boundrange``). An ``x0`` outside the box is projected onto it, as
    in :func:`piazzi.lbfgs`. A variable whose bounds are equal is fixed at them: cma requires
    ``lb < ub``, so it optimises the other variables only (at least two must be free). ``x_scale``
    is cma's ``CMA_stds``: the standard deviation of coordinate ``i`` starts at
    ``sigma0 * x_scale[i]``, and cma's tolerances stay in the units of ``x``.

    cma has no manifolds, so with ``manifold`` it optimises the tangent coordinates ``delta`` of a chart
    fixed at ``x0``, ``x = manifold.plus(x0, delta)``, for the whole run (see the manifolds guide):
    ``sigma0``, ``x_scale`` and ``tolx`` are then in tangent coordinates (radians for a rotation), and
    ``bounds`` are not supported. Away from ``x0`` the chart distorts directions.

    cma does not support a problem with a single variable (CMA-ES in one dimension "may bail or work
    poorly", in cma's words), so the wrapper refuses one.

    Args:
        fun (Callable): the objective, ``fun(x)`` returning a scalar tensor, or ``(value, aux)``
            with ``has_aux=True``. It is called with a tensor shaped like ``x0``, in the dtype and on
            the device of ``x0``.
        x0 (Tensor): the starting point, the mean of the first generation, a floating-point tensor of
            any shape with at least two entries (two tangent coordinates with a manifold).

    Keyword Args:
        sigma0 (float, optional): the initial standard deviation of the search, in the units of
            ``x_scale`` (of ``x`` without it). cma recommends about a quarter of the range in which
            the minimiser is expected. Default: ``0.5``
        bounds (tuple or Tensor, optional): the box ``lb <= x <= ub``, as in :func:`piazzi.lbfgs`: a
            ``(lb, ub)`` pair, each a float or a tensor of the shape of ``x0`` (``-inf`` / ``inf`` for
            none), an ``(n, 2)`` tensor of ``(min, max)`` rows, or an object with ``lb`` and ``ub``
            attributes such as :class:`scipy.optimize.Bounds`. Default: ``None``
        manifold (Manifold, optional): keeps ``x`` on a manifold, through a chart fixed at ``x0``
            (see above). Default: ``None``
        x_scale (float or Tensor, optional): the characteristic size of each variable, as in
            :func:`piazzi.minimize`: a positive float, or a tensor of shape ``(n,)`` with ``n`` the
            size of ``x0`` (the number of tangent coordinates with a manifold). Default: ``None``
        has_aux (bool, optional): whether ``fun`` (and ``fun_batch``) return ``(value, aux)``.
            Default: ``False``
        callback (Callable, optional): called with a :class:`piazzi.IterationInfo` after each
            generation. Returning True stops the run. Default: ``None``
        verbose (bool or int, optional): print a table of the run's progress with :func:`piazzi.print_progress`
            before calling ``callback``: ``True`` prints every generation, an integer ``k`` every ``k``-th.
            Default: ``False``
        final_poll (bool, optional): confirm convergence with a poll of ``fun`` around the best point
            (see above), at the cost of up to ``2 n`` evaluations. Default: ``False``
        options (dict, optional): cma's options by name, and ``seed``. Default: ``None``
        fun_batch (Callable, optional): the objective of a batch of points, ``fun_batch(X)`` with
            ``X`` of shape ``(k, *x0.shape)``, in the dtype and on the device of ``x0``, returning
            values of shape ``(k,)``, or ``(values, aux)`` with ``has_aux=True``, where every tensor in
            ``aux`` has a leading dimension of size ``k``. ``k`` varies: it is ``popsize`` for a
            generation, and up to ``2 n`` for the final poll. Used instead of ``fun`` for the
            generations and the poll; ``fun`` still evaluates ``x0`` and the final mean.
            Default: ``None``

    Returns:
        OptimizeResult: the best point evaluated (``x``, ``fun``, ``aux``), the counts, ``converged``
        and ``message``. ``raw`` is the ``cma.CMAEvolutionStrategy``.

    See Also:
        - :func:`piazzi.scipy.minimize`: the same calling convention for SciPy's minimisers.
        - :func:`piazzi.nlopt.minimize`: the same calling convention for NLopt's algorithms.

    Raises:
        ValueError: if an option is unknown or has an argument of its own, ``x0`` has fewer than two
            variables, the bounds do not suit the manifold, ``fun`` or ``fun_batch`` returns a value of
            the wrong shape, or ``fun`` is not finite at ``x0``.

    Example::

        >>> import piazzi.cma
        >>> def rosen(x):
        ...     return (1 - x[0]) ** 2 + 100 * (x[1] - x[0] ** 2) ** 2
        >>> res = piazzi.cma.minimize(rosen, torch.tensor([-1.0, 1.0], dtype=torch.float64), options={"seed": 1})
        >>> res.converged, bool(torch.allclose(res.x, torch.ones(2, dtype=torch.float64), atol=1e-6))
        (True, True)
    """
    callback = with_progress(callback, verbose)
    settings = dict(options or {})
    seed = settings.pop("seed", 0)
    known = cma.CMAOptions()
    for key in settings:
        if key in _ARGUMENTS:
            raise ValueError(f"the cma option {key!r} is set by {_ARGUMENTS[key]}, not in options")
        if key not in known:
            raise ValueError(f"unknown cma option {key!r}: see cma.CMAOptions() for their names")
    box: tuple[torch.Tensor, torch.Tensor] | None = None
    if bounds is not None:
        flat, user_shape = check_x0(x0)
        lower, upper = parse_bounds(bounds, flat, user_shape)  # flat, like x0, as for piazzi.lbfgs
        if not bool(torch.isinf(lower).all() and torch.isinf(upper).all()):
            box = lower, upper
            x0 = torch.clamp(flat, lower, upper).reshape(user_shape)  # an x0 outside the box is projected onto it
    chart = chart_for(x0, manifold, None)  # x_scale is cma's own CMA_stds, with or without a manifold
    if box is not None and isinstance(chart, FixedAnchor):
        raise ValueError("bounds are not supported with manifold=")
    x, shape = check_x0(x0)
    # A variable with equal bounds is fixed at them (x0 was projected there): cma requires lb < ub, so it optimises the
    # free variables only, and the point puts the fixed ones back.
    free = None if box is None or bool((box[0] < box[1]).all()) else box[0] < box[1]
    if free is not None:
        assert box is not None  # free is set only with a box
        box = box[0][free], box[1][free]
    y0 = x if chart is None else chart.x0  # cma's variables: x itself, or the tangent coordinates of the chart
    if free is not None:
        y0 = x[free]
    if y0.numel() < 2:
        raise ValueError(
            "cma does not support a problem with a single variable (CMA-ES in one dimension)"
            + ("; variables with equal bounds are fixed and do not count" if free is not None else "")
        )

    def point(y: torch.Tensor) -> torch.Tensor:
        """The user's point for cma's variables ``y``, flat."""
        if free is not None:
            full = x.clone()
            full[free] = y.reshape(-1)
            return full.reshape(shape)
        return y.reshape(shape).clone() if chart is None else chart.point(y)

    def points(Y: np.ndarray) -> torch.Tensor:
        """The user's points for a generation of cma's variables, of shape ``(popsize, *shape)``."""
        flat = n2t(Y, x)
        return torch.stack([point(y) for y in flat])

    settings = _QUIET | settings
    generator = np.random.default_rng(seed)
    settings["seed"] = math.nan  # cma: do not touch numpy.random; samples come from the run's own generator
    settings["randn"] = lambda *size: generator.standard_normal(size)
    variable_scale = torch.ones_like(y0)  # the size of each of cma's variables, for the convergence test
    if x_scale is not None:
        n_scale = x if free is not None else y0  # x_scale has one entry per variable, fixed ones included
        scale = vector_scale(x_scale, n_scale)
        variable_scale = scale.expand(n_scale.shape) if free is None else scale.expand(x.shape)[free]
        settings["CMA_stds"] = t2n(variable_scale)
    if box is not None:
        settings["bounds"] = [t2n(box[0]), t2n(box[1])]
    es = cma.CMAEvolutionStrategy(t2n(y0), sigma0, settings)

    # The start: x0 itself, so that the result is never worse than it and fun_start is f(x0).
    values, aux_at = evaluate_population(fun, None, point(y0).unsqueeze(0), has_aux)
    n_fun = 1
    best_fun = values[0]
    if not bool(torch.isfinite(best_fun)):
        raise ValueError("fun is not finite at x0")
    best_x, best_aux = point(y0), aux_at(0)
    best_y = y0.clone()  # best_x in cma's variables, for the final poll
    n_iter = 0
    message: str | None = None  # why the run stopped, if not by cma's own criteria
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=_ALLEVIATE_MESSAGE, category=UserWarning, module=r"cma\.")
        while not es.stop():
            Y = es.ask()
            batch = points(np.asarray(Y))
            values, aux_at = evaluate_population(fun, fun_batch, batch, has_aux)
            n_fun += len(Y)
            f = t2n(values)
            finite = np.isfinite(f)
            if not finite.any():
                message = f"no finite value in generation {n_iter}: cma stopped"
                break
            if not finite.all():  # ranked below every finite point of the generation, never accepted
                low, high = float(f[finite].min()), float(f[finite].max())
                # In Python floats, which overflow to inf without a warning, then capped: only the rank matters.
                f[~finite] = min(high + max(high - low, abs(high), sys.float_info.min), sys.float_info.max)
            es.tell(Y, f.tolist())
            start = best_fun
            i = int(np.argmin(np.where(finite, f, np.inf)))
            improved = bool(values[i] < best_fun)
            if improved:
                best_fun, best_x, best_aux = values[i].clone(), batch[i].clone(), aux_at(i)
                best_y = n2t(np.asarray(Y[i]), x)
            n_iter += 1
            if callback is not None:
                info = IterationInfo(
                    n_iter - 1,
                    best_x.clone(),
                    best_fun.clone(),
                    start.clone(),
                    detach_tree(best_aux, clone=True),
                    improved,
                    n_fun=n_fun,
                    best_fun=best_fun.clone(),
                )
                if callback(info):
                    message = "callback requested a stop"
                    break

    converged = False
    if message is None:
        stop = dict(es.stop() or {})
        mean = es.result.xfavorite  # the mean of the distribution, mapped into the box like the samples
        if es.opts["eval_final_mean"] and n_fun < es.opts["maxfevals"]:
            values, aux_at = evaluate_population(fun, None, point(n2t(mean, x)).unsqueeze(0), has_aux)
            n_fun += 1
            if bool(torch.isfinite(values[0])) and bool(values[0] < best_fun):
                best_fun, best_x, best_aux = values[0].clone(), point(n2t(mean, x)), aux_at(0)
                best_y = n2t(mean, x)
        message = "cma stopped: " + ", ".join(f"{key}={value}" for key, value in stop.items())
        if any(key in _SETTLED for key in stop):
            # cma's tolerances are absolute and say only that the search has settled. The final distribution must be
            # narrow relative to the size of each variable (or of x_scale, 1 by default), to eps ** (1/3) of the dtype
            # of x0: cma's own evidence, which sees an ill-conditioned valley that a poll along the variables misses.
            # With final_poll, the poll then checks, from the objective alone, that no point a small step away along a
            # variable is lower (see piazzi._poll): a lower point becomes the result. One batch, as for a generation.
            size = np.maximum(np.abs(np.asarray(mean, dtype=np.float64)), t2n(variable_scale))
            spread = float(np.max(np.asarray(es.stds, dtype=np.float64) / size))
            tol = poll_step(x.dtype)
            if spread > tol:
                message += f" (not converged: the final spread, {spread:.1e} of the variables' size, exceeds {tol:.1e})"
            elif not final_poll:
                converged = True
            else:
                poll = poll_points(best_y, variable_scale, box)
                values, aux_at = evaluate_population(fun, fun_batch, torch.stack([point(p) for p in poll]), has_aux)
                n_fun += len(poll)
                reference = best_fun
                values = torch.where(torch.isfinite(values), values, torch.inf)  # a non-finite value counts as higher
                i = int(torch.argmin(values))
                if bool(values[i] < best_fun):
                    best_fun, best_x, best_aux = values[i].clone(), point(poll[i]), aux_at(i)
                converged = float(best_fun) >= float(reference) - noise(reference)
                if not converged:
                    message += f" (not converged: fun is lower at {tol:.0e} of a variable's size)"
    return OptimizeResult(
        x=best_x,
        fun=best_fun,
        aux=best_aux,
        n_iter=n_iter,
        n_fun=n_fun,
        converged=converged,
        message=message,
        raw=es,
    )
