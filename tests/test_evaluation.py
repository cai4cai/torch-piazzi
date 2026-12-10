"""The evaluation and reporting shared by the least-squares solvers (``_evaluation.py``, ``_results.py``)."""

import math

import pytest
import torch

import piazzi
from piazzi._stopping import rounding_noise
from piazzi.benchmark import get_problem

D = torch.float64


def rosenbrock(x):
    return torch.stack([10.0 * (x[1] - x[0] ** 2), 1.0 - x[0]])


SOLVERS = {
    "lm": lambda system, x0, **kw: piazzi.gauss_newton(system, x0, method="lm", **kw),
    "gn": lambda system, x0, **kw: piazzi.gauss_newton(system, x0, method="gn", **kw),
    "dogleg": piazzi.dogleg,
    "trf": piazzi.trf,
}


@pytest.mark.parametrize("bounded", [False, True])
@pytest.mark.parametrize("solver", SOLVERS)
def test_user_functions_and_callbacks_get_their_own_copy(solver, bounded):
    """A system, value_fun or callback that writes into its argument does not change the run.

    ``gauss_newton`` and ``dogleg`` without bounds used to pass the solver's own point to all three.
    """

    def run(clobber):
        def system(x):
            out = piazzi.residual_model(rosenbrock)(x)
            if clobber:
                x.add_(100.0)
            return out

        def value(x):
            loss = 0.5 * rosenbrock(x).square().sum()
            if clobber:
                x.add_(100.0)
            return loss

        def callback(info):
            if clobber:
                info.x.add_(100.0)
                info.fun.add_(100.0)

        bounds = {"bounds": (-5.0, 5.0)} if bounded else {}
        return SOLVERS[solver](system, torch.tensor([2.0, 2.0], dtype=D), value_fun=value, callback=callback, **bounds)

    clean, clobbered = run(False), run(True)
    assert clean.converged
    torch.testing.assert_close(clobbered.x, clean.x, rtol=0, atol=0)
    assert (clobbered.n_iter, clobbered.n_system, clobbered.n_fun) == (clean.n_iter, clean.n_system, clean.n_fun)


def rosenbrock_loss(x):
    return 0.5 * rosenbrock(x).square().sum()


@pytest.mark.parametrize("solver", ["lbfgs", "hzcg"])
def test_scalar_minimisers_give_their_own_copy(solver):
    """A value_fun or callback that writes into its argument does not change the run of lbfgs or hzcg.

    lbfgs passed value_fun a view of its point, and, without a non-monotone search, passed the callback its point,
    loss and aux.
    """

    def run(clobber):
        def fun(x):
            return rosenbrock_loss(x), {"x": x.detach().clone()}

        def value(x):
            loss = rosenbrock_loss(x)
            if clobber:
                x.add_(100.0)
            return loss

        def callback(info):
            if clobber:
                for t in (info.x, info.fun, info.fun_start, info.aux["x"]):
                    t.add_(100.0)

        options = {"value_fun": value} if solver == "lbfgs" else {}
        return getattr(piazzi, solver)(
            fun, torch.tensor([-1.2, 1.0], dtype=D), has_aux=True, callback=callback, max_iter=200, **options
        )

    clean, clobbered = run(False), run(True)
    assert clean.converged, clean.message
    torch.testing.assert_close(clobbered.x, clean.x, rtol=0, atol=0)
    torch.testing.assert_close(clobbered.aux["x"], clean.aux["x"], rtol=0, atol=0)
    assert (clobbered.n_iter, clobbered.n_fun_grad, clobbered.n_fun) == (clean.n_iter, clean.n_fun_grad, clean.n_fun)


def logged(fun):
    """``(fun, log)``: ``fun`` that also logs each point and loss it computes."""
    log = []

    def wrapped(x):
        out = fun(x)
        loss = out[0] if isinstance(out, tuple) else out
        log.append((x.detach().clone(), float(loss.detach())))
        return out

    return wrapped, log


def lowest_of(log):
    """The lowest finite loss in ``log``."""
    return min(f for _, f in log if math.isfinite(f))


@pytest.mark.parametrize("solver", ["lm", "gn", "dogleg", "trf", "lbfgs", "hzcg"])
def test_recorded_best_is_the_lowest_loss_evaluated(solver):
    """``recorded_best_x`` and ``recorded_best_fun`` are the lowest finite loss of every evaluation (full ones,
    value-only ones, rejected trials), the earliest on ties."""
    x0 = torch.tensor([-1.2, 1.0], dtype=D)
    if solver in ("lbfgs", "hzcg"):
        fun, log = logged(rosenbrock_loss)
        options = {}
        if solver == "lbfgs":
            options["value_fun"], log_value = logged(rosenbrock_loss)
        res = getattr(piazzi, solver)(fun, x0, max_iter=200, **options)
        if solver == "lbfgs":
            log = log + log_value
    else:
        model = piazzi.residual_model(rosenbrock)

        def full(x):
            out = model(x)
            return out.loss, out

        system, log = logged(lambda x: full(x))
        value, log_value = logged(rosenbrock_loss)
        res = SOLVERS[solver](lambda x: system(x)[1], x0, value_fun=value)
        log = log + log_value
    f_best = lowest_of(log)  # every evaluation, value-only ones included
    assert res.recorded_best_fun is not None and res.recorded_best_x is not None
    assert res.recorded_best_fun.item() == f_best <= res.fun.item()
    assert res.recorded_best_x.shape == x0.shape
    assert any(torch.equal(res.recorded_best_x, x) for x, f in log if f == f_best)


@pytest.mark.parametrize("method", ["gn", "lm", "dogleg", "trf"])
def test_recorded_best_keeps_a_point_below_a_rise_within_rounding_noise(method):
    """Issue #99: each method accepts a rise of the cost within rounding noise and returns a cost five ulps above the
    start. The run is unchanged, and the start, the lowest cost evaluated, is recorded."""

    def residual(x):
        return torch.cat((1 + x.square(), 0.5 * x + 1.2e-8))

    x0 = torch.zeros(1, dtype=D)
    initial = 0.5 * residual(x0).square().sum()
    res = piazzi.least_squares(residual, x0, method=method)
    assert res.converged and initial.item() < res.fun.item() <= initial.item() + rounding_noise(initial.item(), D)
    assert res.recorded_best_fun is not None and res.recorded_best_x is not None
    assert res.recorded_best_fun.item() == initial.item()
    torch.testing.assert_close(res.recorded_best_x, x0, rtol=0, atol=0)


def test_recorded_best_of_a_torch_optimizer_is_its_result():
    """A torch.optim method already returns the best point it evaluated."""
    res = piazzi.minimize(rosenbrock_loss, torch.tensor([-1.2, 1.0], dtype=D), torch.optim.Adam, options={"lr": 1e-2})
    assert res.recorded_best_x is not None and res.recorded_best_fun is not None
    torch.testing.assert_close(res.recorded_best_x, res.x, rtol=0, atol=0)
    torch.testing.assert_close(res.recorded_best_fun, res.fun, rtol=0, atol=0)


@pytest.mark.parametrize("bounded", [False, True])
@pytest.mark.parametrize("method", ["gn", "lm", "dogleg", "trf"])
def test_least_squares_steps_rise_by_at_most_the_rounding_noise(method, bounded):
    """The bound that the docstrings state (#99): an accepted step raises the loss by at most ``8 * eps * |loss|``.

    Every accepted iteration of each method on the 35 MGH problems (the ten with Gay's bounds, with bounds), from the
    first start.
    """
    names = [f"mgh.pb{k}" for k in ((3, 4, 5, 7, 9, 11, 12, 14, 16, 18) if bounded else range(1, 36))]
    checked = 0
    for name in names:
        pb = get_problem(name, dtype=D, **({"bounded": True} if bounded else {}))
        x0, options = pb.starts[0].clone(), {}
        if bounded:
            assert pb.bounds is not None
            x0 = torch.minimum(torch.maximum(x0, pb.bounds[0]), pb.bounds[1])
            options["bounds"] = pb.bounds
        steps = []
        piazzi.least_squares(pb.fun, x0, method=method, max_iter=200, callback=steps.append, **options)
        for info in steps:
            if info.accepted:
                start = info.fun_start.item()
                assert info.fun.item() <= start + rounding_noise(start, D), (name, info.iteration)
                checked += 1
    assert checked > 100
