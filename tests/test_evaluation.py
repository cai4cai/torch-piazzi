"""The evaluation and reporting shared by the least-squares solvers (``_evaluation.py``, ``_results.py``)."""

import pytest
import torch

import piazzi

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
