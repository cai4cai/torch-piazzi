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
