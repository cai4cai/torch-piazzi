"""Tests of the NLopt backend (piazzi.nlopt): a few simple checks of the calling convention and the stopping rules."""

import subprocess
import sys

import pytest
import torch

import piazzi

# Skip the module, rather than fail its collection, when NLopt is not installed. importorskip on "piazzi.nlopt" does
# not do this: it only skips when the module it names is missing, not when that module's own import of nlopt fails.
pytest.importorskip("nlopt")
pzn = pytest.importorskip("piazzi.nlopt")

CENTRE = torch.tensor([1.0, -2.0], dtype=torch.float64)


def quadratic(x):
    return ((x - CENTRE) ** 2).sum()


def test_import_piazzi_does_not_load_nlopt():
    code = "import sys, piazzi; assert 'nlopt' not in sys.modules and 'piazzi.nlopt' not in sys.modules"
    subprocess.run([sys.executable, "-c", code], check=True)


@pytest.mark.parametrize("method", ["LN_BOBYQA", "LN_NEWUOA", "LN_SBPLX"])
def test_derivative_free_finds_the_minimum(method):
    res = pzn.minimize(quadratic, torch.zeros(2, dtype=torch.float64), method, options={"maxeval": 500})
    assert torch.allclose(res.x, CENTRE, atol=1e-6)
    assert res.n_fun > 0 and res.n_fun_grad == 0  # value-only evaluations, never a gradient
    assert res.raw is not None


def test_gradient_based_finds_the_minimum_and_counts_gradients():
    res = pzn.minimize(quadratic, torch.zeros(2, dtype=torch.float64), "LD_LBFGS", options={"ftol_rel": 1e-12})
    # NLopt may report SUCCESS (not one of its tolerances) when it lands exactly on the minimum: not "converged"
    assert res.message in ("SUCCESS", "FTOL_REACHED", "XTOL_REACHED")
    assert torch.allclose(res.x, CENTRE, atol=1e-6)
    assert res.n_fun_grad > 0 and res.n_fun == 0


def test_float32_keeps_the_dtype_and_the_shape():
    x0 = torch.zeros(2, 1, dtype=torch.float32)
    res = pzn.minimize(lambda x: quadratic(x.reshape(2)), x0, "LD_LBFGS", options={"ftol_rel": 1e-6})
    assert res.x.dtype == torch.float32 and res.x.shape == (2, 1)
    assert torch.allclose(res.x.reshape(2), CENTRE.float(), atol=1e-3)


def test_has_aux_is_returned_at_the_best_point():
    def fun(x):
        return quadratic(x), {"x": x.detach().clone()}

    res = pzn.minimize(fun, torch.zeros(2, dtype=torch.float64), "LN_BOBYQA", has_aux=True)
    assert torch.allclose(res.aux["x"], res.x)


def test_exception_from_fun_propagates():
    calls = []

    def fun(x):
        calls.append(x)
        if len(calls) == 3:
            raise KeyError("boom")
        return quadratic(x)

    with pytest.raises(KeyError, match="boom"):
        pzn.minimize(fun, torch.zeros(2, dtype=torch.float64), "LN_BOBYQA")


def test_non_finite_value_stops_at_the_best_finite_point():
    def fun(x):
        return quadratic(x) if x[0] < 0.5 else torch.tensor(float("nan"), dtype=torch.float64)

    res = pzn.minimize(fun, torch.zeros(2, dtype=torch.float64), "LN_BOBYQA", options={"initial_step": 0.2})
    assert not res.converged and "non-finite" in res.message
    assert torch.isfinite(res.fun) and res.x[0] < 0.5


def test_callback_stops_the_run():
    seen = []

    def callback(info):
        seen.append(info.iteration)
        return True

    res = pzn.minimize(quadratic, torch.zeros(2, dtype=torch.float64), "LN_BOBYQA", callback=callback)
    assert seen == [0] and res.n_iter == 1 and not res.converged
    assert res.message == "callback requested a stop"


def test_unknown_method_and_option_raise():
    with pytest.raises(ValueError, match="unknown NLopt algorithm"):
        pzn.minimize(quadratic, torch.zeros(2, dtype=torch.float64), "NOT_AN_ALGORITHM")
    with pytest.raises(ValueError, match="unknown NLopt option"):
        pzn.minimize(quadratic, torch.zeros(2, dtype=torch.float64), options={"no_such_setting": 1})


def test_public_name_is_the_native_result_type():
    res = pzn.minimize(quadratic, torch.zeros(2, dtype=torch.float64))
    assert isinstance(res, piazzi.OptimizeResult)


# x_scale and manifolds: NLopt has neither, so the wrapper changes the variables it sees (piazzi._charts)

SCALE = torch.tensor([10.0, 0.1], dtype=torch.float64)


def rosen(x):
    return 100 * (x[1] - x[0] ** 2) ** 2 + (1 - x[0]) ** 2


@pytest.mark.parametrize("method", ["LN_BOBYQA", "LN_NELDERMEAD", "LD_LBFGS"])
def test_x_scale_is_an_exact_change_of_variables(method):
    # The run is the one on the objective in y = x / x_scale, with a unit initial step in y, and fun sees x0 first.
    x0 = torch.tensor([-1.2, 1.0], dtype=torch.float64)
    seen = []

    def recording(x):
        seen.append(x.detach().clone())
        return rosen(x)

    options = {"maxeval": 3000, "ftol_rel": 1e-14}
    res = pzn.minimize(recording, x0, method, x_scale=SCALE, options=options)
    y0 = x0 / SCALE
    ref = pzn.minimize(lambda y: rosen(x0 + SCALE * (y - y0)), y0, method, options={**options, "initial_step": 1.0})
    assert torch.equal(seen[0], x0)
    torch.testing.assert_close(res.x, x0 + SCALE * (ref.x - y0))
    assert (res.n_iter, res.n_fun_grad, res.n_fun) == (ref.n_iter, ref.n_fun_grad, ref.n_fun)
    torch.testing.assert_close(res.x, torch.ones(2, dtype=torch.float64), atol=1e-4, rtol=0)


@pytest.mark.parametrize("given", [None, 0.5])
def test_x_scale_sets_the_initial_step(given):
    # NLopt's default initial step is abs(y0), which with y0 = x0 / x_scale is abs(x0) in x: BOBYQA, which rescales
    # its variables by that step, would ignore x_scale. The default is one x_scale instead; a given step is kept.
    x0 = torch.tensor([3.0, 2.0], dtype=torch.float64)
    seen = []

    def recording(x):
        seen.append(x.detach().clone())
        return quadratic(x)

    options = {"maxeval": 5} if given is None else {"maxeval": 5, "initial_step": given}
    pzn.minimize(recording, x0, "LN_BOBYQA", x_scale=SCALE, options=options)
    steps = torch.stack(seen[1:3]) - x0  # BOBYQA's first points step along each coordinate in turn
    expected = (1.0 if given is None else given) * SCALE
    torch.testing.assert_close(steps.abs().sum(0), expected)


def test_euclidean_manifold_is_plain_vectors():
    # piazzi.Euclidean is no manifold: NLopt gets the plain variables and its own default initial step.
    x0 = torch.tensor([-1.2, 1.0], dtype=torch.float64)
    res = pzn.minimize(rosen, x0, "LN_BOBYQA", manifold=piazzi.Euclidean())
    ref = pzn.minimize(rosen, x0, "LN_BOBYQA")
    assert torch.equal(res.x, ref.x) and res.n_fun == ref.n_fun


def test_manifold_needs_a_free_parameter():
    with pytest.raises(ValueError, match="at least one free parameter"):
        pzn.minimize(torch.sum, torch.ones(2), manifold=piazzi.Subset(2, [0, 1]))
