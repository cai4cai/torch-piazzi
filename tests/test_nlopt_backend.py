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
    assert res.converged == (res.message != "SUCCESS")
    assert torch.allclose(res.x, CENTRE, atol=1e-6)
    assert res.n_fun_grad > 0 and res.n_fun <= 4  # the poll's value-only evaluations, 2 per variable at most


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


# Bounds: NLopt's own, through set_lower_bounds and set_upper_bounds

LOWER = torch.tensor([0.0, -1.0], dtype=torch.float64)
UPPER = torch.tensor([0.5, 1.0], dtype=torch.float64)
BOX_MINIMISER = torch.tensor([0.5, -1.0], dtype=torch.float64)  # quadratic's centre (1, -2) projected onto the box


@pytest.mark.parametrize("x_scale", [None, SCALE])
@pytest.mark.parametrize("method", ["LN_BOBYQA", "LN_COBYLA", "LN_NELDERMEAD", "LN_NEWUOA_BOUND", "LD_LBFGS", "LD_MMA"])
def test_bounds_keep_every_evaluation_in_the_box(method, x_scale):
    seen = []

    def recording(x):
        seen.append(x.detach().clone())
        return quadratic(x)

    x0 = torch.tensor([0.25, 0.5], dtype=torch.float64)
    options = {"maxeval": 2000, "xtol_rel": 1e-10}
    res = pzn.minimize(recording, x0, method, bounds=(LOWER, UPPER), x_scale=x_scale, options=options)
    points = torch.stack(seen)
    assert bool(((points >= LOWER) & (points <= UPPER)).all())
    torch.testing.assert_close(res.x, BOX_MINIMISER, atol=1e-6, rtol=0)


def test_bounds_take_the_forms_of_piazzi_lbfgs():
    x0 = torch.tensor([0.25, 0.5], dtype=torch.float64)
    ref = pzn.minimize(quadratic, x0, "LD_LBFGS", bounds=(LOWER, UPPER))

    class Box:  # an object with lb and ub, as scipy.optimize.Bounds
        lb, ub = LOWER, UPPER

    for bounds in (torch.stack([LOWER, UPPER], 1), Box()):
        res = pzn.minimize(quadratic, x0, "LD_LBFGS", bounds=bounds)
        assert torch.equal(res.x, ref.x) and res.n_fun_grad == ref.n_fun_grad
    one_sided = pzn.minimize(quadratic, x0, "LD_LBFGS", bounds=(0.0, torch.inf))  # floats: the same for every entry
    torch.testing.assert_close(one_sided.x, torch.tensor([1.0, 0.0], dtype=torch.float64), atol=1e-6, rtol=0)


def test_x0_outside_the_box_is_projected_onto_it():
    # As in piazzi.lbfgs. NLopt itself rejects such an x0 (invalid_argument).
    seen = []

    def recording(x):
        seen.append(x.detach().clone())
        return quadratic(x)

    x0 = torch.tensor([2.0, -3.0], dtype=torch.float64)
    res = pzn.minimize(recording, x0, "LN_BOBYQA", bounds=(LOWER, UPPER))
    assert torch.equal(seen[0], torch.tensor([0.5, -1.0], dtype=torch.float64))
    torch.testing.assert_close(res.x, BOX_MINIMISER, atol=1e-6, rtol=0)
    assert torch.equal(x0, torch.tensor([2.0, -3.0], dtype=torch.float64))  # not modified


def test_x_scale_with_bounds_never_rounds_outside_the_box():
    # Regression: x = x0 + x_scale * (y - y0) at y on the converted bound fell an ulp below the bound for these
    # values, so a solver that stopped on the bound evaluated fun outside the box. The chart now clamps the point.
    x0 = torch.tensor([-0.59, -2.9], dtype=torch.float64)
    lower = torch.tensor([-1.24, -torch.inf], dtype=torch.float64)
    upper = torch.full((2,), torch.inf, dtype=torch.float64)
    scale = torch.tensor([0.91, 1.0], dtype=torch.float64)
    seen = []

    def recording(x):
        seen.append(x.detach().clone())
        return (x[0] + 5) ** 2 + (x[1] - 1) ** 2  # the minimiser in the box is on the lower bound of x[0]

    res = pzn.minimize(recording, x0, "LD_LBFGS", bounds=(lower, upper), x_scale=scale)
    assert min(x[0].item() for x in seen) >= -1.24
    assert res.x[0].item() == -1.24


@pytest.mark.parametrize("method", ["LN_BOBYQA", "LN_NELDERMEAD", "LD_MMA"])
def test_x_scale_initial_step_fits_a_narrow_box(method):
    # Regression: in a chart the initial step was 1 (one x_scale) whatever the box, and BOBYQA rejects a step wider
    # than the box allows (invalid_argument). The step now follows NLopt's rule for a box, with 1 for abs(y0).
    lower = torch.tensor([0.0, 0.0], dtype=torch.float64)
    upper = torch.tensor([1.0, 0.05], dtype=torch.float64)
    centre = torch.tensor([3.0, 0.02], dtype=torch.float64)
    x0 = torch.tensor([0.5, 0.01], dtype=torch.float64)
    res = pzn.minimize(
        lambda x: ((x - centre) ** 2).sum(), x0, method, bounds=(lower, upper), x_scale=SCALE, options={"maxeval": 800}
    )
    torch.testing.assert_close(res.x, torch.tensor([1.0, 0.02], dtype=torch.float64), atol=1e-5, rtol=0)


def test_bounds_that_do_not_suit_the_algorithm_raise():
    x0 = torch.tensor([0.25, 0.5], dtype=torch.float64)
    with pytest.raises(ValueError, match="LN_BOBYQA"):  # NLopt would ignore them and leave the box
        pzn.minimize(quadratic, x0, "LN_NEWUOA", bounds=(LOWER, UPPER))
    for bounds in (None, (LOWER, torch.full((2,), torch.inf, dtype=torch.float64))):
        with pytest.raises(ValueError, match="needs finite bounds"):
            pzn.minimize(quadratic, x0, "GN_DIRECT_L", bounds=bounds)
    res = pzn.minimize(quadratic, x0, "GN_DIRECT_L", bounds=(LOWER, UPPER), options={"maxeval": 2000})
    torch.testing.assert_close(res.x, BOX_MINIMISER, atol=1e-3, rtol=0)
    with pytest.raises(ValueError, match="manifold"):
        pzn.minimize(torch.sum, torch.eye(3), bounds=(-1.0, 1.0), manifold=piazzi.SO3())
    with pytest.raises(ValueError, match="infeasible"):
        pzn.minimize(quadratic, x0, bounds=(UPPER, LOWER))


def test_a_problem_nlopt_rejects_is_an_error_not_a_non_finite_start():
    # NLopt raises invalid_argument before any evaluation (here: BOBYQA's first step is wider than the box allows); the
    # wrapper used to report that fun was not finite at x0.
    x0 = torch.tensor([0.25, 0.5], dtype=torch.float64)
    with pytest.raises(ValueError, match="NLopt did not start"):
        pzn.minimize(quadratic, x0, "LN_BOBYQA", bounds=(LOWER, UPPER), options={"initial_step": 5.0})


def test_a_value_only_request_of_a_gradient_based_algorithm_computes_no_gradient():
    # Regression: SLSQP asks for the value alone in its line search, with an empty grad array; the wrapper computed
    # the gradient anyway and failed to store it ("could not broadcast input array from shape (2,) into shape (0,)").
    # Such a call is now a value-only evaluation, counted in n_fun.
    calls = []

    def recording(x):
        calls.append(torch.is_grad_enabled() and x.requires_grad)
        return rosen(x)

    x0 = torch.tensor([-1.2, 1.0], dtype=torch.float64)
    res = pzn.minimize(recording, x0, "LD_SLSQP", options={"maxeval": 500, "ftol_rel": 1e-14})
    assert res.n_fun_grad == sum(calls) and res.n_fun == len(calls) - sum(calls)
    assert res.n_fun > 0  # SLSQP did make value-only calls here
    torch.testing.assert_close(res.x, torch.ones(2, dtype=torch.float64), atol=1e-4, rtol=0)


@pytest.mark.parametrize(("method", "options"), [("LN_BOBYQA", {"ftol_rel": 1e-2}), ("LD_LBFGS", {"xtol_rel": 1e-2})])
def test_a_run_that_stops_short_of_a_minimiser_is_not_converged(method, options):
    # Loose tolerances stop NLopt far from the minimiser of Rosenbrock's function, with FTOL_REACHED or XTOL_REACHED:
    # the final poll finds a lower point, which is returned. Without the poll, these runs report converged=True.
    seen = []

    def counted(x):
        seen.append(float(rosen(x.detach())))
        return rosen(x)

    x0 = torch.tensor([-1.2, 1.0], dtype=torch.float64)
    unchecked = pzn.minimize(counted, x0, method, options=options)
    assert unchecked.converged and unchecked.message in ("FTOL_REACHED", "XTOL_REACHED")  # the default: NLopt's claim
    assert len(seen) == unchecked.n_fun + unchecked.n_fun_grad  # and no evaluation beyond NLopt's own
    seen.clear()
    res = pzn.minimize(counted, x0, method, final_poll=True, options=options)
    assert res.n_fun + res.n_fun_grad > unchecked.n_fun + unchecked.n_fun_grad
    assert not res.converged and "but not converged" in res.message
    assert res.message.split(",")[0] in ("FTOL_REACHED", "XTOL_REACHED")
    assert float(res.fun) == min(seen) and len(seen) == res.n_fun + res.n_fun_grad
    assert float(res.fun) > 1e-10  # short of the minimum, 0


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("factor", [1.0, 1e-9])
def test_the_poll_confirms_an_exact_minimum(dtype, factor):
    # BOBYQA solves a quadratic to the last bit and reports ROUNDOFF_LIMITED, which means converged=False without the
    # poll; the poll finds no lower point, in float32 as in float64 and whatever the scale of the objective.
    centre = CENTRE.to(dtype)
    res = pzn.minimize(lambda x: factor * ((x - centre) ** 2).sum(), torch.zeros(2, dtype=dtype), final_poll=True)
    assert res.converged, res.message
    assert torch.allclose(res.x, centre, atol=1e-3 if dtype == torch.float32 else 1e-8)


def test_the_poll_stays_in_the_box_at_an_active_bound():
    seen = []

    def bowl(x):
        seen.append(x.clone())
        return ((x - 2) ** 2).sum()

    res = pzn.minimize(bowl, torch.zeros(3, dtype=torch.float64), bounds=(-1.0, 1.0), final_poll=True)
    assert res.converged, res.message
    assert torch.allclose(res.x, torch.ones(3, dtype=torch.float64))
    assert all(bool(((p >= -1) & (p <= 1)).all()) for p in seen)


def test_poll_points():
    from piazzi._poll import poll_points, poll_step

    y = torch.tensor([0.0, 3.0, -0.5], dtype=torch.float64)
    h = poll_step(torch.float64)
    points = poll_points(y)
    assert points.shape == (6, 3)
    assert torch.allclose((points - y).abs().sum(dim=1), torch.tensor([h, 3 * h, h] * 2, dtype=torch.float64))
    scaled = poll_points(y, torch.tensor([2.0, 2.0, 2.0], dtype=torch.float64))
    assert torch.allclose((scaled - y).abs().sum(dim=1), torch.tensor([2 * h, 3 * h, 2 * h] * 2, dtype=torch.float64))
    # A point that the box brings back to y is left out: y_1 sits on its upper bound.
    box = torch.full((3,), -1.0, dtype=torch.float64), torch.tensor([1.0, 3.0, 1.0], dtype=torch.float64)
    inside = poll_points(y, box=box)
    assert inside.shape == (5, 3) and bool((inside <= box[1]).all())
    assert poll_step(torch.float32) > 1e-3
