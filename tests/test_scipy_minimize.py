import numpy as np
import pytest
import torch
from problems import rosen

import piazzi

try:
    import scipy.optimize

    import piazzi.scipy as pzs
except ImportError:  # SciPy is optional
    pzs = None

needs_scipy = pytest.mark.skipif(pzs is None, reason="SciPy is not installed")

ONES = torch.ones(2, dtype=torch.float64)


@pytest.fixture
def x0():
    return torch.tensor([-1.2, 1.0], dtype=torch.float64)


# piazzi.minimize


def test_minimize_dispatches_to_lbfgs(x0):
    options = {"max_iter": 500, "step_tol": 1e-10}
    res = piazzi.minimize(rosen, x0, options=options)
    ref = piazzi.lbfgs(rosen, x0, **options)
    assert torch.equal(res.x, ref.x) and res.n_fun_grad == ref.n_fun_grad
    assert torch.allclose(res.x, ONES, atol=1e-4)
    assert torch.equal(piazzi.minimize(rosen, x0, method="LBFGS", options=options).x, ref.x)


def test_minimize_aux_and_callback(x0):
    seen = []
    res = piazzi.minimize(
        lambda x: (rosen(x), {"x0": x[0]}),
        x0,
        has_aux=True,
        callback=lambda info: seen.append(info.iteration),
        options={"max_iter": 5},
    )
    assert torch.equal(res.aux["x0"], res.x[0]) and seen == list(range(res.n_iter))


def test_minimize_unknown_method(x0):
    with pytest.raises(ValueError, match="lbfgs"):
        piazzi.minimize(rosen, x0, method="newton")


# piazzi.scipy.minimize


@needs_scipy
@pytest.mark.parametrize("method", [None, "BFGS", "L-BFGS-B", "CG"])
def test_scipy_first_order_methods(method, x0):
    res = pzs.minimize(rosen, x0, method=method, options={"gtol": 1e-9} if method != "L-BFGS-B" else None)
    assert res.converged, res.message
    assert torch.allclose(res.x, ONES, atol=1e-4)
    assert res.fun.item() == pytest.approx(res.raw.fun)
    assert res.n_fun_grad == res.raw.nfev and res.n_fun == 0 and res.n_iter == res.raw.nit


@needs_scipy
@pytest.mark.parametrize(
    ("method", "kw"),
    [
        ("Newton-CG", {"hess": "autodiff"}),
        ("trust-exact", {"hess": "autodiff"}),
        ("trust-ncg", {"hessp": "autodiff"}),
        ("trust-constr", {"hess": "autodiff"}),
    ],
)
def test_scipy_second_order_methods(method, kw, x0):
    res = pzs.minimize(rosen, x0, method=method, **kw)
    assert torch.allclose(res.x, ONES, atol=1e-4), res.message


@needs_scipy
def test_scipy_callable_derivatives_match_autodiff(x0):
    def grad(x):
        return torch.stack([-2 * (1 - x[0]) - 400 * x[0] * (x[1] - x[0] ** 2), 200 * (x[1] - x[0] ** 2)])

    def hessp(x, p):
        H = torch.tensor([[1200 * x[0] ** 2 - 400 * x[1] + 2, -400 * x[0]], [-400 * x[0], 200.0]], dtype=x.dtype)
        return H @ p

    a = pzs.minimize(rosen, x0, method="trust-ncg", jac=grad, hessp=hessp)
    b = pzs.minimize(rosen, x0, method="trust-ncg", hessp="autodiff")
    assert torch.allclose(a.x, b.x, atol=1e-10)
    assert a.n_fun == a.raw.nfev and a.n_fun_grad == a.raw.njev


@needs_scipy
def test_scipy_finite_difference_jac(x0):
    res = pzs.minimize(rosen, x0, method="BFGS", jac="2-point")
    assert torch.allclose(res.x, ONES, atol=1e-3)
    assert res.n_fun == res.raw.nfev


@needs_scipy
def test_scipy_keeps_shape_dtype_aux_and_converts_bounds():
    target = torch.arange(6, dtype=torch.float32).reshape(2, 3)

    def fun(x):
        loss = ((x - target) ** 2).sum()
        return loss, {"half": 0.5 * loss}

    bounds = scipy.optimize.Bounds(torch.full((2, 3), -1.0), torch.full((2, 3), 3.5))
    res = pzs.minimize(fun, torch.ones(2, 3), method="L-BFGS-B", bounds=bounds, has_aux=True)
    assert res.x.shape == (2, 3) and res.x.dtype == torch.float32 and res.fun.dtype == torch.float32
    assert torch.allclose(res.x, target.clamp(max=3.5), atol=1e-4)
    assert torch.allclose(res.aux["half"], 0.5 * res.fun)

    pairs = torch.tensor([[-1.0, 3.5]] * 6)
    res2 = pzs.minimize(fun, torch.ones(2, 3), method="L-BFGS-B", bounds=pairs, has_aux=True)
    assert torch.allclose(res2.x, res.x, atol=1e-5)


@needs_scipy
def test_scipy_matches_native_minimize(x0):
    ref = piazzi.minimize(rosen, x0, options={"max_iter": 500, "step_tol": 1e-12})
    res = pzs.minimize(rosen, x0, method="BFGS", options={"gtol": 1e-10})
    assert torch.allclose(res.x, ref.x, atol=1e-5)


@needs_scipy
def test_scipy_args_are_bound():
    target = torch.tensor([1.0, -2.0], dtype=torch.float64)

    def fun(x, c):
        return ((x - c) ** 2).sum()

    def grad(x, c):
        return 2 * (x - c)

    def hessp(x, p, c):
        return 2 * p

    x0 = torch.zeros(2, dtype=torch.float64)
    for kw in ({}, {"jac": grad}, {"jac": grad, "hessp": hessp, "method": "trust-ncg"}):
        res = pzs.minimize(fun, x0, args=(target,), **kw)
        assert torch.allclose(res.x, target, atol=1e-6), kw
    res = pzs.minimize(lambda x, c: ((x - c) ** 2).sum(), torch.zeros(1, dtype=torch.float64), args=3.0)
    assert torch.allclose(res.x, torch.tensor([3.0], dtype=torch.float64), atol=1e-6)


@needs_scipy
def test_scipy_rejects_complex_step(x0):
    with pytest.raises(ValueError, match="complex-step"):
        pzs.minimize(rosen, x0, jac="cs")
    with pytest.raises(ValueError, match="complex-step"):
        pzs.minimize(rosen, x0, method="trust-constr", hess="cs")


@needs_scipy
def test_scipy_hessp_autodiff_affine_objective():
    """An affine objective has a constant gradient with no graph; its Hessian-vector product is 0."""
    res = pzs.minimize(
        lambda x: x.sum(),
        torch.zeros(2, dtype=torch.float64),
        method="trust-ncg",
        hessp="autodiff",
        options={"maxiter": 3},
    )
    assert res.n_iter <= 3


# --- Regression tests from the code review of the SciPy wrappers ----------------------------


@needs_scipy
@pytest.mark.parametrize("method", ["Nelder-Mead", "Powell", "COBYLA"])
def test_scipy_gradient_free_methods_get_no_gradient(method, x0):
    calls = []

    def fun(x):
        assert not torch.is_grad_enabled() and not x.requires_grad
        calls.append(tuple(x.tolist()))
        return rosen(x)

    res = pzs.minimize(fun, x0, method=method)  # SciPy would warn about an unused gradient
    assert res.n_fun_grad == 0 and res.n_fun == len(calls) == len(set(calls))


@needs_scipy
def test_scipy_powell_reuses_aux_and_counts_for_the_returned_point():
    calls, seen = [], []
    aux_buffer = torch.empty(2, dtype=torch.float64)
    target = torch.full_like(aux_buffer, 2)

    def fun(x):
        calls.append(tuple(x.tolist()))
        aux_buffer.copy_(x)
        return (x - target).square().sum(), {"point": aux_buffer}

    def callback(info):
        seen.append(info.n_fun)
        assert info.n_fun == len(calls)
        if info.aux is not None:
            info.aux["point"].zero_()

    res = pzs.minimize(fun, torch.zeros_like(target), method="Powell", has_aux=True, callback=callback)
    assert res.converged and seen == sorted(seen)
    assert res.n_fun == len(calls) == len(set(calls))
    assert torch.equal(res.aux["point"], res.x)


@needs_scipy
def test_derivative_free_counts_an_unevaluated_final_point_and_reuses_signed_zero(monkeypatch):
    import numpy as np
    import scipy.optimize

    calls = []

    def fun(x):
        calls.append(x.item())
        return x.square().sum(), x

    def backend(evaluate, x0, **kwargs):
        evaluate(np.array([-0.0]))
        evaluate(np.array([0.0]))
        return scipy.optimize.OptimizeResult(x=np.array([1.0]), success=True, message="finished")

    monkeypatch.setattr(scipy.optimize, "minimize", backend)
    result = pzs.minimize(fun, torch.zeros(1), method="COBYLA", has_aux=True)
    assert calls == [0.0, 1.0]
    assert result.n_fun == 2
    assert result.fun.item() == 1.0
    torch.testing.assert_close(result.x, result.aux)


@needs_scipy
def test_derivative_free_reuses_an_old_scalar_but_recovers_evicted_final_aux(monkeypatch):
    import numpy as np
    import scipy.optimize

    def fun(x):
        return x.square().sum(), x

    def backend(evaluate, x0, **kwargs):
        for point in range(40):
            evaluate(np.array([float(point)]))
        assert evaluate(np.array([1.0])) == 1.0
        return scipy.optimize.OptimizeResult(x=np.array([1.0]), success=True, message="finished")

    monkeypatch.setattr(scipy.optimize, "minimize", backend)
    result = pzs.minimize(fun, torch.zeros(1), method="COBYLA", has_aux=True)
    assert result.n_fun == 41  # Only the result needs the evicted auxiliary output.
    torch.testing.assert_close(result.x, result.aux)


@needs_scipy
def test_derivative_free_keeps_the_aux_of_the_reported_iterate(monkeypatch):
    # Under constraints, COBYLA and COBYQA return their best feasible point, which need not have the lowest value
    # nor be recent: its aux is kept once SciPy reports it, so returning it costs no second call there.
    import numpy as np
    import scipy.optimize

    calls = []

    def fun(x):
        calls.append(x.item())
        return x.square().sum(), x

    def backend(evaluate, x0, callback, **kwargs):
        evaluate(np.array([30.0]))
        if callback is not None:
            callback(scipy.optimize.OptimizeResult(x=np.array([30.0]), fun=900.0))
        for point in range(21):  # lower values, more than RECENT_AUX_LIMIT of them
            evaluate(np.array([float(point)]))
        return scipy.optimize.OptimizeResult(x=np.array([30.0]), success=True, message="finished")

    monkeypatch.setattr(scipy.optimize, "minimize", backend)
    result = pzs.minimize(fun, torch.zeros(1), method="COBYQA", has_aux=True)
    assert result.n_fun == len(calls) == len(set(calls)) == 22
    torch.testing.assert_close(result.aux, result.x)


@needs_scipy
@pytest.mark.parametrize("dtype", [torch.float64, torch.float32])
def test_nelder_mead_callback_gets_the_value_and_aux_of_its_iterate(dtype):
    # SciPy reports the best vertex, which is rarely the point it evaluated last.
    seen = []

    def fun(x):
        return rosen(x), {"point": x.clone()}

    def callback(info):
        assert info.aux is not None
        assert torch.equal(info.aux["point"], info.x)
        assert info.fun.dtype == dtype and info.fun.item() == rosen(info.x).item()
        seen.append(info.n_fun)

    res = pzs.minimize(
        fun, torch.tensor([-1.2, 1.0], dtype=dtype), method="Nelder-Mead", has_aux=True, callback=callback
    )
    assert len(seen) > 10 and seen == sorted(seen)
    assert torch.equal(res.aux["point"], res.x)


@needs_scipy
@pytest.mark.parametrize(
    ("method", "kind"), [("trust-exact", "hess"), ("Newton-CG", "hessp"), ("trust-krylov", "hessp")]
)
def test_scipy_counts_hessian_evaluations(method, kind, x0):
    calls = []

    def hess(x):
        calls.append(None)
        return torch.autograd.functional.hessian(rosen, x)

    def hessp(x, p):
        return hess(x) @ p

    res = pzs.minimize(rosen, x0, method=method, **{kind: hess if kind == "hess" else hessp})
    assert res.n_system == len(calls) > 0
    ref = pzs.minimize(rosen, x0, method=method, **{kind: "autodiff"})
    assert ref.n_system == res.n_system  # the same path, so the same count with autodiff


@needs_scipy
@pytest.mark.parametrize("jac", ["2-point", "3-point"])
def test_scipy_finite_differences_are_value_only_calls(jac, x0):
    calls = []

    def fun(x):
        calls.append(None)
        return rosen(x)

    res = pzs.minimize(fun, x0, method="BFGS", jac=jac)
    assert res.n_fun_grad == 0
    assert res.n_fun in (len(calls), len(calls) - 1)  # a final re-evaluation is not counted


@needs_scipy
def test_scipy_callback_gets_iteration_info_and_can_stop(x0):
    seen = []

    def callback(info):
        seen.append(info)
        return info.iteration == 4

    res = pzs.minimize(lambda x: (rosen(x), {"x0": x[0] * 1}), x0, method="BFGS", has_aux=True, callback=callback)
    assert len(seen) == 5 and res.n_iter == 5 and not res.converged
    assert all(isinstance(info, piazzi.IterationInfo) for info in seen)
    assert seen[0].fun_start.item() == pytest.approx(rosen(x0).item())
    assert seen[-1].aux is not None and torch.equal(seen[-1].aux["x0"], seen[-1].x[0])
    assert torch.equal(seen[-1].x, res.x)


@needs_scipy
@pytest.mark.parametrize("method", ["Newton-CG", "trust-ncg", "trust-krylov", "trust-exact", "dogleg"])
def test_scipy_hessians_default_to_autodiff(method, x0):
    """The Newton and trust-region methods run without ``hess`` or ``hessp`` and count Hessian evaluations."""

    # trust-krylov's Lanczos process breaks down on Rosenbrock, so use a smooth convex quartic
    def quartic(x):
        return ((x - torch.tensor([1.0, -2.0], dtype=x.dtype)) ** 4).sum() + (x**2).sum()

    res = pzs.minimize(quartic, x0, method=method)
    assert res.converged
    assert res.n_system > 0
    explicit = pzs.minimize(
        quartic, x0, method=method, **{"hess" if method in ("trust-exact", "dogleg") else "hessp": "autodiff"}
    )
    assert (res.n_fun_grad, res.n_system) == (explicit.n_fun_grad, explicit.n_system)
    assert torch.equal(res.x, explicit.x)


@needs_scipy
def test_scipy_newton_cg_default_needs_no_extra_gradients(x0):
    """SciPy's default would approximate ``H p`` by finite differences of the gradient, calling ``jac`` more."""
    auto = pzs.minimize(rosen, x0, method="Newton-CG")
    fd = pzs.minimize(rosen, x0, method="Newton-CG", hess=None)
    assert auto.n_system > 0 and fd.n_system == 0
    assert auto.n_fun_grad < fd.n_fun_grad


@needs_scipy
def test_scipy_explicit_hessian_choices_are_respected(x0):
    with pytest.raises(ValueError, match="Hessian"):
        pzs.minimize(rosen, x0, method="trust-exact", hess=None)  # SciPy's behaviour, on request
    # Giving one of the two leaves the other to SciPy, not to autodiff
    res = pzs.minimize(rosen, x0, method="trust-constr", hess=scipy.optimize.BFGS())
    assert res.converged and res.n_system == 0
    res = pzs.minimize(rosen, x0, method="Newton-CG", hess="autodiff")
    assert res.n_system > 0
    assert pzs.minimize(rosen, x0, method="BFGS").n_system == 0


@needs_scipy
def test_scipy_autodiff_hessp_reuses_the_gradient_graph(x0):
    """A Hessian-vector product at a point where the gradient was just evaluated costs no new call to ``fun``."""
    calls = []

    def fun(x):
        calls.append(None)
        return rosen(x)

    res = pzs.minimize(fun, x0, method="Newton-CG")
    assert res.converged and res.n_system > 0
    assert len(calls) <= res.n_fun_grad + 1  # the final re-evaluation, if any; no call per Hessian-vector product


@needs_scipy
def test_scipy_hessian_defaults_with_args_float32_and_callable_method(x0):
    def fun(x, c):
        return rosen(x) * c

    res = pzs.minimize(fun, x0, method="trust-ncg", args=(2.0,))
    assert res.converged and res.n_system > 0
    x32 = torch.tensor([0.5, 0.5], dtype=torch.float32)
    res = pzs.minimize(lambda x: ((x - 1) ** 4).sum() + (x**2).sum(), x32, method="trust-exact")
    assert res.x.dtype == torch.float32 and res.n_system > 0
    received = {}

    def custom(fun, x0, args=(), jac=None, hess=None, hessp=None, **options):
        received.update(hess=hess, hessp=hessp)
        return scipy.optimize.OptimizeResult(x=x0, fun=fun(x0), success=True, message="", nit=0)

    pzs.minimize(rosen, x0, method=custom)
    assert received == {"hess": None, "hessp": None}  # a callable method gets SciPy's default


@needs_scipy
@pytest.mark.parametrize("method", ["trust-exact", "dogleg"])
def test_scipy_matrix_methods_reject_hessp_only(method, x0):
    with pytest.raises(ValueError, match="Hessian matrix"):
        pzs.minimize(rosen, x0, method=method, hessp="autodiff")


# x_scale: SciPy's minimisers have none, so the wrapper changes the variables to y = x / x_scale


SCALE = torch.tensor([10.0, 0.1], dtype=torch.float64)


def scaled_reference(fun, x0, scale):
    """``fun`` in the variables ``y`` that ``x_scale`` gives SciPy, and their start ``y0``."""
    y0 = x0 / scale
    return (lambda y: fun(x0 + scale * (y - y0))), y0


@needs_scipy
@pytest.mark.parametrize("method", ["BFGS", "L-BFGS-B", "Nelder-Mead", "trust-exact", "Newton-CG"])
def test_x_scale_is_an_exact_change_of_variables(x0, method):
    seen = []

    def recording(x):
        seen.append(x.clone())
        return rosen(x)

    options = {"maxiter": 5000} if method == "Nelder-Mead" else None
    res = pzs.minimize(recording, x0, method, x_scale=SCALE, options=options)
    fun_y, y0 = scaled_reference(rosen, x0, SCALE)
    ref = pzs.minimize(fun_y, y0, method, options=options)
    assert torch.equal(seen[0], x0)  # x0 itself, not x0 rebuilt from y0
    torch.testing.assert_close(res.x, x0 + SCALE * (ref.x - y0))
    assert (res.n_fun_grad, res.n_fun, res.n_system) == (ref.n_fun_grad, ref.n_fun, ref.n_system)
    np.testing.assert_array_equal(res.raw.x, ref.raw.x)  # raw keeps SciPy's own variables


@needs_scipy
def test_x_scale_converts_bounds_by_the_same_map(x0):
    # The unconstrained minimiser (1, 1) is outside the box: the solution is on the upper bound of x[0].
    pairs = [(-2.0, 0.5), (None, 2.0)]  # one (min, max) pair per variable, as scipy.optimize.minimize reads them
    plain = pzs.minimize(rosen, x0, "L-BFGS-B", bounds=pairs)
    assert plain.converged and abs(plain.x[0].item() - 0.5) <= 1e-12
    lower = torch.tensor([-2.0, -torch.inf], dtype=torch.float64)
    upper = torch.tensor([0.5, 2.0], dtype=torch.float64)
    for bounds in (pairs, scipy.optimize.Bounds(lower, upper), torch.stack([lower, upper], 1)):
        res = pzs.minimize(rosen, x0, "L-BFGS-B", bounds=bounds, x_scale=SCALE)
        assert res.converged, res.message
        torch.testing.assert_close(res.x, plain.x, atol=1e-6, rtol=0)
        assert abs(res.x[0].item() - 0.5) <= 1e-12


@needs_scipy
def test_x_scale_with_bounds_never_rounds_outside_the_box():
    # Regression: x = x0 + x_scale * (y - y0) at y on the converted bound fell an ulp below the bound for these
    # values, so L-BFGS-B, stopping on the bound, evaluated fun outside the box. The chart now clamps the point.
    x0 = torch.tensor([-0.59, -2.9], dtype=torch.float64)
    seen = []

    def recording(x):
        seen.append(x.detach().clone())
        return (x[0] + 5) ** 2 + (x[1] - 1) ** 2  # the minimiser in the box is on the lower bound of x[0]

    bounds = scipy.optimize.Bounds(np.array([-1.24, -np.inf]), np.array([np.inf, np.inf]))
    res = pzs.minimize(recording, x0, "L-BFGS-B", bounds=bounds, x_scale=torch.tensor([0.91, 1.0]))
    assert min(x[0].item() for x in seen) >= -1.24
    assert res.x[0].item() == -1.24


@needs_scipy
@pytest.mark.parametrize(
    ("method", "derivatives"),
    [("BFGS", ("jac",)), ("trust-exact", ("jac", "hess")), ("Newton-CG", ("jac", "hessp"))],
)
def test_x_scale_applies_the_chain_rule_to_callable_derivatives(x0, method, derivatives):
    def grad(x):
        x = x.detach().requires_grad_(True)
        with torch.enable_grad():
            return torch.autograd.grad(rosen(x), x)[0]

    def hess(x):
        return torch.autograd.functional.hessian(rosen, x)

    def hessp(x, p):
        return hess(x) @ p

    given = {"jac": grad, "hess": hess, "hessp": hessp}
    kwargs = {name: given[name] for name in derivatives}
    res = pzs.minimize(rosen, x0, method, x_scale=SCALE, **kwargs)
    auto = pzs.minimize(rosen, x0, method, x_scale=SCALE)
    assert res.converged and auto.converged
    torch.testing.assert_close(res.x, auto.x, atol=1e-8, rtol=0)
    assert res.raw.nit == auto.raw.nit


@needs_scipy
def test_x_scale_rejects_constraints(x0):
    constraint = {"type": "ineq", "fun": lambda x: 1 - x[0]}
    with pytest.raises(ValueError, match="constraints"):
        pzs.minimize(rosen, x0, "SLSQP", x_scale=SCALE, constraints=[constraint])


@needs_scipy
def test_euclidean_manifold_is_plain_vectors(x0):
    # piazzi.Euclidean is no manifold: SciPy gets the plain variables, so bounds still work and the run is the
    # same as without it (it used to go through a chart fixed at x0, which rejected bounds).
    pairs = [(-2.0, 0.5), (None, 2.0)]
    res = pzs.minimize(rosen, x0, "L-BFGS-B", bounds=pairs, manifold=piazzi.Euclidean())
    ref = pzs.minimize(rosen, x0, "L-BFGS-B", bounds=pairs)
    assert torch.equal(res.x, ref.x) and res.n_fun_grad == ref.n_fun_grad
