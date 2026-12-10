"""Tests of the residuals with eliminated linear parameters: varpro_residual and correlation_residual."""

import inspect

import pytest
import torch

import piazzi
from piazzi._manifolds import scaled_manifold


def central_jacobian(fun, x, eps=1e-6):
    cols = [(fun(x + eps * e) - fun(x - eps * e)) / (2 * eps) for e in torch.eye(x.numel(), dtype=x.dtype)]
    return torch.stack(cols, -1)


def jacobian(fun, x):
    with piazzi._tensors.quiet_jvp_warnings():
        return torch.func.jacfwd(fun)(x)


# A sum of two exponentials and an offset: rates are nonlinear, amplitudes and offset linear.
T = torch.linspace(0, 5, 60, dtype=torch.float64)
RATES = torch.tensor([0.5, 3.0], dtype=torch.float64)
COEFFS = torch.tensor([2.0, 1.0, 0.3], dtype=torch.float64)


def basis(rates, t=T):
    return torch.stack([torch.exp(-rates[0] * t), torch.exp(-rates[1] * t), torch.ones_like(t)], -1)


def noisy_data(dtype=torch.float64, sigma=0.01):
    gen = torch.Generator().manual_seed(0)
    y = basis(RATES) @ COEFFS + sigma * torch.randn(T.shape, generator=gen, dtype=torch.float64)
    return y.to(dtype)


WEIGHTS = torch.linspace(0.2, 2.0, 60, dtype=torch.float64)


# -- varpro_residual -------------------------------------------------------------------------


@pytest.mark.parametrize("weights", [None, WEIGHTS])
def test_varpro_matches_weighted_lstsq(weights):
    y = noisy_data()
    Phi = basis(torch.tensor([0.4, 2.0], dtype=torch.float64))
    r, c = piazzi.varpro_residual(Phi, y, weights=weights)
    w = torch.ones_like(y) if weights is None else weights
    c_ref = torch.linalg.lstsq(w.sqrt()[:, None] * Phi, w.sqrt() * y).solution
    torch.testing.assert_close(c, c_ref)
    torch.testing.assert_close(r, w.sqrt() * (y - Phi @ c_ref))
    _, c_k = piazzi.varpro_residual(Phi, y, weights=weights, jacobian="kaufman")
    torch.testing.assert_close(c_k, c_ref)


@pytest.mark.parametrize("weights", [None, WEIGHTS])
def test_varpro_full_jacobian_matches_finite_differences(weights):
    y = noisy_data()

    def fun(rates):
        return piazzi.varpro_residual(basis(rates), y, weights=weights)[0]

    x = torch.tensor([0.4, 2.0], dtype=torch.float64)
    torch.testing.assert_close(jacobian(fun, x), central_jacobian(fun, x), atol=1e-8, rtol=1e-6)


@pytest.mark.parametrize("weights", [None, WEIGHTS])
def test_varpro_kaufman_jacobian_is_projected_basis_derivative(weights):
    y = noisy_data()
    x = torch.tensor([0.4, 2.0], dtype=torch.float64)
    sw = torch.ones_like(y) if weights is None else weights.sqrt()
    A = sw[:, None] * basis(x)
    dA = sw[:, None, None] * jacobian(basis, x)  # (N, k, p)
    Q, _ = torch.linalg.qr(A)
    _, c = piazzi.varpro_residual(basis(x), y, weights=weights, jacobian="kaufman")
    expected = -torch.einsum("nkp,k->np", dA, c)
    expected = expected - Q @ (Q.T @ expected)
    J = jacobian(lambda z: piazzi.varpro_residual(basis(z), y, weights=weights, jacobian="kaufman")[0], x)
    torch.testing.assert_close(J, expected)
    # The dropped term is linear in the residual, so the two Jacobians agree for an exact fit.
    y_exact = basis(x) @ COEFFS
    J_full = jacobian(lambda z: piazzi.varpro_residual(basis(z), y_exact)[0], x)
    J_kauf = jacobian(lambda z: piazzi.varpro_residual(basis(z), y_exact, jacobian="kaufman")[0], x)
    torch.testing.assert_close(J_full, J_kauf)


@pytest.mark.parametrize("jac", ["full", "kaufman"])
def test_varpro_reverse_mode_matches_forward_mode(jac):
    y = noisy_data()
    x = torch.tensor([0.4, 2.0], dtype=torch.float64)

    def fun(rates):
        return piazzi.varpro_residual(basis(rates), y, jacobian=jac)[0]

    torch.testing.assert_close(torch.autograd.functional.jacobian(fun, x), jacobian(fun, x))


@pytest.mark.parametrize("jac", ["full", "kaufman"])
def test_varpro_batched_blocks_are_independent(jac):
    y = noisy_data()
    xs = torch.tensor([[0.4, 2.0], [0.6, 3.5]], dtype=torch.float64)
    Phi = torch.stack([basis(x) for x in xs])
    Y = torch.stack([y, 2 * y + 1])
    W = torch.stack([WEIGHTS, WEIGHTS.flip(0)])
    r, c = piazzi.varpro_residual(Phi, Y, weights=W, jacobian=jac)
    for i in range(2):
        r_i, c_i = piazzi.varpro_residual(Phi[i], Y[i], weights=W[i], jacobian=jac)
        torch.testing.assert_close(r[i], r_i)
        torch.testing.assert_close(c[i], c_i)


@pytest.mark.parametrize("jac", ["full", "kaufman"])
@pytest.mark.parametrize("method", ["lm", "dogleg"])
def test_varpro_optimum_matches_joint_fit(jac, method):
    y = noisy_data()

    def joint(p):
        return basis(p[:2]) @ p[2:] - y

    ref = piazzi.least_squares(joint, torch.tensor([0.4, 2.5, 1.0, 1.0, 0.0], dtype=torch.float64), method=method)
    assert ref.converged
    res = piazzi.least_squares(
        lambda x: piazzi.varpro_residual(basis(x), y, jacobian=jac),
        torch.tensor([0.4, 2.5], dtype=torch.float64),
        has_aux=True,
        method=method,
    )
    assert res.converged, res.message
    torch.testing.assert_close(res.x, ref.x[:2], atol=1e-7, rtol=1e-7)
    torch.testing.assert_close(res.aux, ref.x[2:], atol=1e-7, rtol=1e-7)
    torch.testing.assert_close(res.fun, ref.fun, atol=1e-12, rtol=1e-9)


@pytest.mark.parametrize("jac", ["full", "kaufman"])
def test_varpro_float32(jac):
    y = noisy_data(torch.float32)
    t = T.float()
    res = piazzi.least_squares(
        lambda x: piazzi.varpro_residual(basis(x, t), y, jacobian=jac),
        torch.tensor([0.4, 2.5]),
        has_aux=True,
    )
    assert res.converged, res.message
    ref = piazzi.least_squares(
        lambda x: piazzi.varpro_residual(basis(x), y.double()),
        torch.tensor([0.4, 2.5], dtype=torch.float64),
        has_aux=True,
    )
    torch.testing.assert_close(res.x.double(), ref.x, atol=2e-3, rtol=2e-3)
    torch.testing.assert_close(res.aux.double(), ref.aux, atol=2e-3, rtol=2e-3)


def test_varpro_parameter_dependent_mask_with_zeros_has_finite_jacobian():
    y = noisy_data()

    def fun(x):
        # A window that depends on a parameter and is exactly zero outside it.
        w = torch.relu(1 - ((T - 2.5) / x[2]) ** 2)
        return piazzi.varpro_residual(basis(x[:2]), y, weights=w)[0]

    x = torch.tensor([0.4, 2.0, 2.0], dtype=torch.float64)
    J = jacobian(fun, x)
    assert torch.isfinite(J).all()
    assert (J[T > 4.5] == 0).all()
    torch.testing.assert_close(J, central_jacobian(fun, x), atol=1e-7, rtol=1e-6)


def test_varpro_gauge_parameter_is_a_null_direction():
    y = noisy_data()

    def fun(x):  # x[2] rescales the first column: it does not change the span
        Phi = basis(x[:2])
        Phi = torch.cat([x[2] * Phi[:, :1], Phi[:, 1:]], -1)
        return piazzi.varpro_residual(Phi, y)[0]

    x = torch.tensor([0.4, 2.0, 1.7], dtype=torch.float64)
    J = jacobian(fun, x)
    assert J[:, 2].abs().max() < 1e-12 * J.abs().max()
    res = piazzi.least_squares(fun, x)  # Levenberg-Marquardt damping copes
    assert res.converged, res.message
    torch.testing.assert_close(res.x[:2], RATES, atol=0.05, rtol=0.05)


def test_varpro_rejects_bad_arguments():
    y = noisy_data()
    with pytest.raises(ValueError, match="jacobian"):
        piazzi.varpro_residual(basis(RATES), y, jacobian="golub")
    with pytest.raises(ValueError, match="shape"):
        piazzi.varpro_residual(basis(RATES), y[:-1])
    with pytest.raises(ValueError, match="rows"):
        piazzi.varpro_residual(torch.ones(2, 3, dtype=torch.float64), torch.ones(2, dtype=torch.float64))


# -- correlation_residual --------------------------------------------------------------------

X = torch.linspace(-3, 3, 200, dtype=torch.float64)


def bump(p, x=X):
    """A Gaussian bump with centre p[0] and width p[1]."""
    return torch.exp(-(((x - p[0]) / p[1]) ** 2))


def weighted_pearson(f, g, w):
    """The weighted correlation coefficient, from torch.cov rather than the formula under test."""
    C = torch.cov(torch.stack([f, g]), aweights=w)
    return (C[0, 1] / torch.sqrt(C[0, 0] * C[1, 1])).item()


@pytest.mark.parametrize("weights", [None, torch.linspace(0.1, 1.0, 200, dtype=torch.float64)])
@pytest.mark.parametrize("absolute", [False, True])
@pytest.mark.parametrize("sign", [1.0, -1.0])
def test_correlation_cost_matches_weighted_pearson(weights, absolute, sign):
    f = bump(torch.tensor([0.3, 1.2], dtype=torch.float64))
    g = sign * bump(torch.tensor([-0.2, 0.9], dtype=torch.float64)) + 0.1 * torch.sin(3 * X)
    r = piazzi.correlation_residual(f, g, weights=weights, absolute=absolute)
    rho = weighted_pearson(f, g, torch.ones_like(f) if weights is None else weights)
    expected = 0.5 * (1 - rho**2) if absolute else 1 - rho
    assert 0.5 * torch.dot(r, r).item() == pytest.approx(expected, abs=1e-12)


def test_correlation_is_invariant_to_gain_and_offset():
    f = bump(torch.tensor([0.3, 1.2], dtype=torch.float64))
    g = bump(torch.tensor([-0.2, 0.9], dtype=torch.float64))
    torch.testing.assert_close(
        piazzi.correlation_residual(3 * f - 2, g, absolute=False), piazzi.correlation_residual(f, g, absolute=False)
    )
    torch.testing.assert_close(
        piazzi.correlation_residual(-3 * f - 2, g, absolute=True), piazzi.correlation_residual(f, g, absolute=True)
    )


@pytest.mark.parametrize(
    "case",
    ["both", "fixed_g", "fixed_f", "weighted", "inverted", "mask"],
)
def test_correlation_jacobian_matches_finite_differences(case):
    fixed = 2.0 - 0.5 * bump(torch.tensor([0.4, 1.1], dtype=torch.float64))
    weights = torch.linspace(0.1, 1.0, 200, dtype=torch.float64) if case == "weighted" else None
    absolute = case == "inverted"

    def fun(p):
        if case == "both":
            return piazzi.correlation_residual(bump(p[:2]), bump(p[2:]) + 0.3 * X)
        if case == "fixed_f":
            return piazzi.correlation_residual(fixed, bump(p))
        if case == "mask":
            w = torch.relu(1 - (X / p[2]) ** 2)
            return piazzi.correlation_residual(bump(p[:2]), fixed, weights=w)
        sign = -1.0 if absolute else 1.0
        return piazzi.correlation_residual(bump(p), sign * fixed, weights=weights, absolute=absolute)

    p = {"both": [0.1, 1.3, -0.2, 0.8], "mask": [0.1, 1.3, 2.0]}.get(case, [0.1, 1.3])
    p = torch.tensor(p, dtype=torch.float64)
    J = jacobian(fun, p)
    assert torch.isfinite(J).all()
    torch.testing.assert_close(J, central_jacobian(fun, p), atol=1e-8, rtol=1e-6)


@pytest.mark.parametrize("dtype", [torch.float64, torch.float32])
def test_correlation_optimum_matches_joint_and_varpro_fits(dtype):
    gen = torch.Generator().manual_seed(1)
    x = X.to(dtype)
    p_true = torch.tensor([0.4, 0.8], dtype=dtype)
    g = 3.0 * bump(p_true, x) - 1.0 + 0.05 * torch.randn(x.shape, generator=gen, dtype=dtype)
    p0 = torch.tensor([0.0, 1.2], dtype=dtype)

    res = piazzi.least_squares(lambda p: piazzi.correlation_residual(bump(p, x), g), p0)
    assert res.converged, res.message
    vp = piazzi.least_squares(
        lambda p: piazzi.varpro_residual(torch.stack([bump(p, x), torch.ones_like(x)], -1), g), p0, has_aux=True
    )
    joint = piazzi.least_squares(
        lambda q: q[2] * bump(q[:2], x) + q[3] - g, torch.tensor([0.0, 1.2, 1.0, 0.0], dtype=dtype)
    )
    tol = 1e-8 if dtype == torch.float64 else 2e-4
    torch.testing.assert_close(res.x, joint.x[:2], atol=tol, rtol=tol)
    torch.testing.assert_close(vp.x, joint.x[:2], atol=tol, rtol=tol)
    torch.testing.assert_close(vp.aux, joint.x[2:], atol=10 * tol, rtol=10 * tol)


def test_correlation_absolute_with_fixed_g_is_scaled_varpro():
    g = 2.0 - 0.5 * bump(torch.tensor([0.4, 1.1], dtype=torch.float64)) + 0.1 * torch.sin(3 * X)
    f = bump(torch.tensor([0.1, 1.3], dtype=torch.float64))
    r = piazzi.correlation_residual(f, g, absolute=True)
    r_vp, _ = piazzi.varpro_residual(torch.stack([f, torch.ones_like(f)], -1), g)
    torch.testing.assert_close(r, r_vp / (g - g.mean()).norm())


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("kind", ["correlation", "full", "kaufman"])
def test_product_model_matches_dense_in_scaled_tangent_coordinates(dtype, kind):
    samples = X.to(dtype)
    x0 = samples.new_tensor([0.0, 1.2])
    fixed = 3.0 * bump(samples.new_tensor([0.4, 0.8]), samples) - 1.0
    count = 0

    def residual(p):
        nonlocal count
        count += 1
        moving = bump(p, samples)
        if kind == "correlation":
            return piazzi.correlation_residual(moving, fixed), {"point": p, "kind": kind}
        basis = torch.stack([moving, torch.ones_like(moving)], -1)
        values, coefficients = piazzi.varpro_residual(basis, fixed, jacobian=kind)
        return values, {"point": p, "kind": kind, "coefficients": coefficients}

    manifold = scaled_manifold(None, samples.new_tensor([0.5, 2.0]))
    dense = piazzi.residual_model(residual, has_aux=True, manifold=manifold)(x0)
    count = 0
    products = piazzi.residual_model(residual, has_aux=True, manifold=manifold, jacobian_mode="products")(x0)
    assert count == 1 and products.J is None
    tol = {"rtol": 1e-4, "atol": 1e-4} if dtype == torch.float32 else {}
    torch.testing.assert_close((products.loss, products.g, products.H), (dense.loss, dense.g, dense.H), **tol)
    assert products.aux["kind"] == dense.aux["kind"] == kind
    torch.testing.assert_close(
        {key: value for key, value in products.aux.items() if key != "kind"},
        {key: value for key, value in dense.aux.items() if key != "kind"},
    )


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("manifold", [piazzi.SO3(), piazzi.SO3("left"), piazzi.SE3()], ids=["so3", "so3-left", "se3"])
def test_product_model_matches_dense_on_pose_manifolds(dtype, manifold):
    """The tangent space is smaller than the ambient space (3 or 6 against 9 or 16)."""
    generator = torch.Generator().manual_seed(0)
    points = torch.randn(30, 3, generator=generator, dtype=torch.float64).to(dtype)
    size = 3 if isinstance(manifold, piazzi.SO3) else 6
    truth = manifold.plus(torch.eye(*manifold.ambient_shape, dtype=dtype), 0.3 * torch.ones(size, dtype=dtype))
    x0 = manifold.plus(torch.eye(*manifold.ambient_shape, dtype=dtype), -0.2 * torch.ones(size, dtype=dtype))

    def move(x):
        return points @ x[:3, :3].T + (x[:3, 3] if x.shape[-1] == 4 else 0.0)

    target = move(truth)

    def residual(x):
        return (move(x) - target).reshape(-1)

    dense = piazzi.residual_model(residual, manifold=manifold)(x0)
    products = piazzi.residual_model(residual, manifold=manifold, jacobian_mode="products")(x0)
    assert products.J is None and products.H.shape == (size, size)
    tol = {"rtol": 1e-4, "atol": 1e-4} if dtype == torch.float32 else {}
    torch.testing.assert_close((products.loss, products.g, products.H), (dense.loss, dense.g, dense.H), **tol)


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"jacobian_mode": "unknown"}, "jacobian_mode"),
        ({"jacobian_mode": "products", "loss": "huber"}, "requires jac=None"),
        ({"jacobian_mode": "products", "jac": lambda x: torch.eye(x.numel())}, "requires jac=None"),
        ({"jacobian_mode": "products", "linear_solver": "qr"}, "requires J"),
        ({"jacobian_mode": "products", "linear_solver": "lsmr"}, "requires J"),
    ],
)
def test_incompatible_product_model_options_fail_before_evaluation(options, message):
    def residual(x):
        pytest.fail("the unsupported model evaluated its residual")

    with pytest.raises(ValueError, match=message):
        piazzi.least_squares(residual, torch.ones(1), **options)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("method", ["gn", "lm", "dogleg", "trf"])
def test_products_and_forward_agree_across_least_squares_methods(dtype, method):
    x0 = torch.zeros(2, dtype=dtype)
    A = x0.new_tensor([[1, 2], [2, -1], [1, 0]])
    target = x0.new_tensor([0.5, 1.0])
    options = {"bounds": (0.0, 2.0)} if method == "trf" else {"x_scale": x0.new_tensor([2.0, 0.5])}

    def residual(x):
        return A @ (x - target)

    products = piazzi.least_squares(residual, x0, method=method, jacobian_mode="products", **options)
    dense = piazzi.least_squares(residual, x0, method=method, **options)
    assert products.converged and dense.converged
    torch.testing.assert_close(products.x, target, atol=2e-5, rtol=2e-5)
    torch.testing.assert_close(products.x, dense.x)


def test_correlation_absolute_aligns_inverted_contrast():
    fixed = 5.0 - 2.0 * bump(torch.tensor([0.4, 1.0], dtype=torch.float64))
    p0 = torch.tensor([0.0, 1.5], dtype=torch.float64)
    res = piazzi.least_squares(lambda p: piazzi.correlation_residual(bump(p), fixed, absolute=True), p0)
    assert res.converged, res.message
    torch.testing.assert_close(res.x, torch.tensor([0.4, 1.0], dtype=torch.float64), atol=1e-6, rtol=1e-6)
    assert res.fun.item() < 1e-10  # rho = -1
    # With absolute=False, the solver maximises rho, and moves the bump away from the dip.
    plain = piazzi.least_squares(lambda p: piazzi.correlation_residual(bump(p), fixed, absolute=False), p0)
    assert abs(plain.x[0].item() - 0.4) > 1.0


def test_correlation_batched_blocks_are_independent():
    f = torch.stack(
        [bump(torch.tensor([0.3, 1.2], dtype=torch.float64)), bump(torch.tensor([0.0, 0.5], dtype=torch.float64))]
    )
    g = torch.stack([X**2, torch.sin(X)])
    w = torch.linspace(0.1, 1.0, 200, dtype=torch.float64)
    r = piazzi.correlation_residual(f, g, weights=w)
    for i in range(2):
        torch.testing.assert_close(r[i], piazzi.correlation_residual(f[i], g[i], weights=w))


def test_correlation_gauge_parameter_is_a_null_direction():
    fixed = 2.0 + bump(torch.tensor([0.4, 0.8], dtype=torch.float64))

    def fun(p):  # p[2] and p[3] rescale and offset the moving signal
        return piazzi.correlation_residual(p[2] * bump(p[:2]) + p[3], fixed)

    p = torch.tensor([0.0, 1.2, 1.5, 0.3], dtype=torch.float64)
    J = jacobian(fun, p)
    assert J[:, 2:].abs().max() < 1e-12 * J.abs().max()
    res = piazzi.least_squares(fun, p)
    assert res.converged, res.message
    torch.testing.assert_close(res.x[:2], torch.tensor([0.4, 0.8], dtype=torch.float64), atol=1e-6, rtol=1e-6)


def test_correlation_default_maximises_absolute_rho():
    f = bump(torch.tensor([0.3, 1.2], dtype=torch.float64))
    g = -bump(torch.tensor([-0.2, 0.9], dtype=torch.float64))
    torch.testing.assert_close(piazzi.correlation_residual(f, g), piazzi.correlation_residual(f, g, absolute=True))


def test_correlation_rejects_mismatched_shapes():
    with pytest.raises(ValueError, match="last dimension"):
        piazzi.correlation_residual(torch.ones(3), torch.ones(4))


def test_least_squares_explains_a_forgotten_has_aux():
    y = noisy_data()
    with pytest.raises(TypeError, match="has_aux=True"):
        piazzi.least_squares(
            lambda x: piazzi.varpro_residual(basis(x), y), torch.tensor([0.4, 2.5], dtype=torch.float64)
        )
    with pytest.raises(ValueError, match=r"\(residuals, aux\)"):
        piazzi.least_squares(
            lambda x: basis(x) @ COEFFS - y, torch.tensor([0.4, 2.5], dtype=torch.float64), has_aux=True
        )


@pytest.mark.parametrize("weights", [None, WEIGHTS])
def test_varpro_gradient_is_exact_for_kaufman_too(weights):
    # The gradient of 0.5 ||r||^2 is -(dPhi c)^T W^(1/2) r, as if c were fixed at its optimum
    # (Golub and Pereyra), so the dropped term of Kaufman's Jacobian does not change it.
    y = noisy_data(sigma=0.1)
    x = torch.tensor([0.4, 2.0], dtype=torch.float64)
    grads = []
    for jac in ("full", "kaufman"):
        xg = x.clone().requires_grad_()
        r, _ = piazzi.varpro_residual(basis(xg), y, weights=weights, jacobian=jac)
        grads.append(torch.autograd.grad(0.5 * r.square().sum(), xg)[0])
    r, c = piazzi.varpro_residual(basis(x), y, weights=weights)
    sw = torch.ones_like(y) if weights is None else weights.sqrt()
    dPhi = jacobian(basis, x)  # (N, k, p)
    expected = -torch.einsum("nkp,k,n->p", dPhi, c, sw * r)
    torch.testing.assert_close(grads[0], expected)
    torch.testing.assert_close(grads[1], expected)


# -- review fixes ----------------------------------------------------------------------------


@pytest.mark.parametrize(
    "weights", [torch.tensor([[2.0], [3.0]], dtype=torch.float64), torch.tensor(4.0, dtype=torch.float64)]
)
def test_correlation_uniform_broadcast_weights_change_nothing(weights):
    # Regression: the weighted mean divided by weights.sum(-1) before broadcasting, so a weight per
    # block (B, 1) or a scalar summed one entry instead of N.
    f = torch.stack(
        [bump(torch.tensor([0.3, 1.2], dtype=torch.float64)), bump(torch.tensor([0.0, 0.5], dtype=torch.float64))]
    )
    g = torch.stack([X**2, torch.sin(X)])
    for absolute in (True, False):
        torch.testing.assert_close(
            piazzi.correlation_residual(f, g, weights=weights, absolute=absolute),
            piazzi.correlation_residual(f, g, absolute=absolute),
        )


def test_integer_and_boolean_weights_use_the_dtype_of_the_data():
    y = noisy_data()
    Phi = basis(torch.tensor([0.4, 2.0], dtype=torch.float64))
    w_int = torch.tensor([1, 2] * 30)
    r, c = piazzi.varpro_residual(Phi, y, weights=w_int)
    r_ref, c_ref = piazzi.varpro_residual(Phi, y, weights=w_int.to(torch.float64))
    assert r.dtype == torch.float64
    torch.testing.assert_close(r, r_ref, atol=0, rtol=0)
    torch.testing.assert_close(c, c_ref, atol=0, rtol=0)
    mask = T < 4.0
    f, g = bump(torch.tensor([0.3, 1.2], dtype=torch.float64), T), T**2
    torch.testing.assert_close(
        piazzi.correlation_residual(f, g, weights=mask),
        piazzi.correlation_residual(f, g, weights=mask.to(torch.float64)),
    )


def test_negative_weights_raise():
    y = noisy_data()
    w = WEIGHTS.clone()
    w[3] = -1.0
    with pytest.raises(ValueError, match="non-negative"):
        piazzi.varpro_residual(basis(RATES), y, weights=w)
    with pytest.raises(ValueError, match="non-negative"):
        piazzi.correlation_residual(T, y, weights=w)


@pytest.mark.parametrize("jac", ["full", "kaufman"])
def test_varpro_rank_deficient_basis_gives_nan(jac):
    # Regression: QR without pivoting returned a finite residual, projected off an arbitrary extra
    # direction, with a cost below the true one, which a solver could accept.
    y = noisy_data()
    r, c = piazzi.varpro_residual(basis(torch.tensor([1.0, 1.0], dtype=torch.float64)), y, jacobian=jac)
    assert torch.isnan(r).all() and torch.isnan(c).all()
    # A basis whose columns are merely close is fine.
    r, c = piazzi.varpro_residual(basis(torch.tensor([1.0, 1.0001], dtype=torch.float64)), y, jacobian=jac)
    assert torch.isfinite(r).all() and torch.isfinite(c).all()
    # Only the deficient block of a batch is NaN.
    Phi = torch.stack([basis(torch.tensor([1.0, 1.0], dtype=torch.float64)), basis(RATES)])
    r, c = piazzi.varpro_residual(Phi, torch.stack([y, y]), jacobian=jac)
    assert torch.isnan(r[0]).all() and torch.isfinite(r[1]).all() and torch.isfinite(c[1]).all()
    res = piazzi.least_squares(
        lambda x: piazzi.varpro_residual(basis(x), y, jacobian=jac),
        torch.tensor([1.0, 1.0], dtype=torch.float64),
        has_aux=True,
    )
    assert not res.converged


def test_least_squares_accepts_a_list_with_has_aux():
    y = noisy_data()
    res = piazzi.least_squares(
        lambda x: list(piazzi.varpro_residual(basis(x), y)), torch.tensor([0.4, 2.5], dtype=torch.float64), has_aux=True
    )
    assert res.converged
    torch.testing.assert_close(res.aux, piazzi.varpro_residual(basis(res.x), y)[1])


def test_scipy_least_squares_with_varpro_and_has_aux():
    scipy_optimize = pytest.importorskip("scipy.optimize")  # piazzi.scipy raises ImportError, which does not skip
    import piazzi.scipy as pzs

    y = noisy_data()
    x0 = torch.tensor([0.4, 2.5], dtype=torch.float64)

    def fun(x):
        return piazzi.varpro_residual(basis(x), y)

    res = pzs.least_squares(fun, x0, has_aux=True)
    ref = piazzi.least_squares(fun, x0, has_aux=True)
    torch.testing.assert_close(res.x, ref.x, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(res.aux, piazzi.varpro_residual(basis(res.x), y)[1])
    with pytest.raises(TypeError, match="has_aux=True"):
        pzs.least_squares(fun, x0)
    if "callback" in inspect.signature(scipy_optimize.least_squares).parameters:  # SciPy 1.16 or later
        infos = []
        pzs.least_squares(fun, x0, has_aux=True, callback=infos.append)
        assert any(info.aux is not None for info in infos)
