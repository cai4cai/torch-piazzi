import math

import pytest
import torch

import piazzi
from piazzi._tensors import quiet_jvp_warnings

D = torch.float64


def twist_matrix(xi):
    """4 x 4 matrix of the se(3) element (rho, omega)."""
    out = torch.zeros(4, 4, dtype=xi.dtype)
    out[:3, :3] = piazzi.so3_hat(xi[3:])
    out[:3, 3] = xi[:3]
    return out


def translation(c):
    out = torch.eye(4, dtype=c.dtype)
    out[:3, 3] = c
    return out


def random_pose(seed, scale=1.0):
    g = torch.Generator().manual_seed(seed)
    return piazzi.se3_exp(scale * torch.randn(6, generator=g, dtype=D))


ANGLES = [0.0, 1e-12, 1e-6, 1e-3, 0.0999, 0.1001, 0.5, 2.0, 3.1]


@pytest.mark.parametrize("angle", ANGLES)
def test_so3_exp_matches_matrix_exp(angle):
    axis = torch.tensor([0.3, -0.5, 0.8], dtype=D)
    w = angle * axis / axis.norm()
    R = piazzi.so3_exp(w)
    torch.testing.assert_close(R, torch.linalg.matrix_exp(piazzi.so3_hat(w)), atol=1e-15, rtol=0)
    torch.testing.assert_close(R @ R.T, torch.eye(3, dtype=D), atol=1e-15, rtol=0)


@pytest.mark.parametrize("angle", ANGLES)
def test_se3_exp_matches_matrix_exp(angle):
    xi = torch.tensor([1.0, -2.0, 0.5, 0.3, -0.5, 0.8], dtype=D)
    xi[3:] *= angle / xi[3:].norm()
    torch.testing.assert_close(piazzi.se3_exp(xi), torch.linalg.matrix_exp(twist_matrix(xi)), atol=1e-14, rtol=0)


@pytest.mark.parametrize("angle", ANGLES)
def test_exp_float32_accuracy(angle):
    xi = torch.tensor([1.0, -2.0, 0.5, 0.3, -0.5, 0.8], dtype=D)
    xi[3:] *= angle / xi[3:].norm()
    torch.testing.assert_close(piazzi.se3_exp(xi.float()).double(), piazzi.se3_exp(xi), atol=1e-6, rtol=0)


def test_exp_batched():
    xi = torch.randn(5, 2, 6, dtype=D)
    T = piazzi.se3_exp(xi)
    assert T.shape == (5, 2, 4, 4)
    torch.testing.assert_close(T[3, 1], piazzi.se3_exp(xi[3, 1]))
    torch.testing.assert_close(piazzi.so3_exp(xi[..., 3:]), T[..., :3, :3])


@pytest.mark.parametrize("mode", ["fwd", "rev"])
def test_exp_derivative_at_zero_is_finite_and_exact(mode):
    jac = torch.func.jacfwd if mode == "fwd" else torch.func.jacrev
    for dtype in (torch.float32, D):
        with quiet_jvp_warnings():
            J_so3 = jac(piazzi.so3_exp)(torch.zeros(3, dtype=dtype))  # dR / dw_k = hat(e_k)
            J_se3 = jac(piazzi.se3_exp)(torch.zeros(6, dtype=dtype))
        assert J_so3.dtype == J_se3.dtype == dtype
        torch.testing.assert_close(J_so3.permute(2, 0, 1), piazzi.so3_hat(torch.eye(3, dtype=dtype)))
        basis = torch.stack([twist_matrix(e) for e in torch.eye(6, dtype=dtype)])
        torch.testing.assert_close(J_se3.permute(2, 0, 1), basis)


@pytest.mark.parametrize("side", ["right", "left"])
@pytest.mark.parametrize("retraction", ["decoupled", "exp"])
@pytest.mark.parametrize("with_pivot", [False, True])
def test_se3_plus_matches_reference(side, retraction, with_pivot):
    T = random_pose(0)
    xi = torch.tensor([0.4, -0.2, 0.7, 0.5, 0.1, -0.9], dtype=D)
    c = torch.tensor([10.0, -3.0, 2.0], dtype=D)
    if retraction == "exp":
        inc = torch.linalg.matrix_exp(twist_matrix(xi))
    else:
        inc = translation(xi[:3]) @ torch.linalg.matrix_exp(twist_matrix(torch.cat([torch.zeros(3, dtype=D), xi[3:]])))
    if with_pivot:
        inc = translation(c) @ inc @ translation(-c)
    expected = T @ inc if side == "right" else inc @ T
    M = piazzi.SE3(side=side, retraction=retraction, pivot=c if with_pivot else None)
    torch.testing.assert_close(M.plus(T, xi), expected, atol=1e-13, rtol=0)
    torch.testing.assert_close(M.plus(T.reshape(-1), xi), expected.reshape(-1), atol=1e-13, rtol=0)
    torch.testing.assert_close(M.plus(T, torch.zeros(6, dtype=D)), T)


@pytest.mark.parametrize("side", ["right", "left"])
def test_se3_decoupled_and_exp_share_jacobian_at_zero(side):
    T, c = random_pose(1), torch.tensor([1.0, 2.0, 3.0], dtype=D)
    zero = torch.zeros(6, dtype=D)
    with quiet_jvp_warnings():
        Js = [
            torch.func.jacfwd(piazzi.SE3(side=side, retraction=r, pivot=c).plus, argnums=1)(T, zero)
            for r in ("decoupled", "exp")
        ]
    torch.testing.assert_close(Js[0], Js[1])


@pytest.mark.parametrize("side", ["right", "left"])
def test_so3_plus(side):
    R, w = piazzi.so3_exp(torch.tensor([0.3, 1.0, -0.4], dtype=D)), torch.tensor([0.2, -0.1, 0.5], dtype=D)
    expected = R @ piazzi.so3_exp(w) if side == "right" else piazzi.so3_exp(w) @ R
    torch.testing.assert_close(piazzi.SO3(side=side).plus(R, w), expected)


@pytest.mark.parametrize(
    "manifold",
    [piazzi.SO3(), piazzi.SO3(side="left"), piazzi.SE3(), piazzi.SE3(side="left"), piazzi.SE3(retraction="exp")],
    ids=["SO3", "SO3-left", "SE3", "SE3-left", "SE3-exp"],
)
def test_plus_stays_orthogonal_in_float32(manifold):
    # Issue #124: composing by R @ dR alone let rounding errors accumulate like a random walk, to about 1e-5 off
    # orthogonal after 10,000 float32 updates. With the Newton-Schulz step it stays at the level of one update.
    g = torch.Generator().manual_seed(0)
    x = torch.eye(manifold.ambient_shape[0], dtype=torch.float32)
    eye = torch.eye(3, dtype=torch.float32)
    worst = 0.0
    for _ in range(10_000):
        x = manifold.plus(x, 0.1 * torch.randn(manifold.tangent_size(x), generator=g))
        R = x[:3, :3]
        worst = max(worst, (R.T @ R - eye).abs().max().item())
    assert worst < 5 * torch.finfo(torch.float32).eps
    assert torch.linalg.det(x[:3, :3]).item() == pytest.approx(1.0, abs=1e-6)
    if manifold.ambient_shape[0] == 4:
        assert x[3].tolist() == [0.0, 0.0, 0.0, 1.0]


@pytest.mark.parametrize("side", ["right", "left"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_reorthonormalisation_keeps_jacobian_at_zero(side, dtype):
    # The Newton-Schulz step acts on the composed matrix: at delta = 0 its derivative is the identity on the tangent
    # space, so jacfwd through plus still gives R @ hat(e_i) (right) or hat(e_i) @ R (left).
    R = piazzi.so3_exp(torch.tensor([0.3, -1.2, 2.0], dtype=dtype))
    with quiet_jvp_warnings():
        J = torch.func.jacfwd(piazzi.SO3(side=side).plus, argnums=1)(R, torch.zeros(3, dtype=dtype))
    K = piazzi.so3_hat(torch.eye(3, dtype=dtype))
    expected = (R @ K if side == "right" else K @ R).permute(1, 2, 0)
    tol = 10 * torch.finfo(dtype).eps
    torch.testing.assert_close(J, expected, atol=tol, rtol=0)


@pytest.mark.parametrize("manifold", [piazzi.SO3(), piazzi.SE3(side="left")], ids=["SO3", "SE3-left"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_a_step_below_the_resolution_leaves_x_exactly_unchanged(manifold, dtype):
    # The solvers detect a step that does not move x with torch.equal(plus(x, d), x). The Newton-Schulz step changes a
    # rotation by a few ulps, so it must be skipped when the composition left the rotation unchanged.
    x = random_pose(3).to(dtype)
    if manifold.ambient_shape == (3, 3):
        x = x[:3, :3]
    for size in (0.0, 1e-3 * torch.finfo(dtype).eps):
        d = torch.zeros(manifold.tangent_size(x), dtype=dtype)
        d[-3:] = size  # the rotation only: a translation step, however small, may legitimately move a small t
        assert manifold.plus(x, d).equal(x)


def nearly_rotation(seed, size, dtype=D):
    """A rotation times I + E, with E symmetric of entries about ``size``, and the rotation itself."""
    g = torch.Generator().manual_seed(seed)
    R = piazzi.so3_exp(torch.randn(3, generator=g, dtype=D))
    E = torch.randn(3, 3, generator=g, dtype=D)
    return (R @ (torch.eye(3, dtype=D) + size * (E + E.T) / 2)).to(dtype), R.to(dtype)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("size", [1e-5, 1e-2, 0.5])
def test_so3_project_gives_the_polar_factor(dtype, size):
    A, _ = nearly_rotation(0, size, dtype)
    Q = piazzi.SO3().project(A)
    U, _, Vh = torch.linalg.svd(A.double())
    eps = torch.finfo(dtype).eps
    torch.testing.assert_close(Q.double(), U @ Vh, atol=20 * eps, rtol=0)
    assert (Q.T @ Q - torch.eye(3, dtype=dtype)).abs().max().item() <= 8 * eps
    assert Q.shape == A.shape and Q.dtype == dtype


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_project_leaves_a_rotation_unchanged(dtype):
    R = piazzi.so3_exp(torch.tensor([0.3, -1.2, 2.0], dtype=dtype))
    assert piazzi.SO3().project(R).equal(R)
    T = random_pose(4).to(dtype)
    assert piazzi.SE3().project(T).equal(T)
    assert piazzi.SE3().project(T.reshape(-1)).equal(T.reshape(-1))
    M = piazzi.Product(piazzi.SE3(), piazzi.Euclidean(2))
    x = M.join(T, torch.tensor([1e-30, -7.0], dtype=dtype))
    assert M.project(x).equal(x)


def test_project_batches_and_fixes_the_last_row():
    A = torch.stack([nearly_rotation(s, 1e-3)[0] for s in range(4)])
    Q = piazzi.SO3().project(A)
    for a, q in zip(A, Q, strict=True):
        assert q.equal(piazzi.SO3().project(a))
    T = torch.eye(4, dtype=D)
    T[:3, :3], T[:3, 3], T[3] = A[0], torch.tensor([1.0, 2.0, 3.0], dtype=D), torch.tensor([1e-9, 0, 0, 1], dtype=D)
    P = piazzi.SE3().project(T)
    assert P[:3, :3].equal(Q[0]) and P[:3, 3].equal(T[:3, 3]) and P[3].tolist() == [0.0, 0.0, 0.0, 1.0]


def test_project_rejects_a_reflection():
    with pytest.raises(ValueError, match="determinant"):
        piazzi.SO3().project(-torch.eye(3, dtype=D))
    with pytest.raises(ValueError, match="not finite"):
        piazzi.SO3().project(torch.full((3, 3), math.nan, dtype=D))


@pytest.mark.parametrize("method", ["lm", "gn", "dogleg", "lbfgs"])  # hzcg stalls here even from a rotation
def test_a_slightly_non_orthogonal_x0_is_projected(method):
    # Review of #126: a float32 rotation refined in float64 is orthogonal only to about 1e-7. Here it fits the data
    # exactly (they come from A = R (I + E)), so without projecting x0 every solver reported converged=True at x0,
    # "gradient is zero", although x0 is not a rotation; and a trial plus(x0, t d) jumps onto SO(3) by an amount that
    # does not shrink with t. The solvers now start from the nearest rotation and reach the constrained optimum.
    A, _ = nearly_rotation(5, 1e-7)
    P = torch.randn(30, 3, dtype=D, generator=torch.Generator().manual_seed(6))
    Q = P @ A.T

    def residual(R):
        return (P @ R.T - Q).reshape(-1)

    M = piazzi.SO3()
    if method in ("lm", "gn", "dogleg"):
        res = piazzi.least_squares(residual, A, method=method, manifold=M)
    else:
        # The retraction rounds each trial, so the loss has a noise of about 1e-22 here, above the bound of
        # 8 * eps * loss, and x0 is so close to the minimiser that the loss (5e-13) hardly falls: the gradient cannot
        # be small relative to it, as your xtol would need to report convergence (#221), so ask for a small gradient.
        extra = {"options": {"gtol": 1e-9}} if method == "lbfgs" else {}
        res = piazzi.minimize(lambda R: 0.5 * residual(R).square().sum(), A, method=method, manifold=M, **extra)
    assert res.converged, res.message
    assert (res.x.T @ res.x - torch.eye(3, dtype=D)).abs().max().item() < 1e-14
    U, _, Vh = torch.linalg.svd(Q.T @ P)  # Procrustes: the optimal rotation is the polar factor of Q^T P
    torch.testing.assert_close(res.x, U @ Vh, atol=1e-10, rtol=0)


def test_reorthonormalisation_in_vmap():
    # ResidualBlocks calls plus inside vmap(jacfwd); the step must batch.
    Rs = piazzi.so3_exp(torch.randn(5, 3, dtype=D, generator=torch.Generator().manual_seed(2)))
    zero = torch.zeros(5, 3, dtype=D)
    with quiet_jvp_warnings():
        J = torch.vmap(torch.func.jacfwd(piazzi.SO3().plus, argnums=1))(Rs, zero)
    K = piazzi.so3_hat(torch.eye(3, dtype=D))
    torch.testing.assert_close(J, (Rs[:, None] @ K).permute(0, 2, 3, 1))


def test_invalid_options():
    with pytest.raises(ValueError, match="side"):
        piazzi.SE3(side="middle")
    with pytest.raises(ValueError, match="retraction"):
        piazzi.SE3(retraction="cayley")
    with pytest.raises(ValueError, match="side"):
        piazzi.SO3(side="up")
    with pytest.raises(ValueError, match="no fixed size"):
        piazzi.Product(piazzi.SE3(), piazzi.Euclidean())


def test_product_split_join_plus():
    M = piazzi.Product(piazzi.SE3(), piazzi.Euclidean((2, 2)), piazzi.SO3())
    T, A, R = random_pose(2), torch.arange(4.0, dtype=D).reshape(2, 2), piazzi.so3_exp(torch.ones(3, dtype=D))
    x = M.join(T, A, R)
    assert x.shape == (16 + 4 + 9,) and M.tangent_size(x) == 6 + 4 + 3
    for got, want in zip(M.split(x), (T, A, R), strict=True):
        torch.testing.assert_close(got, want)
    delta = torch.linspace(-1, 1, 13, dtype=D)
    T2, A2, R2 = M.split(M.plus(x, delta))
    torch.testing.assert_close(T2, piazzi.SE3().plus(T, delta[:6]))
    torch.testing.assert_close(A2, A + delta[6:10].reshape(2, 2))
    torch.testing.assert_close(R2, piazzi.SO3().plus(R, delta[10:]))
    with pytest.raises(ValueError, match="expected 3 blocks"):
        M.join(T, A)
    with pytest.raises(ValueError, match="elements"):
        M.join(T, A, torch.zeros(4, dtype=D))


# --- Solvers on SE(3): rigid point-set registration -----------------------------------


@pytest.fixture
def registration():
    """Points far from the origin, rotated by ~92 degrees: a hard case without a pivot."""
    g = torch.Generator().manual_seed(0)
    P = 5 * torch.randn(30, 3, generator=g, dtype=D) + torch.tensor([100.0, 80.0, -60.0], dtype=D)
    T_true = piazzi.se3_exp(torch.tensor([3.0, -2.0, 5.0, 0.9, -1.2, 0.6], dtype=D))
    Q = P @ T_true[:3, :3].T + T_true[:3, 3]

    def residuals(T):
        return (P @ T[:3, :3].T + T[:3, 3] - Q).reshape(-1)

    return residuals, T_true, P.mean(0)


def assert_rigid(T, atol=1e-12):
    R = T[:3, :3]
    torch.testing.assert_close(R @ R.T, torch.eye(3, dtype=T.dtype), atol=atol, rtol=0)
    assert abs(torch.linalg.det(R).item() - 1) < atol
    torch.testing.assert_close(T[3], torch.tensor([0.0, 0, 0, 1], dtype=T.dtype))


@pytest.mark.parametrize("method", ["lm", "gn"])
@pytest.mark.parametrize("retraction", ["decoupled", "exp"])
@pytest.mark.parametrize("side", ["right", "left"])
def test_least_squares_se3_registration(registration, method, retraction, side):
    residuals, T_true, _ = registration
    M = piazzi.SE3(side=side, retraction=retraction)
    x0 = torch.eye(4, dtype=D)
    res = piazzi.least_squares(residuals, x0, manifold=M, method=method, max_step=1e3, step_tol=1e-10)
    assert res.converged, res.message
    assert res.x.shape == (4, 4)
    torch.testing.assert_close(res.x, T_true, atol=1e-8, rtol=0)
    assert_rigid(res.x)


@pytest.mark.parametrize("retraction", ["decoupled", "exp"])
def test_pivot_speeds_up_registration(registration, retraction):
    # Without a pivot, a rotation about the far-away origin plus a compensating translation
    # barely moves the points: H has eigenvalues ~0.1 next to ~6e5, and Gauss-Newton crawls.
    residuals, T_true, centre = registration
    results = {
        name: piazzi.least_squares(
            residuals,
            torch.eye(4, dtype=D),
            manifold=piazzi.SE3(retraction=retraction, pivot=pivot),
            method="gn",
            max_step=1e3,
            max_iter=10,
        )
        for name, pivot in (("origin", None), ("centre", centre))
    }
    assert results["centre"].converged, results["centre"].message
    torch.testing.assert_close(results["centre"].x, T_true, atol=1e-8, rtol=0)
    assert not results["origin"].converged


def test_least_squares_se3_float32(registration):
    residuals, T_true, centre = registration
    M = piazzi.SE3(pivot=centre.float())
    res = piazzi.least_squares(lambda T: residuals(T.double()).float(), torch.eye(4), manifold=M, max_step=1e3)
    assert res.x.dtype == torch.float32
    torch.testing.assert_close(res.x.double(), T_true, atol=1e-3, rtol=0)
    assert_rigid(res.x.double(), atol=1e-5)


def test_least_squares_se3_robust(registration):
    residuals, T_true, centre = registration

    def corrupted(T):
        r = residuals(T).clone()
        return r + torch.where(torch.arange(r.numel()) % 15 == 0, 50.0, 0.0).to(r)

    errors = {}
    for loss in ("linear", "cauchy"):
        M = piazzi.SE3(pivot=centre)
        res = piazzi.least_squares(corrupted, torch.eye(4, dtype=D), manifold=M, loss=loss, max_step=1e3)
        assert_rigid(res.x)
        errors[loss] = (res.x - T_true).abs().max().item()
    # The outliers still pull a little on the Cauchy fit (weight ~1/z), hence the loose bound.
    assert errors["cauchy"] < 0.05 and errors["linear"] > 1.0


@pytest.mark.parametrize("line_search", ["armijo", "strong_wolfe", "hager_zhang"])
@pytest.mark.parametrize("retraction", ["decoupled", "exp"])
def test_lbfgs_and_minimize_se3(registration, retraction, line_search):
    residuals, T_true, centre = registration
    M = piazzi.SE3(retraction=retraction, pivot=centre)

    def cost(T):
        return 0.5 * (residuals(T) ** 2).sum()

    opts = {"max_iter": 500, "max_step": 1e3, "step_tol": 1e-10, "line_search": line_search}
    for res in (
        piazzi.lbfgs(cost, torch.eye(4, dtype=D), manifold=M, **opts),
        piazzi.minimize(cost, torch.eye(4, dtype=D), manifold=M, options=opts),
    ):
        assert res.converged, res.message
        torch.testing.assert_close(res.x, T_true, atol=1e-6, rtol=0)
        assert_rigid(res.x)


def test_product_similarity_registration(registration):
    """Pose and scale together: ``Product(SE3, Euclidean(1))``, scaling about the centre."""
    _, T_true, centre = registration
    g = torch.Generator().manual_seed(5)
    P = 5 * torch.randn(30, 3, generator=g, dtype=D) + centre
    s_true = 1.5
    Q = (centre + s_true * (P - centre)) @ T_true[:3, :3].T + T_true[:3, 3]
    M = piazzi.Product(piazzi.SE3(pivot=centre), piazzi.Euclidean(1))

    def fun(x):
        T, s = M.split(x)
        return ((centre + s * (P - centre)) @ T[:3, :3].T + T[:3, 3] - Q).reshape(-1)

    x0 = M.join(torch.eye(4, dtype=D), torch.ones(1, dtype=D))
    res = piazzi.least_squares(fun, x0, manifold=M, max_step=1e3, step_tol=1e-10)
    T, s = M.split(res.x)
    assert res.converged, res.message
    torch.testing.assert_close(s, torch.tensor([s_true], dtype=D), atol=1e-8, rtol=0)
    torch.testing.assert_close(T, T_true, atol=1e-8, rtol=0)
    assert_rigid(T)


def test_so3_rotation_fit():
    g = torch.Generator().manual_seed(3)
    V = torch.randn(20, 3, generator=g, dtype=D)
    R_true = piazzi.so3_exp(torch.tensor([0.0, 0.0, math.pi * 0.9], dtype=D))
    x0 = torch.eye(3, dtype=D)
    res = piazzi.least_squares(lambda R: (V @ R.T - V @ R_true.T).reshape(-1), x0, manifold=piazzi.SO3())
    assert res.converged, res.message
    torch.testing.assert_close(res.x, R_true, atol=1e-8, rtol=0)


def test_residual_model_tangent_shapes(registration):
    residuals, *_ = registration
    m = piazzi.residual_model(residuals, manifold=piazzi.SE3())(random_pose(4))
    g, H = m.g, m.H
    assert g.shape == (6,) and H.shape == (6, 6)
    assert torch.linalg.matrix_rank(H).item() == 6


def test_euclidean_manifold_matches_default():
    t = torch.linspace(0, 4, 40, dtype=D)
    y = 2.5 * torch.exp(-1.3 * t)
    x0 = torch.tensor([1.0, 0.5], dtype=D)

    def fun(th):
        return th[0] * torch.exp(-th[1] * t) - y

    a = piazzi.least_squares(fun, x0)
    b = piazzi.least_squares(fun, x0, manifold=piazzi.Euclidean())
    torch.testing.assert_close(a.x, b.x)
    assert a.n_iter == b.n_iter


def test_subset_plus_scales_linearly():
    """plus must not build a size x size matrix: this block would need 320 GB as one."""
    n = 200_000
    M = piazzi.Subset(n, [0, 5])
    x = torch.arange(n, dtype=D)
    out = M.plus(x, torch.ones(n - 2, dtype=D))
    assert out[0] == 0 and out[5] == 5 and out[1] == 2 and out[-1] == n
    torch.testing.assert_close(M.minus(out, x), torch.ones(n - 2, dtype=D))


def test_minimize_registered_method_without_manifold():
    calls = []

    def plain(fun, x0, *, has_aux, callback):
        calls.append(x0)
        return piazzi.lbfgs(fun, x0, has_aux=has_aux, callback=callback)

    piazzi.MINIMIZE_METHODS["plain_test"] = plain
    try:
        res = piazzi.minimize(lambda x: ((x - 1) ** 2).sum(), torch.zeros(2, dtype=D), method="plain_test")
        assert calls and res.converged
    finally:
        del piazzi.MINIMIZE_METHODS["plain_test"]


FIXED = piazzi.Subset(3, [0, 1, 2])  # a manifold with no degrees of freedom


@pytest.mark.parametrize("method", ["lm", "gn"])
@pytest.mark.parametrize("damping", ["identity", "marquardt"])
def test_least_squares_with_no_free_parameters(method, damping):
    x0 = torch.tensor([1.0, 2.0, 3.0], dtype=D)
    res = piazzi.least_squares(lambda x: x - 0.5, x0, manifold=FIXED, method=method, damping=damping)
    assert res.converged and res.message == "no free parameters"
    torch.testing.assert_close(res.x, x0)
    m = piazzi.residual_model(lambda x: x - 0.5, manifold=FIXED)(x0)
    loss, g, H = m.loss, m.g, m.H
    assert g.shape == (0,) and H.shape == (0, 0) and loss.item() == pytest.approx(0.5 * (0.25 + 2.25 + 6.25))


def test_lbfgs_and_minimize_with_no_free_parameters():
    x0 = torch.tensor([1.0, 2.0, 3.0], dtype=D)
    for res in (
        piazzi.lbfgs(lambda x: (x**2).sum(), x0, manifold=FIXED),
        piazzi.minimize(lambda x: (x**2).sum(), x0, manifold=FIXED),
    ):
        assert res.converged and res.message == "no free parameters"
        torch.testing.assert_close(res.x, x0)


@pytest.mark.parametrize("mode", ["fwd", "rev"])
@pytest.mark.parametrize("axis", range(3))
def test_log_derivatives_finite_at_exact_half_turn(mode, axis):
    jac = torch.func.jacfwd if mode == "fwd" else torch.func.jacrev
    signs = -torch.ones(3, dtype=D)
    signs[axis] = 1.0
    R = torch.diag(signs)  # rotation by exactly pi about axis `axis`
    T = torch.eye(4, dtype=D)
    T[:3, :3] = R
    T[:3, 3] = torch.tensor([1.0, -2.0, 0.5], dtype=D)
    with quiet_jvp_warnings():
        assert jac(piazzi.so3_log)(R).isfinite().all()
        assert jac(piazzi.se3_log)(T).isfinite().all()
    assert piazzi.so3_log(R).norm().item() == pytest.approx(math.pi)


def test_entry_scale():
    """The size each entry of a point is computed at, for the solvers' resolution test."""
    T = piazzi.se3_exp(torch.tensor([3.0, -4.0, 0.0, 0.1, 0.2, 0.3], dtype=D))
    scale = piazzi.SE3().entry_scale(T)
    assert torch.equal(scale[:3, :3], torch.ones(3, 3, dtype=D)) and torch.equal(scale[3], torch.ones(4, dtype=D))
    torch.testing.assert_close(scale[:3, 3], torch.full((3,), T[:3, 3].norm().item(), dtype=D))
    pivot = torch.tensor([100.0, 0.0, 0.0], dtype=D)
    torch.testing.assert_close(piazzi.SE3(pivot=pivot).entry_scale(T)[:3, 3], torch.full((3,), 100.0, dtype=D))
    assert torch.equal(piazzi.SO3().entry_scale(T[:3, :3]), torch.ones(3, 3, dtype=D))
    v = torch.tensor([-2.0, 0.5], dtype=D)
    assert torch.equal(piazzi.Euclidean().entry_scale(v), v.abs())
    M = piazzi.Product(piazzi.SO3(), piazzi.Euclidean(2))
    x = M.join(T[:3, :3], v)
    assert torch.equal(M.entry_scale(x), torch.cat([torch.ones(9, dtype=D), v.abs()]))


BATCHED_MANIFOLDS = {
    "euclidean": lambda: piazzi.Euclidean(3),
    "subset": lambda: piazzi.Subset(4, constant=[1, 3]),
    "so3-right": lambda: piazzi.SO3(),
    "so3-left": lambda: piazzi.SO3(side="left"),
    "se3": lambda: piazzi.SE3(),
    "se3-left-exp-pivot": lambda: piazzi.SE3(side="left", retraction="exp", pivot=[1.0, -2.0, 0.5]),
    "product": lambda: piazzi.Product(piazzi.SE3(pivot=[0.0, 1.0, 0.0]), piazzi.Subset(2, constant=[0]), piazzi.SO3()),
}


def _random_points(M, batch, gen):
    """Points of M for a batch: built point by point with plus from a base point."""
    t = M.tangent_size(torch.zeros(M.ambient_size, dtype=torch.float64))
    base = torch.zeros(M.ambient_size, dtype=torch.float64)
    if isinstance(M, piazzi.Product):
        base = M.join(
            *[
                torch.eye(4)
                if isinstance(f, piazzi.SE3)
                else torch.eye(3)
                if isinstance(f, piazzi.SO3)
                else torch.zeros(f.ambient_size)
                for f in M.manifolds
            ]
        ).double()
    elif isinstance(M, (piazzi.SO3, piazzi.SE3)):
        base = torch.eye(math.isqrt(M.ambient_size), dtype=torch.float64).reshape(-1)
    steps = torch.randn(*batch, t, generator=gen, dtype=torch.float64)
    return torch.stack([M.plus(base, d) for d in steps.reshape(-1, t)]).reshape(*batch, M.ambient_size), t


@pytest.mark.parametrize("name", list(BATCHED_MANIFOLDS))
@pytest.mark.parametrize("batch", [(5,), (2, 3)])
@pytest.mark.parametrize("ambient", [False, True])
def test_batched_operations_match_one_point_at_a_time(name, batch, ambient):
    """plus, minus and entry_scale on a batch, flat or in ambient_shape, give what they give point by point."""
    M = BATCHED_MANIFOLDS[name]()
    gen = torch.Generator().manual_seed(0)
    x, t = _random_points(M, batch, gen)
    y, _ = _random_points(M, batch, gen)
    shape = M.ambient_shape if ambient else (M.ambient_size,)
    x, y = x.reshape(*batch, *shape), y.reshape(*batch, *shape)
    delta = 0.3 * torch.randn(*batch, t, generator=gen, dtype=torch.float64)
    flat_x, flat_y = x.reshape(-1, *shape), y.reshape(-1, *shape)

    moved = M.plus(x, delta)
    assert moved.shape == x.shape
    one = torch.stack([M.plus(a, d) for a, d in zip(flat_x, delta.reshape(-1, t), strict=True)])
    torch.testing.assert_close(moved.reshape(-1, *shape), one, rtol=0, atol=1e-14)

    diff = M.minus(y, x)
    assert diff.shape == (*batch, t)
    one = torch.stack([M.minus(b, a) for a, b in zip(flat_x, flat_y, strict=True)])
    torch.testing.assert_close(diff.reshape(-1, t), one, rtol=0, atol=1e-12)
    torch.testing.assert_close(M.plus(x, diff), y, rtol=0, atol=1e-12)  # minus inverts plus, point by point

    scale = M.entry_scale(x)
    one = torch.stack([M.entry_scale(a) for a in flat_x])
    torch.testing.assert_close(scale.reshape(-1, *shape), one, rtol=0, atol=0)


def test_batched_plus_has_the_derivative_of_one_point():
    """Forward-mode autodiff through a batched plus, as least_squares_batched uses it, gives each point's Jacobian,
    and no point depends on another's tangent vector."""
    M = piazzi.SE3(pivot=[0.5, 0.0, -1.0])
    gen = torch.Generator().manual_seed(1)
    x, t = _random_points(M, (4,), gen)
    zero = torch.zeros(4 * t, dtype=torch.float64)
    with quiet_jvp_warnings():
        J = torch.func.jacfwd(lambda d: M.plus(x, d.reshape(4, t)))(zero).reshape(4, M.ambient_size, 4, t)
        for i in range(4):
            Ji = torch.func.jacfwd(lambda d, i=i: M.plus(x[i], d))(torch.zeros(t, dtype=torch.float64))
            torch.testing.assert_close(J[i, :, i], Ji, rtol=0, atol=1e-14)
            others = [k for k in range(4) if k != i]
            assert J[i][:, others].abs().max().item() == 0


def test_euclidean_without_a_shape_moves_a_batch_but_measures_one_point():
    M = piazzi.Euclidean()
    x = torch.zeros(3, 2)
    torch.testing.assert_close(M.plus(x, torch.ones(3, 2)), torch.ones(3, 2))
    assert M.minus(torch.ones(3, 2), x).shape == (6,)  # one point: a batched minus needs Euclidean(shape)
    assert piazzi.Euclidean(2).minus(torch.ones(3, 2), x).shape == (3, 2)


def test_euclidean_with_a_shape_refuses_a_point_of_another_size():
    with pytest.raises(ValueError, match=r"points of 3 entries, got one of 2"):
        piazzi.least_squares(lambda x: x - 1, torch.zeros(2), manifold=piazzi.Euclidean(3))
