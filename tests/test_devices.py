"""The solvers on every available device, in float32 and float64 (issue #7).

Each test runs on the CPU and, when present, on CUDA and Apple MPS; unavailable devices are
skipped, and so is float64 on MPS, which has no float64. CI runs only the CPU cases; run
``uv run pytest tests/test_devices.py`` on a Mac or a CUDA machine to cover the others.

Most least-squares tests cover both placements of the normal equations: the default (float64
on the CPU, whatever the device of the objective) and ``solve_device`` / ``solve_dtype`` set
to the objective's own device and dtype.
"""

import pytest
import torch
from problems import rosen

import piazzi
from piazzi._tensors import host_scalars, stacked_scalars

CSR_BETA = pytest.mark.filterwarnings("ignore:Sparse CSR tensor support is in beta:UserWarning")
AVAILABLE = {"cpu": True, "cuda": torch.cuda.is_available(), "mps": torch.backends.mps.is_available()}


def _cases():
    for device, available in AVAILABLE.items():
        for dtype in (torch.float32, torch.float64):
            marks = []
            if not available:
                marks.append(pytest.mark.skip(reason=f"{device} is not available"))
            elif device == "mps" and dtype == torch.float64:
                marks.append(pytest.mark.skip(reason="MPS has no float64"))
            yield pytest.param(device, dtype, id=f"{device}-{str(dtype).removeprefix('torch.')}", marks=marks)


CASES = list(_cases())
device_dtype = pytest.mark.parametrize(("device", "dtype"), CASES)
placement = pytest.mark.parametrize("placement", ["cpu64", "device"])


def atol(dtype):
    return 1e-3 if dtype == torch.float32 else 1e-7


def solve_options(placement, device, dtype):
    """The default float64 CPU solve, or a solve on the objective's own device and dtype."""
    return {} if placement == "cpu64" else {"solve_device": device, "solve_dtype": dtype}


def tensor(values, device, dtype):
    # Build on the CPU in float64 and narrow there: MPS cannot hold float64 even briefly.
    return torch.tensor(values, dtype=torch.float64).to(dtype).to(device)


def assert_result(res, device, dtype, expected):
    assert res.x.device.type == device and res.x.dtype == dtype
    assert res.fun.device.type == device
    torch.testing.assert_close(res.x.cpu(), expected.to(dtype), atol=atol(dtype), rtol=0)


def exp_problem(device, dtype):
    t = torch.linspace(0, 4, 40, dtype=dtype, device=device)
    y = 2.5 * torch.exp(-1.3 * t)
    return (lambda th: th[0] * torch.exp(-th[1] * t) - y), tensor([1.0, 0.5], device, dtype)


EXP_SOLUTION = torch.tensor([2.5, 1.3], dtype=torch.float64)


@device_dtype
@pytest.mark.parametrize("line_search", ["hager_zhang", "strong_wolfe"])
def test_hzcg(device, dtype, line_search):
    result = piazzi.hzcg(
        rosen,
        tensor([-1.2, 1.0], device, dtype),
        line_search=line_search,
        max_iter=500,
        # The Hessian's entries are about 1e3 here: in float32, x next to (1, 1) resolves the gradient to about 1e-4.
        gtol=1e-4 if dtype == torch.float32 else 1e-9,
    )
    assert result.converged, result.message
    assert_result(result, device, dtype, torch.ones(2))


@device_dtype
@pytest.mark.parametrize("method", [piazzi.lbfgs, piazzi.bfgs])
def test_small_loss_scale(device, dtype, method):
    """#133: the first steepest-descent step rounded away at a small loss scale."""
    scale = 1e-9 if dtype == torch.float32 else 1e-18
    residual, x0 = exp_problem(device, dtype)
    result = method(lambda x: 0.5 * scale * residual(x).square().sum(), x0)
    assert result.converged, result.message
    assert_result(result, device, dtype, EXP_SOLUTION)


@device_dtype
@pytest.mark.parametrize("line_search", ["armijo", "strong_wolfe", "hager_zhang"])
@pytest.mark.parametrize("scaled", [False, True])
def test_lbfgs_with_bounds(device, dtype, line_search, scaled):
    """L-BFGS-B: the direction is computed on the CPU in float64 and moved back; the solution is on a bound. With
    x_scale, the scale on the device of x is moved to the CPU too."""
    target = tensor([5.0, -0.5, 0.3], device, dtype)
    bounds = (tensor([0.0, -1.0, -1.0], device, dtype), tensor([1.0, 1.0, 1.0], device, dtype))
    x0 = tensor([0.5, 0.5, 0.5], device, dtype)
    x_scale = tensor([0.3, 7.0, 1.0], device, dtype) if scaled else None
    with torch.device(device):
        res = piazzi.lbfgs(
            lambda x: ((x - target) ** 2).sum(), x0, bounds=bounds, line_search=line_search, x_scale=x_scale
        )
    assert res.converged, res.message
    assert res.x[0].item() == 1.0
    assert res.x.device.type == target.device.type and res.x.dtype == dtype
    # The loss at the solution is 16, from the coordinate on its bound: in float32, its rounding noise (8 eps 16)
    # hides an error of the free coordinates below sqrt(that), 4e-3. The scale makes this quadratic ill-conditioned,
    # and the scaled run stops at that floor (7e-4 here) where the unscaled one happens to land closer.
    tol = 3e-3 if scaled and dtype == torch.float32 else 1e-5
    assert torch.allclose(res.x.cpu().double(), torch.tensor([1.0, -0.5, 0.3], dtype=torch.float64), atol=tol)


@device_dtype
@placement
@pytest.mark.parametrize("tr_solver", ["exact", "subspace"])
def test_trf_with_bounds(device, dtype, placement, tr_solver):
    """The second parameter is capped below its optimum, so a bound is active; the first compensates."""
    fun, x0 = exp_problem(device, dtype)
    bounds = (tensor([0.0, 0.0], device, dtype), tensor([5.0, 1.0], device, dtype))
    res = piazzi.least_squares(
        fun, x0, method="trf", bounds=bounds, tr_solver=tr_solver, **solve_options(placement, device, dtype)
    )
    assert res.converged, res.message
    assert res.x.device.type == x0.device.type and res.x.dtype == dtype
    assert 0 < res.x[1].item() < 1.0 and res.x[1].item() > 0.99  # next to its bound, strictly inside


@device_dtype
@placement
@pytest.mark.parametrize("method", ["lm", "dogleg"])
@pytest.mark.parametrize(
    ("kwargs", "message"), [({"xtol": 1e-3}, "step below step_tol"), ({"gtol": 1e6}, "gradient below gtol")]
)
def test_tolerances(device, dtype, placement, method, kwargs, message):
    fun, x0 = exp_problem(device, dtype)
    res = piazzi.least_squares(fun, x0, method=method, **kwargs, **solve_options(placement, device, dtype))
    assert res.converged and res.message == message, res.message
    assert res.x.device.type == x0.device.type and res.x.dtype == dtype


@device_dtype
@placement
@pytest.mark.parametrize(
    "solver", [{"method": "dogleg", "region": "box"}, {"method": "dogleg"}, {"method": "lm"}, {"method": "gn"}]
)
@pytest.mark.parametrize("x_scale", [None, "vector", "jac"])
def test_projected_bounds_stay_exact(device, dtype, placement, solver, x_scale):
    """With x_scale too: a scale on the device of x, which the solve side reads without a float64 tensor on MPS."""
    x0 = tensor([0.0, 0.0], device, dtype)
    target = tensor([2.0, 1.0], device, dtype)
    scale = tensor([0.3, 7.0], device, dtype) if x_scale == "vector" else x_scale
    result = piazzi.least_squares(
        lambda x: x - target,
        x0,
        bounds=(-2.0, 1.0),
        x_scale=scale,
        **solver,
        **solve_options(placement, device, dtype),
    )
    assert result.converged, result.message
    assert result.x[0].item() == 1.0
    assert_result(result, device, dtype, torch.ones(2))


@device_dtype
@placement
@pytest.mark.parametrize("batched", [False, True])
def test_gauss_newton_cap_with_a_scale_on_a_manifold(device, dtype, placement, batched):
    """Gauss-Newton's default step cap reads a scale on the device of x on the solve side: no float64 tensor on MPS."""
    points = tensor([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 1.0, 1.0]], device, dtype)
    truth = piazzi.se3_exp(tensor([0.3, -0.2, 0.1, 0.2, 0.1, -0.3], device, dtype))
    target = points @ truth[:3, :3].mT + truth[:3, 3]
    x0 = torch.eye(4, device=device, dtype=dtype)
    options = {
        "method": "gn",
        "manifold": piazzi.SE3(),
        "x_scale": tensor([2.0, 2.0, 2.0, 0.5, 0.5, 0.5], device, dtype),
        **solve_options(placement, device, dtype),
    }

    def residuals(T):  # of one pose, or of a batch of them
        return (points @ T[..., :3, :3].mT + T[..., None, :3, 3] - target).flatten(-2)

    if batched:
        result = piazzi.least_squares_batched(residuals, x0.expand(2, 4, 4).clone(), **options)
    else:
        result = piazzi.least_squares(residuals, x0, **options)
    assert result.converged.all() if batched else result.converged, result.message
    assert result.x.device.type == x0.device.type and result.x.dtype == dtype
    torch.testing.assert_close(result.x, truth.expand_as(result.x), atol=1e-5, rtol=0)


@device_dtype
@placement
@pytest.mark.parametrize("damping", ["identity", "marquardt"])
def test_dogleg_subspace(device, dtype, placement, damping):
    """A small initial radius keeps the Gauss-Newton step outside it, so the 2-D boundary problem runs."""
    fun, x0 = exp_problem(device, dtype)
    res = piazzi.least_squares(
        fun,
        x0,
        method="dogleg",
        dogleg_type="subspace",
        damping=damping,
        initial_radius=0.05,
        **solve_options(placement, device, dtype),
    )
    assert res.converged, res.message
    assert_result(res, device, dtype, EXP_SOLUTION)


@device_dtype
@placement
@pytest.mark.parametrize("method", ["gn", "lm", "dogleg"])
@pytest.mark.parametrize("damping", ["identity", "marquardt"])
def test_least_squares(device, dtype, placement, method, damping):
    fun, x0 = exp_problem(device, dtype)
    res = piazzi.least_squares(fun, x0, method=method, damping=damping, **solve_options(placement, device, dtype))
    assert res.converged, res.message
    assert_result(res, device, dtype, EXP_SOLUTION)


@device_dtype
@placement
@pytest.mark.parametrize("method", ["lm", "gn"])
def test_least_squares_with_qr(device, dtype, placement, method):
    """The Jacobian is moved to the solve device and dtype (a float64 QR on the CPU for an MPS objective)."""
    fun, x0 = exp_problem(device, dtype)
    res = piazzi.least_squares(fun, x0, method=method, linear_solver="qr", **solve_options(placement, device, dtype))
    assert res.converged, res.message
    assert_result(res, device, dtype, EXP_SOLUTION)


@device_dtype
@placement
@pytest.mark.parametrize("loss", ["huber", "soft_l1", "cauchy", "arctan"])
def test_robust_least_squares(device, dtype, placement, loss):
    """Every 10th point is off by 1; each device must find the minimiser the CPU finds in float64.

    The minimisers differ between losses (arctan even lands in another local minimum), so the
    reference is the same fit in float64 on the CPU rather than the clean solution.
    """

    def problem(device, dtype):
        fun, x0 = exp_problem(device, dtype)
        outliers = (torch.arange(40, device=device) % 10 == 0).to(dtype)
        return (lambda th: fun(th) + outliers), x0

    ref = piazzi.least_squares(*problem("cpu", torch.float64), loss=loss, f_scale=0.1, step_tol=1e-12)
    fun, x0 = problem(device, dtype)
    options = solve_options(placement, device, dtype)
    res = piazzi.least_squares(fun, x0, loss=loss, f_scale=0.1, step_tol=1e-10, **options)
    assert ref.converged and res.converged, res.message
    assert_result(res, device, dtype, ref.x)


@device_dtype
@placement
@pytest.mark.parametrize(
    ("layout", "solver"),
    [("coo", None), ("coo", "dense"), pytest.param("csr", None, marks=CSR_BETA)],
    ids=["coo-cg", "coo-dense", "csr-cg"],
)
def test_sparse_normal_equations(device, dtype, placement, layout, solver):
    if layout == "csr" and device == "mps":
        pytest.skip("PyTorch cannot build CSR tensors on MPS")
    pytest.importorskip("torchsparsegradutils")
    fun, x0 = exp_problem(device, dtype)
    dense_system = piazzi.residual_model(fun)

    def sparse_system(x):
        m = dense_system(x)
        return m.loss, m.g, m.H.to_sparse_coo() if layout == "coo" else m.H.to_sparse_csr()

    linear_solver = piazzi.dense_solver if solver == "dense" else None
    options = solve_options(placement, device, dtype)
    res = piazzi.gauss_newton(sparse_system, x0, linear_solver=linear_solver, **options)
    assert res.converged, res.message
    assert_result(res, device, dtype, EXP_SOLUTION)


@device_dtype
def test_residual_blocks(device, dtype):
    """The batched Jacobians, the scatter into g and H and the sparse pattern, on every device (SE3 cameras, points)."""
    from test_residual_blocks import ba_problem, blocks_of, reference

    x, cam_idx, pt_idx, uv = ba_problem(torch.float64)
    expected = reference(x, cam_idx, pt_idx, uv)
    blocks = blocks_of(cam_idx, pt_idx, uv)
    model = blocks.system(x.to(dtype).to(device))
    assert model.g.device.type == device and model.H.device.type == device and model.g.dtype == dtype
    assert model.H.layout == torch.sparse_coo
    tol = 5e-3 if dtype == torch.float32 else 1e-8
    torch.testing.assert_close(model.g.cpu().double(), expected.g, rtol=tol, atol=tol)
    torch.testing.assert_close(model.H.to_dense().cpu().double(), expected.H, rtol=tol, atol=tol)
    torch.testing.assert_close(blocks.value(x.to(dtype).to(device)).cpu().double(), expected.loss, rtol=tol, atol=0)
    # The batched manifold moves the blocks on the device too.
    y = blocks.manifold.plus(x.to(dtype).to(device), torch.zeros(blocks.tangent_size, dtype=dtype, device=device))
    torch.testing.assert_close(y.cpu().double(), x, rtol=tol, atol=tol)


@device_dtype
@placement
def test_schur_solver(device, dtype, placement):
    """The Schur complement of an arrow-shaped system: index_put, batched inverses, sparse @ dense, on every device."""
    n_cam, cam_dof, n_pt, pt_dof = 3, 4, 8, 3
    n_r, n = n_cam * cam_dof, n_cam * cam_dof + n_pt * pt_dof
    gen = torch.Generator().manual_seed(0)
    J = torch.zeros(48, n, dtype=torch.float64)  # 16 observations of 3 residuals: camera c sees point p
    row = 0
    for p in range(n_pt):
        for c in range(n_cam):
            if (p + c) % 3 == 2:
                continue
            J[row : row + 3, c * cam_dof : (c + 1) * cam_dof] = torch.randn(
                3, cam_dof, generator=gen, dtype=torch.float64
            )
            J[row : row + 3, n_r + p * pt_dof : n_r + (p + 1) * pt_dof] = torch.randn(
                3, pt_dof, generator=gen, dtype=torch.float64
            )
            row += 3
    b = torch.randn(48, generator=gen, dtype=torch.float64)
    exact = torch.linalg.lstsq(J, b[:, None]).solution[:, 0]
    J, b = J.to(dtype).to(device), b.to(dtype).to(device)
    H = (J.T @ J).to_sparse_coo()

    def system(x):
        r = J @ x - b
        return 0.5 * r @ r, J.T @ r, H

    solver = piazzi.schur_solver(n_eliminate=n - n_r, block_size=pt_dof)
    res = piazzi.gauss_newton(
        system,
        torch.zeros(n, dtype=dtype, device=device),
        linear_solver=solver,
        max_step=1e3,
        step_tol=1e-6,
        **solve_options(placement, device, dtype),
    )
    assert res.converged, res.message
    assert res.x.device.type == device and res.x.dtype == dtype
    torch.testing.assert_close(res.x.cpu().double(), exact, atol=10 * atol(dtype), rtol=0)


@device_dtype
@placement
def test_matrix_free_models(device, dtype, placement):
    """H and J as products: the products run on the objective's device and dtype, the solve wherever it is placed."""
    pytest.importorskip("torchsparsegradutils")
    gen = torch.Generator().manual_seed(0)
    J = torch.randn(30, 6, generator=gen, dtype=torch.float64)
    b = torch.randn(30, generator=gen, dtype=torch.float64)
    exact = torch.linalg.lstsq(J, b[:, None]).solution[:, 0]
    J, b = J.to(dtype).to(device), b.to(dtype).to(device)
    seen = set()

    def operator_system(x):
        r = J @ x - b

        def matvec(v):
            seen.add((v.device.type, v.dtype))
            return J.T @ (J @ v)

        return piazzi.LocalQuadraticModel.from_operator(0.5 * r @ r, J.T @ r, matvec, diag=(J * J).sum(0))

    def jacobian_system(x):
        r = J @ x - b
        return piazzi.LocalQuadraticModel.from_jacobian(
            0.5 * r @ r, r, (lambda v: J @ v, lambda u: J.T @ u, tuple(J.shape))
        )

    for system, solver in ((operator_system, piazzi.cg_solver(tol=1e-8)), (jacobian_system, piazzi.lsmr_solver())):
        res = piazzi.gauss_newton(
            system,
            torch.zeros(6, dtype=dtype, device=device),
            linear_solver=solver,
            step_tol=1e-6,
            **solve_options(placement, device, dtype),
        )
        assert res.converged, res.message
        assert res.x.device.type == device and res.x.dtype == dtype
        torch.testing.assert_close(res.x.cpu().double(), exact, atol=10 * atol(dtype), rtol=0)
    assert seen == {(device, dtype)}  # the user's products only ever saw their own device and dtype


@pytest.mark.parametrize("line_search", ["armijo", "strong_wolfe", "hager_zhang"])
@device_dtype
def test_lbfgs(device, dtype, line_search):
    seen = []
    res = piazzi.minimize(
        rosen,
        tensor([-1.2, 1.0], device, dtype),
        callback=seen.append,
        options={"max_iter": 200, "line_search": line_search},
    )
    assert res.converged, res.message
    assert_result(res, device, dtype, torch.ones(2, dtype=torch.float64))
    assert all(info.x.device.type == device and info.fun.device.type == device for info in seen)


@pytest.mark.parametrize(("solver", "x0"), [("lbfgs", [-120.0, 100.0]), ("bfgs", [-12.0, 10.0])])
@device_dtype
def test_the_stall_rule_on_every_device(device, dtype, solver, x0):
    # From these starts the runs end on the built-in stall rule (a tiny step where the relative gradient is small),
    # whose check once compared a loss on MPS with float64 numbers from the start, which raised there.
    res = getattr(piazzi, solver)(rosen, tensor(x0, device, dtype), max_iter=3000)
    assert res.converged, res.message
    assert_result(res, device, dtype, torch.ones(2, dtype=torch.float64))


@pytest.mark.parametrize("solver", ["lbfgs", "hzcg"])
@pytest.mark.parametrize("line_search", ["strong_wolfe", "hager_zhang"])
@device_dtype
def test_a_loss_of_shape_one(device, dtype, solver, line_search):
    # A loss of shape (1,) works with autograd and .item(); the line searches read it with the slope, 0-d.
    res = getattr(piazzi, solver)(
        lambda x: ((x - 1.0) ** 2).sum().reshape(1), tensor([0.0, 0.0, 0.0], device, dtype), line_search=line_search
    )
    assert res.converged, res.message
    assert_result(res, device, dtype, torch.ones(3, dtype=torch.float64))


def test_host_scalars_stacked_read_takes_any_single_value_shape():
    # The read of an accelerator, which CI (CPU only) would not otherwise run.
    values = (torch.tensor([1.5]), torch.tensor(2.5), torch.tensor([[3.5]], dtype=torch.float64))
    assert stacked_scalars(values) == host_scalars(*values) == [1.5, 2.5, 3.5]


@pytest.mark.parametrize("line_search", ["armijo", "strong_wolfe", "hager_zhang"])
@device_dtype
def test_bfgs(device, dtype, line_search):
    seen = []
    res = piazzi.minimize(
        rosen,
        tensor([-1.2, 1.0], device, dtype),
        "bfgs",
        callback=seen.append,
        options={"max_iter": 200, "line_search": line_search},
    )
    assert res.converged, res.message
    assert_result(res, device, dtype, torch.ones(2, dtype=torch.float64))
    assert all(info.x.device.type == device and info.fun.device.type == device for info in seen)


@device_dtype
def test_torch_lbfgs_strong_wolfe(device, dtype):
    res = piazzi.minimize(
        rosen,
        tensor([-1.2, 1.0], device, dtype),
        method=torch.optim.LBFGS,
        options={"line_search_fn": "strong_wolfe", "tolerance_change": 1e-12},
    )
    assert res.converged, res.message
    assert_result(res, device, dtype, torch.ones(2, dtype=torch.float64))


@device_dtype
@pytest.mark.parametrize("solver", ["least_squares", "trf", "minimize"])
def test_se3_registration(device, dtype, solver):
    """Rigid registration of points far from the origin, with a pivot at their centroid."""
    g = torch.Generator().manual_seed(0)
    P = 5 * torch.randn(30, 3, generator=g, dtype=torch.float64) + torch.tensor([100.0, 80.0, -60.0])
    T_true = piazzi.se3_exp(torch.tensor([3.0, -2.0, 5.0, 0.9, -1.2, 0.6], dtype=torch.float64))
    Q = P @ T_true[:3, :3].T + T_true[:3, 3]
    P, Q = (v.to(dtype).to(device) for v in (P, Q))

    def residuals(T):
        return (P @ T[:3, :3].T + T[:3, 3] - Q).reshape(-1)

    manifold = piazzi.SE3(pivot=P.mean(0))
    T0 = torch.eye(4, dtype=dtype, device=device)
    if solver == "least_squares":
        res = piazzi.least_squares(residuals, T0, manifold=manifold, max_step=1e3)
    elif solver == "trf":
        res = piazzi.least_squares(residuals, T0, method="trf", manifold=manifold)
    else:
        res = piazzi.minimize(
            lambda T: 0.5 * residuals(T).square().sum(),
            T0,
            manifold=manifold,
            # A step_tol the dtype can resolve: float32 cannot move a coordinate near 1 by 1e-10.
            # L-BFGS is slow here (rotation and translation are scaled ~100 apart): ~190 iterations
            # usually, up to ~550 when float32 rounding differs by an ulp, as across platforms.
            options={"max_iter": 1000, "step_tol": 1e-10 if dtype == torch.float64 else 1e-6},
        )
    assert res.converged, res.message
    assert res.x.device.type == device and res.x.dtype == dtype
    # Translations are ~100 times the rotation entries, so compare them with a relative tolerance.
    torch.testing.assert_close(res.x.cpu().double(), T_true, atol=atol(dtype), rtol=atol(dtype))


@device_dtype
@pytest.mark.parametrize("with_manifold", [False, True])
@pytest.mark.parametrize("solver", ["least_squares", "minimize"])
def test_finite_difference(device, dtype, solver, with_manifold):
    """The wrapper on every device: differences, the tangent pseudo-inverse and the gradient stay on ``device``."""
    g = torch.Generator().manual_seed(0)
    P = torch.randn(12, 3, generator=g, dtype=torch.float64)
    T_true = piazzi.se3_exp(torch.tensor([0.3, -0.2, 0.1, 0.2, -0.1, 0.15], dtype=torch.float64))
    Q = P @ T_true[:3, :3].T + T_true[:3, 3]
    P, Q = (v.to(dtype).to(device) for v in (P, Q))

    def residuals(T):
        return (P @ T[:3, :3].T + T[:3, 3] - Q).reshape(-1)

    manifold = piazzi.SE3()
    T0 = torch.eye(4, dtype=dtype, device=device)
    # float32 differences are accurate to ~1e-3 (the step is ~5e-3), so only ask for that much.
    if solver == "least_squares":
        fd = piazzi.finite_difference(residuals, manifold=manifold if with_manifold else None)
        res = piazzi.least_squares(fd, T0, manifold=manifold, step_tol=1e-9 if dtype == torch.float64 else 1e-4)
    else:
        fd = piazzi.finite_difference(
            lambda T: 0.5 * residuals(T).square().sum(), manifold=manifold if with_manifold else None
        )
        res = piazzi.minimize(
            fd, T0, manifold=manifold, options={"max_iter": 300, "step_tol": 1e-9 if dtype == torch.float64 else 1e-4}
        )
    assert res.x.device.type == device and res.x.dtype == dtype
    torch.testing.assert_close(res.x.cpu().double(), T_true, atol=5e-3 if dtype == torch.float32 else 1e-5, rtol=0)


@device_dtype
def test_scipy_wrappers_return_to_the_device(device, dtype):
    pytest.importorskip("scipy")
    import piazzi.scipy

    fun, x0 = exp_problem(device, dtype)
    res = piazzi.scipy.least_squares(fun, x0)
    assert_result(res, device, dtype, EXP_SOLUTION)
    res = piazzi.scipy.minimize(rosen, tensor([-1.2, 1.0], device, dtype), method="BFGS")
    assert_result(res, device, dtype, torch.ones(2, dtype=torch.float64))
    calls = []

    def objective(x):
        assert x.device.type == device and x.dtype == dtype
        calls.append(tuple(x.tolist()))
        return (x - 1).square().sum()

    res = piazzi.scipy.minimize(
        objective,
        tensor([0.5, 1.5], device, dtype),
        method="Nelder-Mead",
        options={"xatol": 1e-7, "fatol": 1e-12},
    )
    assert_result(res, device, dtype, torch.ones(2, dtype=torch.float64))
    assert res.n_fun == len(calls) == len(set(calls))
    # The value keeps the device the objective returned it on, as for the other methods.
    res = piazzi.scipy.minimize(
        lambda x: (x - 1).square().sum().cpu(), tensor([0.5, 1.5], device, dtype), method="Powell"
    )
    assert res.fun.device.type == "cpu" and res.fun.dtype == dtype


@device_dtype
@pytest.mark.parametrize("jacobian", ["full", "kaufman"])
@pytest.mark.parametrize("jacobian_mode", ["forward", "products"])
def test_varpro_and_correlation(device, dtype, jacobian, jacobian_mode):
    t = torch.linspace(0, 4, 40, dtype=dtype, device=device)
    y = 2.0 * torch.exp(-0.5 * t) + 1.0 * torch.exp(-3.0 * t) + 0.3

    def varpro(rates):
        Phi = torch.stack([torch.exp(-rates[0] * t), torch.exp(-rates[1] * t), torch.ones_like(t)], -1)
        return piazzi.varpro_residual(Phi, y, jacobian=jacobian)

    res = piazzi.least_squares(varpro, tensor([0.3, 1.5], device, dtype), has_aux=True, jacobian_mode=jacobian_mode)
    assert_result(res, device, dtype, torch.tensor([0.5, 3.0]))
    assert res.aux.device.type == device
    torch.testing.assert_close(res.aux.cpu(), torch.tensor([2.0, 1.0, 0.3], dtype=dtype), atol=10 * atol(dtype), rtol=0)

    x = torch.linspace(-3, 3, 200, dtype=dtype, device=device)
    fixed = 5.0 - 2.0 * torch.exp(-((x - 0.4) ** 2))

    def corr(p):
        return piazzi.correlation_residual(torch.exp(-(((x - p[0]) / p[1]) ** 2)), fixed, absolute=True)

    res = piazzi.least_squares(corr, tensor([0.0, 1.5], device, dtype), jacobian_mode=jacobian_mode)
    assert_result(res, device, dtype, torch.tensor([0.4, 1.0]))


@device_dtype
@placement
@pytest.mark.parametrize(
    ("method", "x_scale"), [(m, xs) for m in ("lm", "gn", "dogleg") for xs in (None, "per-problem")] + [("trf", None)]
)
@pytest.mark.parametrize("state", ["cpu", "device"])
def test_least_squares_batched(device, dtype, placement, method, x_scale, state):
    """Each problem's state is on state_device (the CPU, or the device of x0); the calls run on the device of x0, and
    the results come back to it. A problem that starts at NaN has no recorded best point: its NaN filler is stacked
    with the other problems' results, on the state device."""
    t = torch.linspace(0, 4, 40, dtype=dtype, device=device)
    expected = tensor([[2.5, 1.3], [1.2, 0.7], [3.0, 2.2]], device, dtype)
    y = expected[:, :1] * torch.exp(-expected[:, 1:] * t)
    seen = []

    def residuals(p, y):
        seen.append(p.device.type)
        return p[:, :1] * torch.exp(-p[:, 1:] * t) - y

    def callback(info):
        assert info.x.device.type == device and info.fun.device.type == device

    x0 = tensor([[1.0, 1.0]] * 3 + [[float("nan"), 1.0]], device, dtype)
    y = torch.cat([y, y[:1]])
    # A float64 scale per problem, on the CPU: cast to the objective's dtype on its device (MPS has no float64).
    scale = (
        None if x_scale is None else torch.tensor([[1.0, 2.0], [0.5, 1.0], [2.0, 0.5], [1.0, 1.0]], dtype=torch.float64)
    )
    res = piazzi.least_squares_batched(
        residuals,
        x0,
        args=(y,),
        method=method,
        callback=callback,
        x_scale=scale,
        state_device="cpu" if state == "cpu" else device,
        **solve_options(placement, device, dtype),
    )
    assert res.converged[:3].all(), res.message
    assert not res.converged[3] and res.recorded_best_x[3].isnan().all()
    assert set(seen) == {device}
    assert res.x.device.type == device and res.x.dtype == dtype and res.fun.device.type == device
    assert res.recorded_best_x.device.type == device
    torch.testing.assert_close(res.x[:3].cpu(), expected.cpu(), atol=atol(dtype), rtol=0)


@device_dtype
@pytest.mark.parametrize("state", ["cpu", "device"])
def test_batched_x_scale_is_kept_on_the_state_device(device, dtype, state):
    """Each problem's steps are on the state device: a scale given elsewhere is moved there once, not copied (waiting
    on the device) for every problem and every step. A float64 scale is narrowed on MPS, which has no float64."""
    from piazzi._batched import _with_x_scale

    def system(x):
        return x.sum(-1), x, x[..., None] * x[..., None, :]

    where = torch.device("cpu" if state == "cpu" else device)
    scales = (
        tensor([2.0, 0.5], device, dtype),
        tensor([[2.0, 0.5], [1.0, 1.0]], device, dtype),
        torch.tensor([[2.0, 0.5], [1.0, 1.0]], dtype=torch.float64),
    )
    for x_scale in scales:
        manifolds = _with_x_scale(x_scale, None, 2, system, None, (), where)[0]
        assert all(m is not None and m.scale.device.type == where.type for m in manifolds)


@device_dtype
@pytest.mark.parametrize("state", ["cpu", "device"])
@pytest.mark.parametrize(
    ("method", "options"),
    [
        ("lbfgs", {}),
        ("lbfgs", {"line_search": "hager_zhang"}),
        ("lbfgs", {"value_fun": True}),
        ("bfgs", {}),
        ("hzcg", {}),
    ],
)
def test_minimize_batched(device, dtype, state, method, options):
    """The calls run on the device of x0, with the problems' states on the CPU or on that device; the results and
    the callbacks come back to the device of x0. Per-problem bounds and scales in float64 on the CPU are cast there."""
    target = tensor([[1.0, -2.0, 0.5], [0.3, 0.2, -0.1], [2.0, 1.0, -1.0]], device, dtype)
    seen = []

    def fun(x, target):
        seen.append(x.device.type)
        return ((x - target) ** 2).sum(-1) + 0.1 * (x**4).sum(-1)

    def callback(info):
        assert info.x.device.type == device and info.fun.device.type == device

    options = dict(options)
    if options.pop("value_fun", False):
        options["value_fun"] = fun
    if method == "hzcg":  # an absolute tolerance: its relative default can end on a cycle at the rounding floor
        options["gtol"] = 1e-4 if dtype == torch.float32 else 1e-8
    x_scale = torch.tensor([[1.0, 2.0, 1.0], [0.5, 1.0, 1.0], [2.0, 0.5, 1.0]], dtype=torch.float64)
    bounds = None
    if method == "lbfgs" and not options:
        bounds = (torch.full((3, 3), -1.5, dtype=torch.float64), torch.full((3, 3), 1.5, dtype=torch.float64))
    res = piazzi.minimize_batched(
        fun,
        torch.zeros(3, 3, dtype=dtype, device=device),
        method,
        args=(target,),
        x_scale=x_scale,
        bounds=bounds,
        callback=callback,
        state_device="cpu" if state == "cpu" else device,
        options={"max_iter": 500, **options},
    )
    assert res.converged.all(), res.message
    assert set(seen) == {device}
    assert res.x.device.type == device and res.x.dtype == dtype and res.fun.device.type == device
    targets = target.cpu().double()
    expected = [
        piazzi.minimize(
            lambda x, t=targets[i]: ((x - t) ** 2).sum() + 0.1 * (x**4).sum(),
            torch.zeros(3, dtype=torch.float64),
            method,
            bounds=None if bounds is None else (bounds[0][i], bounds[1][i]),
            options={"max_iter": 500},
        ).x
        for i in range(3)
    ]
    torch.testing.assert_close(res.x.cpu().double(), torch.stack(expected), atol=100 * atol(dtype), rtol=0)


@device_dtype
@pytest.mark.parametrize("state", ["cpu", "device"])
def test_minimize_batched_with_a_non_finite_start(device, dtype, state):
    """A row that starts at a non-finite point has no recorded best point: its NaN filler joins the other rows'
    results wherever the problems' states are (a filler on the CPU next to states on the device broke the stack)."""
    x0 = torch.zeros(2, 2, dtype=dtype, device=device)
    x0[1, 0] = float("nan")
    res = piazzi.minimize_batched(
        lambda x: ((x - 1) ** 2).sum(-1), x0, state_device="cpu" if state == "cpu" else device
    )
    assert res.converged.tolist() == [True, False]
    assert res.recorded_best_x.device.type == device and res.recorded_best_x[1].isnan().all()
    assert res.row(0).recorded_best_x is not None and res.row(1).recorded_best_x is None


@device_dtype
@pytest.mark.parametrize(
    ("method", "bounded"), [("lbfgs", None), ("bfgs", None), ("hzcg", None), ("lbfgs", "cpu"), ("lbfgs", "device")]
)
def test_minimize_batched_in_vectorised_phases(device, dtype, method, bounded):
    """The vectorised phases of lbfgs, bfgs and hzcg: the calls run on the device of x0, the state on the CPU, and the
    results come back to the device of x0, with a shared float64 scale and a problem that starts at NaN. The bounds of
    L-BFGS-B are in float64 on the CPU, one row per problem, or on the device of x0, one of them shared."""
    target = tensor([[1.0, -2.0, 0.5], [0.3, 0.2, -0.1], [2.0, 1.0, -1.0]] * 6, device, dtype)
    seen = []

    def fun(x, target):
        seen.append(x.device.type)
        return ((x - target) ** 2).sum(-1) + 0.1 * (x**4).sum(-1)

    x0 = torch.zeros(19, 3, dtype=dtype, device=device)
    x0[18, 0] = float("nan")
    target = torch.cat([target, target[:1]])
    scale = torch.tensor([1.0, 2.0, 0.5], dtype=torch.float64)
    bounds = None
    if bounded == "cpu":
        bounds = (torch.full((19, 3), -1.5, dtype=torch.float64), torch.full((19, 3), 0.25, dtype=torch.float64))
    elif bounded == "device":
        bounds = (torch.full((19, 3), -1.5, dtype=dtype, device=device), 0.25)
    res = piazzi.minimize_batched(
        fun, x0, method, args=(target,), x_scale=scale, bounds=bounds, vectorised=True, options={"max_iter": 500}
    )
    if method == "hzcg":  # at the rounding floor its searches may go round a cycle, and it ends at the lowest point
        assert set(res.message[:18]) <= {"gradient below rounding tolerance", "iterates cycle"}, res.message
    else:
        assert res.converged[:18].all(), res.message
    assert not res.converged[18] and res.recorded_best_x[18].isnan().all()
    assert set(seen) == {device}
    assert res.x.device.type == device and res.x.dtype == dtype and res.fun.device.type == device
    targets = target[:3].cpu().double()
    expected = [
        piazzi.minimize(
            lambda x, t=targets[i]: ((x - t) ** 2).sum() + 0.1 * (x**4).sum(),
            torch.zeros(3, dtype=torch.float64),
            method,
            bounds=None if bounds is None else (-1.5, 0.25),
            options={"max_iter": 500},
        ).x
        for i in range(3)
    ]
    torch.testing.assert_close(res.x[:18].cpu().double(), torch.stack(expected * 6), atol=100 * atol(dtype), rtol=0)


@device_dtype
@placement
@pytest.mark.parametrize("damping", ["identity", "marquardt"])
@pytest.mark.parametrize("method", ["lm", "dogleg", "gn", "trf"])
def test_least_squares_batched_in_vectorised_phases(device, dtype, placement, damping, method):
    """The vectorised phases of the least-squares methods: the calls run on the device of x0, the state on the CPU, the
    solves on the solve side, and the results come back to the device of x0, with a shared float64 scale (float64 bounds
    for trf, which takes no scale) and a problem that starts at NaN (its NaN filler), and the noise-floor ends of
    float32 (lm's handed to the generators)."""
    t = torch.linspace(0, 4, 40, dtype=dtype, device=device)
    expected = tensor([[2.5, 1.3], [1.2, 0.7], [3.0, 2.2]] * 6, device, dtype)
    y = expected[:, :1] * torch.exp(-expected[:, 1:] * t)
    seen = []

    def residuals(p, y):
        seen.append(p.device.type)
        return p[:, :1] * torch.exp(-p[:, 1:] * t) - y

    x0 = tensor([[1.0, 1.0]] * 18 + [[float("nan"), 1.0]], device, dtype)
    y = torch.cat([y, y[:1]])
    options: dict = {"x_scale": torch.tensor([1.0, 0.5], dtype=torch.float64)}
    if method == "trf":
        x0[18] = expected[0]  # feasible: with bounds, a start at NaN raises
        y[18] = float("nan")
        options = {"bounds": (torch.tensor([0.0, 0.5], dtype=torch.float64), 4.0)}
    res = piazzi.least_squares_batched(
        residuals,
        x0,
        args=(y,),
        damping=damping,
        method=method,
        vectorised=True,
        **options,
        **solve_options(placement, device, dtype),
    )
    assert res.converged[:18].all(), res.message
    assert not res.converged[18] and res.recorded_best_x[18].isnan().all()
    assert set(seen) == {device}
    assert res.x.device.type == device and res.x.dtype == dtype and res.fun.device.type == device
    torch.testing.assert_close(res.x[:18].cpu(), expected.cpu(), atol=atol(dtype), rtol=0)


# The ways a batched run keeps its problems' states: the vectorised phases (on the CPU), and one generator per problem,
# with its state on the CPU or on the device of x0.
batched_run = pytest.mark.parametrize("run", ["phases", "generators", "generators-on-device"])


def run_options(run, device):
    if run == "phases":
        return {"vectorised": True}
    return {"vectorised": False, "state_device": device if run == "generators-on-device" else "cpu"}


def assert_batched_result(res, seen, device, dtype, expected):
    assert res.converged.all(), res.message
    assert set(seen) == {device}
    assert res.x.device.type == device and res.x.dtype == dtype and res.fun.device.type == device
    torch.testing.assert_close(res.x.cpu().double(), expected.double(), atol=atol(dtype), rtol=0)


def exponential_fits(device, dtype, outlier=0.0):
    """Seven exponential fits: the residuals, their Jacobian, the batched system and value_fun, the arguments, the
    starts and the truth. Every 10th residual is off by ``outlier``."""
    t = torch.linspace(0, 4, 40, dtype=dtype, device=device)
    truth = torch.tensor([[2.5, 1.3], [1.2, 0.7], [3.0, 2.2], [2.0, 1.0], [1.5, 0.5], [2.8, 1.8], [1.8, 1.4]]).double()
    y = truth[:, :1].to(dtype).to(device) * torch.exp(-truth[:, 1:].to(dtype).to(device) * t)
    y = y - outlier * (torch.arange(40, device=device) % 10 == 0).to(dtype)
    seen: list[str] = []  # the device of every call
    sizes: list[int] = []  # and its number of problems

    def residuals(p, y):
        seen.append(p.device.type)
        sizes.append(len(p))
        return p[:, :1] * torch.exp(-p[:, 1:] * t) - y

    def value(p, y):
        return 0.5 * residuals(p, y).square().sum(-1)

    def jac(p, y):
        decay = torch.exp(-p[:, 1:] * t)
        return torch.stack((decay, -p[:, :1] * t * decay), -1)

    def system(p, y):
        r, J = residuals(p, y), jac(p, y)
        return 0.5 * r.square().sum(-1), (J.mT @ r[..., None])[..., 0], J.mT @ J

    return residuals, jac, system, value, y, torch.ones(7, 2, dtype=dtype, device=device), truth, seen, sizes


@device_dtype
@batched_run
@pytest.mark.parametrize(
    ("method", "placement"),
    [("lm", "cpu64"), ("lm", "device"), ("trf", "cpu64"), ("trf", "device"), ("lbfgs", "cpu64")],
)
def test_batched_se3_registration(device, dtype, run, method, placement):
    """The points cross between the state and the objective through a manifold whose pivot stays on the objective's
    device."""
    g = torch.Generator().manual_seed(0)
    centre = torch.tensor([1.0, 0.8, -0.6], dtype=torch.float64)
    P = torch.randn(4, 20, 3, generator=g, dtype=torch.float64) + centre
    T = piazzi.se3_exp(0.3 * torch.randn(4, 6, generator=g, dtype=torch.float64))
    Q = P @ T[:, :3, :3].mT + T[:, None, :3, 3]
    args = tuple(v.to(dtype).to(device) for v in (P, Q))
    seen = []

    def residuals(X, P, Q):
        seen.append(X.device.type)
        return (P @ X[:, :3, :3].mT + X[:, None, :3, 3] - Q).reshape(len(X), -1)

    x0 = torch.eye(4, dtype=dtype, device=device).expand(4, 4, 4).clone()
    options = {"args": args, "manifold": piazzi.SE3(pivot=centre.to(dtype).to(device)), **run_options(run, device)}
    if method == "lbfgs":
        res = piazzi.minimize_batched(
            lambda X, P, Q: 0.5 * residuals(X, P, Q).square().sum(-1), x0, options={"max_iter": 500}, **options
        )
    else:
        options |= solve_options(placement, device, dtype)
        res = piazzi.least_squares_batched(residuals, x0, method=method, **options)
    assert_batched_result(res, seen, device, dtype, T)


@device_dtype
@placement
@batched_run
@pytest.mark.parametrize("method", ["lm", "gn", "dogleg", "trf"])
def test_batched_system_with_a_value_fun(device, dtype, placement, run, method):
    """The values of the trials and the systems of the accepted ones come from separate calls on different problems."""
    _, _, system, value, y, x0, truth, seen, _ = exponential_fits(device, dtype)
    x0 = torch.full_like(x0, -0.5)  # far enough for several problems to backtrack in Gauss-Newton's search
    calls = []

    def value_fun(p, y):
        calls.append(len(p))
        return value(p, y)

    first = {"first_trial": "value"} if method in ("dogleg", "trf") else {}
    options = {**first, **run_options(run, device), **solve_options(placement, device, dtype)}
    res = piazzi.least_squares_system_batched(system, x0, args=(y,), value_fun=value_fun, method=method, **options)
    assert sum(calls) == res.n_fun.sum()
    assert max(calls) > 1 and min(calls) < len(x0)  # calls on several problems, and on some of them only
    assert_batched_result(res, seen, device, dtype, truth)


@device_dtype
@batched_run
@pytest.mark.parametrize("method", ["lm", "gn", "dogleg", "trf"])
def test_batched_value_only_trial_without_a_finite_system(device, dtype, run, method):
    """value_fun accepts trials where the system's loss is NaN. Each run goes on as if value_fun had not been finite
    there either, except Gauss-Newton's, which ends at its last point."""
    seen = []

    def value_fun(x):
        seen.append(x.device.type)
        return 0.25 * (x**4).sum(-1)

    def walled(x):
        return torch.where((x.abs() < 0.9).any(-1), torch.nan, value_fun(x))

    def system(x):
        # Gauss-Newton gets a smaller H, whose full steps reach the wall.
        return walled(x), x**3, torch.diag_embed(x**2 / 2 if method == "gn" else 3 * x**2)

    first = {"first_trial": "value"} if method in ("dogleg", "trf") else {}
    options = {**first, **run_options(run, device), **solve_options("device", device, dtype)}
    x0 = -torch.linspace(1.0, 3.0, 6, dtype=dtype, device=device)[:, None]
    options |= {"method": method, "max_iter": 40}
    res = piazzi.least_squares_system_batched(system, x0, value_fun=value_fun, **options)
    assert res.fun.isfinite().all() and (res.x.abs() >= 0.9).all()
    assert res.x.device.type == device and res.fun.device.type == device
    torch.testing.assert_close(res.fun, value_fun(res.x))  # each problem's loss at its own point
    if method == "gn":
        assert set(res.message) == {"value_fun disagrees with objective at accepted trial"}
        moved = (res.x != x0).any(-1).cpu()  # by every iteration but the last, whose trial has no finite system
        assert moved.any() and torch.equal(moved, res.n_iter.cpu() > 1)
    else:
        ordinary = piazzi.least_squares_system_batched(system, x0, value_fun=walled, **options)
        assert (res.n_system > ordinary.n_system).any()  # systems evaluated at trials that value_fun accepted
        assert torch.equal(res.n_iter, ordinary.n_iter)
        torch.testing.assert_close(res.x, ordinary.x, atol=atol(dtype), rtol=0)
    assert set(seen) == {device}


@device_dtype
@placement
@batched_run
@pytest.mark.parametrize(("method", "loss"), [("lm", "huber"), ("trf", "soft_l1")])
def test_batched_robust_least_squares(device, dtype, placement, run, method, loss):
    """Every 10th point is off by 1; each device must find the minimisers the CPU finds in float64."""
    options = {"method": method, "loss": loss, "f_scale": 0.1}
    fun, _, _, _, y, x0, truth, _, _ = exponential_fits("cpu", torch.float64, outlier=1.0)
    ref = piazzi.least_squares_batched(fun, x0, args=(y,), vectorised=False, **options)
    assert ref.converged.all() and (ref.x - truth).abs().max() > 0.01  # the outliers move the minimisers
    fun, _, _, _, y, x0, _, seen, _ = exponential_fits(device, dtype, outlier=1.0)
    options |= {**run_options(run, device), **solve_options(placement, device, dtype)}
    res = piazzi.least_squares_batched(fun, x0, args=(y,), **options)
    assert_batched_result(res, seen, device, dtype, ref.x)


@device_dtype
@batched_run
@pytest.mark.parametrize("method", ["lm", "trf", "lbfgs"])
def test_batched_calls_split_by_max_batch(device, dtype, run, method):
    """Seven problems in calls of at most three: each call's replies go to its own problems, on the state's device."""
    fun, jac, _, value, y, x0, truth, seen, sizes = exponential_fits(device, dtype)
    options = {"args": (y,), "max_batch": 3, **run_options(run, device)}
    if method == "lbfgs":
        res = piazzi.minimize_batched(value, x0, options={"max_iter": 500}, **options)
    else:  # an analytic Jacobian: autodiff calls fun on the batch repeated once per variable
        res = piazzi.least_squares_batched(fun, x0, method=method, jac=jac, **options)
    assert max(sizes) == 3
    assert_batched_result(res, seen, device, dtype, truth)
