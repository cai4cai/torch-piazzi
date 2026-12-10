"""Tests of :func:`piazzi.least_squares_system`, ``jac=``, ``x_scale`` on a system and ``robust_weights``."""

import pytest
import torch

import piazzi
import piazzi.benchmark
from piazzi._local_quadratic_model import LocalQuadraticModel

# What every model with a stored H gives a linear solver.
BASIC = frozenset({"H", "matvec", "diag"})

METHODS = ["lm", "gn", "dogleg", "trf"]
CSR_BETA = pytest.mark.filterwarnings("ignore:Sparse (CSR|CSC|BSR|BSC) tensor support is in beta:UserWarning")


def exp_problem():
    t = torch.linspace(0, 4, 30, dtype=torch.float64)
    y = 2.5 * torch.exp(-1.3 * t) + 0.01 * torch.sin(7 * t)

    def fun(th):
        return th[0] * torch.exp(-th[1] * t) - y

    def jac(th):
        e = torch.exp(-th[1] * t)
        return torch.stack([e, -th[0] * t * e], dim=1)

    return fun, jac, torch.tensor([1.0, 0.5], dtype=torch.float64)


def cost_of(fun):
    return lambda x: 0.5 * (fun(x) ** 2).sum()


# ---- the entry point -----------------------------------------------------------------------------------------------


@pytest.mark.parametrize("method", METHODS)
def test_a_residual_model_system_gives_the_same_run_as_least_squares(method):
    fun, _, x0 = exp_problem()
    expected = piazzi.least_squares(fun, x0, method=method)
    system = piazzi.residual_model(fun)
    res = piazzi.least_squares_system(system, x0, method=method, value_fun=cost_of(fun))
    assert torch.equal(res.x, expected.x)
    assert (res.n_iter, res.n_system, res.n_fun, res.message) == (
        expected.n_iter,
        expected.n_system,
        expected.n_fun,
        expected.message,
    )


@pytest.mark.parametrize("method", METHODS)
def test_a_hand_assembled_system_runs_with_every_method(method):
    """The use case: a fused kernel that gives J^T r and J^T J, here from a linear problem."""
    gen = torch.Generator().manual_seed(0)
    A = torch.randn(40, 5, generator=gen, dtype=torch.float64)
    b = torch.randn(40, generator=gen, dtype=torch.float64)

    def system(x):
        r = A @ x - b
        return 0.5 * r @ r, A.T @ r, A.T @ A

    exact = torch.linalg.lstsq(A, b[:, None]).solution[:, 0]
    res = piazzi.least_squares_system(system, torch.zeros(5, dtype=torch.float64), method=method, step_tol=1e-12)
    torch.testing.assert_close(res.x, exact, rtol=1e-6, atol=1e-8)


def test_without_value_fun_every_trial_costs_a_system_evaluation():
    fun, _, _ = exp_problem()
    x0 = torch.tensor(
        [0.2, 3.0], dtype=torch.float64
    )  # with an unlimited step, Levenberg-Marquardt rejects some trials from here
    calls = []
    base = piazzi.residual_model(fun)

    def system(x):
        calls.append(1)
        return base(x)

    with_value = piazzi.least_squares_system(system, x0, value_fun=cost_of(fun), max_step=1e3)
    assert with_value.n_fun > 0 and len(calls) == with_value.n_system  # the trials cost the loss alone
    calls.clear()
    without = piazzi.least_squares_system(system, x0, max_step=1e3)
    # The same run, but every trial that is only compared is a full evaluation of the system, counted in n_system
    # (and kept if the trial is accepted: see tests/test_trial_reuse.py).
    assert without.n_fun == 0 and len(calls) == without.n_system
    assert with_value.n_system <= without.n_system <= with_value.n_system + with_value.n_fun
    torch.testing.assert_close(without.x, with_value.x)


def test_a_system_with_aux_and_a_model_with_aux():
    fun, _, x0 = exp_problem()
    base = piazzi.residual_model(fun)

    def tuple_system(x):
        m = base(x)
        return m.loss, m.g, m.H, {"x": x.clone()}

    def model_system(x):
        m = base(x)
        return LocalQuadraticModel.from_normal(m.loss, m.g, m.H, {"x": x.clone()})

    for system in (tuple_system, model_system):
        res = piazzi.least_squares_system(system, x0, has_aux=True)
        assert torch.equal(res.aux["x"], res.x)


def test_options_that_do_not_fit_the_method_are_refused():
    fun, _, x0 = exp_problem()
    system = piazzi.residual_model(fun)
    with pytest.raises(ValueError, match="bounds need a linear solver on the normal equations"):
        piazzi.least_squares_system(system, x0, method="lm", bounds=(0.0, 5.0), linear_solver="qr")
    with pytest.raises(ValueError, match="x_scale is not supported by method='trf'"):
        piazzi.least_squares_system(system, x0, method="trf", x_scale=2.0)
    with pytest.raises(ValueError, match="bounds with a manifold"):
        piazzi.least_squares_system(system, x0, method="trf", manifold=piazzi.Euclidean(), bounds=(0.0, 5.0))


def test_trf_with_bounds_on_a_system():
    fun, _, x0 = exp_problem()
    res = piazzi.least_squares_system(piazzi.residual_model(fun), x0, method="trf", bounds=(0.0, 2.0))
    assert res.x[0] <= 2.0 + 1e-12 and res.converged


# ---- x_scale on a system -------------------------------------------------------------------------------------------


@pytest.mark.parametrize("method", ["lm", "gn", "dogleg"])
@pytest.mark.parametrize("x_scale", [3.0, [10.0, 0.1]])
def test_x_scale_on_a_system_follows_the_same_path_as_least_squares(method, x_scale):
    fun, _, x0 = exp_problem()
    expected = piazzi.least_squares(fun, x0, method=method, x_scale=torch.tensor(x_scale, dtype=torch.float64))
    res = piazzi.least_squares_system(
        piazzi.residual_model(fun),
        x0,
        method=method,
        x_scale=torch.tensor(x_scale, dtype=torch.float64),
        value_fun=cost_of(fun),
    )
    torch.testing.assert_close(res.x, expected.x, rtol=1e-9, atol=1e-12)
    assert (res.n_iter, res.n_system, res.n_fun) == (expected.n_iter, expected.n_system, expected.n_fun)


def test_x_scale_changes_the_path_of_a_system_and_not_the_solution():
    fun, _, x0 = exp_problem()
    system = piazzi.residual_model(fun)
    plain = piazzi.least_squares_system(system, x0, value_fun=cost_of(fun))
    scaled = piazzi.least_squares_system(system, x0, x_scale=[10.0, 0.1], value_fun=cost_of(fun))
    torch.testing.assert_close(scaled.x, plain.x, rtol=1e-6, atol=1e-8)
    assert (scaled.n_iter, scaled.n_system) != (plain.n_iter, plain.n_system)


def test_x_scale_on_a_system_with_a_manifold():
    gen = torch.Generator().manual_seed(3)
    pts = torch.randn(30, 3, generator=gen, dtype=torch.float64)
    true = piazzi.SE3().plus(
        torch.eye(4, dtype=torch.float64), torch.tensor([0.1, -0.2, 0.05, 0.02, 0.03, -0.01], dtype=torch.float64)
    )
    target = pts @ true[:3, :3].T + true[:3, 3]

    def residuals(T):
        return (pts @ T[:3, :3].T + T[:3, 3] - target).reshape(-1)

    scale = torch.tensor([1.0, 1.0, 1.0, 0.1, 0.1, 0.1], dtype=torch.float64)
    manifold = piazzi.SE3()
    expected = piazzi.least_squares(residuals, torch.eye(4, dtype=torch.float64), manifold=manifold, x_scale=scale)
    res = piazzi.least_squares_system(
        piazzi.residual_model(residuals, manifold=manifold),
        torch.eye(4, dtype=torch.float64),
        manifold=manifold,
        x_scale=scale,
        value_fun=cost_of(residuals),
    )
    torch.testing.assert_close(res.x, expected.x, rtol=1e-8, atol=1e-10)


@CSR_BETA
@pytest.mark.parametrize("layout", ["coo", "csr"])
def test_x_scale_on_a_sparse_system(layout):
    fun, _, x0 = exp_problem()
    base = piazzi.residual_model(fun)

    def sparse_system(x):
        m = base(x)
        return m.loss, m.g, m.H.to_sparse_coo() if layout == "coo" else m.H.to_sparse_csr()

    expected = piazzi.least_squares_system(base, x0, x_scale=[10.0, 0.1], linear_solver="dense")
    res = piazzi.least_squares_system(sparse_system, x0, x_scale=[10.0, 0.1], linear_solver="dense")
    torch.testing.assert_close(res.x, expected.x, rtol=1e-7, atol=1e-9)


def test_x_scale_on_a_jacobian_system_with_qr():
    fun, _, x0 = exp_problem()
    system = piazzi.residual_model(fun)
    dense = piazzi.least_squares_system(system, x0, x_scale=[10.0, 0.1])
    qr = piazzi.least_squares_system(system, x0, x_scale=[10.0, 0.1], linear_solver="qr")
    torch.testing.assert_close(qr.x, dense.x, rtol=1e-6, atol=1e-8)


def test_x_scale_does_not_change_the_tensors_of_the_system():
    fun, _, x0 = exp_problem()
    base = piazzi.residual_model(fun)
    seen = []

    def system(x):
        m = base(x)
        seen.append((m.g.clone(), m.H.clone()))
        return m

    piazzi.least_squares_system(system, x0, x_scale=[10.0, 0.1], max_iter=1)
    g, H = seen[0]
    model = base(x0)
    torch.testing.assert_close(g, model.g)
    torch.testing.assert_close(H, model.H)


# ---- jac= ----------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("method", ["lm", "gn", "dogleg", "trf"])
@pytest.mark.parametrize("loss", ["linear", "huber", "cauchy"])
def test_an_analytic_jacobian_gives_the_autodiff_run(method, loss):
    fun, jac, x0 = exp_problem()
    options = {"method": method, "loss": loss, "f_scale": 0.05}
    expected = piazzi.least_squares(fun, x0, **options)
    res = piazzi.least_squares(fun, x0, jac=jac, **options)
    torch.testing.assert_close(res.x, expected.x, rtol=1e-8, atol=1e-10)
    assert res.n_system == expected.n_system


def test_jac_with_x_scale_and_with_a_sparse_jacobian():
    fun, jac, x0 = exp_problem()
    expected = piazzi.least_squares(fun, x0, x_scale=[10.0, 0.1])
    res = piazzi.least_squares(fun, x0, jac=jac, x_scale=[10.0, 0.1])
    torch.testing.assert_close(res.x, expected.x, rtol=1e-8, atol=1e-10)
    pytest.importorskip("torchsparsegradutils")
    sparse = piazzi.least_squares(fun, x0, jac=lambda x: jac(x).to_sparse_coo(), linear_solver="lsmr")
    torch.testing.assert_close(sparse.x, piazzi.least_squares(fun, x0).x, rtol=1e-6, atol=1e-8)


def test_jac_with_has_aux_and_a_manifold():
    gen = torch.Generator().manual_seed(4)
    pts = torch.randn(25, 3, generator=gen, dtype=torch.float64)
    target = pts + torch.tensor([0.3, -0.1, 0.2], dtype=torch.float64)
    manifold = piazzi.SE3()

    def residuals(T):
        r = (pts @ T[:3, :3].T + T[:3, 3] - target).reshape(-1)
        return r, {"mean": r.mean()}

    def jac(T):  # the Jacobian in the tangent coordinates, here by autodiff for the check
        delta = torch.zeros(6, dtype=torch.float64)
        return torch.func.jacfwd(lambda d: residuals(manifold.plus(T, d))[0])(delta)

    x0 = torch.eye(4, dtype=torch.float64)
    expected = piazzi.least_squares(residuals, x0, manifold=manifold, has_aux=True)
    res = piazzi.least_squares(residuals, x0, manifold=manifold, has_aux=True, jac=jac)
    torch.testing.assert_close(res.x, expected.x, rtol=1e-8, atol=1e-10)
    torch.testing.assert_close(res.aux["mean"], expected.aux["mean"])


def test_jac_of_the_wrong_shape_is_refused():
    fun, jac, x0 = exp_problem()
    with pytest.raises(ValueError, match=r"shape \(30, 2\)"):
        piazzi.least_squares(fun, x0, jac=lambda x: jac(x).T)


# ---- robust_weights ------------------------------------------------------------------------------------------------


def test_robust_weights_of_the_linear_loss_change_nothing():
    r = torch.tensor([0.5, -2.0, 3.0], dtype=torch.float64)
    cost, r_w, scale = piazzi.robust_weights(r)
    assert cost.item() == pytest.approx(0.5 * (0.25 + 4 + 9))
    assert torch.equal(r_w, r) and torch.equal(scale, torch.ones_like(r))


@pytest.mark.parametrize("curvature", ["irls", "scipy"])
@pytest.mark.parametrize("loss", ["huber", "soft_l1", "cauchy", "arctan", lambda z: torch.log1p(z)])
def test_robust_weights_give_the_gradient_and_curvature_of_the_builder(loss, curvature):
    gen = torch.Generator().manual_seed(1)
    J = torch.randn(20, 3, generator=gen, dtype=torch.float64)
    b = torch.randn(20, generator=gen, dtype=torch.float64) * 2
    x = torch.randn(3, generator=gen, dtype=torch.float64)
    expected = piazzi.residual_model(lambda x: J @ x - b, loss=loss, f_scale=0.7, curvature=curvature)(x)
    cost, r_w, scale = piazzi.robust_weights(J @ x - b, loss=loss, f_scale=0.7, curvature=curvature)
    model = LocalQuadraticModel.from_jacobian(cost, r_w, scale[:, None] * J)
    torch.testing.assert_close(cost, expected.loss)
    torch.testing.assert_close(model.g, expected.g)
    torch.testing.assert_close(model.H, expected.H)


def test_robust_weights_validate_their_arguments():
    r = torch.ones(3)
    with pytest.raises(ValueError, match="curvature"):
        piazzi.robust_weights(r, loss="huber", curvature="exact")
    with pytest.raises(ValueError, match="loss must be"):
        piazzi.robust_weights(r, loss="nope")
    with pytest.raises(ValueError, match="f_scale"):
        piazzi.robust_weights(r, loss="huber", f_scale=0.0)


def redescending(z):
    """A loss whose derivative is 1 up to z = 1 and -0.5 after it (not a robust loss: it checks the negative case)."""
    return torch.where(z <= 1, z, 2 - 0.5 * z)


def linear_problem():
    gen = torch.Generator().manual_seed(1)
    J = torch.randn(20, 3, generator=gen, dtype=torch.float64)
    b = torch.randn(20, generator=gen, dtype=torch.float64) * 2
    x = torch.randn(3, generator=gen, dtype=torch.float64)
    return J, b, x


def test_a_loss_with_a_negative_derivative_keeps_its_indefinite_normal_equations():
    """With the irls weights no weighted pair exists, so the model has g and H as before and no Jacobian."""
    J, b, x = linear_problem()
    r = J @ x - b
    z = (r / 0.5) ** 2
    d1 = torch.where(z <= 1, torch.ones_like(z), torch.full_like(z, -0.5))
    assert (d1 < 0).any()
    model = piazzi.residual_model(lambda x: J @ x - b, loss=redescending, f_scale=0.5)(x)
    assert torch.isfinite(model.g).all() and torch.isfinite(model.H).all()
    torch.testing.assert_close(model.g, J.T @ (d1 * r))
    torch.testing.assert_close(model.H, J.T @ (d1[:, None] * J))
    assert model.capabilities == BASIC  # a solver that needs J (QR, LSMR) is refused
    with pytest.raises(ValueError, match=r"needs.*J"):
        piazzi.least_squares(lambda x: J @ x - b, x, loss=redescending, f_scale=0.5, linear_solver="qr")
    res = piazzi.least_squares(lambda x: J @ x - b, x, loss=redescending, f_scale=0.5)
    assert res.message != "gradient or curvature is not finite"


def test_robust_weights_refuse_a_negative_derivative_with_the_irls_weights_only():
    J, b, x = linear_problem()
    r = J @ x - b
    with pytest.raises(ValueError, match="rho'"):
        piazzi.robust_weights(r, loss=redescending, f_scale=0.5, curvature="irls")
    # With SciPy's curvature the weights are clamped and the gradient keeps its sign: a weighted pair exists.
    _, r_w, scale = piazzi.robust_weights(r, loss=redescending, f_scale=0.5, curvature="scipy")
    z = (r / 0.5) ** 2
    d1 = torch.where(z <= 1, torch.ones_like(z), torch.full_like(z, -0.5))
    torch.testing.assert_close(J.T @ (scale * r_w), J.T @ (d1 * r))
    assert torch.isfinite(r_w).all() and (scale > 0).all()


# pytorch/pytorch#207479: under jacfwd, a 0-d float32 tensor combined with a Python scalar gets a float64 tangent.
# Every benchmark problem with residuals and no manifold, in float32. Seven MGH problems (3, 4, 7, 13, 14, 23 and 24)
# combine 0-d tensors with Python scalars and raised before; the others guard against a new one written that way.
# BAL problems are left out: they need a download.
BENCHMARK_RESIDUALS = [name for name in piazzi.benchmark.list_problems() if not name.startswith("bal.")]


def test_float32_residuals_with_scalar_arithmetic_give_a_float32_jacobian():
    """Powell badly scaled written with indexing and Python scalars: J came out float64, and the model raised."""

    def residuals(x):
        return torch.stack([1e4 * x[0] * x[1] - 1.0, torch.exp(-x[0]) + torch.exp(-x[1]) - 1.0001])

    x0 = torch.tensor([0.0, 1.0])
    model = piazzi.residual_model(residuals)(x0)
    assert model.g.dtype == torch.float32 and model.H.dtype == torch.float32
    # A few iterations, not convergence: this badly scaled problem's float32 path depends on the platform's rounding.
    res = piazzi.least_squares(residuals, x0, max_iter=5)
    assert res.x.dtype == torch.float32 and torch.isfinite(res.fun) and res.fun < model.loss


@pytest.mark.parametrize("name", BENCHMARK_RESIDUALS)
def test_float32_benchmark_problems_run(name):
    """Every benchmark problem with residuals runs in float32 (pytorch/pytorch#207479)."""
    problem = piazzi.benchmark.get_problem(name, dtype=torch.float32)
    if problem.fun is None or problem.manifold is not None:
        pytest.skip("a scalar objective or a manifold problem: not a residual for least_squares")
    res = piazzi.least_squares(problem.fun, problem.starts[0].clone(), max_iter=2)
    assert res.x.dtype == torch.float32 and torch.isfinite(res.fun)
