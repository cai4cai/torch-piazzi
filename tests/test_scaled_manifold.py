"""The scaled manifold behind ``x_scale=``, and ``x_scale=`` itself (#61)."""

import importlib.util
import math

import pytest
import torch

import piazzi
from piazzi._manifolds import Scaled
from piazzi._tensors import quiet_jvp_warnings

NEEDS_CG = pytest.mark.skipif(
    importlib.util.find_spec("torchsparsegradutils") is None, reason="needs torchsparsegradutils (piazzi[sparse])"
)
D = torch.float64
SCALE6 = torch.tensor([100.0] * 3 + [1.0] * 3)


def pose(seed=0, dtype=D):
    g = torch.Generator().manual_seed(seed)
    return piazzi.se3_exp(0.5 * torch.randn(6, generator=g, dtype=D)).to(dtype)


@pytest.mark.parametrize(
    ("base", "x", "size"),
    [
        (piazzi.SE3(), pose(), 6),
        (piazzi.SE3(pivot=[1.0, 2.0, 3.0], retraction="exp"), pose(1), 6),
        (piazzi.SO3(), pose(2)[:3, :3], 3),
        (piazzi.Euclidean(4), torch.arange(4.0, dtype=D), 4),
    ],
    ids=["se3", "se3-pivot-exp", "so3", "euclidean"],
)
@pytest.mark.parametrize("vector_scale", [False, True])
def test_plus_scales_the_tangent_and_minus_inverts_it(base, x, size, vector_scale):
    scale = torch.linspace(0.5, 20.0, size, dtype=D) if vector_scale else 7.0
    M = Scaled(base, scale)
    y = 0.01 * torch.arange(1, size + 1, dtype=D)
    assert torch.allclose(M.plus(x, y), base.plus(x, torch.as_tensor(scale, dtype=D) * y), atol=1e-14)
    assert torch.allclose(M.minus(M.plus(x, y), x), y, atol=1e-12)
    assert M.plus(x, torch.zeros(size, dtype=D)).equal(x)
    assert M.tangent_size(x) == size and M.ambient_shape == base.ambient_shape
    assert torch.equal(M.entry_scale(x), base.entry_scale(x))


def test_the_jacobian_of_plus_is_the_base_jacobian_times_the_scale():
    base, x = piazzi.SE3(pivot=[1.0, 0.0, -1.0]), pose()
    M = Scaled(base, SCALE6.to(D))
    zero = torch.zeros(6, dtype=D)
    with quiet_jvp_warnings():
        J_base = torch.func.jacfwd(lambda d: base.plus(x, d))(zero)
        J = torch.func.jacfwd(lambda d: M.plus(x, d))(zero)
    assert torch.allclose(J, J_base * SCALE6.to(D), atol=1e-12)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_scale_follows_the_dtype_of_the_tangent_vector(dtype):
    M = Scaled(piazzi.SE3(), SCALE6.to(torch.float64))
    out = M.plus(pose(dtype=dtype), torch.full((6,), 0.01, dtype=dtype))
    assert out.dtype == dtype


def test_inside_a_product():
    M = piazzi.Product(Scaled(piazzi.SE3(), SCALE6.to(D)), piazzi.Euclidean(2))
    x = M.join(pose(), torch.ones(2, dtype=D))
    delta = torch.arange(1, 9, dtype=D) * 0.01
    expected = M.join(piazzi.SE3().plus(pose(), SCALE6.to(D) * delta[:6]), torch.ones(2, dtype=D) + delta[6:])
    assert M.tangent_size(x) == 8
    assert torch.allclose(M.plus(x, delta), expected, atol=1e-14)


@pytest.mark.parametrize("scale", [0.0, -1.0, float("nan"), float("inf"), [1.0, 0.0], torch.ones(2, 2)])
def test_invalid_scales_are_rejected(scale):
    with pytest.raises(ValueError, match="scale must be"):
        Scaled(piazzi.Euclidean(2), scale)


def test_a_scale_of_the_wrong_length_is_rejected_when_used():
    M = Scaled(piazzi.SE3(), torch.ones(3))
    with pytest.raises(ValueError, match="3 entries"):
        M.plus(pose(), torch.zeros(6, dtype=D))


def registration_problem(dtype, seed=0):
    """Points about 100 units from the pivot, so that a radian moves them 100 times more than a unit of translation."""
    g = torch.Generator().manual_seed(seed)
    P = 100 * torch.randn(60, 3, generator=g, dtype=dtype)
    T_true = piazzi.se3_exp(torch.tensor([3.0, -2.0, 4.0, 0.05, -0.08, 0.04], dtype=dtype))
    Q = P @ T_true[:3, :3].T + T_true[:3, 3]

    def cost(T):
        return 0.5 * ((P @ T[:3, :3].T + T[:3, 3] - Q) ** 2).sum() / P.shape[0]

    def residual(T):
        return P @ T[:3, :3].T + T[:3, 3] - Q

    return cost, residual, T_true


@pytest.mark.parametrize(("dtype", "tol"), [(torch.float64, 1e-2), (torch.float32, 1e-2)])
def test_lbfgs_on_scaled_se3_needs_far_fewer_evaluations(dtype, tol):
    cost, _, T_true = registration_problem(dtype)
    x0 = torch.eye(4, dtype=dtype)
    runs = {}
    for name, M in {"plain": piazzi.SE3(), "scaled": Scaled(piazzi.SE3(), SCALE6.to(dtype))}.items():
        runs[name] = piazzi.minimize(cost, x0, "lbfgs", manifold=M, options={"max_iter": 500, "max_step": 1e3})
        assert runs[name].converged
        assert (runs[name].x - T_true).abs().max().item() < tol
    assert runs["scaled"].n_fun_grad <= 0.5 * runs["plain"].n_fun_grad


@pytest.mark.parametrize("method", ["lm", "gn", "dogleg"])
def test_least_squares_finds_the_same_solution_with_and_without_scaling(method):
    _, residual, T_true = registration_problem(D)
    x0 = torch.eye(4, dtype=D)
    for M in (piazzi.SE3(), Scaled(piazzi.SE3(), SCALE6.to(D))):
        kwargs = {} if method == "dogleg" else {"max_step": 1e3}
        res = piazzi.least_squares(residual, x0, method=method, manifold=M, max_iter=200, **kwargs)
        assert res.converged
        assert torch.allclose(res.x, T_true, atol=1e-6)


def test_finite_differences_step_in_the_scaled_coordinates():
    _, residual, T_true = registration_problem(torch.float32)
    M = Scaled(piazzi.SE3(), SCALE6.to(torch.float32))
    res = piazzi.least_squares(
        piazzi.finite_difference(residual, manifold=M), torch.eye(4), manifold=M, max_step=1e3, max_iter=100
    )
    assert res.converged
    assert torch.allclose(res.x, T_true, atol=1e-2)


# --- x_scale= -----------------------------------------------------------------------------------


def stretched_quadratic(x):
    return 0.5 * (1e4 * x[0] ** 2 + x[1] ** 2)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_x_scale_fixes_the_conditioning_of_a_plain_vector_problem(dtype):
    x0 = torch.tensor([1.0, 1.0], dtype=dtype)
    options = {"max_iter": 200, "max_step": 1e3}  # max_step is measured in the scaled coordinates
    plain = piazzi.minimize(stretched_quadratic, x0, "lbfgs", options=options)
    scaled = piazzi.minimize(stretched_quadratic, x0, "lbfgs", x_scale=[0.01, 1.0], options=options)
    assert scaled.converged and scaled.x.shape == x0.shape and scaled.x.dtype == dtype
    assert scaled.x.abs().max().item() < 1e-3
    assert scaled.n_fun_grad <= 0.5 * plain.n_fun_grad


def test_x_scale_is_the_same_as_wrapping_the_manifold_for_lbfgs_and_least_squares():
    cost, residual, _ = registration_problem(D)
    x0 = torch.eye(4, dtype=D)
    kw = {"max_iter": 500, "max_step": 1e3}
    a = piazzi.minimize(cost, x0, "lbfgs", manifold=piazzi.SE3(), x_scale=SCALE6.to(D), options=kw)
    b = piazzi.minimize(cost, x0, "lbfgs", manifold=Scaled(piazzi.SE3(), SCALE6.to(D)), options=kw)
    assert a.x.equal(b.x) and (a.n_fun_grad, a.n_fun, a.n_iter) == (b.n_fun_grad, b.n_fun, b.n_iter)
    a = piazzi.least_squares(residual, x0, manifold=piazzi.SE3(), x_scale=SCALE6.to(D), max_step=1e3)
    b = piazzi.least_squares(residual, x0, manifold=Scaled(piazzi.SE3(), SCALE6.to(D)), max_step=1e3)
    assert a.x.equal(b.x) and (a.n_system, a.n_fun, a.n_iter) == (b.n_system, b.n_fun, b.n_iter)


@pytest.mark.parametrize("method", ["lm", "gn", "dogleg"])
def test_least_squares_x_scale_solves_the_rescaled_problem(method):
    t = torch.linspace(0, 1, 30, dtype=D)
    y = 3.0 * torch.exp(-5.0 * t) + 40.0 * t

    def model(p):
        return p[0] * torch.exp(-p[1] * t) + p[2] * t - y

    s = torch.tensor([1.0, 1.0, 100.0], dtype=D)
    x0 = torch.tensor([1.0, 1.0, 10.0], dtype=D)
    scaled = piazzi.least_squares(model, x0, method=method, x_scale=s, max_iter=200)
    rescaled = piazzi.least_squares(lambda q: model(s * q), x0 / s, method=method, max_iter=200)
    assert scaled.converged
    assert torch.allclose(scaled.x, torch.tensor([3.0, 5.0, 40.0], dtype=D), atol=1e-5)
    assert torch.allclose(scaled.x, s * rescaled.x, rtol=1e-8)
    assert scaled.n_iter == rescaled.n_iter


def test_callbacks_and_the_objective_see_x_in_its_own_units():
    seen = []
    res = piazzi.minimize(
        lambda x: stretched_quadratic(x), torch.tensor([1.0, 1.0], dtype=D), "lbfgs", x_scale=[0.01, 1.0],
        callback=lambda info: seen.append(info.x.clone()),
    )  # fmt: skip
    assert torch.equal(seen[-1], res.x)
    assert seen[0].abs().max().item() <= 1.0  # the first step is of the size of x, not of y


@pytest.mark.parametrize(
    ("call", "match"),
    [
        (lambda: piazzi.least_squares(lambda x: x, torch.ones(2), method="trf", x_scale=2.0), "trf"),
        (
            lambda: piazzi.lbfgs(
                lambda x: x.sum(), torch.eye(4), manifold=piazzi.SE3(), x_scale=2.0, bounds=(0.0, 1.0)
            ),
            "bounds do not combine with a manifold",
        ),
        (lambda: piazzi.minimize(lambda x: x.sum(), torch.ones(2), torch.optim.Adam, x_scale=-1.0), "positive"),
        (lambda: piazzi.lbfgs(lambda x: x.sum(), torch.ones(2), x_scale=[1.0, 2.0, 3.0]), "3 entries"),
        (lambda: piazzi.lbfgs(lambda x: x.sum(), torch.ones(2), x_scale=-1.0), "positive"),
    ],
    ids=["trf", "bounds", "torch.optim", "wrong-length", "negative"],
)
def test_x_scale_errors(call, match):
    with pytest.raises(ValueError, match=match):
        call()


def test_finite_difference_takes_x_scale_like_a_scaled_manifold():
    _, residual, _ = registration_problem(torch.float32)
    M = Scaled(piazzi.SE3(), SCALE6.to(torch.float32))
    kw = {"max_step": 1e3, "max_iter": 100}
    a = piazzi.least_squares(
        piazzi.finite_difference(residual, manifold=piazzi.SE3(), x_scale=SCALE6),
        torch.eye(4), manifold=piazzi.SE3(), x_scale=SCALE6, **kw,
    )  # fmt: skip
    b = piazzi.least_squares(piazzi.finite_difference(residual, manifold=M), torch.eye(4), manifold=M, **kw)
    assert a.x.equal(b.x) and a.n_iter == b.n_iter
    # a plain vector problem: the step is eps in the scaled coordinates, not relative to abs(x)
    f = piazzi.finite_difference(lambda x: x**2, eps=1e-3, scheme="forward", x_scale=[10.0, 1.0])
    J = torch.func.jacfwd(f)(torch.tensor([1.0, 1.0], dtype=D))
    assert torch.allclose(J, torch.diag(torch.tensor([2.0, 2.0], dtype=D)), rtol=1e-2)


@pytest.mark.parametrize("method", ["lm", "dogleg"])
def test_x_scale_of_a_product_has_one_entry_per_tangent_coordinate_of_all_the_blocks(method):
    """A pose and a uniform scale factor (7 tangent coordinates): the pose gets (100, 1), the factor 0.01."""
    g = torch.Generator().manual_seed(0)
    P = 100 * torch.randn(60, 3, generator=g, dtype=D)
    T_true = piazzi.se3_exp(torch.tensor([3.0, -2.0, 4.0, 0.05, -0.08, 0.04], dtype=D))
    Q = 1.2 * (P @ T_true[:3, :3].T + T_true[:3, 3])
    M = piazzi.Product(piazzi.SE3(), piazzi.Euclidean(1))
    x0 = M.join(torch.eye(4, dtype=D), torch.ones(1, dtype=D))

    def fun(x):
        pose, factor = M.split(x)
        return factor * (P @ pose[:3, :3].T + pose[:3, 3]) - Q

    x_scale = torch.tensor([100.0] * 3 + [1.0] * 3 + [0.01], dtype=D)
    res = piazzi.least_squares(fun, x0, method=method, manifold=M, x_scale=x_scale, max_iter=200)
    pose, factor = M.split(res.x)
    assert res.converged
    assert torch.allclose(pose, T_true, atol=1e-5) and torch.allclose(factor, torch.tensor([1.2], dtype=D))
    with pytest.raises(ValueError, match="6 entries"):
        piazzi.least_squares(fun, x0, method=method, manifold=M, x_scale=SCALE6.to(D))


def test_the_scale_is_copied_not_aliased():
    sc = torch.tensor([1.0, 1.0], dtype=D)
    M = Scaled(piazzi.Euclidean(), sc)
    sc[0] = 100.0  # a later change of the caller's tensor must not change the scaling
    assert torch.equal(M.plus(torch.zeros(2, dtype=D), torch.ones(2, dtype=D)), torch.ones(2, dtype=D))


def test_python_number_scales_keep_float64_precision():
    M = Scaled(piazzi.Euclidean(), 0.1)
    assert M.plus(torch.zeros(1, dtype=D), torch.ones(1, dtype=D)).item() == 0.1  # not 0.10000000149 (float32)
    assert Scaled(piazzi.Euclidean(), 1e50).plus(torch.zeros(1, dtype=D), torch.ones(1, dtype=D)).item() == 1e50
    assert (
        Scaled(piazzi.Euclidean(), [1e-50, 2]).plus(torch.zeros(2, dtype=D), torch.ones(2, dtype=D))[0].item() == 1e-50
    )


def test_a_string_scale_other_than_jac_is_refused():
    with pytest.raises(ValueError, match="x_scale must be a number"):
        piazzi.least_squares(lambda x: x, torch.ones(2), x_scale="auto")
    with pytest.raises(ValueError, match="x_scale must be a number"):
        piazzi.lbfgs(torch.sum, torch.ones(2), x_scale="jac")  # no Jacobian: only the least-squares solvers have it


# x_scale="jac": the scale of SciPy's least_squares, from the Jacobian's column norms (#138)

T_DATA = torch.linspace(0, 1, 30, dtype=D)
Y_DATA = 2 * torch.exp(-3 * T_DATA) + 0.01 * torch.sin(40 * T_DATA)


def exponential(p, unit=None):
    """``p[0] * exp(-p[1] t) - y`` with the variables in units: ``p = x / unit``, so ``x = unit * p``."""
    q = p if unit is None else p * unit
    return q[0] * torch.exp(-q[1] * T_DATA) - Y_DATA


@pytest.mark.parametrize("method", ["lm", "gn", "dogleg"])
def test_jac_scale_matches_scipys_solution(method):
    scipy_optimize = pytest.importorskip("scipy.optimize")
    res = piazzi.least_squares(exponential, torch.tensor([1.0, 1.0], dtype=D), method=method, x_scale="jac")
    reference = scipy_optimize.least_squares(
        lambda p: exponential(torch.as_tensor(p)).numpy(), [1.0, 1.0], method="lm", x_scale="jac", xtol=1e-12
    )
    assert res.converged
    assert torch.allclose(res.x, torch.as_tensor(reference.x), atol=1e-6)


@pytest.mark.parametrize("method", ["lm", "gn", "dogleg"])
def test_jac_scale_makes_the_run_independent_of_the_units_of_the_variables(method):
    # With x = unit * p, the columns of J change by 1 / unit: the Jacobian scale undoes it, so the run takes the same
    # steps, in the same number of iterations and evaluations, whatever the units.
    runs = []
    for unit in (torch.ones(2, dtype=D), torch.tensor([1e4, 1e-3], dtype=D)):
        start = torch.tensor([1.0, 1.0], dtype=D) / unit
        res = piazzi.least_squares(lambda p, u=unit: exponential(p, u), start, method=method, x_scale="jac")
        assert res.converged
        runs.append((res.x * unit, res.n_iter, res.n_system, res.n_fun))
    assert runs[0][1:] == runs[1][1:]
    assert torch.allclose(runs[0][0], runs[1][0], rtol=1e-6)


def test_jac_scale_adds_no_evaluations():
    plain = piazzi.least_squares(exponential, torch.tensor([1.0, 1.0], dtype=D), x_scale=1.0)
    scaled = piazzi.least_squares(exponential, torch.tensor([1.0, 1.0], dtype=D), x_scale="jac")
    # A different path may take another iteration, but every evaluation is of a kind that the solver counts: one
    # system evaluation at x0, and one per accepted step, the rest value-only (``value_fun``).
    assert scaled.n_system == scaled.n_iter + 1
    assert plain.n_system == plain.n_iter + 1
    assert scaled.n_system <= plain.n_system + 1


def test_jacobian_scaled_manifold_only_grows_and_follows_the_point():
    class Model:  # the model at a point: only its diagonal is looked at
        def __init__(self, norms):
            self._d = torch.tensor(norms, dtype=D) ** 2

        def diag(self):
            return self._d

    M = piazzi._manifolds.JacobianScaled(piazzi.Euclidean())
    x0, x1, x2 = (torch.full((2,), v, dtype=D) for v in (0.0, 1.0, 2.0))
    step = torch.ones(2, dtype=D)
    # the first point: scale = 1 / norm, a zero column counting as 1
    assert torch.equal(M.observe(x0, Model([4.0, 0.0])), torch.tensor([0.25, 1.0], dtype=D))
    assert torch.equal(M.plus(x0, step), x0 + torch.tensor([0.25, 1.0], dtype=D))
    # a trial from x0 that is rejected: its scale is never used for a step from x0
    M.observe(x1, Model([8.0, 0.5]))  # grows the first, the second stays 1
    assert torch.equal(M.plus(x0, step), x0 + torch.tensor([0.25, 1.0], dtype=D))
    # a trial that is accepted: steps from it use its scale, which never shrinks
    assert torch.equal(M.plus(x1, step), x1 + torch.tensor([0.125, 1.0], dtype=D))
    M.observe(x2, Model([2.0, 3.0]))
    assert torch.equal(M.plus(x2, step), x2 + torch.tensor([0.125, 1 / 3], dtype=D))


def test_jacobian_scaled_manifold_keeps_the_current_point_through_many_trials():
    class Model:
        def __init__(self, norm):
            self._d = torch.full((2,), norm**2, dtype=D)

        def diag(self):
            return self._d

    M = piazzi._manifolds.JacobianScaled(piazzi.Euclidean())
    x0 = torch.zeros(2, dtype=D)
    step = torch.ones(2, dtype=D)
    M.observe(x0, Model(4.0))
    assert torch.equal(M.plus(x0, step), x0 + 0.25)  # the solver moves from x0 ...
    for k in range(1, 9):  # ... and evaluates many trials that it rejects (no value_fun), each with a larger scale
        M.observe(torch.full((2,), float(k), dtype=D), Model(4.0 * (k + 1)))
        assert torch.equal(M.plus(x0, step), x0 + 0.25)  # still the scale of x0, not that of the last trial
    # minus is a query: it does not move the reference of the next evaluation
    M.minus(torch.full((2,), 8.0, dtype=D), torch.full((2,), 8.0, dtype=D))
    assert torch.equal(M.observe(torch.full((2,), 9.0, dtype=D), Model(1.0)), torch.full((2,), 0.25, dtype=D))
    with pytest.raises(ValueError, match="not evaluated"):
        M.plus(torch.full((2,), 100.0, dtype=D), step)


def test_jac_scale_with_many_rejected_trials_and_no_value_fun():
    # least_squares_system has no value_fun unless given one, so every rejected trial is a full evaluation of the
    # system: a start that takes many of them in a row must still step in the coordinates of its current point.
    unit = torch.tensor([1e4, 1e-3], dtype=D)
    runs = []
    for u in (torch.ones(2, dtype=D), unit):
        streak = longest = 0

        def count(info):
            nonlocal streak, longest
            streak = 0 if info.accepted else streak + 1
            longest = max(longest, streak)

        system = piazzi.residual_model(lambda p, u=u: exponential(p, u))
        start = torch.tensor([0.1, 20.0], dtype=D) / u
        res = piazzi.least_squares_system(system, start, x_scale="jac", tau=1e-14, max_iter=200, callback=count)
        assert res.converged
        runs.append((res.x * u, res.n_iter, res.n_system, longest))
    assert runs[0][1:] == runs[1][1:]
    assert runs[0][3] >= 5  # more rejected trials in a row than the manifold remembers points
    assert torch.allclose(runs[0][0], runs[1][0], rtol=1e-6)


def test_jac_scale_on_a_manifold():
    _, residual, T_true = registration_problem(D)
    for method in ("lm", "gn", "dogleg"):
        res = piazzi.least_squares(
            residual, torch.eye(4, dtype=D), method=method, manifold=piazzi.SE3(), x_scale="jac", max_iter=200
        )
        assert res.converged, method
        assert torch.allclose(res.x, T_true, atol=1e-6), method


def test_jac_scale_with_least_squares_system_and_a_given_jacobian():
    unit = torch.tensor([1e4, 1e-3], dtype=D)

    def jac(p):
        return torch.autograd.functional.jacobian(lambda q: exponential(q, unit), p)

    start = torch.tensor([1.0, 1.0], dtype=D) / unit
    by_jac = piazzi.least_squares(lambda p: exponential(p, unit), start, x_scale="jac", jac=jac)
    by_autodiff = piazzi.least_squares(lambda p: exponential(p, unit), start, x_scale="jac")
    by_system = piazzi.least_squares_system(piazzi.residual_model(lambda p: exponential(p, unit)), start, x_scale="jac")
    for res in (by_jac, by_system):
        assert res.converged
        assert torch.allclose(res.x, by_autodiff.x, rtol=1e-8)
        assert res.n_iter == by_autodiff.n_iter


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"method": "trf"}, "not supported by method='trf'"),
        ({"method": "lm", "damping": "marquardt"}, "does not combine with damping='marquardt'"),
        ({"method": "gn", "damping": "marquardt"}, "does not combine with damping='marquardt'"),
        ({"method": "dogleg", "damping": "marquardt"}, "does not combine with damping='marquardt'"),
    ],
)
def test_jac_scale_refuses_what_it_does_not_define(kwargs, match):
    with pytest.raises(ValueError, match=match):
        piazzi.least_squares(exponential, torch.ones(2, dtype=D), x_scale="jac", **kwargs)


@NEEDS_CG  # a matrix-free model solves with CG by default
def test_jac_scale_refuses_a_matrix_free_model_without_a_diagonal():
    A = torch.tensor([[1.0, 0.0], [1.0, 1.0], [1.0, 2.0]], dtype=D)
    b = torch.tensor([1.0, 2.0, 2.5], dtype=D)

    def system(x):
        r = A @ x - b
        return piazzi.LocalQuadraticModel.from_operator(0.5 * r @ r, A.T @ r, lambda v: A.T @ (A @ v))

    with pytest.raises(ValueError, match="no diagonal"):
        piazzi.least_squares_system(system, torch.zeros(2, dtype=D), x_scale="jac")

    def with_diag(x):
        r = A @ x - b
        return piazzi.LocalQuadraticModel.from_operator(
            0.5 * r @ r, A.T @ r, lambda v: A.T @ (A @ v), diag=(A * A).sum(0)
        )

    res = piazzi.least_squares_system(with_diag, torch.zeros(2, dtype=D), x_scale="jac")
    assert res.converged
    assert torch.allclose(res.x, torch.tensor([1.0833, 0.75], dtype=D), atol=1e-3)


def test_gtol_is_measured_in_the_scaled_coordinates():
    """The gradient with respect to y = x / x_scale is x_scale times that with respect to x."""
    x0 = torch.tensor([1e-3, 1e-3], dtype=D)

    def fun(x):
        return 0.5 * (x**2).sum()

    assert piazzi.minimize(fun, x0, "lbfgs", options={"gtol": 1e-2}).n_iter == 0  # |g| = 1e-3 < gtol
    assert piazzi.minimize(fun, x0, "lbfgs", x_scale=100.0, options={"gtol": 1e-2}).n_iter >= 1  # |g_y| = 0.1


# x_scale with bounds (#114): the iterate stays in x, where the bounds are; the step, the gradient, the gaps to the
# bounds and the projected gradient are in the scaled coordinates.

ROSEN_BOUNDS = (torch.tensor([-math.inf, -math.inf], dtype=D), torch.tensor([math.inf, 0.5], dtype=D))
BOUNDED = {
    "lm": {"method": "lm"},
    "lm-no-line-search": {"method": "lm", "max_line_search_iter": 0},
    "gn": {"method": "gn"},
    "dogleg": {"method": "dogleg"},
    "dogleg-subspace": {"method": "dogleg", "dogleg_type": "subspace"},
    "dogleg-no-line-search": {"method": "dogleg", "max_line_search_iter": 0},
    "dogleg-box": {"method": "dogleg", "region": "box"},
    "lbfgs-armijo": {"line_search": "armijo"},
    "lbfgs-strong-wolfe": {"line_search": "strong_wolfe"},
    "lbfgs-hager-zhang": {"line_search": "hager_zhang"},
}


def rosenbrock_residuals(x):
    return torch.stack([10 * (x[1] - x[0] ** 2), 1 - x[0]])


def bounded_run(solver, fun, x0, bounds, **kwargs):
    options = BOUNDED[solver]
    if solver.startswith("lbfgs"):
        return piazzi.lbfgs(lambda x: fun(x).square().sum(), x0, bounds=bounds, **options, **kwargs)
    return piazzi.least_squares(fun, x0, bounds=bounds, **options, **kwargs)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("solver", list(BOUNDED))
def test_x_scale_with_bounds_takes_the_steps_of_the_rescaled_problem(solver, dtype):
    """With powers of two, x = s * y is exact: the run with x_scale=s and the run on y with the bounds divided by s are
    the same, step for step, down to the counts. The minimiser, (0.70856, 0.5), is on the bound."""
    s = torch.tensor([4.0, 0.25], dtype=dtype)
    x0 = torch.tensor([-1.2, 0.4], dtype=dtype)
    lb, ub = (b.to(dtype) for b in ROSEN_BOUNDS)
    # Gauss-Newton's default cap follows x / x_scale, so it is the same in both runs. The stall rule of L-BFGS (gtol
    # left at 0) weighs the gradient against max(abs(x), 1), which is not the same in y: in float32 it could end one
    # run an iteration before the other, on the same path, so L-BFGS stops on a gradient tolerance here.
    options = {"gtol": 1e-2 if dtype == torch.float32 else 1e-6} if solver.startswith("lbfgs") else {}
    scaled = bounded_run(solver, rosenbrock_residuals, x0, (lb, ub), x_scale=s, **options)
    rescaled = bounded_run(solver, lambda y: rosenbrock_residuals(s * y), x0 / s, (lb / s, ub / s), **options)
    assert scaled.converged, scaled.message
    assert torch.equal(scaled.x, s * rescaled.x)
    counts = ("n_iter", "n_fun_grad", "n_fun", "n_system")
    assert [getattr(scaled, c) for c in counts] == [getattr(rescaled, c) for c in counts]
    assert scaled.x[1].item() == 0.5  # on the bound exactly


@pytest.mark.parametrize("solver", list(BOUNDED))
def test_x_scale_with_bounds_keeps_iterates_in_the_box(solver):
    """A scale that is not a power of two: x + scale * step can round across a bound, and is clamped in x."""
    seen = []
    res = bounded_run(
        solver,
        rosenbrock_residuals,
        torch.tensor([-1.2, 0.4], dtype=D),
        ROSEN_BOUNDS,
        x_scale=torch.tensor([0.3, 7.0], dtype=D),
        callback=lambda info: seen.append(info.x.clone()),
    )
    assert res.converged, res.message
    assert res.x[1].item() == 0.5
    assert res.x[0].item() == pytest.approx(0.70856, abs=1e-4)
    assert all(bool((x[1] <= 0.5).all()) for x in seen)


@pytest.mark.parametrize("solver", ["lm", "gn", "dogleg", "dogleg-box"])
def test_jac_scale_with_bounds_makes_the_run_independent_of_the_units(solver):
    """As without bounds: with x = unit * p and the bounds in the same units, the run takes the same steps."""
    runs = []
    for unit in (torch.ones(2, dtype=D), torch.tensor([1e4, 1e-3], dtype=D)):
        start = torch.tensor([1.0, 1.0], dtype=D) / unit
        bounds = (torch.tensor([0.0, 0.0], dtype=D) / unit, torch.tensor([10.0, 1.5], dtype=D) / unit)
        res = piazzi.least_squares(
            lambda p, u=unit: exponential(p, u), start, bounds=bounds, x_scale="jac", **BOUNDED[solver]
        )
        assert res.converged, res.message
        runs.append((res.x * unit, res.n_iter, res.n_system, res.n_fun))
    assert runs[0][1:] == runs[1][1:]
    assert torch.allclose(runs[0][0], runs[1][0], rtol=1e-6)


def test_bounds_with_a_manifold_other_than_x_scale_are_refused():
    with pytest.raises(ValueError, match="bounds do not combine with a manifold"):
        piazzi.least_squares(
            lambda T: (T - torch.eye(4, dtype=D)).reshape(-1),
            torch.eye(4, dtype=D),
            method="dogleg",
            manifold=piazzi.SE3(),
            bounds=(-1.0, 1.0),
        )


@pytest.mark.parametrize("start", [(1.0, 1.0), (4.0, 0.2), (0.5, 9.0)])
def test_jac_scale_with_inactive_bounds_takes_the_unbounded_steps(start):
    """With infinite bounds and no line search, the bounded ellipsoid takes the unbounded steps, and so must the
    Jacobian scale: it only grows, from the point that each step starts from, which the bounded path records without
    retracting through the manifold."""
    x0 = torch.tensor(start, dtype=D)
    options = {"method": "dogleg", "x_scale": "jac", "max_line_search_iter": 0}
    free = piazzi.least_squares(exponential, x0, **options)
    bounded = piazzi.least_squares(exponential, x0, bounds=(-math.inf, math.inf), **options)
    assert free.converged and bounded.converged
    assert torch.equal(free.x, bounded.x)
    assert (free.n_iter, free.n_system, free.n_fun) == (bounded.n_iter, bounded.n_system, bounded.n_fun)


@pytest.mark.parametrize("solver", list(BOUNDED))
def test_bounds_with_plain_euclidean_vectors_take_the_steps_without_a_manifold(solver):
    """manifold=piazzi.Euclidean() is plain vectors: bounds take it, as they take x_scale, and nothing changes."""
    x0 = torch.tensor([-1.2, 0.4], dtype=D)
    plain = bounded_run(solver, rosenbrock_residuals, x0, ROSEN_BOUNDS)
    euclidean = bounded_run(solver, rosenbrock_residuals, x0, ROSEN_BOUNDS, manifold=piazzi.Euclidean())
    assert plain.converged, plain.message
    assert torch.equal(plain.x, euclidean.x)
    counts = ("n_iter", "n_fun_grad", "n_fun", "n_system")
    assert [getattr(plain, c) for c in counts] == [getattr(euclidean, c) for c in counts]


def test_line_search_arguments_point_dogleg_to_its_own_search():
    with pytest.raises(ValueError, match=r"need method='gn'.*max_line_search_iter"):
        piazzi.least_squares(rosenbrock_residuals, torch.zeros(2, dtype=D), method="dogleg", line_search="gll")
