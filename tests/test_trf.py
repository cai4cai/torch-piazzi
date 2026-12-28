"""Tests of :func:`piazzi.trf`, including tests ported from SciPy's ``test_least_squares.py``.

Ported (BSD-3-Clause; see ``problems.py`` for the licence): ``BoundsMixin`` (``test_inconsistent``,
``test_infeasible``, ``test_wrong_number``, ``test_inconsistent_shape``, ``test_in_bounds``,
``test_bounds_shape``), ``test_rosenbrock_bounds``, ``SparseMixin.test_with_bounds``,
``test_gh_18793_and_19351`` and ``test_gh_19103``. ``SciPy:`` in a docstring names the test.

Differences from SciPy: piazzi takes ``(loss, g, H)`` systems and has no ``jac`` argument, so the
``jac`` loops are dropped; ``tr_solver="lsmr"`` is ``"subspace"``; ``x_scale="jac"`` is
``damping="marquardt"``; the optimality measure SciPy returns as ``res.optimality`` is computed here from the
gradient; ``Bounds`` objects and ``res.active_mask`` do not exist in piazzi; and BroydenTridiagonal's random
bounds come from a ``torch.Generator``, not NumPy's.
"""

import importlib.util
import math

import pytest
import torch
from problems import fun_2d_trivial, fun_broyden_tridiagonal, fun_rosenbrock, fun_trivial

import piazzi
from piazzi._bounds import make_strictly_feasible
from piazzi._trf import _cl_scaling, _default_radius, _scale_inverse

INF = math.inf
CSR_BETA = pytest.mark.filterwarnings("ignore:Sparse CSR tensor support is in beta:UserWarning")
NEEDS_CG = pytest.mark.skipif(
    importlib.util.find_spec("torchsparsegradutils") is None, reason="needs torchsparsegradutils (piazzi[sparse])"
)


def t(*values):
    return torch.tensor(values, dtype=torch.float64)


def optimality(fun, x, lb, ub):
    """SciPy's optimality for ``trf``: the max-norm of the scaled gradient ``v * g``."""
    g = piazzi.residual_model(fun)(x).g
    v, _ = _cl_scaling(
        x,
        g,
        torch.as_tensor(lb, dtype=torch.float64).expand_as(x),
        torch.as_tensor(ub, dtype=torch.float64).expand_as(x),
    )
    return (v * g).abs().max().item()


def run(fun, x0, bounds=None, **kwargs):
    kwargs.setdefault("max_iter", 500)
    return piazzi.least_squares(fun, x0, method="trf", bounds=bounds, **kwargs)


# Argument checks.


def test_inconsistent():
    """SciPy: BoundsMixin.test_inconsistent."""
    with pytest.raises(ValueError, match="strictly less"):
        run(fun_trivial, t(2.0), (10.0, 0.0))


def test_infeasible():
    """SciPy: BoundsMixin.test_infeasible."""
    with pytest.raises(ValueError, match="infeasible"):
        run(fun_trivial, t(2.0), (3.0, 4.0))


def test_wrong_number():
    """SciPy: BoundsMixin.test_wrong_number."""
    with pytest.raises(ValueError, match="pair"):
        run(fun_trivial, t(2.0), (1.0, 2.0, 3.0))


def test_inconsistent_shape():
    """SciPy: BoundsMixin.test_inconsistent_shape. A bound is a scalar or has the shape of x0: no broadcasting."""
    with pytest.raises(ValueError, match="shape"):
        run(fun_trivial, t(2.0), (1.0, [2.0, 3.0]))
    with pytest.raises(ValueError, match="shape"):
        run(fun_rosenbrock, t(1.0, 2.0), (t(0.0), t(3.0, 4.0)))


def test_bounds_need_trf_and_no_manifold():
    """SciPy: test_bounds_not_supported (method='lm'). piazzi's lm and gn take bounds (#185), unlike SciPy's lm."""
    for method in ("lm", "gn"):
        res = piazzi.least_squares(fun_trivial, t(2.0), method=method, bounds=(-3.0, 3.0))
        if method == "lm":  # it reaches the singular minimiser of x^2 + 5, but ends on rejected steps there
            assert res.message == "too many rejected steps in a row"
        else:
            assert res.converged, res.message
        torch.testing.assert_close(res.x, t(0.0), rtol=0, atol=1e-4)
    # dogleg takes bounds in either region (#114), with plain vectors but not with a curved manifold.
    assert piazzi.least_squares(fun_trivial, t(2.0), method="dogleg", bounds=(-3.0, 3.0)).converged
    euclidean = piazzi.Euclidean()
    assert piazzi.least_squares(fun_trivial, t(2.0), method="dogleg", bounds=(-3.0, 3.0), manifold=euclidean).converged
    with pytest.raises(ValueError, match="manifold"):
        piazzi.least_squares(
            lambda R: (R - torch.eye(3, dtype=torch.float64)).reshape(-1),
            torch.eye(3, dtype=torch.float64),
            method="dogleg",
            bounds=(-3.0, 3.0),
            manifold=piazzi.SO3(),
        )
    with pytest.raises(ValueError, match="manifold"):
        run(fun_trivial, t(2.0), (-3.0, 3.0), manifold=piazzi.Euclidean())
    with pytest.raises(ValueError, match="tr_solver"):
        run(fun_trivial, t(2.0), tr_solver="best")


# Solutions in and on the bounds.


@pytest.mark.parametrize("tr_solver", ["exact", "subspace"])
def test_in_bounds(tr_solver):
    """SciPy: BoundsMixin.test_in_bounds (the solution is inside, then on the lower bound)."""
    res = run(fun_trivial, t(2.0), (-1.0, 3.0), tr_solver=tr_solver)
    assert torch.allclose(res.x, t(0.0), atol=1e-4) and -1 <= res.x.item() <= 3
    res = run(fun_trivial, t(2.0), (0.5, 3.0), tr_solver=tr_solver)
    assert torch.allclose(res.x, t(0.5), atol=1e-4) and 0.5 <= res.x.item() <= 3


@pytest.mark.parametrize("tr_solver", ["exact", "subspace"])
def test_bounds_shape(tr_solver):
    """SciPy: BoundsMixin.test_bounds_shape."""
    x0 = t(1.0, 1.0)
    run_ = lambda b: run(fun_2d_trivial, x0, b, tr_solver=tr_solver).x  # noqa: E731
    assert torch.allclose(run(fun_2d_trivial, x0, tr_solver=tr_solver).x, t(0.0, 0.0), atol=1e-6)
    assert torch.allclose(run_((0.5, t(2.0, 2.0))), t(0.5, 0.5))
    assert torch.allclose(run_((t(0.3, 0.2), 3.0)), t(0.3, 0.2))
    assert torch.allclose(run_((t(-1.0, 0.5), t(1.0, 3.0))), t(0.0, 0.5), atol=1e-5)


@pytest.mark.parametrize("damping", ["identity", "marquardt"])
@pytest.mark.parametrize("tr_solver", ["exact", "subspace"])
@pytest.mark.parametrize(
    ("x0", "lb", "ub"),
    [
        ([-2.0, 1.0], [-INF, -1.5], INF),
        ([2.0, 2.0], [-INF, 1.5], INF),
        ([-2.0, 2.0], [-INF, 1.5], INF),
        ([0.0, 2.0], [-INF, 1.5], [1.0, INF]),
        ([2.0, 2.0], [1.0, 1.5], [3.0, 3.0]),
        ([-1.2, 1.0], [-50.0, 0.0], [0.5, 100.0]),
    ],
)
def test_rosenbrock_bounds(x0, lb, ub, tr_solver, damping):
    """SciPy: test_rosenbrock_bounds (x_scale 'jac' is damping='marquardt')."""
    bounds = (torch.as_tensor(lb, dtype=torch.float64), torch.as_tensor(ub, dtype=torch.float64))
    bounds = tuple(b.expand(2).clone() if b.dim() == 0 else b for b in bounds)
    # SciPy's xtol is 1e-8: piazzi's step_tol (absolute, 1e-5 by default) is tightened to match.
    res = run(fun_rosenbrock, t(*x0), bounds, tr_solver=tr_solver, damping=damping, gtol=1e-8, step_tol=1e-10)
    assert optimality(fun_rosenbrock, res.x, *bounds) < 1e-5, res
    assert ((res.x > bounds[0]) & (res.x < bounds[1])).all()  # strictly feasible


def broyden_with_bounds(n=100, seed=123440):
    """SciPy's BroydenTridiagonal with random bounds around x0 = -1 (from a ``torch.Generator``)."""
    g = torch.Generator().manual_seed(seed)
    noise = lambda: 0.1 * torch.randn(n, generator=g, dtype=torch.float64)  # noqa: E731
    lb = torch.linspace(-2, -1.5, n, dtype=torch.float64) + noise()
    ub = torch.linspace(-0.8, 0.0, n, dtype=torch.float64) + noise()
    x0 = -torch.ones(n, dtype=torch.float64) + noise()
    return make_strictly_feasible(x0, lb, ub, rstep=1e-10), lb, ub


@pytest.mark.parametrize("which", ["lb", "ub", "both"])
@pytest.mark.parametrize("tr_solver", ["exact", "subspace"])
def test_with_bounds(which, tr_solver):
    """SciPy: SparseMixin.test_with_bounds (BroydenTridiagonal with a lower, an upper, or both bounds)."""
    x0, lb, ub = broyden_with_bounds()
    inf = torch.full_like(x0, INF)
    bounds = {"lb": (lb, inf), "ub": (-inf, ub), "both": (lb, ub)}[which]
    res = run(fun_broyden_tridiagonal, x0, bounds, tr_solver=tr_solver, gtol=1e-10, step_tol=1e-12)
    assert optimality(fun_broyden_tridiagonal, res.x, *bounds) < 1e-8, res.message
    assert ((res.x > bounds[0]) & (res.x < bounds[1])).all()


def test_gh_18793_and_19351():
    """SciPy: test_gh_18793_and_19351: a start next to the minimiser ends on the scaled gradient."""
    answer = 1e-12
    res = run(lambda x: (x - answer) ** 2, t(1.1e-12), (0.0, INF), gtol=1e-15)
    assert res.converged and res.message == "gradient below gtol"
    g = piazzi.residual_model(lambda x: (x - answer) ** 2)(res.x).g
    v, _ = _cl_scaling(res.x, g, t(0.0), t(INF))
    assert (v * g).abs().max() < 1e-15


def test_gh_19103():
    """SciPy: test_gh_19103: a start exactly on a bound is moved inside, and the run succeeds."""
    y = t(*([0.0] * 66 + [1, 0, 0, 0, 0, 0, 1, 1, 0, 0, 1, 1, 1, 1, 0, 0, 0, 1, 0, 0, 2, 1, 0, 3, 1, 6, 5, 0, 0, 2, 8]))
    y = torch.cat([y, t(4, 4, 6, 9, 7, 2, 7, 8, 2, 13, 9, 8, 11, 10, 13, 14, 19, 11, 15, 18, 26, 19, 32, 29)])
    y = torch.cat([y, t(28, 36, 32, 35, 36, 43, 52, 32, 58, 56, 52, 67, 53, 72, 88, 77, 95, 94, 84, 86, 101)])
    y = torch.cat([y, t(107, 108, 118, 96, 115, 138, 137)])
    xdata = torch.arange(y.numel(), dtype=torch.float64) * 0.1

    def exponential(p):
        a, b, x0 = p
        return a * torch.exp(b * (xdata - x0)) - y

    res = run(exponential, t(0.01, 1.0, 5.0), (t(0.01, 0.0, 0.0), t(INF, 10.0, 20.9)))
    assert res.converged, res.message
    assert (res.x > t(0.01, 0.0, 0.0)).all()


# trf's own behaviour.


@pytest.mark.parametrize("tr_solver", ["exact", "subspace"])
@pytest.mark.parametrize("damping", ["identity", "marquardt"])
def test_unbounded_rosenbrock_converges(tr_solver, damping):
    res = run(fun_rosenbrock, t(-1.2, 1.0), tr_solver=tr_solver, damping=damping)
    assert res.converged, res.message
    assert torch.allclose(res.x, torch.ones(2, dtype=torch.float64), atol=1e-6)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("tr_solver", ["exact", "subspace"])
@pytest.mark.parametrize("first_trial", ["system", "value"])
def test_trf_fits_a_pose_in_tangent_coordinates(dtype, tr_solver, first_trial):
    manifold = piazzi.SE3()
    x0 = torch.eye(4, dtype=dtype)
    target = manifold.plus(x0.flatten(), x0.new_tensor([0.2, -0.1, 0.3, 0.1, 0.05, -0.2])).reshape_as(x0)
    system_points, trial_points, infos = [], [], []

    def residual(x):
        assert x.shape == x0.shape and x.dtype == dtype
        return (x - target).flatten(), x

    model = piazzi.residual_model(residual, has_aux=True, manifold=manifold)

    def system(x):
        system_points.append(x.clone())
        return model(x)

    def value(x):
        trial_points.append(x.clone())
        return 0.5 * residual(x)[0].square().sum()

    options = {"manifold": manifold, "has_aux": True}
    result = piazzi.trf(
        system,
        x0,
        tr_solver=tr_solver,
        first_trial=first_trial,
        value_fun=value if first_trial == "value" else None,
        callback=infos.append,
        **options,
    )
    assert result.converged, result.message
    assert result.n_system == infos[-1].n_system == len(system_points)
    assert result.n_fun == infos[-1].n_fun == len(trial_points)
    assert all(info.x.shape == x0.shape for info in infos)
    torch.testing.assert_close(result.aux, result.x)
    tolerance = 2e-5 if dtype == torch.float32 else 1e-7
    for method in ("trf", "dogleg", "lm"):
        reference = piazzi.least_squares(residual, x0, method=method, **options)
        torch.testing.assert_close(reference.x, result.x, rtol=0, atol=tolerance)
    reference = piazzi.least_squares_system(model, x0, method="trf", **options)
    torch.testing.assert_close(reference.x, result.x, rtol=0, atol=tolerance)
    torch.testing.assert_close(result.x, target, rtol=0, atol=tolerance)


@pytest.mark.parametrize("full_trial_loss", [math.inf, math.nan, 3.0])
def test_trf_manifold_checks_the_full_loss_after_a_value_only_trial(full_trial_loss):
    x0 = t(2.0, 5.0)
    infos = []

    def system(x):
        loss = 0.5 * x[0].square() if torch.equal(x, x0) else x.new_tensor(full_trial_loss)
        return loss, x[:1], x.new_ones((1, 1))

    def callback(info):
        infos.append(info)
        return True

    result = piazzi.trf(
        system,
        x0,
        manifold=piazzi.Subset(2, [1]),
        value_fun=lambda x: 0.5 * x[0].square(),
        first_trial="value",
        callback=callback,
    )
    assert not result.converged and not infos[0].accepted
    assert result.message == "stopped by callback"
    assert (result.n_system, result.n_fun) == (infos[0].n_system, infos[0].n_fun) == (2, 1)
    torch.testing.assert_close(result.x, x0)
    assert result.fun.item() == 2.0


def test_trf_projects_x0_onto_the_manifold():
    """An x0 slightly off SE(3) is moved onto it, as by the other solvers, before the first evaluation."""
    manifold = piazzi.SE3()
    x0 = torch.eye(4, dtype=torch.float64)
    x0[:3, :3] *= 1.01
    seen = []

    def residual(x):
        seen.append(x.clone())
        return (x - x0).flatten()

    result = piazzi.least_squares(residual, x0, method="trf", manifold=manifold)
    eye = torch.eye(3, dtype=torch.float64)
    torch.testing.assert_close(seen[0][:3, :3].T @ seen[0][:3, :3], eye)
    torch.testing.assert_close(result.x[:3, :3].T @ result.x[:3, :3], eye)
    reference = piazzi.least_squares(residual, x0, method="dogleg", manifold=manifold)
    torch.testing.assert_close(result.x, reference.x)
    torch.testing.assert_close(result.fun, reference.fun)


@pytest.mark.parametrize(("ulps", "accepted"), [(4, True), (16, False)])
def test_trf_manifold_accepts_a_full_loss_within_rounding_noise(ulps, accepted):
    """value_fun measures a decrease; the system's loss may be higher by the rounding noise 8 eps |f|, not more."""
    x0 = t(2.0, 5.0)
    f0 = 0.5 * 2.0**2
    full_trial_loss = f0 * (1 + ulps * torch.finfo(torch.float64).eps)
    infos = []

    def system(x):
        loss = 0.5 * x[0].square() if torch.equal(x, x0) else x.new_tensor(full_trial_loss)
        return loss, x[:1], x.new_ones((1, 1))

    def callback(info):
        infos.append(info)
        return True

    result = piazzi.trf(
        system,
        x0,
        manifold=piazzi.Subset(2, [1]),
        value_fun=lambda x: 0.5 * x[0].square(),
        first_trial="value",
        callback=callback,
    )
    assert infos[0].accepted is accepted
    assert (result.n_system, result.n_fun) == (2, 1)
    assert result.fun.item() == (full_trial_loss if accepted else f0)


class _UnitStep(piazzi.Euclidean):
    """Any nonzero step moves each entry by exactly one, so a shrunk step lands on the point just rejected."""

    def plus(self, x, delta):
        return x + torch.sign(delta.reshape(x.shape))


def test_trf_manifold_does_not_evaluate_a_rejected_point_again():
    x0 = t(2.0)
    points = []

    def system(x):
        points.append(x.clone())
        loss = 0.5 * x.square().sum() if torch.equal(x, x0) else x.new_tensor(3.0)
        return loss, x.clone(), x.new_ones((1, 1))

    result = piazzi.trf(system, x0, manifold=_UnitStep(), max_rejections=5)
    assert result.message == "too many rejected steps in a row"
    assert result.n_iter == 5
    assert result.n_system == len(points) == 2  # x0 and the one trial point, x0 - 1
    torch.testing.assert_close(points[1], t(1.0))
    torch.testing.assert_close(result.x, x0)


@pytest.mark.parametrize("first_trial", ["system", "value"])
def test_trf_user_functions_and_callbacks_get_their_own_copy(first_trial):
    """A system, value_fun or callback that writes into its argument does not change the run."""

    def run(clobber):
        def system(x):
            out = piazzi.residual_model(fun_rosenbrock)(x)
            if clobber:
                x.add_(100.0)
            return out

        def value(x):
            loss = 0.5 * fun_rosenbrock(x).square().sum()
            if clobber:
                x.add_(100.0)
            return loss

        def callback(info):
            if clobber:
                info.x.add_(100.0)

        return piazzi.trf(
            system,
            t(2.0, 2.0),
            value_fun=value,
            first_trial=first_trial,
            callback=callback,
        )

    clean, clobbered = run(False), run(True)
    torch.testing.assert_close(clobbered.x, clean.x)
    assert (clobbered.n_iter, clobbered.n_system, clobbered.n_fun) == (clean.n_iter, clean.n_system, clean.n_fun)
    assert clean.converged


def test_trf_manifold_bounds_raise_before_evaluation():
    def system(_):
        pytest.fail("a manifold with bounds must be rejected before evaluation")

    with pytest.raises(ValueError, match="bounds with a manifold"):
        piazzi.trf(system, t(0.0), manifold=piazzi.Euclidean(), bounds=(-1.0, 1.0))


def test_exact_and_subspace_agree_on_a_bounded_fit():
    tt = torch.linspace(0, 1, 20, dtype=torch.float64)
    y = 2 * torch.exp(-3 * tt)

    def fun(p):
        return p[0] * torch.exp(-p[1] * tt) - y

    exact = run(fun, t(1.0, 1.0), (0.0, 2.5), tr_solver="exact")
    subspace = run(fun, t(1.0, 1.0), (0.0, 2.5), tr_solver="subspace")
    assert torch.allclose(exact.x, subspace.x, atol=1e-6)
    assert torch.allclose(exact.x, t(1.845071, 2.5), atol=1e-5)  # p[1] is held at its bound
    assert exact.x[1] < 2.5  # strictly inside


def test_counts_and_callback():
    infos = []
    res = run(fun_rosenbrock, t(-1.2, 1.0), callback=infos.append)
    assert infos[-1].n_system == res.n_system and infos[-1].n_fun == res.n_fun
    assert all(i.fun <= i.fun_start for i in infos if i.accepted)


def test_float32_bounded_fit_matches_float64_and_stays_inside():
    def fit(dtype):
        tt = torch.linspace(0, 4, 40, dtype=dtype)
        y = 2.5 * torch.exp(-1.3 * tt)
        bounds = (torch.tensor([0.0, 0.0], dtype=dtype), torch.tensor([2.0, 5.0], dtype=dtype))  # p[0] is capped
        return piazzi.least_squares(
            lambda p: p[0] * torch.exp(-p[1] * tt) - y,
            torch.tensor([1.0, 0.5], dtype=dtype),
            method="trf",
            bounds=bounds,
        )

    res, ref = fit(torch.float32), fit(torch.float64)
    assert res.converged and ref.converged, (res.message, ref.message)
    assert res.x.dtype == torch.float32 and 0 < res.x[0] < 2.0 and ref.x[0] < 2.0
    assert torch.allclose(res.x.double(), ref.x, atol=2e-3)


@pytest.mark.parametrize("name", ["ftol", "gtol", "xtol"])
def test_tolerances(name):
    full = run(fun_rosenbrock, t(-1.2, 1.0), (t(-50.0, -1.5), t(0.5, 100.0)), step_tol=1e-12)
    kwargs = {"ftol": 1e-1, "gtol": 1e-2, "xtol": 1e-2}
    res = run(fun_rosenbrock, t(-1.2, 1.0), (t(-50.0, -1.5), t(0.5, 100.0)), step_tol=1e-12, **{name: kwargs[name]})
    assert res.converged and res.n_iter <= full.n_iter
    assert (
        res.message
        == {
            "ftol": "function change below ftol",
            "gtol": "gradient below gtol",
            "xtol": "step below step_tol",
        }[name]
    )


def sparse_system(fun):
    dense = piazzi.residual_model(fun)

    def system(x):
        m = dense(x)
        return m.loss, m.g, m.H.to_sparse_coo()

    return system


def test_exact_solver_needs_a_dense_h():
    """The layout is only known once the system has been evaluated: the error comes after that one evaluation."""
    x0, lb, ub = broyden_with_bounds(20)
    system, calls = sparse_system(fun_broyden_tridiagonal), []

    def counted(x):
        calls.append(1)
        return system(x)

    with pytest.raises(ValueError, match="dense"):
        piazzi.trf(counted, x0, bounds=(lb, ub), tr_solver="exact")
    assert len(calls) == 1


@NEEDS_CG
@CSR_BETA
def test_sparse_h_with_the_subspace_solver_matches_the_dense_run():
    """The default solver for a sparse H is the subspace one, with conjugate gradients for the linear solves."""
    x0, lb, ub = broyden_with_bounds(30)
    dense = run(fun_broyden_tridiagonal, x0, (lb, ub), tr_solver="subspace", gtol=1e-8, step_tol=1e-10)
    sparse = piazzi.trf(
        sparse_system(fun_broyden_tridiagonal), x0, bounds=(lb, ub), gtol=1e-8, step_tol=1e-10, max_iter=500
    )
    assert sparse.converged, sparse.message
    assert torch.allclose(sparse.x, dense.x, atol=1e-4)
    assert ((sparse.x > lb) & (sparse.x < ub)).all()


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_start_on_a_bound_reaches_the_minimiser(dtype):
    """x0 on a bound is moved just inside it, so SciPy's initial radius is about 1e-10. In float32 the tiny first
    steps used to pass for a collapsed trust region ('predicted decrease below rounding noise', x = 1.9e-6)."""
    res = piazzi.least_squares(
        lambda p: p - torch.tensor([5.0], dtype=dtype),
        torch.tensor([0.0], dtype=dtype),
        method="trf",
        bounds=(0.0, 1.0),
    )
    assert res.converged, res.message
    assert res.x.item() > 0.999 and res.x.item() < 1.0


@pytest.mark.parametrize("bound", [1e30, 1e100, 1e300])
@pytest.mark.parametrize("tr_solver", ["exact", "subspace"])
def test_huge_finite_bounds(bound, tr_solver):
    """Bounds near the largest float used to overflow the scaling and divide by zero in More's solve."""
    res = run(lambda p: p - 5.0, t(0.5), (-bound, bound), tr_solver=tr_solver)
    assert res.converged, res.message
    assert torch.allclose(res.x, t(5.0), atol=1e-6)


def test_default_radius_follows_the_marquardt_scaling():
    """SciPy's initial radius is |x0 * scale_inv / sqrt(v)| with scale_inv the column norms: here sqrt(1e6)."""
    x, mc = t(1.0, 2.0), piazzi.LocalQuadraticModel(t(0.0)[0], t(1.0, -1.0), torch.diag(t(1e6, 4.0)))
    inf = t(-INF, -INF), t(INF, INF)
    identity, marquardt = _scale_inverse(mc.g, None), _scale_inverse(mc.g, mc.diag())
    assert _default_radius(x, mc.g, *inf, identity).item() == pytest.approx(math.sqrt(5.0))
    assert _default_radius(x, mc.g, *inf, marquardt).item() == pytest.approx(math.sqrt(1e6 + 16.0))
    assert _default_radius(t(0.0, 0.0), mc.g, *inf, marquardt).item() == 1.0


def test_a_singular_h_in_the_subspace_solver_does_not_crash():
    """Ceres's Gulf problem from a scaled start made the linear solve of the subspace solver singular, which raised
    LinAlgError instead of falling back to a ridged solve or the Cauchy step."""
    import piazzi.benchmark

    gulf = piazzi.benchmark.get_problem("mgh.pb11", bounded=True)
    for trial in (1, 2):
        res = run(gulf.fun, gulf.starts[trial], gulf.bounds, tr_solver="subspace", step_tol=1e-12, max_iter=1000)
        assert torch.isfinite(res.fun), res.message


def test_other_linear_solver_errors_are_not_swallowed():
    """Only a singular solve is retried: any other RuntimeError from a custom linear_solver propagates."""

    def failing(model, damping):
        raise RuntimeError("CUDA out of memory")

    with pytest.raises(RuntimeError, match="out of memory"):
        run(fun_rosenbrock, t(-1.2, 1.0), tr_solver="subspace", linear_solver=failing)


def test_the_exact_subproblem_fallback_is_finite_for_a_gradient_near_1e_163():
    """The steepest-descent fallback of the exact solver divided by ``gt.norm()``, which squares the entries: for a
    gradient near 1e-163 that is 0, so the step was NaN and ``select`` then divided by a zero norm
    (ZeroDivisionError). This is the end of a zero-residual run (MGH Box three-dimensional)."""
    from piazzi._trf import _solve_more

    lam = t(1e-3, 0.0655, 1.2329)
    gt = t(-1.5530e-163, 1.5530e-163, -6.8707e-163)
    radius = 1.5559e-161
    p, alpha = _solve_more(lam, torch.eye(3, dtype=torch.float64), gt, True, radius, None)
    assert alpha is None  # the root finding underflowed: the fallback ran
    assert torch.isfinite(p).all()
    assert torch.linalg.vector_norm(p / radius).item() == pytest.approx(1.0, rel=1e-12)  # p.norm() would underflow
    assert torch.dot(p, gt) < 0  # a descent direction


def test_a_zero_residual_run_that_drives_the_loss_to_underflow_does_not_raise():
    """MGH Box three-dimensional from its second start (0, 100, 200) perturbed by 1e-12 (start 120 of a seeded sweep,
    which crashed on PyTorch 2.15 and 2.16): the loss fell to 4e-323 and then 0, the gradient to 1e-163, and the run
    raised ZeroDivisionError. It now returns a finite result."""
    import piazzi.benchmark

    pb = piazzi.benchmark.get_problem("mgh.pb12")
    x0 = t(0.0, 100.00000000004943, 200.00000000030292)  # (0, 100, 200) times 1e-12 noise
    res = piazzi.least_squares(pb.fun, x0, method="trf", max_iter=1000)
    assert torch.isfinite(res.x).all() and torch.isfinite(res.fun), res.message


@pytest.mark.parametrize("tr_solver", ["exact", "subspace"])
def test_a_radius_below_1e_162_does_not_raise(tr_solver):
    """The subspace solver divided by ``radius**2``, which is 0.0 for a radius below about 1e-162 (and the exact
    solver's step norm underflowed to 0 there, collapsing the radius): ZeroDivisionError."""
    x0 = t(2.0, 3.0)
    res = piazzi.least_squares(
        lambda x: 0.1 * (x - 1.0), x0, method="trf", initial_radius=1e-170, tr_solver=tr_solver, max_iter=100
    )
    assert torch.isfinite(res.x).all() and torch.isfinite(res.fun), res.message


def quadratic(seed):
    """``0.5 x^T H x`` with a random ``H``, whose Gauss-Newton step from any ``x0`` is ``-x0``, as long as the default
    trust radius: rounding decides which is longer."""
    gen = torch.Generator().manual_seed(seed)
    n = 2 + seed % 5
    A = torch.randn(n + 3, n, generator=gen, dtype=torch.float64)
    return A.T @ A, torch.randn(n, generator=gen, dtype=torch.float64)


def test_a_newton_step_as_long_as_the_radius():
    """The root finding took the square root of a negative lower bound, complex, for about 1 start in 100."""
    for seed in range(300):
        H, x0 = quadratic(seed)
        res = piazzi.trf(lambda x, H=H: (0.5 * x @ H @ x, H @ x, H), x0)
        assert res.converged and res.x.abs().max() < 1e-10, seed


def test_the_root_finding_ends_at_a_newton_step_inside_the_region_up_to_rounding():
    from piazzi._trf import _more_root

    for p_norm in (1.0 - 1e-16, 1.0):
        search = _more_root(True, 1.0, 1.0, None)
        assert next(search) == 0.0
        with pytest.raises(StopIteration) as found:
            search.send((p_norm, 1.0))
        assert found.value.value == 0.0


@pytest.mark.parametrize("tr_solver", ["exact", "subspace"])
@pytest.mark.parametrize("dtype", [torch.float64, torch.float32])
def test_bounds_near_the_largest_float_are_infinite(dtype, tr_solver):
    """The scaled curvature overflowed, and its eigendecomposition raised."""
    gen = torch.Generator().manual_seed(5)
    A = torch.randn(7, 5, generator=gen, dtype=dtype)
    H, end = 10 * A.T @ A, 0.95 * torch.finfo(dtype).max

    def system(x):
        return 0.5 * (x - 1) @ H @ (x - 1), H @ (x - 1), H

    options = {"tr_solver": tr_solver, "solve_dtype": dtype, "step_tol": 1e-3}
    res = piazzi.trf(system, torch.zeros(5, dtype=dtype), bounds=(-end, end), **options)
    free = piazzi.trf(system, torch.zeros(5, dtype=dtype), **options)
    assert res.converged and res.n_iter == free.n_iter
    torch.testing.assert_close(res.x, free.x)


def test_no_reflected_step_where_its_square_underflows():
    from piazzi._trf import _reflected_range

    lo, hi = _reflected_range(0.5, 1.0, 0.0, 0.0, 0.0, 1e-170, 0.995)
    assert lo > hi


def test_a_value_only_trial_without_a_finite_system_is_rejected():
    """value_fun is finite where the system's loss is not: the run moved there and returned a loss of NaN. It now goes
    on as if value_fun had not been finite either."""

    def value(x):
        return 0.25 * (x**4).sum()

    def walled(x):
        return torch.where((x.abs() < 0.9).any(), torch.nan, value(x))

    def system(x):
        return walled(x), x**3, torch.diag(3 * x**2)

    res = piazzi.trf(system, t(-1.3), value_fun=value, first_trial="value")
    ordinary = piazzi.trf(system, t(-1.3), value_fun=walled, first_trial="value")
    assert torch.isfinite(res.fun) and -1.3 < res.x.item() <= -0.9
    assert torch.equal(res.x, ordinary.x) and (res.message, res.n_iter) == (ordinary.message, ordinary.n_iter)


@pytest.mark.parametrize("tr_solver", ["exact", "subspace"])
def test_far_bounds_with_a_large_curvature_in_float32(tr_solver):
    """The bounds alone are not far enough to overflow the scaled curvature: their product with H is, and its
    eigendecomposition raised."""
    gen = torch.Generator().manual_seed(5)
    A = torch.randn(5, 3, generator=gen)
    for size in (1.0, 1e18, 1e20):
        H = size * A.T @ A

        def system(x, H=H):
            return 0.5 * (x - 1) @ H @ (x - 1), H @ (x - 1), H

        options = {"tr_solver": tr_solver, "solve_dtype": torch.float32, "step_tol": 1e-3}
        for end in (1e15, 1e18, 1e19):
            res = piazzi.trf(system, torch.full((3,), 0.5), bounds=(-end, end), **options)
            assert res.converged, (size, end, res.message)
            torch.testing.assert_close(res.x, torch.ones(3), atol=1e-5, rtol=0)


@pytest.mark.parametrize("size", [1e22, 1e28])
@pytest.mark.parametrize("width", [1.0, 3.0])
def test_a_near_bound_counts_with_a_large_curvature_in_float32(size, width):
    """The cut-off for far bounds compared ``distance * H`` with the square root of the largest float, so that a large
    curvature made the bounds that hold the solution count as infinite, and the trust region collapsed far from it."""
    H = size * torch.eye(3)
    end = width * torch.tensor([2.0, 0.5, -1.0])

    def system(x):
        return 0.5 * (x - end) @ H @ (x - end), H @ (x - end), H

    x0 = width * torch.tensor([0.3, 0.6, 0.4])
    res = piazzi.trf(system, x0, bounds=(0.0, width), solve_dtype=torch.float32, step_tol=1e-3)
    assert res.converged, res.message
    torch.testing.assert_close(res.x, end.clamp(0.0, width), atol=1e-2 * width, rtol=0)


def bounded_quadratic(seed):
    """A quadratic of three variables, its minimiser (in or out of the box ``[-1, 1]``) and a start in the box."""
    gen = torch.Generator().manual_seed(seed)
    A = torch.randn(5, 3, generator=gen, dtype=torch.float64)
    H, end = A.T @ A, 2 * torch.randn(3, generator=gen, dtype=torch.float64)
    x0 = 1.8 * torch.rand(3, generator=gen, dtype=torch.float64) - 0.9
    return lambda x: (0.5 * (x - end) @ H @ (x - end), H @ (x - end), H), end, x0


@pytest.mark.parametrize("tr_solver", ["exact", "subspace"])
def test_a_radius_too_large_to_square(tr_solver):
    """The reflected step squared the radius, which raised an OverflowError; it is the run of a merely large radius."""
    for seed in range(20):
        system, _, x0 = bounded_quadratic(seed)
        runs = [
            piazzi.trf(system, x0, bounds=(-1.0, 1.0), tr_solver=tr_solver, initial_radius=radius)
            for radius in (1e10, 1e200, INF)
        ]
        for res in runs:
            assert res.converged, (seed, res.message)
            torch.testing.assert_close(res.x, runs[0].x, atol=1e-5, rtol=0)


def test_far_bounds_in_the_subspace_solver():
    """The polynomial of the subspace step squared numbers near 1e180, which raised an OverflowError."""
    for seed in range(20):
        system, end, x0 = bounded_quadratic(seed)
        res = piazzi.trf(system, 0.1 * x0, bounds=(-1e120, 1e120), tr_solver="subspace")
        assert res.converged, (seed, res.message)
        torch.testing.assert_close(res.x, end, atol=1e-5, rtol=0)


def test_no_reflected_step_that_nothing_limits():
    from piazzi._trf import _reflected_range

    lo, hi = _reflected_range(0.5, INF, 1.0, 0.0, 0.25, 1e200, 0.995)
    assert lo > hi
    assert _reflected_range(0.5, 2.0, 1.0, 0.0, 0.25, 1e200, 0.995) == pytest.approx((0.00125, 1.99))
