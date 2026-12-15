"""Tests of :func:`piazzi.dogleg` beyond the ported suites: counts, dtypes, odd curvature."""

import math

import pytest
import torch
from problems import fun_rosenbrock
from test_batched_least_squares import exponential_batch

import piazzi
from piazzi._dogleg import _box_step
from piazzi._tensors import flag, num


def exp_problem(dtype):
    t = torch.linspace(0, 4, 40, dtype=dtype)
    y = 2.5 * torch.exp(-1.3 * t)
    return (lambda th: th[0] * torch.exp(-th[1] * t) - y), torch.tensor([1.0, 0.5], dtype=dtype)


@pytest.mark.parametrize("dogleg_type", ["traditional", "subspace"])
@pytest.mark.parametrize("damping", ["identity", "marquardt"])
def test_rosenbrock_converges(dogleg_type, damping):
    res = piazzi.least_squares(
        fun_rosenbrock,
        torch.tensor([-1.2, 1.0], dtype=torch.float64),
        method="dogleg",
        dogleg_type=dogleg_type,
        damping=damping,
    )
    assert res.converged, res.message
    assert torch.allclose(res.x, torch.ones(2, dtype=torch.float64), atol=1e-6)


def test_counts_match_the_callback():
    fun, x0 = exp_problem(torch.float64)
    infos = []
    res = piazzi.least_squares(fun, x0, method="dogleg", callback=infos.append, initial_radius=0.1)
    assert res.converged, res.message
    assert infos[-1].n_system == res.n_system and infos[-1].n_fun == res.n_fun


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_box_dogleg_hits_the_rosenbrock_bound(dtype):
    scipy = pytest.importorskip("scipy.optimize")
    x0 = torch.tensor([-1.2, 1.0], dtype=dtype)
    ub = torch.tensor([0.8, math.inf], dtype=dtype)
    seen = []

    def residual(x):
        assert bool((x <= ub).all())
        seen.append(x.clone())
        return fun_rosenbrock(x)

    res = piazzi.least_squares(residual, x0, method="dogleg", region="box", bounds=(-math.inf, ub))
    ref = scipy.least_squares(
        lambda x: fun_rosenbrock(torch.from_numpy(x)).numpy(),
        x0.cpu().double().numpy(),
        bounds=(-math.inf, ub.cpu().double().numpy()),
        method="dogbox",
    )
    assert res.converged, res.message
    assert res.x[0] == ub[0]
    torch.testing.assert_close(res.x, x0.new_tensor(ref.x), atol=2e-5, rtol=0)
    assert len(seen) == res.n_system + res.n_fun


@pytest.mark.parametrize("first_trial", ["system", "value"])
def test_box_dogleg_float32_converges_when_the_full_prediction_is_below_noise(first_trial):
    generator = torch.Generator().manual_seed(1)
    matrix = torch.randn(12, 4, generator=generator)
    observations = torch.randn(12, generator=generator)
    x0 = torch.zeros(4)
    infos = []
    res = piazzi.least_squares(
        lambda x: matrix @ x.exp() - observations,
        x0,
        method="dogleg",
        region="box",
        bounds=(-2.0, 1.0),
        first_trial=first_trial,
        callback=infos.append,
    )
    assert res.converged, res.message
    assert res.n_system == infos[-1].n_system and res.n_fun == infos[-1].n_fun
    if first_trial == "value":
        assert res.n_system == 1 + sum(info.accepted for info in infos)


def test_box_step_uses_finite_segment_when_the_cauchy_ray_has_no_end():
    g = torch.tensor([1.0, 0.0])
    lower, upper = g.new_tensor([-math.inf, -math.inf]), g.new_tensor([math.inf, 1.0])
    step = _box_step(g, g.new_tensor([-0.5, 3.0]), math.inf, lower, upper)
    torch.testing.assert_close(step, g.new_tensor([-1.0 / 6.0, 1.0]))


def test_box_dogleg_stops_on_an_accepted_short_feasible_step_without_an_extra_trial():
    x0 = torch.zeros(1, dtype=torch.float64)
    res = piazzi.least_squares(
        lambda x: x - 5e-6,
        x0,
        method="dogleg",
        region="box",
        bounds=(-1.0, 1.0),
        first_trial="system",
    )
    assert res.converged and res.message == "step below step_tol"
    assert res.n_system == 2 and res.n_fun == 0


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"region": "unknown"}, "region must be"),
        ({"bounds": (-1.0, 1.0), "manifold": piazzi.Subset(2, [0])}, "bounds do not combine with a manifold"),
        ({"bounds": (-1.0, 1.0), "max_line_search_iter": -1}, "max_line_search_iter must be"),
        ({"bounds": (-1.0, 1.0), "max_line_search_iter": True}, "max_line_search_iter must be"),
        ({"region": "box", "bounds": (1.0, 2.0)}, "outside bounds"),
        ({"bounds": (1.0, 2.0)}, "outside bounds"),
        ({"region": "box", "dogleg_type": "subspace"}, "requires traditional"),
        ({"region": "box", "damping": "marquardt"}, "requires traditional"),
        ({"region": "box", "manifold": piazzi.Subset(2, [0])}, "requires traditional"),
    ],
)
def test_box_dogleg_rejects_incompatible_options(options, message):
    with pytest.raises(ValueError, match=message):
        piazzi.dogleg(lambda x: pytest.fail("invalid options evaluated the system"), torch.zeros(2), **options)


@pytest.mark.parametrize(
    "layout",
    [
        "dense",
        "coo",
        pytest.param(
            "csr", marks=pytest.mark.filterwarnings("ignore:Sparse CSR tensor support is in beta:UserWarning")
        ),
    ],
)
def test_box_dogleg_pins_fixed_and_active_coordinates(layout):
    """x[0] is fixed (lb == ub) and x[1] ends on its upper bound: the solver sees them pinned, at full size.

    Their rows and columns of H are zero but for the diagonal, and their entries of g are zero, so the step leaves them
    where they are; the size and the layout of H are those of the problem, as a structured solver needs.
    """
    dtype = torch.float64
    x0 = torch.tensor([0.0, 1.0, 0.0, 0.0], dtype=dtype)
    lower = x0.new_tensor([0.0, -math.inf, -math.inf, -math.inf])
    upper = x0.new_tensor([0.0, 4.0, math.inf, math.inf])
    j = x0.new_tensor([[1.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 1.0]])
    H = j.T @ j
    H = {"dense": lambda: H, "coo": H.to_sparse_coo, "csr": H.to_sparse_csr}[layout]()
    calls = []

    def system(x):
        calls.append(x.clone())
        r = j @ x - x.new_tensor([5.0, 2.0])
        return 0.5 * (r @ r), j.T @ r, H

    seen = []

    def solve(model, damping):
        assert model.H.layout == (torch.strided if layout == "dense" else torch.sparse_coo)
        assert model.g.numel() == x0.numel()
        dense_h = model.H.to_dense()
        pinned = (dense_h - torch.diag(dense_h.diagonal())).abs().sum(dim=1) == 0
        pinned &= model.g == 0
        assert bool(pinned[0])  # the fixed coordinate
        seen.append(int(pinned.sum()))
        dense = (
            model
            if layout == "dense"
            else piazzi.LocalQuadraticModel.from_normal(model.loss, model.g, model.H.to_dense())
        )
        return piazzi.dense_solver(dense, damping)

    res = piazzi.dogleg(system, x0, region="box", bounds=(lower, upper), linear_solver=solve)
    assert res.converged, res.message
    assert res.x[0] == lower[0] and res.x[1] == upper[1]
    torch.testing.assert_close(res.x[2:].sum(), x0.new_tensor(2.0))
    assert seen and len(calls) == res.n_system
    assert len({tuple(point.tolist()) for point in calls}) == len(calls)


@pytest.mark.parametrize("gap", [1e-15, 1e-7, 1e-6, 3e-6])
def test_box_dogleg_does_not_stop_at_a_bound_just_ahead(gap):
    """The dog-leg path stops at the first bound it meets: its length is no distance to the minimiser.

    From ``gap`` above the bound ``x[0] >= 0``, with the minimiser at ``[0, 5]``, the path ends after ``gap`` along
    ``x[0]``: judged on it, the run stopped as converged near ``[0, 5 * gap]``.
    """
    dtype = torch.float64
    target = torch.tensor([-1.0, 5.0], dtype=dtype)
    bounds = (torch.tensor([0.0, -math.inf], dtype=dtype), math.inf)
    x0 = torch.tensor([gap, 0.0], dtype=dtype)
    res = piazzi.least_squares(lambda x: x - target, x0, method="dogleg", region="box", bounds=bounds)
    assert res.converged, res.message
    torch.testing.assert_close(res.x, torch.tensor([0.0, 5.0], dtype=dtype), atol=1e-6, rtol=0)
    assert res.x[0] == 0.0


def test_box_dogleg_keeps_a_system_evaluation_within_rounding_of_value_fun():
    """A decrease that ``value_fun`` measures and the system, on another code path, rounds away is accepted.

    The loss is ``0.5 * (1 + (1e-5 * (x - 1))^2)``: the step from ``x = 1.001`` changes it by ``5e-17``, below the
    rounding of ``0.5``, so the system gives the same loss at both points, while ``value_fun`` (which rounds the
    other way) gives a decrease. Rejecting the trial then threw away the evaluation of the system (CI on Linux:
    ``n_system`` one more than the accepted steps plus one).
    """
    dtype = torch.float64
    slope = 1e-5

    def residuals(x):
        return torch.stack([torch.ones_like(x[0]), slope * (x[0] - 1.0)])

    def system(x):
        r = residuals(x)
        jac = torch.stack([torch.zeros_like(x), slope * torch.ones_like(x)])
        return 0.5 * (r @ r), jac.T @ r, jac.T @ jac

    def value_fun(x):
        r = residuals(x)
        return 0.5 * (r @ r) * (1.0 - 1e-15)

    infos = []
    res = piazzi.dogleg(
        system,
        torch.tensor([1.001], dtype=dtype),
        region="box",
        bounds=(-10.0, 10.0),
        value_fun=value_fun,
        first_trial="value",
        callback=infos.append,
    )
    assert res.converged, res.message
    assert res.n_system == 1 + sum(info.accepted for info in infos)
    assert res.fun.item() <= 0.5 * (1 + 8 * torch.finfo(dtype).eps)


def run_counts(first_trial):
    infos = []
    res = piazzi.least_squares(
        fun_rosenbrock,
        torch.tensor([-3.0, 2.0], dtype=torch.float64),
        method="dogleg",
        initial_radius=1e4,
        first_trial=first_trial,
        callback=infos.append,
    )
    return res, infos


def test_value_first_trial_never_wastes_a_system():
    # With value-only first trials every full system is evaluated at an accepted point.
    res, infos = run_counts("value")
    assert res.converged, res.message
    assert res.n_system == 1 + sum(i.accepted for i in infos[:-1]) + infos[-1].accepted


def test_system_first_trial_wastes_systems_on_rejections():
    res, infos = run_counts("system")
    assert res.converged, res.message
    assert res.n_system > 1 + sum(i.accepted for i in infos)  # a system at a rejected first trial


def test_auto_first_trial_beats_always_system_when_rejections_are_common():
    auto, _ = run_counts("auto")
    system, _ = run_counts("system")
    assert auto.converged and system.converged
    assert auto.n_system <= system.n_system


def test_a_rejected_trial_costs_no_linear_solve():
    # Rosenbrock from a huge radius: the full Gauss-Newton step is rejected, and the model is reused
    # for the smaller radii. The solves are counted by a custom linear solver.
    solves = []

    def counting(model, damping):
        solves.append(1)
        return piazzi.dense_solver(model, damping)

    infos = []
    res = piazzi.least_squares(
        fun_rosenbrock,
        torch.tensor([-3.0, 2.0], dtype=torch.float64),
        method="dogleg",
        linear_solver=counting,
        callback=infos.append,
        initial_radius=1e4,
    )
    assert res.converged, res.message
    accepted = sum(i.accepted for i in infos)
    assert len(infos) > accepted, "the huge radius should force at least one rejection"
    assert len(solves) <= accepted + 1  # at most one per linearisation, none per rejected trial


@pytest.mark.parametrize("damping", ["identity", "marquardt"])
def test_never_steps_uphill_with_an_indefinite_curvature(damping):
    # f = x^4 / 16 - x^2 / 2 per coordinate: negative curvature around 0, minima at +-sqrt(4).
    # H is a negative definite matrix at the start, so there is no Gauss-Newton descent step and
    # the Cauchy (steepest-descent) fallback has to make progress.
    def system(x):
        loss = (x**4 / 16 - x**2 / 2).sum()
        return loss, x**3 / 4 - x, torch.diag(0.75 * x**2 - 1.0)

    x0 = torch.tensor([0.1, -0.2], dtype=torch.float64)
    steps = []
    # With damping='marquardt' the scale was the square root of a negative diag(H): NaN, and the run never moved.
    res = piazzi.dogleg(system, x0, callback=steps.append, initial_radius=0.5, damping=damping)
    accepted = [i for i in steps if i.accepted]
    assert accepted
    assert all(i.fun <= i.fun_start for i in accepted)  # no accepted step goes uphill
    assert res.fun < system(x0)[0]
    assert torch.allclose(res.x.abs(), torch.full((2,), 2.0, dtype=torch.float64), atol=1e-3), res


def test_zero_gradient_and_non_finite_start():
    system = piazzi.residual_model(lambda x: x * 0.0 + 1.0)
    res = piazzi.dogleg(system, torch.zeros(2, dtype=torch.float64))
    assert res.converged and res.message == "gradient is zero"
    res = piazzi.least_squares(lambda x: x * math.nan, torch.ones(2, dtype=torch.float64), method="dogleg")
    assert not res.converged and "not finite" in res.message


@pytest.mark.parametrize("dogleg_type", ["traditional", "subspace"])
def test_float32_reports_convergence(dogleg_type):
    fun, x0 = exp_problem(torch.float32)
    res = piazzi.least_squares(fun, x0, method="dogleg", dogleg_type=dogleg_type)
    assert res.converged, res.message
    assert res.x.dtype == torch.float32
    assert torch.allclose(res.x, torch.tensor([2.5, 1.3]), atol=1e-4)


def test_objective_scale_does_not_matter():
    fun, x0 = exp_problem(torch.float64)
    ref = piazzi.least_squares(fun, x0, method="dogleg")
    scaled = piazzi.least_squares(lambda th: 1e-5 * fun(th), x0, method="dogleg")
    assert scaled.converged, scaled.message
    assert torch.allclose(ref.x, scaled.x, atol=1e-5)


def test_bad_arguments():
    system = piazzi.residual_model(lambda x: x)
    x0 = torch.ones(1, dtype=torch.float64)
    with pytest.raises(ValueError, match="dogleg_type"):
        piazzi.dogleg(system, x0, dogleg_type="exact")
    with pytest.raises(ValueError, match="damping"):
        piazzi.dogleg(system, x0, damping="x")
    with pytest.raises(ValueError, match="first_trial"):
        piazzi.dogleg(system, x0, first_trial="x")
    with pytest.raises(ValueError, match="radius"):
        piazzi.dogleg(system, x0, initial_radius=0.0)


@pytest.mark.parametrize("dogleg_type", ["traditional", "subspace"])
def test_singular_minimiser_ends_converged(dogleg_type):
    """``r = x^2 + 5`` has J = 0 at its minimiser x = 0: the Gauss-Newton step is no distance estimate there.

    The trust region collapses instead; the run used to end with "too many rejected steps in a row".
    """
    res = piazzi.least_squares(
        lambda x: x**2 + 5.0,
        torch.tensor([2.0], dtype=torch.float64),
        method="dogleg",
        dogleg_type=dogleg_type,
        step_tol=1e-8,
        max_iter=500,
    )
    assert res.converged, res.message
    assert res.x.abs().item() < 1e-6


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("dogleg_type", ["traditional", "subspace"])
def test_ridge_is_relative_to_each_diagonal_entry(dogleg_type, dtype):
    """Powell badly scaled (MGH 3) from its standard start: ``diag(H)`` spans about ``[1e8, 1e-2]``.

    A ridge of ``mu * mean(diag H)`` on every variable swamped the curvature of ``x[1]``, so every accepted
    Gauss-Newton step went a small fraction of the way: the run reached ``max_iter`` (1000 iterations) with 2.7
    correct digits. With ``mu * diag(H)``, as in Ceres, it solves the problem in a few dozen evaluations.
    """
    benchmark = pytest.importorskip("piazzi.benchmark")
    problem = benchmark.get_problem("mgh.pb3", dtype=dtype)
    res = piazzi.least_squares(problem.fun, problem.starts[0].clone(), method="dogleg", dogleg_type=dogleg_type)
    assert res.converged, res.message
    # Scored in float64 at the point found. Float32 resolves x[0] (about 1e-5) to about 7 digits, and the optimum is
    # a zero residual, so fewer digits of the cost are reachable than in float64.
    reference = benchmark.get_problem("mgh.pb3", dtype=torch.float64)
    cost = 0.5 * reference.fun(res.x.double()).square().sum().item()
    assert reference.log_relative_error(cost) >= (6 if dtype == torch.float64 else 4)
    assert res.n_system + res.n_fun <= 60


def test_ridge_cures_a_negative_diagonal_entry_of_an_indefinite_h():
    """A stiff convex variable next to one of negative curvature: ``H = diag(10, 0.75 x1^2 - 1)`` near ``x1 = 0``.

    A ridge of ``mu * diag(H)`` floored at a tiny value can never make the negative pivot positive, so every solve
    failed and the run fell back to Cauchy steps (22 evaluations of the system against 11 before the per-entry
    ridge). The mean magnitude of the diagonal, as the ridge of a negative entry, cures it once mu is raised.
    """

    def system(x):
        loss = 5 * x[0] ** 2 + x[1] ** 4 / 16 - x[1] ** 2 / 2
        g = torch.stack([10 * x[0], x[1] ** 3 / 4 - x[1]])
        return loss, g, torch.diag(torch.stack([torch.full_like(x[0], 10.0), 0.75 * x[1] ** 2 - 1.0]))

    res = piazzi.dogleg(system, torch.tensor([0.01, 0.1], dtype=torch.float64))
    assert res.converged, res.message
    torch.testing.assert_close(res.x, torch.tensor([0.0, 2.0], dtype=torch.float64), atol=1e-6, rtol=0)
    assert res.n_system <= 12


def test_box_dogleg_keeps_the_layout_for_a_schur_solver():
    """A fixed point coordinate in a bundle-adjustment-like problem, solved with schur_solver.

    Box mode used to drop the coordinates that do not move from H, so the eliminated part was no longer block diagonal
    with blocks of 3 and schur_solver raised. It now pins them in place, and agrees with a dense solve.
    """
    dtype = torch.float64
    generator = torch.Generator().manual_seed(0)
    n_cam, n_pt = 3, 5
    cam_idx = torch.arange(n_cam).repeat_interleave(n_pt)
    pt_idx = torch.arange(n_pt).repeat(n_cam)
    observations = torch.randn(len(cam_idx), 2, generator=generator, dtype=dtype)

    def residual(camera, point, observation):  # a scale and a 2-d offset per camera, a 3-d point per point
        return camera[0] * point[:2] / (1.0 + point[2] ** 2) + camera[1:] - observation

    blocks = piazzi.ResidualBlocks(
        residual,
        groups=[(piazzi.Euclidean(3), n_cam), (piazzi.Euclidean(3), n_pt)],
        index=[cam_idx, pt_idx],
        data=(observations,),
    )
    cameras = torch.tensor([1.0, 0.0, 0.0], dtype=dtype).repeat(n_cam)
    x0 = torch.cat([cameras, 0.1 * torch.randn(3 * n_pt, generator=generator, dtype=dtype)])
    lower, upper = torch.full_like(x0, -math.inf), torch.full_like(x0, math.inf)
    fixed = 3 * n_cam + 2  # the third coordinate of the first point, inside the eliminated part
    lower[fixed] = upper[fixed] = x0[fixed]
    options = {"method": "dogleg", "region": "box", "bounds": (lower, upper)}
    schur = piazzi.schur_solver(n_eliminate=3 * n_pt, block_size=3)
    # One iteration: the same step as a dense solve. Over more, rounding sends the two paths apart on this
    # ill-conditioned problem, without bounds too.
    res = piazzi.least_squares_system(blocks.system, x0, linear_solver=schur, max_iter=1, **options)
    dense = piazzi.least_squares_system(blocks.system, x0, linear_solver="dense", max_iter=1, **options)
    torch.testing.assert_close(res.x, dense.x)
    res = piazzi.least_squares_system(blocks.system, x0, linear_solver=schur, max_iter=5, **options)
    assert res.x[fixed] == x0[fixed]
    assert res.fun < blocks.system(x0).loss


def test_box_dogleg_reports_a_non_finite_start_as_the_ellipsoid_does():
    """A NaN in x0 is neither inside nor outside the bounds: it used to be reported as outside them."""
    x0 = torch.tensor([math.nan, 0.0], dtype=torch.float64)
    res = piazzi.least_squares(lambda x: x - 1.0, x0, method="dogleg", region="box", bounds=(-1.0, 2.0))
    assert not res.converged and res.message == "objective is not finite at x0"


def test_a_repeated_trial_at_a_float64_minimiser_does_not_exhaust_the_rejections():
    """At this minimiser the Gauss-Newton step (about 1e-9, inside the radius) raises the loss by a little more than
    its rounding noise and is rejected; every later trial was that point again, until max_rejections ended the run
    "too many rejected steps in a row", unconverged. The rejected trial is the Gauss-Newton step, below step_tol, and
    its loss changed within the model's prediction and the noise: the run converges there, with no more evaluations
    (found by the batched tests of #11)."""
    gen = torch.Generator().manual_seed(0)
    t = torch.linspace(0, 2, 24, dtype=torch.float64)
    true = torch.stack(
        [
            1 + torch.rand(64, generator=gen, dtype=torch.float64),
            0.5 + torch.rand(64, generator=gen, dtype=torch.float64),
        ]
    )
    y = true[0][:, None] * torch.exp(-true[1][:, None] * t) + 0.01 * torch.randn(
        64, 24, generator=gen, dtype=torch.float64
    )
    y1 = y[1]

    def jac(p):
        decay = torch.exp(-p[1] * t)
        return torch.stack((decay, -p[0] * t * decay), dim=-1)

    res = piazzi.least_squares(
        lambda p: p[0] * torch.exp(-p[1] * t) - y1, torch.ones(2, dtype=torch.float64), jac=jac, method="dogleg"
    )
    assert (res.converged, res.message) == (True, "step below step_tol")
    assert res.n_system + res.n_fun == 7  # as before the fix: no evaluation is added


def test_a_rejected_gauss_newton_trial_ends_the_run_with_marquardt_damping_too():
    """The rule of the test above told the Gauss-Newton trial by comparing tensors, and with Marquardt damping the step
    is (d * scale) / scale, which need not equal d to the last bit: from the minimiser of that fit with its variables
    rescaled, the rule did not fire and the run ended "too many rejected steps in a row" (16 of 120 rescalings tried).
    The strategy now records that its step is the Gauss-Newton step."""
    gen = torch.Generator().manual_seed(0)
    t = torch.linspace(0, 2, 24, dtype=torch.float64)
    true = torch.stack(
        [
            1 + torch.rand(64, generator=gen, dtype=torch.float64),
            0.5 + torch.rand(64, generator=gen, dtype=torch.float64),
        ]
    )
    y = true[0][:, None] * torch.exp(-true[1][:, None] * t) + 0.01 * torch.randn(
        64, 24, generator=gen, dtype=torch.float64
    )
    y1 = y[1]
    c = torch.tensor([1.0 + 0.137 * 9, 1.0], dtype=torch.float64)
    x_min = torch.tensor([1.70354742668032, 0.65001806040978], dtype=torch.float64) / c
    res = piazzi.least_squares(
        lambda q: (q[0] * c[0]) * torch.exp(-(q[1] * c[1]) * t) - y1, x_min, method="dogleg", damping="marquardt"
    )
    assert (res.converged, res.message) == (True, "step below step_tol")
    assert res.n_system + res.n_fun == 2


def exponential_float64_minimiser(t, y):
    """The minimisers of the fits of ``exponential_batch``, in float64, and their loss."""
    t, y = t[0].double(), y.double()

    def fun(p, y):
        return p[:, :1] * torch.exp(-p[:, 1:] * t) - y

    res = piazzi.least_squares_batched(fun, torch.ones(len(y), 2, dtype=torch.float64), args=(y,), method="lm")
    assert bool(res.converged.all())
    return res.x, lambda x: 0.5 * (fun(x.double(), y) ** 2).sum(-1)


@pytest.mark.parametrize("seed", [18, 84, 116, 183])
def test_a_rejected_gauss_newton_step_inside_the_radius_is_not_tried_again(seed):
    """In float32 the loss of these fits is rounded far beyond ``8 * eps * |loss|`` (by up to 90 eps |loss|: each
    residual cancels two terms of order 1 down to 0.01), so near the minimiser it cannot tell the Gauss-Newton step,
    about 2e-5 and inside the radius, from x: the step was rejected, and every halving of the radius left that step
    the trial again, a repeat that counted as a rejection. 16 of the 20 rejections allowed went on it, and the run ended
    "too many rejected steps in a row", unconverged, at the minimiser (9 of the first 512 fits; 31 of 2,048 batched on
    the CPU and 30 on MPS). The radius now falls below the rejected step at once, to the trial that the halvings would
    have reached, so the rejections go to new points and the collapsed trust region ends the run."""
    _, (t, y) = exponential_batch(2048, dtype=torch.float32)
    x_min, loss64 = exponential_float64_minimiser(t, y[seed : seed + 1])
    t, ys = t[0], y[seed]

    def jac(p):
        decay = torch.exp(-p[1] * t)
        return torch.stack((decay, -p[0] * t * decay), dim=-1)

    rejected = []
    res = piazzi.least_squares(
        lambda p: p[0] * torch.exp(-p[1] * t) - ys,
        torch.ones(2),
        jac=jac,
        method="dogleg",
        callback=lambda info: rejected.append(not info.accepted),
    )
    assert res.converged, res.message
    assert sum(rejected) < 12
    excess = (loss64(res.x[None]) - loss64(x_min)) / loss64(x_min)
    assert float(excess) < 1e-5 and float((res.x.double() - x_min[0]).abs().max()) < 1e-4


def test_radius_after_reject_skips_the_repeats_of_a_step_inside():
    """The radius after a rejection is the first halving below a step inside the region (any number of halvings), and
    a single halving for a step on the boundary; the floats of a single run and the tensors of the phases agree to the
    last bit."""
    from piazzi._dogleg import radius_after_reject

    gen = torch.Generator().manual_seed(0)
    radius = torch.ldexp(torch.rand(4000, generator=gen, dtype=torch.float64) + 0.5, torch.randint(-40, 10, (4000,)))
    ratio = torch.ldexp(torch.ones(4000, dtype=torch.float64), -torch.randint(0, 45, (4000,)))
    jitter = torch.tensor([1.0, 1 + 2.0**-52, 1 - 2.0**-53, 0.7, 1.3], dtype=torch.float64)
    step = radius * ratio * jitter[torch.randint(0, 5, (4000,), generator=gen)]
    inside = torch.rand(4000, generator=gen) < 0.8
    out = radius_after_reject(radius, inside, step)
    for r, i, s, o in zip(radius.tolist(), inside.tolist(), step.tolist(), out.tolist(), strict=True):
        halved = r * 0.5
        while i and halved >= s:
            halved *= 0.5
        assert o == halved == float(radius_after_reject(num(r), flag(i), num(s)))
    # An infinite radius, which no halving brings below a step inside, starts from the step's norm.
    infinite = radius_after_reject(torch.tensor([math.inf, math.inf], dtype=torch.float64), torch.tensor([True, False]),
                                   torch.tensor([1e-3, 1e-3], dtype=torch.float64))  # fmt: skip
    assert (
        infinite.tolist()
        == [5e-4, math.inf]
        == [float(radius_after_reject(num(math.inf), flag(i), num(1e-3))) for i in (True, False)]
    )


@pytest.mark.parametrize("vectorised", [None, False, True])
def test_a_rejected_gauss_newton_step_inside_an_infinite_radius_ends(vectorised):
    """With an infinite radius every Gauss-Newton step is inside it, and halving it never brings it below the step: the
    first rejected one hung the run (single, and batched in either mode). ``atan(x)`` from 3 rejects its first one,
    which overshoots to -9.5. The radius starts from the step's norm."""
    x0 = torch.tensor([[3.0], [2.5], [-3.0]], dtype=torch.float64)
    options = {"method": "dogleg", "initial_radius": math.inf, "max_radius": math.inf}
    if vectorised is None:
        for start in x0:
            rejected = []
            record = lambda info, rejected=rejected: rejected.append(not info.accepted)  # noqa: E731
            res = piazzi.least_squares(torch.atan, start, callback=record, **options)
            assert res.converged and abs(res.x.item()) < 1e-6 and rejected[0], res.message
    else:
        res = piazzi.least_squares_batched(torch.atan, x0, vectorised=vectorised, **options)
        assert bool(res.converged.all()) and float(res.x.abs().max()) < 1e-6, res.message


@pytest.mark.slow
@pytest.mark.parametrize("vectorised", [False, True])
@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "mps", marks=pytest.mark.skipif(not torch.backends.mps.is_available(), reason="mps is not available")
        ),
    ],
)
def test_float32_exponential_sweep_converges(device, vectorised):
    """The rate behind the test above: of these 2,048 fits batched, 31 ended unconverged at the minimiser on the CPU
    (macOS arm64) and 30 on MPS, in either mode (a few seconds). Every run must converge, at the minimiser."""
    _, (t, y) = exponential_batch(2048, dtype=torch.float32)
    x_min, loss64 = exponential_float64_minimiser(t, y)
    td, yd = t[0].to(device), y.to(device)

    def fun(p, y):
        return p[:, :1] * torch.exp(-p[:, 1:] * td) - y

    def jac(p, y):
        decay = torch.exp(-p[:, 1:] * td)
        return torch.stack((decay, -p[:, :1] * td * decay), dim=-1)

    x0 = torch.ones(len(y), 2, device=device)
    res = piazzi.least_squares_batched(fun, x0, jac=jac, args=(yd,), method="dogleg", vectorised=vectorised)
    x = res.x.cpu()
    excess = (loss64(x) - loss64(x_min)) / loss64(x_min)
    failed = ~res.converged.cpu() | (excess > 1e-5) | ((x.double() - x_min).abs().amax(-1) > 1e-4)
    assert not bool(failed.any()), [(i, res.message[i]) for i in failed.nonzero()[:, 0].tolist()]


# The settings of the NIST benchmark's dog-leg (piazzi.benchmark._runner.nist_solvers).
NIST_DOGLEG = {"method": "dogleg", "step_tol": 1e-8, "ftol": 1e-14, "damping": "marquardt", "max_iter": 2000}


@pytest.mark.parametrize("name", ["Lanczos2", "MGH10"])
def test_a_rise_that_does_not_shrink_with_the_step_ends_the_run_at_its_minimiser(name):
    """From the second NIST start, these float64 runs reached the certified minimum (7 digits of the cost) and then
    rejected twenty trials in a row, unconverged (macOS arm64): the loss is rounded far beyond ``8 * eps * |loss|`` (on
    Lanczos2, steps of 1e-15 change a loss of 1.1e-11 by 1e-21, against a bound of 2e-26), so neither the
    Gauss-Newton step's prediction nor a collapsed trust region comes below that bound. Along the Cauchy ray the rise
    of a trial does not shrink with its step, as no smooth loss's would: the rejected trials measure the rounding, and
    the Gauss-Newton step's predicted decrease is below it. Which verdict ends the run depends on the platform's
    rounding (on Linux x86-64 a step below step_tol comes first), but the run must converge at the minimum."""
    from piazzi.benchmark import get_problem

    problem = get_problem(f"nist.strd.{name}")
    res = piazzi.least_squares(problem.fun, problem.starts[1].to(torch.float64), **NIST_DOGLEG)
    assert res.converged, res.message
    assert abs(res.fun.item() - problem.optimal_cost) <= 1e-6 * problem.optimal_cost


def test_the_rounding_is_measured_only_from_rises_that_no_quadratic_along_the_ray_gives():
    """Two samples along the Cauchy ray measure the rounding only when the shorter step's rise per unit length at least
    doubled: never for a quadratic ``a t + c t^2 / 2`` with ``a < 0``, whatever its curvature, nor for a kink (a rise
    linear in ``t``); rises of one size at half the length do, and measure it. A trial that is not a sample leaves
    the measure as it was, and the floats of a single run and the tensors of the phases agree."""
    from piazzi._stopping import NO_MEASURE, noise_after_rejection

    def after(measure, t, rise, cut=True, step_max=1e-9, pred=0.0, noise=0.0):
        """The measure after a trial of scaled length t whose loss rose by rise (from 0), in both forms, which agree."""
        zero_d = lambda v: flag(v) if isinstance(v, bool) else num(v)  # noqa: E731
        single = tuple(
            float(v)
            for v in noise_after_rejection(
                tuple(map(zero_d, measure)), zero_d(cut), zero_d(t), zero_d(step_max), 1e-8, zero_d(pred),
                zero_d(rise), zero_d(0.0), zero_d(noise),
            )
        )  # fmt: skip
        as_tensor = lambda v: torch.tensor([v], dtype=torch.bool if isinstance(v, bool) else torch.float64)  # noqa: E731
        batch = noise_after_rejection(
            tuple(map(as_tensor, measure)), as_tensor(cut), as_tensor(t), as_tensor(step_max), 1e-8, pred,
            as_tensor(rise), 0.0, noise,
        )  # fmt: skip
        assert single == tuple(v.item() for v in batch)
        return single

    gen = torch.Generator().manual_seed(0)
    confirmed = 0
    for _ in range(2000):
        a = -torch.rand(1, generator=gen).item() * 10.0 ** torch.randint(-12, 0, (1,), generator=gen).item()
        c = torch.rand(1, generator=gen).item() * 10.0 ** torch.randint(-4, 8, (1,), generator=gen).item()
        t1 = 10.0 ** -torch.randint(1, 12, (1,), generator=gen).item()
        t2 = t1 * torch.rand(1, generator=gen).item()
        phi1, phi2 = a * t1 + c * t1**2 / 2, a * t2 + c * t2**2 / 2
        if phi1 > 0 and phi2 > 0:
            confirmed += 1
            assert after(after(NO_MEASURE, t1, phi1), t2, phi2)[0] == 0.0  # a quadratic: no measure
        rise = 1 + torch.rand(1, generator=gen).item()
        assert after(after(NO_MEASURE, t1, rise), t1 / 2, rise) == (rise, t1 / 2, rise)  # rounding: measured
        assert after(after(NO_MEASURE, t1, rise), t1 / 2, rise / 2)[0] == 0.0  # a kink: not
    assert confirmed > 100
    # Not a sample, so no change: not a cut, a step not below step_tol, a prediction or a rise not beyond the noise, a
    # non-finite loss. A sample longer than the last replaces it, and measures nothing.
    measure = after(NO_MEASURE, 1e-6, 3.0)
    for options in ({"cut": False}, {"step_max": 1e-3}, {"pred": 2.0, "noise": 1.0}, {"noise": 3.0}):
        assert after(measure, 1e-7, 3.0, **options) == measure
    assert after(measure, 1e-7, math.inf) == measure
    assert after(measure, 1e-5, 3.0) == (0.0, 1e-5, 3.0)
