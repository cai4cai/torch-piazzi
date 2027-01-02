"""A linear solver that fails never crashes a solver and never gets a non-finite point accepted.

The built-in solvers regularise their step with the damping, so a failed solve is rare, but a custom ``linear_solver``
(or LSMR or CG stopped early) can return a non-finite, huge or null step. Every solver must reject such a step and
carry on from the point it has, as it does for a step that raises the loss.
"""

import importlib.util
import math
from itertools import pairwise

import pytest
import torch

import piazzi
from piazzi.benchmark import get_problem

METHODS = ["lm", "gn", "dogleg", "trf"]
NEEDS_LSMR = pytest.mark.skipif(
    importlib.util.find_spec("torchsparsegradutils") is None, reason='lsmr_solver needs the "sparse" extra'
)


def exp_problem():
    t = torch.linspace(0, 4, 30, dtype=torch.float64)
    y = 2.5 * torch.exp(-1.3 * t) + 0.01 * torch.sin(7 * t)
    return (lambda th: th[0] * torch.exp(-th[1] * t) - y), torch.tensor([1.0, 0.5], dtype=torch.float64)


def failing(kind):
    """The dense solver, except that it fails the way ``kind`` says."""
    calls = [0]

    def solver(model, damping):
        calls[0] += 1
        d = piazzi.dense_solver(model, damping)
        if kind == "nan" or (kind == "first_nan" and calls[0] == 1) or (kind == "every_other_nan" and calls[0] % 2):
            return torch.full_like(d, float("nan"))
        if kind == "inf":
            return torch.full_like(d, float("inf"))
        if kind == "huge":
            return d * 1e300
        if kind == "zero":
            return torch.zeros_like(d)
        return d

    return solver


def run(method, solver, **kwargs):
    fun, x0 = exp_problem()
    options = {"tr_solver": "subspace"} if method == "trf" else {}
    res = piazzi.least_squares(fun, x0, method=method, linear_solver=solver, max_iter=60, **options, **kwargs)
    f0 = 0.5 * (fun(x0) ** 2).sum()
    return res, f0


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("kind", ["nan", "inf", "huge", "zero", "first_nan", "every_other_nan"])
def test_a_failing_linear_solver_leaves_a_finite_point_that_is_no_worse(method, kind):
    res, f0 = run(method, failing(kind))
    assert torch.isfinite(res.x).all() and torch.isfinite(res.fun)
    # Monotone: whatever the solver returned, no step went uphill (f0 is summed differently from the cost, so the
    # comparison has the rounding of that).
    assert res.fun <= f0 * (1 + 1e-12)


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("kind", ["first_nan", "every_other_nan"])
def test_an_intermittent_failure_does_not_stop_the_run_from_converging(method, kind):
    good, _ = run(method, None)
    res, _ = run(method, failing(kind))
    assert res.converged, res.message
    torch.testing.assert_close(res.x, good.x, rtol=1e-6, atol=1e-8)


@pytest.mark.parametrize("kind", ["nan", "inf"])
def test_levenberg_marquardt_gives_up_on_a_solver_that_always_fails(kind):
    res, f0 = run("lm", failing(kind))
    assert not res.converged and res.message == "too many rejected steps in a row"
    torch.testing.assert_close(res.fun, f0, rtol=1e-12, atol=0)  # it never left the start


@pytest.mark.parametrize("max_step", [1.0, math.inf])
@pytest.mark.parametrize("batched", [False, True])
def test_gauss_newton_takes_an_infinite_step_for_a_failed_solve(max_step, batched):
    # Without a cap, inf / inf made the cap's factor NaN and the infinite step was tried: the line search ran to its
    # end and failed at the start, where a failed solve falls back to the gradient.
    x0 = torch.tensor([1.0, 2.0], dtype=torch.float64)
    options = {"method": "gn", "max_step": max_step, "max_iter": 5}
    if batched:  # the phases solve with torch: H is subnormal, so H^-1 g overflows

        def system(x):
            H = 1e-320 * torch.eye(2, dtype=x.dtype).expand(len(x), 2, 2)
            return torch.exp(-x).sum(-1), -torch.exp(-x), H

        res = piazzi.least_squares_system_batched(system, x0.repeat(3, 1), gn_ridge=0.0, **options)
        assert list(res.message) == ["max_iter reached"] * 3
    else:
        res = piazzi.least_squares(lambda x: torch.exp(-x), x0, linear_solver=failing("inf"), **options)
        assert res.message == "max_iter reached"
    assert torch.isfinite(res.x).all() and (res.x > x0).all()


def rank_deficient_problem():
    t = torch.linspace(0, 4, 30, dtype=torch.float64)
    y = 2.5 * torch.exp(-1.3 * t)

    def fun(th):  # th[2] is not used (a zero column) and th[3] duplicates th[0]
        return (th[0] + th[3]) * torch.exp(-th[1] * t) - y

    return fun, torch.tensor([1.0, 0.5, 3.0, 0.5], dtype=torch.float64)


@pytest.mark.parametrize("method", ["lm", "gn"])
@pytest.mark.parametrize("linear_solver", ["dense", "qr", pytest.param("lsmr", marks=NEEDS_LSMR)])
def test_a_rank_deficient_jacobian_is_handled_by_the_damping(method, linear_solver):
    fun, x0 = rank_deficient_problem()
    res = piazzi.least_squares(fun, x0, method=method, linear_solver=linear_solver, max_iter=100)
    assert torch.isfinite(res.x).all() and res.converged, res.message
    assert res.fun < 1e-12


def test_a_rank_deficient_jacobian_with_the_dogleg():
    fun, x0 = rank_deficient_problem()
    res = piazzi.least_squares(fun, x0, method="dogleg", max_iter=100)
    assert torch.isfinite(res.x).all() and res.converged and res.fun < 1e-12


# J is singular at the minimiser of MGH 13 and 22: the steps shrink by a constant factor, and at a loss of 1e-22 the
# damping keeps them above 1e-14.
@pytest.mark.parametrize(
    ("name", "start", "step_tol"),
    [("mgh.pb33", 2, 1e-14), ("mgh.pb34", 2, 1e-14), ("mgh.pb13", 1, 1e-10), ("mgh.pb22", 1, 1e-10)],
)
def test_lm_returns_a_checked_point_on_numerically_singular_problems(name, start, step_tol):
    problem = get_problem(name, dtype=torch.float64)
    x0 = problem.starts[start]
    assert problem.fun is not None
    residual = problem.fun
    calls = 0

    def fun(x):
        nonlocal calls
        calls += 1
        return residual(x)

    result = piazzi.least_squares(fun, x0, method="lm", max_iter=2000, step_tol=step_tol)
    assert torch.isfinite(result.x).all() and torch.isfinite(result.fun)
    torch.testing.assert_close(result.fun, 0.5 * residual(result.x).square().sum())
    assert result.fun <= 0.5 * residual(x0).square().sum()
    assert result.n_system + result.n_fun == calls
    assert result.converged, result.message
    assert problem.log_relative_error(result.fun.item()) >= 4


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64], ids=["float32", "float64"])
@pytest.mark.parametrize("stop", [False, True], ids=["retry-budget", "callback"])
def test_lm_rejects_a_damped_solve_failure_without_a_trial(dtype, stop):
    x0 = torch.ones(1, dtype=dtype)
    seen = []
    dampings = []

    def singular(model, damping):
        dampings.append(damping.item())
        raise torch.linalg.LinAlgError("singular matrix")

    def callback(info):
        seen.append(info)
        return stop

    result = piazzi.least_squares(
        lambda x: x, x0, method="lm", linear_solver=singular, callback=callback, max_rejections=3
    )
    assert not result.converged
    assert result.message == ("stopped by callback" if stop else "damped linear solve failed")
    assert result.n_iter == len(seen) == len(dampings) == (1 if stop else 3)
    assert all(not info.accepted and torch.equal(info.x, x0) for info in seen)
    assert all(info.n_system == 1 and info.n_fun == 0 for info in seen)
    assert result.n_system == 1 and result.n_fun == 0
    assert torch.equal(result.x, x0)
    assert all(before < after for before, after in pairwise(dampings))


def test_lm_recovers_from_solve_failures_after_accepted_steps():
    fun, x0 = exp_problem()
    expected, _ = run("lm", None)
    history = []
    attempts = []

    def singular_twice(model, damping):
        attempts.append((model, damping.clone()))
        if len(attempts) in (3, 4):
            raise torch.linalg.LinAlgError("singular matrix")
        return piazzi.dense_solver(model, damping)

    result = piazzi.least_squares(fun, x0, linear_solver=singular_twice, callback=history.append)
    assert result.converged, result.message
    torch.testing.assert_close(result.x, expected.x, rtol=1e-6, atol=1e-8)
    assert [info.accepted for info in history[:5]] == [True, True, False, False, True]
    assert history[1].n_system == history[2].n_system == history[3].n_system
    assert history[1].n_fun == history[2].n_fun == history[3].n_fun
    assert attempts[2][0] is attempts[3][0] is attempts[4][0]
    assert (attempts[2][1] < attempts[3][1]).all() and (attempts[3][1] < attempts[4][1]).all()


@pytest.mark.parametrize("damping", ["identity", "marquardt"])
def test_lm_damping_has_no_floor_until_a_solve_fails(damping):
    """A fixed floor would over-damp the small-curvature coordinates of badly scaled problems (mgh.pb3)."""
    strengths = []

    def record(model, damping_vector):
        strengths.append(damping_vector.item())  # The Hessian diagonal is 1 throughout.
        return piazzi.dense_solver(model, damping_vector)

    # A linear residual has the constant curvature 1; max_step keeps it from being solved in one step.
    piazzi.least_squares(
        lambda x: x,
        torch.ones(1, dtype=torch.float64),
        max_step=0.1,
        tau=1e-3,
        damping=damping,
        linear_solver=record,
        step_tol=0,
        max_iter=6,
    )
    assert strengths == pytest.approx([1e-3 * 0.003**k for k in range(6)], rel=1e-9)  # the model is exact


@pytest.mark.parametrize("damping", ["identity", "marquardt"])
def test_lm_damping_stays_above_the_level_that_worked_after_a_failed_solve(damping):
    """A failure means the damping is lost in the rounding: accepted steps must not lower it below what worked."""
    strengths, failures = [], []

    def lost_in_rounding(model, damping_vector):
        if damping_vector.item() < 1e-6:  # What a singular H does to a damping this small.
            failures.append(damping_vector.item())
            raise torch.linalg.LinAlgError("singular matrix")
        strengths.append(damping_vector.item())
        return piazzi.dense_solver(model, damping_vector)

    result = piazzi.least_squares(
        lambda x: x,
        torch.ones(1, dtype=torch.float64),
        max_step=0.1,
        tau=1e-9,
        damping=damping,
        linear_solver=lost_in_rounding,
        step_tol=0,
        max_iter=30,
    )
    assert failures and all(before < after for before, after in pairwise(failures))
    assert len(failures) <= 6, "the failures must not repeat after the damping worked"
    assert result.n_fun == 1 and result.n_system == len(strengths) + 1  # a failed solve evaluates nothing
    assert strengths[0] >= 1e-6 and min(strengths) >= strengths[0] - 1e-18


def test_a_failed_distance_solve_does_not_discard_an_accepted_lm_step():
    solves = 0

    def singular_distance_step(model, damping):
        nonlocal solves
        solves += 1
        if solves == 2:
            raise torch.linalg.LinAlgError("singular matrix")
        return piazzi.dense_solver(model, damping)

    result = piazzi.least_squares(
        lambda x: x,
        torch.ones(1, dtype=torch.float64),
        method="lm",
        tau=1.0,
        step_tol=0.75,
        max_iter=1,
        linear_solver=singular_distance_step,
    )
    assert solves == 2
    assert not result.converged and result.message == "max_iter reached"
    assert result.x.item() == 0.5 and result.n_system == 2


def test_a_failed_distance_solve_does_not_certify_a_damped_gn_step():
    history = []
    solves = 0

    def singular_distance_step(model, damping):
        nonlocal solves
        solves += 1
        if solves == 2:
            raise torch.linalg.LinAlgError("singular matrix")
        return piazzi.dense_solver(model, damping)

    result = piazzi.least_squares(
        lambda x: x,
        torch.ones(1, dtype=torch.float64),
        method="gn",
        gn_ridge=1.0,
        step_tol=0.75,
        max_iter=1,
        linear_solver=singular_distance_step,
        callback=history.append,
    )
    assert solves == result.n_system == 2
    assert history[0].accepted and result.x.item() == 0.5
    assert not result.converged and result.message == "max_iter reached"


def test_gn_falls_back_to_steepest_descent_after_a_singular_solve():
    def singular(model, damping):
        raise torch.linalg.LinAlgError("singular matrix")

    history = []
    result = piazzi.least_squares(
        lambda x: x, torch.ones(1), method="gn", linear_solver=singular, callback=history.append
    )
    assert result.converged and result.message == "gradient is zero"
    assert history[0].accepted and result.x.item() == 0


def test_lm_propagates_an_unrelated_linear_solver_exception():
    def fail(model, damping):
        raise RuntimeError("unexpected failure")

    with pytest.raises(RuntimeError, match="unexpected failure"):
        piazzi.least_squares(lambda x: x, torch.ones(1), method="lm", linear_solver=fail)
