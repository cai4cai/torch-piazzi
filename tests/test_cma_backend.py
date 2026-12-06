"""Tests of the CMA-ES backend (piazzi.cma): the calling convention, the counts, bounds, scaling and stopping rules."""

import subprocess
import sys
from importlib.util import find_spec

import numpy as np
import pytest
import torch

import piazzi

# Skip the module when cma is missing, and import it through piazzi.cma, which silences the warning that a bare
# import cma gives without matplotlib.
if find_spec("cma") is None:
    pytest.skip("cma is not installed", allow_module_level=True)
import piazzi.cma as pzc

cma = sys.modules["cma"]

CENTRE = torch.tensor([1.0, -2.0, 0.5], dtype=torch.float64)


def quadratic(x):
    return ((x - CENTRE) ** 2).sum()


def recording(fun, seen):
    def wrapped(x):
        seen.append(x.detach().clone())
        return fun(x)

    return wrapped


def test_import_piazzi_does_not_load_cma():
    code = "import sys, piazzi; assert 'cma' not in sys.modules and 'piazzi.cma' not in sys.modules"
    subprocess.run([sys.executable, "-c", code], check=True)


def test_import_is_quiet_without_matplotlib():
    # Regression: import cma warns when matplotlib is missing (as in the CI test jobs), and the tests turn warnings
    # into errors. piazzi.cma silences that warning.
    code = "import sys; sys.modules['matplotlib'] = sys.modules['matplotlib.pyplot'] = None\nimport piazzi.cma"
    subprocess.run([sys.executable, "-W", "error", "-c", code], check=True)


def test_finds_the_minimum_and_counts_every_evaluation():
    seen = []
    x0 = torch.zeros(3, dtype=torch.float64)
    res = pzc.minimize(recording(quadratic, seen), x0)
    assert res.converged, res.message
    assert torch.allclose(res.x, CENTRE, atol=1e-6)
    assert isinstance(res, piazzi.OptimizeResult) and isinstance(res.raw, cma.CMAEvolutionStrategy)
    assert res.n_fun == len(seen) and res.n_fun_grad == 0 and res.n_system == 0
    assert torch.equal(seen[0], x0)  # x0 first, then the generations, then the final mean
    popsize = res.raw.popsize
    assert res.n_fun == 1 + popsize * res.n_iter + 1
    assert res.fun == min(quadratic(x) for x in seen)  # the best point evaluated


def test_final_mean_is_not_evaluated_when_cma_says_so():
    res = pzc.minimize(quadratic, torch.zeros(3, dtype=torch.float64), options={"eval_final_mean": False})
    assert res.converged and res.n_fun == 1 + res.raw.popsize * res.n_iter
    polled = pzc.minimize(
        quadratic, torch.zeros(3, dtype=torch.float64), final_poll=True, options={"eval_final_mean": False}
    )
    assert polled.converged and polled.n_fun == res.n_fun + 2 * 3  # the poll: a step either side along each variable


def test_a_seed_makes_the_run_deterministic_and_leaves_numpy_alone():
    # NumPy's legacy global generator, which cma's own seed option would reseed:
    np.random.seed(123)  # noqa: NPY002
    state = np.random.get_state()[1].copy()  # noqa: NPY002
    x0 = torch.zeros(3, dtype=torch.float64)
    first, again = (pzc.minimize(quadratic, x0, options={"seed": 7, "maxfevals": 200}) for _ in range(2))
    other = pzc.minimize(quadratic, x0, options={"seed": 8, "maxfevals": 200})
    assert torch.equal(first.x, again.x) and first.n_fun == again.n_fun
    assert not torch.equal(first.x, other.x)
    assert np.array_equal(np.random.get_state()[1], state)  # noqa: NPY002


def test_float32_keeps_the_dtype_and_the_shape():
    x0 = torch.zeros(3, 1, dtype=torch.float32)
    seen = []
    res = pzc.minimize(recording(lambda x: quadratic(x.reshape(3).double()).float(), seen), x0)
    assert all(x.dtype == torch.float32 and x.shape == (3, 1) for x in seen)
    assert res.x.dtype == torch.float32 and res.x.shape == (3, 1)
    assert res.converged, res.message
    assert torch.allclose(res.x.reshape(3), CENTRE.float(), atol=1e-3)


def test_has_aux_is_returned_at_the_best_point():
    def fun(x):
        return quadratic(x), {"x": x.detach().clone()}

    seen = []
    res = pzc.minimize(fun, torch.zeros(3, dtype=torch.float64), has_aux=True, callback=seen.append)
    assert torch.equal(res.aux["x"], res.x)
    assert all(torch.equal(info.aux["x"], info.x) for info in seen)


def test_callback_gets_the_best_point_after_each_generation():
    seen = []
    res = pzc.minimize(quadratic, torch.zeros(3, dtype=torch.float64), callback=seen.append)
    popsize = res.raw.popsize
    assert [info.iteration for info in seen] == list(range(res.n_iter))
    assert [info.n_fun for info in seen] == [1 + popsize * (i + 1) for i in range(res.n_iter)]
    best = [info.fun.item() for info in seen]
    assert best == sorted(best, reverse=True)  # the best so far never rises
    assert all(info.accepted == (info.fun < info.fun_start) for info in seen)
    assert seen[0].fun_start == quadratic(torch.zeros(3, dtype=torch.float64))


def test_callback_gets_its_own_copy_of_the_start_value():
    # Regression: info.fun_start was the run's own best value, so a callback that wrote into it changed the result.
    def callback(info):
        info.fun_start.fill_(-1.0)

    res = pzc.minimize(quadratic, torch.zeros(3, dtype=torch.float64), callback=callback)
    assert res.fun == quadratic(res.x)  # after a generation that did not improve, fun_start was the best value


def test_callback_stops_the_run():
    seen = []

    def callback(info):
        seen.append(info.iteration)
        return True

    res = pzc.minimize(quadratic, torch.zeros(3, dtype=torch.float64), callback=callback)
    assert seen == [0] and res.n_iter == 1 and not res.converged
    assert res.message == "callback requested a stop"
    assert res.n_fun == 1 + res.raw.popsize  # no final mean after a stop by the callback


def test_budget_is_maxfevals_and_not_convergence():
    res = pzc.minimize(quadratic, torch.zeros(3, dtype=torch.float64), options={"maxfevals": 50})
    assert not res.converged and "maxfevals" in res.message
    assert res.n_fun <= 50 + res.raw.popsize + 1  # cma checks it after each generation, plus x0


def test_converged_needs_the_final_poll_not_only_cma_s_absolute_tolerances():
    # Regression: converged=True followed cma's tolfun, an absolute tolerance on the spread of the values (1e-11).
    # Scaled by 1e-9, Rosenbrock's values fell below it while x was still 5e-5 from the minimiser. The final poll finds
    # a lower point a step of eps ** (1/3) away, so the run reports that it did not converge.
    x0 = torch.tensor([-1.2, 1.0], dtype=torch.float64)

    def rosen_scaled(x):
        return 1e-9 * ((1 - x[0]) ** 2 + 100 * (x[1] - x[0] ** 2) ** 2)

    res = pzc.minimize(rosen_scaled, x0, options={"seed": 2})
    assert "tolfun" in res.message and "not converged" in res.message
    assert not res.converged
    assert (res.x - 1).abs().max() > 1e-6  # the reason: it stopped short
    # Tolerances for this scale (tolfunhist, on the history of the best values, is absolute too):
    tighter = pzc.minimize(rosen_scaled, x0, options={"seed": 2, "tolfun": 1e-22, "tolfunhist": 1e-23})
    assert tighter.converged, tighter.message
    torch.testing.assert_close(tighter.x, torch.ones(2, dtype=torch.float64), atol=1e-6, rtol=0)


# NIST runs (problem, start, seed, x_scale = abs(x0) as in the benchmark's "cma relative") on which cma settles with a
# narrow distribution far from the certified minimiser, found by a search over seeds with cma 4.0.0 and 4.6.0 on a Mac.
# Which of them do so depends on rounding (Misra1a's stops on tolflatfitness with cma 4.0.0 on Linux), so the test asks
# that the poll catches at least one of them, and checks the result of every one it catches.
SETTLED_AWAY_FROM_THE_MINIMISER = [
    ("Gauss1", 0, 5, True),
    ("Gauss2", 0, 2, True),
    ("Gauss2", 0, 4, True),
    ("Misra1a", 1, 5, False),
    ("Nelson", 1, 1, False),
    ("ENSO", 1, 2, True),
]


def test_the_poll_catches_a_settled_run_that_the_spread_does_not():
    # Regression: without the poll such a run reports converged=True. The final poll finds a lower point.
    from piazzi.benchmark import get_problem

    caught = []
    for name, start, seed, relative in SETTLED_AWAY_FROM_THE_MINIMISER:
        problem = get_problem(f"nist.strd.{name}")
        x0 = problem.starts[start].to(torch.float64)
        x_scale = x0.abs() if relative else None

        def cost(x, problem=problem):
            return 0.5 * problem.fun(x).square().sum()

        options = {"seed": seed, "maxfevals": 20000}
        unchecked = pzc.minimize(cost, x0, x_scale=x_scale, options=options)
        far = (unchecked.x - problem.x_star).abs().max() > 1e-3 * problem.x_star.abs().max()
        if not (unchecked.converged and far):
            continue  # this platform takes another path on this case
        res = pzc.minimize(cost, x0, x_scale=x_scale, final_poll=True, options=options)
        if not res.converged:
            assert "fun is lower" in res.message, (name, start, seed, res.message)
            assert res.fun < unchecked.fun  # the poll's lower point is the result
            caught.append(name)
    assert caught, "the poll caught none of the runs that settled away from the minimiser"


def test_the_poll_stays_in_the_box_at_an_active_bound():
    # The minimiser is on the upper bound. Whether the poll confirms it depends on how close cma's best sample came to
    # the bound (cma 4.6.0 reaches it, 4.0.0 stops a hair inside, where the poll's step onto the bound is lower): either
    # way the poll evaluates nothing outside the box, and its points are counted.
    seen = []
    lower, upper = -1.0, 1.0
    res = pzc.minimize(
        recording(lambda x: ((x - 2) ** 2).sum(), seen),
        torch.zeros(3, dtype=torch.float64),
        bounds=(lower, upper),
        final_poll=True,
    )
    assert res.converged or "fun is lower" in res.message, res.message
    torch.testing.assert_close(res.x, torch.ones(3, dtype=torch.float64), atol=1e-6, rtol=0)
    assert all(bool(((p >= lower) & (p <= upper)).all()) for p in seen)
    assert res.n_fun == len(seen)


def test_a_generation_of_equal_values_is_not_convergence():
    # Regression: tolflatfitness (every value of a generation equal) counted as settled. In float32 the values of this
    # quadratic round to the same number within 1e-3 of the minimiser, and on the NIST problems in float32 a third of
    # the runs that stopped this way had fewer than two correct digits. Such a run is now not converged.
    c = CENTRE.float()
    res = pzc.minimize(lambda x: ((x - c) ** 2).sum() + 100, torch.zeros(3), options={"seed": 0})
    assert "tolflatfitness" in res.message and not res.converged
    assert (res.x - c).abs().max() < 1e-2


def test_an_ill_conditioned_problem_runs_without_warnings():
    # cma reports re-parametrising an ill-conditioned covariance matrix as a UserWarning (an error under this test
    # suite's filterwarnings): the wrapper silences that message, which is information, for the run.
    Q, _ = torch.linalg.qr(torch.randn(4, 4, dtype=torch.float64, generator=torch.Generator().manual_seed(0)))
    H = Q @ torch.diag(torch.logspace(0, 12, 4, dtype=torch.float64)) @ Q.T
    res = pzc.minimize(lambda x: (x - 1) @ H @ (x - 1), torch.zeros(4, dtype=torch.float64))
    assert res.fun < 1e-8


# fun_batch: a whole generation in one call, counted as one evaluation per point


def test_fun_batch_runs_the_same_search_and_counts_points_not_calls():
    calls = []

    def batch(X):
        calls.append(X.shape)
        values = ((X - CENTRE) ** 2).sum(-1)
        return values, {"x": X.clone(), "label": "batch"}

    def fun(x):
        return quadratic(x), {"x": x.clone(), "label": "single"}

    x0 = torch.zeros(3, dtype=torch.float64)
    res = pzc.minimize(fun, x0, fun_batch=batch, has_aux=True, final_poll=True, options={"seed": 3})
    ref = pzc.minimize(fun, x0, has_aux=True, final_poll=True, options={"seed": 3})
    torch.testing.assert_close(res.x, ref.x)
    assert res.n_fun == ref.n_fun and res.n_iter == ref.n_iter
    assert calls == [(res.raw.popsize, 3)] * res.n_iter + [(2 * 3, 3)]  # one call per generation, one for the poll
    assert torch.equal(res.aux["x"], res.x)  # the best point's slice of aux (or fun's, if it was x0 or the mean)


def test_fun_batch_gets_the_final_poll_as_a_smaller_batch():
    # The poll is one batch of up to 2 n points, not popsize: the contract says the batch size varies.
    sizes = []

    def batch(X):
        sizes.append(X.shape[0])
        return ((X - CENTRE) ** 2).sum(-1)

    res = pzc.minimize(quadratic, torch.zeros(3, dtype=torch.float64), fun_batch=batch, final_poll=True)
    assert res.converged, res.message
    assert sizes[:-1] == [res.raw.popsize] * res.n_iter and sizes[-1] == 2 * 3


def test_fun_batch_checks_the_shapes():
    x0 = torch.zeros(3, dtype=torch.float64)
    with pytest.raises(ValueError, match="values of shape"):
        pzc.minimize(quadratic, x0, fun_batch=lambda X: ((X - CENTRE) ** 2).sum())
    with pytest.raises(ValueError, match="leading dimension"):
        pzc.minimize(
            lambda x: (quadratic(x), {}),
            x0,
            has_aux=True,
            fun_batch=lambda X: (((X - CENTRE) ** 2).sum(-1), {"t": torch.zeros(2)}),
        )


# Non-finite values: never accepted, and never handed to cma (which would replace a NaN by the generation's median)


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -float("inf")])
def test_non_finite_values_are_never_accepted(bad):
    # Regression: a NaN went to cma, which warned and replaced it by the median of the generation, and -inf would
    # have been taken as the best point.
    def fun(x):
        return quadratic(x) if x[0] < 0.5 else torch.tensor(bad, dtype=torch.float64)

    seen = []
    res = pzc.minimize(fun, torch.zeros(3, dtype=torch.float64), callback=seen.append, options={"maxfevals": 3000})
    assert torch.isfinite(res.fun) and res.x[0] < 0.5
    assert all(torch.isfinite(info.fun) for info in seen)
    torch.testing.assert_close(res.x, torch.tensor([0.5, -2.0, 0.5], dtype=torch.float64), atol=1e-3, rtol=0)


def test_non_finite_values_next_to_huge_finite_ones_do_not_overflow():
    # Regression: the value that ranks a non-finite point last, computed in NumPy, overflowed (a RuntimeWarning, an
    # error here) when the finite values of its generation were near the largest float.
    def fun(x):
        return 1e307 * (1 + quadratic(x)) if x[0] < 0.5 else torch.tensor(float("nan"), dtype=torch.float64)

    res = pzc.minimize(fun, torch.zeros(3, dtype=torch.float64), options={"maxfevals": 300})
    assert torch.isfinite(res.fun) and res.x[0] < 0.5


def test_a_generation_with_no_finite_value_stops_the_run():
    x0 = torch.zeros(3, dtype=torch.float64)

    def fun(x):
        return quadratic(x) if torch.equal(x, x0) else torch.tensor(float("nan"), dtype=torch.float64)

    res = pzc.minimize(fun, x0)
    assert not res.converged and "no finite value" in res.message
    assert torch.equal(res.x, x0) and res.n_iter == 0


def test_non_finite_at_x0_raises():
    with pytest.raises(ValueError, match="not finite at x0"):
        pzc.minimize(lambda x: x.sum() / 0 * 0, torch.zeros(3, dtype=torch.float64))


def test_exception_from_fun_propagates():
    calls = []

    def fun(x):
        calls.append(x)
        if len(calls) == 5:
            raise KeyError("boom")
        return quadratic(x)

    with pytest.raises(KeyError, match="boom"):
        pzc.minimize(fun, torch.zeros(3, dtype=torch.float64))


def test_options_are_checked():
    x0 = torch.zeros(3, dtype=torch.float64)
    with pytest.raises(ValueError, match="unknown cma option"):
        pzc.minimize(quadratic, x0, options={"no_such_option": 1})
    for key, argument in (("bounds", "bounds="), ("CMA_stds", "x_scale="), ("randn", "seed")):
        with pytest.raises(ValueError, match=argument):
            pzc.minimize(quadratic, x0, options={key: None})


def test_a_single_variable_is_refused():
    # cma warns that CMA-ES in one dimension "may bail or work poorly", and fails with a narrow box.
    with pytest.raises(ValueError, match="single variable"):
        pzc.minimize(lambda x: (x - 1).square().sum(), torch.zeros(1, dtype=torch.float64))


# Bounds and x_scale: cma's own (bounds and CMA_stds)

LOWER = torch.tensor([0.0, -1.0, 0.0], dtype=torch.float64)
UPPER = torch.tensor([0.5, 1.0, 2.0], dtype=torch.float64)
BOX_MINIMISER = torch.tensor([0.5, -1.0, 0.5], dtype=torch.float64)  # quadratic's centre projected onto the box
SCALE = torch.tensor([10.0, 0.1, 1.0], dtype=torch.float64)


@pytest.mark.parametrize("x_scale", [None, SCALE])
@pytest.mark.parametrize("handler", ["BoundTransform", "BoundPenalty"])
def test_bounds_keep_every_evaluation_in_the_box(handler, x_scale):
    seen = []
    x0 = torch.tensor([0.25, 0.5, 1.0], dtype=torch.float64)
    options = {"BoundaryHandler": getattr(cma, handler), "tolflatfitness": 10}
    res = pzc.minimize(recording(quadratic, seen), x0, bounds=(LOWER, UPPER), x_scale=x_scale, options=options)
    points = torch.stack(seen)
    assert bool(((points >= LOWER) & (points <= UPPER)).all())
    if handler == "BoundTransform":
        torch.testing.assert_close(res.x, BOX_MINIMISER, atol=1e-4, rtol=0)
    else:
        # BoundPenalty can stop early at a corner of the box (see the docstring), and whether it does varies between
        # runs on the Linux CI runner with the lowest versions (cma 4.0.0, numpy 1.26.4), though not on a Mac: it
        # failed one run of two with the same code. The result is still the best point evaluated, inside the box.
        assert bool(((res.x >= LOWER) & (res.x <= UPPER)).all()) and res.fun <= quadratic(x0)


def test_bounds_take_the_forms_of_piazzi_lbfgs_and_project_x0():
    seen = []
    x0 = torch.tensor([2.0, 0.5, -1.0], dtype=torch.float64)  # outside the box: projected onto it
    ref = pzc.minimize(recording(quadratic, seen), x0, bounds=(LOWER, UPPER))
    torch.testing.assert_close(seen[0], torch.tensor([0.5, 0.5, 0.0], dtype=torch.float64), atol=0, rtol=0)

    class Box:  # an object with lb and ub, as scipy.optimize.Bounds
        lb, ub = LOWER, UPPER

    for bounds in (torch.stack([LOWER, UPPER], 1), Box()):
        res = pzc.minimize(quadratic, x0, bounds=bounds)
        assert torch.equal(res.x, ref.x) and res.n_fun == ref.n_fun
    one_sided = pzc.minimize(quadratic, x0, bounds=(0.0, torch.inf))  # floats: the same for every entry
    torch.testing.assert_close(one_sided.x, torch.tensor([1.0, 0.0, 0.5], dtype=torch.float64), atol=1e-4, rtol=0)


@pytest.mark.parametrize("x_scale", [None, SCALE])
def test_equal_bounds_fix_a_variable(x_scale):
    # Regression: cma requires lb < ub, and raised on bounds that fix a variable, which piazzi.lbfgs accepts. The
    # variable is now fixed at its bound, and cma optimises the others.
    seen = []
    lower = torch.tensor([0.0, 0.25, -1.0], dtype=torch.float64)
    upper = torch.tensor([2.0, 0.25, 1.0], dtype=torch.float64)
    res = pzc.minimize(
        recording(quadratic, seen),
        torch.zeros(3, dtype=torch.float64),
        bounds=(lower, upper),
        x_scale=x_scale,
        final_poll=True,
    )
    assert all(x[1] == 0.25 for x in seen)
    assert res.converged, res.message
    torch.testing.assert_close(res.x, torch.tensor([1.0, 0.25, 0.5], dtype=torch.float64), atol=1e-5, rtol=0)
    with pytest.raises(ValueError, match="equal bounds are fixed"):
        pzc.minimize(quadratic, torch.zeros(3, dtype=torch.float64), bounds=(lower, torch.tensor([0.0, 0.25, 1.0])))


def test_x_scale_scales_the_samples():
    # x_scale is cma's CMA_stds: with the same seed, every sample of the first generation is x0 + x_scale * (its
    # unscaled counterpart - x0).
    x0 = torch.tensor([1.0, 2.0, 3.0], dtype=torch.float64)
    scaled, plain = [], []
    options = {"maxiter": 1, "eval_final_mean": False}
    pzc.minimize(recording(quadratic, scaled), x0, x_scale=SCALE, options=options)
    pzc.minimize(recording(quadratic, plain), x0, options=options)
    torch.testing.assert_close(torch.stack(scaled) - x0, SCALE * (torch.stack(plain) - x0))


def test_x_scale_is_checked():
    with pytest.raises(ValueError, match="entries"):
        pzc.minimize(quadratic, torch.zeros(3, dtype=torch.float64), x_scale=torch.ones(2, dtype=torch.float64))


# Manifolds: a chart fixed at x0, as for NLopt (more in tests/test_charts.py)


def test_manifold_keeps_every_point_on_it():
    manifold = piazzi.SO3()
    target = piazzi.so3_exp(torch.tensor([0.4, -0.3, 0.2], dtype=torch.float64))
    seen = []
    res = pzc.minimize(
        recording(lambda R: 0.5 * (R - target).square().sum(), seen),
        torch.eye(3, dtype=torch.float64),
        sigma0=0.3,
        manifold=manifold,
    )
    eye = torch.eye(3, dtype=torch.float64)
    assert max((R.T @ R - eye).abs().max().item() for R in seen) < 1e-12
    assert res.converged, res.message
    torch.testing.assert_close(res.x, target, atol=1e-5, rtol=0)


def test_manifold_refuses_bounds_and_needs_two_free_parameters():
    with pytest.raises(ValueError, match="bounds are not supported"):
        pzc.minimize(torch.sum, torch.eye(3), manifold=piazzi.SO3(), bounds=(-1.0, 1.0))
    with pytest.raises(ValueError, match="single variable"):
        pzc.minimize(torch.sum, torch.ones(3), manifold=piazzi.Subset(3, [0, 1]))


def test_euclidean_manifold_is_plain_vectors():
    x0 = torch.zeros(3, dtype=torch.float64)
    res = pzc.minimize(quadratic, x0, manifold=piazzi.Euclidean())
    ref = pzc.minimize(quadratic, x0)
    assert torch.equal(res.x, ref.x) and res.n_fun == ref.n_fun
