"""The vectorised phases of batched Levenberg-Marquardt, dog-leg and Gauss-Newton, against the problems' generators.

With ``vectorised=True`` the problems advance together in tensor operations, and a problem that meets a rule that the
phases leave to its generator is handed to it, resumed where it was (``piazzi._batch_driver``,
``piazzi._trust_region_phases``). Each problem must then
take the path that its generator takes in a batched run without the phases (``vectorised=False``): on the small problems
here, whose batched reductions round as the generator's do, the same path bit for bit, hand-offs included.
"""

import collections

import pytest
import torch
from test_batched_least_squares import (
    exponential,
    exponential_batch,
    exponential_jac,
    exponential_system,
    exponential_value,
    path,
)

import piazzi
import piazzi._batched as batched
import piazzi._dogleg as dl
import piazzi._levenberg_marquardt as lm
import piazzi._system_phases
import piazzi._trust_region_phases

# The settings each comparison runs. For lm: the defaults, Marquardt damping, a far damping and none, and xtol in place
# of step_tol (the batched relative step test against a single run's). For dogleg: the defaults, Marquardt scaling,
# each first_trial, a small initial radius (many rejections, each a cut of the same path), every gain accepted, xtol.
# For gn: the defaults, Marquardt damping, both non-monotone searches, a ridge so large that the step is no distance
# estimate (the lightly ridged one is), short steps (many iterations, few halvings), a tolerance that few steps reach
# (the verdicts after a failed search) and xtol.
OPTIONS = [
    *({"method": "lm", **o} for o in ({}, {"damping": "marquardt"}, {"tau": 1e-14}, {"tau": 0.0})),
    *(
        {"method": "dogleg", **o}
        for o in (
            {},
            {"damping": "marquardt"},
            {"first_trial": "value"},
            {"first_trial": "system"},
            {"initial_radius": 1e-4},
            {"min_gain": 0.0},
        )
    ),
    *(
        {"method": "gn", **o}
        for o in (
            {},
            {"damping": "marquardt"},
            {"line_search": "gll"},
            {"line_search": "zh_average"},
            {"gn_ridge": 0.1},
            {"max_step": 0.3, "max_backtracks": 1},
            {"step_tol": 1e-12},
        )
    ),
    *({"method": m, "xtol": 1e-6, "step_tol": 0.0} for m in ("lm", "dogleg", "gn")),
]
METHODS = ["lm", "dogleg", "gn"]


@pytest.fixture
def hand_offs(monkeypatch):
    """The number of problems that the phases hand to their generators."""
    count = collections.Counter()
    for module, name in ((lm, "LevenbergMarquardtResume"), (dl, "DoglegResume")):

        class Counted(getattr(module, name)):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                count["n"] += 1

        monkeypatch.setattr(module, name, Counted)
    return count


def same_runs(a, b):
    assert [path(a.row(i)) for i in range(len(a))] == [path(b.row(i)) for i in range(len(b))]
    assert torch.equal(a.x, b.x) and torch.equal(a.fun, b.fun)
    assert torch.equal(a.recorded_best_fun, b.recorded_best_fun)


@pytest.mark.parametrize("options", OPTIONS, ids=str)
@pytest.mark.parametrize("dtype", [torch.float64, torch.float32])
@pytest.mark.parametrize("noise", [0.0, 1e-8, 0.01])
def test_each_problem_takes_its_generators_path(options, dtype, noise, hand_offs):
    x0, args = exponential_batch(64, dtype=dtype, noise=noise)
    a = piazzi.least_squares_batched(exponential, x0, args=args, jac=exponential_jac, vectorised=False, **options)
    b = piazzi.least_squares_batched(exponential, x0, args=args, jac=exponential_jac, vectorised=True, **options)
    same_runs(a, b)


def test_problems_handed_off_continue_as_their_generators(hand_offs):
    """Noisy float32 fits end on the evidence at a minimiser ("step below the resolution of x", the noise-floor
    verdicts), which LM's generators weigh with solves of their own: those problems leave the phases and finish as
    their generators."""
    x0, args = exponential_batch(64, dtype=torch.float32, noise=0.01)
    a = piazzi.least_squares_batched(exponential, x0, args=args, jac=exponential_jac, vectorised=False)
    b = piazzi.least_squares_batched(exponential, x0, args=args, jac=exponential_jac, vectorised=True)
    same_runs(a, b)
    assert hand_offs["n"] >= 10
    assert "step below the resolution of x" in b.message


def test_dogleg_ends_on_the_evidence_at_a_minimiser_in_the_phases(monkeypatch):
    """Dog-leg's verdicts after a rejection need no solve (rejection_verdict, shared with the generator): noisy float32
    fits end on them in the phases, as their generators would, and a problem leaves the phases only before its trial
    is evaluated (a step that does not move x), never with an evaluation to hand on."""
    stages = []
    original = piazzi._trust_region_phases.TrustRegionPhases._hand_off

    def hand_off(self, rows, *, step_known):
        stages.extend(self.stage[rows.idx].tolist())
        return original(self, rows, step_known=step_known)

    monkeypatch.setattr(piazzi._trust_region_phases.TrustRegionPhases, "_hand_off", hand_off)
    x0, args = exponential_batch(64, dtype=torch.float32, noise=0.01)
    options = {"args": args, "jac": exponential_jac, "method": "dogleg"}
    a = piazzi.least_squares_batched(exponential, x0, vectorised=False, **options)
    b = piazzi.least_squares_batched(exponential, x0, vectorised=True, **options)
    same_runs(a, b)
    verdicts = set(dl.REJECTION_VERDICTS.values())
    assert sum(message in verdicts for message in b.message) > len(stages)
    assert set(stages) <= {piazzi._system_phases.STEP}


def test_a_failed_solve_is_handed_off(hand_offs):
    """No initial damping and a zero Jacobian column: the solve fails, and the generator raises the damping."""
    A = torch.tensor(
        [[[1.0, 0.0], [0.0, 0.0]], [[1.0, 0.0], [0.0, 1.0]], [[2.0, 1.0], [1.0, 3.0]]], dtype=torch.float64
    )
    y = torch.tensor([[2.0, 0.0], [1.0, 2.0], [1.0, 1.0]], dtype=torch.float64)

    def residual(x, A, y):
        return (A @ x[..., None])[..., 0] - y

    def jacobian(x, A, y):
        return A

    x0 = torch.zeros(3, 2, dtype=torch.float64)
    a = piazzi.least_squares_batched(residual, x0, jac=jacobian, args=(A, y), tau=0.0, vectorised=False)
    b = piazzi.least_squares_batched(residual, x0, jac=jacobian, args=(A, y), tau=0.0, vectorised=True)
    same_runs(a, b)
    assert b.converged.all() and hand_offs["n"] >= 1


@pytest.mark.parametrize("options", OPTIONS, ids=str)
def test_the_phases_make_the_evaluations_of_the_generators(options, hand_offs):
    """Each problem's evaluations, logged by its row: as many as it counts, and exactly those of its generator, point
    by point (a hand-off answers the generator's requests of that iteration from the phases' own evaluations, so
    nothing is evaluated again)."""
    x0, (t, y) = exponential_batch(64, dtype=torch.float32, noise=0.01)
    ids = torch.arange(64)
    logs = {}
    for vectorised in (False, True):
        log = logs[vectorised] = collections.Counter()

        def system(x, t, y, ids, log=log):
            for i, point in zip(ids.tolist(), x.tolist(), strict=True):
                log["system", i, tuple(point)] += 1
            return exponential_system(x, t, y)

        def value_fun(x, t, y, ids, log=log):
            for i, point in zip(ids.tolist(), x.tolist(), strict=True):
                log["value", i, tuple(point)] += 1
            return exponential_value(x, t, y)

        res = piazzi.least_squares_system_batched(
            system, x0, args=(t, y, ids), value_fun=value_fun, vectorised=vectorised, **options
        )
        for kind, counts in (("system", res.n_system), ("value", res.n_fun)):
            per_row = collections.Counter()
            for (k, i, _), n in log.items():
                if k == kind:
                    per_row[i] += n
            assert [per_row[i] for i in range(64)] == counts.tolist()
    assert logs[True] == logs[False]
    assert (hand_offs["n"] >= 1) == (options["method"] != "gn")  # Gauss-Newton's phases have every rule


@pytest.mark.parametrize(
    "options", [{"tau": 1e-14}, {"method": "dogleg", "first_trial": "value"}, {"method": "gn"}], ids=str
)
def test_without_value_fun_every_trial_is_a_system(options):
    x0, args = exponential_batch(16, noise=0.01)
    a = piazzi.least_squares_system_batched(exponential_system, x0, args=args, vectorised=False, **options)
    b = piazzi.least_squares_system_batched(exponential_system, x0, args=args, vectorised=True, **options)
    same_runs(a, b)
    assert b.n_fun.sum() == 0


@pytest.mark.parametrize("method", METHODS)
def test_calls_split_by_max_batch_give_the_same_runs(method):
    x0, args = exponential_batch(20, noise=0.01)
    a = piazzi.least_squares_batched(exponential, x0, args=args, method=method, vectorised=True)
    b = piazzi.least_squares_batched(exponential, x0, args=args, method=method, vectorised=True, max_batch=3)
    same_runs(a, b)


@pytest.mark.parametrize("method", METHODS)
def test_stopping_rules_of_the_phases(method):
    """A non-finite start, max_iter, ftol, gtol and max_rejections, decided in the phases, as the generators decide."""
    x0, args = exponential_batch(16, noise=0.01)
    x0[3] = float("nan")
    far = {"lm": {"tau": 1e-14}, "dogleg": {"initial_radius": 1e3}, "gn": {}}[method]
    for options in ({"max_iter": 2}, {"ftol": 1e-3}, {"gtol": 1e-2}, {"max_rejections": 1, **far}):
        a = piazzi.least_squares_batched(exponential, x0, args=args, method=method, vectorised=False, **options)
        b = piazzi.least_squares_batched(exponential, x0, args=args, method=method, vectorised=True, **options)
        assert [path(a.row(i)) for i in range(16)] == [path(b.row(i)) for i in range(16)], options
        assert torch.equal(a.x.isnan(), b.x.isnan())
        torch.testing.assert_close(a.x[~a.x.isnan()], b.x[~b.x.isnan()], rtol=0, atol=0)


@pytest.mark.parametrize("method", METHODS)
def test_registration_on_se3_with_a_shared_x_scale(method):
    """A manifold (the batched plus of SE(3)) and a shared x_scale: the phases take each problem to its minimiser."""
    gen = torch.Generator().manual_seed(1)
    B = 12
    points = torch.randn(B, 10, 3, generator=gen, dtype=torch.float64)
    truth = piazzi.SE3().plus(
        torch.eye(4, dtype=torch.float64).expand(B, 4, 4).reshape(B, 16),
        0.3 * torch.randn(B, 6, generator=gen, dtype=torch.float64),
    )
    T = truth.reshape(B, 4, 4)
    moved = points @ T[:, :3, :3].mT + T[:, None, :3, 3]

    def residuals(x, points, moved):
        pose = x.reshape(-1, 4, 4)
        return (points @ pose[:, :3, :3].mT + pose[:, None, :3, 3] - moved).reshape(len(x), -1)

    x0 = torch.eye(4, dtype=torch.float64).expand(B, 4, 4).clone()
    scale = torch.tensor([1.0, 1.0, 1.0, 0.5, 0.5, 0.5], dtype=torch.float64)
    options = {"manifold": piazzi.SE3(), "x_scale": scale, "args": (points, moved), "method": method}
    a = piazzi.least_squares_batched(residuals, x0, vectorised=False, **options)
    b = piazzi.least_squares_batched(residuals, x0, vectorised=True, **options)
    assert b.converged.all() and a.message == b.message
    torch.testing.assert_close(b.x, T, atol=1e-8, rtol=0)
    torch.testing.assert_close(b.x, a.x, atol=1e-12, rtol=0)


@pytest.mark.parametrize("method", METHODS)
def test_auto_runs_the_phases_from_sixteen_problems(method, monkeypatch):
    calls = []
    original = batched._in_phases
    monkeypatch.setattr(batched, "_in_phases", lambda *a, **k: calls.append(1) or original(*a, **k))
    for batch, expected in ((15, 0), (16, 1)):
        calls.clear()
        x0, args = exponential_batch(batch)
        piazzi.least_squares_batched(exponential, x0, args=args, method=method)
        assert len(calls) == expected


@pytest.mark.parametrize(
    ("options", "match"),
    [
        ({"method": "gn", "bounds": (0.0, 5.0)}, "bounds"),
        ({"method": "gn", "inexact_linear": True}, "inexact_linear"),
        ({"method": "dogleg", "dogleg_type": "subspace"}, "dogleg_type='subspace'"),
        ({"method": "dogleg", "region": "box"}, "region='box'"),
        ({"method": "dogleg", "bounds": (0.0, 5.0)}, "bounds"),
        ({"method": "dogleg", "linear_solver": "cg"}, "linear solver"),
        ({"bounds": (0.0, 5.0)}, "bounds"),
        ({"callback": lambda info: None}, "callback"),
        ({"verbose": True}, "callback or verbose"),
        ({"has_aux": True}, "has_aux"),
        ({"x_scale": torch.ones(8, 2, dtype=torch.float64)}, "x_scale per problem"),
        ({"linear_solver": "cg"}, "linear solver"),
        ({"max_line_search_iter": 3, "inexact_linear": True}, "inexact_linear"),
    ],
)
def test_vectorised_true_refuses_a_run_that_the_phases_do_not_cover(options, match):
    x0, args = exponential_batch(8)
    with pytest.raises(ValueError, match=match):
        piazzi.least_squares_batched(exponential, x0, args=args, vectorised=True, **options)


def test_the_checks_of_a_single_run_come_first():
    x0, args = exponential_batch(8)
    with pytest.raises(ValueError, match="damping"):
        piazzi.least_squares_batched(exponential, x0, args=args, vectorised=True, damping="unknown")
    with pytest.raises(ValueError, match="vectorised must be"):
        piazzi.least_squares_batched(exponential, x0, args=args, vectorised="yes")


@pytest.mark.parametrize("method", METHODS)
def test_max_iter_ends_a_run_before_the_new_model_is_checked(method):
    """A step accepted on the last iteration ends the run on max_iter, as in the generator's loop, which never checks
    that point's gradient: the phases reported "gradient below gtol" (converged) there."""
    x0, args = exponential_batch(16, noise=0.01)
    for max_iter in range(1, 8):
        options = {"max_iter": max_iter, "gtol": 1e-4, "step_tol": 1e-14, "method": method}
        a = piazzi.least_squares_batched(exponential, x0, args=args, jac=exponential_jac, vectorised=False, **options)
        b = piazzi.least_squares_batched(exponential, x0, args=args, jac=exponential_jac, vectorised=True, **options)
        same_runs(a, b)


def test_a_damping_beyond_the_solve_dtype_is_left_to_the_generator():
    """With Marquardt damping, a damping above the largest float32 is rescaled by the generator (lam * max(D) stays
    finite); cast to float32 in the phases it overflowed, gave a zero step, and the problem left the phases with a step
    its generator would not take."""
    curvature = 1e-30

    def system(x):
        moved = x[:, 0] != 0
        loss = torch.where(moved, torch.nan, 1.0).to(torch.float64)
        g = torch.full_like(x, curvature)
        return loss, g, torch.full((len(x), 1, 1), curvature, dtype=torch.float64)

    x0 = torch.zeros(16, 1, dtype=torch.float64)
    options = {"damping": "marquardt", "solve_dtype": torch.float32, "max_rejections": 30}
    a = piazzi.least_squares_system_batched(system, x0, vectorised=False, **options)
    b = piazzi.least_squares_system_batched(system, x0, vectorised=True, **options)
    same_runs(a, b)


def test_value_losses_keep_their_dtype_through_a_hand_off(monkeypatch):
    """A float64 value_fun next to a float32 system: the losses kept for a hand-off (and the rejected trial's loss in
    its resume state) are the value_fun's, not rounded to the system's dtype."""
    kept_dtypes, rejected_dtypes = [], []
    original = piazzi._batch_driver.BatchDriver.hand_off

    def hand_off(self, i, state, kept):
        kept_dtypes.extend(reply.dtype for kind, _, reply in kept if kind == "value")
        if state.loop.rejected is not None:
            rejected_dtypes.append(state.loop.rejected[1].dtype)
        return original(self, i, state, kept)

    monkeypatch.setattr(piazzi._batch_driver.BatchDriver, "hand_off", hand_off)
    x0, (t, y) = exponential_batch(64, dtype=torch.float32, noise=0.01)

    def value_fun(x, t, y):
        return exponential_value(x.double(), t.double(), y.double())

    def system(x, t, y):  # a fifth of the curvature: the steps overshoot, and are tried again at a minimiser too
        loss, g, H = exponential_system(x, t, y)
        return loss, g, 0.2 * H

    piazzi.least_squares_system_batched(system, x0, args=(t, y), value_fun=value_fun, tau=1.0, vectorised=True)
    assert kept_dtypes and set(kept_dtypes) == {torch.float64}
    assert rejected_dtypes and torch.float64 in rejected_dtypes


@pytest.mark.parametrize("vectorised", [1, 0, 1.0, "yes"])
def test_vectorised_takes_a_bool_or_auto(vectorised):
    x0, args = exponential_batch(16)
    with pytest.raises(ValueError, match="vectorised must be"):
        piazzi.least_squares_batched(exponential, x0, args=args, vectorised=vectorised)


def test_dogleg_with_an_indefinite_curvature_raises_its_ridge_as_its_generator():
    """A double well, 0.5 x0^2 - 0.5 x1^2 + 0.25 x1^4, with its exact (indefinite near x1 = 0) Hessian: a negative
    diagonal entry takes the mean magnitude as its ridge unit, the ridge is raised where the solve gives no descent
    step (up to MAX_MU, beyond which only the Cauchy step is left), and a direction of non-positive curvature takes the
    steepest-descent step to the boundary, in the phases as in the generators."""

    def system(x):
        x0, x1 = x[:, 0], x[:, 1]
        loss = 0.5 * x0**2 - 0.5 * x1**2 + 0.25 * x1**4
        g = torch.stack([x0, -x1 + x1**3], dim=-1)
        H = torch.diag_embed(torch.stack([torch.ones_like(x0), -1.0 + 3.0 * x1**2], dim=-1))
        return loss, g, H

    gen = torch.Generator().manual_seed(3)
    x0 = torch.randn(32, 2, generator=gen, dtype=torch.float64) * torch.tensor([1.0, 0.1], dtype=torch.float64)
    for options in ({}, {"damping": "marquardt"}, {"initial_radius": 10.0}):
        a = piazzi.least_squares_system_batched(system, x0, method="dogleg", vectorised=False, **options)
        b = piazzi.least_squares_system_batched(system, x0, method="dogleg", vectorised=True, **options)
        same_runs(a, b)
        assert b.converged.all()


def test_dogleg_without_a_gauss_newton_step_takes_the_cauchy_step():
    """A zero curvature: every Gauss-Newton solve is non-finite up to MAX_MU, and each step is the steepest descent to
    the boundary, the radius growing after each accepted one."""

    def system(x):
        return x.sum(-1), torch.ones_like(x), torch.zeros(len(x), 2, 2, dtype=x.dtype)

    x0 = torch.arange(32, dtype=torch.float64).reshape(16, 2)
    a = piazzi.least_squares_system_batched(system, x0, method="dogleg", max_iter=6, vectorised=False)
    b = piazzi.least_squares_system_batched(system, x0, method="dogleg", max_iter=6, vectorised=True)
    same_runs(a, b)
    assert set(b.message) == {"max_iter reached"}


def test_dogleg_hands_a_singular_solve_to_its_generator(hand_offs):
    """A zero curvature with a float32 solve: the ridge (1e-8 times the smallest float32) rounds to zero, the
    Gauss-Newton solve is exactly singular, and the phases hand the problem to its generator, whose dense solve raises
    the LinAlgError of a single run."""

    def system(x):
        return x.sum(-1), torch.ones_like(x), torch.zeros(len(x), 2, 2, dtype=x.dtype)

    x0 = torch.arange(32, dtype=torch.float64).reshape(16, 2)
    options = {"method": "dogleg", "solve_dtype": torch.float32}
    with pytest.raises(torch.linalg.LinAlgError) as alone:
        piazzi.least_squares_system_batched(system, x0, vectorised=False, **options)
    with pytest.raises(torch.linalg.LinAlgError) as phases:
        piazzi.least_squares_system_batched(system, x0, vectorised=True, **options)
    assert str(phases.value) == str(alone.value)
    assert hand_offs["n"] >= 1


# Fits whose loss is rounded beyond 8 eps |loss| (float64, 1% noise), with the NIST benchmark's dog-leg settings: some
# end on the rounding that their rejected trials measure (_stopping.noise_after_rejection).
MEASURED = {"method": "dogleg", "step_tol": 1e-8, "ftol": 1e-14, "damping": "marquardt"}
MEASURED_MESSAGE = "predicted decrease below measured rounding noise"


def test_dogleg_measures_the_rounding_of_the_loss_in_the_phases():
    """The rounding that rejected trials along the Cauchy ray measure is a rule of the phases too: the problems that end
    on it batched take their generators' paths."""
    x0, args = exponential_batch(256, dtype=torch.float64, noise=0.01)
    a = piazzi.least_squares_batched(exponential, x0, args=args, jac=exponential_jac, vectorised=False, **MEASURED)
    b = piazzi.least_squares_batched(exponential, x0, args=args, jac=exponential_jac, vectorised=True, **MEASURED)
    same_runs(a, b)
    assert MEASURED_MESSAGE in b.message


def test_a_problem_handed_off_carries_what_its_rejected_trials_measured(monkeypatch):
    """A problem handed to its generator after a sample along the Cauchy ray resumes with that sample and the rounding
    measured so far (DoglegResume.noise): without them its generator needs two new samples, and takes another path. The
    phases hand off every problem with a sample here, before its next step."""
    carried = []
    original = dl.DoglegPhases._steps

    def steps(self, rows, fresh):
        sampled = rows.take(self.state.noise[1]) > 0
        handed = rows.where(sampled)
        carried.extend(self._resume_state(i, False).noise for i in handed.tolist())
        self._hand_off(handed, step_known=False)
        return original(self, rows.where(~sampled), fresh)

    monkeypatch.setattr(dl.DoglegPhases, "_steps", steps)
    x0, args = exponential_batch(256, dtype=torch.float64, noise=0.01)
    a = piazzi.least_squares_batched(exponential, x0, args=args, jac=exponential_jac, vectorised=False, **MEASURED)
    b = piazzi.least_squares_batched(exponential, x0, args=args, jac=exponential_jac, vectorised=True, **MEASURED)
    same_runs(a, b)
    assert carried and all(noise[1] > 0 for noise in carried)
    assert MEASURED_MESSAGE in b.message


@pytest.mark.parametrize("method", METHODS)
def test_no_free_parameters_ends_at_the_first_evaluation(method):
    """A problem with no free parameters ends before any phase computes a max-norm of its rows, where ``max_lane``
    returns 0 for an empty row (``amax`` raised): the zero is never read as a zero gradient."""
    res = piazzi.least_squares_batched(
        lambda x: x, torch.zeros(3, 0, dtype=torch.float64), method=method, vectorised=True
    )
    assert res.message == ["no free parameters"] * 3 and res.converged.all()


def far_exponential_batch(dtype):
    """64 noisy fits from starts far on both sides of the minimisers: long searches, and steps that overflow."""
    x0, args = exponential_batch(64, dtype=dtype, noise=0.3)
    return x0 * torch.linspace(-3, 4, 64, dtype=dtype)[:, None], args


@pytest.mark.parametrize("value_fun", [None, exponential_value], ids=["system", "value_fun"])
@pytest.mark.parametrize("dtype", [torch.float64, torch.float32])
@pytest.mark.parametrize("line_search", ["armijo", "gll", "zh_average"])
def test_gauss_newton_searches_from_far_starts_as_its_generator(line_search, dtype, value_fun):
    """Backtracked trials (by the system without a value_fun), failed searches, and non-monotone acceptances."""
    x0, args = far_exponential_batch(dtype)
    messages = []
    for max_backtracks in (10, 1):
        search = {"line_search": line_search, "max_backtracks": max_backtracks, "max_step": 1e3}
        options = {"args": args, "value_fun": value_fun, "method": "gn", **search}
        a = piazzi.least_squares_system_batched(exponential_system, x0, vectorised=False, **options)
        b = piazzi.least_squares_system_batched(exponential_system, x0, vectorised=True, **options)
        same_runs(a, b)
        messages += b.message
        evaluations = b.n_fun if value_fun is not None else b.n_system - b.n_iter
        assert (evaluations > 1).any()  # some searches backtrack
    assert {"line search failed", "step below step_tol"} <= set(messages)


def test_gauss_newton_takes_gradient_steps_as_its_generator():
    """Where the solve fails or gives no descent direction, the step is down the gradient: a double well with its exact
    (indefinite) Hessian, and a loss whose curvature is negative everywhere, which ends after ``max_rejections`` short
    gradient steps in a row."""

    def well(x):
        x0, x1 = x[:, 0], x[:, 1]
        g = torch.stack([x0, -x1 + x1**3], dim=-1)
        H = torch.diag_embed(torch.stack([torch.ones_like(x0), -1.0 + 3.0 * x1**2], dim=-1))
        return 0.5 * x0**2 - 0.5 * x1**2 + 0.25 * x1**4, g, H

    def slope(x):
        return 1e-6 * x.sum(-1), torch.full_like(x, 1e-6), -torch.eye(2, dtype=x.dtype).expand(len(x), 2, 2)

    def singular(x):
        return x.sum(-1), torch.ones_like(x), torch.zeros(len(x), 2, 2, dtype=x.dtype)

    gen = torch.Generator().manual_seed(3)
    x0 = torch.randn(32, 2, generator=gen, dtype=torch.float64) * torch.tensor([1.0, 0.1], dtype=torch.float64)
    messages = {}
    for system in (well, slope, singular):
        options = {"method": "gn", "max_iter": 30, "max_rejections": 5}
        a = piazzi.least_squares_system_batched(system, x0, vectorised=False, **options)
        b = piazzi.least_squares_system_batched(system, x0, vectorised=True, **options)
        same_runs(a, b)
        messages[system] = set(b.message)
    assert "step below step_tol" in messages[well]
    assert messages[slope] == {"no descent direction from the curvature model"}
    assert messages[singular] == {"max_iter reached"}


def test_gauss_newton_checks_the_system_at_a_value_only_trial_of_a_non_monotone_search():
    """A value_fun lower than the system's loss: the accepted trial's system loss fails the non-monotone test, and the
    run ends there, in the phases as in the generators (a monotone search goes on)."""
    x0, args = far_exponential_batch(torch.float64)

    def value_fun(x, t, y):
        return 0.01 * exponential_value(x, t, y)

    for line_search, disagrees in (("gll", True), ("armijo", False)):
        options = {"args": args, "value_fun": value_fun, "method": "gn", "line_search": line_search, "max_step": 1e3}
        a = piazzi.least_squares_system_batched(exponential_system, x0, vectorised=False, **options)
        b = piazzi.least_squares_system_batched(exponential_system, x0, vectorised=True, **options)
        same_runs(a, b)
        assert ("value_fun disagrees with objective at accepted trial" in b.message) == disagrees


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("loss", ["soft_l1", "cauchy"])
def test_robust_losses_take_the_paths_of_the_generators(method, loss):
    x0, args = exponential_batch(32, noise=0.05)
    options = {"args": args, "jac": exponential_jac, "method": method, "loss": loss, "f_scale": 0.05}
    a = piazzi.least_squares_batched(exponential, x0, vectorised=False, **options)
    b = piazzi.least_squares_batched(exponential, x0, vectorised=True, **options)
    same_runs(a, b)
    assert b.converged.all()


@pytest.mark.parametrize("line_search", ["armijo", "gll"])
def test_gauss_newton_stops_where_an_accepted_value_only_trial_has_no_finite_system(line_search):
    """The run ends at its last point, with a finite loss: the Armijo search moved on and returned a loss of NaN."""

    def system(x):
        f = 0.25 * (x**4).sum(-1)
        return torch.where((x.abs() < 0.9).any(-1), torch.nan, f), x**3, torch.diag_embed(x**2 / 2)

    def value_fun(x):
        return 0.25 * (x**4).sum(-1)

    x0 = -torch.linspace(1.0, 3.0, 16, dtype=torch.float64)[:, None]
    options = {"method": "gn", "value_fun": value_fun, "line_search": line_search}
    a = piazzi.least_squares_system_batched(system, x0, vectorised=False, **options)
    b = piazzi.least_squares_system_batched(system, x0, vectorised=True, **options)
    same_runs(a, b)
    assert "value_fun disagrees with objective at accepted trial" in b.message
    assert torch.isfinite(b.fun).all() and (b.x.abs() >= 0.9).all() and not b.converged.any()


@pytest.mark.parametrize("dtype", [torch.float64, torch.float32])
@pytest.mark.parametrize("no_value", [torch.nan, -torch.inf])
@pytest.mark.parametrize(
    "options",
    [
        {"method": "lm", "tau": 1e-3},
        {"method": "dogleg", "first_trial": "value"},
        {"method": "dogleg", "first_trial": "auto"},
        {"method": "dogleg", "first_trial": "value", "dogleg_type": "subspace"},
    ],
    ids=str,
)
def test_a_value_only_trial_without_a_finite_system_is_rejected(options, no_value, dtype):
    """value_fun is finite where the system's loss is not: the run moved there and ended with that loss. It now goes on
    as if value_fun had not been finite there either."""

    def value(x):
        return 0.25 * (x**4).sum(-1)

    def walled(x):
        return torch.where((x.abs() < 0.9).any(-1), no_value, value(x))

    def system(x):
        return walled(x), x**3, torch.diag_embed(3 * x**2)

    def run(value_fun, vectorised):
        return piazzi.least_squares_system_batched(
            system, x0, value_fun=value_fun, vectorised=vectorised, max_iter=40, **options
        )

    x0 = -torch.linspace(1.0, 3.0, 6, dtype=dtype)[:, None]
    res, ordinary = run(value, False), run(walled, False)
    assert torch.isfinite(res.fun).all() and (res.x <= -0.9).all()
    assert (res.n_system > ordinary.n_system).any()  # systems evaluated at trials that value_fun accepted
    assert torch.equal(res.x, ordinary.x) and res.message == ordinary.message
    assert torch.equal(res.n_iter, ordinary.n_iter)
    if options.get("dogleg_type") != "subspace":  # which the phases do not cover
        same_runs(res, run(value, True))
