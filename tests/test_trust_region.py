"""The trust-region loop shared by dogleg and Levenberg-Marquardt (``piazzi._trust_region``)."""

import math

import pytest
import torch

import piazzi
from piazzi._evaluation import SystemEvaluator
from piazzi._requests import run as run_requests
from piazzi._results import RunReport
from piazzi._trust_region import Step, trust_region
from piazzi.benchmark import get_problem

D = torch.float64


@pytest.mark.slow  # one rounding-dependent path; test_a_repeated_point_is_searched_again_along_a_new_direction
def test_a_repeated_point_from_a_new_direction_is_searched_again():  # guards the rule on every platform
    """With bounds, a trial point can repeat while its direction changes: the bounds clip a shrinking step to the same
    corner. Its loss is reused, but the line search along the new direction tries new points. Rejecting it as the same
    trial (as for an identical one) stalled subspace dogleg on MGH 11 with bounds from 10 x0: every trial was the
    clipped point, and the run ended "too many rejected steps in a row" after 20 iterations without an evaluation."""
    pb = get_problem("mgh.pb11", dtype=D, bounded=True)
    assert pb.bounds is not None
    x0 = torch.minimum(torch.maximum(pb.starts[1].clone(), pb.bounds[0]), pb.bounds[1])
    res = piazzi.least_squares(
        pb.fun, x0, method="dogleg", dogleg_type="subspace", damping="marquardt", bounds=pb.bounds, max_iter=150
    )
    assert res.converged, res.message
    assert pb.log_relative_error(res.fun.item()) > 4


class FixedStep:
    """A strategy whose step never changes: an uphill one, rejected at every iteration."""

    def __init__(self, step):
        self.step, self.rejections = step, 0

    def start(self, mc):
        pass

    def linearise(self, x, mc, box, free, g_max):
        pass

    def compute_step(self, first):
        return Step(self.step)

    def step_invalid(self, give_up):
        raise AssertionError("never invalid")

    def step_accepted(self, trial):
        raise AssertionError("an uphill step is never accepted")

    def step_rejected(self, trial):
        self.rejections += 1
        assert trial.repeated == trial.identical == (self.rejections > 1)
        return True, None


@pytest.mark.parametrize("bounded", [False, True])
def test_an_identical_trial_is_neither_evaluated_nor_searched_again(bounded):
    """The same step from the same point is the same trial: its loss is reused, with or without bounds."""
    target = torch.tensor([2.0, 3.0], dtype=D)
    bounds = (torch.full((2,), -10.0, dtype=D), torch.full((2,), 10.0, dtype=D)) if bounded else None
    points = []

    def system(x):
        points.append(x.clone())
        return piazzi.residual_model(lambda v: v - target)(x)

    x0 = torch.zeros(2, dtype=D)
    run = RunReport(x0.shape, None)
    evaluator = SystemEvaluator(system, None, run, has_aux=False, solve_device="cpu", solve_dtype=D)
    strategy = FixedStep(torch.tensor([-1.0, -1.0], dtype=D))
    res = run_requests(
        trust_region(
            strategy,
            run,
            evaluator,
            x0,
            manifold=None,
            limits=bounds,
            projected=bounds is not None,
            max_iter=100,
            max_rejections=5,
            max_line_search_iter=20,
            first_trial="system",
            min_gain=0.0,
            step_tol=1e-8,
            ftol=0.0,
            gtol=0.0,
            monotone=False,
            solve_device="cpu",
            solve_dtype=D,
        )
    )
    assert (res.message, res.n_iter, strategy.rejections) == ("too many rejected steps in a row", 5, 5)
    assert res.n_system == len(points) == 2  # x0 and the one trial point
    torch.testing.assert_close(res.x, x0, rtol=0, atol=0)


def run_loop(strategy, system, x0, bounds=None, **options):
    """The shared loop with a test strategy, on the system alone (no value_fun)."""
    run = RunReport(x0.shape, None)
    evaluator = SystemEvaluator(system, None, run, has_aux=False, solve_device="cpu", solve_dtype=D)
    settings = {
        "manifold": None,
        "limits": bounds,
        "projected": bounds is not None,
        "max_iter": 100,
        "max_rejections": 5,
        "max_line_search_iter": 20,
        "first_trial": "system",
        "min_gain": 0.0,
        "step_tol": 1e-8,
        "ftol": 0.0,
        "gtol": 0.0,
        "monotone": False,
        "solve_device": "cpu",
        "solve_dtype": D,
    }
    settings.update(options)
    return run_requests(trust_region(strategy, run, evaluator, x0, **settings))


class Steps:
    """A strategy that takes the given steps in turn, one per trial, and records what the loop told it."""

    def __init__(self, steps):
        self.steps, self.k, self.accepted = steps, 0, []

    def start(self, mc):
        pass

    def linearise(self, x, mc, box, free, g_max):
        pass

    def compute_step(self, first):
        return Step(self.steps[min(self.k, len(self.steps) - 1)])

    def step_invalid(self, give_up):
        raise AssertionError("never invalid")

    def step_accepted(self, trial):
        self.accepted.append(trial)
        return True, None  # converged: the run ends at the first accepted step

    def step_rejected(self, trial):
        self.k += 1
        return True, None


def quadratic(x):
    """``2 (x_0 - 0.6)^2 + 4 (x_1 - 0.1)^2``, as a system ``(loss, g, H)``."""
    c = torch.tensor([0.6, 0.1], dtype=D)
    w = torch.tensor([2.0, 4.0], dtype=D)
    return (w * (x - c).square()).sum(), 2 * w * (x - c), torch.diag(2 * w)


def test_a_repeated_point_is_searched_again_along_a_new_direction():
    """The steps (10, 10 / 2^k) all clip to the corner (1, 1), which is rejected; the projected path along each goes
    through a different point, (1, 1 / 2^k) at the first bound. Searching only from new points (LM's rule of #186)
    rejected the repeated corner without a search, and accepted a step only after three rejections or more."""
    bounds = (torch.full((2,), -1.0, dtype=D), torch.full((2,), 1.0, dtype=D))
    strategy = Steps([torch.tensor([10.0, 10.0 / 2**k], dtype=D) for k in range(6)])
    res = run_loop(strategy, quadratic, torch.zeros(2, dtype=D), bounds)
    assert res.message == "step below step_tol"
    (trial,) = strategy.accepted
    assert trial.repeated and trial.searched and not trial.identical
    assert strategy.k < 3
    assert res.fun.item() < quadratic(torch.zeros(2, dtype=D))[0].item()


def test_a_repeated_point_is_not_accepted_nor_evaluated_again():
    """At x = 1e16 (float64 spacing 2) the steps 1.9999 and 2.0001 round to the same point, whose loss equals the
    current one. The first step's model predicts a decrease, so it is rejected; the second's predicts a rise
    (``pred <= 0`` with no rise of the loss), which would accept the same point again and evaluate the system there a
    second time, its model having been let go."""
    points = []

    def system(x):
        points.append(x.clone())
        return torch.tensor(5.0, dtype=D), torch.tensor([-1.0], dtype=D), torch.ones(1, 1, dtype=D)

    strategy = Steps([torch.tensor([1.9999], dtype=D), torch.tensor([2.0001], dtype=D)])
    res = run_loop(strategy, system, torch.tensor([1e16], dtype=D), max_rejections=3)
    assert res.message == "too many rejected steps in a row" and not strategy.accepted
    assert len(points) == len({tuple(p.tolist()) for p in points}) == res.n_system == 2


def test_lm_counts_a_searched_repeated_point_as_a_rejection():
    """Bounded Levenberg-Marquardt at a corner: every damped step clips to (1, 1), from directions that turn as the
    damping grows, and every point but the start has an infinite loss. Each repeated corner runs a projected search
    of about 20 evaluations; left out of max_rejections while the damping grew, they took the run to 14 iterations
    instead of 5."""
    g = torch.tensor([-100.0, -100.0], dtype=D)
    H = torch.diag(torch.tensor([1e-6, 1.0], dtype=D))

    def loss(x):
        return torch.tensor(math.inf if x.abs().max() > 0 else 1.0, dtype=D)

    res = piazzi.gauss_newton(
        lambda x: (loss(x), g, H),
        torch.zeros(2, dtype=D),
        value_fun=loss,
        bounds=(-1.0, 1.0),
        tau=1e-12,
        max_step=math.inf,  # uncapped: both coordinates of every damped step reach their bounds
        max_rejections=5,
        max_iter=100,
    )
    assert not res.converged and res.message == "too many rejected steps in a row"
    assert res.n_iter == 5
