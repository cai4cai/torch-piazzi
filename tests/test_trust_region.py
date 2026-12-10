"""The trust-region loop shared by dogleg and Levenberg-Marquardt (``piazzi._trust_region``)."""

import pytest
import torch

import piazzi
from piazzi._evaluation import SystemEvaluator
from piazzi._results import RunReport
from piazzi._trust_region import Step, trust_region
from piazzi.benchmark import get_problem

D = torch.float64


def test_a_repeated_point_from_a_new_direction_is_searched_again():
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
    res = trust_region(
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
    assert (res.message, res.n_iter, strategy.rejections) == ("too many rejected steps in a row", 5, 5)
    assert res.n_system == len(points) == 2  # x0 and the one trial point
    torch.testing.assert_close(res.x, x0, rtol=0, atol=0)
