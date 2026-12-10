"""Levenberg-Marquardt when its damping is out of the scale of the step: too small to change it, or so large that the
step changes nothing measurable.

Both ended a run with ``"too many rejected steps in a row"`` (``converged=False``), at a minimiser or far from one:

- A damping below the rounding of ``H + lam D`` (accepted steps lower it by up to 3 each) gave the same trial point at
  every rejection, which was evaluated again each time, and doubling did not bring the damping to a level that changes
  the step within ``max_rejections``. A trial point equal to the last rejected one now reuses its loss (with bounds,
  without a new line search), and does not count as a rejection while the damping can still grow.
- A damping so large that the trial cannot change the loss measurably was only raised further. The lightly damped
  Gauss-Newton step is now tried once from such a point; if it is accepted the damping drops to its light ridge, and
  if it is rejected while changing the loss by no more than the rounding noise (a descent step), neither the damped
  steps nor the model's own step can change the loss measurably: the run ends as converged, with the message
  ``"Gauss-Newton step below rounding noise"``.
"""

import math

import torch

import piazzi

D = torch.float64


def recording(fun):
    """``(system, value_fun, points)``: the system and value function of ``fun``, which record every point."""
    points = []
    model = piazzi.residual_model(fun)

    def system(x):
        points.append(x.detach().clone())
        return model(x)

    def value(x):
        points.append(x.detach().clone())
        return 0.5 * fun(x).square().sum()

    return system, value, points


def test_a_repeated_trial_point_is_not_evaluated_again():
    """A linear solver that ignores the damping returns the same (uphill) step at every rejection: the old loop
    evaluated the same trial point 19 times more, 21 evaluations at 2 points."""
    target = torch.tensor([2.0, 3.0], dtype=D)
    system, value, points = recording(lambda x: x - target)

    def stubborn(model, ridge):
        return 0.5 * model.g

    res = piazzi.gauss_newton(system, torch.zeros(2, dtype=D), value_fun=value, linear_solver=stubborn)
    assert not res.converged and res.message == "too many rejected steps in a row"
    assert len(points) == len({tuple(p.tolist()) for p in points}) == res.n_system + res.n_fun == 2


def test_a_repeated_trial_point_is_not_searched_again_with_bounds():
    """With bounds, a rejected trial is followed by the projected line search: a step that ignores the damping comes
    back at every rejection, and its search points were evaluated again each time. Here every point but the start has
    an infinite loss, so every trial and every search fails."""
    target = torch.tensor([2.0, 3.0], dtype=D)
    points = []

    def loss(x):
        return torch.tensor(math.inf if x.abs().max() > 0 else 6.5, dtype=D)

    def system(x):  # the gradient and Hessian of 0.5 |x - target|^2
        points.append(x.detach().clone())
        return loss(x), x - target, torch.eye(2, dtype=D)

    def value(x):
        points.append(x.detach().clone())
        return loss(x)

    res = piazzi.gauss_newton(
        system,
        torch.zeros(2, dtype=D),
        value_fun=value,
        linear_solver=lambda model, ridge: -model.g,
        bounds=(-10.0, 10.0),
    )
    assert not res.converged and res.message == "too many rejected steps in a row"
    assert len(points) == len({tuple(p.tolist()) for p in points}) == res.n_system + res.n_fun


def test_a_damping_that_cannot_move_x_falls_back_to_the_gauss_newton_step():
    """With tau = 1e20 every damped trial is too short to change the loss measurably: the old loop raised the damping
    further at each rejection and never moved, with or without bounds."""
    target = torch.tensor([2.0, -3.0, 0.5], dtype=D)
    A = torch.tensor([[2.0, 0.3, 0.0], [0.3, 1.0, 0.2], [0.0, 0.2, 4.0]], dtype=D)

    def fun(x):
        return A @ (x - target)

    x0 = torch.zeros(3, dtype=D)
    res = piazzi.least_squares(fun, x0, tau=1e20)
    assert res.converged, res.message
    assert torch.allclose(res.x, target, atol=1e-8)
    bounded = piazzi.least_squares(fun, x0, tau=1e20, bounds=(-1.0, 1.0))
    assert bounded.converged, bounded.message
    ref = piazzi.least_squares(fun, x0, method="trf", bounds=(-1.0, 1.0), step_tol=1e-12)
    assert torch.allclose(bounded.x, ref.x, atol=1e-6)


def test_a_gauss_newton_step_within_the_noise_ends_the_run():
    """A flat loss whose model still predicts a decrease (g = H = 1e-6): every trial is rejected, the damped ones
    shrink below the noise, and the Gauss-Newton step, predicted to gain 5e-7, changes the loss by nothing. The old
    loop spent its rejections there; every point is a minimiser of a constant loss."""

    def system(x):
        return torch.tensor(5.0, dtype=D), torch.full((1,), 1e-6, dtype=D), torch.full((1, 1), 1e-6, dtype=D)

    res = piazzi.gauss_newton(system, torch.zeros(1, dtype=D))
    assert res.converged and res.message == "Gauss-Newton step below rounding noise", res.message


def test_an_uphill_step_within_the_noise_is_no_evidence():
    """A linear solver whose steps go uphill: once the damping is huge they change the loss by less than the noise, but
    they say nothing about a minimiser."""
    res = piazzi.least_squares(
        lambda x: x - 1.0,
        torch.zeros(1, dtype=D),
        linear_solver=lambda model, ridge: model.g / (model.diag() + ridge),
        max_rejections=60,
    )
    assert not res.converged, res.message
