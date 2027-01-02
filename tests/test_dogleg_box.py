"""Bounded least squares ported from SciPy's ``test_least_squares.py`` (``dogbox``).

For the solvers that keep iterates on a bound: :func:`piazzi.dogleg` in both regions, and Levenberg-Marquardt and
Gauss-Newton (:func:`piazzi.gauss_newton`).

Ported (BSD-3-Clause; see ``problems.py`` for the licence): ``BoundsMixin`` (``test_inconsistent``,
``test_infeasible``, ``test_wrong_number``, ``test_inconsistent_shape``, ``test_in_bounds``,
``test_bounds_shape``) and ``test_rosenbrock_bounds``, which SciPy runs for ``method="dogbox"``, and
``SparseMixin.test_with_bounds``, which SciPy runs for ``trf`` only. ``SciPy:`` in a docstring names the test.

Differences from SciPy: piazzi takes ``(loss, g, H)`` systems and has no ``jac`` argument, so the ``jac`` loops are
dropped; the ``x_scale`` loops are dropped too (``tests/test_scaled_manifold.py`` checks ``x_scale`` with bounds
against the rescaled problem), so those cases run once; bounds given as lists are refused (they are ambiguous), so
the shape test passes tensors; a lower bound equal to the upper bound fixes the variable, as in L-BFGS-B, rather than
being an error; the optimality SciPy returns as ``res.optimality`` (the gradient on the free variables) is computed
here as the max-norm of the projected gradient, which is the same thing; and BroydenTridiagonal's random bounds come
from a ``torch.Generator``, not NumPy's. Unlike ``trf``, the iterates may lie on the bounds.
"""

import math

import pytest
import torch
from problems import fun_2d_trivial, fun_broyden_tridiagonal, fun_rosenbrock, fun_trivial

import piazzi
from piazzi._bounds import projected_gradient_norm

INF = math.inf


def t(*values):
    return torch.tensor(values, dtype=torch.float64)


def optimality(fun, x, lb, ub):
    """The max-norm of the projected gradient, SciPy's ``dogbox`` optimality (the gradient on the free variables)."""
    g = piazzi.residual_model(fun)(x).g
    lb = torch.as_tensor(lb, dtype=torch.float64).expand_as(x)
    ub = torch.as_tensor(ub, dtype=torch.float64).expand_as(x)
    return projected_gradient_norm(x, g, lb, ub)


SOLVERS = {
    "box": {"method": "dogleg", "region": "box"},
    "ellipsoid": {"method": "dogleg"},
    "lm": {"method": "lm"},
    "gn": {"method": "gn"},
}


def run(solver, fun, x0, bounds=None, **kwargs):
    kwargs.setdefault("max_iter", 500)
    return piazzi.least_squares(fun, x0, bounds=bounds, **SOLVERS[solver], **kwargs)


def feasible(x, bounds):
    return bool(((x >= bounds[0]) & (x <= bounds[1])).all())


# Argument checks.


@pytest.mark.parametrize("solver", list(SOLVERS))
def test_inconsistent(solver):
    """SciPy: BoundsMixin.test_inconsistent."""
    with pytest.raises(ValueError, match="infeasible bound"):
        run(solver, fun_trivial, t(2.0), (10.0, 0.0))


@pytest.mark.parametrize("solver", list(SOLVERS))
def test_infeasible(solver):
    """SciPy: BoundsMixin.test_infeasible."""
    with pytest.raises(ValueError, match="outside bounds"):
        run(solver, fun_trivial, t(2.0), (3.0, 4.0))


@pytest.mark.parametrize("solver", list(SOLVERS))
def test_wrong_number(solver):
    """SciPy: BoundsMixin.test_wrong_number."""
    with pytest.raises(ValueError, match="pair"):
        run(solver, fun_trivial, t(2.0), (1.0, 2.0, 3.0))


@pytest.mark.parametrize("solver", list(SOLVERS))
def test_inconsistent_shape(solver):
    """SciPy: BoundsMixin.test_inconsistent_shape. A bound is a scalar or has the shape of x0: no broadcasting."""
    with pytest.raises(ValueError, match="shape"):
        run(solver, fun_trivial, t(2.0), (1.0, t(2.0, 3.0)))
    with pytest.raises(ValueError, match="shape"):
        run(solver, fun_rosenbrock, t(1.0, 2.0), (t(0.0), t(3.0, 4.0)))


# Solutions in and on the bounds.


@pytest.mark.parametrize("solver", list(SOLVERS))
def test_in_bounds(solver):
    """SciPy: BoundsMixin.test_in_bounds (the solution is inside, then exactly on the lower bound)."""
    res = run(solver, fun_trivial, t(2.0), (-1.0, 3.0))
    if solver == "lm":  # it reaches this singular minimiser of x^2 + 5, but ends there on rejected steps
        assert res.message == "too many rejected steps in a row"
    else:
        assert res.converged, res.message
    assert torch.allclose(res.x, t(0.0), atol=1e-4) and -1 <= res.x.item() <= 3
    res = run(solver, fun_trivial, t(2.0), (0.5, 3.0))
    assert res.converged, res.message
    assert res.x.item() == 0.5


@pytest.mark.parametrize("solver", list(SOLVERS))
def test_bounds_shape(solver):
    """SciPy: BoundsMixin.test_bounds_shape."""
    x0 = t(1.0, 1.0)
    run_ = lambda b: run(solver, fun_2d_trivial, x0, b).x  # noqa: E731
    assert torch.allclose(run(solver, fun_2d_trivial, x0).x, t(0.0, 0.0), atol=1e-6)
    assert torch.equal(run_((0.5, t(2.0, 2.0))), t(0.5, 0.5))
    assert torch.equal(run_((t(0.3, 0.2), 3.0)), t(0.3, 0.2))
    assert torch.allclose(run_((t(-1.0, 0.5), t(1.0, 3.0))), t(0.0, 0.5), atol=1e-5)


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
@pytest.mark.parametrize("solver", list(SOLVERS))
def test_rosenbrock_bounds(x0, lb, ub, solver):
    """SciPy: test_rosenbrock_bounds, for method='dogbox'."""
    bounds = (torch.as_tensor(lb, dtype=torch.float64), torch.as_tensor(ub, dtype=torch.float64))
    bounds = tuple(b.expand(2).clone() if b.dim() == 0 else b for b in bounds)
    # SciPy's xtol is 1e-8: piazzi's step_tol (absolute, 1e-5 by default) is tightened to match.
    res = run(solver, fun_rosenbrock, t(*x0), bounds, gtol=1e-8, step_tol=1e-10)
    assert res.converged, res.message
    assert optimality(fun_rosenbrock, res.x, *bounds) < 1e-5, res
    assert feasible(res.x, bounds)


def broyden_with_bounds(n=100, seed=123440):
    """SciPy's BroydenTridiagonal with random bounds around x0 = -1 (from a ``torch.Generator``)."""
    g = torch.Generator().manual_seed(seed)
    noise = lambda: 0.1 * torch.randn(n, generator=g, dtype=torch.float64)  # noqa: E731
    lb = torch.linspace(-2, -1.5, n, dtype=torch.float64) + noise()
    ub = torch.linspace(-0.8, 0.0, n, dtype=torch.float64) + noise()
    x0 = -torch.ones(n, dtype=torch.float64) + noise()
    return torch.minimum(torch.maximum(x0, lb), ub), lb, ub


@pytest.mark.parametrize("solver", list(SOLVERS))
@pytest.mark.parametrize("which", ["lb", "ub", "both"])
def test_with_bounds(which, solver):
    """SciPy: SparseMixin.test_with_bounds (BroydenTridiagonal with a lower, an upper, or both bounds)."""
    x0, lb, ub = broyden_with_bounds()
    inf = torch.full_like(x0, INF)
    bounds = {"lb": (lb, inf), "ub": (-inf, ub), "both": (lb, ub)}[which]
    res = run(solver, fun_broyden_tridiagonal, x0, bounds, gtol=1e-10, step_tol=1e-12)
    assert res.converged, res.message
    assert optimality(fun_broyden_tridiagonal, res.x, *bounds) < 1e-8, res.message
    assert feasible(res.x, bounds)
