"""Check iterative solve counts and the opt-in forcing tolerance."""

import pytest
import torch

import piazzi


def quadratic():
    diagonal = torch.linspace(1.0, 10.0, 32, dtype=torch.float64)
    start = torch.zeros_like(diagonal)

    def system(x):
        r = x - 1
        return piazzi.LocalQuadraticModel.from_operator(
            0.5 * (r @ (diagonal * r)), diagonal * r, lambda v: diagonal * v
        )

    return system, start


@pytest.mark.parametrize("solver", [None, "qr", piazzi.dense_solver])
def test_inexact_policy_rejects_non_iterative_solver_before_evaluating(solver):
    def system(x):
        pytest.fail("evaluated the system before checking the solver")

    with pytest.raises(ValueError, match="built-in iterative linear solver"):
        piazzi.gauss_newton(system, torch.zeros(1), linear_solver=solver, inexact_linear=True)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("method", ["gn", "lm"])
def test_inexact_solve_converges_when_early_steps_are_capped(dtype, method):
    pytest.importorskip("torchsparsegradutils")
    target = torch.tensor([1.0, 2.0], dtype=dtype)
    accepted = []
    res = piazzi.least_squares(
        lambda x: x - target,
        torch.zeros_like(target),
        method=method,
        linear_solver=piazzi.cg_solver(),
        inexact_linear=True,
        max_step=0.25,
        callback=lambda info: accepted.append(info.fun.item()) if info.accepted else None,
    )
    assert res.converged, res.message
    assert accepted == sorted(accepted, reverse=True)
    torch.testing.assert_close(res.x, target)


def test_capped_gauss_newton_checks_the_uncapped_residual_at_working_precision():
    pytest.importorskip("torchsparsegradutils")
    x0 = torch.tensor([1e8], dtype=torch.float32)

    def system(x):
        # The exact minimiser is between representable float32 points; the cap is smaller still.
        g = (x.double() - (1e8 + 1)).float()
        return 0.5 * g.square().sum(), g, x.new_ones((1, 1))

    res = piazzi.gauss_newton(
        system,
        x0,
        method="gn",
        linear_solver=piazzi.cg_solver(),
        inexact_linear=True,
        max_step=0.25,
    )
    assert res.converged and res.message == "step below the resolution of x"
    assert res.n_system == 1
    torch.testing.assert_close(res.x, x0)


def test_inexact_lm_checks_rounding_noise_without_accepting_the_higher_loss():
    pytest.importorskip("torchsparsegradutils")
    x0 = torch.zeros(1)
    eps = torch.finfo(x0.dtype).eps
    rejected = []

    def system(x):
        # The decrease predicted by the local model is smaller than one ulp of the loss.
        loss = 1.0 + eps * (x != 0).to(x.dtype).sum()
        return loss, x - 1e-5, x.new_ones((1, 1))

    res = piazzi.gauss_newton(
        system,
        x0,
        method="lm",
        linear_solver=piazzi.cg_solver(),
        inexact_linear=True,
        step_tol=2e-5,
        callback=rejected.append,
    )
    assert res.converged and res.message == "predicted decrease below rounding noise"
    assert res.n_system == 2 and len(rejected) == 1 and not rejected[0].accepted
    assert res.fun.item() == 1.0
    torch.testing.assert_close(res.x, x0)


@pytest.mark.parametrize("method", ["gn", "lm"])
@pytest.mark.parametrize("inexact", [False, True])
def test_reports_cg_iterations_and_uses_run_local_tolerance(monkeypatch, method, inexact):
    backend = pytest.importorskip("torchsparsegradutils.utils")
    real_cg = backend.linear_cg
    backend_calls = []

    def spy(*args, **kwargs):
        step, info = real_cg(*args, **kwargs)
        backend_calls.append((info.iterations, kwargs["tolerance"]))
        return step, info

    monkeypatch.setattr(backend, "linear_cg", spy)
    solver = piazzi.cg_solver(preconditioner=None, tol=1e-10)
    system, start = quadratic()
    trace = []

    def run(callback=None):
        return piazzi.least_squares_system(
            system,
            start,
            method=method,
            linear_solver=solver,
            inexact_linear=inexact,
            callback=callback,
            gtol=1e-9,
            step_tol=1e-8,
        )

    def record(info):
        trace.append(info)
        if len(trace) == 1:
            start_index = len(backend_calls)
            nested = run()
            assert nested.n_linear_iter == sum(count for count, _ in backend_calls[start_index:])
            del backend_calls[start_index:]

    res = run(record)
    assert res.converged, res.message
    torch.testing.assert_close(res.x, torch.ones_like(start))
    assert res.n_linear_iter == sum(count for count, _ in backend_calls) == trace[-1].n_linear_iter
    assert res.n_linear_iter > 0
    tolerances = [tol for _, tol in backend_calls]
    if inexact:
        assert tolerances[0] == 0.1 and min(tolerances) < tolerances[0]
    else:
        assert set(tolerances) == {1e-10}


@pytest.mark.parametrize("strategy", ["lsmr", "schur", "custom"])
def test_linear_iteration_coverage(strategy):
    j = torch.diag(torch.tensor([1.0, 2.0, 3.0], dtype=torch.float64))
    x0 = j.new_zeros(3)
    if strategy != "custom":
        pytest.importorskip("torchsparsegradutils")
    if strategy == "lsmr":
        solver = piazzi.lsmr_solver()
    elif strategy == "schur":
        solver = piazzi.iterative_schur_solver(n_eliminate=1, block_size=1)
    else:
        calls = []

        def solver(model, damping):
            calls.append(damping)
            return piazzi.dense_solver(model, damping)

    infos = []
    result = piazzi.least_squares(lambda x: j @ (x - 1), x0, linear_solver=solver, callback=infos.append, gtol=1e-9)
    assert result.converged, result.message
    assert result.n_linear_iter == infos[-1].n_linear_iter
    if strategy == "custom":
        assert calls and result.n_linear_iter == 0
    else:
        assert result.n_linear_iter > 0


def test_cg_breakdown_counts_the_iterations_made():
    pytest.importorskip("torchsparsegradutils")
    diagonal = torch.tensor([1.0, 2.0, -3.0, 4.0], dtype=torch.float64)  # indefinite: CG breaks down
    g = torch.ones_like(diagonal)
    model = piazzi.LocalQuadraticModel.from_operator(torch.zeros(()), g, lambda v: diagonal * v)
    counted = []
    step = model._solve(
        torch.zeros_like(diagonal), piazzi.cg_solver(preconditioner=None), report_iterations=counted.append
    )
    assert torch.isfinite(step).all()
    assert len(counted) == 1 and counted[0] > 0


@pytest.mark.parametrize("method", ["gn", "lm"])
def test_inexact_distance_check_falls_back_to_the_ridged_step_on_a_singular_h(method):
    pytest.importorskip("torchsparsegradutils")
    # Two copies of one parameter: H is singular, so the undamped solve has no small residual. The residuals are not all
    # zero at the minimiser, x[0] + x[1] = 2.12: the gradient there is a rounding error, not exactly zero, which would
    # end the run before the check.
    res = piazzi.least_squares(
        lambda x: torch.stack([x[0] + x[1] - 2.0, x[2] - 3.0, 0.5 * (x[0] + x[1]) - 1.3]),
        torch.zeros(3, dtype=torch.float64),
        method=method,
        linear_solver=piazzi.cg_solver(preconditioner=None, tol=1e-12),
        inexact_linear=True,
        gtol=0.0,
        ftol=0.0,
        step_tol=1e-6,
    )
    assert res.converged and "step below step_tol" in res.message, res.message
    assert res.x[0].item() + res.x[1].item() == pytest.approx(2.12, abs=1e-6)
    assert res.x[2].item() == pytest.approx(3.0, abs=1e-6)
