"""Tests of the NLopt wrapper, :mod:`piazzi.nlopt` (skipped without the ``nlopt`` package)."""

import pytest
import torch

import piazzi

pytest.importorskip("nlopt")
import piazzi.nlopt  # noqa: E402

TARGET = torch.tensor([1.0, -2.0], dtype=torch.float64)


def bowl(x):
    return ((x - TARGET.to(x)) ** 2).sum()


def test_bobyqa_finds_the_minimiser():
    res = piazzi.nlopt.minimize(bowl, torch.zeros(2, dtype=torch.float64), "LN_BOBYQA")
    assert res.converged, res.message
    assert torch.allclose(res.x, TARGET, atol=1e-5)
    assert res.fun.item() < 1e-10


def test_value_only_methods_count_n_fun_and_gradient_methods_n_fun_grad():
    x0 = torch.zeros(2, dtype=torch.float64)
    derivative_free = piazzi.nlopt.minimize(bowl, x0, "LN_NEWUOA")
    assert derivative_free.n_fun > 0
    assert derivative_free.n_fun_grad == 0

    gradient = piazzi.nlopt.minimize(bowl, x0, "LD_LBFGS")
    assert gradient.n_fun_grad > 0
    assert gradient.n_fun == 0
    assert torch.allclose(gradient.x, TARGET, atol=1e-5)


def test_callback_can_stop_the_run():
    seen = []

    def stop_after_two(info):
        seen.append(info.iteration)
        return len(seen) >= 2

    res = piazzi.nlopt.minimize(bowl, torch.zeros(2, dtype=torch.float64), "LN_BOBYQA", callback=stop_after_two)
    assert seen == [0, 1]
    assert not res.converged
    assert res.message == "stopped by callback"


def test_exception_from_fun_propagates():
    def broken(x):
        raise ValueError("objective failed")

    with pytest.raises(ValueError, match="objective failed"):
        piazzi.nlopt.minimize(broken, torch.zeros(2, dtype=torch.float64), "LN_BOBYQA")


def test_non_finite_values_are_never_the_best_point():
    def guarded(x):
        # NaN for x[0] > 0.5: the solver must step around it, never report it.
        return torch.where(x[0] > 0.5, torch.tensor(float("nan"), dtype=x.dtype), bowl(x))

    res = piazzi.nlopt.minimize(guarded, torch.zeros(2, dtype=torch.float64), "LN_NEWUOA")
    assert torch.isfinite(res.fun)
    assert res.x[0] <= 0.5


def test_float32_converges_with_float32_tolerances():
    x0 = torch.zeros(2, dtype=torch.float32)
    res = piazzi.nlopt.minimize(bowl, x0, "LN_BOBYQA")
    assert res.x.dtype == torch.float32
    assert torch.allclose(res.x, TARGET.float(), atol=1e-3)


def test_registered_with_piazzi_minimize():
    res = piazzi.minimize(bowl, torch.zeros(2, dtype=torch.float64), method="nlopt-ln_bobyqa")
    assert torch.allclose(res.x, TARGET, atol=1e-5)
