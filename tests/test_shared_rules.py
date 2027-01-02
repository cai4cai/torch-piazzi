"""The rules that single runs and the vectorised phases share are written once, for tensors (issue 200)."""

from __future__ import annotations

import random
import re
from pathlib import Path

import pytest
import torch

from piazzi._levenberg_marquardt import damping_after_accept
from piazzi._stopping import over
from piazzi._tensors import flag, num

SOURCES = Path(__file__).parent.parent / "src" / "piazzi"
RULE_MODULES = (
    "_stopping",
    "_lbfgs",
    "_hzcg",
    "_line_search",
    "_dogleg",
    "_levenberg_marquardt",
    "_gauss_newton",
    "_trf",
)


def test_no_shared_rule_tests_whether_its_argument_is_a_tensor():
    """A rule with a branch for floats and one for tensors can drift apart: single runs pass 0-d tensors instead."""
    found = [
        name
        for name in RULE_MODULES
        if re.search(r"isinstance\([^)]*torch\.Tensor\)", (SOURCES / f"{name}.py").read_text())
    ]
    assert not found, found


def test_over_divides_as_python_does():
    rng = random.Random(0)
    for _ in range(2000):
        a, b = rng.uniform(-9, 9), rng.uniform(0.1, 9)
        assert over(a, num(b)).item() == a / b


def test_damping_after_accept_cubes_as_python_does():
    """``tensor ** 3`` is ``x * x * x``, which rounds differently from Python's ``x ** 3`` in a quarter of the cases.

    And the damping falls by 333 where the model predicted the decrease to within 1 %.
    """
    rng = random.Random(1)
    for _ in range(2000):
        lam, rho = rng.uniform(1e-3, 9), rng.uniform(-1, 3)
        factor = 0.003 if abs(rho - 1.0) <= 0.01 else max(1.0 / 3.0, 1.0 - (2.0 * rho - 1.0) ** 3)
        want = max(min(lam, 0.0), lam * factor)
        assert float(damping_after_accept(num(lam), num(rho), num(0.0))) == want


@pytest.mark.parametrize(
    ("rho", "factor"),
    [(1.0, 0.003), (0.991, 0.003), (1.009, 0.003), (0.989, 1 / 3), (1.011, 1 / 3), (0.5, 1.0), (3.0, 1 / 3)],
)
def test_damping_falls_faster_after_a_step_that_the_model_predicted(rho, factor):
    assert float(damping_after_accept(num(2.0), num(rho), num(0.0))) == pytest.approx(2.0 * factor, rel=1e-12)
    # Never below the floor.
    assert float(damping_after_accept(num(2.0), num(rho), num(1.5))) == pytest.approx(max(1.5, 2.0 * factor))


def test_scalars_are_cpu_tensors_even_under_a_default_device():
    with torch.device("meta"):
        assert num(1.5).device.type == "cpu" and flag(True).device.type == "cpu"


def test_a_nan_propagates_through_the_clamped_rules():
    """A NaN input gives a NaN (never a finite value that hides it): ``torch.fmax`` would drop it, and
    ``gain_ratio`` would then divide by the ``1e-20`` floor."""
    from piazzi._lbfgs import first_step
    from piazzi._stopping import gain_ratio

    nan = num(float("nan"))
    assert torch.isnan(gain_ratio(num(1.0), nan))
    assert torch.isnan(damping_after_accept(num(1.0), nan, num(0.0)))
    assert torch.isnan(first_step(1.0, flag(False), nan, num(1.0), 1.0, num(-1.0), num(0.0), flag(True))[0])
    assert torch.isnan(first_step(1.0, flag(True), num(1.0), nan, 1.0, num(-1.0), num(0.0), flag(False))[0])
