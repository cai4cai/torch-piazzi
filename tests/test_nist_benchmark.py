"""Non-regression test on the NIST StRD benchmark, for every piazzi solver (slow: not run by default).

Run it with ``uv run pytest -m slow tests/test_nist_benchmark.py`` whenever a change could affect how a
solver behaves (iteration logic, damping, trust regions, line searches, linear solvers, tolerances,
stopping rules, the finite-difference or Jacobian code) and when a solver is added: see AGENTS.md.

Each (solver, problem, start) run is compared with ``tests/nist_baseline.json``:

- a run that reached 5 correct digits must not lose more than one digit (platforms differ in rounding), so it
  stays solved unless it was close to the threshold;
- it must not need many more evaluations (25 % and a few more): evaluations are what piazzi saves;
- a run that did not solve the problem must not newly claim ``converged=True``.

Improvements pass. After a confirmed improvement, regenerate the baseline (``uv run python scripts/nist_baseline.py``)
to keep it: see AGENTS.md.
The problems, the scoring and the solver settings come from the tagged cells of
``notebooks/nist_strd.ipynb`` (see ``nist_benchmark.py``).
"""

from __future__ import annotations

import known_failures
import pytest
import torch
from nist_benchmark import Benchmark, key, read_baseline

pytestmark = pytest.mark.slow

BASELINE = read_baseline()
DIGITS_SLACK = 1.0  # digits a solved run may lose, for platform differences in rounding
EVALS_SLACK = 1.25, 5  # a solved run may use this factor of its baseline evaluations, plus this many

# Runs whose digits dropped on purpose: dogleg now stops at a stationary model instead of taking extra steps
# (fewer evaluations, 137 instead of 139 and 14 instead of 28, at the price of digits). The baseline keeps the
# digits of main, so that a later change cannot lose them unnoticed; the floor here is what is accepted today.
KNOWN_DIGIT_LOSSES = {"dogleg|Lanczos2|1": 6.0, "dogleg|Misra1c|1": 7.3}

# The HZCG entries use the least digits and greatest evaluation count observed on
# CPU (default and compatible kernels) and CUDA. Thus a precision or count target
# applies only when the case was solved in every measured configuration.


@pytest.fixture(scope="module")
def bench():
    default_dtype = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)  # the notebook runs in float64
    try:
        try:
            yield Benchmark()
        except (OSError, ValueError) as err:  # the NIST files are downloaded the first time (or are not NIST files)
            pytest.skip(f"NIST data is not available: {err}")
    finally:
        torch.set_default_dtype(default_dtype)


def test_baseline_covers_the_notebook(bench):
    """Adding a solver or a problem to the notebook needs a regenerated baseline."""
    expected = {key(s, p, st) for s in bench.solvers for p in bench.problems for st in (0, 1)}
    assert expected == set(BASELINE), (
        "tests/nist_baseline.json is out of date: run uv run python scripts/nist_baseline.py. "
        f"Missing: {sorted(expected - set(BASELINE))[:5]}; stale: {sorted(set(BASELINE) - expected)[:5]}"
    )


# Solvers whose path depends abruptly on the first trials (a tiny initial damping makes the first accepted step, and
# so the basin, sensitive to the last bits): a difference in rounding on another platform can send a run elsewhere
# without any regression. Their failures are reported as xfail, not as failures.
ABRUPT = {"lm tau=1e-14"}
RUNS = [
    pytest.param(k, marks=pytest.mark.xfail(strict=False, reason="the path depends abruptly on tau"))
    if k.split("|")[0] in ABRUPT
    else pytest.param(k, marks=known_failures.marks(k))
    for k in sorted(BASELINE)
]


@pytest.mark.parametrize("run_key", RUNS)
def test_no_regression(bench, run_key):
    solver, problem, start = run_key.split("|")
    if solver.startswith("torchmin"):
        # Not importorskip("torchmin"): that imports pytorch-minimize without piazzi's torch.jit.script stand-in, so on
        # PyTorch 2.16 it raised AttributeError (not ImportError) and the run failed instead of skipping or running.
        # Not importorskip("piazzi.torchmin") either: it re-raises a plain ImportError, which importorskip does not
        # skip on (only ModuleNotFoundError).
        try:
            import piazzi.torchmin  # noqa: F401
        except ImportError:
            pytest.skip("pytorch-minimize is not installed")
    before = BASELINE[run_key]
    after = bench.run(solver, problem, int(start) - 1)
    solved = bench.solved
    if before["lre"] >= solved:
        # No separate "still solved" test: a run just above the threshold may lose a digit on another platform.
        floor = KNOWN_DIGIT_LOSSES.get(run_key, before["lre"] - DIGITS_SLACK)
        assert after["lre"] >= floor, f"{run_key} lost digits or is no longer solved: {before} -> {after}"
        factor, extra = EVALS_SLACK
        assert after["evals"] <= factor * before["evals"] + extra, (
            f"{run_key} needs more evaluations: {before} -> {after}"
        )
    else:
        known_plateau = before["converged"]  # it already claimed convergence on a wrong answer
        new_claim = after["converged"] and after["lre"] < solved and not known_plateau
        assert not new_claim, f"{run_key} now reports converged=True on a wrong answer: {before} -> {after}"
