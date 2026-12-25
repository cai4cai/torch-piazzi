"""Non-regression test on the Moré-Garbow-Hillstrom benchmark, for piazzi's solvers.

Each (solver, problem, start) run is compared with ``tests/mgh_baseline.json``:

- a run that solved the problem (4 correct digits of the cost, as Ceres counts) must not lose more than one digit
  (platforms differ in rounding), so it stays solved unless it was close to the threshold, and a run with more than
  ``MARGIN`` digits must keep ``MARGIN`` of them;
- it must not need many more evaluations: evaluations are what piazzi saves;
- a run that did not solve the problem must not newly claim ``converged=True`` or newly raise.

Improvements pass. After a confirmed improvement, regenerate the baseline (``uv run python scripts/mgh_baseline.py``)
to keep it: see AGENTS.md.

The runs that the baseline lists as solved with a margin (5 digits) by the default solvers (``DEFAULT_SOLVERS`` in
``mgh_benchmark.py``) are in the default test run, and so in CI. Every other run is marked slow:
``uv run pytest -m slow tests/test_mgh_benchmark.py`` runs them all, the failures of the baseline included.
"""

from __future__ import annotations

import known_failures
import mgh_benchmark as bench
import nist_benchmark
import pytest

BASELINE = bench.read_baseline()
DIGITS_SLACK = 1.0  # digits a solved run may lose, for platform differences in rounding
EVALS_SLACK = 1.25, 5  # a solved run may use this factor of its baseline evaluations, plus this many


def test_baseline_covers_the_benchmark():
    """Adding a solver or a problem needs a regenerated baseline."""
    expected = set(bench.all_keys())
    assert expected == set(BASELINE), (
        "tests/mgh_baseline.json is out of date: run uv run python scripts/mgh_baseline.py. "
        f"Missing: {sorted(expected - set(BASELINE))[:5]}; stale: {sorted(set(BASELINE) - expected)[:5]}"
    )


def test_the_known_failures_are_runs_of_a_baseline():
    """A misspelt or stale entry would excuse nothing, and nobody would notice."""
    known = known_failures.NEWLY_CONVERGED_ON_A_WRONG_ANSWER | known_failures.NIST | known_failures.MGH
    known |= known_failures.ON_EVERY_PLATFORM | known_failures.HANGS
    assert known <= set(BASELINE) | set(nist_benchmark.read_baseline())


def test_the_default_run_has_runs_for_every_default_solver():
    """A default solver without a run in the fast test (a stale or empty baseline) would not be tested at all."""
    for solver in bench.DEFAULT_SOLVERS:
        assert any(bench.in_default_run(k, v) for k, v in BASELINE.items() if k.startswith(solver + "|"))


def marks(run_key):
    found = [] if bench.in_default_run(run_key, BASELINE[run_key]) else [pytest.mark.slow]
    if run_key in bench.PLATFORM_SENSITIVE:
        found.append(pytest.mark.xfail(strict=False, reason="the path depends abruptly on rounding"))
    return found + known_failures.marks(run_key)


RUNS = [pytest.param(k, id=k, marks=marks(k)) for k in sorted(BASELINE)]


@pytest.mark.parametrize("run_key", RUNS)
def test_no_regression(run_key):
    solver, problem, start = run_key.split("|")
    before = BASELINE[run_key]
    after = bench.run(solver, problem, int(start) - 1)
    if before["lre"] >= bench.SOLVED:
        # No separate "still solved" test: a run just above the threshold may lose a digit on another platform. A run
        # with many digits may lose more of them (the digits of a zero optimum are -log10 of a tiny cost, which
        # differs by orders of magnitude between platforms), but must keep MARGIN digits, so it stays solved.
        assert after["lre"] >= min(before["lre"] - DIGITS_SLACK, bench.MARGIN), (
            f"{run_key} lost digits or is no longer solved: {before} -> {after}"
        )
        factor, extra = EVALS_SLACK
        assert after["evals"] <= factor * before["evals"] + extra, (
            f"{run_key} needs more evaluations: {before} -> {after}"
        )
    else:
        assert "error" not in after or "error" in before, f"{run_key} now raises: {before} -> {after}"
        known_plateau = before["converged"]  # it already claimed convergence on a wrong answer
        new_claim = after["converged"] and after["lre"] < bench.SOLVED and not known_plateau
        assert not new_claim, f"{run_key} now reports converged=True on a wrong answer: {before} -> {after}"
