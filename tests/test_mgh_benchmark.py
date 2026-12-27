"""Non-regression test on the Moré-Garbow-Hillstrom benchmark, for piazzi's solvers.

Each (solver, problem, start) run is compared with ``tests/mgh_baseline.json``:

- a run that solved the problem (4 correct digits of the cost, as Ceres counts) must not lose more than one digit
  (platforms differ in rounding), so it stays solved unless it was close to the threshold, and a run with more than
  ``MARGIN`` digits must keep ``MARGIN`` of them;
- it must not need many more evaluations: evaluations are what piazzi saves;
- a run that did not solve the problem must not newly claim ``converged=True`` or newly raise.

Away from macOS, where the baseline was made, and on GitHub's runners, the slow runs have looser limits: a
solved run must stay solved and may use four times the evaluations (see ``baseline_rules.py``). The fast runs keep the
strict ones.

Improvements pass. After a confirmed improvement, regenerate the baseline (``uv run python scripts/mgh_baseline.py``)
to keep it: see AGENTS.md.

The runs that the baseline lists as solved with a margin (5 digits) by the default solvers (``DEFAULT_SOLVERS`` in
``mgh_benchmark.py``) are in the default test run, and so in CI. Every other run is marked slow:
``uv run pytest -m slow tests/test_mgh_benchmark.py`` runs them all, the failures of the baseline included.
"""

from __future__ import annotations

import baseline_rules
import known_failures
import mgh_benchmark as bench
import nist_benchmark
import pytest

BASELINE = bench.read_baseline()


def check(run_key: str, after: dict, loose: bool) -> str | None:
    """The rule that a run breaks against the baseline (see ``baseline_rules.py``), or None."""
    before = BASELINE[run_key]
    # A run with many digits may lose more of them than DIGITS_SLACK (the digits of a zero optimum are -log10 of a tiny
    # cost, which differs by orders of magnitude between platforms), but must keep MARGIN digits, so it stays solved.
    floor = min(before["lre"] - baseline_rules.DIGITS_SLACK, bench.MARGIN)
    return baseline_rules.regression(run_key, before, after, bench.SOLVED, floor, loose)


def test_baseline_covers_the_benchmark():
    """Adding a solver or a problem needs a regenerated baseline."""
    expected = set(bench.all_keys())
    assert expected == set(BASELINE), (
        "tests/mgh_baseline.json is out of date: run uv run python scripts/mgh_baseline.py. "
        f"Missing: {sorted(expected - set(BASELINE))[:5]}; stale: {sorted(set(BASELINE) - expected)[:5]}"
    )


def test_the_known_failures_are_runs_of_a_baseline():
    """A misspelt or stale entry would excuse nothing, and nobody would notice."""
    known = known_failures.NEWLY_CONVERGED_ON_A_WRONG_ANSWER | known_failures.NO_LONGER_SOLVED
    known |= known_failures.ON_EVERY_PLATFORM | known_failures.HANGS
    assert known <= set(BASELINE) | set(nist_benchmark.read_baseline())


def test_a_known_failure_excuses_nothing_else(monkeypatch):
    """A crash, or a false convergence where only an unsolved run is known, is a regression of a listed run too."""
    monkeypatch.setattr(known_failures, "LOOSE", True)
    claims = min(known_failures.NEWLY_CONVERGED_ON_A_WRONG_ANSWER)
    unsolved = min(known_failures.NO_LONGER_SOLVED)
    before = {"lre": 9.0, "converged": True, "evals": 50}
    lost = {"lre": 2.0, "converged": False, "evals": 60}
    wrong = {"lre": 2.0, "converged": True, "evals": 60}
    crash = {"lre": 0.0, "converged": False, "evals": 0}  # as the NIST scoring records an exception
    cases = [  # the run, its result, the exception that its test raises
        (claims, lost, known_failures.KnownFailure),
        (claims, wrong, known_failures.KnownFailure),
        (claims, crash, AssertionError),
        (unsolved, lost, known_failures.KnownFailure),
        (unsolved, wrong, AssertionError),
        (unsolved, crash, AssertionError),
        ("not a listed run", lost, AssertionError),
    ]
    for run_key, after, expected in cases:
        failure = baseline_rules.regression(run_key, before, after, 5.0, 8.0, True)
        with pytest.raises(expected):
            known_failures.report(run_key, failure, after, 5.0)
    known_failures.report(unsolved, None, before, 5.0)  # no failure, nothing to report
    # An assert of piazzi itself raises AssertionError, which the marks of a listed run must not excuse.
    for run_key in (claims, unsolved):
        assert [mark.kwargs["raises"] for mark in known_failures.marks(run_key)] == [known_failures.KnownFailure]
    assert not issubclass(AssertionError, known_failures.KnownFailure)


def test_the_loose_limits_still_catch_what_matters():
    """Fewer digits and somewhat more evaluations pass the loose limits only; a real regression breaks both."""
    solved = {"lre": 11.0, "converged": True, "evals": 10}
    unsolved = {"lre": 2.0, "converged": False, "evals": 10}
    cases = [  # before, after, whether the strict and the loose limits allow it
        (solved, solved, True, True),
        (solved, {"lre": 6.8, "converged": True, "evals": 10}, False, True),
        (solved, {"lre": 11.0, "converged": True, "evals": 45}, False, True),
        (solved, {"lre": 11.0, "converged": True, "evals": 46}, False, False),
        (solved, {"lre": 4.9, "converged": False, "evals": 10}, False, False),
        ({**solved, "lre": 5.4}, {"lre": 4.8, "converged": False, "evals": 10}, True, True),  # near the threshold
        (unsolved, {"lre": 2.0, "converged": True, "evals": 10}, False, False),
        ({**unsolved, "converged": True}, {"lre": 2.0, "converged": True, "evals": 10}, True, True),
        (unsolved, {"lre": 0.0, "converged": False, "evals": 0, "error": "LinAlgError"}, False, False),
    ]
    for before, after, strict_allows, loose_allows in cases:
        floor = before["lre"] - baseline_rules.DIGITS_SLACK
        for loose, allows in ((False, strict_allows), (True, loose_allows)):
            failure = baseline_rules.regression("run", before, after, 5.0, floor, loose)
            assert (failure is None) == allows, (before, after, loose, failure)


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
    loose = baseline_rules.LOOSE and not bench.in_default_run(run_key, before)
    known_failures.report(run_key, check(run_key, after, loose), after, bench.SOLVED)
