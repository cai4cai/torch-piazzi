"""The batched entry point on the Moré-Garbow-Hillstrom benchmark, against the single-problem baseline.

``least_squares_batched`` runs the solvers of ``least_squares`` problem by problem, so on the MGH benchmark it must
do as well as they do: each problem's three starts (``tests/mgh_benchmark.py``) form one batch, solved with
``lm``, ``gn``, ``dogleg`` or ``trf`` and the settings of the MGH benchmark, and each row is held to the rules of
``tests/test_mgh_benchmark.py`` against the baseline entry of the same run (``tests/mgh_baseline.json``). The
residuals of a batch are those of the benchmark problem, point by point, so a row differs from its single run only
by the batched reductions of the loss and the normal equations: a few runs that depend abruptly on rounding
(``PLATFORM_SENSITIVE``, and ``BATCH_SENSITIVE`` below) may end elsewhere. The lm batches whose three runs are all in
the fast MGH test are in the default run too; the others are marked slow.
"""

from __future__ import annotations

import warnings

import mgh_benchmark as bench
import pytest
import torch
from test_mgh_benchmark import BASELINE, DIGITS_SLACK, EVALS_SLACK

import piazzi

METHODS = ("lm", "gn", "dogleg", "trf")
BUDGET = 1000  # MGH_RESIDUAL_BUDGET, the iterations of the residual solvers in the MGH benchmark

# Runs whose single and batched paths part on the last bits of the loss, where the path depends abruptly on rounding:
# a batch of one takes the batched path of a batch of three, and the single run's evaluations change as much when its
# start moves by one ulp in one coordinate.
BATCH_SENSITIVE = {
    "lm|mgh.pb9|3",  # Gaussian from 100 x0: 251 evaluations batched; 112 to 606 alone from starts one ulp apart
    "lm|mgh.pb26|1",  # trigonometric from x0: 59 batched; 37 to 49 alone from starts one ulp apart (unsolved both ways)
    # Brown almost-linear from 100 x0 has two minimisers: batched, trf ends at the local one (cost 0.5, converged, as
    # the benchmark accepts for it); alone, starts one ulp apart end at the optimum (4 of 8) or there (3 of 8).
    "trf|mgh.pb27|3",
}


def cases():
    for method in METHODS:
        for problem in bench.PROBLEMS + bench.BOUNDED_PROBLEMS:
            keys = [bench.key(method, problem, s) for s in bench.STARTS]
            # Only lm's batches run by default (and in CI): the batched reductions round differently with other
            # PyTorch versions, and a trf batch's path can then part from its single runs' (trf|mgh.pb12|2 took 75
            # evaluations instead of 30 with the lowest supported PyTorch in CI, converging where the baseline did not).
            fast = method == "lm" and all(bench.in_default_run(k, BASELINE[k]) for k in keys)
            yield pytest.param(method, problem, id=f"{method}|{problem}", marks=[] if fast else [pytest.mark.slow])


def check(run_key: str, after: dict) -> str | None:
    """The rule of test_mgh_benchmark that ``after`` breaks against the baseline, or None."""
    before = BASELINE[run_key]
    if before["lre"] >= bench.SOLVED:
        if after["lre"] < min(before["lre"] - DIGITS_SLACK, bench.MARGIN):
            return f"{run_key} lost digits or is no longer solved: {before} -> {after}"
        factor, extra = EVALS_SLACK
        if after["evals"] > factor * before["evals"] + extra:
            return f"{run_key} needs more evaluations: {before} -> {after}"
    elif after["converged"] and after["lre"] < bench.SOLVED and not before["converged"]:
        return f"{run_key} now reports converged=True on a wrong answer: {before} -> {after}"
    return None


@pytest.mark.parametrize(("method", "problem"), list(cases()))
def test_batched_runs_keep_the_single_problem_baseline(method, problem):
    pb, starts = bench.problem_and_starts(problem)
    assert pb.fun is not None

    def residuals(x):  # the benchmark's residuals at each point of the batch: rows independent
        return torch.stack([pb.fun(point).reshape(-1) for point in x])

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # as in the MGH benchmark: the score is the result
        try:
            res = piazzi.least_squares_batched(
                residuals, torch.stack(starts), method=method, bounds=pb.bounds, max_iter=BUDGET
            )
        except torch.linalg.LinAlgError:  # a singular solve that the single runs record as an error
            assert any("error" in BASELINE[bench.key(method, problem, s)] for s in bench.STARTS)
            return
    failures = []
    for s in bench.STARTS:
        run_key = bench.key(method, problem, s)
        row = res.row(s)
        after = bench.score(pb, row.fun.item(), row.converged, row.n_fun_grad + row.n_fun + row.n_system)
        failure = check(run_key, after)
        if failure and run_key not in bench.PLATFORM_SENSITIVE | BATCH_SENSITIVE:
            failures.append(failure)
    assert not failures, failures
