"""The batched entry points on the Moré-Garbow-Hillstrom benchmark, against the single-problem baseline.

``least_squares_batched`` and ``minimize_batched`` run the solvers of ``least_squares`` and ``minimize`` problem by
problem, so on the MGH benchmark they must do as well as they do: each problem's three starts
(``tests/mgh_benchmark.py``) form one batch, solved with ``lm``, ``gn``, ``dogleg`` or ``trf``, or with ``lbfgs``
(L-BFGS-B with bounds), ``bfgs`` or ``hzcg`` on the half squared norm of the residuals, with the settings of the MGH
benchmark, and each row is held to the rules of ``tests/test_mgh_benchmark.py`` against the baseline entry of the same
run (``tests/mgh_baseline.json``). The residuals of a batch are those of the benchmark problem, point by point, so a row
of a least-squares batch differs from its single run only by the batched reductions of the loss and the normal
equations: a few runs that depend abruptly on rounding (``PLATFORM_SENSITIVE``, and ``BATCH_SENSITIVE`` below) may end
elsewhere, and are an ``xfail`` when they do, as are the runs of ``known_failures.py``. The objective of a scalar batch
is the benchmark's, row by row, and its gradients come from one backward of their sum, which gives each row its own
backward: those rows take their single paths. Each unbounded batch of the least-squares methods, and each bounded one of
``trf`` and ``lbfgs``, runs twice: in the generators and in the vectorised phases (``vectorised=True``), which hold
to the same rules.
A few lm and lbfgs batches (``DEFAULT_BATCHES``), whose three runs are all in the fast MGH test, are in the default run
too; the others are marked slow.
"""

from __future__ import annotations

import warnings

import baseline_rules
import known_failures
import mgh_benchmark as bench
import pytest
import torch
from test_mgh_benchmark import BASELINE, check

import piazzi

METHODS = ("lm", "gn", "dogleg", "trf")
PHASES = ("lm", "gn", "dogleg", "trf")  # the methods that also run in vectorised phases
BOUNDED_PHASES = ("trf", "lbfgs")  # those whose phases cover the bounded problems
SCALAR_METHODS = ("lbfgs", "bfgs", "hzcg")
BUDGET = 1000  # MGH_RESIDUAL_BUDGET, the iterations of the residual solvers in the MGH benchmark

# Runs whose single and batched paths part on the last bits of the loss, where the path depends abruptly on rounding:
# a batch of one takes the batched path of a batch of three, and the single run's evaluations change as much when its
# start moves by one ulp in one coordinate.
BATCH_SENSITIVE = {
    # Freudenstein and Roth from 100 x0 ends at its other minimum (cost 24.49) every time, but whether it reports so
    # depends on rounding: batched, converged=True after 56 evaluations; alone, "too many rejected steps in a row"
    # after 60, and converged=True from one of the four starts one ulp apart.
    "lm|mgh.pb2|3",
    "lm|mgh.pb26|1",  # trigonometric from x0: 59 evaluations batched; 37 to 61 alone from starts one ulp apart
    # Biggs EXP6 with bounds from x0: 830 evaluations batched; 255 to 4,906 alone from starts one ulp apart, all to the
    # same 7.7 digits. Before #241 the default step cap of 1 hid this: 2,761 from nearly all of them.
    "gn|mgh.pb18:bounded|1",
    # Brown almost-linear from 100 x0 has two minimisers: batched, trf ends at the local one (cost 0.5, converged, as
    # the benchmark accepts for it); alone, starts one ulp apart end at the optimum (4 of 8) or there (3 of 8).
    "trf|mgh.pb27|3",
    # The Gaussian from 100 x0: 5.6 digits every time, but 33 to 89 evaluations for a change of x0 by 1e-15 to 1e-13
    # (its third unknown grows from a rounding error). tests/test_lm_stalls.py checks that it is solved.
    "lm|mgh.pb9|3",
}


# Unbounded and bounded, small and larger problems: the batched paths that CI checks against the baseline (about 1 s).
DEFAULT_BATCHES = (
    "lm|mgh.pb3",
    "lm|mgh.pb28",
    "lm|mgh.pb5:bounded",
    "lm|mgh.pb12:bounded",
    "lbfgs|mgh.pb28",
    "lbfgs|mgh.pb12:bounded",
)


def test_the_default_batches_are_in_the_fast_mgh_test():
    """A default batch must not depend on rounding: its three runs are in the fast part of the MGH regression test."""
    for batch in DEFAULT_BATCHES:
        method, problem = batch.split("|")
        keys = [bench.key(method, problem, s) for s in bench.STARTS]
        assert all(bench.in_default_run(k, BASELINE[k]) for k in keys), batch


def cases():
    for method in METHODS + SCALAR_METHODS:
        bounded = bench.BOUNDED_PROBLEMS if method in bench.BOUNDED_SOLVERS else []
        for problem in bench.PROBLEMS + bounded:
            # A few lm batches run by default (and in CI), among those whose three runs are in the fast MGH test: the
            # batched reductions round differently with other PyTorch versions, and a batch's path can then part from
            # its single runs' (trf|mgh.pb12|2 took 75 evaluations instead of 30 with the lowest supported PyTorch in
            # CI, converging where the baseline did not). The others, and every batch of the other methods, are slow.
            fast = f"{method}|{problem}" in DEFAULT_BATCHES
            marks = [] if fast else [pytest.mark.slow]
            yield pytest.param(method, problem, False, id=f"{method}|{problem}", marks=marks)
            if method in (PHASES if problem in bench.PROBLEMS else BOUNDED_PHASES):  # and in the vectorised phases
                yield pytest.param(method, problem, True, id=f"{method}+phases|{problem}", marks=marks)


@pytest.mark.parametrize(("method", "problem", "vectorised"), list(cases()))
def test_batched_runs_keep_the_single_problem_baseline(method, problem, vectorised):
    pb, starts = bench.problem_and_starts(problem)
    assert pb.fun is not None

    def residuals(x):  # the benchmark's residuals at each point of the batch: rows independent
        return torch.stack([pb.fun(point).reshape(-1) for point in x])

    def objective(x):  # the benchmark's half squared norm at each point of the batch
        return torch.stack([0.5 * pb.fun(point).square().sum() for point in x])

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # as in the MGH benchmark: the score is the result
        try:
            if method in SCALAR_METHODS:
                adapter, budget = (bench.BOUNDED_SOLVERS if pb.bounds is not None else bench.SOLVERS)[method]
                res = piazzi.minimize_batched(
                    objective,
                    torch.stack(starts),
                    method,
                    bounds=pb.bounds,
                    vectorised=vectorised,
                    options={"max_iter": budget, **adapter.options},
                )
            else:
                res = piazzi.least_squares_batched(
                    residuals,
                    torch.stack(starts),
                    method=method,
                    bounds=pb.bounds,
                    max_iter=BUDGET,
                    vectorised=vectorised,
                )
        except torch.linalg.LinAlgError:  # a singular solve that the single runs record as an error
            assert any("error" in BASELINE[bench.key(method, problem, s)] for s in bench.STARTS)
            return
    loose = baseline_rules.LOOSE and f"{method}|{problem}" not in DEFAULT_BATCHES
    failures, known = [], []
    for s in bench.STARTS:
        run_key = bench.key(method, problem, s)
        row = res.row(s)
        after = bench.score(pb, row.fun.item(), row.converged, row.n_fun_grad + row.n_fun + row.n_system)
        failure = check(run_key, after, loose)
        if failure:
            sensitive = run_key in bench.PLATFORM_SENSITIVE | BATCH_SENSITIVE
            (known if sensitive or known_failures.excuses(run_key, after, bench.SOLVED) else failures).append(failure)
    assert not failures, failures
    if known:  # as in test_mgh_benchmark: a run whose path depends abruptly on rounding, or of #221, is then an xfail
        pytest.xfail(f"the path depends abruptly on rounding, or a known failure (known_failures.py): {known}")
