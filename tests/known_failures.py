"""Runs of the slow NIST and MGH benchmarks that are known to fail, until issue #221 is resolved.

https://github.com/cai4cai/torch-piazzi/issues/221: the baselines were made on macOS arm64, and on another platform the
rounding differs in the last bits. The loose limits of ``baseline_rules.py`` allow the fewer digits and the additional
evaluations that this costs most runs. The runs listed here break them too: they no longer solve the problem or report
``converged=True`` on a wrong answer. Until that has a solution, their failure is an ``xfail``, so that the weekly run
(``.github/workflows/slow-tests.yml``) is red only for something new. They still run, and a run that passes is reported
as ``XPASS``.

The marks hold where the loose limits do: everywhere but on a contributor's Mac, where these runs must pass, except
those of ``ON_EVERY_PLATFORM``. They excuse only a failed comparison with the baseline (``KnownFailure``, which
``report`` raises), and only of the kind that is known: not a run that raises, an ``assert`` of piazzi included, nor a
run that newly reports ``converged=True`` on a wrong answer unless it is listed for that.

Found on Linux x86-64 with PyTorch 2.16.0 (CPU wheel, AVX-512 and AVX2 kernels) and on GitHub's runners, and by two
searches for the runs that the last bits decide. Each search solved every run 24 times, 12 with each set of kernels: one
with a few units of rounding added to the start, one with each residual multiplied by a fixed 1 or 1 +- eps. A run found
by the searches alone is listed only if it failed in both, since each also breaks runs that no platform does (a start
that lies exactly on a bound, residuals that are exactly symmetric), and not if about half of its solves or more failed
while no real run ever did: the searches then break it in a way that the platforms do not. Remove the entries that a
change fixes. A new failure is a regression until it is understood: do not add it here only to make the run green.
"""

from __future__ import annotations

import sys

import pytest
from baseline_rules import LOOSE, raised

ISSUE = "https://github.com/cai4cai/torch-piazzi/issues/221"

# The runs to look at first: they were seen to report converged=True on a wrong answer (below the digits of a solved
# run), where the baseline solves the problem or says unconverged.
NEWLY_CONVERGED_ON_A_WRONG_ANSWER = {
    "bfgs armijo|MGH10|2",
    "bfgs hz|BoxBOD|1",
    "bfgs hz|Eckerle4|1",
    "bfgs hz|MGH17|1",
    "bfgs wolfe|MGH10|2",
    "bfgs|mgh.pb10|3",
    "dogleg|mgh.pb18|2",
    "hzcg|mgh.pb18|1",
    "lbfgs armijo|Gauss2|1",
    "lbfgs armijo|MGH09|1",
    "lbfgs hz|Bennett5|1",
    "lbfgs hz|Eckerle4|1",
    "lbfgs hz|Gauss1|2",
    "lbfgs hz|Roszman1|2",
    "lbfgs wolfe|MGH10|2",
    "lbfgs wolfe|MGH17|1",
    "lm|mgh.pb18|3",
    "lm|mgh.pb2|2",
    "torchmin cg|Misra1a|2",
    "torchmin newton-exact|Thurber|2",
}

# Solved in the baseline, sometimes not elsewhere, and not reported as converged when they broke the loose limits.
NO_LONGER_SOLVED = {
    "hzcg|Chwirut2|1",
    "lbfgs armijo|Gauss1|1",
    "lbfgs armijo|Gauss1|2",
    "lbfgs armijo|Gauss2|2",
    "lbfgs armijo|Lanczos1|2",
    "lbfgs armijo|Lanczos3|2",
    "lbfgs armijo|MGH10|2",
    "lbfgs hz|Gauss1|1",
    "lbfgs hz|Gauss2|1",
    "lbfgs hz|Gauss2|2",
    "lbfgs hz|Lanczos2|2",
    "lbfgs wolfe|Gauss1|1",
    "lbfgs wolfe|Lanczos1|1",
    "lbfgs wolfe|Lanczos2|1",
    "torchmin cg|Chwirut1|2",
    "torchmin cg|Rat42|2",
    "torchmin trust-krylov|Misra1c|1",
    "torchmin trust-ncg|Kirby2|2",
    "torchmin trust-ncg|Thurber|1",
}

# These differ from the baseline on macOS too, by more than its strict limits allow.
ON_EVERY_PLATFORM = {
    "trf|Hahn1|1",
    "trf|MGH10|2",
}

# Never ends with the AVX-512 kernels: the loop of pytorch-minimize's exact subproblem solver has no limit on its
# iterations (IterativeSubproblem.solve in torchmin/trustregion/exact.py). With the AVX2 kernels it takes 2 s. A run
# that hangs cannot be an xfail, so it is skipped.
HANGS = {"torchmin trust-exact|MGH10|1"}


def is_known_failure(run_key: str) -> bool:
    """Whether a failure of this run on this platform is one of #221."""
    if run_key in ON_EVERY_PLATFORM:
        return True
    return LOOSE and run_key in NEWLY_CONVERGED_ON_A_WRONG_ANSWER | NO_LONGER_SOLVED


class KnownFailure(Exception):
    """A failed comparison with the baseline that is one of #221: the only exception that the marks excuse."""


def excuses(run_key: str, after: dict, solved: float) -> bool:
    """Whether the failed comparison of this run's result ``after`` is the known failure, not a new one."""
    if not is_known_failure(run_key) or raised(after):
        return False
    claims_a_wrong_answer = after["converged"] and after["lre"] < solved
    return not claims_a_wrong_answer or run_key in NEWLY_CONVERGED_ON_A_WRONG_ANSWER


def report(run_key: str, failure: str | None, after: dict, solved: float) -> None:
    """Fail the test of a run with the rule that it broke, if any: with ``KnownFailure`` if it is a known one."""
    if failure is None:
        return
    if excuses(run_key, after, solved):
        raise KnownFailure(failure)
    raise AssertionError(failure)


def marks(run_key: str) -> list[pytest.MarkDecorator]:
    """The marks of a run: none, unless it is known to fail or to hang on this platform."""
    if run_key in HANGS and sys.platform != "darwin":  # it ends on macOS, on GitHub's runner too
        return [pytest.mark.skip(reason=f"may never end on this platform: {ISSUE}")]
    if is_known_failure(run_key):
        return [pytest.mark.xfail(strict=False, raises=KnownFailure, reason=f"known failure: {ISSUE}")]
    return []
