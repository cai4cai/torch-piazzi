"""Runs of the slow NIST and MGH benchmarks that are known to fail, until issue #221 is resolved.

https://github.com/cai4cai/torch-piazzi/issues/221: the baselines were made on macOS arm64, and on another platform the
rounding differs in the last bits. The loose limits of ``baseline_rules.py`` allow the fewer digits and the additional
evaluations that this costs most runs. The runs listed here break them too: they no longer solve the problem or report
``converged=True`` on a wrong answer. Until that has a solution, their failure is an ``xfail``, so that the weekly run
(``.github/workflows/slow-tests.yml``) is red only for something new. They still run, and a run that passes is reported
as ``XPASS``.

The marks hold where the loose limits do: everywhere but on a contributor's Mac, where these runs must pass, except
those of ``ON_EVERY_PLATFORM``. They excuse only a failed comparison with the baseline (``AssertionError``), not a
crash.

Found on Linux x86-64 with PyTorch 2.16.0 (CPU wheel), with its AVX-512 and its AVX2 kernels and on one of GitHub's
runners: each fails with at least one of them. Remove the entries that a change fixes. A new failure is a regression
until it is understood: do not add it here only to make the run green.
"""

from __future__ import annotations

import sys

import pytest
from baseline_rules import LOOSE

ISSUE = "https://github.com/cai4cai/torch-piazzi/issues/221"

# The runs to look at first: with at least one of the two kernels they report converged=True on a wrong answer (below
# the digits of a solved run), where the baseline solves the problem or says unconverged.
NEWLY_CONVERGED_ON_A_WRONG_ANSWER = {
    "bfgs hz|Eckerle4|1",
    "bfgs hz|MGH17|1",
    "hzcg|mgh.pb18|1",
    "lbfgs hz|Bennett5|1",
    "lbfgs hz|Eckerle4|1",
    "lbfgs hz|Roszman1|2",
    "lbfgs wolfe|MGH17|1",
    "lm|mgh.pb18|3",
    "lm|mgh.pb2|2",
    "torchmin cg|Misra1a|2",
}

# Solved in the baseline, no longer solved elsewhere, and not reported as converged.
NO_LONGER_SOLVED = {
    "dogleg|mgh.pb18|2",
    "lbfgs armijo|Gauss2|1",
    "lbfgs armijo|Gauss2|2",
    "lbfgs hz|Gauss1|2",
    "lbfgs wolfe|Lanczos1|1",
    "lbfgs wolfe|Lanczos2|1",
    "torchmin cg|Rat42|2",
    "torchmin trust-krylov|Misra1c|1",
    "torchmin trust-ncg|Kirby2|2",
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


def marks(run_key: str) -> list[pytest.MarkDecorator]:
    """The marks of a run: none, unless it is known to fail or to hang on this platform."""
    if run_key in HANGS and sys.platform != "darwin":  # it ends on macOS, on GitHub's runner too
        return [pytest.mark.skip(reason=f"may never end on this platform: {ISSUE}")]
    if is_known_failure(run_key):
        return [pytest.mark.xfail(strict=False, raises=AssertionError, reason=f"known failure: {ISSUE}")]
    return []
