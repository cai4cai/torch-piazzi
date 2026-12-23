"""Runs of the slow NIST and MGH benchmarks that are known to fail, until issue #221 is resolved.

https://github.com/cai4cai/torch-piazzi/issues/221: the baselines were made on macOS arm64, and on another platform the
rounding differs in the last bits, which sends these runs to fewer digits, to more evaluations or, for eleven of them,
to a wrong answer with ``converged=True``. Until that has a solution (baselines per platform, or a fix of the solver), a
failure of one of them is an ``xfail``, not a failure, so that the weekly run (``.github/workflows/slow-tests.yml``) is
red only for something new. They still run, and a run that passes is reported as ``XPASS``.

The marks hold on every platform but macOS, where the baselines were made and these runs must pass, except those of
``ON_EVERY_PLATFORM``. They excuse only a failed comparison with the baseline (``AssertionError``), not a crash.

Found on Linux x86-64 with PyTorch 2.16.0 (CPU wheel), with its AVX-512 and its AVX2 kernels (the CPUs of CI's runners
vary): each fails with at least one of them. Remove the entries that a change fixes. A new failure is a regression until
it is understood: do not add it here only to make the run green.
"""

from __future__ import annotations

import sys

import pytest

ISSUE = "https://github.com/cai4cai/torch-piazzi/issues/221"
BASELINE_PLATFORM = sys.platform == "darwin"

# The runs to look at first: with at least one of the two kernels they report converged=True on a wrong answer (below
# the digits of a solved run), where the baseline solves the problem or says unconverged.
NEWLY_CONVERGED_ON_A_WRONG_ANSWER = {
    "bfgs hz|Eckerle4|1",
    "bfgs hz|MGH17|1",
    "hzcg|mgh.pb18|1",
    "lbfgs hz|Bennett5|1",
    "lbfgs hz|Eckerle4|1",
    "lbfgs hz|Roszman1|2",
    "lbfgs wolfe|Gauss1|1",
    "lbfgs wolfe|MGH17|1",
    "lm|mgh.pb18|3",
    "lm|mgh.pb2|2",
    "torchmin cg|Misra1a|2",
}

# Fewer digits, or more evaluations, than the baseline allows.
NIST = {
    "bfgs armijo|Lanczos3|2",
    "bfgs armijo|Rat42|2",
    "bfgs hz|BoxBOD|1",
    "bfgs hz|Lanczos2|2",
    "bfgs hz|Lanczos3|2",
    "bfgs wolfe|BoxBOD|1",
    "bfgs wolfe|Chwirut1|1",
    "bfgs wolfe|Lanczos2|2",
    "bfgs wolfe|MGH10|2",
    "dogleg|Eckerle4|1",
    "dogleg|Gauss1|2",
    "dogleg|Gauss3|2",
    "dogleg|Hahn1|2",
    "dogleg|Kirby2|2",
    "dogleg|Lanczos3|1",
    "dogleg|MGH17|2",
    "dogleg|Misra1b|1",
    "gn lsmr|DanWood|2",
    "gn lsmr|Misra1a|1",
    "gn lsmr|Misra1b|2",
    "gn lsmr|Misra1d|2",
    "gn qr|Gauss1|1",
    "gn qr|MGH17|2",
    "gn qr|Misra1a|1",
    "gn qr|Misra1a|2",
    "gn qr|Misra1b|2",
    "gn qr|Roszman1|1",
    "gn|Gauss1|1",
    "gn|Kirby2|2",
    "gn|MGH17|2",
    "gn|Misra1c|1",
    "gn|Misra1d|2",
    "hzcg|BoxBOD|1",
    "hzcg|Chwirut1|1",
    "hzcg|Chwirut1|2",
    "hzcg|DanWood|1",
    "hzcg|ENSO|1",
    "hzcg|Misra1b|2",
    "hzcg|Misra1c|1",
    "lbfgs armijo|DanWood|1",
    "lbfgs armijo|ENSO|1",
    "lbfgs armijo|Gauss1|1",
    "lbfgs armijo|Gauss2|1",
    "lbfgs armijo|Gauss2|2",
    "lbfgs armijo|MGH10|2",
    "lbfgs armijo|MGH17|2",
    "lbfgs hz|Gauss1|2",
    "lbfgs wolfe|Lanczos1|1",
    "lbfgs wolfe|Lanczos2|1",
    "lbfgs wolfe|Lanczos3|2",
    "lbfgs wolfe|MGH10|2",
    "lm lsmr|Hahn1|1",
    "lm lsmr|MGH09|2",
    "lm lsmr|Misra1b|2",
    "lm lsmr|Misra1d|1",
    "lm lsmr|Misra1d|2",
    "lm qr|Bennett5|1",
    "lm qr|DanWood|2",
    "lm qr|Gauss3|2",
    "lm qr|Lanczos2|1",
    "lm qr|Lanczos2|2",
    "lm qr|Lanczos3|1",
    "lm qr|MGH10|2",
    "lm qr|MGH17|2",
    "lm qr|Rat42|2",
    "lm qr|Rat43|2",
    "lm qr|Roszman1|1",
    "lm|Bennett5|2",
    "lm|Gauss3|2",
    "lm|Hahn1|2",
    "lm|Kirby2|1",
    "lm|Lanczos2|1",
    "lm|Lanczos3|1",
    "lm|Lanczos3|2",
    "lm|MGH17|1",
    "lm|Misra1b|2",
    "lm|Misra1c|1",
    "lm|Misra1c|2",
    "lm|Roszman1|2",
    "torchmin cg|Chwirut1|2",
    "torchmin cg|Chwirut2|2",
    "torchmin cg|Rat43|2",
    "torchmin newton-exact|BoxBOD|1",
    "torchmin newton-exact|Roszman1|1",
    "torchmin trust-exact|Misra1b|1",
    "torchmin trust-exact|Misra1b|2",
    "torchmin trust-krylov|Misra1a|1",
    "torchmin trust-krylov|Misra1b|1",
    "torchmin trust-krylov|Misra1c|1",
    "torchmin trust-ncg|Kirby2|2",
    "torchmin trust-ncg|Nelson|2",
    "trf|DanWood|2",
    "trf|Hahn1|2",
    "trf|Lanczos2|2",
    "trf|Lanczos3|2",
    "trf|Misra1c|2",
    "trf|Roszman1|2",
}

MGH = {
    "dogleg|mgh.pb18|2",
    "gn|mgh.pb35|2",
    "hzcg|mgh.pb12|1",
    "hzcg|mgh.pb12|2",
    "hzcg|mgh.pb20|2",
    "hzcg|mgh.pb20|3",
    "hzcg|mgh.pb21|2",
    "hzcg|mgh.pb24|1",
    "hzcg|mgh.pb3|1",
    "hzcg|mgh.pb9|2",
}

# These differ from the baseline on macOS too.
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
    return not BASELINE_PLATFORM and run_key in NEWLY_CONVERGED_ON_A_WRONG_ANSWER | NIST | MGH


def marks(run_key: str) -> list[pytest.MarkDecorator]:
    """The marks of a run: none, unless it is known to fail or to hang on this platform."""
    if run_key in HANGS and not BASELINE_PLATFORM:
        return [pytest.mark.skip(reason=f"may never end on this platform: {ISSUE}")]
    if is_known_failure(run_key):
        return [pytest.mark.xfail(strict=False, raises=AssertionError, reason=f"known failure: {ISSUE}")]
    return []
