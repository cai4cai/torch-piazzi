"""How a run of the NIST and MGH benchmarks is compared with its baseline, with strict or loose limits.

The baselines were made on macOS arm64. Elsewhere the last bits of the rounding differ, with the platform, the CPU and
the PyTorch version, and a run reaches the same solution with fewer digits or more evaluations: which runs do changes
from one Linux machine to the next (https://github.com/cai4cai/torch-piazzi/issues/221). So the slow runs have loose
limits everywhere but on a contributor's Mac (``LOOSE``), which still catch what matters: a solved problem that is no
longer solved, many more evaluations, and a wrong answer newly reported as ``converged=True``. GitHub's macOS runners
have them too: with PyTorch 2.16, 21 tests failed there with the strict limits. The fast MGH runs, which
every PR checks, pass the strict limits on each platform, and keep them.
"""

from __future__ import annotations

import os
import sys

# Whether the slow runs have the loose limits here. GitHub Actions sets GITHUB_ACTIONS on every runner.
LOOSE = sys.platform != "darwin" or os.environ.get("GITHUB_ACTIONS") == "true"

DIGITS_SLACK = 1.0  # digits a solved run may lose with the strict limits; with the loose ones it must stay solved
# A solved run may use this factor of its baseline evaluations, plus this many.
EVALS_SLACK = 1.25, 5
# The largest growth seen in four runs of the benchmarks with PyTorch 2.16 (Linux with the AVX-512 and the AVX2 kernels,
# and GitHub's Linux and macOS runners) is from 10 evaluations to 36.
LOOSE_EVALS_SLACK = 4.0, 5


def raised(entry: dict) -> bool:
    """Whether a run ended with an exception: the benchmarks score it as unsolved, without any evaluation."""
    return entry["evals"] == 0


def regression(run_key: str, before: dict, after: dict, solved: float, floor: float, loose: bool) -> str | None:
    """The rule that ``after`` breaks against the baseline entry ``before``, or None.

    ``solved`` is the number of digits of a solved run and ``floor`` the digits that a run solved in the baseline must
    keep with the strict limits. The loose ones only ask it to stay solved, and never ask for more than the strict ones.
    """
    if raised(after) and not raised(before):
        return f"{run_key} now raises: {before} -> {after}"
    if before["lre"] >= solved:
        if after["lre"] < (min(floor, solved) if loose else floor):
            return f"{run_key} lost digits or is no longer solved: {before} -> {after}"
        factor, extra = LOOSE_EVALS_SLACK if loose else EVALS_SLACK
        if after["evals"] > factor * before["evals"] + extra:
            return f"{run_key} needs more evaluations: {before} -> {after}"
        return None
    # A run that already claimed convergence on a wrong answer (a known plateau) may still do so.
    if after["converged"] and after["lre"] < solved and not before["converged"]:
        return f"{run_key} now reports converged=True on a wrong answer: {before} -> {after}"
    return None
