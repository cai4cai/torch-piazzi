"""The Moré-Garbow-Hillstrom benchmark of the regression test: piazzi's solvers on the 35 problems from three starts.

The problems are those of ``piazzi.benchmark`` (``mgh.pb1`` to ``mgh.pb35``, at their default sizes) and the starts are
the first three of each: ``x0``, ``10 x0`` and ``100 x0``. The ten problems with D. M. Gay's bounds
(``get_problem(name, bounded=True)``) also run with them, named ``mgh.pb3:bounded``, by the solvers that take bounds
(``BOUNDED_SOLVERS``), from the same starts projected onto the bounds, and are scored against the constrained optimum.
A run is scored as Ceres Solver scores it, by the correct digits of the final cost
(:meth:`piazzi.benchmark.BenchmarkProblem.log_relative_error`), and is *solved* at ``SOLVED`` digits.

The baseline, ``tests/mgh_baseline.json``, holds for every run (solver, problem, start) the correct digits, whether the
solver reported convergence, and the evaluations used; a run that raised a ``LinAlgError`` has its name as ``error``.
Regenerate it with ``uv run python scripts/mgh_baseline.py`` and review the diff.
The default (fast) test runs the runs that the baseline lists as solved with a margin, by the ``DEFAULT_SOLVERS``;
everything else runs only in slow mode (see ``test_mgh_benchmark.py``).
"""

from __future__ import annotations

import json
import math
import warnings
from pathlib import Path

import torch

from piazzi.benchmark import get_problem
from piazzi.benchmark._runner import COST_SOLVED_DIGITS, MGH_BOUNDED_SOLVERS, MGH_SOLVERS, solve

BASELINE = Path(__file__).with_name("mgh_baseline.json")
PROBLEMS = [f"mgh.pb{k}" for k in range(1, 36)]
STARTS = (0, 1, 2)
SOLVED = COST_SOLVED_DIGITS
SOLVERS = MGH_SOLVERS
MARGIN = 5.0  # a run is in the default test only if it has this many digits, so that rounding on another platform
# cannot take it below SOLVED
MAX_DIGITS = 12.0  # the digits of a run that reaches an optimum of zero are capped here: 1e-30 and 1e-25 are the same


BOUNDED_SOLVERS = MGH_BOUNDED_SOLVERS
BOUNDED_PROBLEMS = [f"mgh.pb{k}:bounded" for k in (3, 4, 5, 7, 9, 11, 12, 14, 16, 18)]  # the problems Gay bounds
DEFAULT_SOLVERS = ("trf", "lm", "lbfgs")  # the solvers whose solved runs are in the fast test

# Runs whose result depends on rounding: another platform's last bits send them to another end, or to the same end in
# another number of evaluations. They are out of the fast test, and a failure in the slow test is an xfail, not a
# regression. Found by comparing the macOS baseline with CI's Linux runners and with a Linux x86-64 run (PR 103):
PLATFORM_SENSITIVE = {
    "lbfgs|mgh.pb12|2",  # Box three-dimensional from 10 x0: 12 digits on macOS, 1.8 on Linux
    "gn|mgh.pb35|3",  # Chebyquad from 100 x0: 12 digits on both, but 136 evaluations on macOS and 286 on Linux
    "lm|mgh.pb2|1",  # Freudenstein and Roth stops at its other minimum; only Linux reports converged=True there
    # The helical valley with bounds from x0 = (-1, 0, 0): on Linux the step capped at max_step lands on x1 = 0 exactly,
    # where the benchmark's theta is its constant limit, so the gradient in x1 is 0 and, with x3 on its bound, the
    # projected gradient is too: "projected gradient is zero" at 0 digits (as unbounded lm|mgh.pb7|1 on macOS). macOS
    # misses the axis by rounding and solves it, 9 digits. Found by PR 186's CI, reproduced in an x86-64 container.
    "lm|mgh.pb7:bounded|1",
}


def run(solver: str, problem: str, start: int) -> dict:
    """Solve ``problem`` from start ``start`` (0, 1 or 2) with ``solver``."""
    name, _, variant = problem.partition(":")
    bounded = variant == "bounded"
    # Only the bounded problems take the parameter: some unbounded ones are aliases, which take none.
    pb = get_problem(name, dtype=torch.float64, **({"bounded": True} if bounded else {}))
    adapter, budget = (BOUNDED_SOLVERS if bounded else SOLVERS)[solver]
    x0 = pb.starts[start].clone()
    if bounded:
        assert pb.bounds is not None  # get_problem(bounded=True) gives the bounds
        x0 = torch.minimum(torch.maximum(x0, pb.bounds[0]), pb.bounds[1])  # the paper's start, projected
    with warnings.catch_warnings():
        # Solvers may warn about the cases they cannot solve (a singular system, an overflow): the score is the result.
        warnings.simplefilter("ignore")
        try:
            result = solve(pb, x0, solver, adapter, budget)
        except torch.linalg.LinAlgError as err:  # singular normal equations of lm (issue 97); any other error is a bug
            return {"lre": 0.0, "converged": False, "evals": 0, "error": type(err).__name__}
    return score(pb, result.fun.item(), bool(result.converged), result.n_fun_grad + result.n_fun + result.n_system)


def problem_and_starts(problem: str, dtype: torch.dtype = torch.float64):
    """The benchmark problem of a run's name (``mgh.pb3`` or ``mgh.pb3:bounded``) and its three starts.

    With bounds, the paper's starts projected onto them.
    """
    name, _, variant = problem.partition(":")
    bounded = variant == "bounded"
    # Only the bounded problems take the parameter: some unbounded ones are aliases, which take none.
    pb = get_problem(name, dtype=dtype, **({"bounded": True} if bounded else {}))
    starts = [pb.starts[s].clone() for s in STARTS]
    if bounded:
        assert pb.bounds is not None  # get_problem(bounded=True) gives the bounds
        starts = [torch.minimum(torch.maximum(x0, pb.bounds[0]), pb.bounds[1]) for x0 in starts]
    return pb, starts


def score(pb, cost: float, converged: bool, evals: int) -> dict:
    """A run's entry, as in the baseline: its correct digits of the cost, whether it converged, its evaluations."""
    lre = min(pb.log_relative_error(cost), MAX_DIGITS) if math.isfinite(cost) else 0.0
    # Rounded down, so that a run just below the threshold (3.96 digits) is unsolved here too.
    return {"lre": math.floor(max(lre, 0.0) * 10) / 10, "converged": converged, "evals": evals}


def key(solver: str, problem: str, start: int) -> str:
    """The baseline key of a run; ``start`` is 0, 1 or 2."""
    return f"{solver}|{problem}|{start + 1}"


def all_keys() -> list[str]:
    unbounded = [key(s, p, st) for s in SOLVERS for p in PROBLEMS for st in STARTS]
    return unbounded + [key(s, p, st) for s in BOUNDED_SOLVERS for p in BOUNDED_PROBLEMS for st in STARTS]


def in_default_run(run_key: str, entry: dict) -> bool:
    """Whether the fast test runs this baseline entry."""
    return run_key.split("|")[0] in DEFAULT_SOLVERS and entry["lre"] >= MARGIN and run_key not in PLATFORM_SENSITIVE


def read_baseline() -> dict[str, dict]:
    return json.loads(BASELINE.read_text())["runs"] if BASELINE.exists() else {}


def write_baseline(runs: dict[str, dict]) -> None:
    # One run per line keeps the diff of a regenerated baseline readable.
    lines = [f"  {json.dumps(k)}: {json.dumps(v)}" for k, v in sorted(runs.items())]
    BASELINE.write_text('{\n "runs": {\n' + ",\n".join(lines) + "\n }\n}\n")
