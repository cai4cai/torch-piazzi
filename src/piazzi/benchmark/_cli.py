"""Benchmark command-line entry point."""

from __future__ import annotations

import argparse
import contextlib
import importlib.metadata
import json
import math
import os
import platform
import shlex
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import torch

import piazzi

from ._mgh import SPECS
from ._registry import get_problem, list_problems
from ._report import render_html
from ._runner import (
    BAL_PROBLEMS,
    BAL_SOLVERS,
    CMA_BUDGET,
    COST_SOLVED_DIGITS,
    MGH_BOUNDED_SOLVERS,
    MGH_CMA_SOLVERS,
    MGH_NLOPT_SOLVERS,
    MGH_SOLVERS,
    NLOPT_BUDGET,
    SCHEMA_VERSION,
    SOLVERS,
    Solver,
    nist_cma_solvers,
    nist_nlopt_solvers,
    nist_solvers,
    run_case,
)

SUITES = ("mgh", "nist", "bal", "scipy")
SMOKE_PROBLEMS = {"mgh": ("mgh.pb1", "mgh.pb4"), "scipy": ("scipy.rosen", "scipy.square")}
BOUNDED_MGH = frozenset(f"mgh.pb{spec.number}" for spec in SPECS if spec.gay is not None)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m piazzi.benchmark")
    commands = parser.add_subparsers(dest="command", required=True)
    listing = commands.add_parser("list-solvers", help="list solver names and optional dependencies")
    run = commands.add_parser("run", help="run a set of benchmark problems and write a JSON report")
    run.add_argument("--suite", choices=SUITES, action="append", default=[])
    run.add_argument("--problem", action="append", default=[], help="canonical problem name or alias")
    run.add_argument(
        "--bounded",
        action="store_true",
        help="also run Gay's bounded variants of selected MGH problems (always on with --mgh-settings)",
    )
    run.add_argument("--solver", action="append", help="solver name from list-solvers (repeatable)")
    for command in (listing, run):
        settings = command.add_mutually_exclusive_group()
        settings.add_argument("--nist-settings", action="store_true", help="select the NIST notebook's solver preset")
        settings.add_argument("--mgh-settings", action="store_true", help="select the MGH regression solver preset")
        settings.add_argument(
            "--bal-settings",
            action="store_true",
            help="select the BAL regression solver preset (on its five problems, unless --problem or --suite)",
        )
    run.add_argument("--start", type=int, action="append", help="zero-based starting point index")
    run.add_argument(
        "--max-iter", type=int, help="per-case budget (max_nfev for SciPy least squares, maxeval for NLopt)"
    )
    run.add_argument("--device", default="cpu")
    run.add_argument("--dtype", choices=("float32", "float64"), default="float64")
    run.add_argument("--runner", default=platform.node(), help="label for this machine")
    run.add_argument("--out", type=Path, required=True, help="path to the JSON report")
    run.add_argument("--smoke", action="store_true", help="run a small offline subset with a three-step budget")
    report = commands.add_parser("report", help="render an existing report as standalone HTML")
    report.add_argument("input", type=Path)
    report.add_argument("--html", type=Path, required=True)
    return parser


def _problem_names(args: argparse.Namespace) -> list[str]:
    suites = args.suite
    if not suites and not args.problem:
        suites = ["mgh", "scipy"] if args.smoke else ["mgh", "nist", "bal"]
        if args.mgh_settings:
            suites = ["mgh"]
        if args.bal_settings:
            if args.smoke:
                raise ValueError("--smoke cannot construct problems that need downloaded data (--bal-settings)")
            return list(BAL_PROBLEMS)
    names = list(args.problem)
    for suite in suites:
        if args.smoke:
            if suite not in SMOKE_PROBLEMS:
                raise ValueError(f"--smoke has no offline problems for suite {suite!r}; select mgh or scipy")
            names.extend(SMOKE_PROBLEMS[suite])
        else:
            listed = list_problems("nist.strd" if suite == "nist" else suite)
            names.extend("mgh.pb1" if suite == "mgh" and name == "scipy.rosen" else name for name in listed)
    if args.smoke and any(name.startswith(("bal.", "nist.strd.")) for name in names):
        raise ValueError("--smoke cannot construct problems that need downloaded data")
    return list(dict.fromkeys(names))


def _package_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def _git_info(package: Path | None = None) -> tuple[str | None, bool | None]:
    """Return the commit and whether tracked files changed, or ``(None, None)`` if piazzi is not run from a checkout.

    A copy installed in a virtual environment inside someone else's repository has that repository as its git root:
    the commit is only recorded when the root of the repository is the checkout that holds this package
    (``<root>/src/piazzi/benchmark``).
    """
    package = (package or Path(__file__).resolve().parent).resolve()
    root = package.parents[2]

    def git(*args: str) -> str:
        return subprocess.check_output(["git", "-C", str(root), *args], stderr=subprocess.DEVNULL, text=True)

    try:
        if Path(git("rev-parse", "--show-toplevel").strip()).resolve() != root:
            return None, None
        return git("rev-parse", "HEAD").strip(), bool(git("status", "--porcelain", "--untracked-files=no"))
    except (OSError, subprocess.CalledProcessError):
        return None, None


def _system_info() -> dict[str, Any]:
    cpu = platform.processor() or platform.machine()
    if platform.system() == "Darwin":  # platform.processor() is just "arm" there
        with contextlib.suppress(OSError, subprocess.CalledProcessError):
            command = ["sysctl", "-n", "machdep.cpu.brand_string"]
            cpu = subprocess.check_output(command, stderr=subprocess.DEVNULL, text=True).strip() or cpu
    cpu_info = Path("/proc/cpuinfo")
    if platform.system() == "Linux" and cpu_info.is_file():
        for line in cpu_info.read_text(encoding="utf-8").splitlines():
            if line.startswith("model name"):
                cpu = line.partition(":")[2].strip()
                break
    ram = None
    if hasattr(os, "sysconf") and {"SC_PHYS_PAGES", "SC_PAGE_SIZE"} <= os.sysconf_names.keys():
        memory = os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
        ram = memory if memory > 0 else None
    return {
        "cpu": cpu,
        "cores": os.cpu_count(),
        "os": platform.platform(),
        "ram_bytes": ram,
        "torch_threads": torch.get_num_threads(),
        "torch_interop_threads": torch.get_num_interop_threads(),
    }


def _solver_settings(args: argparse.Namespace) -> dict[str, tuple[Solver, int]]:
    if args.mgh_settings:
        # The same trf in both of the first two.
        return MGH_SOLVERS | MGH_BOUNDED_SOLVERS | MGH_NLOPT_SOLVERS | MGH_CMA_SOLVERS
    if args.bal_settings:
        return BAL_SOLVERS
    if args.nist_settings:
        residual, scalar = nist_solvers()
        return residual | scalar | nist_nlopt_solvers() | nist_cma_solvers()
    # A budget of 100 iterations, or of evaluations for NLopt and CMA-ES, which have no iterations of their own.
    budgets = {"nlopt": NLOPT_BUDGET, "cma": CMA_BUDGET}
    return {name: (solver, budgets.get(solver.backend, 100)) for name, solver in SOLVERS.items()}


def _selected_solvers(args: argparse.Namespace, registry: dict[str, tuple[Solver, int]]) -> tuple[list[str], list[str]]:
    """The solvers to run on the problems as published and on bounded variants.

    Those named with ``--solver``, or else the preset's own: opt-in solvers (NLopt's and CMA-ES) run only when named.
    """
    solvers = args.solver or (
        ["lm", "lbfgs armijo" if args.nist_settings else "lbfgs"]
        if args.smoke
        else [name for name, (solver, _) in registry.items() if not solver.opt_in]
    )
    # The MGH preset runs the regression test's solvers on each kind of problem: MGH_SOLVERS on the problems as
    # published, MGH_BOUNDED_SOLVERS on Gay's bounded variants.
    bounded_solvers = list(MGH_BOUNDED_SOLVERS) if args.mgh_settings and not args.solver else solvers
    if args.mgh_settings and not args.solver and not args.smoke:
        solvers = list(MGH_SOLVERS)
    if unknown := (set(solvers) | set(bounded_solvers)) - registry.keys():
        raise ValueError(f"unknown solver(s): {', '.join(sorted(unknown))}")
    return solvers, bounded_solvers


def _run(args: argparse.Namespace) -> list[dict[str, Any]]:
    """Run the sweep and write the report after each problem; return the problems that could not be built."""
    if args.max_iter is not None and args.max_iter <= 0:
        raise ValueError("--max-iter must be positive")
    device = torch.device(args.device)
    if device.type == "mps" and args.dtype == "float64":
        raise ValueError("MPS requires --dtype float32")
    dtype = torch.float32 if args.dtype == "float32" else torch.float64
    registry = _solver_settings(args)
    names = _problem_names(args)
    solvers, bounded_solvers = _selected_solvers(args, registry)
    commit, dirty = _git_info()
    metadata: dict[str, Any] = {
        "runner": args.runner,
        "command": "python -m piazzi.benchmark " + shlex.join(args.argv),  # to repeat the run
        "date": datetime.now(UTC).isoformat(),
        "piazzi": {"version": piazzi.__version__, "commit": commit, "dirty": dirty},
        "software": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "scipy": _package_version("scipy"),
            "pypose": _package_version("pypose"),
            "torchmin": _package_version("pytorch-minimize"),
            "nlopt": _package_version("nlopt"),
            "cma": _package_version("cma"),
            "torchsparsegradutils": _package_version("torchsparsegradutils"),
        },
        "system": _system_info(),
        "device": str(device),
        "dtype": args.dtype,
        "solve_device": "cpu",
        "solve_dtype": "float64",
        "smoke": args.smoke,
        "nist_settings": args.nist_settings,
        "mgh_settings": args.mgh_settings,
        "bal_settings": args.bal_settings,
    }
    if device.type == "cuda":
        props = torch.cuda.get_device_properties(device)
        metadata["system"].update(gpu=props.name, vram_bytes=props.total_memory, cuda_runtime=torch.version.cuda)
    problems, rows, failures, seen = [], [], [], set()
    report = {
        "schema_version": SCHEMA_VERSION,
        "run": metadata,
        "problems": problems,
        "runs": rows,
        "failures": failures,
    }
    variants = [(name, {}) for name in names]
    if args.bounded or args.mgh_settings:
        variants.extend((name, {"bounded": True}) for name in names if name in BOUNDED_MGH)
    for name, settings in variants:
        try:  # a problem that cannot be built (a download that failed) must not lose the report of the others
            problem = get_problem(name, dtype=dtype, device=device, **settings)
            default_starts = [0] if args.smoke else range(min(3, len(problem.starts)))
            starts = args.start if args.start is not None else default_starts
            for start in starts:
                if not 0 <= start < len(problem.starts):
                    raise ValueError(f"{name} has no start at index {start}")
        except (OSError, ValueError) as err:
            failures.append({"problem": name, "parameters": settings, "message": f"{type(err).__name__}: {err}"})
            _write(args.out, json.dumps(report, allow_nan=False, indent=2) + "\n")
            continue
        parameters = problem.metadata.get("parameters", {})
        problem_key = (problem.name, json.dumps(parameters, sort_keys=True))
        if problem_key in seen:
            continue
        seen.add(problem_key)
        nvar = problem.n if problem.manifold is None else problem.manifold.tangent_size(problem.x0)
        m = parameters.get("m")
        if problem.family == "bal":
            m = 2 * problem.metadata["n_observations"]
        elif problem.family == "nist":
            m = problem.metadata["y"].numel()
        # The name the problem was asked for: mgh.pb1 is an alias of scipy.rosen, and an MGH report must file it
        # under mgh. Two names of one problem still run once (problem_key).
        problems.append(
            {
                "name": name,
                "canonical_name": problem.name,
                "parameters": parameters,
                "nvar": nvar,
                "m": m,
                "ncon": 0,
                "has_bounds": problem.bounds is not None,
                "objtype": "least_squares" if problem.is_least_squares else "scalar",
                "optimal_cost": problem.optimal_cost,
                "best_known_cost": problem.metadata.get("best_known_cost"),
            }
        )
        case_start = len(rows)
        for start in starts:
            for solver in bounded_solvers if settings.get("bounded") else solvers:
                adapter, default_budget = registry[solver]
                budget = args.max_iter if args.max_iter is not None else default_budget
                rows.append(
                    dict(
                        run_case(problem, start, solver, min(3, budget) if args.smoke else budget, adapter),
                        problem=name,
                        parameters=parameters,
                        nvar=nvar,
                        ncon=0,
                    )
                )
        if problem.optimal_cost is None and problem.metadata.get("best_known_cost") is None:
            problems[-1]["best_observed_cost"] = _score_against_best(rows[case_start:])
        _write(args.out, json.dumps(report, allow_nan=False, indent=2) + "\n")  # keep what has run if a later one dies
    return failures


def _score_against_best(rows: list[dict[str, Any]]) -> float | None:
    """Score the runs of a problem without a known optimum against the best cost that any of them reached.

    The digits and ``solved`` of those rows are relative to that cost (like Ceres's tables for BAL): an empirical
    reference, which does not certify a global optimum, and which makes the best run solved by construction.
    """
    costs = [row["objective"] for row in rows if row["objective"] is not None]
    if not costs:
        return None
    best = min(costs)
    for row in rows:
        if row["objective"] is None:
            continue
        error = abs(row["objective"] - best) / (best if best > 0 else 1.0)
        row["digits"] = min(-math.log10(max(error, 1e-300)), 300.0)
        row["solved"] = row["digits"] >= COST_SOLVED_DIGITS
    return best


def _write(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    """Run the benchmark command and return its exit status."""
    parser = _parser()
    args = parser.parse_args(argv)
    args.argv = sys.argv[1:] if argv is None else list(argv)
    try:
        if args.command == "list-solvers":
            for name, (solver, _) in _solver_settings(args).items():
                needs = ", ".join(solver.dependencies) or "required dependencies only"
                print(f"{name}\t{needs}" + ("\topt-in: run only with --solver" if solver.opt_in else ""))
        elif args.command == "run":
            if failures := _run(args):
                for failure in failures:
                    print(f"{failure['problem']}: {failure['message']}", file=sys.stderr)
                return 1
        else:
            _write(args.html, render_html(json.loads(args.input.read_text(encoding="utf-8"))))
    except (OSError, ValueError) as err:
        parser.error(str(err))
    return 0
