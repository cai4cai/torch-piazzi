"""The NIST StRD benchmark of ``notebooks/nist_strd.ipynb``, for the slow regression test.

The problems are those of ``piazzi.benchmark`` (``nist.strd.*``), and the notebook is the single source of
the scoring and the solver settings: the cells tagged ``nist-definitions``, ``nist-loader``, ``nist-scoring``
and ``nist-solvers`` are executed here, so a change to a solver setting in the notebook is a change to the
benchmark.
Only piazzi's own solvers are benchmarked (the notebook's SciPy runs are left out).

The baseline, ``tests/nist_baseline.json``, holds for every run (solver, problem, start) the
correct digits, whether the solver reported convergence, and the evaluations used. Regenerate it
with ``uv run python scripts/nist_baseline.py`` and review the diff.
"""

from __future__ import annotations

import contextlib
import io
import json
import math
import os
import re
import time
import urllib.request
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import baseline_rules
import torch

import piazzi
import piazzi.benchmark

ROOT = Path(__file__).resolve().parent.parent
NOTEBOOK = ROOT / "notebooks" / "nist_strd.ipynb"
BASELINE = Path(__file__).with_name("nist_baseline.json")
TAGS = ("nist-definitions", "nist-loader", "nist-scoring", "nist-solvers")


class Benchmark:
    """The notebook's problems and solvers, loaded from its tagged cells."""

    def __init__(self):
        cells = json.loads(NOTEBOOK.read_text())["cells"]
        source = {tag: "".join(c["source"]) for c in cells for tag in c.get("metadata", {}).get("tags", [])}
        missing = [tag for tag in TAGS if tag not in source]
        if missing:
            raise RuntimeError(f"{NOTEBOOK.name} has no cell tagged {missing}")
        self.namespace = {
            "math": math,
            "os": os,
            "re": re,
            "time": time,
            "urllib": urllib,
            "Counter": Counter,
            "dataclass": dataclass,
            "Path": Path,
            "torch": torch,
            "piazzi": piazzi,
            "SMOKE": False,
        }
        with contextlib.redirect_stdout(io.StringIO()):  # the loader cell prints a table
            exec(source["nist-definitions"], self.namespace)
            exec(source["nist-loader"], self.namespace)
            exec(source["nist-scoring"], self.namespace)
            exec(source["nist-solvers"], self.namespace)

    @property
    def solved(self) -> float:
        return self.namespace["SOLVED"]

    @property
    def problems(self) -> list[str]:
        return list(self.namespace["PROBLEMS"])

    @property
    def solvers(self) -> list[str]:
        """piazzi's own solvers: the least-squares methods and the generic ones, without SciPy's."""
        return [s for s in [*self.namespace["SOLVERS"], *self.namespace["GENERIC"]] if not s.startswith("scipy")]

    def run(self, solver: str, problem: str, start: int) -> dict:
        """Solve ``problem`` from start ``start`` (0 or 1) with ``solver``: the notebook's ``solve``."""
        result = self.namespace["solve"](self.namespace["PROBLEMS"][problem], start, solver)
        evals = result["n_system"] + result["n_fun"] + result["n_fun_grad"]
        # Rounded down, so that a run just below the threshold (4.96 digits) is unsolved here, as in the notebook.
        entry = {"lre": math.floor(result["lre"] * 10) / 10, "converged": bool(result["converged"]), "evals": evals}
        if baseline_rules.raised(entry):  # the notebook's message is then the repr of the exception: keep its name
            entry["error"] = result["message"].partition("(")[0]
        return entry


def key(solver: str, problem: str, start: int) -> str:
    """The baseline key of a run; ``start`` is 0 or 1."""
    return f"{solver}|{problem}|{start + 1}"


def read_baseline() -> dict[str, dict]:
    return json.loads(BASELINE.read_text())["runs"] if BASELINE.exists() else {}


def write_baseline(runs: dict[str, dict]) -> None:
    # One run per line keeps the diff of a regenerated baseline readable.
    lines = [f"  {json.dumps(k)}: {json.dumps(v)}" for k, v in sorted(runs.items())]
    BASELINE.write_text('{\n "runs": {\n' + ",\n".join(lines) + "\n }\n}\n")
