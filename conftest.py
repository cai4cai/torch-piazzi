"""Pytest setup shared by the test suite and the docstring examples (``--doctest-modules`` on ``src/``)."""

import importlib.util

import pytest
import torch

import piazzi

# The SciPy wrappers import SciPy at module level: skip their docstrings when the extra is missing.
collect_ignore_glob = [] if importlib.util.find_spec("scipy") else ["src/piazzi/scipy/*"]
# Likewise for pytorch-minimize.
if not importlib.util.find_spec("torchmin"):
    collect_ignore_glob.append("src/piazzi/torchmin/*")
# The notebook helpers need matplotlib and IPython, which the test jobs do not install, and have no docstring examples.
collect_ignore_glob.append("src/piazzi/benchmark/notebook.py")
# Likewise for NLopt (the module raises ImportError without it).
if not importlib.util.find_spec("nlopt"):
    collect_ignore_glob.append("src/piazzi/nlopt/*")
# Likewise for cma.
if not importlib.util.find_spec("cma"):
    collect_ignore_glob.append("src/piazzi/cma/*")
# Likewise for PyPose (the modules raise ImportError without it).
if not importlib.util.find_spec("pypose"):
    collect_ignore_glob.append("src/piazzi/pypose/*")


@pytest.fixture(autouse=True)
def _doctest_namespace(doctest_namespace):
    """Docstring examples use ``torch`` and ``piazzi`` without importing them, as PyTorch's do."""
    doctest_namespace["torch"] = torch
    doctest_namespace["piazzi"] = piazzi
