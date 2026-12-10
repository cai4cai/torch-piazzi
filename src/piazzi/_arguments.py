"""Checks of the arguments that the solvers and their helpers share, with one wording for each kind of mistake."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any


def check_choice(name: str, value: Any, choices: Sequence[str]) -> None:
    """Raise ``ValueError`` unless ``value`` is one of ``choices``: ``name must be 'a', 'b' or 'c', got ...``."""
    if value not in choices:
        quoted = [repr(choice) for choice in choices]
        options = quoted[0] if len(quoted) == 1 else f"{', '.join(quoted[:-1])} or {quoted[-1]}"
        raise ValueError(f"{name} must be {options}, got {value!r}")


def check_integer(name: str, value: Any, minimum: int) -> None:
    """Raise ``ValueError`` unless ``value`` is an integer (not a bool) of at least ``minimum`` (0 or 1)."""
    if isinstance(value, bool) or not (isinstance(value, int) and value >= minimum):
        kind = "nonnegative" if minimum == 0 else "positive"
        raise ValueError(f"{name} must be a {kind} integer, got {value!r}")


def check_tolerances(ftol: float, gtol: float, xtol: float) -> None:
    """Raise ``ValueError`` unless ``ftol``, ``gtol`` and ``xtol`` are non-negative numbers."""
    for name, value in (("ftol", ftol), ("gtol", gtol), ("xtol", xtol)):
        if not value >= 0:
            raise ValueError(f"{name} must be non-negative, got {value!r}")
