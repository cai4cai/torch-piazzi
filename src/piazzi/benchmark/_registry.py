"""The registry of benchmark problems: canonical names, aliases and lazy construction."""

from __future__ import annotations

import difflib
from typing import Any

import torch

from . import _bal, _mgh, _nist, _scipy, _svr
from ._problem import BenchmarkProblem, Builder

# Canonical name -> function that builds the problem. A family adds its problems here.
_BUILDERS: dict[str, Builder] = {**_scipy.BUILDERS, **_mgh.BUILDERS, **_nist.BUILDERS, **_bal.BUILDERS, **_svr.BUILDERS}

# Alias -> (canonical name, the parameters that the alias stands for). An alias is another name for the same problem,
# never a second problem: one that fixes parameters does not accept any, so that it cannot turn into another problem.
_ALIASES: dict[str, tuple[str, dict[str, Any]]] = {
    # Rosenbrock from (-1.2, 1) is problem 1 of Moré, Garbow and Hillstrom
    "mgh.pb1": ("scipy.rosen", {"n": 2}),
}


def _in_family(name: str, family: str) -> bool:
    return name == family or name.startswith(family + ".")


def _resolve(name: str) -> tuple[str, dict[str, Any]]:
    """The canonical name of a problem or alias, and the parameters that an alias fixes."""
    canonical, fixed = _ALIASES.get(name, (name, {}))
    if canonical not in _BUILDERS:
        known = [*_BUILDERS, *_ALIASES]
        close = difflib.get_close_matches(name, known, n=3)
        hint = f"; did you mean {', '.join(repr(c) for c in close)}?" if close else ""
        raise ValueError(f"unknown benchmark problem {name!r}{hint} (see list_problems())")
    return canonical, fixed


def get_problem(
    name: str, *, dtype: torch.dtype = torch.float64, device: torch.device | str | None = None, **parameters
) -> BenchmarkProblem:
    """Return a benchmark problem by name.

    The name is ``"<family>.<problem>"``, such as ``"mgh.pb12"``, or an alias of one: :func:`list_problems` shows
    both. A problem that needs data downloads it on first use and caches it. An alias that stands for a problem with
    given parameters (``"mgh.pb1"`` is ``"scipy.rosen"`` with ``n=2``) takes no parameters of its own.

    Args:
        name (str): The canonical name or an alias.

    Keyword Args:
        dtype (torch.dtype, optional): The dtype of the starting point and the bounds. Default: ``torch.float64``
        device (torch.device or str, optional): The device of the starting point and the bounds. Default: the
            default device of PyTorch.
        **parameters: The parameters of a problem that has some, such as ``n`` for ``"scipy.rosen"``, or
            ``bounded=True`` for the problems of ``"mgh"`` that have bounds in the literature.

    Returns:
        BenchmarkProblem: The problem, under its canonical name.

    Raises:
        ValueError: If there is no such problem, or if an alias that fixes parameters is given some.

    Example::

        >>> import piazzi.benchmark
        >>> pb = piazzi.benchmark.get_problem("mgh.pb12", bounded=True)
        >>> pb.name, pb.n, pb.x0.tolist()
        ('mgh.pb12', 3, [0.0, 9.5, 20.0])
        >>> res = piazzi.least_squares(pb.fun, pb.x0, method="trf", bounds=pb.bounds)
        >>> pb.log_relative_error(res.fun.item()) > 4
        True
    """
    canonical, fixed = _resolve(name)
    if fixed and parameters:
        args = ", ".join(f"{k}={v!r}" for k, v in fixed.items())
        raise ValueError(
            f"{name!r} is an alias of {canonical!r} with {args}: it takes no parameters "
            f"(call get_problem({canonical!r}, ...) for another {canonical!r})"
        )
    return _BUILDERS[canonical](dtype, device, **fixed, **parameters)


def list_problems(family: str | None = None) -> dict[str, tuple[str, ...]]:
    """List the benchmark problems with their aliases.

    Args:
        family (str, optional): Only the problems of this family, such as ``"mgh"`` or ``"nist.strd"``: those with a
            canonical name or an alias in it. Default: ``None``, all families.

    Returns:
        dict: The canonical name of each problem, in order, mapped to a tuple of its aliases (empty if it has none).
        Iterate over the dict for the canonical names; every key and every alias is accepted by
        :func:`piazzi.benchmark.get_problem`.

    Example::

        >>> import piazzi.benchmark
        >>> names = piazzi.benchmark.list_problems("mgh")
        >>> list(names)[:3]
        ['scipy.rosen', 'mgh.pb2', 'mgh.pb3']
        >>> names["scipy.rosen"]
        ('mgh.pb1',)
    """
    listing = {name: tuple(alias for alias, (target, _) in _ALIASES.items() if target == name) for name in _BUILDERS}
    if family is None:
        return listing
    return {name: aliases for name, aliases in listing.items() if any(_in_family(n, family) for n in (name, *aliases))}
