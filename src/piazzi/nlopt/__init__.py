# pyright: reportMissingImports=false
# NLopt has no wheels for Python 3.15 yet (https://github.com/DanielBok/nlopt-python/issues/66), so CI type-checks this
# package there without it. Remove this line once NLopt installs on the newest Python in CI.
"""PyTorch front end for NLopt, for comparing its algorithms with piazzi's own on the same problem.

NLopt is an optional dependency, so ``import piazzi`` does not load this module. Import it explicitly, after
installing NLopt (``pip install "piazzi[nlopt]"``)::

    import piazzi.nlopt

    res = piazzi.nlopt.minimize(fun, x0, method="LN_BOBYQA", options={"maxeval": 200})

The wrapper converts between PyTorch and NumPy: ``fun`` takes and returns tensors, and the result is a
:class:`piazzi.OptimizeResult` like the native solvers return.
"""

try:
    import nlopt  # noqa: F401
except ImportError as e:
    raise ImportError(
        'piazzi.nlopt needs NLopt, an optional dependency: install it with pip install "piazzi[nlopt]"'
    ) from e

from ._minimize import minimize

__all__ = ["minimize"]
