"""PyTorch front end for CMA-ES (the ``cma`` package), a derivative-free, population-based baseline.

``cma`` is an optional dependency, so ``import piazzi`` does not load this module. Import it explicitly, after
installing ``cma`` (``pip install "piazzi[cma]"``)::

    import piazzi.cma

    res = piazzi.cma.minimize(fun, x0, sigma0=0.3, options={"maxfevals": 2000})

The wrapper converts between PyTorch and NumPy: ``fun`` takes and returns tensors, and the result is a
:class:`piazzi.OptimizeResult` like the native solvers return.
"""

import warnings

try:
    with warnings.catch_warnings():
        # cma 4.x imports matplotlib for its plots when imported (in cma.s), and warns when matplotlib is missing,
        # which the wrapper does not need: silence that one warning, so that importing piazzi.cma is quiet without
        # matplotlib. Remove the filter if cma stops warning there (see the workarounds in docs/contributing.md).
        warnings.filterwarnings(
            "ignore", message=r"Could not import matplotlib\.pyplot", category=UserWarning, module=r"cma\."
        )
        import cma  # noqa: F401
except ImportError as e:
    raise ImportError(
        'piazzi.cma needs the cma package, an optional dependency: install it with pip install "piazzi[cma]"'
    ) from e

from ._minimize import minimize

__all__ = ["minimize"]
