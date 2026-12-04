"""A wrapper around NLopt (the ``nlopt`` package), for comparing its algorithms with piazzi's native solvers.

NLopt is an optional dependency, so ``import piazzi`` does not load this module. Import it
explicitly, after installing it (``pip install "piazzi[nlopt]"``)::

    import piazzi.nlopt

    res = piazzi.nlopt.minimize(fun, x0, method="LN_BOBYQA", options={"maxeval": 500})

Importing it also registers its methods in :data:`piazzi.MINIMIZE_METHODS` under the prefixed names
``"nlopt-ln_bobyqa"``, ``"nlopt-ld_lbfgs"``, ..., so ``piazzi.minimize(fun, x0, method="nlopt-ln_bobyqa")``
works too (that call imports this module itself).
"""

try:
    import nlopt  # noqa: F401
except ImportError as e:
    raise ImportError(
        'piazzi.nlopt needs NLopt, an optional dependency: install it with pip install "piazzi[nlopt]"'
    ) from e

from .._minimize import MINIMIZE_METHODS
from ._minimize import METHODS, minimize

__all__ = ["METHODS", "minimize"]


def _register(name: str):
    def method(fun, x0, *, has_aux=False, callback=None, **options):
        return minimize(fun, x0, name, has_aux=has_aux, callback=callback, options=options)

    method.__name__ = method.__qualname__ = f"nlopt_{name.lower()}"
    method.__doc__ = f"NLopt's ``{name}`` through :func:`piazzi.nlopt.minimize`."
    return method


for _name in METHODS:
    MINIMIZE_METHODS[f"nlopt-{_name.lower()}"] = _register(_name)
