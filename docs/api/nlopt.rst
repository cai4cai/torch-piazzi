NLopt backend
=============

.. module:: piazzi.nlopt

A wrapper that runs the algorithms of `NLopt <https://nlopt.readthedocs.io>`_ on PyTorch functions, with
the calling convention of :func:`piazzi.minimize`, so you can compare backends on the same problem.
Requires the ``piazzi[nlopt]`` extra; ``import piazzi`` does not load it, and importing this module
registers ``"nlopt-<method>"`` in :data:`piazzi.MINIMIZE_METHODS`. See the :doc:`backends guide <../guide/backends>`.

.. autofunction:: minimize

.. data:: METHODS

   The NLopt algorithms the wrapper runs: the value-only ``LN_*`` ones (``"LN_BOBYQA"``, ``"LN_NEWUOA"``,
   ``"LN_SBPLX"``, ``"LN_COBYLA"``, ...) and the gradient-based ``LD_*`` ones (``"LD_LBFGS"``,
   ``"LD_SLSQP"``, ``"LD_MMA"``, ...). The augmented Lagrangian methods are not included.
