CMA-ES backend
==============

.. module:: piazzi.cma

A wrapper that runs CMA-ES, the covariance matrix adaptation evolution strategy of the
`cma <https://github.com/CMA-ES/pycma>`_ package, on PyTorch functions, with the calling convention of
:func:`piazzi.scipy.minimize`: a derivative-free, population-based baseline for comparing a local method with
a more global one on the same problem. Requires the ``piazzi[cma]`` extra; ``import piazzi`` does not load it.
See the :doc:`backends guide <../guide/backends>`.

.. autofunction:: minimize
