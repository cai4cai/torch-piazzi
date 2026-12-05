NLopt backend
=============

.. module:: piazzi.nlopt

A wrapper that runs the algorithms of `NLopt <https://nlopt.readthedocs.io/>`_ on PyTorch functions,
with the calling convention of :func:`piazzi.scipy.minimize`, so you can compare backends on the same
problem. Requires the ``piazzi[nlopt]`` extra; ``import piazzi`` does not load it. See the
:doc:`backends guide <../guide/backends>`.

.. autofunction:: minimize
