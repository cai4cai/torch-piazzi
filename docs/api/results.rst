Results and callbacks
=====================

.. currentmodule:: piazzi

Every solver and wrapper returns an :class:`OptimizeResult`, and passes an
:class:`IterationInfo` to ``callback`` after every iteration. :func:`print_progress` is a
ready-made callback that prints them. The batched interfaces (:func:`least_squares_batched`,
:func:`least_squares_system_batched`) return a :class:`BatchedOptimizeResult`, one row per problem, and pass
each problem's own :class:`IterationInfo` to ``callback``, with the problem's row in ``info.problem``.

.. autoclass:: OptimizeResult
   :members: evaluation_cost

.. autoclass:: IterationInfo
   :members: evaluation_cost

.. autoclass:: BatchedOptimizeResult
   :members: row

.. autofunction:: print_progress
