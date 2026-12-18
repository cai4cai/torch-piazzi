API reference
=============

.. currentmodule:: piazzi

Everything below is importable from ``piazzi``, except the optional backends in
``piazzi.scipy``, ``piazzi.pypose``, ``piazzi.torchmin`` and ``piazzi.benchmark``. Start with the high-level interfaces; the method-specific solvers are the
algorithms they run, for when you need a method's full control.

:doc:`High-level interfaces <interfaces>`
-----------------------------------------

SciPy-style entry points: give residuals or a scalar objective, choose the method by name.
:func:`finite_difference` wraps an objective that autograd cannot differentiate.

.. autosummary::
   :nosignatures:

   least_squares
   least_squares_system
   least_squares_batched
   least_squares_system_batched
   minimize
   minimize_batched
   finite_difference

The methods :func:`minimize` knows by name are in :data:`MINIMIZE_METHODS`.

:doc:`Method-specific solvers <methods>`
----------------------------------------

The algorithms behind the interfaces, with every setting exposed, and the objects that build
their normal equations. Use them directly for one method's full control; for a system that you
assemble yourself, :func:`least_squares_system` chooses the method by name.

.. autosummary::
   :nosignatures:

   gauss_newton
   levenberg_marquardt
   dogleg
   trf
   lbfgs
   bfgs
   hzcg
   residual_model
   ResidualBlocks
   LocalQuadraticModel

:doc:`Separable problems <separable>`
-------------------------------------------

Residuals with the linear parameters eliminated, to call inside the residual function given
to :func:`least_squares`.

.. autosummary::
   :nosignatures:

   varpro_residual
   correlation_residual

:doc:`Results and callbacks <results>`
--------------------------------------

.. autosummary::
   :nosignatures:

   OptimizeResult
   IterationInfo
   BatchedOptimizeResult
   print_progress
   ProgressHandler

:doc:`Robust losses <losses>`
-----------------------------

.. autosummary::
   :nosignatures:

   robust_cost
   robust_weights

The built-in losses by name are in :data:`LOSSES`.

:doc:`Manifolds and Lie groups <manifolds>`
-------------------------------------------

.. autosummary::
   :nosignatures:

   Manifold
   Euclidean
   Subset
   SO3
   SE3
   Product
   so3_exp
   so3_log
   so3_hat
   se3_exp
   se3_log

:doc:`Linear solvers <linear-solvers>`
--------------------------------------

.. autosummary::
   :nosignatures:

   dense_solver
   cg_solver
   qr_solver
   lsmr_solver
   schur_solver
   iterative_schur_solver
   ModelPreconditioner

Custom solvers follow the :data:`LinearSolver` signature.

:doc:`SciPy backend <scipy>`
----------------------------

Requires the ``piazzi[scipy]`` extra.

.. currentmodule:: piazzi.scipy

.. autosummary::
   :nosignatures:

   least_squares
   minimize
   t2n
   n2t

:doc:`PyPose backend <pypose>`
------------------------------

Requires the ``piazzi[pypose]`` extra.

.. currentmodule:: piazzi.pypose

.. autosummary::
   :nosignatures:

   least_squares
   SE3
   SO3

:doc:`pytorch-minimize backend <torchmin>`
------------------------------------------

Requires the ``piazzi[torchmin]`` extra.

.. currentmodule:: piazzi.torchmin

.. autosummary::
   :nosignatures:

   minimize

:doc:`NLopt backend <nlopt>`
----------------------------

Requires the ``piazzi[nlopt]`` extra.

.. currentmodule:: piazzi.nlopt

.. autosummary::
   :nosignatures:

   minimize

:doc:`CMA-ES backend <cma>`
----------------------------

Requires the ``piazzi[cma]`` extra.

.. currentmodule:: piazzi.cma

.. autosummary::
   :nosignatures:

   minimize

:doc:`Benchmark problems <benchmark>`
-------------------------------------

Named test problems with their starting points, bounds and known optima.

.. currentmodule:: piazzi.benchmark

.. autosummary::
   :nosignatures:

   get_problem
   list_problems
   BenchmarkProblem

.. toctree::
   :hidden:

   interfaces
   methods
   separable
   results
   losses
   manifolds
   linear-solvers
   scipy
   pypose
   torchmin
   nlopt
   cma
   benchmark
