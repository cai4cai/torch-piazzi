"""piazzi: deterministic PyTorch solvers for nonlinear fitting problems.

Named after Giuseppe Piazzi, who discovered Ceres in 1801; Gauss recovered it from
Piazzi's observations with the method of least squares.
"""

from ._batched import BatchedOptimizeResult, least_squares_batched, least_squares_system_batched
from ._batched_minimize import minimize_batched
from ._dogleg import dogleg
from ._finite_difference import finite_difference
from ._gauss_newton import gauss_newton, levenberg_marquardt
from ._hzcg import hzcg
from ._lbfgs import bfgs, lbfgs
from ._least_squares import least_squares, least_squares_system, residual_model
from ._linear_solvers import (
    LinearSolver,
    ModelPreconditioner,
    cg_solver,
    dense_solver,
    iterative_schur_solver,
    lsmr_solver,
    qr_solver,
    schur_solver,
)
from ._local_quadratic_model import LocalQuadraticModel
from ._losses import LOSSES, robust_cost, robust_weights
from ._manifolds import SE3, SO3, Euclidean, Manifold, Product, Subset, se3_exp, se3_log, so3_exp, so3_hat, so3_log
from ._minimize import MINIMIZE_METHODS, minimize
from ._progress import ProgressHandler, print_progress
from ._residual_blocks import ResidualBlocks
from ._results import IterationInfo, OptimizeResult
from ._separable import correlation_residual, varpro_residual
from ._trf import trf

try:
    from ._version import __version__
except ImportError:
    from importlib.metadata import PackageNotFoundError, version

    try:
        __version__ = version("piazzi")
    except PackageNotFoundError:
        __version__ = "0.0.0.dev0+unknown"

__all__ = [
    "LOSSES",
    "MINIMIZE_METHODS",
    "SE3",
    "SO3",
    "BatchedOptimizeResult",
    "Euclidean",
    "IterationInfo",
    "LinearSolver",
    "LocalQuadraticModel",
    "Manifold",
    "ModelPreconditioner",
    "OptimizeResult",
    "Product",
    "ProgressHandler",
    "ResidualBlocks",
    "Subset",
    "bfgs",
    "cg_solver",
    "correlation_residual",
    "dense_solver",
    "dogleg",
    "finite_difference",
    "gauss_newton",
    "hzcg",
    "iterative_schur_solver",
    "lbfgs",
    "least_squares",
    "least_squares_batched",
    "least_squares_system",
    "least_squares_system_batched",
    "levenberg_marquardt",
    "lsmr_solver",
    "minimize",
    "minimize_batched",
    "print_progress",
    "qr_solver",
    "residual_model",
    "robust_cost",
    "robust_weights",
    "schur_solver",
    "se3_exp",
    "se3_log",
    "so3_exp",
    "so3_hat",
    "so3_log",
    "trf",
    "varpro_residual",
]
