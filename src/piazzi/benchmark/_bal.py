"""Bundle adjustment problems from the Bundle Adjustment in the Large (BAL) datasets.

Agarwal, Snavely, Seitz and Szeliski, *Bundle Adjustment in the Large*, ECCV 2010
(https://grail.cs.washington.edu/projects/bal/). The files are downloaded on first use and cached in the data
folder (see ``data/README.md``). The problems are named ``"bal.<family>_<cameras>"``, for example
``"bal.ladybug_49"``, the Ladybug problem with 49 cameras and 7776 points. The problems are a subset of the Ladybug,
Trafalgar, Dubrovnik and Venice families, small enough that :func:`piazzi.schur_solver` solves their normal equations.

The parameters are on a manifold: each camera is a pose in SE(3), stored as a 4 x 4 rigid transform that maps world
coordinates to camera coordinates, and its three intrinsics (focal length and two radial distortion coefficients),
then the 3D points. The vector ``x`` is the ambient one, ``19`` numbers per camera (16 for the pose, 3 for the
intrinsics) followed by 3 per point; ``metadata["unpack"]`` splits it. The problem has the residual blocks, whose
sparse normal equations are what the solvers of piazzi take.

A bundle adjustment has no certified minimum, so ``optimal_cost`` is ``None``, and ``metadata["best_known_cost"]`` is
the lowest cost ``0.5 * r.square().sum()`` known from BAL's initial guess, without a robust loss (``BEST_KNOWN_COSTS``).
"""

from __future__ import annotations

import bz2
from collections.abc import Callable
from functools import cache, partial
from typing import TYPE_CHECKING, Any

import torch
from torch import Tensor

from .._manifolds import SE3, Euclidean, Product, so3_exp
from .._residual_blocks import ResidualBlocks
from ._data import data_dir, fetch
from ._problem import BenchmarkProblem, Builder

if TYPE_CHECKING:  # NumPy is not a required dependency of piazzi: only reading a BAL file needs it
    import numpy as np

URL = "https://grail.cs.washington.edu/projects/bal/data/{family}/problem-{cameras}-{points}-pre.txt.bz2"
REFERENCE = "Agarwal, Snavely, Seitz and Szeliski, Bundle Adjustment in the Large, ECCV 2010"

# name -> (BAL family folder, cameras, points)
PROBLEMS = {
    "ladybug_49": ("ladybug", 49, 7776),
    "ladybug_73": ("ladybug", 73, 11032),
    "trafalgar_21": ("trafalgar", 21, 11315),
    "trafalgar_50": ("trafalgar", 50, 20431),
    "dubrovnik_16": ("dubrovnik", 16, 22106),
    "dubrovnik_88": ("dubrovnik", 88, 64298),
    "ladybug_138": ("ladybug", 138, 19878),
    "venice_52": ("venice", 52, 64053),
}

# name -> the lowest cost known from BAL's initial guess, 0.5 * |r|^2 without a robust loss, to 10 digits. Each is the
# end of a run of piazzi's Levenberg-Marquardt with the Schur solver in float64 (damping="marquardt", max_step=1e3,
# up to 500 iterations for the subset of the slow test, 300 for the larger problems), stopped by its own convergence
# test unless noted, and no lower than any run of tests/bal_benchmark.py. scripts/bal_baseline.py reports a run
# that ends lower: update the value then. A problem without an entry (one just added, before its first long run)
# has None.
BEST_KNOWN_COSTS = {
    "ladybug_49": 13344.30081,  # after 500 iterations, not converged: the slowest of the subset
    "ladybug_73": 17099.47197,
    "trafalgar_21": 30378.63580,
    "trafalgar_50": 51609.14105,
    # Ceres Solver's bundle_adjuster reaches 1.803391e+04 from 4.185660e+06, the initial cost here too (the example
    # of Solver::Summary::FullReport() in http://ceres-solver.org/solving_faqs.html, Ceres 2.3).
    "dubrovnik_16": 18033.90348,
    # Ceres Solver 2.2 Levenberg-Marquardt (SPARSE_SCHUR, 100 iterations, not converged), from the initial guess
    # (tvercaut/piazzicppoptimbench#5, re-evaluated with piazzi's objective at Ceres' final x).
    "dubrovnik_88": 277467.5857,
    "ladybug_138": 59386.90873,  # dogleg of tests/bal_benchmark.py (100 iterations, not converged), below LM after 300
    # Ceres Solver 2.2 Levenberg-Marquardt (SPARSE_SCHUR, 100 iterations, not converged), from the initial guess
    # (tvercaut/piazzicppoptimbench#5, re-evaluated with piazzi's objective at Ceres' final x).
    "venice_52": 241680.9631,
}


def project(T: Tensor, k: Tensor, X: Tensor) -> Tensor:
    """Project the point ``X`` through the camera with pose ``T`` (4, 4) and intrinsics ``k = (f, k1, k2)``."""
    P = T[:3, :3] @ X + T[:3, 3]
    p = -P[:2] / P[2]
    n = (p * p).sum()
    return k[0] * (1 + k[1] * n + k[2] * n * n) * p


def observation_residual(cam: Tensor, X: Tensor, u: Tensor) -> Tensor:
    """The residual of one observation: the camera block (the pose as 16 entries, then the 3 intrinsics), the point."""
    T, k = cam[:16].reshape(4, 4), cam[16:]
    return project(T, k, X) - u


@cache
def read_bal_data(name: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Download (once) and parse a BAL file: camera parameters, 3D points, camera and point indices, pixels.

    The camera parameters are the 9 of BAL: a rotation vector, a translation, the focal length and two radial
    distortion coefficients.
    """
    import numpy as np

    family, cameras, points = PROBLEMS[name]
    url = URL.format(family=family, cameras=cameras, points=points)
    path = fetch(url, data_dir() / "bal" / url.rsplit("/", 1)[1], lambda content: content.startswith(b"BZh"))
    with bz2.open(path, "rt") as f:
        n_cameras, n_points, n_observations = map(int, f.readline().split())
        if (n_cameras, n_points) != (cameras, points):
            raise ValueError(f"BAL dimensions in {path.name} do not match {name}")
        observations = np.loadtxt(f, max_rows=n_observations)
        params = np.loadtxt(f)
    camera_params = params[: n_cameras * 9].reshape(n_cameras, 9)
    points_3d = params[n_cameras * 9 :].reshape(n_points, 3)
    camera_indices = observations[:, 0].astype(int)
    point_indices = observations[:, 1].astype(int)
    points_2d = observations[:, 2:]
    return camera_params, points_3d, camera_indices, point_indices, points_2d


def camera_manifold(n_cameras: int, n_points: int) -> tuple[Product, Product]:
    """The manifold of the parameters, and the manifold of one camera.

    A camera is a pose and its three intrinsics. The pose is on SE(3) with ``side="left"``: the increment acts in
    the camera frame, so its rotation turns about the camera centre (the default ``side="right"`` would rotate
    about the world origin). All the points are Euclidean.
    """
    pose = SE3(side="left")
    camera_block = Product(pose, Euclidean(3))
    manifold = Product(*[m for _ in range(n_cameras) for m in (pose, Euclidean(3))], Euclidean(3 * n_points))
    return manifold, camera_block


def initial_vector(camera_params: np.ndarray, points_3d: np.ndarray, dtype, device) -> Tensor:
    """The ambient vector of BAL's initial guess: per camera a 4 x 4 pose and 3 intrinsics, then the points."""
    n_cameras = len(camera_params)

    def tensor(a: np.ndarray) -> Tensor:
        return torch.as_tensor(a, dtype=dtype, device=device)

    T0 = torch.eye(4, dtype=dtype, device=device).repeat(n_cameras, 1, 1)
    T0[:, :3, :3] = so3_exp(tensor(camera_params[:, :3]))  # BAL gives the rotation as a rotation vector
    T0[:, :3, 3] = tensor(camera_params[:, 3:6])
    cameras = torch.cat([T0.reshape(n_cameras, 16), tensor(camera_params[:, 6:])], 1)
    return torch.cat([cameras.reshape(-1), tensor(points_3d).reshape(-1)])


def unpack(x: Tensor, n_cameras: int, n_points: int) -> tuple[Tensor, Tensor, Tensor]:
    """Split the ambient vector, batched: poses (cameras, 4, 4), intrinsics (cameras, 3), points (points, 3)."""
    cams = x[: 19 * n_cameras].reshape(n_cameras, 19)
    return cams[:, :16].reshape(n_cameras, 4, 4), cams[:, 16:], x[19 * n_cameras :].reshape(n_points, 3)


def make_residuals(
    camera_indices: np.ndarray, point_indices: np.ndarray, points_2d: np.ndarray, n_cameras: int, n_points: int
) -> Callable[[Tensor], Tensor]:
    """The residuals of all the observations as one dense vector, with ``torch.vmap`` over ``project``."""
    # The observations on the device and in the dtype of x, so that the residuals run wherever x lives.
    observations: dict[tuple[torch.device, torch.dtype], tuple[Tensor, Tensor, Tensor]] = {}

    def residuals(x: Tensor) -> Tensor:
        key = (x.device, x.dtype)
        if key not in observations:
            observations[key] = (
                torch.as_tensor(camera_indices, device=x.device),
                torch.as_tensor(point_indices, device=x.device),
                torch.as_tensor(points_2d, device=x.device, dtype=x.dtype),
            )
        cam_idx, pt_idx, uv = observations[key]
        T, k, X = unpack(x, n_cameras, n_points)
        return (torch.vmap(project)(T[cam_idx], k[cam_idx], X[pt_idx]) - uv).reshape(-1)

    return residuals


def make_blocks(
    camera_block: Product,
    n_cameras: int,
    n_points: int,
    camera_indices: np.ndarray,
    point_indices: np.ndarray,
    points_2d: np.ndarray,
) -> ResidualBlocks:
    """The residuals as blocks, for sparse normal equations: observation ``i`` sees camera ``c_i`` and point ``p_i``."""
    return ResidualBlocks(
        observation_residual,
        groups=[(camera_block, n_cameras), (Euclidean(3), n_points)],
        index=[torch.as_tensor(camera_indices), torch.as_tensor(point_indices)],
        data=(torch.as_tensor(points_2d),),
    )


def _build(name: str, dtype: torch.dtype, device: torch.device | str | None) -> BenchmarkProblem:
    camera_params, points_3d, camera_indices, point_indices, points_2d = read_bal_data(name)
    n_cameras, n_points = len(camera_params), len(points_3d)
    manifold, camera_block = camera_manifold(n_cameras, n_points)
    family, cameras, points = PROBLEMS[name]
    metadata: dict[str, Any] = {
        "n_cameras": n_cameras,
        "n_points": n_points,
        "n_observations": len(points_2d),
        "best_known_cost": BEST_KNOWN_COSTS.get(name),  # None until one is computed
        "unpack": partial(unpack, n_cameras=n_cameras, n_points=n_points),
        "camera_params": camera_params,
        "points_3d": points_3d,
        "camera_indices": camera_indices,
        "point_indices": point_indices,
        "points_2d": points_2d,
    }
    return BenchmarkProblem(
        name=f"bal.{name}",
        title=f"Bundle adjustment in the large, {family.capitalize()} {cameras}: {points} points",
        fun=make_residuals(camera_indices, point_indices, points_2d, n_cameras, n_points),
        starts=(initial_vector(camera_params, points_3d, dtype, device),),
        manifold=manifold,
        blocks=make_blocks(camera_block, n_cameras, n_points, camera_indices, point_indices, points_2d),
        metadata=metadata,
        reference=REFERENCE,
    )


BUILDERS: dict[str, Builder] = {f"bal.{name}": partial(_build, name) for name in PROBLEMS}
