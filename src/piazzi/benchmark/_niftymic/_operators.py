"""NiftyMIC's slice acquisition operator, its adjoint, the Tikhonov reconstruction and the outlier rejection.

Ported from NiftyMIC 0.9 (``niftymic/base/psf.py``, ``reconstruction/linear_operators.py``, ``tikhonov_solver.py``,
``utilities/outlier_rejector.py``, ``validation/residual_evaluator.py``), NSoL 0.1.14
(``tikhonov_linear_solver.py``, ``linear_operators.py``, ``similarity_measures.py``) and NiftyMIC's ITK filters
``itkOrientedGaussianInterpolateImageFilter`` and ``itkAdjointOrientedGaussianInterpolateImageFilter``.

Pixel ``p`` of slice ``k`` is a Gaussian-weighted average of the volume's voxels: with ``c`` the continuous index of
the pixel's centre in the volume, ``A_k x (p) = sum_v w(v) x_v / sum_v w(v)`` over the voxels ``v`` of a box of
``3 sqrt(Sigma_dd) / s_d`` voxels around ``c`` along each axis ``d`` of the volume (clipped to the volume), with
``w(v) = exp(-(v - c)^T S Sigma^-1 S (v - c) / 2)``. ``Sigma`` is NiftyMIC's PSF covariance (in-plane FWHM 1.2
pixels, through-plane FWHM the slice thickness), rotated by the slice's current direction into the volume's axes,
and ``S`` the volume's spacing. A pixel whose centre falls outside the volume is 0. The adjoint uses the same
weights and normaliser, so it is the exact transpose.
"""

from __future__ import annotations

import math
import warnings
from collections.abc import Callable, Sequence

import torch
from torch import Tensor

from ._image import Image, resample
from ._itk_geometry import ItkGeometry, matvec, round_half_integer_up
from ._stacks import Stack

# PSF: in-plane FWHM in units of the in-plane spacing, and the cut-off of the Gaussian in standard deviations.
IN_PLANE_FWHM = 1.2
ALPHA_CUT = 3.0
# Pixels times box voxels per chunk of the operator.
CHUNK = 1 << 23
CACHE_BYTES = 4 << 30  # the slices' sparse matrices kept between products, at most


def psf_covariance_world(slice_direction: Tensor, grid_direction: Tensor, spacing: Tensor, thickness: float) -> Tensor:
    """NiftyMIC's PSF covariance in the volume's axes (``psf.py``), of shape ``(3, 3)``, in mm^2.

    ``Sigma_slice = diag((1.2 r)^2, (1.2 r)^2, t^2) / (8 ln 2)`` with ``r`` the slice's x spacing (for both in-plane
    axes) and ``t`` its thickness, rotated by ``U = D_grid^T D_slice``: ``U Sigma U^T``.
    """
    r = float(spacing[0])
    eight_ln2 = 8 * math.log(2)
    variance = [(IN_PLANE_FWHM * r) ** 2 / eight_ln2] * 2 + [thickness**2 / eight_ln2]
    sigma = torch.diag(torch.tensor(variance, dtype=torch.float64, device=slice_direction.device))
    u = grid_direction.T @ slice_direction
    return u @ sigma @ u.T


def _index_dtype(n: int) -> torch.dtype:
    """The narrowest of int32 and int64 that holds the indices below ``n``."""
    return torch.int32 if n < 2**31 else torch.int64


def _csr(rows: Tensor, columns: Tensor, values: Tensor, shape: tuple[int, int]) -> Tensor:
    """A sparse CSR matrix of entries sorted by row."""
    index = _index_dtype(max(len(values), *shape) + 1)
    counts = torch.bincount(rows.long(), minlength=shape[0])
    crow = torch.cat([torch.zeros(1, dtype=torch.long, device=values.device), torch.cumsum(counts, 0)]).to(index)
    with warnings.catch_warnings():
        # PyTorch 2.15 warns on every creation of a CSR tensor that "Sparse CSR tensor support is in beta state", as
        # in piazzi's own product_matrix (src/piazzi/_sparse.py); drop the filter when a PyTorch release no longer warns
        warnings.filterwarnings("ignore", r"Sparse CSR tensor support is in beta state", UserWarning)
        return torch.sparse_csr_tensor(crow, columns.to(index), values, shape, check_invariants=True)


class SliceOperator:
    """NiftyMIC's acquisition operator ``A`` of the kept slices of some stacks at their current poses, and ``A^T``.

    ``A`` is ``itkOrientedGaussianInterpolateImageFilter`` and ``A^T``
    ``itkAdjointOrientedGaussianInterpolateImageFilter``, slice after slice. A pixel's continuous index ``c`` in the
    volume is inside if ``RoundHalfIntegerUp(c) >= 0`` and ``c <= n - 0.5`` along every axis. Its box runs from
    ``max(0, floor(c + 0.5 - cut))`` to ``min(n, ceil(c + 0.5 + cut))`` (exclusive), ``cut = 3 sqrt(Sigma_dd) / s_d``,
    and its weights are ``exp(-((v - c) . (M (v - c))) / 2)`` with ``M = S Sigma^-1 S``, normalised by their sum over
    the box. The products run one slice at a time: each slice's ``A`` is a sparse matrix and its ``A^T`` the
    transpose, sorted stably, and the slices' adjoints are added in order, so both products are deterministic on every
    device. The slices' matrices are kept between products up to ``cache_bytes`` (all of them can need tens of
    gigabytes); the others' weights are computed again for every product, as ITK does. Either way the matrices are
    the same, and so are the results.

    Args:
        stacks (list of Stack): the stacks; their kept slices, in order, are the rows.
        grid (Image): the volume's grid.

    Keyword Args:
        cache_bytes (int, optional): the memory for the slices' matrices kept between products.
            Default: ``CACHE_BYTES`` (4 GiB)
    """

    def __init__(self, stacks: Sequence[Stack], grid: Image, *, cache_bytes: int = CACHE_BYTES) -> None:
        self._cache: dict[int, tuple[Tensor, Tensor]] = {}
        self._cache_left = cache_bytes
        self.grid = grid
        self.shape = grid.data.shape
        device = grid.data.device
        geometry = ItkGeometry.of(grid)
        nx, ny, nz = grid.size
        self.n_voxels = nx * ny * nz
        size = torch.tensor([nx, ny, nz], dtype=torch.float64, device=device)
        spacing = grid.spacing.to(torch.float64)
        self._slices: list[tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]] = []
        inside_list = []
        self.sizes, self.shapes = [], []
        for stack in stacks:
            _, sy, sx = stack.image.data.shape
            planes = stack.kept.tolist()
            self.sizes.append(len(planes) * sy * sx)
            self.shapes.append((len(planes), sy, sx))
            index = torch.stack(
                torch.meshgrid(
                    torch.arange(sx, dtype=torch.float64, device=device),
                    torch.arange(sy, dtype=torch.float64, device=device),
                    torch.zeros(1, dtype=torch.float64, device=device),
                    indexing="xy",
                ),
                -1,
            ).reshape(-1, 3)  # (x, y, 0), x fastest
            for k in planes:
                c = geometry.point_to_continuous_index(ItkGeometry.of(stack.slice_image(k)).index_to_point(index))
                inside = ((round_half_integer_up(c) >= 0) & (c <= size - 0.5)).all(-1)
                cov = psf_covariance_world(
                    stack.slice_direction[k], grid.direction, stack.image.spacing, stack.thickness
                )
                cut = cov.diagonal().sqrt() * ALPHA_CUT / spacing
                m = spacing[:, None] * torch.linalg.inv(cov) * spacing[None, :]
                begin = torch.floor((c + 0.5) - cut).clamp(min=0).long()
                end = torch.minimum(torch.ceil((c + 0.5) + cut).long(), size.long())
                extent = (end - begin).clamp(min=0)
                ex, ey, ez = (int(v) for v in extent[inside].amax(0).tolist()) if bool(inside.any()) else (0, 0, 0)
                oz, oy, ox = torch.meshgrid(
                    torch.arange(ez, device=device),
                    torch.arange(ey, device=device),
                    torch.arange(ex, device=device),
                    indexing="ij",
                )
                offsets = torch.stack([ox, oy, oz], -1).reshape(-1, 3)
                self._slices.append((c, inside, begin, end, m, offsets))
                inside_list.append(inside)
        self.inside = torch.cat(inside_list) if inside_list else torch.zeros(0, dtype=torch.bool, device=device)
        self.n_pixels = len(self.inside)

    def _matrices(self, i: int) -> tuple[Tensor, Tensor]:
        """Slice ``i``'s ``A`` and ``A^T``, from the cache or computed (and cached if they fit)."""
        if i in self._cache:
            return self._cache[i]
        n = len(self._slices[i][0])
        pixel, voxel, weight = self._weights(i)
        matrix = _csr(pixel, voxel, weight, (n, self.n_voxels))
        order = torch.argsort(voxel, stable=True)
        transpose = _csr(voxel[order], pixel[order], weight[order], (self.n_voxels, n))
        size = sum(
            t.numel() * t.element_size()
            for m in (matrix, transpose)
            for t in (m.crow_indices(), m.col_indices(), m.values())
        )
        if size <= self._cache_left:
            self._cache[i] = (matrix, transpose)
            self._cache_left -= size
        return matrix, transpose

    def _weights(self, i: int) -> tuple[Tensor, Tensor, Tensor]:
        """Slice ``i``'s pixels, voxels and normalised weights, sorted by pixel."""
        c, inside, begin, end, m, offsets = self._slices[i]
        nx, ny, _ = self.grid.size
        n = len(c)
        step = max(1, CHUNK // max(1, len(offsets)))
        pixels, voxels, weights = [], [], []
        for start in range(0, n, step):
            rows = slice(start, min(n, start + step))
            v = begin[rows, None, :] + offsets  # (P, K, 3)
            valid = (v < end[rows, None, :]).all(-1) & inside[rows, None]
            p, q = valid.nonzero(as_tuple=True)  # sorted by pixel
            vox = v[p, q]
            d = vox.to(torch.float64) - c[rows][p]
            weights.append(torch.exp(-0.5 * (d * matvec(m, d)).sum(-1)))
            pixels.append((start + p).to(_index_dtype(n)))
            voxels.append(((vox[:, 2] * ny + vox[:, 1]) * nx + vox[:, 0]).to(_index_dtype(self.n_voxels)))
        pixel, voxel, weight = torch.cat(pixels), torch.cat(voxels), torch.cat(weights)
        norm = _csr(pixel, voxel, weight, (n, self.n_voxels)) @ torch.ones(
            self.n_voxels, dtype=torch.float64, device=weight.device
        )
        return pixel, voxel, weight / norm[pixel.long()]

    def forward_flat(self, volume: Tensor) -> Tensor:
        """``A x`` of all kept slices, flattened in stack, slice and raster order, of shape ``(pixels,)``."""
        x = volume.reshape(-1).to(torch.float64)
        out = []
        for i in range(len(self._slices)):
            out.append(self._matrices(i)[0] @ x)
        return torch.cat(out) if out else torch.zeros(0, dtype=torch.float64, device=x.device)

    def adjoint_flat(self, residual: Tensor) -> Tensor:
        """``A^T r`` for ``r`` flattened as :meth:`forward_flat`'s output, of the volume's shape."""
        total = torch.zeros(self.n_voxels, dtype=torch.float64, device=residual.device)
        first = 0
        for i in range(len(self._slices)):
            n = len(self._slices[i][0])
            total = total + self._matrices(i)[1] @ residual[first : first + n].to(torch.float64)
            first += n
        return total.reshape(self.shape)

    def forward(self, volume: Tensor) -> list[Tensor]:
        """``A x``: the simulated kept slices of each stack, each of shape ``(n, ny, nx)``."""
        flat = self.forward_flat(volume)
        return [part.reshape(shape) for part, shape in zip(flat.split(self.sizes), self.shapes, strict=True)]

    def adjoint(self, residuals: Sequence[Tensor]) -> Tensor:
        """``A^T r`` for per-stack residuals shaped as :meth:`forward`'s output."""
        return self.adjoint_flat(torch.cat([r.reshape(-1) for r in residuals]))


def gradient(x: Tensor, spacing: Tensor) -> Tensor:
    """NSoL's TK1 operator, forward differences along x, y and z, of shape ``(3, nz, ny, nx)``.

    ``(D x)_i = (x_{i+1} - x_i) / h`` with ``x_N = 0`` and ``h`` the spacing along the axis.
    """
    out = []
    for axis, h in ((2, float(spacing[0])), (1, float(spacing[1])), (0, float(spacing[2]))):
        nxt = torch.cat([x.narrow(axis, 1, x.shape[axis] - 1), torch.zeros_like(x.narrow(axis, 0, 1))], axis)
        out.append((nxt - x) / h)
    return torch.stack(out)


def gradient_adjoint(y: Tensor, spacing: Tensor) -> Tensor:
    """The transpose of :func:`gradient`: ``(D^T y)_i = (y_{i-1} - y_i) / h`` with ``y_{-1} = 0``, summed over axes."""
    out = torch.zeros_like(y[0])
    for component, (axis, h) in zip(
        y, ((2, float(spacing[0])), (1, float(spacing[1])), (0, float(spacing[2]))), strict=True
    ):
        n = component.shape[axis]
        prev = torch.cat([torch.zeros_like(component.narrow(axis, 0, 1)), component.narrow(axis, 0, n - 1)], axis)
        out = out + (prev - component) / h
    return out


def observed_slices(stacks: Sequence[Stack]) -> list[Tensor]:
    """The kept slices of each stack, of shape ``(n, ny, nx)`` per stack."""
    return [stack.image.data[stack.kept].to(torch.float64) for stack in stacks]


def tikhonov(
    stacks: Sequence[Stack],
    grid: Image,
    alpha: float,
    iterations: int,
    x_scale: float = 1.0,
    *,
    solver: str = "scipy",
) -> Tensor:
    """NiftyMIC's TK1 reconstruction: ``iterations`` of LSMR from zero, then clipped at zero.

    It minimises ``||A x - y / x_scale||^2 + alpha ||D x||^2`` over the kept slices, with LSMR (``atol = btol = 0``,
    no damping) on the stacked operator ``[A; sqrt(alpha) D]`` and right-hand side ``[y / x_scale; 0]``, and returns
    ``x_scale`` times its result clipped at zero. No mask is used (``use_masks_srr=0``). With ``solver="scipy"`` the
    solve is :func:`scipy.sparse.linalg.lsmr` on the CPU, as NSoL's ``TikhonovLinearSolver`` runs it (the vectors go
    to the CPU and back at each product); with ``solver="piazzi"`` it is :func:`piazzi.lsmr_solver` on the operator's
    device.

    Args:
        stacks (list of Stack): the stacks, with their kept slices at their current poses.
        grid (Image): the reconstruction grid.
        alpha (float): the regularisation weight.
        iterations (int): LSMR's iterations.
        x_scale (float, optional): NiftyMIC's ``x_scale``, the maximum of the volume when the solver was made.
            Default: ``1.0``

    Keyword Args:
        solver (str, optional): ``"scipy"`` or ``"piazzi"``. Default: ``"scipy"``

    Returns:
        Tensor: the volume, of shape ``grid.data.shape``, float64.
    """
    operator = SliceOperator(stacks, grid)
    y = torch.cat([o.reshape(-1) for o in observed_slices(stacks)]) / x_scale
    shape = grid.data.shape
    n = math.prod(shape)
    root = math.sqrt(alpha)
    spacing = grid.spacing
    m = y.numel()
    device = y.device

    def forward(x: Tensor) -> Tensor:
        volume = x.reshape(shape)
        return torch.cat([operator.forward_flat(volume), root * gradient(volume, spacing).reshape(-1)])

    def transpose(u: Tensor) -> Tensor:
        upper, lower = u[:m], u[m:]
        return (operator.adjoint_flat(upper) + root * gradient_adjoint(lower.reshape(3, *shape), spacing)).reshape(-1)

    b = torch.cat([y, torch.zeros(3 * n, dtype=torch.float64, device=device)])
    if solver == "scipy":
        import numpy as np
        from scipy.sparse.linalg import LinearOperator, lsmr

        def on_device(f: Callable[[Tensor], Tensor], v: np.ndarray) -> np.ndarray:
            return f(torch.from_numpy(v.reshape(-1)).to(device)).cpu().numpy()

        class Operator(LinearOperator):
            def _matvec(self, x: np.ndarray) -> np.ndarray:
                return on_device(forward, x)

            def _rmatvec(self, x: np.ndarray) -> np.ndarray:
                return on_device(transpose, x)

        a = Operator(np.dtype(np.float64), (b.numel(), n))
        x = torch.from_numpy(lsmr(a, b.cpu().numpy(), atol=0.0, btol=0.0, maxiter=iterations)[0]).to(device)
    elif solver == "piazzi":
        import piazzi

        r = -b  # the residuals at x = 0
        model = piazzi.LocalQuadraticModel.from_jacobian(
            0.5 * r.square().sum(), r, (forward, transpose, (b.numel(), n))
        )
        lsmr = piazzi.lsmr_solver(atol=0.0, btol=0.0, conlim=0.0, max_iter=iterations)
        x = lsmr(model, torch.zeros(n, dtype=torch.float64, device=device))
    else:
        raise ValueError(f"solver must be 'scipy' or 'piazzi', not {solver!r}")
    return x.clamp(min=0).reshape(shape) * x_scale


def ncc(x: Tensor, reference: Tensor) -> float:
    """NSoL's ``normalized_cross_correlation``: ``sum((x - mean x)(r - mean r)) / (n std(x) std(r))``, ``ddof=1``.

    That is ``(n - 1) / n`` times Pearson's r; NaN for a constant image, as NumPy's ``0 / 0``.
    """
    n = x.numel()
    xc, rc = x - x.mean(), reference - reference.mean()
    numerator = float((xc * rc).sum())
    denominator = float(n * xc.square().sum().sqrt() * rc.square().sum().sqrt()) / (n - 1) if n > 1 else math.nan
    if denominator == 0 or math.isnan(denominator):
        return math.nan if numerator == 0 or math.isnan(numerator) else math.copysign(math.inf, numerator)
    return numerator / denominator


def slice_ncc(stacks: Sequence[Stack], volume: Image, volume_mask: Tensor) -> list[Tensor]:
    """NiftyMIC's slice similarity for outlier rejection: NCC of each kept slice with its simulation.

    The simulation is ``A_k x`` (:class:`SliceOperator`); the pixels are those where the volume's mask, resampled onto
    the slice by nearest neighbour (:func:`~piazzi.benchmark._niftymic._image.resample`), is set (slice masks are not
    used), and the similarity is :func:`ncc`, NaN for no pixel or a constant image. NiftyMIC then replaces NaN by 0
    (``np.nan_to_num``).

    Returns:
        list of Tensor: per stack, the NCC of each kept slice, of shape ``(n,)``.
    """
    operator = SliceOperator(stacks, volume)
    simulated = operator.forward(volume.data)
    out = []
    for stack, sim in zip(stacks, simulated, strict=True):
        values = []
        for row, k in enumerate(stack.kept.tolist()):
            mask = resample(volume.with_data(volume_mask), stack.slice_image(k), "nearest")[0] > 0
            x = stack.image.data[k].to(torch.float64)[mask]
            values.append(ncc(x, sim[row][mask]) if x.numel() > 0 else math.nan)
        out.append(torch.tensor(values, dtype=torch.float64, device=volume.data.device))
    return out


def reject_outliers(stacks: list[Stack], ncc: Sequence[Tensor], threshold: float) -> list[Stack]:
    """Delete the kept slices whose NCC is strictly below ``threshold``, for good; drop stacks left empty."""
    for stack, values in zip(stacks, ncc, strict=True):
        planes = stack.kept
        stack.deleted[planes[torch.nan_to_num(values) < threshold]] = True  # NumPy's nan_to_num: NaN is 0
    return [stack for stack in stacks if len(stack.kept) > 0]
