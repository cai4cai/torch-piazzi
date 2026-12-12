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
from collections.abc import Callable, Sequence

import torch
from torch import Tensor

from . import _libm, _numpy_blas
from ._image import Image, resample
from ._itk_geometry import ItkGeometry, _vnl_multiply, matvec, round_half_integer_up, vnl_matrix_inverse
from ._stacks import Stack

# PSF: in-plane FWHM in units of the in-plane spacing, and the cut-off of the Gaussian in standard deviations.
IN_PLANE_FWHM = 1.2
ALPHA_CUT = 3.0
# Pixels times box voxels per chunk of the operator.
CHUNK = 1 << 23


def psf_covariance_world(slice_direction: Tensor, grid_direction: Tensor, spacing: Tensor, thickness: float) -> Tensor:
    """NiftyMIC's PSF covariance in the volume's axes (``psf.py``), of shape ``(3, 3)``, in mm^2, as NumPy computes it.

    ``Sigma_slice = diag((1.2 r)^2, (1.2 r)^2, t^2) / (8 ln 2)`` with ``r`` the slice's x spacing (for both in-plane
    axes) and ``t`` its thickness, rotated by ``U = D_grid^T D_slice``: ``U.dot(Sigma).dot(U^T)``, with OpenBLAS's
    products (:func:`_numpy_blas.matmul`).
    """
    r = float(spacing[0])
    eight_ln2 = 8 * math.log(2)
    variance = [(IN_PLANE_FWHM * r) * (IN_PLANE_FWHM * r) / eight_ln2] * 2 + [thickness * thickness / eight_ln2]
    sigma = torch.diag(torch.tensor(variance, dtype=torch.float64))
    u = _numpy_blas.matmul(grid_direction.T.cpu(), slice_direction.cpu())
    return _numpy_blas.matmul(_numpy_blas.matmul(u, sigma), u.T)


class _SequentialSums:
    """Sums of values grouped in segments, each adding its values one after the other, from 0.

    Segment ``k`` adds, in this order, the values at positions ``starts[k]``, ``starts[k] + 1``, ... of ``order``
    (or of the values themselves without ``order``), ``counts[k]`` of them, with ``starts`` the cumulative counts. Step
    ``r`` adds the ``r``-th value of every segment that has one, so a sum of ``N`` values over ``S`` segments keeps
    only ``O(S)`` numbers besides ``order``, and gathers its values one step at a time.

    Args:
        counts (Tensor): the number of values of each segment, of shape ``(S,)``.
        order (Tensor, optional): the positions of the values, segment after segment, of shape ``(N,)``.
            Default: ``None``, the values in order
    """

    def __init__(self, counts: Tensor, order: Tensor | None = None) -> None:
        self.count = len(counts)
        counts = counts.long()
        starts = torch.cumsum(counts, 0) - counts
        self.segments = torch.argsort(counts, descending=True, stable=True)
        self.starts = starts[self.segments]
        longest = int(counts.max()) if self.count else 0
        histogram = torch.bincount(counts, minlength=longest + 1)
        self.alive = (self.count - torch.cumsum(histogram, 0))[:longest].tolist()  # segments with more than r values
        self.order = order

    def __call__(self, values: Tensor | Callable[[Tensor], Tensor], dtype: torch.dtype = torch.float64) -> Tensor:
        """The sums, of shape ``(S,)``, of ``values`` (a tensor, or a function of the positions it is read at)."""
        total = torch.zeros(self.count, dtype=dtype, device=self.starts.device)
        for r, n in enumerate(self.alive):
            s = self.segments[:n]
            p = self.starts[:n] + r
            if self.order is not None:
                p = self.order[p].long()
            v = values(p) if callable(values) else values[p]
            total[s] = total[s] + v  # one value per segment: an exact sequential step
        return total


def _index_dtype(n: int) -> torch.dtype:
    """The narrowest of int32 and int64 that holds the indices below ``n``."""
    return torch.int32 if n < 2**31 else torch.int64


class SliceOperator:
    """NiftyMIC's acquisition operator ``A`` of the kept slices of some stacks at their current poses, and ``A^T``.

    ``A`` is ``itkOrientedGaussianInterpolateImageFilter`` and ``A^T``
    ``itkAdjointOrientedGaussianInterpolateImageFilter``, slice after slice, to the last bit. A pixel's continuous
    index ``c`` in the volume is ITK's (index to world for the slice, world to index for the volume); it is inside
    if ``RoundHalfIntegerUp(c) >= 0`` and ``c <= n - 0.5`` along every axis. Its box runs from ``max(0, floor(c +
    0.5 - cut))`` to ``min(n, ceil(c + 0.5 + cut))`` (exclusive), ``cut = 3 sqrt(Sigma_dd) / s_d``, and its weights
    are ``exp(-((v - c) . (M (v - c))) / 2)`` with ``M = (S Sigma^-1) S``, ``Sigma^-1`` vnl's SVD inverse, the
    products in ITK's order and ``exp`` glibc 2.28's (:func:`_libm.exp`). The forward sums ``x_v w`` and ``w`` over
    the box in raster order, from 0, and divides; a pixel outside is 0. The adjoint visits the pixels of each of
    ITK's threads (bands of rows, :func:`_itk_registration.thread_bands`) in raster order and adds ``(r w) / sum w``
    to each voxel of the box in its thread's image; the threads' images are added in order, then the slices' in
    order, as NiftyMIC does with NumPy. The weights depend only on the poses: they are computed once, and every
    application of ``A`` or ``A^T`` replays the sums.

    Args:
        stacks (list of Stack): the stacks; their kept slices, in order, are the rows.
        grid (Image): the volume's grid.
        threads (int, optional): ITK's number of threads, which sets the order of the adjoint's sums. Default:
            :func:`_itk_registration.itk_default_threads`
        exact (bool, optional): glibc 2.28's ``exp`` for the weights, whose tables are downloaded once; ``False``
            uses :func:`torch.exp`, which differs from it in the last bit of some weights. Default: ``True``
    """

    def __init__(self, stacks: Sequence[Stack], grid: Image, threads: int | None = None, exact: bool = True) -> None:
        from ._itk_registration import itk_default_threads

        self.grid = grid
        self.shape = grid.data.shape
        self.threads = itk_default_threads() if threads is None else threads
        device = grid.data.device
        geometry = ItkGeometry.of(grid)
        nx, ny, nz = grid.size
        size = torch.tensor([nx, ny, nz], dtype=torch.float64, device=device)
        spacing = grid.spacing.to(torch.float64).cpu().tolist()
        s_matrix = [[spacing[i] if i == j else 0.0 for j in range(3)] for i in range(3)]
        pixel_list, voxel_list, weight_list, inside_list = [], [], [], []
        bands = []  # per slice: its first pixel, its width and the rows of each of ITK's threads
        self.sizes, self.shapes = [], []
        n_pixels = 0
        n_slices = 0
        entries = 0
        for stack in stacks:
            _, sy, sx = stack.image.data.shape
            planes = stack.kept.tolist()
            self.sizes.append(len(planes) * sy * sx)
            self.shapes.append((len(planes), sy, sx))
            j, i = torch.meshgrid(
                torch.arange(sy, dtype=torch.float64, device=device),
                torch.arange(sx, dtype=torch.float64, device=device),
                indexing="ij",
            )
            index = torch.stack([i, j, torch.zeros_like(i)], -1).reshape(-1, 3)
            per = math.ceil(sy / self.threads)
            for k in planes:
                first_entry = entries
                c = geometry.point_to_continuous_index(ItkGeometry.of(stack.slice_image(k)).index_to_point(index))
                inside = ((round_half_integer_up(c) >= 0) & (c <= size - 0.5)).all(-1)
                cov = psf_covariance_world(
                    stack.slice_direction[k], grid.direction, stack.image.spacing, stack.thickness
                )
                cov_list = cov.tolist()
                cut = torch.tensor(
                    [math.sqrt(cov_list[d][d]) * ALPHA_CUT / spacing[d] for d in range(3)],
                    dtype=torch.float64,
                    device=device,
                )
                metric = _vnl_multiply(_vnl_multiply(s_matrix, vnl_matrix_inverse(cov_list)), s_matrix)
                m = torch.tensor(metric, dtype=torch.float64, device=device)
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
                offsets = torch.stack([ox, oy, oz], -1).reshape(-1, 3)  # raster order: x fastest
                step = max(1, CHUNK // max(1, len(offsets)))
                for start in range(0, sy * sx, step):
                    rows = slice(start, min(sy * sx, start + step))
                    v = begin[rows, None, :] + offsets  # (P, K, 3)
                    valid = (v < end[rows, None, :]).all(-1) & inside[rows, None]
                    p, q = valid.nonzero(as_tuple=True)  # row-major: pixel, then raster order in its box
                    vox = v[p, q]
                    d = vox.to(torch.float64) - c[rows][p]
                    t = matvec(m, d)
                    quad = ((0.0 + d[:, 0] * t[:, 0]) + d[:, 1] * t[:, 1]) + d[:, 2] * t[:, 2]
                    weight_list.append(_libm.exp(quad * -0.5) if exact else torch.exp(quad * -0.5))
                    pixel_list.append((n_pixels + start + p).to(_index_dtype(n_pixels + sy * sx)))
                    voxel_list.append(((vox[:, 2] * ny + vox[:, 1]) * nx + vox[:, 0]).to(_index_dtype(nx * ny * nz)))
                    entries += len(p)
                inside_list.append(inside)
                bands.append((n_pixels, sx, per, first_entry, entries - first_entry))
                n_pixels += sy * sx
                n_slices += 1
        index = _index_dtype(n_pixels)
        self.pixel = torch.cat(pixel_list).to(index) if pixel_list else torch.zeros(0, dtype=index, device=device)
        voxel = _index_dtype(nx * ny * nz)
        self.voxel = torch.cat(voxel_list).to(voxel) if voxel_list else torch.zeros(0, dtype=voxel, device=device)
        self.weight = torch.cat(weight_list) if weight_list else torch.zeros(0, dtype=torch.float64, device=device)
        del pixel_list, voxel_list, weight_list
        self.inside = torch.cat(inside_list) if inside_list else torch.zeros(0, dtype=torch.bool, device=device)
        self.n_pixels = n_pixels
        # the forward: per pixel over its box, the values in raster order (the pairs are made in that order)
        self._by_pixel = _SequentialSums(torch.bincount(self.pixel, minlength=n_pixels))
        self.norm = self._by_pixel(self.weight)
        # the adjoint: per slice, thread and voxel over the pixels; per slice and voxel over the threads; per voxel
        # over the slices. The pairs of a slice are sorted by (thread, voxel), stably, so that the pixels of each
        # stay in order, one slice at a time.
        n_voxels = nx * ny * nz
        order, counts, slice1, thread1, voxel1 = [], [], [], [], []
        for number, (first_pixel, sx, per, start, count) in enumerate(bands):
            pairs = slice(start, start + count)
            thread = ((self.pixel[pairs].long() - first_pixel) // sx) // per
            key = thread * n_voxels + self.voxel[pairs].long()
            sorted_key, local = torch.sort(key, stable=True)
            order.append((local + start).to(_index_dtype(entries)))
            unique, count1 = torch.unique_consecutive(sorted_key, return_counts=True)
            counts.append(count1)
            slice1.append(torch.full_like(unique, number))
            thread1.append(unique // n_voxels)
            voxel1.append(unique % n_voxels)
        empty = torch.zeros(0, dtype=torch.long, device=device)
        self._order = torch.cat(order) if order else empty
        self._by_thread = _SequentialSums(torch.cat(counts) if counts else empty, self._order)
        slice1, thread1, voxel1 = (torch.cat(t) if t else empty for t in (slice1, thread1, voxel1))
        key2 = (slice1 * n_voxels + voxel1) * self.threads + thread1
        order2 = torch.argsort(key2)
        unique2, counts2 = torch.unique_consecutive(key2[order2] // self.threads, return_counts=True)
        self._by_slice = _SequentialSums(counts2, order2)
        slice2, voxel2 = unique2 // n_voxels, unique2 % n_voxels
        key3 = voxel2 * max(1, n_slices) + slice2
        order3 = torch.argsort(key3)
        unique3, counts3 = torch.unique_consecutive(key3[order3] // max(1, n_slices), return_counts=True)
        self._by_voxel = _SequentialSums(counts3, order3)
        self._voxel3 = unique3

    def forward_flat(self, volume: Tensor) -> Tensor:
        """``A x`` of all kept slices, flattened in stack, slice and raster order, of shape ``(pixels,)``."""
        flat = volume.reshape(-1)
        sums = self._by_pixel(lambda p: flat[self.voxel[p].long()] * self.weight[p])
        return torch.where(self.inside, sums / self.norm, torch.zeros_like(sums))

    def adjoint_flat(self, residual: Tensor) -> Tensor:
        """``A^T r`` for ``r`` flattened as :meth:`forward_flat`'s output, of the volume's shape."""

        def contribution(p: Tensor) -> Tensor:
            pixel = self.pixel[p].long()
            return (residual[pixel] * self.weight[p]) / self.norm[pixel]

        per_thread = self._by_thread(contribution)
        per_slice = self._by_slice(per_thread)
        total = self._by_voxel(per_slice)
        out = torch.zeros(math.prod(self.shape), dtype=torch.float64, device=residual.device)
        out[self._voxel3] = total
        return out.reshape(self.shape)

    def forward(self, volume: Tensor) -> list[Tensor]:
        """``A x``: the simulated kept slices of each stack, each of shape ``(n, ny, nx)``."""
        flat = self.forward_flat(volume)
        return [part.reshape(shape) for part, shape in zip(flat.split(self.sizes), self.shapes, strict=True)]

    def adjoint(self, residuals: Sequence[Tensor]) -> Tensor:
        """``A^T r`` for per-stack residuals shaped as :meth:`forward`'s output."""
        return self.adjoint_flat(torch.cat([r.reshape(-1) for r in residuals]))


def _correlate_line(first: Tensor, second: Tensor, w_first: float, w_second: float) -> Tensor:
    """``ndimage``'s ``tmp = 0; tmp += x_a w_a; tmp += x_b w_b`` (``NI_Correlate``), an outside ``x`` being 0."""
    return ((0.0 + first * w_first) + second * w_second) if first.numel() else first


def gradient(x: Tensor, spacing: Tensor) -> Tensor:
    """NSoL's TK1 operator as ``scipy.ndimage.convolve`` computes it, of shape ``(3, nz, ny, nx)``.

    Along x, y and z (``(Dx, Dy, Dz)``) with ``h`` the spacing: ``(D x)_i = x_i (-1/h) + x_{i+1} (1/h)`` with
    ``x_N = 0`` (``mode="constant"``), each product rounded and added in this order to 0.
    """
    out = []
    for axis, h in ((2, float(spacing[0])), (1, float(spacing[1])), (0, float(spacing[2]))):
        inv = 1.0 / h
        n = x.shape[axis]
        nxt = torch.cat([x.narrow(axis, 1, n - 1), torch.zeros_like(x.narrow(axis, 0, 1))], axis)
        out.append(_correlate_line(x, nxt, -inv, inv))
    return torch.stack(out)


def gradient_adjoint(y: Tensor, spacing: Tensor) -> Tensor:
    """The transpose of :func:`gradient` as NSoL computes it: ``(D^T y)_i = y_{i-1} (1/h) + y_i (-1/h)``.

    ``y_{-1} = 0``, and the three components are added as ``((Dx^T y_x) + Dy^T y_y) + Dz^T y_z``.
    """
    out = None
    for component, (axis, h) in zip(
        y, ((2, float(spacing[0])), (1, float(spacing[1])), (0, float(spacing[2]))), strict=True
    ):
        inv = 1.0 / h
        n = component.shape[axis]
        prev = torch.cat([torch.zeros_like(component.narrow(axis, 0, 1)), component.narrow(axis, 0, n - 1)], axis)
        term = _correlate_line(prev, component, inv, -inv)
        out = term if out is None else out + term
    assert out is not None
    return out


def _norm(x: Tensor, threads: int) -> float:
    """``numpy.linalg.norm`` of a float64 vector: ``sqrt(x.dot(x))`` with OpenBLAS's ``ddot``."""
    return math.sqrt(float(_numpy_blas.ddot(x, x, threads)))


def _sign(a: float) -> float:
    return 1.0 if a > 0 else (-1.0 if a < 0 else 0.0)


def _sym_ortho(a: float, b: float) -> tuple[float, float, float]:
    """SciPy's ``_sym_ortho`` (``lsqr.py``): a stable Givens rotation."""
    if b == 0:
        return _sign(a), 0.0, abs(a)
    if a == 0:
        return 0.0, _sign(b), abs(b)
    if abs(b) > abs(a):
        tau = a / b
        s = _sign(b) / math.sqrt(1 + tau * tau)
        c = s * tau
        return c, s, b / s
    tau = b / a
    c = _sign(a) / math.sqrt(1 + tau * tau)
    s = c * tau
    return c, s, a / c


def scipy_lsmr(
    matvec: Callable[[Tensor], Tensor],
    rmatvec: Callable[[Tensor], Tensor],
    b: Tensor,
    n: int,
    *,
    atol: float = 1e-6,
    btol: float = 1e-6,
    conlim: float = 1e8,
    maxiter: int | None = None,
    blas_threads: int = 64,
) -> tuple[Tensor, int, int]:
    """SciPy 1.3.0's ``scipy.sparse.linalg.lsmr`` without damping or ``x0``, operation by operation.

    The vectors are tensors on any device: every NumPy operation on them rounds once per element, and a norm is
    ``sqrt(x.dot(x))`` with OpenBLAS 0.3.13's ``ddot`` on ``blas_threads`` threads (:func:`_numpy_blas.ddot`); the
    scalars are Python floats, as NumPy's are doubles.

    Returns:
        tuple: ``x``, ``istop`` and ``itn``, as SciPy's first three results.
    """
    m = b.numel()
    if maxiter is None:
        maxiter = min(m, n)
    u = b
    normb = _norm(b, blas_threads)
    x = torch.zeros(n, dtype=torch.float64, device=b.device)
    beta = normb
    if beta > 0:
        u = (1 / beta) * u
        v = rmatvec(u)
        alpha = _norm(v, blas_threads)
    else:
        v = torch.zeros(n, dtype=torch.float64, device=b.device)
        alpha = 0.0
    if alpha > 0:
        v = (1 / alpha) * v
    itn = 0
    zetabar = alpha * beta
    alphabar = alpha
    rho, rhobar, cbar, sbar = 1.0, 1.0, 1.0, 0.0
    h = v.clone()
    hbar = torch.zeros(n, dtype=torch.float64, device=b.device)
    betadd, betad, rhodold, tautildeold, thetatilde, zeta, d = beta, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0
    normA2 = alpha * alpha
    maxrbar, minrbar = 0.0, 1e100
    istop = 0
    ctol = 1 / conlim if conlim > 0 else 0.0
    normar = alpha * beta
    if normar == 0:
        return x, istop, itn
    while itn < maxiter:
        itn = itn + 1
        u = u * -alpha
        u = u + matvec(v)
        beta = _norm(u, blas_threads)
        if beta > 0:
            u = u * (1 / beta)
            v = v * -beta
            v = v + rmatvec(u)
            alpha = _norm(v, blas_threads)
            if alpha > 0:
                v = v * (1 / alpha)
        chat, shat, alphahat = _sym_ortho(alphabar, 0.0)
        rhoold = rho
        c, s, rho = _sym_ortho(alphahat, beta)
        thetanew = s * alpha
        alphabar = c * alpha
        rhobarold = rhobar
        zetaold = zeta
        thetabar = sbar * rho
        rhotemp = cbar * rho
        cbar, sbar, rhobar = _sym_ortho(cbar * rho, thetanew)
        zeta = cbar * zetabar
        zetabar = -sbar * zetabar
        hbar = hbar * -(thetabar * rho / (rhoold * rhobarold))
        hbar = hbar + h
        x = x + (zeta / (rho * rhobar)) * hbar
        h = h * -(thetanew / rho)
        h = h + v
        betaacute = chat * betadd
        betacheck = -shat * betadd
        betahat = c * betaacute
        betadd = -s * betaacute
        thetatildeold = thetatilde
        ctildeold, stildeold, rhotildeold = _sym_ortho(rhodold, thetabar)
        thetatilde = stildeold * rhobar
        rhodold = ctildeold * rhobar
        betad = -stildeold * betad + ctildeold * betahat
        tautildeold = (zetaold - thetatildeold * tautildeold) / rhotildeold
        taud = (zeta - thetatilde * tautildeold) / rhodold
        d = d + betacheck * betacheck
        normr = math.sqrt(d + (betad - taud) * (betad - taud) + betadd * betadd)  # glibc's pow(z, 2) is z * z
        normA2 = normA2 + beta * beta
        normA = math.sqrt(normA2)
        normA2 = normA2 + alpha * alpha
        maxrbar = max(maxrbar, rhobarold)
        if itn > 1:
            minrbar = min(minrbar, rhobarold)
        condA = max(maxrbar, rhotemp) / min(minrbar, rhotemp)
        normar = abs(zetabar)
        normx = _norm(x, blas_threads)
        test1 = normr / normb
        test2 = normar / (normA * normr) if (normA * normr) != 0 else math.inf
        test3 = 1 / condA
        t1 = test1 / (1 + normA * normx / normb)
        rtol = btol + atol * normA * normx / normb
        if itn >= maxiter:
            istop = 7
        if 1 + test3 <= 1:
            istop = 6
        if 1 + test2 <= 1:
            istop = 5
        if 1 + t1 <= 1:
            istop = 4
        if test3 <= ctol:
            istop = 3
        if test2 <= atol:
            istop = 2
        if test1 <= rtol:
            istop = 1
        if istop > 0:
            break
    return x, istop, itn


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
    threads: int | None = None,
    solver: str = "scipy",
    exact: bool = True,
) -> Tensor:
    """NiftyMIC's TK1 reconstruction: ``iterations`` of LSMR from zero, then clipped at zero.

    It minimises ``||A x - y / x_scale||^2 + alpha ||D x||^2`` over the kept slices, with LSMR (``atol = btol = 0``,
    no damping) on the stacked operator ``[A; sqrt(alpha) D]`` and right-hand side ``[y / x_scale; 0]``, as NSoL's
    ``TikhonovLinearSolver`` does with SciPy's ``lsmr``, and returns ``x_scale`` times its result clipped at zero. No
    mask is used (``use_masks_srr=0``). With ``solver="scipy"`` the solve is SciPy 1.3.0's LSMR to the last bit
    (:func:`scipy_lsmr`), so the volume is NiftyMIC's; with ``solver="piazzi"`` it is :func:`piazzi.lsmr_solver` on the
    same operators, the same method in other arithmetic.

    Args:
        stacks (list of Stack): the stacks, with their kept slices at their current poses.
        grid (Image): the reconstruction grid.
        alpha (float): the regularisation weight.
        iterations (int): LSMR's iterations.
        x_scale (float, optional): NiftyMIC's ``x_scale``, the maximum of the volume when the solver was made.
            Default: ``1.0``

    Keyword Args:
        threads (int, optional): ITK's number of threads (the order of the adjoint's sums). Default: ITK's default
        solver (str, optional): ``"scipy"`` or ``"piazzi"``. Default: ``"scipy"``
        exact (bool, optional): glibc's ``exp`` in the operator (:class:`SliceOperator`). Default: ``True``

    Returns:
        Tensor: the volume, of shape ``grid.data.shape``, float64.
    """
    operator = SliceOperator(stacks, grid, threads, exact)
    y = _libm.divide(torch.cat([o.reshape(-1) for o in observed_slices(stacks)]), x_scale)
    shape = grid.data.shape
    n = math.prod(shape)
    root = math.sqrt(alpha)
    spacing = grid.spacing
    m = y.numel()

    def forward(x: Tensor) -> Tensor:
        volume = x.reshape(shape)
        return torch.cat([operator.forward_flat(volume), root * gradient(volume, spacing).reshape(-1)])

    def transpose(u: Tensor) -> Tensor:
        upper, lower = u[:m], u[m:]
        return (operator.adjoint_flat(upper) + root * gradient_adjoint(lower.reshape(3, *shape), spacing)).reshape(-1)

    b = torch.cat([y, torch.zeros(3 * n, dtype=torch.float64, device=y.device)])
    if solver == "scipy":
        x, _, _ = scipy_lsmr(forward, transpose, b, n, atol=0.0, btol=0.0, maxiter=iterations)
    elif solver == "piazzi":
        import piazzi

        r = -b  # the residuals at x = 0
        model = piazzi.LocalQuadraticModel.from_jacobian(
            0.5 * r.square().sum(), r, (forward, transpose, (b.numel(), n))
        )
        lsmr = piazzi.lsmr_solver(atol=0.0, btol=0.0, conlim=0.0, max_iter=iterations)
        x = lsmr(model, torch.zeros(n, dtype=torch.float64, device=y.device))
    else:
        raise ValueError(f"solver must be 'scipy' or 'piazzi', not {solver!r}")
    return x.clamp(min=0).reshape(shape) * x_scale


def ncc(x: Tensor, reference: Tensor) -> float:
    """NSoL's ``normalized_cross_correlation`` with NumPy's arithmetic (pairwise sums, :func:`_numpy_blas.numpy_sum`).

    ``sum((x - mean x)(r - mean r)) / float(n std(x) std(r))`` with ``ddof=1``: ``(n - 1) / n`` times Pearson's r.
    """
    n = x.numel()
    numerator = _numpy_blas.numpy_sum((x - _numpy_blas.numpy_mean(x)) * (reference - _numpy_blas.numpy_mean(reference)))
    denominator = n * _numpy_blas.numpy_std(x, 1) * _numpy_blas.numpy_std(reference, 1)
    if denominator == 0 or math.isnan(denominator):  # NumPy's 0 / 0 is NaN and x / 0 is an infinity
        return math.nan if numerator == 0 or math.isnan(numerator) else math.copysign(math.inf, numerator)
    return numerator / denominator


def slice_ncc(
    stacks: Sequence[Stack], volume: Image, volume_mask: Tensor, threads: int | None = None, exact: bool = True
) -> list[Tensor]:
    """NiftyMIC's slice similarity for outlier rejection: NCC of each kept slice with its simulation.

    The simulation is ``A_k x`` (:class:`SliceOperator`); the pixels are those where the volume's mask, resampled onto
    the slice by nearest neighbour (:func:`~piazzi.benchmark._niftymic._image.resample`), is set (slice masks are not
    used), and the similarity is :func:`ncc`, NaN where NumPy's is (no pixel, a constant image). NiftyMIC then
    replaces NaN by 0 (``np.nan_to_num``).

    Returns:
        list of Tensor: per stack, the NCC of each kept slice, of shape ``(n,)``.
    """
    operator = SliceOperator(stacks, volume, threads, exact)
    simulated = operator.forward(volume.data)
    out = []
    for stack, sim in zip(stacks, simulated, strict=True):
        values = []
        for row, k in enumerate(stack.kept.tolist()):
            mask = resample(volume.with_data(volume_mask), stack.slice_image(k), "nearest", threads=threads)[0] > 0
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
