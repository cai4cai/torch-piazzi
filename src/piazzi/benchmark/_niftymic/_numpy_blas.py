"""numpy's 3 x 3 products as NiftyMIC's Docker image computes them, and the geometry helpers built on them.

numpy 1.x in the image calls OpenBLAS for ``A.dot(B)`` and ``A.dot(x)``; on x86-64 with FMA (the kernels of Haswell
and later, Zen included), each entry is a chain of fused multiply-adds in a fixed order, measured there on 18,000
products and 9,000 matrix-vector entries without an exception: ``C_ij = fma(a_i2, b_2j, fma(a_i1, b_1j, a_i0 b_0j))``
and ``y_i = fma(a_i2, x_2, fma(a_i0, x_0, a_i1 x_1))``. The fused operations are exact here (one rounding each), from
:func:`math.fma` on Python 3.13 and exact rationals before.

``pysitk.simple_itk_helper`` builds every geometry update from these products: an image's affine is
``R.dot(diag(s))`` with its origin as translation (``get_sitk_affine_transform_from_sitk_image``), a motion composes
on its left as ``get_composite_sitk_affine_transform`` writes it, and the image's direction and origin come back as
``A.dot(diag(1 / s))`` and ``c + t - A.dot(c)``.
"""

from __future__ import annotations

import math
from fractions import Fraction

import torch
from torch import Tensor


def _fma_exact(a: float, b: float, c: float) -> float:
    exact = Fraction(a) * Fraction(b) + Fraction(c)
    if exact != 0:
        return float(exact)  # int / int is correctly rounded
    if (
        (a == 0 or b == 0)
        and c == 0
        and math.copysign(1.0, a) * math.copysign(1.0, b) < 0
        and math.copysign(1.0, c) < 0
    ):
        return -0.0  # (-0) + (-0)
    return 0.0


_fma = getattr(math, "fma", _fma_exact)


def matmul(a: Tensor, b: Tensor) -> Tensor:
    """``a.dot(b)`` of matrices ``(..., 3, 3)`` as OpenBLAS's ``dgemm`` computes it, on the device of ``a``."""
    shape = torch.broadcast_shapes(a.shape, b.shape)
    aa = a.expand(shape).reshape(-1, 3, 3).tolist()
    bb = b.expand(shape).reshape(-1, 3, 3).tolist()
    out = [
        [[_fma(x[i][2], y[2][j], _fma(x[i][1], y[1][j], x[i][0] * y[0][j])) for j in range(3)] for i in range(3)]
        for x, y in zip(aa, bb, strict=True)
    ]
    return torch.tensor(out, dtype=torch.float64, device=a.device).reshape(shape)


def matvec(a: Tensor, x: Tensor) -> Tensor:
    """``a.dot(x)`` of matrices ``(..., 3, 3)`` and vectors ``(..., 3)`` as OpenBLAS's ``dgemv`` computes it."""
    shape = torch.broadcast_shapes(a.shape[:-2], x.shape[:-1])
    aa = a.expand(*shape, 3, 3).reshape(-1, 3, 3).tolist()
    xx = x.expand(*shape, 3).reshape(-1, 3).tolist()
    out = [
        [_fma(m[i][2], v[2], _fma(m[i][0], v[0], m[i][1] * v[1])) for i in range(3)]
        for m, v in zip(aa, xx, strict=True)
    ]
    return torch.tensor(out, dtype=torch.float64, device=a.device).reshape(*shape, 3)


def affine_from_image(direction: Tensor, spacing: Tensor) -> Tensor:
    """``get_sitk_affine_matrix_from_sitk_image``: ``R.dot(diag(s))``, of shape ``(..., 3, 3)``."""
    return matmul(direction, torch.diag(spacing))


def direction_from_affine(affine: Tensor, spacing: Tensor) -> Tensor:
    """``get_sitk_image_direction_from_sitk_affine_transform``: ``A.dot(diag(1 / s))``."""
    return matmul(affine, torch.diag(torch.ones_like(spacing) / spacing))  # not reciprocal(): see _libm


def origin_from_affine(affine: Tensor, translation: Tensor, centre: Tensor | None = None) -> Tensor:
    """``get_sitk_image_origin_from_sitk_affine_transform``: ``c + t - A.dot(c)`` (``c = 0`` for an image's)."""
    if centre is None:
        centre = torch.zeros_like(translation)
    return (centre + translation) - matvec(affine, centre)


def compose(
    outer: tuple[Tensor, Tensor, Tensor], inner: tuple[Tensor, Tensor, Tensor]
) -> tuple[Tensor, Tensor, Tensor]:
    """``get_composite_sitk_affine_transform(outer, inner)`` of transforms given as ``(matrix, translation, centre)``.

    ``A = A_o.dot(A_i)``, ``t = A_o.dot(t_i + c_i - c_o) + t_o + c_o - c_i`` (numpy's order, left to right), and the
    centre is the inner one.
    """
    a_o, t_o, c_o = outer
    a_i, t_i, c_i = inner
    a = matmul(a_o, a_i)
    t = ((matvec(a_o, (t_i + c_i) - c_o) + t_o) + c_o) - c_i
    return a, t, c_i.expand(t.shape).clone()


def _two_sum(a: Tensor, b: Tensor) -> tuple[Tensor, Tensor]:
    """Knuth's TwoSum: ``s = a + b`` rounded and its error, ``a + b = s + e`` exactly."""
    s = a + b
    bb = s - a
    e = (a - (s - bb)) + (b - bb)
    return s, e


def _split(a: Tensor) -> tuple[Tensor, Tensor]:
    """Veltkamp's split of doubles into two halves of 26 bits: ``a = hi + lo`` exactly."""
    c = a * 134217729.0  # 2^27 + 1
    hi = c - (c - a)
    return hi, a - hi


def _two_product(a: Tensor, b: Tensor) -> tuple[Tensor, Tensor]:
    """Dekker's product: ``p = a b`` rounded and its error, ``a b = p + e`` exactly (no overflow or underflow)."""
    p = a * b
    ah, al = _split(a)
    bh, bl = _split(b)
    e = ((ah * bh - p) + ah * bl + al * bh) + al * bl
    return p, e


def _add_round_to_odd(a: Tensor, b: Tensor) -> Tensor:
    """``a + b`` rounded to odd: exact if it is a double, else the neighbour with an odd last bit."""
    s, e = _two_sum(a, b)
    even = (s.view(torch.int64) & 1) == 0
    toward = torch.where(e > 0, torch.full_like(s, math.inf), torch.full_like(s, -math.inf))
    return torch.where((e != 0) & even, torch.nextafter(s, toward), s)


def fma(a: Tensor, b: Tensor, c: Tensor) -> Tensor:
    """``a b + c`` rounded once, on any device (Boldo and Melquiond's emulation with rounding to odd).

    ``RN(t_h + RO(t_l + u_l))`` with ``(u_h, u_l)`` the exact product and ``(t_h, t_l) = TwoSum(c, u_h)``; correct
    for doubles away from overflow and underflow (Boldo and Melquiond, IEEE Trans. Computers 57(4), 2008).
    """
    uh, ul = _two_product(a, b)
    th, tl = _two_sum(c, uh)
    exact_product = ul == 0
    out = th + _add_round_to_odd(tl, ul)
    # a zero result keeps IEEE's sign: (-0) + (-0) = -0, any other exact zero is +0
    return torch.where(exact_product & (out == 0), a * b + c, out)


def ddot(x: Tensor, y: Tensor, threads: int = 64) -> Tensor:
    """``x.dot(y)`` of float64 vectors ``(n,)`` as OpenBLAS 0.3.13 (DYNAMIC_ARCH, Zen or Haswell kernel) computes it.

    Above 10,000 elements the vector is cut into ``threads`` parts (``blas_level1_thread_with_return_value``: each the
    remainder divided by the threads left, rounded up), whose dots are added in order from 0. Each part runs
    ``ddot_kernel_8`` over its first multiple of 16 elements: 16 accumulators (4 AVX2 registers of 4 lanes) of fused
    multiply-adds, reduced as ``(r0 + r1) + (r2 + r3)`` with each register's halves added first and then its two
    lanes; the rest is added one by one with fused multiply-adds. ``threads`` is ``blas_cpu_number``: the number of
    CPUs of the machine, at most 64 in numpy 1.19's OpenBLAS.

    Returns:
        Tensor: a scalar on the device of ``x``.
    """
    n = x.numel()
    x = x.reshape(-1).to(torch.float64)
    y = y.reshape(-1).to(torch.float64)
    if n <= 10000:
        threads = 1
    widths, left, used = [], n, 0
    while left > 0:
        width = -(-left // (threads - used))
        left -= width
        width += min(left, 0)
        widths.append(width)
        used += 1
    starts = [sum(widths[:i]) for i in range(len(widths))]
    parts = len(widths)
    blocks = max(w // 16 for w in widths)
    acc = torch.zeros(parts, 16, dtype=torch.float64, device=x.device)
    if blocks:
        index = torch.tensor(starts, device=x.device)[:, None, None] + torch.arange(
            blocks * 16, device=x.device
        ).reshape(1, blocks, 16)
        live = (
            torch.arange(blocks, device=x.device)[None, :]
            < torch.tensor([w // 16 for w in widths], device=x.device)[:, None]
        )
        index = index.clamp(max=n - 1)
        xb, yb = x[index], y[index]
        for b in range(blocks):
            acc = torch.where(live[:, b, None], fma(xb[:, b], yb[:, b], acc), acc)
    r = acc.reshape(parts, 4, 4)  # registers ymm4..ymm7, lanes 0..3
    halves = torch.stack([r[..., 0] + r[..., 2], r[..., 1] + r[..., 3]], -1)  # (parts, 4, 2)
    x4 = halves[:, 0] + halves[:, 1]
    x6 = halves[:, 2] + halves[:, 3]
    x4 = x4 + x6
    dot = torch.where(
        torch.tensor([w >= 16 for w in widths], device=x.device), x4[:, 0] + x4[:, 1], torch.zeros_like(x4[:, 0])
    )
    tails = [w % 16 for w in widths]
    for i in range(max(tails)):
        pos = torch.tensor([s + (w - w % 16) + min(i, max(w % 16 - 1, 0)) for s, w in zip(starts, widths, strict=True)])
        pos = pos.clamp(max=n - 1).to(x.device)  # a part without a tail points past its end: masked below
        has = torch.tensor([i < t for t in tails], device=x.device)
        dot = torch.where(has, fma(y[pos], x[pos], dot), dot)
    total = torch.zeros((), dtype=torch.float64, device=x.device)
    for i in range(parts):
        total = total + dot[i]
    return total


def _pairwise(a: list[float], lo: int, n: int) -> float:
    """NumPy 1.19's ``pairwise_sum`` of ``a[lo:lo + n]`` (``loops.c.src``)."""
    if n < 8:
        total = 0.0
        for i in range(lo, lo + n):
            total += a[i]
        return total
    if n <= 128:
        r = a[lo : lo + 8]
        i = 8
        while i < n - (n % 8):
            for j in range(8):
                r[j] += a[lo + i + j]
            i += 8
        total = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]))
        for k in range(i, n):
            total += a[lo + k]
        return total
    n2 = n // 2
    n2 -= n2 % 8
    return _pairwise(a, lo, n2) + _pairwise(a, lo + n2, n - n2)


def numpy_sum(x: Tensor) -> float:
    """``np.sum`` of a float64 vector as NumPy 1.19 computes it.

    The reduction runs through the iterator's buffer of 8,192 elements: from 0, it adds the pairwise sum of each
    block in turn. The recorded sums, means, standard deviations and correlations of NumPy in NiftyMIC's image,
    from 1 to 100,003 elements, agree with this to the bit.
    """
    values = x.to(torch.float64).reshape(-1).tolist()
    total = 0.0
    for start in range(0, len(values), 8192):
        total += _pairwise(values, start, min(8192, len(values) - start))
    return total


def numpy_mean(x: Tensor) -> float:
    """``x.mean()``: the sum divided by the count."""
    return numpy_sum(x) / x.numel()


def numpy_std(x: Tensor, ddof: int = 0) -> float:
    """``x.std(ddof=ddof)``: ``sqrt(sum((x - mean)^2) / (n - ddof))``, each step rounded as NumPy does."""
    deviation = x.to(torch.float64) - numpy_mean(x)
    squares = numpy_sum(deviation * deviation)
    count = max(x.numel() - ddof, 0)
    if count == 0:  # NumPy divides by zero: inf, or NaN for 0 / 0
        return math.nan if squares == 0 or math.isnan(squares) else math.inf
    return math.sqrt(squares / count)
