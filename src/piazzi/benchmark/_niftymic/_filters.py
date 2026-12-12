"""ITK 4.13's recursive Gaussian filters, line by line: Deriche (order 0 and 1) and Young-van Vliet.

Transcribed from ``itkRecursiveGaussianImageFilter.hxx``, ``itkRecursiveSeparableImageFilter.hxx``,
``itkRecursiveLineYvvGaussianImageFilter.hxx``, ``itkSmoothingRecursiveGaussianImageFilter.hxx``,
``itkSmoothingRecursiveYvvGaussianImageFilter.hxx`` and ``itkGradientRecursiveGaussianImageFilter.hxx`` (ITK is
under the Apache License 2.0). Sigma is in mm; each pass filters every line along one axis of a ``(nz, ny, nx)``
volume, with the recursions written in ITK's order of operations. ITK's axis ``d`` (x, y, z) is the tensor's
dimension ``2 - d``.
"""

from __future__ import annotations

import math
import struct

import torch
from torch import Tensor

from . import _libm


def _lines(volume: Tensor, axis: int) -> tuple[Tensor, int]:
    """``volume`` with ITK axis ``axis`` moved last, and the tensor dimension it came from."""
    dim = 2 - axis
    return volume.movedim(dim, -1), dim


def _deriche_coefficients(sigma: float, spacing: float, order: int, normalize_across_scale: bool) -> dict:
    """``RecursiveGaussianImageFilter::SetUp`` for order 0 or 1."""
    a1 = (1.3530, -0.6724)
    b1 = (1.8151, -3.4327)
    a2 = (-0.3531, 0.6724)
    b2 = (0.0902, 0.6100)
    w1, l1, w2, l2 = 0.6681, -1.3932, 2.0787, -1.3732
    sigmad = sigma / spacing
    cos1, cos2 = math.cos(w1 / sigmad), math.cos(w2 / sigmad)
    exp1, exp2 = math.exp(l1 / sigmad), math.exp(l2 / sigmad)
    d4 = exp1 * exp1 * exp2 * exp2
    d3 = -2 * cos1 * exp1 * exp2 * exp2
    d3 += -2 * cos2 * exp2 * exp1 * exp1
    d2 = 4 * cos2 * cos1 * exp1 * exp2
    d2 += exp1 * exp1 + exp2 * exp2
    d1 = -2 * (exp2 * cos2 + exp1 * cos1)
    sd = 1.0 + d1 + d2 + d3 + d4
    dd = d1 + 2 * d2 + 3 * d3 + 4 * d4

    sin1, sin2 = math.sin(w1 / sigmad), math.sin(w2 / sigmad)
    A1, B1, A2, B2 = a1[order], b1[order], a2[order], b2[order]
    n0 = A1 + A2
    n1 = exp2 * (B2 * sin2 - (A2 + 2 * A1) * cos2)
    n1 += exp1 * (B1 * sin1 - (A1 + 2 * A2) * cos1)
    n2 = (A1 + A2) * cos2 * cos1
    n2 -= B1 * cos2 * sin1 + B2 * cos1 * sin2
    n2 *= 2 * exp1 * exp2
    n2 += A2 * exp1 * exp1 + A1 * exp2 * exp2
    n3 = exp2 * exp1 * exp1 * (B2 * sin2 - A2 * cos2)
    n3 += exp1 * exp2 * exp2 * (B1 * sin1 - A1 * cos1)
    sn = n0 + n1 + n2 + n3
    dn = n1 + 2 * n2 + 3 * n3
    if order == 0:
        alpha = 2 * sn / sd - n0
        factor = 1.0 / alpha
        n0, n1, n2, n3 = n0 * factor, n1 * factor, n2 * factor, n3 * factor
        m1, m2, m3, m4 = n1 - d1 * n0, n2 - d2 * n0, n3 - d3 * n0, -d4 * n0
    else:
        scale = sigma if normalize_across_scale else 1.0
        alpha = 2 * (sn * dd - dn * sd) / (sd * sd)
        factor = scale / alpha
        n0, n1, n2, n3 = n0 * factor, n1 * factor, n2 * factor, n3 * factor
        m1, m2, m3, m4 = -(n1 - d1 * n0), -(n2 - d2 * n0), -(n3 - d3 * n0), d4 * n0
    sn = n0 + n1 + n2 + n3
    sm = m1 + m2 + m3 + m4
    sd = 1.0 + d1 + d2 + d3 + d4
    return {
        "n": (n0, n1, n2, n3),
        "m": (m1, m2, m3, m4),
        "d": (d1, d2, d3, d4),
        "bn": (d1 * sn / sd, d2 * sn / sd, d3 * sn / sd, d4 * sn / sd),
        "bm": (d1 * sm / sd, d2 * sm / sd, d3 * sm / sd, d4 * sm / sd),
    }


def _ema(a: tuple, b: tuple) -> Tensor:
    """ITK's ``MathEMAMAMAM``: ``a1 b1 + a2 b2 + a3 b3 + a4 b4``, left to right."""
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3]


def deriche(volume: Tensor, axis: int, sigma: float, spacing: float, order: int = 0, normalize: bool = False) -> Tensor:
    """``RecursiveGaussianImageFilter`` along ITK axis ``axis``: ``FilterDataArray`` on every line, in float64."""
    lines, dim = _lines(volume.to(torch.float64), axis)
    length = lines.shape[-1]
    if length < 4:
        raise ValueError("ITK's recursive Gaussian needs at least 4 voxels along each filtered axis")
    c = _deriche_coefficients(sigma, spacing, order, normalize)
    n, m, d, bn, bm = c["n"], c["m"], c["d"], c["bn"], c["bm"]
    x = [lines[..., i] for i in range(length)]
    v = x[0]
    y: list[Tensor] = [v] * length
    y[0] = _ema((v, v, v, v), n) - _ema((v, v, v, v), bn)
    y[1] = _ema((x[1], v, v, v), n) - _ema((y[0], v, v, v), (d[0], bn[1], bn[2], bn[3]))
    y[2] = _ema((x[2], x[1], v, v), n) - _ema((y[1], y[0], v, v), (d[0], d[1], bn[2], bn[3]))
    y[3] = _ema((x[3], x[2], x[1], v), n) - _ema((y[2], y[1], y[0], v), (d[0], d[1], d[2], bn[3]))
    for i in range(4, length):
        y[i] = _ema((x[i], x[i - 1], x[i - 2], x[i - 3]), n) - _ema((y[i - 1], y[i - 2], y[i - 3], y[i - 4]), d)
    u = x[length - 1]
    z: list[Tensor] = [u] * length
    L = length
    z[L - 1] = _ema((u, u, u, u), m) - _ema((u, u, u, u), bm)
    z[L - 2] = _ema((x[L - 1], u, u, u), m) - _ema((z[L - 1], u, u, u), (d[0], bm[1], bm[2], bm[3]))
    z[L - 3] = _ema((x[L - 2], x[L - 1], u, u), m) - _ema((z[L - 2], z[L - 1], u, u), (d[0], d[1], bm[2], bm[3]))
    z[L - 4] = _ema((x[L - 3], x[L - 2], x[L - 1], u), m) - _ema(
        (z[L - 3], z[L - 2], z[L - 1], u), (d[0], d[1], d[2], bm[3])
    )
    for i in range(L - 4, 0, -1):
        z[i - 1] = _ema((x[i], x[i + 1], x[i + 2], x[i + 3]), m) - _ema((z[i], z[i + 1], z[i + 2], z[i + 3]), d)
    out = torch.stack([a + b for a, b in zip(y, z, strict=True)], -1)
    return out.movedim(-1, dim)


def _float32(volume: Tensor) -> Tensor:
    """``volume`` stored in an ITK image of ``float`` and read back in ``double``."""
    return volume.to(torch.float32).to(volume.dtype)


def smoothing_recursive_gaussian(volume: Tensor, sigma: float, spacing: Tensor) -> Tensor:
    """``SmoothingRecursiveGaussianImageFilter`` (order 0, no normalisation across scale): passes z, x, y.

    Each pass computes in double, but ITK stores the images between passes, and the result, as
    ``NumericTraits<double>::FloatType``, float32: so does this.
    """
    out = _float32(deriche(volume, 2, sigma, float(spacing[2])))
    out = _float32(deriche(out, 0, sigma, float(spacing[0])))
    return _float32(deriche(out, 1, sigma, float(spacing[1])))


def gradient_recursive_gaussian(
    volume: Tensor, sigma: float, spacing: Tensor, direction: Tensor, *, float_output: bool = False
) -> Tensor:
    """``GradientRecursiveGaussianImageFilter`` with ``NormalizeAcrossScale`` and ``UseImageDirection``.

    For each ITK axis ``d``: the first-order filter along ``d``, then order 0 along the other axes in increasing
    order, each pass computed in double and stored in float32 (ITK's ``InternalRealType``); the last is divided by the
    spacing along ``d`` in double. The vector of the three is then rotated into world axes as
    ``TransformLocalVectorToPhysicalVector`` does, one product at a time.

    With ``float_output``, the output image is ``VectorImage<float>``, as SimpleITK's ``GradientRecursiveGaussian``
    returns it: the components are stored in float32 before the rotation, which sums in double, and after it.
    (ITK's registration metrics use an image of double vectors, the default.)

    Returns:
        Tensor: the world gradient (times sigma), of shape ``(nz, ny, nx, 3)``.
    """
    local = []
    for d in range(3):
        g = _float32(deriche(volume, d, sigma, float(spacing[d]), order=1, normalize=True))
        for a in range(3):
            if a != d:
                g = _float32(deriche(g, a, sigma, float(spacing[a]), order=0, normalize=True))
        local.append(_libm.divide(g, float(spacing[d])))
    if float_output:
        local = [_float32(g) for g in local]
    world = []
    for i in range(3):
        acc = local[0] * float(direction[i, 0])
        acc = acc + local[1] * float(direction[i, 1])
        world.append(acc + local[2] * float(direction[i, 2]))
    out = torch.stack(world, -1)
    return _float32(out) if float_output else out


def _f32(x: float) -> float:
    """``x`` rounded to the nearest float32, as a C++ assignment to ``float`` does.

    A float32 ``+``, ``-``, ``*`` or ``/`` of float32 operands, computed in double and rounded once to float32, is the
    correctly rounded float32 result, so ``_f32(a * b)`` is C++'s ``float`` product of ``a`` and ``b``.
    """
    return struct.unpack("f", struct.pack("f", x))[0]


def _yvv_coefficients(sigma: float, spacing: float) -> tuple[float, float, float, float, list[list[float]]]:
    """``RecursiveLineYvvGaussianImageFilter::SetUp``: ``B``, ``B1``, ``B2``, ``B3`` and Triggs-Sdika's matrix.

    ITK 4.13 builds the module without ``WITH_DOUBLE``, so its scalar type is ``NumericTraits<double>::FloatType``,
    float32: the sigma, the spacing, the coefficients and the matrix are float32 and every operation between them is
    a float32 operation (the literals in ``q`` are double, so ``q`` is computed in double and rounded once).
    """
    f = _f32
    sigmad = f(f(sigma) / f(spacing))
    if sigmad >= 3.556:
        q = f(0.9804 * (sigmad - 3.556) + 2.5091)
    else:
        q = f(0.0561 * sigmad * sigmad + 0.5784 * sigmad - 0.2568)
    m0, m1, m2 = f(1.16680), f(1.10783), f(1.40586)
    scale = f(f(m0 + q) * f(f(f(f(m1 * m1) + f(m2 * m2)) + f(f(2 * m1) * q)) + f(q * q)))
    inner = f(f(f(f(f(2 * m0) * m1) + f(m1 * m1)) + f(m2 * m2)) + f(f(f(2 * m0) + f(4 * m1)) * q))
    inner = f(inner + f(f(3 * q) * q))
    b1 = f(f(q * inner) / scale)
    b2 = f(f(f(-q * q) * f(f(m0 + f(2 * m1)) + f(3 * q))) / scale)
    b3 = f(f(f(q * q) * q) / scale)
    base = f(f(m0 * f(f(m1 * m1) + f(m2 * m2))) / scale)
    b = f(base * base)
    mm = [
        [
            f(f(f(f(-b3 * b1) + 1) - f(b3 * b3)) - b2),
            f(f(b3 + b1) * f(b2 + f(b3 * b1))),
            f(b3 * f(b1 + f(b3 * b2))),
        ],
        [
            f(b1 + f(b3 * b2)),
            f(f(1 - b2) * f(b2 + f(b3 * b1))),
            f(-b3 * f(f(f(f(b3 * b1) + f(b3 * b3)) + b2) - 1)),
        ],
        [
            f(f(f(f(b3 * b1) + b2) + f(b1 * b1)) - f(b2 * b2)),
            f(f(f(f(f(f(b1 * b2) + f(f(b3 * b2) * b2)) - f(f(b1 * b3) * b3)) - f(f(b3 * b3) * b3)) - f(b3 * b2)) + b3),
            f(b3 * f(b1 + f(b3 * b2))),
        ],
    ]
    div = f(f(f(f(f(1 + b1) - b2) + b3) * f(f(f(1 - b1) - b2) - b3)) * f(f(1 + b2) + f(f(b1 - b3) * b3)))
    mm = [[f(v / div) for v in row] for row in mm]
    return b, b1, b2, b3, mm


def yvv(volume: Tensor, axis: int, sigma: float, spacing: float) -> Tensor:
    """``RecursiveLineYvvGaussianImageFilter`` along ITK axis ``axis``, in float32 as ITK 4.13 runs it.

    The input is rounded to float32 and the recursion runs in float32 (see :func:`_yvv_coefficients`); the borders'
    ``x / (1.0 - B1 - B2 - B3)`` divide by a double and round the quotient to float32, as C++ promotes them.

    Returns:
        Tensor: the filtered volume, float32.
    """
    lines, dim = _lines(volume.to(torch.float32), axis)
    length = lines.shape[-1]
    if length < 4:
        raise ValueError("ITK's YVV Gaussian needs at least 4 voxels along each filtered axis")
    b, b1, b2, b3, mm = _yvv_coefficients(sigma, spacing)
    den = ((1.0 - b1) - b2) - b3  # double
    x = [lines[..., i] for i in range(length)]
    out_v1 = _libm.divide(x[0].double(), den).float()
    s0 = s1 = s2 = out_v1
    causal = []
    for i in range(length):
        value = ((x[i] + s0 * b1) + s1 * b2) + s2 * b3
        causal.append(value)
        s2, s1, s0 = s1, s0, value
    u_p = _libm.divide(x[length - 1].double(), den).float()
    v_p = _libm.divide(u_p.double(), den).float()
    vn0 = vn1 = vn2 = v_p
    for i in range(3):
        diff = causal[length - 1 - i] - u_p
        vn0 = vn0 + diff * mm[0][i]
        vn1 = vn1 + diff * mm[1][i]
        vn2 = vn2 + diff * mm[2][i]
    vn0, vn1, vn2 = vn0 * b, vn1 * b, vn2 * b
    out: list[Tensor] = [vn0] * length
    for i in range(length - 2, -1, -1):
        value = ((causal[i] * b + vn0 * b1) + vn1 * b2) + vn2 * b3
        out[i] = value
        vn2, vn1, vn0 = vn1, vn0, value
    return torch.stack(out, -1).movedim(-1, dim)


def smoothing_recursive_yvv(volume: Tensor, sigma: float, spacing: Tensor) -> Tensor:
    """``SmoothingRecursiveYvvGaussianImageFilter[D, D]``: passes z, x, y in float32, the result cast to double."""
    out = yvv(volume, 2, sigma, float(spacing[2]))
    out = yvv(out, 0, sigma, float(spacing[0]))
    return yvv(out, 1, sigma, float(spacing[1])).to(volume.dtype)
