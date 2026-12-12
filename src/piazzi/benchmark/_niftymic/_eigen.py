"""Eigen 3.3.3's dense algorithms that NiftyReg 1.5.68 calls, in the order Eigen evaluates them.

NiftyReg bundles Eigen 3.3.3 (``third-party/eigen_3.3.3.tar.gz``, MPL 2.0) and builds it with SSE3 and no FMA, so
that Eigen's vectorised kernels round as plain sequential code: these ports use Python floats (IEEE double) and the
same expressions. They are checked against NiftyReg's own compiled code, from NiftyMIC's image, to the bit.
"""

from __future__ import annotations

import math
import struct
from fractions import Fraction

from . import _libm

DBL_MIN = 2.2250738585072014e-308
EPS = 2.220446049250313e-16

Matrix = list[list[float]]


def _rotate(x: list[float], y: list[float], c: float, s: float) -> None:
    """``internal::apply_rotation_in_the_plane``: ``x, y = c x + s y, -s x + c y``, in place."""
    if c == 1.0 and s == 0.0:
        return
    for i in range(len(x)):
        xi, yi = x[i], y[i]
        x[i] = c * xi + s * yi
        y[i] = -s * xi + c * yi


def _rotate_columns(m: Matrix, p: int, q: int, c: float, s: float) -> None:
    x = [row[p] for row in m]
    y = [row[q] for row in m]
    _rotate(x, y, c, s)
    for i, row in enumerate(m):
        row[p], row[q] = x[i], y[i]


def _make_jacobi(x: float, y: float, z: float) -> tuple[float, float]:
    """``JacobiRotation::makeJacobi(x, y, z)`` for real scalars: ``(c, s)``."""
    deno = 2.0 * abs(y)
    if deno < DBL_MIN:
        return 1.0, 0.0
    tau = (x - z) / deno
    w = math.sqrt(tau * tau + 1.0)
    t = 1.0 / (tau + w) if tau > 0.0 else 1.0 / (tau - w)
    sign_t = 1.0 if t > 0.0 else -1.0
    n = 1.0 / math.sqrt(t * t + 1.0)
    return n, -sign_t * (y / abs(y)) * abs(t) * n


def jacobi_svd(a: Matrix) -> tuple[list[float], Matrix, Matrix]:
    """``JacobiSVD<MatrixXd>(a, ComputeThinU | ComputeThinV)`` of a square matrix: ``(singular values, U, V)``.

    Two-sided Jacobi sweeps over the pairs ``(p, q)``, ``q < p``, of the matrix scaled by its largest magnitude,
    until every off-diagonal pair is below ``2 eps`` times the largest diagonal entry; then signs made positive and
    the values sorted in decreasing order, as Eigen does.
    """
    n = len(a)
    scale = max(abs(v) for row in a for v in row)
    if scale == 0.0:
        scale = 1.0
    w = [[v / scale for v in row] for row in a]
    u = [[1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]
    v = [[1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]
    precision = 2.0 * EPS
    max_diag = max(abs(w[i][i]) for i in range(n))
    finished = False
    while not finished:
        finished = True
        for p in range(1, n):
            for q in range(p):
                threshold = max(DBL_MIN, precision * max_diag)
                if abs(w[p][q]) > threshold or abs(w[q][p]) > threshold:
                    finished = False
                    # internal::real_2x2_jacobi_svd
                    m = [[w[p][p], w[p][q]], [w[q][p], w[q][q]]]
                    t = m[0][0] + m[1][1]
                    d = m[1][0] - m[0][1]
                    if abs(d) < DBL_MIN:
                        c1, s1 = 1.0, 0.0
                    else:
                        ratio = t / d
                        tmp = math.sqrt(1.0 + ratio * ratio)
                        c1, s1 = ratio / tmp, 1.0 / tmp
                    _rotate(m[0], m[1], c1, s1)
                    cr, sr = _make_jacobi(m[0][0], m[0][1], m[1][1])
                    c2, s2 = cr, -sr  # j_right.transpose()
                    cl, sl = c1 * c2 - s1 * s2, c1 * s2 + s1 * c2  # j_left = rot1 * j_right.transpose()
                    _rotate(w[p], w[q], cl, sl)  # applyOnTheLeft(p, q, j_left)
                    _rotate_columns(u, p, q, cl, sl)  # U.applyOnTheRight(p, q, j_left.transpose())
                    _rotate_columns(w, p, q, cr, -sr)  # applyOnTheRight(p, q, j_right)
                    _rotate_columns(v, p, q, cr, -sr)
                    max_diag = max(max_diag, max(abs(w[p][p]), abs(w[q][q])))
    values = []
    for i in range(n):
        values.append(abs(w[i][i]))
        if w[i][i] < 0.0:
            for row in u:
                row[i] = -row[i]
    values = [x * scale for x in values]
    for i in range(n):
        best, pos = values[i], 0
        for k in range(i, n):
            if values[k] > best:
                best, pos = values[k], k - i
        if best == 0.0:
            break
        if pos:
            pos += i
            values[i], values[pos] = values[pos], values[i]
            for row in u:
                row[i], row[pos] = row[pos], row[i]
            for row in v:
                row[i], row[pos] = row[pos], row[i]
    return values, u, v


# ---- glibc 2.28 and libgcc 8 scalar functions, as Eigen's complex code calls them ------------------------------------

CMatrix = list[list[complex]]
DBL_MAX = 1.7976931348623157e308


def _high(x: float) -> int:
    """The high 32 bits of ``x``, unsigned."""
    return struct.unpack("<Q", struct.pack("<d", x))[0] >> 32


def _with_high(x: float, high: int) -> float:
    low = struct.unpack("<Q", struct.pack("<d", x))[0] & 0xFFFFFFFF
    return struct.unpack("<d", struct.pack("<Q", ((high & 0xFFFFFFFF) << 32) | low))[0]


def hypot(x: float, y: float) -> float:
    """The ``__ieee754_hypot`` of glibc 2.28 (dbl-64), for finite ``x`` and ``y``."""
    ha, hb = _high(x) & 0x7FFFFFFF, _high(y) & 0x7FFFFFFF
    a, b = (y, x) if hb > ha else (x, y)
    ha, hb = max(ha, hb), min(ha, hb)
    a, b = _with_high(a, ha), _with_high(b, hb)
    if ha - hb > 0x3C00000:
        return a + b
    k = 0
    if ha > 0x5F300000:
        ha, hb, k = ha - 0x25800000, hb - 0x25800000, k + 600
        a, b = _with_high(a, ha), _with_high(b, hb)
    if hb < 0x23D00000:
        if hb <= 0x000FFFFF:
            if b == 0.0:
                return a
            scale = 2.0**1022
            b, a, k = b * scale, a * scale, k - 1022
            ha, hb = _high(a), _high(b)
            if hb > ha:
                a, b, ha, hb = b, a, hb, ha
        else:
            ha, hb, k = ha + 0x25800000, hb + 0x25800000, k - 600
            a, b = _with_high(a, ha), _with_high(b, hb)
    w = a - b
    if w > b:
        t1 = _with_high(0.0, ha)
        t2 = a - t1
        w = math.sqrt(t1 * t1 - (b * (-b) - t2 * (a + t1)))
    else:
        a = a + a
        y1 = _with_high(0.0, hb)
        y2 = b - y1
        t1 = _with_high(0.0, ha + 0x00100000)
        t2 = a - t1
        w = math.sqrt(t1 * y1 - (w * (-w) - (t1 * y2 + t2 * b)))
    if k != 0:
        w *= _with_high(1.0, _high(1.0) + (k << 20))
    return w


def _cmul(a: complex, b: complex) -> complex:
    """GCC's inline complex product (no FMA, no checks): ``(ar br - ai bi, ar bi + ai br)``."""
    return complex(a.real * b.real - a.imag * b.imag, a.real * b.imag + a.imag * b.real)


def _cdiv(a: complex, b: complex) -> complex:
    """The ``__divdc3`` of libgcc 8 (Smith's method without scaling), for a finite quotient."""
    ar, ai, c, d = a.real, a.imag, b.real, b.imag
    if abs(c) < abs(d):
        ratio = c / d
        denom = (c * ratio) + d
        return complex(((ar * ratio) + ai) / denom, ((ai * ratio) - ar) / denom)
    ratio = d / c
    denom = (d * ratio) + c
    return complex(((ai * ratio) + ar) / denom, (ai - (ar * ratio)) / denom)


def _pdiv(a: complex, b: complex) -> complex:
    """Eigen's SSE ``pdiv<Packet1cd>``: ``a conj(b)`` divided part by part by ``|b|^2``."""
    re = a.real * b.real - a.imag * (-b.imag)
    im = a.real * (-b.imag) + a.imag * b.real
    s0, s1 = b.real * b.real, b.imag * b.imag
    return complex(re / (s0 + s1), im / (s1 + s0))


def _scale(z: complex, d: float) -> complex:
    return complex(z.real * d, z.imag * d)


def _rdiv(z: complex, d: float) -> complex:
    return complex(z.real / d, z.imag / d)


def _abs2(z: complex) -> float:
    return z.real * z.real + z.imag * z.imag


def _norm1(z: complex) -> float:
    return abs(z.real) + abs(z.imag)


def _cabs(z: complex) -> float:
    return hypot(z.real, z.imag)


def csqrt(z: complex) -> complex:
    """The ``__csqrt`` of glibc 2.28, for finite ``z`` away from overflow and underflow."""
    x, y = z.real, z.imag
    if y == 0.0:
        if x < 0:
            return complex(0.0, math.copysign(math.sqrt(-x), y))
        return complex(abs(math.sqrt(x)), math.copysign(0.0, y))
    if x == 0.0:
        r = math.sqrt(0.5 * abs(y)) if abs(y) >= 2 * DBL_MIN else 0.5 * math.sqrt(2 * abs(y))
        return complex(r, math.copysign(r, y))
    if abs(x) > DBL_MAX / 4 or abs(y) > DBL_MAX / 4 or (abs(x) < 2 * DBL_MIN and abs(y) < 2 * DBL_MIN):
        raise NotImplementedError("csqrt: scaled range")
    d = hypot(x, y)
    if x > 0:
        r = math.sqrt(0.5 * (d + x))
        s = 0.5 * (y / r)
    else:
        s = math.sqrt(0.5 * (d - x))
        r = abs(0.5 * (y / s))
    return complex(r, math.copysign(s, y))


_LN2_HI, _LN2_LO = 6.93147180369123816490e-01, 1.90821492927058770002e-10
_LP = (
    0.0,
    6.666666666666735130e-01,
    3.999999999940941908e-01,
    2.857142874366239149e-01,
    2.222219843214978396e-01,
    1.818357216161805012e-01,
    1.531383769920937332e-01,
    1.479819860511658591e-01,
)


def log1p(x: float) -> float:
    """The ``__log1p`` of glibc 2.28 (fdlibm's), for finite ``x > -1``."""
    hx = struct.unpack("<q", struct.pack("<d", x))[0] >> 32
    ax = hx & 0x7FFFFFFF
    k, c, hu, f = 1, 0.0, 0, 0.0
    if hx < 0x3FDA827A:
        if ax >= 0x3FF00000:
            raise ValueError("log1p: x <= -1")
        if ax < 0x3E200000:
            return x if ax < 0x3C900000 else x - x * x * 0.5
        if hx > 0 or hx <= -0x402D413D:  # (int32_t) 0xbfd2bec3: -0.2929 < x < 0.41422
            k, f, hu = 0, x, 1
    if k != 0:
        if hx < 0x43400000:
            u = 1.0 + x
            hu = _high(u)
            k = (hu >> 20) - 1023
            c = ((1.0 - (u - x)) if k > 0 else (x - (u - 1.0))) / u
        else:
            u = x
            hu = _high(u)
            k = (hu >> 20) - 1023
        hu &= 0x000FFFFF
        if hu < 0x6A09E:
            u = _with_high(u, hu | 0x3FF00000)
        else:
            k += 1
            u = _with_high(u, hu | 0x3FE00000)
            hu = (0x00100000 - hu) >> 2
        f = u - 1.0
    hfsq = 0.5 * f * f
    if hu == 0:
        if f == 0.0:
            return 0.0 if k == 0 else k * _LN2_HI + (c + k * _LN2_LO)
        r = hfsq * (1.0 - 0.66666666666666666 * f)
        return f - r if k == 0 else k * _LN2_HI - ((r - (k * _LN2_LO + c)) - f)
    s = f / (2.0 + f)
    z = s * s
    r1, z2 = z * _LP[1], z * z
    r2, z4 = _LP[2] + z * _LP[3], z2 * z2
    r3, z6 = _LP[4] + z * _LP[5], z4 * z2
    r4 = _LP[6] + z * _LP[7]
    r = r1 + z2 * r2 + z4 * r3 + z6 * r4
    if k == 0:
        return f - (hfsq - s * (hfsq + r))
    return k * _LN2_HI - ((hfsq - (s * (hfsq + r) + (k * _LN2_LO + c))) - f)


def _x2y2m1(x: float, y: float) -> float:
    """The ``__x2y2m1`` of glibc 2.28: ``x^2 + y^2 - 1`` from exact products and Dekker's additions."""

    def split(a: float, b: float) -> tuple[float, float]:
        hi = a * b
        return hi, float(Fraction(a) * Fraction(b) - Fraction(hi))

    v1, v0 = split(x, x)
    v3, v2 = split(y, y)
    vals = sorted([v0, v1, v2, v3, -1.0], key=abs)  # qsort is not stable, but equal magnitudes add the same
    for i in range(4):
        hi = vals[i + 1] + vals[i]
        vals[i + 1], vals[i] = hi, (vals[i + 1] - hi) + vals[i]
        vals[i + 1 :] = sorted(vals[i + 1 :], key=abs)
    return vals[4] + vals[3] + vals[2] + vals[1] + vals[0]


def clog(z: complex) -> complex:
    """The ``__clog`` of glibc 2.28, for finite non-zero ``z`` away from overflow and underflow."""
    x, y = z.real, z.imag
    if x == 0.0 and y == 0.0:
        raise ValueError("clog(0)")
    absx, absy = max(abs(x), abs(y)), min(abs(x), abs(y))
    if absx > DBL_MAX / 2 or (absx < DBL_MIN and absy < DBL_MIN):
        raise NotImplementedError("clog: scaled range")
    if absx == 1:
        re = log1p(absy * absy) / 2
    elif 1 < absx < 2 and absy < 1:
        d2m1 = (absx - 1) * (absx + 1)
        if absy >= EPS:
            d2m1 += absy * absy
        re = log1p(d2m1) / 2
    elif 0.5 <= absx < 1 and absy < EPS / 2:
        re = log1p((absx - 1) * (absx + 1)) / 2
    elif 0.5 <= absx < 1 and absx * absx + absy * absy >= 0.5:
        re = log1p(_x2y2m1(absx, absy)) / 2
    else:
        re = _libm.log(hypot(absx, absy))
    return complex(re, _libm.atan2(y, x))


def _clog1p(x: complex) -> complex:
    """Eigen's ``std_fallback::log1p`` of a complex: ``x log(1 + x) / ((1 + x) - 1)``."""
    x1p = complex(1.0 + x.real, x.imag)
    if x1p == 1:
        return x
    return _cmul(x, _cdiv(clog(x1p), complex(x1p.real - 1.0, x1p.imag)))


# ---- complex Hessenberg and Schur decompositions --------------------------------------------------------------------


def _householder(vec: list[complex]) -> tuple[list[complex], complex, float]:
    """``makeHouseholder``: the essential part, ``tau`` and ``beta`` of the reflector that zeroes ``vec[1:]``."""
    tail = vec[1:]
    tail_sq = 0.0
    for i, z in enumerate(tail):
        tail_sq = _abs2(z) if i == 0 else tail_sq + _abs2(z)
    c0 = vec[0]
    if tail_sq <= DBL_MIN and c0.imag * c0.imag <= DBL_MIN:
        return [0j] * len(tail), 0j, c0.real
    beta = math.sqrt(_abs2(c0) + tail_sq)
    if c0.real >= 0.0:
        beta = -beta
    essential = [_pdiv(z, c0 - beta) for z in tail]
    return essential, _rdiv(beta - c0, beta).conjugate(), beta


def _dot(pairs: list[tuple[complex, complex]]) -> complex:
    total = 0j
    for a, b in pairs:
        total = total + _cmul(a, b)
    return total


def _reflect_left(m: CMatrix, r0: int, c0: int, essential: list[complex], tau: complex) -> None:
    """``applyHouseholderOnTheLeft`` to the rows ``r0, r0 + 1, ...`` and the columns ``c0, ...`` of ``m``."""
    if not essential or tau == 0:
        return
    cols = range(c0, len(m[0]))
    tmp = {j: _dot([(e.conjugate(), m[r0 + 1 + k][j]) for k, e in enumerate(essential)]) + m[r0][j] for j in cols}
    for j in cols:
        m[r0][j] = m[r0][j] - _cmul(tau, tmp[j])
    for k, e in enumerate(essential):
        te = _cmul(tau, e)
        for j in cols:
            m[r0 + 1 + k][j] = m[r0 + 1 + k][j] - _cmul(te, tmp[j])


def _reflect_right(m: CMatrix, c0: int, essential: list[complex], tau: complex) -> None:
    """``applyHouseholderOnTheRight`` to every row and the columns ``c0, c0 + 1, ...`` of ``m``."""
    if tau == 0:
        return
    for row in m:
        tmp = _dot([(row[c0 + 1 + k], e.conjugate()) for k, e in enumerate(essential)]) + row[c0]
        row[c0] = row[c0] - _cmul(tau, tmp)
        tt = _cmul(tau, tmp)
        for k, e in enumerate(essential):
            row[c0 + 1 + k] = row[c0 + 1 + k] - _cmul(tt, e)


def hessenberg(a: Matrix) -> tuple[CMatrix, CMatrix]:
    """``HessenbergDecomposition`` of ``a`` cast to complex: ``(H, Q)`` with ``a = Q H Q^*``."""
    n = len(a)
    m = [[complex(v) for v in row] for row in a]
    reflectors = []
    for i in range(n - 1):
        essential, h, beta = _householder([m[k][i] for k in range(i + 1, n)])
        for k, e in enumerate(essential):
            m[i + 2 + k][i] = e
        m[i + 1][i] = complex(beta)
        reflectors.append((essential, h))
        _reflect_left(m, i + 1, i + 1, essential, h)
        _reflect_right(m, i + 1, [e.conjugate() for e in essential], h.conjugate())
    h_matrix = [[m[i][j] if j >= i - 1 else 0j for j in range(n)] for i in range(n)]
    q = [[complex(i == j) for j in range(n)] for i in range(n)]
    for k in range(n - 2, -1, -1):
        essential, h = reflectors[k]
        _reflect_left(q, k + 1, k + 1, essential, h.conjugate())
    return h_matrix, q


def _givens(p: complex, q: complex) -> tuple[complex, complex, complex]:
    """``JacobiRotation<complex<double>>::makeGivens(p, q, &r)``: ``(c, s, r)``."""
    if q == 0:
        c = complex(-1.0 if p.real < 0 else 1.0)
        return c, 0j, _cmul(c, p)
    if p == 0:
        aq = _cabs(q)
        return 0j, _rdiv(-q, aq), complex(aq)
    p1, q1 = _norm1(p), _norm1(q)
    if p1 >= q1:
        ps, qs = _rdiv(p, p1), _rdiv(q, p1)
        p2, q2 = _abs2(ps), _abs2(qs)
        u = math.sqrt(1.0 + q2 / p2)
        if p.real < 0.0:
            u = -u
        c = complex(1.0 / u, 0.0 / u)
        return c, _cmul(_cmul(-qs, ps.conjugate()), _rdiv(c, p2)), _scale(p, u)
    ps, qs = _rdiv(p, q1), _rdiv(q, q1)
    p2, q2 = _abs2(ps), _abs2(qs)
    u = q1 * math.sqrt(p2 + q2)
    if p.real < 0.0:
        u = -u
    p1 = _cabs(p)
    ps = _rdiv(p, p1)
    return complex(p1 / u), _cmul(-ps.conjugate(), _rdiv(q, u)), _scale(ps, u)


def _rotate_pair(x: list[complex], y: list[complex], c: complex, s: complex) -> None:
    """``apply_rotation_in_the_plane``: ``x' = c x + conj(s) y``, ``y' = -s x + conj(c) y``."""
    if c == 1 and s == 0:
        return
    for i, (xi, yi) in enumerate(zip(x, y, strict=True)):
        x[i] = _cmul(c, xi) + _cmul(s.conjugate(), yi)
        y[i] = _cmul(-s, xi) + _cmul(c.conjugate(), yi)


def _left_adjoint(m: CMatrix, p: int, cols: range, c: complex, s: complex) -> None:
    """``m.applyOnTheLeft(p, p + 1, rot.adjoint())`` on the columns ``cols``."""
    x, y = [m[p][j] for j in cols], [m[p + 1][j] for j in cols]
    _rotate_pair(x, y, c.conjugate(), -s)
    for k, j in enumerate(cols):
        m[p][j], m[p + 1][j] = x[k], y[k]


def _right(m: CMatrix, p: int, rows: range, c: complex, s: complex) -> None:
    """``m.applyOnTheRight(p, p + 1, rot)`` on the rows ``rows``."""
    x, y = [m[i][p] for i in rows], [m[i][p + 1] for i in rows]
    _rotate_pair(x, y, c, -s.conjugate())
    for k, i in enumerate(rows):
        m[i][p], m[i][p + 1] = x[k], y[k]


def _shift(t: CMatrix, iu: int, iteration: int) -> complex:
    """``ComplexSchur::computeShift``: Wilkinson's shift, exceptional at iterations 10 and 20."""
    if iteration in (10, 20):
        return complex(abs(t[iu][iu - 1].real) + abs(t[iu - 1][iu - 2].real))
    a, b, c, d = t[iu - 1][iu - 1], t[iu - 1][iu], t[iu][iu - 1], t[iu][iu]
    normt = (_cabs(a) + _cabs(c)) + (_cabs(b) + _cabs(d))  # cwiseAbs().sum(), vectorised by column pairs
    a, b, c, d = (_pdiv(z, complex(normt)) for z in (a, b, c, d))
    bc = _cmul(b, c)
    diff = a - d
    disc = csqrt(_cmul(diff, diff) + _scale(bc, 4.0))
    det = _cmul(a, d) - bc
    trace = a + d
    e1, e2 = _rdiv(trace + disc, 2.0), _rdiv(trace - disc, 2.0)
    if _norm1(e1) > _norm1(e2):
        e2 = _cdiv(det, e1)
    else:
        e1 = _cdiv(det, e2)
    return _scale(e1 if _norm1(e1 - d) < _norm1(e2 - d) else e2, normt)


def complex_schur(a: Matrix) -> tuple[CMatrix, CMatrix]:
    """``ComplexSchur`` of ``a`` cast to complex: ``(T, U)``, ``T`` upper triangular and ``a = U T U^*``."""
    t, u = hessenberg(a)
    n = len(a)

    def negligible(i: int) -> bool:
        if _norm1(t[i + 1][i]) <= (_norm1(t[i][i]) + _norm1(t[i + 1][i + 1])) * EPS:
            t[i + 1][i] = 0j
            return True
        return False

    iu, iteration, total = n - 1, 0, 0
    while True:
        while iu > 0 and negligible(iu - 1):
            iteration = 0
            iu -= 1
        if iu == 0:
            return t, u
        iteration += 1
        total += 1
        if total > 30 * n:
            raise RuntimeError("ComplexSchur did not converge")
        il = iu - 1
        while il > 0 and not negligible(il - 1):
            il -= 1
        c, s, _ = _givens(t[il][il] - _shift(t, iu, iteration), t[il + 1][il])
        _left_adjoint(t, il, range(il, n), c, s)
        _right(t, il, range(min(il + 2, iu) + 1), c, s)
        _right(u, il, range(n), c, s)
        for i in range(il + 1, iu):
            c, s, r = _givens(t[i][i - 1], t[i + 1][i - 1])
            t[i][i - 1], t[i + 1][i - 1] = r, 0j
            _left_adjoint(t, i, range(i, n), c, s)
            _right(t, i, range(min(i + 2, iu) + 1), c, s)
            _right(u, i, range(n), c, s)


# ---- matrix logarithm -----------------------------------------------------------------------------------------------

_PADE_NODES = {
    3: (0.1127016653792583114820734600217600, 0.5, 0.8872983346207416885179265399782400),
    4: (0.0694318442029737123880267555535953, 0.3300094782075718675986671204483777,
        0.6699905217924281324013328795516223, 0.9305681557970262876119732444464048),
    5: (0.0469100770306680036011865608503035, 0.2307653449471584544818427896498956, 0.5,
        0.7692346550528415455181572103501044, 0.9530899229693319963988134391496965),
    6: (0.0337652428984239860938492227530027, 0.1693953067668677431693002024900473,
        0.3806904069584015456847491391596440, 0.6193095930415984543152508608403560,
        0.8306046932331322568306997975099527, 0.9662347571015760139061507772469973),
    7: (0.0254460438286207377369051579760744, 0.1292344072003027800680676133596058,
        0.2970774243113014165466967939615193, 0.5, 0.7029225756886985834533032060384807,
        0.8707655927996972199319323866403942, 0.9745539561713792622630948420239256),
}  # fmt: skip
_PADE_WEIGHTS = {
    3: (0.2777777777777777777777777777777778, 0.4444444444444444444444444444444444,
        0.2777777777777777777777777777777778),
    4: (0.1739274225687269286865319746109997, 0.3260725774312730713134680253890003,
        0.3260725774312730713134680253890003, 0.1739274225687269286865319746109997),
    5: (0.1184634425280945437571320203599587, 0.2393143352496832340206457574178191,
        0.2844444444444444444444444444444444, 0.2393143352496832340206457574178191,
        0.1184634425280945437571320203599587),
    6: (0.0856622461895851725201480710863665, 0.1803807865240693037849167569188581,
        0.2339569672863455236949351719947755, 0.2339569672863455236949351719947755,
        0.1803807865240693037849167569188581, 0.0856622461895851725201480710863665),
    7: (0.0647424830844348466353057163395410, 0.1398526957446383339507338857118898,
        0.1909150252525594724751848877444876, 0.2089795918367346938775510204081633,
        0.1909150252525594724751848877444876, 0.1398526957446383339507338857118898,
        0.0647424830844348466353057163395410),
}  # fmt: skip
_MAX_NORM_FOR_PADE = (1.6206284795015624e-2, 5.3873532631381171e-2, 1.1352802267628681e-1, 1.8662860613541288e-1,
                      2.642960831111435e-1)  # fmt: skip


def _pade_degree(norm: float) -> int:
    degree = 3
    while degree <= 7 and norm > _MAX_NORM_FOR_PADE[degree - 3]:
        degree += 1
    return degree


def _upper(m: CMatrix) -> CMatrix:
    return [[z if j >= i else 0j for j, z in enumerate(row)] for i, row in enumerate(m)]


def _minus_identity(m: CMatrix) -> CMatrix:
    return [[z - (1.0 if i == j else 0.0) for j, z in enumerate(row)] for i, row in enumerate(m)]


def _sqrt_triangular(a: CMatrix) -> CMatrix:
    """``matrix_sqrt_triangular``, column by column, upwards."""
    n = len(a)
    r = [[csqrt(a[i][i]) if i == j else 0j for j in range(n)] for i in range(n)]
    for j in range(1, n):
        for i in range(j - 1, -1, -1):
            tmp = _lazy(r[i][i + 1 : j], [r[k][j] for k in range(i + 1, j)]) if j > i + 1 else 0j
            r[i][j] = _cdiv(a[i][j] - tmp, r[i][i] + r[j][j])
    return r


def _solve_upper(tri: CMatrix, rhs: CMatrix) -> CMatrix:
    """``triangularView<Upper>().solve(rhs)``: backwards, each row multiplied by the reciprocal of its pivot."""
    x = [row[:] for row in rhs]
    for i in range(len(tri) - 1, -1, -1):
        inv = _cdiv(1 + 0j, tri[i][i])
        for j in range(len(x[0])):
            x[i][j] = _cmul(x[i][j], inv)
            for r in range(i):
                x[r][j] = x[r][j] - _cmul(x[i][j], tri[r][i])
    return x


def _log_big(a: CMatrix) -> CMatrix:
    """``matrix_log_compute_big``: square roots until Padé is accurate, Padé by Gauss-Legendre, times ``2^k``."""
    t = a
    roots = extra = 0
    while True:
        norm = _col_abs_sum_max(_minus_identity(t))
        if norm < _MAX_NORM_FOR_PADE[-1]:
            degree = _pade_degree(norm)
            if degree - _pade_degree(norm / 2.0) <= 1 or extra == 1:
                break
            extra += 1
        t = _upper(_sqrt_triangular(t))
        roots += 1
    t_minus_i = _minus_identity(t)
    n = len(t)
    result = [[0j] * n for _ in range(n)]
    for node, weight in zip(_PADE_NODES[degree], _PADE_WEIGHTS[degree], strict=True):
        m = _upper(
            [[(1.0 if i == j else 0.0) + _scale(z, node) for j, z in enumerate(row)] for i, row in enumerate(t_minus_i)]
        )
        x = _solve_upper(m, t_minus_i)
        result = [[result[i][j] + _scale(x[i][j], weight) for j in range(n)] for i in range(n)]
    factor = 2.0**roots
    return [[_scale(z, factor) for z in row] for row in result]


def _col_abs_sum_max(m: CMatrix) -> float:
    """``cwiseAbs().colwise().sum().maxCoeff()``."""
    sums = []
    for j in range(len(m[0])):
        total = _cabs(m[0][j])
        for i in range(1, len(m)):
            total = total + _cabs(m[i][j])
        sums.append(total)
    return max(sums)


def _log_2x2(a: CMatrix) -> CMatrix:
    """``matrix_log_compute_2x2``, with the unwinding number when the eigenvalues are close."""
    log00, log11 = clog(a[0][0]), clog(a[1][1])
    y = a[1][1] - a[0][0]
    if y == 0:
        off = _cdiv(a[0][1], a[0][0])
    elif _cabs(a[0][0]) < 0.5 * _cabs(a[1][1]) or _cabs(a[0][0]) > 2 * _cabs(a[1][1]):
        off = _cdiv(_cmul(a[0][1], log11 - log00), y)
    else:
        unwinding = math.ceil(((log11 - log00).imag - math.pi) / (2 * math.pi))
        off = _cdiv(_cmul(a[0][1], _clog1p(_cdiv(y, a[0][0])) + complex(0.0, 2 * math.pi * unwinding)), y)
    return [[log00, off], [0j, log11]]


def _lazy(a: list[complex], b: list[complex]) -> complex:
    """A coefficient of a small product evaluated lazily: ``((a0 b0 + a1 b1) + a2 b2) + ...``."""
    total = _cmul(a[0], b[0])
    for x, y in zip(a[1:], b[1:], strict=True):
        total = total + _cmul(x, y)
    return total


def _product(a: CMatrix, b: CMatrix) -> CMatrix:
    return [[_lazy(row, [b[k][j] for k in range(len(b))]) for j in range(len(b[0]))] for row in a]


def _gebp(a: list[complex], b: list[complex]) -> complex:
    """A coefficient of Eigen's complex GEBP kernel: the four real products accumulated apart."""
    rr = ir = ri = ii = 0.0
    for x, y in zip(a, b, strict=True):
        rr, ir = rr + x.real * y.real, ir + x.imag * y.real
        ri, ii = ri + x.real * y.imag, ii + x.imag * y.imag
    return 0j + _cmul(complex(rr + (-ii), ir + ri), 1 + 0j)


def _block(m: CMatrix, r: int, c: int, nr: int, nc: int) -> CMatrix:
    return [row[c : c + nc] for row in m[r : r + nr]]


def _sylvester(a: CMatrix, b: CMatrix, c: CMatrix) -> CMatrix:
    """``matrix_function_solve_triangular_sylvester``: ``A X + X B = C`` for upper triangular ``A`` and ``B``."""
    m, n = len(a), len(b)
    x = [[0j] * n for _ in range(m)]
    for i in range(m - 1, -1, -1):
        for j in range(n):
            ax = _lazy(a[i][i + 1 :], [x[k][j] for k in range(i + 1, m)]) if i < m - 1 else 0j
            xb = _lazy(x[i][:j], [b[k][j] for k in range(j)]) if j > 0 else 0j
            x[i][j] = _cdiv((c[i][j] - ax) - xb, a[i][i] + b[j][j])
    return x


def _clusters(eigenvalues: list[complex]) -> list[list[int]]:
    """``matrix_function_partition_eigenvalues`` with Eigen's separation of ``0.1`` (a float)."""
    clusters: list[list[int]] = []
    for i, ei in enumerate(eigenvalues):
        qi = next((c for c in clusters if i in c), None)
        if qi is None:
            qi = [i]
            clusters.append(qi)
        for j in range(i + 1, len(eigenvalues)):
            if _cabs(eigenvalues[j] - ei) <= 0.10000000149011612 and j not in qi:
                qj = next((c for c in clusters if j in c), None)
                if qj is None:
                    qi.append(j)
                else:
                    qi.extend(qj)
                    clusters.remove(qj)
    return clusters


def logm(a: Matrix) -> Matrix:
    """``MatrixXd::log()`` (Schur-Parlett): the principal logarithm, as NiftyReg's ``reg_mat44_logm`` computes it."""
    n = len(a)
    t, u = complex_schur(a)
    clusters = _clusters([t[i][i] for i in range(n)])
    sizes = [len(c) for c in clusters]
    starts = [sum(sizes[:k]) for k in range(len(sizes))]
    following = starts[:]
    permutation = []
    for i in range(n):
        k = next(k for k, c in enumerate(clusters) if i in c)
        permutation.append(following[k])
        following[k] += 1
    for i in range(n - 1):  # matrix_function_permute_schur: swap neighbours with Givens rotations
        j = i
        while j < n and permutation[j] != i:
            j += 1
        for k in range(j - 1, i - 1, -1):
            c, s, _ = _givens(t[k][k + 1], t[k + 1][k + 1] - t[k][k])
            _left_adjoint(t, k, range(n), c, s)
            _right(t, k, range(n), c, s)
            _right(u, k, range(n), c, s)
            permutation[k], permutation[k + 1] = permutation[k + 1], permutation[k]
    ft = [[0j] * n for _ in range(n)]
    for start, size in zip(starts, sizes, strict=True):
        block = _block(t, start, start, size, size)
        atom = [[clog(block[0][0])]] if size == 1 else _log_2x2(block) if size == 2 else _log_big(block)
        for i in range(size):
            ft[start + i][start : start + size] = atom[i]
    for k in range(1, len(sizes)):  # matrix_function_compute_above_diagonal
        for i in range(len(sizes) - k):
            si, sk, ni, nk = starts[i], starts[i + k], sizes[i], sizes[i + k]
            c = _product(_block(ft, si, si, ni, ni), _block(t, si, sk, ni, nk))
            d = _product(_block(t, si, sk, ni, nk), _block(ft, sk, sk, nk, nk))
            c = [[x - y for x, y in zip(rc, rd, strict=True)] for rc, rd in zip(c, d, strict=True)]
            for mid in range(i + 1, i + k):
                sm, nm = starts[mid], sizes[mid]
                e = _product(_block(ft, si, sm, ni, nm), _block(t, sm, sk, nm, nk))
                c = [[x + y for x, y in zip(rc, re, strict=True)] for rc, re in zip(c, e, strict=True)]
                f = _product(_block(t, si, sm, ni, nm), _block(ft, sm, sk, nm, nk))
                c = [[x - y for x, y in zip(rc, rf, strict=True)] for rc, rf in zip(c, f, strict=True)]
            b = [[-z for z in row] for row in _block(t, sk, sk, nk, nk)]
            x = _sylvester(_block(t, si, si, ni, ni), b, c)
            for r in range(ni):
                ft[si + r][sk : sk + nk] = x[r]
    ft = _upper(ft)
    u_adjoint = [[u[j][i].conjugate() for j in range(n)] for i in range(n)]
    inner = [[_gebp(ft[i], [u_adjoint[k][j] for k in range(n)]) for j in range(n)] for i in range(n)]
    return [[z.real for z in row] for row in _product(u, inner)]


# ---- matrix exponential ---------------------------------------------------------------------------------------------

_B = {
    3: (120.0, 60.0, 12.0, 1.0),
    5: (30240.0, 15120.0, 3360.0, 420.0, 30.0, 1.0),
    7: (17297280.0, 8648640.0, 1995840.0, 277200.0, 25200.0, 1512.0, 56.0, 1.0),
    9: (17643225600.0, 8821612800.0, 2075673600.0, 302702400.0, 30270240.0, 2162160.0, 110880.0, 3960.0, 90.0, 1.0),
    13: (64764752532480000.0, 32382376266240000.0, 7771770303897600.0, 1187353796428800.0, 129060195264000.0,
         10559470521600.0, 670442572800.0, 33522128640.0, 1323241920.0, 40840800.0, 960960.0, 16380.0, 182.0, 1.0),
}  # fmt: skip


def _matmul(a: Matrix, b: Matrix) -> Matrix:
    """A small product evaluated lazily, each coefficient summed in order."""
    out = []
    for row in a:
        new = []
        for j in range(len(b[0])):
            total = row[0] * b[0][j]
            for k in range(1, len(b)):
                total = total + row[k] * b[k][j]
            new.append(total)
        out.append(new)
    return out


def _combine(terms: list[tuple[float, Matrix | None]], n: int) -> Matrix:
    """``c0 M0 + c1 M1 + ...`` left to right, with ``None`` for the identity."""
    out: Matrix | None = None
    for c, m in terms:
        cur = [[c * (float(i == j) if m is None else m[i][j]) for j in range(n)] for i in range(n)]
        out = (
            cur
            if out is None
            else [[x + y for x, y in zip(ro, rc, strict=True)] for ro, rc in zip(out, cur, strict=True)]
        )
    assert out is not None  # every call passes terms
    return out


def _add(a: Matrix, b: Matrix) -> Matrix:
    return [[x + y for x, y in zip(ra, rb, strict=True)] for ra, rb in zip(a, b, strict=True)]


def _pade(a: Matrix, degree: int) -> tuple[Matrix, Matrix]:
    """``matrix_exp_pade{3,5,7,9,13}``: the odd and even parts ``U`` and ``V``."""
    n, b = len(a), _B[degree]
    powers = [_matmul(a, a)]  # A^2, A^4, A^6, A^8
    for _ in range({3: 0, 5: 1, 7: 2, 9: 3, 13: 2}[degree]):
        powers.append(_matmul(powers[-1], powers[0]) if len(powers) > 1 else _matmul(powers[0], powers[0]))
    if degree < 13:
        odd = [(b[2 * k + 1], powers[k - 1] if k else None) for k in range(degree // 2, -1, -1)]
        even = [(b[2 * k], powers[k - 1] if k else None) for k in range(degree // 2, -1, -1)]
        return _matmul(a, _combine(odd, n)), _combine(even, n)
    a2, a4, a6 = powers
    v = _combine([(b[13], a6), (b[11], a4), (b[9], a2)], n)
    u = _matmul(a, _add(_matmul(a6, v), _combine([(b[7], a6), (b[5], a4), (b[3], a2), (b[1], None)], n)))
    v = _add(_matmul(a6, _combine([(b[12], a6), (b[10], a4), (b[8], a2)], n)),
             _combine([(b[6], a6), (b[4], a4), (b[2], a2), (b[0], None)], n))  # fmt: skip
    return u, v


def _lu_solve(a: Matrix, rhs: Matrix) -> Matrix:
    """``PartialPivLU(a).solve(rhs)`` for a small ``a``: unblocked LU, then the two triangular solves."""
    n = len(a)
    lu = [row[:] for row in a]
    swaps = []
    for k in range(n):
        row = max(range(k, n), key=lambda i: (abs(lu[i][k]), -i))  # the first largest
        swaps.append(row)
        if lu[row][k] != 0.0:
            lu[k], lu[row] = lu[row], lu[k]
            for i in range(k + 1, n):
                lu[i][k] = lu[i][k] / lu[k][k]
        for i in range(k + 1, n):
            for j in range(k + 1, n):
                lu[i][j] = lu[i][j] - lu[i][k] * lu[k][j]
    x = [row[:] for row in rhs]
    for k, row in enumerate(swaps):
        x[k], x[row] = x[row], x[k]
    for i in range(n):
        for j in range(len(x[0])):
            for r in range(i + 1, n):
                x[r][j] = x[r][j] - x[i][j] * lu[r][i]
    for i in range(n - 1, -1, -1):
        inv = 1.0 / lu[i][i]
        for j in range(len(x[0])):
            x[i][j] = x[i][j] * inv
            for r in range(i):
                x[r][j] = x[r][j] - x[i][j] * lu[r][i]
    return x


def expm(a: Matrix) -> Matrix:
    """``MatrixXd::exp()``: Padé of degree 3 to 13 chosen by the 1-norm, scaling and squaring for degree 13."""
    n = len(a)
    l1 = max(((abs(a[0][j]) + abs(a[2][j])) + (abs(a[1][j]) + abs(a[3][j]))) if n == 4 else
             sum(abs(a[i][j]) for i in range(n)) for j in range(n))  # fmt: skip
    squarings = 0
    for degree, bound in ((3, 1.495585217958292e-2), (5, 2.539398330063230e-1), (7, 9.504178996162932e-1),
                          (9, 2.097847961257068e0)):  # fmt: skip
        if l1 < bound:
            u, v = _pade(a, degree)
            break
    else:
        squarings = max(0, math.frexp(l1 / 5.371920351148152)[1])
        u, v = _pade([[math.ldexp(x, -squarings) for x in row] for row in a], 13)
    result = _lu_solve([[-x + y for x, y in zip(ru, rv, strict=True)] for ru, rv in zip(u, v, strict=True)], _add(u, v))
    for _ in range(squarings):
        result = _matmul(result, result)
    return result
