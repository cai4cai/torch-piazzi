"""``asin``, ``atan2`` and ``log`` correctly rounded, as glibc 2.28 in NiftyMIC's Docker image computes them.

glibc 2.28 still has the IBM Accurate Mathematical Library's slow paths for ``asin`` and ``atan2``, which make them
correctly rounded; later versions dropped them and differ from it in about one result in 1,600 (20,000 arguments
of each, measured in NiftyMIC's image, where these agree on every one). Its ``log`` is IBM's too, correctly rounded
(checked through NiftyReg's matrix logarithm, which calls it). ``sin`` and ``cos`` lost their slow paths in 2.28
already, so :func:`math.sin` and :func:`math.cos` of a glibc of 2.28 or later are NiftyMIC's (they agree on the
same 20,000 arguments each). The values are computed to 60 significant digits with :mod:`decimal` and rounded once
to the nearest double.

``exp`` is not correctly rounded in glibc 2.28 (the IBM library's table method without its slow path, at most 0.500007
ulp), and NiftyMIC's image runs the variant built with FMA instructions (``__exp_fma``, chosen on any CPU with AVX2
and FMA). :func:`exp` emulates that machine code operation by operation, on any device, with glibc's tables, which it
downloads from glibc's repository the first time (``uexp.tbl`` and ``eexp.tbl`` of glibc 2.28, LGPL-2.1). It agrees
with the image's ``exp`` on 200,000 arguments in ``[-400, 0]``, among which glibc 2.39's differs on 450.

``sqrt`` is correctly rounded in C (IEEE 754), on the GPU in :func:`torch.sqrt`, but not always on the CPU, where
PyTorch may call MKL's vector maths, accurate to 1 ulp: :func:`sqrt` corrects it, on any device. Division too is
correctly rounded in C; PyTorch on CUDA multiplies by the reciprocal of a divisor given as a number, and computes
``1 / x`` as ``reciprocal(x)``: :func:`divide` and :func:`reciprocal` divide, on any device.
"""

from __future__ import annotations

import functools
import hashlib
import math
import re
import struct
from decimal import Decimal, localcontext

import torch
from torch import Tensor

_PRECISION = 60


def _atan_small(x: Decimal) -> Decimal:
    """``atan(x)`` for ``abs(x) <= 1``: halve the argument until it is small, then sum the series."""
    halvings = 0
    while abs(x) > Decimal("1e-3"):
        x = x / (1 + (1 + x * x).sqrt())
        halvings += 1
    total, term, n, x2 = Decimal(0), x, 1, x * x
    while term != 0 and abs(term) > Decimal(10) ** (-2 * _PRECISION):
        total += term / n
        term = -term * x2
        n += 2
    return total * (2**halvings)


def _pi() -> Decimal:
    return 4 * _atan_small(Decimal(1))


def _atan(x: Decimal) -> Decimal:
    if abs(x) <= 1:
        return _atan_small(x)
    half_pi = _pi() / 2
    return (half_pi if x > 0 else -half_pi) - _atan_small(1 / x)


def atan2(y: float, x: float) -> float:
    """``atan2(y, x)`` for finite ``x`` and ``y``, correctly rounded."""
    if x == 0 and y == 0:
        return math.atan2(y, x)  # the signed zeros and pi, exact cases
    with localcontext() as context:
        context.prec = _PRECISION + 10
        dy, dx = Decimal(y), Decimal(x)
        if x > 0:
            value = _atan(dy / dx)
        elif x < 0:
            value = _atan(dy / dx) + (_pi() if y >= 0 else -_pi())
        else:
            value = _pi() / 2 if y > 0 else -_pi() / 2
        return float(+value)


def log(x: float) -> float:
    """``log(x)`` for finite ``x > 0``, correctly rounded (glibc 2.28's IBM ``__ieee754_log`` is)."""
    with localcontext() as context:
        context.prec = _PRECISION + 10
        return float(+Decimal(x).ln())


def asin(s: float) -> float:
    """``asin(s)`` for ``abs(s) < 1``, correctly rounded."""
    with localcontext() as context:
        context.prec = _PRECISION + 10
        ds = Decimal(s)
        if ds == 0:
            return s
        return float(+_atan(ds / (1 - ds * ds).sqrt()))


_GLIBC = "https://sourceware.org/git/?p=glibc.git;a=blob_plain;f=sysdeps/ieee754/dbl-64/{};hb=glibc-2.28"
_TABLE_SHA256 = {
    "uexp.tbl": "50f8169a8ffd146064544d8f8964de6071809987a3dd1c0fe84b9bf4d75385ec",
    "eexp.tbl": "79d1b801c1a190bda41f298205d61e210549b385a81462ee9ba4538265c738a2",
}
_H = float.fromhex
_THREE51, _LOG2E, _THREE33 = _H("0x1.8p+52"), _H("0x1.71547652b82fep+0"), _H("0x1.8p+34")
_P3, _P2 = _H("0x1.5555555555a0fp-3"), _H("0x1.00000000004dcp-1")
_LN2_LO, _LN2_HI = _H("0x1.ef35793c76730p-45"), _H("0x1.62e42fefa3800p-1")
_T2, _T3, _T4, _T5 = (
    _H(v) for v in ("0x1.5555555555555p-3", "0x1.5555555555555p-5", "0x1.1111111111111p-7", "0x1.6c16c16c16c17p-10")
)


def _split(a: Tensor) -> tuple[Tensor, Tensor]:
    """Veltkamp's split of float64 ``a`` into two halves of 26 bits, ``a = hi + lo`` exactly."""
    c = 134217729.0 * a  # 2^27 + 1
    hi = c - (c - a)
    return hi, a - hi


def _two_product(a: Tensor, b: Tensor) -> tuple[Tensor, Tensor]:
    """Dekker's product: ``p + e = a b`` exactly, with ``p`` the rounded product."""
    p = a * b
    ah, al = _split(a)
    bh, bl = _split(b)
    return p, ((ah * bh - p) + ah * bl + al * bh) + al * bl


def _two_sum(a: Tensor, b: Tensor) -> tuple[Tensor, Tensor]:
    """Knuth's sum: ``s + e = a + b`` exactly, with ``s`` the rounded sum."""
    s = a + b
    v = s - a
    return s, (a - (s - v)) + (b - v)


def _beyond(x: Tensor, r: Tensor, h: Tensor) -> Tensor:
    """The sign of ``x - (r + h)^2``, exactly, for ``r`` within an ulp of ``sqrt(x)`` and ``h`` half a gap of ``r``.

    ``x - r^2 = (x - p) - e`` with ``p + e = r^2`` (``x - p`` is exact: ``p`` is within a factor of 2 of ``x``),
    ``2 r h`` and ``h^2`` are exact, and the four terms are summed without error but in the last addition, whose
    rounding keeps the sign; the exact value is never 0 (``r + h`` has 54 significant bits) and at least ``h^2``.
    """
    p, e = _two_product(r, r)
    s, e1 = _two_sum(x - p, -e)
    s, e2 = _two_sum(s, -2.0 * r * h)
    s, e3 = _two_sum(s, -(h * h))
    return torch.sign(s + (e1 + e2 + e3))


def sqrt(x: Tensor) -> Tensor:
    """The square root of ``x`` rounded to nearest, as C's ``sqrt`` (and ``sqrtf`` in float32) computes it.

    :func:`torch.sqrt` is within an ulp; the result moves to a neighbouring double where ``x`` lies outside the
    interval of reals whose root rounds to it. Float32 is computed in float64 and rounded, which is exact for a
    square root. Zero, infinite, NaN and negative arguments, and those below ``2^-900`` or above ``2^900`` (where the
    products would underflow or overflow), are left to :func:`torch.sqrt`.
    """
    if x.dtype == torch.float32:
        return sqrt(x.to(torch.float64)).to(torch.float32)
    r = torch.sqrt(x)
    normal = (x > 2.0**-900) & (x < 2.0**900)
    xs = torch.where(normal, x, torch.ones_like(x))
    for _ in range(2):  # at most one step from an ulp away; the second confirms
        rs = torch.where(normal, r, torch.ones_like(r))
        up = torch.nextafter(rs, torch.full_like(rs, math.inf))
        down = torch.nextafter(rs, torch.zeros_like(rs))
        above = _beyond(xs, rs, (up - rs) * 0.5) > 0
        below = _beyond(xs, rs, -((rs - down) * 0.5)) < 0
        r = torch.where(normal & above, up, torch.where(normal & below, down, r))
    return r


def divide(a: Tensor, b: float) -> Tensor:
    """``a / b`` rounded to nearest, as C divides, on any device.

    PyTorch on CUDA divides a tensor by a number by multiplying it by the number's reciprocal, which is not always the
    rounded quotient; here the divisor is a tensor of ``a``'s shape, so that each element is divided.
    """
    return a / torch.full_like(a, b)


def reciprocal(a: Tensor) -> Tensor:
    """``1 / a`` rounded to nearest, as C divides, on any device (``1 / a`` runs :func:`torch.reciprocal`)."""
    return torch.ones_like(a) / a


def _table_text(name: str) -> str:
    from .._data import data_dir, fetch

    def valid(content: bytes) -> bool:
        return hashlib.sha256(content).hexdigest() == _TABLE_SHA256[name]

    return fetch(_GLIBC.format(name), data_dir() / "glibc-2.28" / name, valid).read_text()


@functools.lru_cache
def _tables(device: torch.device) -> tuple[Tensor, Tensor, Tensor]:
    """The tables of glibc 2.28: ``coar`` (712), ``fine`` (1,024) and ``TBL2`` (268), float64 on ``device``."""
    u = _table_text("uexp.tbl")
    big = u[u.index("#ifdef BIG_ENDI") : u.index("#else")]  # the words of each double, high first

    def words(block: str) -> list[float]:
        w = [int(x, 16) for x in re.findall(r"0x([0-9A-Fa-f]{8})", block)]
        return [struct.unpack(">d", struct.pack(">II", w[k], w[k + 1]))[0] for k in range(0, len(w), 2)]

    coar = words(big[big.index("coar") : big.index("fine")])
    fine = words(big[big.index("fine") :])
    e = _table_text("eexp.tbl")
    e = e[e.index("TBL2[268]") :]
    tbl2 = [float.fromhex(x) for x in re.findall(r"-?0x[0-9a-f.]+p[-+]\d+", e[: e.index("};")])]
    assert (len(coar), len(fine), len(tbl2)) == (712, 1024, 268)

    def as_tensor(values: list[float]) -> Tensor:
        return torch.tensor(values, dtype=torch.float64, device=device)

    return as_tensor(coar), as_tensor(fine), as_tensor(tbl2)


def exp(x: Tensor) -> Tensor:
    """``exp`` of float64 ``x`` as glibc 2.28's ``__exp_fma`` computes it, for ``-708 <= x <= 708`` (any shape)."""
    from ._numpy_blas import fma

    coar, fine, tbl2 = _tables(x.device)
    x = x.to(torch.float64)
    bits = x.view(torch.int64)
    m = bits >> 32  # the high word, signed
    n = m & 0x7FFFFFFF
    if bool((n > 0x40862001).any()):
        raise ValueError("exp: an argument beyond 708 in magnitude")
    one = torch.ones_like(x)
    # n <= 0x3e2fffff: 1 + x
    out = x + 1.0
    # n <= 0x3ecfffff: fma(fma(x, 1/2, 1), x, 1)
    out = torch.where(n > 0x3E2FFFFF, fma(fma(x, 0.5 * one, one), x, one), out)
    # n <= 0x3f862e41: the polynomial
    t = x * x
    a = fma(t, _T5 * one, fma(x, _T4 * one, _T3 * one))
    b = fma(x, _T2 * one, 0.5 * one)
    out = torch.where(n > 0x3ECFFFFF, (fma(b, t, a * (t * t)) + x) + 1.0, out)
    # n <= 0x3ff0a2b1: the multiple of 2^-6 nearest x, from TBL2
    k = (n >> 20).clamp(min=0x3F8, max=0x40B)
    j = ((((0x100000 | (m & 0xFFFFF)) >> (0x40C - k)) - 1) & ~1) + torch.where(m < 0, 134, 0)
    j = j.clamp(0, 266)
    z = x - tbl2[j]
    t = z * z
    a = fma(t, _T5 * one, fma(z, _T4 * one, _T3 * one))
    b = fma(z, _T2 * one, 0.5 * one)
    r = fma(b, t, a * (t * t)) + z
    out = torch.where(n > 0x3F862E41, fma(tbl2[j + 1], r, tbl2[j + 1]), out)
    # n <= 0x40862001: x = bexp ln 2 + base + del, with coar and fine
    y = fma(x, _LOG2E * one, _THREE51 * one)
    bexp = y - _THREE51
    low = ((y.view(torch.int64) & 0xFFFFFFFF) ^ 0x80000000) - 0x80000000  # the low word, signed
    binexp = (((low + 1023) << 20) & 0xFFFFFFFF) << 32
    t = fma(-bexp, _LN2_HI * one, x)
    y2 = t + _THREE33
    base = y2 - _THREE33
    low2 = ((y2.view(torch.int64) & 0xFFFFFFFF) ^ 0x80000000) - 0x80000000
    i = (((low2 >> 8) & ~1) + 356).clamp(0, 710)
    jj = (low2 & 511) << 1
    dl = fma(-bexp, _LN2_LO * one, t - base)
    eps = fma(dl * dl, fma(dl, _P3 * one, _P2 * one), dl)
    al = coar[i] * fine[jj]
    bet = fma(coar[i + 1], fine[jj + 1], fma(coar[i], fine[jj + 1], fine[jj] * coar[i + 1]))
    rem = fma(eps, al, fma(bet, eps, bet))
    big_out = (rem + al) * binexp.view(torch.float64)
    return torch.where(n > 0x3FF0A2B1, big_out, out)
