"""ITK 4.13's geometry arithmetic, to the last bit: index and world coordinates, matrix inverses and rounding.

Pixels of a slice that lie exactly on a voxel centre or half-way between two voxels of the volume (as the axial
slices do, since the reconstruction grid is built from the axial stack) are kept or dropped by tests such as
``RoundHalfIntegerUp(ci) >= 0`` and ``ci <= n - 0.5``, so the continuous index ``ci`` must be the one ITK computes,
not just a close one. That needs ITK's inverse matrices, which ``vnl_matrix_inverse`` computes by LINPACK's SVD
(``dsvdc``), ITK's order of operations in each transform, and the SSE2 rounding functions that NiftyMIC's build of
ITK uses (``ITK_COMPILER_SUPPORTS_SSE2_64``). Sums are written as separate tensor operations, so that no backend
fuses them into a fused multiply-add.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import Tensor

from ._image import Image

F64 = torch.float64


# --- BLAS level 1, as v3p/netlib translates it (only unit strides are used here) ---------------------------------


def _dnrm2(x: list[float]) -> float:
    """``dnrm2_``: the scaled sum of squares."""
    n = len(x)
    if n < 1:
        return 0.0
    if n == 1:
        return abs(x[0])
    scale = 0.0
    ssq = 1.0
    for v in x:
        if v != 0.0:
            absxi = abs(v)
            if scale < absxi:
                d = scale / absxi
                ssq = ssq * (d * d) + 1.0
                scale = absxi
            else:
                d = absxi / scale
                ssq += d * d
    return scale * math.sqrt(ssq)


def _ddot(x: list[float], y: list[float]) -> float:
    """``ddot_`` with unit strides: a remainder loop of ``n % 5`` terms, then groups of five."""
    n = len(x)
    dtemp = 0.0
    if n <= 0:
        return 0.0
    m = n % 5
    for i in range(m):
        dtemp += x[i] * y[i]
    for i in range(m, n, 5):
        dtemp = (
            dtemp + x[i] * y[i] + x[i + 1] * y[i + 1] + x[i + 2] * y[i + 2] + x[i + 3] * y[i + 3] + x[i + 4] * y[i + 4]
        )
    return dtemp


def _sign(a: float, b: float) -> float:
    """f2c's ``d_sign``: ``|a|`` with the sign of ``b``, where ``b = -0.0`` counts as positive."""
    x = a if a >= 0 else -a
    return x if b >= 0 else -x


def _drotg(da: float, db: float) -> tuple[float, float, float, float]:
    """``drotg_``: returns ``(r, z, c, s)``."""
    roe = da if abs(da) > abs(db) else db
    scale = abs(da) + abs(db)
    if scale == 0.0:
        return 0.0, 0.0, 1.0, 0.0
    d1 = da / scale
    d2 = db / scale
    r = scale * math.sqrt(d1 * d1 + d2 * d2)
    r = _sign(1.0, roe) * r
    c = da / r
    s = db / r
    z = 1.0
    if abs(da) > abs(db):
        z = s
    if abs(db) >= abs(da) and c != 0.0:
        z = 1.0 / c
    return r, z, c, s


# --- LINPACK dsvdc ----------------------------------------------------------------------------------------------


def _dsvdc(a: list[list[float]], job: int = 21) -> tuple[list[float], list[list[float]], list[list[float]]]:
    """``dsvdc_`` of the ``n`` by ``p`` matrix ``a`` (row lists), as vnl_svd calls it (``job = 21``).

    The arrays are indexed from 1 as in the Fortran, ``x[i][j]`` being ``x(i, j)``.

    Returns:
        tuple: ``s`` (the ``min(n + 1, p)`` singular values, signed), ``u`` (``n`` by ``p``) and ``v``
        (``p`` by ``p``), as lists indexed from 0.
    """
    n = len(a)
    p = len(a[0])
    x = [[0.0] * (p + 1)] + [[0.0] + [float(v) for v in row] for row in a]
    s = [0.0] * (p + 2)
    e = [0.0] * (p + 2)
    u = [[0.0] * (p + 1) for _ in range(n + 1)]
    v = [[0.0] * (p + 1) for _ in range(p + 1)]
    work = [0.0] * (n + 1)

    def col(m: list[list[float]], j: int, lo: int, hi: int) -> list[float]:
        return [m[i][j] for i in range(lo, hi + 1)]

    def axpy_col(m: list[list[float]], j: int, lo: int, hi: int, t: float, src: list[float]) -> None:
        # daxpy_: dy += da * dx (returns at once when da == 0)
        if hi < lo or t == 0.0:
            return
        for k, i in enumerate(range(lo, hi + 1)):
            m[i][j] += t * src[k]

    def scal_col(m: list[list[float]], j: int, lo: int, hi: int, t: float) -> None:
        for i in range(lo, hi + 1):
            m[i][j] = t * m[i][j]

    def rot_cols(m: list[list[float]], rows: int, j1: int, j2: int, c: float, sn: float) -> None:
        for i in range(1, rows + 1):
            dtemp = c * m[i][j1] + sn * m[i][j2]
            m[i][j2] = c * m[i][j2] - sn * m[i][j1]
            m[i][j1] = dtemp

    maxit = 1000
    jobu = job % 100 // 10
    ncu = n
    if jobu > 1:
        ncu = min(n, p)
    wantu = jobu != 0
    wantv = job % 10 != 0
    nct = min(n - 1, p)
    nrt = max(0, min(p - 2, n))
    lu = max(nct, nrt)
    for l in range(1, lu + 1):  # noqa: E741  (the Fortran's name)
        lp1 = l + 1
        if l <= nct:
            s[l] = _dnrm2(col(x, l, l, n))
            if s[l] != 0.0:
                if x[l][l] != 0.0:
                    s[l] = _sign(s[l], x[l][l])
                scal_col(x, l, l, n, 1.0 / s[l])
                x[l][l] += 1.0
            s[l] = -s[l]
        if p >= lp1:
            for j in range(lp1, p + 1):
                if l <= nct and s[l] != 0.0:
                    t = -_ddot(col(x, l, l, n), col(x, j, l, n)) / x[l][l]
                    axpy_col(x, j, l, n, t, col(x, l, l, n))
                e[j] = x[l][j]
        if wantu and l <= nct:
            for i in range(l, n + 1):
                u[i][l] = x[i][l]
        if l > nrt:
            continue
        e[l] = _dnrm2(e[lp1 : p + 1])
        if e[l] != 0.0:
            if e[lp1] != 0.0:
                e[l] = _sign(e[l], e[lp1])
            d = 1.0 / e[l]
            for i in range(lp1, p + 1):
                e[i] = d * e[i]
            e[lp1] += 1.0
        e[l] = -e[l]
        if lp1 <= n and e[l] != 0.0:
            for i in range(lp1, n + 1):
                work[i] = 0.0
            for j in range(lp1, p + 1):
                if e[j] != 0.0:
                    src = col(x, j, lp1, n)
                    for k, i in enumerate(range(lp1, n + 1)):
                        work[i] += e[j] * src[k]
            for j in range(lp1, p + 1):
                axpy_col(x, j, lp1, n, -e[j] / e[lp1], work[lp1 : n + 1])
        if wantv:
            for i in range(lp1, p + 1):
                v[i][l] = e[i]

    m = min(p, n + 1)
    nctp1 = nct + 1
    nrtp1 = nrt + 1
    if nct < p:
        s[nctp1] = x[nctp1][nctp1]
    if n < m:
        s[m] = 0.0
    if nrtp1 < m:
        e[nrtp1] = x[nrtp1][m]
    e[m] = 0.0
    if wantu:
        for j in range(nctp1, ncu + 1):
            for i in range(1, n + 1):
                u[i][j] = 0.0
            u[j][j] = 1.0
        for ll in range(1, nct + 1):
            l = nct - ll + 1  # noqa: E741
            if s[l] != 0.0:
                lp1 = l + 1
                for j in range(lp1, ncu + 1):
                    t = -_ddot(col(u, l, l, n), col(u, j, l, n)) / u[l][l]
                    axpy_col(u, j, l, n, t, col(u, l, l, n))
                scal_col(u, l, l, n, -1.0)
                u[l][l] += 1.0
                for i in range(1, l):
                    u[i][l] = 0.0
            else:
                for i in range(1, n + 1):
                    u[i][l] = 0.0
                u[l][l] = 1.0
    if wantv:
        for ll in range(1, p + 1):
            l = p - ll + 1  # noqa: E741
            lp1 = l + 1
            if l <= nrt and e[l] != 0.0:
                for j in range(lp1, p + 1):
                    t = -_ddot(col(v, l, lp1, p), col(v, j, lp1, p)) / v[lp1][l]
                    axpy_col(v, j, lp1, p, t, col(v, l, lp1, p))
            for i in range(1, p + 1):
                v[i][l] = 0.0
            v[l][l] = 1.0

    mm = m
    it = 0
    while m != 0:
        if it >= maxit:
            raise RuntimeError("dsvdc: no convergence")
        # find l: the largest index with a negligible e[l]
        l = 0  # noqa: E741
        for ll in range(1, m + 1):
            l = m - ll  # noqa: E741
            if l == 0:
                break
            test = abs(s[l]) + abs(s[l + 1])
            ztest = test + abs(e[l])
            if ztest == test:
                e[l] = 0.0
                break
        if l == m - 1:
            kase = 4
        else:
            lp1 = l + 1
            mp1 = m + 1
            ls = l
            for lls in range(lp1, mp1 + 1):
                ls = m - lls + lp1
                if ls == l:
                    break
                test = 0.0
                if ls != m:
                    test += abs(e[ls])
                if ls != l + 1:
                    test += abs(e[ls - 1])
                ztest = test + abs(s[ls])
                if ztest == test:
                    s[ls] = 0.0
                    break
            if ls == l:
                kase = 3
            elif ls == m:
                kase = 1
            else:
                kase = 2
                l = ls  # noqa: E741
        l += 1  # noqa: E741
        if kase == 1:  # deflate negligible s(m)
            mm1 = m - 1
            f = e[m - 1]
            e[m - 1] = 0.0
            for kk in range(l, mm1 + 1):
                k = mm1 - kk + l
                t1, _, cs, sn = _drotg(s[k], f)
                s[k] = t1
                if k != l:
                    f = -sn * e[k - 1]
                    e[k - 1] = cs * e[k - 1]
                if wantv:
                    rot_cols(v, p, k, m, cs, sn)
        elif kase == 2:  # split at negligible s(l)
            f = e[l - 1]
            e[l - 1] = 0.0
            for k in range(l, m + 1):
                t1, _, cs, sn = _drotg(s[k], f)
                s[k] = t1
                f = -sn * e[k]
                e[k] = cs * e[k]
                if wantu:
                    rot_cols(u, n, k, l - 1, cs, sn)
        elif kase == 3:  # one QR step
            scale = max(abs(s[m]), abs(s[m - 1]), abs(e[m - 1]), abs(s[l]), abs(e[l]))
            sm = s[m] / scale
            smm1 = s[m - 1] / scale
            emm1 = e[m - 1] / scale
            sl = s[l] / scale
            el = e[l] / scale
            b = ((smm1 + sm) * (smm1 - sm) + emm1 * emm1) / 2.0
            c = (sm * emm1) * (sm * emm1)
            shift = 0.0
            if not (b == 0.0 and c == 0.0):
                shift = math.sqrt(b * b + c)
                if b < 0.0:
                    shift = -shift
                shift = c / (b + shift)
            f = (sl + sm) * (sl - sm) + shift
            g = sl * el
            mm1 = m - 1
            for k in range(l, mm1 + 1):
                f, g, cs, sn = _drotg(f, g)
                if k != l:
                    e[k - 1] = f
                f = cs * s[k] + sn * e[k]
                e[k] = cs * e[k] - sn * s[k]
                g = sn * s[k + 1]
                s[k + 1] = cs * s[k + 1]
                if wantv:
                    rot_cols(v, p, k, k + 1, cs, sn)
                f, g, cs, sn = _drotg(f, g)
                s[k] = f
                f = cs * e[k] + sn * s[k + 1]
                s[k + 1] = -sn * e[k] + cs * s[k + 1]
                g = sn * e[k + 1]
                e[k + 1] = cs * e[k + 1]
                if wantu and k < n:
                    rot_cols(u, n, k, k + 1, cs, sn)
            e[m - 1] = f
            it += 1
        else:  # kase 4: convergence of s(l)
            if s[l] < 0.0:
                s[l] = -s[l]
                if wantv:
                    for i in range(1, p + 1):
                        v[i][l] = -1.0 * v[i][l]
            while l != mm and s[l] < s[l + 1]:
                s[l], s[l + 1] = s[l + 1], s[l]
                if wantv and l < p:
                    for i in range(1, p + 1):
                        v[i][l], v[i][l + 1] = v[i][l + 1], v[i][l]
                if wantu and l < n:
                    for i in range(1, n + 1):
                        u[i][l], u[i][l + 1] = u[i][l + 1], u[i][l]
                l += 1  # noqa: E741
            it = 0
            m -= 1
    count = min(n + 1, p)
    return (
        [s[j] for j in range(1, count + 1)],
        [[u[i][j] for j in range(1, p + 1)] for i in range(1, n + 1)],
        [[v[i][j] for j in range(1, p + 1)] for i in range(1, p + 1)],
    )


def _vnl_multiply(a: list[list[float]], b: list[list[float]]) -> list[list[float]]:
    """``vnl_matrix * vnl_matrix``: ``sum = 0; sum += a[i][j] * b[j][k]`` in order."""
    out = []
    for i in range(len(a)):
        row = []
        for k in range(len(b[0])):
            total = 0.0
            for j in range(len(b)):
                total += a[i][j] * b[j][k]
            row.append(total)
        out.append(row)
    return out


def vnl_matrix_inverse(m: list[list[float]]) -> list[list[float]]:
    """``vnl_matrix_inverse<double>(m)``, as ``itk::Matrix::GetInverse`` returns it: ``V W^-1 U^T`` from ``dsvdc``."""
    s, u, v = _dsvdc(m)
    w = [abs(x) for x in s]
    winv = [[0.0] * len(w) for _ in w]
    for k, weight in enumerate(w):
        winv[k][k] = 0.0 if abs(weight) <= 0.0 else 1.0 / weight
    ut = [list(r) for r in zip(*u, strict=True)]
    return _vnl_multiply(_vnl_multiply(v, winv), ut)


# --- rounding of NiftyMIC's ITK build (SSE2) --------------------------------------------------------------------


def round_half_integer_up(x: Tensor) -> Tensor:
    """``Math::RoundHalfIntegerUp<long>``: ``_mm_cvtsd_si64(2 x + 0.5) >> 1`` (round to even, then floor-halve)."""
    return torch.div(torch.round(x + x + 0.5), 2, rounding_mode="floor")


def floor(x: Tensor) -> Tensor:
    """``Math::Floor<long>``: ``_mm_cvtsd_si64(2 x - 0.5) >> 1``."""
    return torch.div(torch.round(x + x - 0.5), 2, rounding_mode="floor")


# --- sequential sums --------------------------------------------------------------------------------------------


def matvec(m: Tensor, v: Tensor) -> Tensor:
    """``itk::Matrix * Vector`` for vectors of shape ``(..., 3)``: ``sum = 0; sum += m[r][c] * v[c]`` in order."""
    rows = []
    for r in range(3):
        total = 0.0 + m[..., r, 0] * v[..., 0]
        total = total + m[..., r, 1] * v[..., 1]
        total = total + m[..., r, 2] * v[..., 2]
        rows.append(total)
    return torch.stack(rows, -1)


@dataclass
class ItkGeometry:
    """An image's ``m_IndexToPhysicalPoint`` (``D S``), ``m_PhysicalPointToIndex`` (its vnl inverse) and origin."""

    origin: Tensor  # (3,)
    index_to_physical: Tensor  # (3, 3)
    physical_to_index: Tensor  # (3, 3)

    @staticmethod
    def of(image: Image) -> ItkGeometry:
        """``ImageBase::ComputeIndexToPhysicalPointMatrices``."""
        d = image.direction.to(F64).cpu().tolist()
        sp = image.spacing.to(F64).cpu().tolist()
        m = [[d[i][j] * sp[j] for j in range(3)] for i in range(3)]  # D * diag(s): the other terms are exact zeros
        inv = vnl_matrix_inverse(m)
        device = image.data.device
        return ItkGeometry(
            image.origin.to(F64),
            torch.tensor(m, dtype=F64, device=device),
            torch.tensor(inv, dtype=F64, device=device),
        )

    def index_to_point(self, index: Tensor) -> Tensor:
        """``TransformIndexToPhysicalPoint`` of indices ``(..., 3)`` (x, y, z): ``((o + m2 k) + m1 j) + m0 i``."""
        m = self.index_to_physical
        p = self.origin.expand(index.shape)
        for c in (2, 1, 0):
            p = p + m[:, c] * index[..., c : c + 1]
        return p

    def continuous_index_to_point(self, ci: Tensor) -> Tensor:
        """``TransformContinuousIndexToPhysicalPoint``: ``o + M ci``."""
        return self.origin + matvec(self.index_to_physical, ci)

    def point_to_continuous_index(self, p: Tensor) -> Tensor:
        """``TransformPhysicalPointToContinuousIndex``: ``M^-1 (p - o)``."""
        return matvec(self.physical_to_index, p - self.origin)
