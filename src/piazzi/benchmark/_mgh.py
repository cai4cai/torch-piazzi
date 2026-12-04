"""The Moré-Garbow-Hillstrom test problems.

The 35 least-squares problems of Moré, Garbow and Hillstrom, *Testing unconstrained optimization software* (ACM
Transactions on Mathematical Software 7, 1981), as ``"mgh.pb<number>"`` with the numbering of the paper. The
residuals, the starting points (``x0``, ``10 x0`` and ``100 x0``) and the minima are those of the paper. Problem 1,
Rosenbrock, is an alias of ``"scipy.rosen"``. A problem with a variable size has parameters, as in the paper: ``m``
(the number of residuals) and ``n`` (the number of parameters), with the defaults of its tables.

Ten of the problems also have the bounds that D. M. Gay added in "A Trust Region Approach to Linearly Constrained
Optimization" (Lecture Notes in Mathematics 1066, Springer, 1984), for ``get_problem(name, bounded=True)``: 3, 4, 5, 7,
9, 11, 12, 14, 16 and 18 (Powell badly scaled, Brown badly scaled, Beale, helical valley, Gaussian, Gulf, Box
three-dimensional, Wood, Brown and Dennis, Biggs EXP6). The bounds are Gay's. The constrained optimal values are those
of Ceres Solver's ``examples/more_garbow_hillstrom.cc`` (from http://www.mat.univie.ac.at/~neum/glopt/bounds.html),
which counts a problem as solved at 4 correct digits and tries three starting points per problem, ``10**trial * x0``,
projected onto the bounds. Gay's table (A.II of the paper) agrees with them, except that it has other sizes of two
problems: Box three-dimensional with 10 residuals (1.14348e-4) and Gulf with 99 (5.12169); Ceres's values are those of
the 3-residual versions, which are the defaults here, and Gay's are known for ``m=10`` and ``m=99``.

The paper's ``f`` is ``|r|^2``; ``optimal_cost`` is half of it, like the cost of the solvers. The paper prints most
minima to six digits, which bounds the digits that ``log_relative_error`` can count. The Gulf function is printed
with a garbled term in the paper, and Ceres Solver reads it differently: see :func:`gulf`.

Ceres Solver - A fast non-linear least squares minimizer
Copyright 2015 Google Inc. All rights reserved.
http://ceres-solver.org/

Redistribution and use in source and binary forms, with or without modification, are
permitted provided that the following conditions are met:

* Redistributions of source code must retain the above copyright notice, this list of
  conditions and the following disclaimer.
* Redistributions in binary form must reproduce the above copyright notice, this list of
  conditions and the following disclaimer in the documentation and/or other materials
  provided with the distribution.
* Neither the name of Google Inc. nor the names of its contributors may be used to endorse
  or promote products derived from this software without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" AND ANY EXPRESS
OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED WARRANTIES OF
MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE
COPYRIGHT OWNER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL,
EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE
GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED
AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING
NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED
OF THE POSSIBILITY OF SUCH DAMAGE.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, field
from functools import partial

import torch
from torch import Tensor

from ._problem import BenchmarkProblem, Builder

REFERENCE = "Moré, Garbow and Hillstrom, Testing unconstrained optimization software, ACM Trans. Math. Softw. 7 (1981)"
BOUNDS_REFERENCE = (
    "the bounds are Gay's (1984); the constrained optimum is that of Ceres Solver's examples/more_garbow_hillstrom.cc "
    "(3 residuals for Box three-dimensional and Gulf), and of Gay's table A.II for his own sizes"
)

Fun = Callable[[Tensor], Tensor]


def _i(x: Tensor, start: int, stop: int) -> Tensor:
    """``start, ..., stop - 1`` in the dtype and on the device of ``x``."""
    return torch.arange(start, stop, dtype=x.dtype, device=x.device)


def _pad(x: Tensor, left: int, right: int) -> Tensor:
    return torch.nn.functional.pad(x, (left, right))


# ---- the residuals, from the definitions of the paper (the numbers are the paper's) ------------------------------


def freudenstein_roth(x: Tensor) -> Tensor:
    return torch.stack([-13 + x[0] + ((5 - x[1]) * x[1] - 2) * x[1], -29 + x[0] + ((x[1] + 1) * x[1] - 14) * x[1]])


def powell_badly_scaled(x: Tensor) -> Tensor:
    return torch.stack([10000.0 * x[0] * x[1] - 1.0, torch.exp(-x[0]) + torch.exp(-x[1]) - 1.0001])


def brown_badly_scaled(x: Tensor) -> Tensor:
    return torch.stack([x[0] - 1000000.0, x[1] - 0.000002, x[0] * x[1] - 2.0])


def beale(x: Tensor) -> Tensor:
    y = x.new_tensor([1.5, 2.25, 2.625])
    return y - x[0] * (1 - x[1] ** _i(x, 1, 4))


def jennrich_sampson(m: int) -> Fun:
    def fun(x: Tensor) -> Tensor:
        i = _i(x, 1, m + 1)
        return 2 + 2 * i - (torch.exp(i * x[0]) + torch.exp(i * x[1]))

    return fun


def helical_valley(x: Tensor) -> Tensor:
    # theta = arctan(x2 / x1) / (2 pi), plus 1/2 where x1 < 0, as in the paper. On x1 = 0 the paper does not define it:
    # it is the limit from x1 > 0, 1/4 times the sign of x2. The quotient uses a safe denominator there, so that the
    # branch that is not taken does not put a NaN in the gradient.
    on_axis = x[0] == 0
    q = x[1] / torch.where(on_axis, torch.ones_like(x[0]), x[0])
    theta = torch.atan(q) / (2 * math.pi) + torch.where(x[0] < 0, torch.full_like(x[0], 0.5), torch.zeros_like(x[0]))
    theta = torch.where(
        on_axis, torch.where(x[1] >= 0, torch.full_like(x[0], 0.25), torch.full_like(x[0], -0.25)), theta
    )
    return torch.stack([10 * (x[2] - 10 * theta), 10 * (torch.sqrt(x[0] ** 2 + x[1] ** 2) - 1), x[2]])


BARD_Y = (0.14, 0.18, 0.22, 0.25, 0.29, 0.32, 0.35, 0.39, 0.37, 0.58, 0.73, 0.96, 1.34, 2.10, 4.39)


def bard(x: Tensor) -> Tensor:
    u = _i(x, 1, 16)
    v = 16 - u
    w = torch.minimum(u, v)
    return x.new_tensor(BARD_Y) - (x[0] + u / (v * x[1] + w * x[2]))


GAUSSIAN_Y = (0.0009, 0.0044, 0.0175, 0.0540, 0.1295, 0.2420, 0.3521, 0.3989)  # i = 1, ..., 8: then symmetric


def gaussian(x: Tensor) -> Tensor:
    y = x.new_tensor([*GAUSSIAN_Y, *GAUSSIAN_Y[-2::-1]])
    t = (8 - _i(x, 1, 16)) / 2
    return x[0] * torch.exp(-x[1] * (t - x[2]) ** 2 / 2) - y


MEYER_Y = (34780, 28610, 23650, 19630, 16370, 13720, 11540, 9744, 8261, 7030, 6005, 5147, 4427, 3820, 3307, 2872)


def meyer(x: Tensor) -> Tensor:
    t = 45 + 5 * _i(x, 1, 17)
    return x[0] * torch.exp(x[1] / (t + x[2])) - x.new_tensor(MEYER_Y)


def gulf(m: int) -> Fun:
    """The Gulf research and development function, with an interpretation of the paper that differs from Ceres's.

    The paper prints the numerator of the exponent as ``|y_i m i x_2|^x_3``, where the minus sign between ``y_i`` and
    the rest is garbled. Ceres Solver reads it as a product, ``|y_i * m * i * x_2|^x_3`` (with m = 100), which has no
    zero. Here it is ``|y_i - x_2|^x_3``: the paper says that ``f = 0`` at (50, 25, 1.5), and only this form does
    that, and it is also the form of the other implementations of the function that I know of. The constrained optima
    of Gay and Ceres, 5.12169 for 99 residuals and 5.8281431e-5 for 3, are those of this form.
    """

    def fun(x: Tensor) -> Tensor:
        t = _i(x, 1, m + 1) / 100
        y = 25 + (-50 * torch.log(t)) ** (2 / 3)
        return torch.exp(-((y - x[1]).abs() ** x[2]) / x[0]) - t

    return fun


def box_3d(m: int) -> Fun:
    def fun(x: Tensor) -> Tensor:
        t = 0.1 * _i(x, 1, m + 1)
        return torch.exp(-t * x[0]) - torch.exp(-t * x[1]) - x[2] * (torch.exp(-t) - torch.exp(-10 * t))

    return fun


def powell_singular(x: Tensor) -> Tensor:
    return torch.stack(
        [x[0] + 10 * x[1], math.sqrt(5) * (x[2] - x[3]), (x[1] - 2 * x[2]) ** 2, math.sqrt(10) * (x[0] - x[3]) ** 2]
    )


def wood(x: Tensor) -> Tensor:
    return torch.stack(
        [
            10 * (x[1] - x[0] ** 2),
            1 - x[0],
            math.sqrt(90) * (x[3] - x[2] ** 2),
            1 - x[2],
            math.sqrt(10) * (x[1] + x[3] - 2),
            (x[1] - x[3]) / math.sqrt(10),
        ]
    )


KOWALIK_Y = (0.1957, 0.1947, 0.1735, 0.1600, 0.0844, 0.0627, 0.0456, 0.0342, 0.0323, 0.0235, 0.0246)
KOWALIK_U = (4.0, 2.0, 1.0, 0.5, 0.25, 0.1670, 0.1250, 0.1000, 0.0833, 0.0714, 0.0625)


def kowalik_osborne(x: Tensor) -> Tensor:
    u = x.new_tensor(KOWALIK_U)
    return x.new_tensor(KOWALIK_Y) - x[0] * (u**2 + u * x[1]) / (u**2 + u * x[2] + x[3])


def brown_dennis(m: int) -> Fun:
    def fun(x: Tensor) -> Tensor:
        t = _i(x, 1, m + 1) / 5
        return (x[0] + t * x[1] - torch.exp(t)) ** 2 + (x[2] + x[3] * torch.sin(t) - torch.cos(t)) ** 2

    return fun


OSBORNE1_Y = (
    0.844, 0.908, 0.932, 0.936, 0.925, 0.908, 0.881, 0.850, 0.818, 0.784, 0.751, 0.718, 0.685, 0.658, 0.628, 0.603,
    0.580, 0.558, 0.538, 0.522, 0.506, 0.490, 0.478, 0.467, 0.457, 0.448, 0.438, 0.431, 0.424, 0.420, 0.414, 0.411,
    0.406,
)  # fmt: skip


def osborne_1(x: Tensor) -> Tensor:
    t = 10 * _i(x, 0, 33)
    return x.new_tensor(OSBORNE1_Y) - (x[0] + x[1] * torch.exp(-t * x[3]) + x[2] * torch.exp(-t * x[4]))


def biggs_exp6(m: int) -> Fun:
    def fun(x: Tensor) -> Tensor:
        t = 0.1 * _i(x, 1, m + 1)
        y = torch.exp(-t) - 5 * torch.exp(-10 * t) + 3 * torch.exp(-4 * t)
        return x[2] * torch.exp(-t * x[0]) - x[3] * torch.exp(-t * x[1]) + x[5] * torch.exp(-t * x[4]) - y

    return fun


OSBORNE2_Y = (
    1.366, 1.191, 1.112, 1.013, 0.991, 0.885, 0.831, 0.847, 0.786, 0.725, 0.746, 0.679, 0.608, 0.655, 0.616, 0.606,
    0.602, 0.626, 0.651, 0.724, 0.649, 0.649, 0.694, 0.644, 0.624, 0.661, 0.612, 0.558, 0.533, 0.495, 0.500, 0.423,
    0.395, 0.375, 0.372, 0.391, 0.396, 0.405, 0.428, 0.429, 0.523, 0.562, 0.607, 0.653, 0.672, 0.708, 0.633, 0.668,
    0.645, 0.632, 0.591, 0.559, 0.597, 0.625, 0.739, 0.710, 0.729, 0.720, 0.636, 0.581, 0.428, 0.292, 0.162, 0.098,
    0.054,
)  # fmt: skip


def osborne_2(x: Tensor) -> Tensor:
    t = _i(x, 0, 65) / 10
    model = (
        x[0] * torch.exp(-t * x[4])
        + x[1] * torch.exp(-((t - x[8]) ** 2) * x[5])
        + x[2] * torch.exp(-((t - x[9]) ** 2) * x[6])
        + x[3] * torch.exp(-((t - x[10]) ** 2) * x[7])
    )
    return x.new_tensor(OSBORNE2_Y) - model


def watson(n: int) -> Fun:
    def fun(x: Tensor) -> Tensor:
        t = _i(x, 1, 30) / 29
        power = t[:, None] ** _i(x, 0, n)  # t_i^(j-1), j = 1, ..., n
        derivative = (power[:, : n - 1] * _i(x, 1, n)) @ x[1:]  # sum of (j - 1) x_j t_i^(j-2), j = 2, ..., n
        r = derivative - (power @ x) ** 2 - 1
        return torch.cat([r, x[:1], (x[1] - x[0] ** 2 - 1)[None]])

    return fun


def extended_rosenbrock(x: Tensor) -> Tensor:
    pairs = x.reshape(-1, 2)
    return torch.stack([10 * (pairs[:, 1] - pairs[:, 0] ** 2), 1 - pairs[:, 0]], 1).reshape(-1)


def extended_powell_singular(x: Tensor) -> Tensor:
    q = x.reshape(-1, 4)
    r = [q[:, 0] + 10 * q[:, 1], math.sqrt(5) * (q[:, 2] - q[:, 3]), (q[:, 1] - 2 * q[:, 2]) ** 2]
    return torch.stack([*r, math.sqrt(10) * (q[:, 0] - q[:, 3]) ** 2], 1).reshape(-1)


PENALTY_A = 1e-5


def penalty_1(x: Tensor) -> Tensor:
    return torch.cat([math.sqrt(PENALTY_A) * (x - 1), ((x**2).sum() - 0.25)[None]])


def penalty_2(x: Tensor) -> Tensor:
    n = x.numel()
    a = math.sqrt(PENALTY_A)
    i = _i(x, 2, n + 1)
    y = torch.exp(i / 10) + torch.exp((i - 1) / 10)
    middle = a * (torch.exp(x[1:] / 10) + torch.exp(x[:-1] / 10) - y)
    tail = a * (torch.exp(x[1:] / 10) - math.exp(-0.1))
    last = ((n - _i(x, 0, n)) * x**2).sum() - 1  # sum of (n - j + 1) x_j^2
    return torch.cat([(x[0] - 0.2)[None], middle, tail, last[None]])


def variably_dimensioned(x: Tensor) -> Tensor:
    s = (_i(x, 1, x.numel() + 1) * (x - 1)).sum()
    return torch.cat([x - 1, s[None], (s**2)[None]])


def trigonometric(x: Tensor) -> Tensor:
    n = x.numel()
    return n - torch.cos(x).sum() + _i(x, 1, n + 1) * (1 - torch.cos(x)) - torch.sin(x)


def brown_almost_linear(x: Tensor) -> Tensor:
    n = x.numel()
    return torch.cat([x[:-1] + x.sum() - (n + 1), (x.prod() - 1)[None]])


def discrete_boundary_value(x: Tensor) -> Tensor:
    n = x.numel()
    h = 1 / (n + 1)
    t = h * _i(x, 1, n + 1)
    padded = _pad(x, 1, 1)
    return 2 * x - padded[:-2] - padded[2:] + h**2 * (x + t + 1) ** 3 / 2


def discrete_integral_equation(x: Tensor) -> Tensor:
    n = x.numel()
    h = 1 / (n + 1)
    t = h * _i(x, 1, n + 1)
    cube = (x + t + 1) ** 3
    below = torch.cumsum(t * cube, 0)  # sum over j <= i of t_j (x_j + t_j + 1)^3
    b = (1 - t) * cube
    above = b.sum() - torch.cumsum(b, 0)  # sum over j > i of (1 - t_j) (x_j + t_j + 1)^3
    return x + h * ((1 - t) * below + t * above) / 2


def broyden_tridiagonal(x: Tensor) -> Tensor:
    padded = _pad(x, 1, 1)
    return (3 - 2 * x) * x - padded[:-2] - 2 * padded[2:] + 1


def broyden_banded(x: Tensor) -> Tensor:
    n = x.numel()
    g = x * (1 + x)
    cumulative = _pad(torch.cumsum(g, 0), 1, 0)  # cumulative[k] is the sum of the first k entries of g
    i = torch.arange(1, n + 1, device=x.device)
    low, high = torch.clamp(i - 5, min=1), torch.clamp(i + 1, max=n)  # J_i is low..high without i itself
    window = cumulative[high] - cumulative[low - 1] - g
    return x * (2 + 5 * x**2) + 1 - window


def linear_full_rank(m: int) -> Fun:
    def fun(x: Tensor) -> Tensor:
        n = x.numel()
        s = 2 * x.sum() / m
        return torch.cat([x - s - 1, (-s - 1).expand(m - n)])

    return fun


def linear_rank_1(m: int) -> Fun:
    def fun(x: Tensor) -> Tensor:
        return _i(x, 1, m + 1) * (_i(x, 1, x.numel() + 1) * x).sum() - 1

    return fun


def linear_rank_1_zero_columns(m: int) -> Fun:
    def fun(x: Tensor) -> Tensor:
        n = x.numel()
        s = (_i(x, 2, n) * x[1 : n - 1]).sum()  # sum of j x_j for j = 2, ..., n - 1
        middle = _i(x, 1, m - 1) * s - 1  # (i - 1) s - 1 for i = 2, ..., m - 1
        minus_one = -torch.ones(1, dtype=x.dtype, device=x.device)
        return torch.cat([minus_one, middle, minus_one])

    return fun


def chebyquad(m: int) -> Fun:
    def fun(x: Tensor) -> Tensor:
        z = 2 * x - 1
        previous, current = torch.ones_like(z), z  # T_0 and T_1 of the Chebyshev polynomials shifted to [0, 1]
        sums = [current.mean()]
        for _ in range(2, m + 1):
            previous, current = current, 2 * z * current - previous
            sums.append(current.mean())
        i = _i(x, 1, m + 1)
        integral = torch.where(i % 2 == 0, -1 / (i**2 - 1), torch.zeros_like(i))
        return torch.stack(sums) - integral

    return fun


# ---- the problems --------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class _Gay:
    """The bounds of Gay (1984) and the constrained optima of ``|r|^2``.

    ``optimal`` is the optimum that Ceres Solver lists, for its sizes (the defaults), and ``by_m`` those of Gay's own
    table for the sizes ``m`` where they differ.
    """

    lb: list[float]
    ub: list[float]
    optimal: float
    by_m: dict[int, float] = field(default_factory=dict)


@dataclass(frozen=True)
class _Spec:
    number: int
    title: str
    fun: Callable[..., Fun]  # (**parameters) -> the residuals
    x0: Callable[..., list[float]]  # (**parameters) -> the standard starting point
    defaults: dict[str, int] = field(default_factory=dict)
    check: Callable[..., None] = lambda **p: None  # raises ValueError for parameters that the problem does not allow
    # (**parameters) -> (the minimum of |r|^2, the minimiser), each None when the paper has none for these parameters
    optimum: Callable[..., tuple[float | None, list[float] | None]] = lambda **p: (None, None)
    gay: _Gay | None = None


def _fixed(fun: Fun) -> Callable[..., Fun]:
    return lambda **p: fun


def _const(*values: float) -> Callable[..., list[float]]:
    return lambda **p: list(values)


def _zero(x_star: list[float] | None = None) -> Callable[..., tuple[float | None, list[float] | None]]:
    return lambda **p: (0.0, x_star)


def _by(key: str, table: dict[int, float]) -> Callable[..., tuple[float | None, list[float] | None]]:
    """The minimum is known for some values of the parameter ``key`` only."""
    return lambda **p: (table.get(p[key]), None)


def _chebyquad_optimum(n: int, m: int) -> tuple[float | None, list[float] | None]:
    if m != n:
        return None, None
    return {8: 3.51687e-3, 10: 6.50395e-3}.get(n, 0.0 if n <= 7 or n == 9 else None), None


def _ones(n: int) -> list[float]:
    return [1.0] * n


def _tile(pair: list[float], n: int) -> list[float]:
    return (pair * -(-n // len(pair)))[:n]  # the pair repeated, n entries


def _t_integral(n: int) -> list[float]:
    h = 1 / (n + 1)
    return [j * h * (j * h - 1) for j in range(1, n + 1)]


def _at_least(**limits: int) -> Callable[..., None]:
    def check(**p: int) -> None:
        for key, low in limits.items():
            if p[key] < low:
                raise ValueError(f"{key} must be at least {low}, not {p[key]}")

    return check


def _between(**limits: tuple[int, int]) -> Callable[..., None]:
    def check(**p: int) -> None:
        for key, (low, high) in limits.items():
            if not low <= p[key] <= high:
                raise ValueError(f"{key} must be between {low} and {high}, not {p[key]}")

    return check


def _multiple_of(**divisors: int) -> Callable[..., None]:
    def check(**p: int) -> None:
        for key, divisor in divisors.items():
            if p[key] < divisor or p[key] % divisor:
                raise ValueError(f"{key} must be a positive multiple of {divisor}, not {p[key]}")

    return check


def _rows_at_least_columns(n: int, m: int) -> None:
    if n < 1 or m < n:
        raise ValueError(f"need 1 <= n <= m, not n={n}, m={m}")


def _rows_at_least_columns_zero(n: int, m: int) -> None:
    if n < 3 or m < n:
        raise ValueError(f"need 3 <= n <= m, not n={n}, m={m}")


SPECS = [
    _Spec(2, "Freudenstein and Roth", _fixed(freudenstein_roth), _const(0.5, -2.0), optimum=_zero([5.0, 4.0])),
    _Spec(
        3,
        "Powell badly scaled",
        _fixed(powell_badly_scaled),
        _const(0.0, 1.0),
        optimum=_zero(),
        gay=_Gay([0.0, 1.0], [1.0, 9.0], 0.15125900e-9),
    ),
    _Spec(
        4,
        "Brown badly scaled",
        _fixed(brown_badly_scaled),
        _const(1.0, 1.0),
        optimum=_zero([1e6, 2e-6]),
        gay=_Gay([0.0, 0.00003], [1000000.0, 100.0], 0.78400000e3),
    ),
    _Spec(
        5,
        "Beale",
        _fixed(beale),
        _const(1.0, 1.0),
        optimum=_zero([3.0, 0.5]),
        gay=_Gay([0.6, 0.5], [10.0, 100.0], 0.0),
    ),
    _Spec(
        6,
        "Jennrich and Sampson",
        jennrich_sampson,
        _const(0.3, 0.4),
        check=_at_least(m=2),
        defaults={"m": 10},
        optimum=_by("m", {10: 124.362}),
    ),
    _Spec(
        7,
        "Helical valley",
        _fixed(helical_valley),
        _const(-1.0, 0.0, 0.0),
        optimum=_zero([1.0, 0.0, 0.0]),
        gay=_Gay([-100.0, -1.0, -1.0], [0.8, 1.0, 1.0], 0.99042212),
    ),
    _Spec(8, "Bard", _fixed(bard), _const(1.0, 1.0, 1.0), optimum=lambda: (8.21487e-3, None)),
    _Spec(
        9,
        "Gaussian",
        _fixed(gaussian),
        _const(0.4, 1.0, 0.0),
        optimum=lambda: (1.12793e-8, None),
        gay=_Gay([0.398, 1.0, -0.5], [4.2, 2.0, 0.1], 0.11279300e-7),
    ),
    _Spec(10, "Meyer", _fixed(meyer), _const(0.02, 4000.0, 250.0), optimum=lambda: (87.9458, None)),
    _Spec(
        11,
        "Gulf research and development",
        gulf,
        _const(5.0, 2.5, 0.15),
        check=_between(m=(3, 100)),
        defaults={"m": 3},  # the size of Ceres's optimum (Gay's is m=99; the paper's tables use 10)
        optimum=lambda m: (0.0, [50.0, 25.0, 1.5]),
        # NB: the formula is the paper's |y_i - x_2|^x_3, not Ceres Solver's reading of its garbled print (see gulf)
        gay=_Gay([1e-16, 0.0, 0.0], [10.0, 10.0, 10.0], 0.58281431e-4, {99: 5.12169}),
    ),
    _Spec(
        12,
        "Box three-dimensional",
        box_3d,
        _const(0.0, 10.0, 20.0),
        check=_at_least(m=3),
        defaults={"m": 3},
        optimum=lambda m: (0.0, None),  # also (10, 1, -1), and wherever x1 = x2 and x3 = 0
        gay=_Gay([0.0, 5.0, 0.0], [2.0, 9.5, 20.0], 0.30998153e-5, {10: 1.14348e-4}),
    ),
    _Spec(13, "Powell singular", _fixed(powell_singular), _const(3.0, -1.0, 0.0, 1.0), optimum=_zero([0.0] * 4)),
    _Spec(
        14,
        "Wood",
        _fixed(wood),
        _const(-3.0, -1.0, -3.0, -1.0),
        optimum=_zero([1.0] * 4),
        gay=_Gay([-100.0] * 4, [0.0, 10.0, 100.0, 100.0], 0.15567008e1),
    ),
    _Spec(
        15,
        "Kowalik and Osborne",
        _fixed(kowalik_osborne),
        _const(0.25, 0.39, 0.415, 0.39),
        optimum=lambda: (3.07505e-4, None),
    ),
    _Spec(
        16,
        "Brown and Dennis",
        brown_dennis,
        _const(25.0, 5.0, -5.0, -1.0),
        check=_at_least(m=4),
        defaults={"m": 20},
        optimum=_by("m", {20: 85822.2}),
        gay=_Gay([-10.0, 0.0, -100.0, -20.0], [100.0, 15.0, 0.0, 0.2], 0.88860479e5),
    ),
    _Spec(
        17,
        "Osborne 1",
        _fixed(osborne_1),
        _const(0.5, 1.5, -1.0, 0.01, 0.02),
        optimum=lambda: (5.46489e-5, None),
    ),
    _Spec(
        18,
        "Biggs EXP6",
        biggs_exp6,
        _const(1.0, 2.0, 1.0, 1.0, 1.0, 1.0),
        check=_at_least(m=6),
        defaults={"m": 13},
        optimum=lambda m: (0.0, [1.0, 10.0, 1.0, 5.0, 4.0, 3.0]),  # and a local minimum, 5.65565e-3 for m = 13
        gay=_Gay([0.0, 0.0, 0.0, 1.0, 0.0, 0.0], [2.0, 8.0, 1.0, 7.0, 5.0, 5.0], 0.53209865e-3),
    ),
    _Spec(
        19,
        "Osborne 2",
        _fixed(osborne_2),
        _const(1.3, 0.65, 0.65, 0.7, 0.6, 3.0, 5.0, 7.0, 2.0, 4.5, 5.5),
        optimum=lambda: (4.01377e-2, None),
    ),
    _Spec(
        20,
        "Watson",
        watson,
        lambda n: [0.0] * n,
        check=_between(n=(2, 31)),
        defaults={"n": 6},
        optimum=_by("n", {6: 2.28767e-3, 9: 1.39976e-6, 12: 4.72238e-10}),
    ),
    _Spec(
        21,
        "Extended Rosenbrock",
        _fixed(extended_rosenbrock),
        lambda n: _tile([-1.2, 1.0], n),
        check=_multiple_of(n=2),
        defaults={"n": 10},
        optimum=lambda n: (0.0, _ones(n)),
    ),
    _Spec(
        22,
        "Extended Powell singular",
        _fixed(extended_powell_singular),
        lambda n: _tile([3.0, -1.0, 0.0, 1.0], n),
        check=_multiple_of(n=4),
        defaults={"n": 8},
        optimum=lambda n: (0.0, [0.0] * n),
    ),
    _Spec(
        23,
        "Penalty I",
        _fixed(penalty_1),
        lambda n: [float(j) for j in range(1, n + 1)],
        check=_at_least(n=1),
        defaults={"n": 4},
        optimum=_by("n", {4: 2.24997e-5, 10: 7.08765e-5}),
    ),
    _Spec(
        24,
        "Penalty II",
        _fixed(penalty_2),
        lambda n: [0.5] * n,
        check=_at_least(n=2),
        defaults={"n": 4},
        optimum=_by("n", {4: 9.37629e-6, 10: 2.93660e-4}),
    ),
    _Spec(
        25,
        "Variably dimensioned",
        _fixed(variably_dimensioned),
        lambda n: [1 - j / n for j in range(1, n + 1)],
        check=_at_least(n=1),
        defaults={"n": 10},
        optimum=lambda n: (0.0, _ones(n)),
    ),
    _Spec(
        26,
        "Trigonometric",
        _fixed(trigonometric),
        lambda n: [1 / n] * n,
        check=_at_least(n=1),
        defaults={"n": 10},
        optimum=lambda n: (0.0, None),
    ),
    _Spec(
        27,
        "Brown almost-linear",
        _fixed(brown_almost_linear),
        lambda n: [0.5] * n,
        check=_at_least(n=2),
        defaults={"n": 10},
        optimum=lambda n: (0.0, _ones(n)),  # also f = 1 at (0, ..., 0, n + 1)
    ),
    _Spec(
        28,
        "Discrete boundary value",
        _fixed(discrete_boundary_value),
        _t_integral,
        check=_at_least(n=1),
        defaults={"n": 10},
        optimum=lambda n: (0.0, None),
    ),
    _Spec(
        29,
        "Discrete integral equation",
        _fixed(discrete_integral_equation),
        _t_integral,
        check=_at_least(n=1),
        defaults={"n": 10},
        optimum=lambda n: (0.0, None),
    ),
    _Spec(
        30,
        "Broyden tridiagonal",
        _fixed(broyden_tridiagonal),
        lambda n: [-1.0] * n,
        check=_at_least(n=1),
        defaults={"n": 10},
        optimum=lambda n: (0.0, None),
    ),
    _Spec(
        31,
        "Broyden banded",
        _fixed(broyden_banded),
        lambda n: [-1.0] * n,
        check=_at_least(n=1),
        defaults={"n": 10},
        optimum=lambda n: (0.0, None),
    ),
    _Spec(
        32,
        "Linear function, full rank",
        lambda n, m: linear_full_rank(m),
        lambda n, m: _ones(n),
        check=_rows_at_least_columns,
        defaults={"n": 5, "m": 10},
        optimum=lambda n, m: (float(m - n), [-1.0] * n),
    ),
    _Spec(
        33,
        "Linear function, rank 1",
        lambda n, m: linear_rank_1(m),
        lambda n, m: _ones(n),
        check=_rows_at_least_columns,
        defaults={"n": 5, "m": 10},
        optimum=lambda n, m: (m * (m - 1) / (2 * (2 * m + 1)), None),  # at any x with sum of j x_j = 3 / (2 m + 1)
    ),
    _Spec(
        34,
        "Linear function, rank 1 with zero columns and rows",
        lambda n, m: linear_rank_1_zero_columns(m),
        lambda n, m: _ones(n),
        check=_rows_at_least_columns_zero,
        defaults={"n": 5, "m": 10},
        optimum=lambda n, m: (
            (m**2 + 3 * m - 6) / (2 * (2 * m - 3)),
            None,
        ),  # at any x with sum of j x_j = 3 / (2 m - 3)
    ),
    _Spec(
        35,
        "Chebyquad",
        lambda n, m: chebyquad(m),
        lambda n, m: [j / (n + 1) for j in range(1, n + 1)],
        check=_rows_at_least_columns,
        defaults={"n": 5, "m": 5},
        optimum=_chebyquad_optimum,
    ),
]


# NIST StRD's problems that are these ones (see piazzi.benchmark._nist)
NIST_PROBLEM = {15: "nist.strd.MGH09", 10: "nist.strd.MGH10", 17: "nist.strd.MGH17"}


def _scaled_starts(x0: Tensor, bounds: tuple[Tensor, Tensor] | None) -> tuple[Tensor, ...]:
    """The three starts of the paper: ``x0``, ``10 x0`` and ``100 x0``; from a zero ``x0``, every entry is the factor.

    With bounds (Ceres Solver does the same) a start outside them is projected onto them.
    """
    starts = []
    for factor in (1.0, 10.0, 100.0):
        start = torch.full_like(x0, factor) if factor != 1.0 and not x0.any() else x0 * factor
        if bounds is not None:
            start = torch.minimum(torch.maximum(start, bounds[0]), bounds[1])
        starts.append(start)
    return tuple(starts)


def _build(
    spec: _Spec, dtype: torch.dtype, device: torch.device | str | None, bounded: bool = False, **parameters: int
) -> BenchmarkProblem:
    name = f"mgh.pb{spec.number}"
    if not isinstance(bounded, bool):
        raise TypeError(f"bounded must be True or False, not {bounded!r}")
    unknown = sorted(set(parameters) - set(spec.defaults))
    if unknown:
        known = ", ".join(spec.defaults) or "none"
        raise TypeError(f"{name} has no parameter {', '.join(unknown)} (its parameters: {known})")
    for key, value in parameters.items():
        if not isinstance(value, int) or isinstance(value, bool):
            raise TypeError(f"{name}: {key} must be an integer, not {value!r}")
    if bounded and spec.gay is None:
        raise ValueError(f"{name} has no bounds in the literature")
    given = {**spec.defaults, **parameters}
    spec.check(**given)

    def t(values: list[float]) -> Tensor:
        return torch.tensor(values, dtype=dtype, device=device)

    x0 = t(spec.x0(**given))
    bounds = (t(spec.gay.lb), t(spec.gay.ub)) if bounded and spec.gay is not None else None
    if bounds is not None and bounds[0].numel() != x0.numel():
        raise ValueError(f"the bounds of {name} are for {bounds[0].numel()} parameters, not {x0.numel()}")
    minimum, x_star = spec.optimum(**given)  # the minimum of |r|^2 and its minimiser
    reference = REFERENCE
    if spec.number in NIST_PROBLEM:
        reference += f"; NIST StRD's {NIST_PROBLEM[spec.number]}, with NIST's data and starts"
    if bounded and spec.gay is not None:
        # The constrained optimum is known for Ceres Solver's sizes (the defaults) and Gay's m, and the unbounded
        # minimiser is not feasible.
        minimum = spec.gay.optimal if given == spec.defaults else spec.gay.by_m.get(given.get("m", 0))
        x_star = None
        reference += "; " + BOUNDS_REFERENCE
    shown = {**given, "bounded": bounded} if spec.gay is not None else given
    details = ", ".join(f"{k}={v}" for k, v in shown.items() if v is not False)
    return BenchmarkProblem(
        name=name,
        title=spec.title + (f" ({details})" if details else ""),
        fun=spec.fun(**given),
        starts=_scaled_starts(x0, bounds),
        bounds=bounds,
        x_star=None if x_star is None else t(x_star),
        optimal_cost=None if minimum is None else minimum / 2,
        metadata={"parameters": shown},
        reference=reference,
    )


BUILDERS: dict[str, Builder] = {f"mgh.pb{spec.number}": partial(_build, spec) for spec in SPECS}
