"""The 27 nonlinear regression problems of the NIST Statistical Reference Datasets (StRD).

Each problem is a model, data, two starting points and certified values (parameters and residual sum of squares)
computed by NIST to 11 digits. The data files are downloaded on first use from
https://www.itl.nist.gov/div898/strd/nls/nls_main.shtml and cached in the data folder (see ``data/README.md``).
The problems are named ``"nist.strd.<Name>"``, with NIST's own names (``"nist.strd.MGH09"``).
"""

from __future__ import annotations

import math
import re
from collections.abc import Callable
from functools import cache, partial

import torch
from torch import Tensor

from ._data import data_dir, fetch
from ._problem import BenchmarkProblem, Builder

URL = "https://www.itl.nist.gov/div898/strd/nls/data/LINKS/DATA/{}.dat"
REFERENCE = "NIST Statistical Reference Datasets, nonlinear regression: https://www.itl.nist.gov/div898/strd/nls/"

# NIST's own classification of the difficulty of each problem.
LEVELS = {
    "lower": ["Misra1a", "Chwirut2", "Chwirut1", "Lanczos3", "Gauss1", "Gauss2", "DanWood", "Misra1b"],
    "average": [
        "Kirby2",
        "Hahn1",
        "Nelson",
        "MGH17",
        "Lanczos1",
        "Lanczos2",
        "Gauss3",
        "Misra1c",
        "Misra1d",
        "Roszman1",
        "ENSO",
    ],
    "higher": ["MGH09", "Thurber", "BoxBOD", "Rat42", "MGH10", "Eckerle4", "Rat43", "Bennett5"],
}
LEVEL_OF = {name: level for level, names in LEVELS.items() for name in names}


# The response functions, written once for the 27 problems. b is the parameter vector (b1, ..., bn of NIST, 0-based).
def rational_3(b, x):
    return (b[0] + b[1] * x + b[2] * x**2 + b[3] * x**3) / (1 + b[4] * x + b[5] * x**2 + b[6] * x**3)


def lanczos(b, x):
    return b[0] * torch.exp(-b[1] * x) + b[2] * torch.exp(-b[3] * x) + b[4] * torch.exp(-b[5] * x)


def gauss(b, x):
    return (
        b[0] * torch.exp(-b[1] * x)
        + b[2] * torch.exp(-((x - b[3]) ** 2) / b[4] ** 2)
        + b[5] * torch.exp(-((x - b[6]) ** 2) / b[7] ** 2)
    )


MODELS: dict[str, Callable[[Tensor, Tensor], Tensor]] = {
    "Misra1a": lambda b, x: b[0] * (1 - torch.exp(-b[1] * x)),
    "Chwirut1": lambda b, x: torch.exp(-b[0] * x) / (b[1] + b[2] * x),
    "Chwirut2": lambda b, x: torch.exp(-b[0] * x) / (b[1] + b[2] * x),
    "Lanczos1": lanczos,
    "Lanczos2": lanczos,
    "Lanczos3": lanczos,
    "Gauss1": gauss,
    "Gauss2": gauss,
    "Gauss3": gauss,
    "DanWood": lambda b, x: b[0] * x ** b[1],
    "Misra1b": lambda b, x: b[0] * (1 - (1 + b[1] * x / 2) ** -2),
    "Misra1c": lambda b, x: b[0] * (1 - (1 + 2 * b[1] * x) ** -0.5),
    "Misra1d": lambda b, x: b[0] * b[1] * x / (1 + b[1] * x),
    "Kirby2": lambda b, x: (b[0] + b[1] * x + b[2] * x**2) / (1 + b[3] * x + b[4] * x**2),
    "Hahn1": rational_3,
    "Thurber": rational_3,
    "Nelson": lambda b, x: b[0] - b[1] * x[:, 0] * torch.exp(-b[2] * x[:, 1]),  # models log(y), see load()
    "MGH17": lambda b, x: b[0] + b[1] * torch.exp(-x * b[3]) + b[2] * torch.exp(-x * b[4]),
    "Roszman1": lambda b, x: b[0] - b[1] * x - torch.atan(b[2] / (x - b[3])) / math.pi,
    "ENSO": lambda b, x: (
        b[0]
        + b[1] * torch.cos(2 * math.pi * x / 12)
        + b[2] * torch.sin(2 * math.pi * x / 12)
        + b[4] * torch.cos(2 * math.pi * x / b[3])
        + b[5] * torch.sin(2 * math.pi * x / b[3])
        + b[7] * torch.cos(2 * math.pi * x / b[6])
        + b[8] * torch.sin(2 * math.pi * x / b[6])
    ),
    "MGH09": lambda b, x: b[0] * (x**2 + x * b[1]) / (x**2 + x * b[2] + b[3]),
    "BoxBOD": lambda b, x: b[0] * (1 - torch.exp(-b[1] * x)),
    "Rat42": lambda b, x: b[0] / (1 + torch.exp(b[1] - b[2] * x)),
    "MGH10": lambda b, x: b[0] * torch.exp(b[1] / (x + b[2])),
    "Eckerle4": lambda b, x: (b[0] / b[1]) * torch.exp(-0.5 * ((x - b[2]) / b[1]) ** 2),
    "Rat43": lambda b, x: b[0] / (1 + torch.exp(b[1] - b[2] * x)) ** (1 / b[3]),
    "Bennett5": lambda b, x: b[0] * (b[1] + x) ** (-1 / b[2]),
}
assert sorted(MODELS) == sorted(LEVEL_OF)


def canonical_form(name: str) -> Callable[[Tensor], Tensor] | None:
    """Order the interchangeable terms of the Lanczos and Gauss models: a permuted minimiser is the same solution."""
    if name.startswith("Lanczos"):  # three exponentials: sort by decay rate

        def lanczos_form(b: Tensor) -> Tensor:
            terms = sorted(b.reshape(3, 2).tolist(), key=lambda term: term[1])
            return torch.tensor(terms, dtype=b.dtype, device=b.device).reshape(-1)

        return lanczos_form
    if name.startswith("Gauss"):  # two peaks: sort by centre

        def gauss_form(b: Tensor) -> Tensor:
            b = b.clone()
            peaks = sorted([b[2:5].tolist(), b[5:8].tolist()], key=lambda peak: peak[1])
            b[2:] = torch.tensor(peaks, dtype=b.dtype, device=b.device).reshape(-1)
            return b

        return gauss_form
    return None


def _is_nist_file(content: bytes) -> bool:
    return b"Certified Values" in content


@cache
def _parse(name: str) -> tuple[list[list[float]], list[float], float, list[list[float]]]:
    """Download (once) and parse a NIST StRD data file: the starts, the certified values, the RSS and the rows."""
    path = fetch(URL.format(name), data_dir() / "nist" / f"{name}.dat", _is_nist_file)
    starts, certified, rows, in_data = [], [], [], False
    rss = math.nan
    for line in path.read_text().splitlines():
        if in_data:
            if line.strip():
                rows.append([float(v) for v in line.split()])
        elif m := re.match(r"\s*b\d+\s*=\s*(\S+)\s+(\S+)\s+(\S+)", line):
            starts.append([float(m[1]), float(m[2])])
            certified.append(float(m[3]))
        elif line.startswith("Residual Sum of Squares"):
            rss = float(line.split(":")[1])
        elif re.match(r"Data:\s+y\s", line):  # the header of the data table
            in_data = True
    return starts, certified, rss, rows


# Three NIST problems are problems of Moré, Garbow and Hillstrom, with NIST's data, starts (its start 2 is the MGH
# start) and certified values: not aliases, because the starts differ, and the models are written out in both modules.
MGH_PROBLEM = {"MGH09": "mgh.pb15", "MGH10": "mgh.pb10", "MGH17": "mgh.pb17"}


def _build(name: str, dtype: torch.dtype, device: torch.device | str | None) -> BenchmarkProblem:
    starts, certified, rss, rows = _parse(name)
    data = torch.tensor(rows, dtype=dtype, device=device)
    x = data[:, 1:] if data.shape[1] > 2 else data[:, 1]
    y = torch.log(data[:, 0]) if name == "Nelson" else data[:, 0]  # NIST fits log(y) for Nelson
    model = MODELS[name]

    def fun(b: Tensor) -> Tensor:
        return model(b, x.to(b)) - y.to(b)

    start1, start2 = (torch.tensor(s, dtype=dtype, device=device) for s in zip(*starts, strict=True))
    return BenchmarkProblem(
        name=f"nist.strd.{name}",
        title=f"NIST StRD {name}",
        fun=fun,
        starts=(start1, start2),
        x_star=torch.tensor(certified, dtype=dtype, device=device),
        optimal_cost=0.5 * rss,
        canonical_form=canonical_form(name),
        metadata={
            "level": LEVEL_OF[name],
            "x": x,
            "y": y,
            "model": model,
            "certified_rss": rss,
            **({"mgh": MGH_PROBLEM[name]} if name in MGH_PROBLEM else {}),
        },
        reference=REFERENCE + (f"; the problem {MGH_PROBLEM[name]} of piazzi.benchmark" if name in MGH_PROBLEM else ""),
    )


BUILDERS: dict[str, Builder] = {
    f"nist.strd.{name}": partial(_build, name) for names in LEVELS.values() for name in names
}
