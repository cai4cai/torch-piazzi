# torch-piazzi

[![tests](https://github.com/cai4cai/torch-piazzi/actions/workflows/tests.yml/badge.svg)](https://github.com/cai4cai/torch-piazzi/actions/workflows/tests.yml)
[![docs](https://github.com/cai4cai/torch-piazzi/actions/workflows/docs.yml/badge.svg)](https://cai4cai.github.io/torch-piazzi/)

`piazzi` provides deterministic PyTorch solvers for nonlinear fitting problems, such as pose or camera registration, curve fitting and bundle adjustment. It is built for problems where every objective evaluation is expensive (rendering, for example) and you want each evaluation to count. `torch.optim` targets stochastic training instead; `piazzi` targets full-batch, curvature-aware fitting.

> Named after Giuseppe Piazzi, who discovered the dwarf planet Ceres in 1801. Gauss recovered Ceres from Piazzi's observations by inventing least squares.

**Status:** alpha (pre-release on PyPI), and the API may change.

**Documentation:** <https://cai4cai.github.io/torch-piazzi/>

## Installation

```bash
pip install piazzi
pip install "piazzi[scipy,pypose,torchmin,nlopt,cma,sparse]"  # optional backends and sparse CG/LSMR
```

## Example

```python
import torch
import piazzi

t = torch.linspace(0, 4, 40)
y = 2.5 * torch.exp(-1.3 * t)

y[::10] += 2.0  # outliers

res = piazzi.least_squares(
    lambda th: th[0] * torch.exp(-th[1] * t) - y, torch.tensor([1.0, 0.5]), loss="cauchy", f_scale=0.1
)
print(res.x, res.message)  # tensor([2.5026, 1.3005]) step below step_tol; loss="linear" gives [3.1053, 1.2741]
```

For a scalar objective, choose a method through `minimize`, for example Hager-Zhang nonlinear conjugate gradients:

```python
res = piazzi.minimize(
    lambda x: 100 * (x[1] - x[0] ** 2) ** 2 + (1 - x[0]) ** 2,
    torch.tensor([-1.2, 1.0]),
    method="hzcg",
    options={"max_iter": 500},
)
```

## Features

- **[Solvers](https://cai4cai.github.io/torch-piazzi/guide/solvers.html):** L-BFGS (and dense BFGS for problems with few variables) with Armijo, GLL, Zhang-Hager average, strong Wolfe or Hager-Zhang line searches that count every evaluation, Hager-Zhang nonlinear conjugate gradients (HZCG), Gauss-Newton (with Armijo, GLL or Zhang-Hager average backtracking), Levenberg-Marquardt and Powell's dog-leg trust region (Ceres's traditional and subspace variants), each with Ceres's projected line search for bounds (and a rectangular region for dog-leg), Trust Region Reflective with bound constraints for `least_squares` and L-BFGS-B for `minimize`, and SciPy-style `least_squares` and `minimize`.
- **[Many independent problems](https://cai4cai.github.io/torch-piazzi/guide/batched.html):** `least_squares_batched` and `minimize_batched` solve one pose per frame, or many restarts, in batched calls of your function, each problem with its own Levenberg-Marquardt, Gauss-Newton, dog-leg, Trust Region Reflective, L-BFGS, BFGS or HZCG run; Levenberg-Marquardt, Gauss-Newton, dog-leg, L-BFGS, BFGS and HZCG also run in vectorised phases, for many cheap problems.
- **[Robust losses](https://cai4cai.github.io/torch-piazzi/guide/least-squares.html):** SciPy's losses or any PyTorch `rho(z)`, with IRLS or SciPy curvature.
- **[Separable problems](https://cai4cai.github.io/torch-piazzi/guide/separable.html):** variable projection eliminates linear parameters, and correlation maximisation an unknown gain and offset. Use `least_squares(..., jacobian_mode="products")` to avoid storing a dense Jacobian.
- **[Black-box objectives](https://cai4cai.github.io/torch-piazzi/guide/least-squares.html):** `finite_difference` makes a function that autograd cannot see through usable by every solver.
- **[Manifolds](https://cai4cai.github.io/torch-piazzi/guide/manifolds.html):** keep rotations and poses on SO(3) and SE(3), as Ceres's `Manifold` does, with batched exp/log maps and support in unbounded TRF.
- **[Large sparse problems](https://cai4cai.github.io/torch-piazzi/guide/sparse.html):** sparse normal equations or matrix-free products, preconditioned CG (Jacobi, block and cluster), Schur elimination with sparse point–camera coupling (direct or iterative), QR and LSMR on the Jacobian, linear iteration counts and optional inexact tolerances, and custom linear solvers.
- **[Logging](https://cai4cai.github.io/torch-piazzi/guide/logging.html):** every run, native or through a SciPy, NLopt, CMA-ES, pytorch-minimize, PyPose or `torch.optim` wrapper, logs its start, iterations and end through the standard `logging` module (`piazzi.lbfgs`, `piazzi.lm`, `piazzi.scipy`, ...), with structured fields, silent by default and with no host synchronisation added when disabled.
- **[Devices and precision](https://cai4cai.github.io/torch-piazzi/guide/devices-precision.html):** run the objective in float32 on CUDA or Apple MPS, and solve the normal equations in float64 on the CPU or on the GPU.
- **[Benchmark problems](https://cai4cai.github.io/torch-piazzi/guide/benchmark.html):** `piazzi.benchmark.get_problem("nist.strd.MGH09")` gives the 27 NIST StRD problems, the 35 Moré-Garbow-Hillstrom problems, a bundle adjustment on SE(3) and SciPy's test problems, with starting points, bounds and known optima, and scores a result in correct digits; `python -m piazzi.benchmark run --smoke --out report.json` runs solvers on them and records their evaluation counts.
- **[`torch.optim` optimisers](https://cai4cai.github.io/torch-piazzi/guide/torch-optim.html)** and **[SciPy, PyPose, pytorch-minimize, NLopt and CMA-ES backends](https://cai4cai.github.io/torch-piazzi/guide/backends.html)** behind the same interface, with manifolds through PyPose's own Lie group updates, and through a fixed chart about `x0` for SciPy, `torch.optim`, pytorch-minimize, NLopt and CMA-ES.

## Notebooks

The notebooks in [`notebooks/`](https://github.com/cai4cai/torch-piazzi/tree/main/notebooks) run in Google Colab, or locally after `uv sync --group notebooks`. They are also rendered in the [documentation](https://cai4cai.github.io/torch-piazzi/examples/index.html).

| Notebook | |
|---|---|
| [Robust nonlinear regression](https://github.com/cai4cai/torch-piazzi/blob/main/notebooks/robust_regression.ipynb): robust losses, checked against `scipy.optimize.least_squares` | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/cai4cai/torch-piazzi/blob/main/notebooks/robust_regression.ipynb) |
| [The Rosenbrock function](https://github.com/cai4cai/torch-piazzi/blob/main/notebooks/rosenbrock.ipynb): L-BFGS variants versus Gauss-Newton and Levenberg-Marquardt, and SciPy's methods | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/cai4cai/torch-piazzi/blob/main/notebooks/rosenbrock.ipynb) |
| [Variable projection](https://github.com/cai4cai/torch-piazzi/blob/main/notebooks/variable_projection.ipynb): separable least squares and correlation, versus the joint fit | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/cai4cai/torch-piazzi/blob/main/notebooks/variable_projection.ipynb) |
| [NIST nonlinear regression](https://github.com/cai4cai/torch-piazzi/blob/main/notebooks/nist_strd.ipynb): the 27 NIST StRD problems from two starts, scored by correct digits, `lm`, `gn`, `dogleg` and `trf` versus SciPy and Ceres Solver, and the generic solvers of `minimize` | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/cai4cai/torch-piazzi/blob/main/notebooks/nist_strd.ipynb) |
| [Bundle adjustment](https://github.com/cai4cai/torch-piazzi/blob/main/notebooks/bundle_adjustment.ipynb): 49 cameras on SE(3), sparse normal equations, CG and Schur solvers, on the CPU and a GPU | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/cai4cai/torch-piazzi/blob/main/notebooks/bundle_adjustment.ipynb) |
| [X-ray/CT registration](https://github.com/cai4cai/torch-piazzi/blob/main/notebooks/xray_registration.ipynb): a DRR registration with nanodrr on SE(3) and with variable projection, seven optimisers and the effect of `x_scale`, compared on a weighted evaluation count, on the CPU or a GPU | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/cai4cai/torch-piazzi/blob/main/notebooks/xray_registration.ipynb) |

## Related work

Ceres Solver, Theseus, PyPose, `torch.optim.LBFGS`, nlesc-dirac/pytorch, pytorch-minimize, DeepInverse, ProxTorch and `scipy.optimize` solve related problems; the [related work page](https://cai4cai.github.io/torch-piazzi/related-work.html) compares them.

## Development

```bash
uv sync --group dev
uv run pytest
uv run ruff check .
```

See the [contributing page](https://cai4cai.github.io/torch-piazzi/contributing.html) and [AGENTS.md](https://github.com/cai4cai/torch-piazzi/blob/main/AGENTS.md) for the full checks and conventions. Planned work is tracked in the [issues](https://github.com/cai4cai/torch-piazzi/issues).

## Licence

Apache-2.0
