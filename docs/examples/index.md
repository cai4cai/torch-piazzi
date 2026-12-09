# Examples

Executed notebooks. Each runs locally or in Google Colab, where its first cell installs piazzi from GitHub. To run them locally:

```bash
uv sync --group notebooks
uv run jupyter lab notebooks/
```

| Notebook | Description | |
|---|---|---|
| {doc}`Robust nonlinear regression <robust_regression>` | The [SciPy Cookbook robust regression example](https://scipy-cookbook.readthedocs.io/items/robust_regression.html) with {func}`piazzi.least_squares` and L-BFGS: robust losses (Huber, soft L1, Cauchy, arctan, custom), checked against {func}`scipy.optimize.least_squares`. | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/cai4cai/torch-piazzi/blob/main/notebooks/robust_regression.ipynb) |
| {doc}`The Rosenbrock function <rosenbrock>` | The classic test problem, after the [Ceres gradient tutorial](https://ceres-solver.readthedocs.io/latest/gradient_tutorial.html) and the [pytorch-minimize example](https://github.com/rfeinman/pytorch-minimize/blob/main/examples/rosen_minimize.ipynb): piazzi's and PyTorch's L-BFGS on the scalar function versus Gauss-Newton and Levenberg-Marquardt on its residuals, compared with SciPy's methods, plus the N-dimensional version and float32. | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/cai4cai/torch-piazzi/blob/main/notebooks/rosenbrock.ipynb) |
| {doc}`Variable projection <variable_projection>` | Separable least squares after Golub and Pereyra: a sum of exponentials fitted with {func}`piazzi.varpro_residual` versus the joint fit, with Levenberg-Marquardt and L-BFGS (basins of attraction, full versus Kaufman Jacobian), and a 1D signal alignment with an unknown gain and offset by {func}`piazzi.correlation_residual` and by L-BFGS on the correlation coefficient, including inverted contrast. | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/cai4cai/torch-piazzi/blob/main/notebooks/variable_projection.ipynb) |
| {doc}`NIST nonlinear regression <nist_strd>` | The 27 [NIST StRD](https://www.itl.nist.gov/div898/strd/nls/nls_main.shtml) problems (the benchmark of [Ceres Solver](https://ceres-solver.readthedocs.io/)'s `nist.cc`) from NIST's two starting points, scored by correct digits against the certified values: `lm`, `gn`, `dogleg` and `trf` versus SciPy's `lm`, `trf` and `dogbox` and Ceres Solver 2.2.0, the effect of scale-aware damping, the generic solvers of {func}`piazzi.minimize` on the same problems, and what goes wrong on the hard problems. | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/cai4cai/torch-piazzi/blob/main/notebooks/nist_strd.ipynb) |
| {doc}`Bundle adjustment <bundle_adjustment>` | The [SciPy Cookbook bundle adjustment example](https://scipy-cookbook.readthedocs.io/items/bundle_adjustment.html) (49 cameras, 7776 points), with camera poses on SE(3), autodiff Jacobians through the manifold, sparse normal equations, and two linear solvers (CG and a Schur complement), on the CPU and in float32 on a GPU. | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/cai4cai/torch-piazzi/blob/main/notebooks/bundle_adjustment.ipynb) |
| {doc}`X-ray/CT registration <xray_registration>` | The [nanodrr optimisation tutorial](https://github.com/eigenvivek/nanodrr/blob/main/tutorials/optim.ipynb) (a DRR of a CT registered to an X-ray by maximising the normalised cross-correlation) with piazzi: the pose on {class}`piazzi.SE3`, the similarity as {func}`piazzi.correlation_residual` (variable projection of the gain and offset), and seven optimisers (Adam, `torch.optim`'s L-BFGS, {func}`piazzi.lbfgs` on the manifold, `lm` and `dogleg` with autodiff and finite-difference Jacobians) compared from 16 random starts on a weighted count of renders, with the effect of the solvers' `x_scale`, on Metal, CUDA or the CPU. | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/cai4cai/torch-piazzi/blob/main/notebooks/xray_registration.ipynb) |
| {doc}`Fetal brain MRI reconstruction <fetal_reconstruction>` | Motion correction and super-resolution reconstruction of fetal brain MRI after [NiftyMIC](https://github.com/gift-surg/NiftyMIC), in PyTorch: slice-to-volume registration of every slice with {func}`piazzi.least_squares_batched` (one Levenberg-Marquardt fit per slice, compared with one coupled fit and with SciPy's TRF), the normalised cross-correlation as {func}`piazzi.correlation_residual`, and the reconstruction as a matrix-free least-squares problem solved by {func}`piazzi.lsmr_solver`, in NiftyMIC's three cycles with outlier rejection, on slices simulated from a fetal brain atlas. | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/cai4cai/torch-piazzi/blob/main/notebooks/fetal_reconstruction.ipynb) |

```{toctree}
:hidden:

robust_regression
rosenbrock
variable_projection
nist_strd
bundle_adjustment
xray_registration
fetal_reconstruction
```
