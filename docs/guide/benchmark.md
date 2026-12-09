# Benchmark problems

`piazzi.benchmark` has named problems with known solutions, to test a solver, to compare solvers, or to see how a method behaves on a hard case. `import piazzi` does not load it; `import piazzi.benchmark` does.

```python
import torch
import piazzi
import piazzi.benchmark

pb = piazzi.benchmark.get_problem("nist.strd.MGH09")
res = piazzi.least_squares(pb.fun, pb.starts[1])  # NIST's start 2
print(res.converged, f"{pb.parameter_digits(res.x):.1f} correct digits")
```

{func}`piazzi.benchmark.get_problem` returns a {class}`~piazzi.benchmark.BenchmarkProblem`, and {func}`piazzi.benchmark.list_problems` lists the names. The tensors of a problem are on the device and in the dtype that you ask for (`get_problem(name, dtype=torch.float32, device="mps")`), and its functions follow the dtype and device of their argument.

## Names

A problem is named `"<family>.<problem>"`:

| Family | Problems | Data |
|---|---|---|
| `mgh` | the 35 Moré-Garbow-Hillstrom problems, numbered as in the paper (`"mgh.pb2"` to `"mgh.pb35"`, and `"mgh.pb1"`), with the variable sizes as parameters | none |
| `nist.strd` | the 27 NIST StRD nonlinear regression problems, by NIST's names (`"nist.strd.Thurber"`), with certified values | downloaded |
| `bal` | bundle adjustment on SE(3) cameras from Bundle Adjustment in the Large, named by family and number of cameras (`"bal.ladybug_49"`, `"bal.dubrovnik_16"`) | downloaded |
| `svr` | slice-to-volume registration of fetal MRI after NiftyMIC: `"svr.registration"`, the poses of three stacks of thick slices of a synthetic phantom, one SE(3) twist per slice | none |
| `scipy` | problems from SciPy's test suite: `"scipy.rosen"`, `"scipy.bvp"`, `"scipy.broyden_tridiagonal"`, `"scipy.entropy"`, and small ones (`"scipy.trivial"`, `"scipy.trivial_2d"`, `"scipy.rosen_cropped"`, `"scipy.square"`) | none |

A name can have **aliases**: other names for the same problem. `list_problems()` returns each canonical name with its aliases, and `list_problems("mgh")` the problems of a family, found by their canonical name or an alias.

```python
print(piazzi.benchmark.list_problems("mgh")["scipy.rosen"])  # ('mgh.pb1',)
```

NIST's `MGH09`, `MGH10` and `MGH17` are the Moré-Garbow-Hillstrom problems 15, 10 and 17, with NIST's data and certified values and its own two starts (its start 2 is the MGH start `x0`, and its start 1 is `100 * x0`). They are separate problems, not aliases, because the starts differ; `metadata["mgh"]` names the MGH problem.

Rosenbrock from (-1.2, 1) is problem 1 of Moré, Garbow and Hillstrom, so `"mgh.pb1"` is `"scipy.rosen"` with its default size. Some problems have **parameters**, given as keyword arguments (`get_problem("mgh.pb20", n=9)` is Watson with 9 parameters; the defaults are the sizes of the paper's tables, except for Box three-dimensional and Gulf, whose default is the 3 residuals of the optimum that Ceres Solver lists): `get_problem("scipy.rosen", n=10)` is the 10-dimensional chain, and it records `n` in `pb.metadata["parameters"]`, because the name alone does not say which size it is. An alias stands for one problem, so one that fixes parameters takes none: `get_problem("mgh.pb1", n=10)` raises an error instead of returning a different problem under the name of problem 1.

The Moré-Garbow-Hillstrom problems are the unconstrained ones of the paper, from the starts `x0`, `10 * x0` and `100 * x0` and with the minimum that the paper lists. Ten of them (3, 4, 5, 7, 9, 11, 12, 14, 16 and 18) also exist with the bounds that Gay gave them and the constrained optimum that Ceres Solver tests: `get_problem("mgh.pb12", bounded=True)`. Their starts are then projected onto the bounds, and the optimum is known for Ceres's sizes (the defaults) and, for Box three-dimensional (`m=10`) and Gulf (`m=99`), for the sizes of Gay's own table.

The bundle adjustment problems are eight of [Bundle Adjustment in the Large](https://grail.cs.washington.edu/projects/bal/), from BAL's initial guess, chosen so that {func}`piazzi.schur_solver`, whose reduced system and `V^-1 W^T` are dense, can solve them:

| Problem | Cameras | Points | Observations | Best known cost |
|---|---:|---:|---:|---:|
| `"bal.ladybug_49"` | 49 | 7776 | 31843 | 13344.30081 |
| `"bal.ladybug_73"` | 73 | 11032 | 46122 | 17099.47197 |
| `"bal.trafalgar_21"` | 21 | 11315 | 36455 | 30378.6358 |
| `"bal.trafalgar_50"` | 50 | 20431 | 73967 | 51609.14105 |
| `"bal.dubrovnik_16"` | 16 | 22106 | 83718 | 18033.90348 |
| `"bal.dubrovnik_88"` | 88 | 64298 | 383937 | 288345.8975 |
| `"bal.ladybug_138"` | 138 | 19878 | 85217 | 59386.90873 |
| `"bal.venice_52"` | 52 | 64053 | 347173 | 253546.3149 |

A bundle adjustment has no certified minimum, so `optimal_cost` is `None`; `metadata["best_known_cost"]` is the lowest cost `0.5 * ‖r‖²` known without a robust loss, from long runs of piazzi's Levenberg-Marquardt with the Schur solver, or a lower end of a run of the regression benchmark (dogleg on `"bal.ladybug_138"`). For `"bal.dubrovnik_16"` it agrees with the final cost that Ceres Solver prints for the same file in its [FAQ](http://ceres-solver.org/solving_faqs.html), 1.803391e+04, from the same initial cost, 4.185660e+06.

The slice-to-volume registration problem is the motion-correction step of fetal brain MRI as NiftyMIC does it (Ebner et al., NeuroImage 206, 116324, 2020), on a synthetic phantom, written in PyTorch without NiftyMIC. Three orthogonal stacks of contiguous slices, 3 mm thick, sample a volume of 1 mm voxels through NiftyMIC's Gaussian point spread function (in-plane FWHM 1.2 times the pixel size, through-plane FWHM the slice thickness), and each slice has moved by a random rigid motion of up to 4° and 1.5 mm. The parameters are one twist of {func}`piazzi.se3_exp` per slice, from its planned pose in its own frame, so that a rotation is about the slice's centre. Without noise the minimum is zero at the true motion, which is `x_star`; `get_problem("svr.registration", noise=0.05)` adds Gaussian noise, and the optimum is then not known. The defaults, `size=32` and `n_slices=6`, give 18 slices of 32 × 32 pixels (108 parameters, 18,432 residuals); `n_slices`, `thickness`, `max_rotation`, `max_translation` and `seed` are parameters too. The slices are independent given the volume, so the problem is solved in three ways: as one problem, with `fun`; as one problem with block-diagonal normal equations, with `blocks` and {func}`piazzi.least_squares_system`; or as a batch of 18 small fits, with `metadata["slice_residual"]`, `metadata["slice_args"]` and {func}`piazzi.least_squares_batched`:

```python
pb = piazzi.benchmark.get_problem("svr.registration")
f = pb.metadata["slice_residual"]  # f(twist, planned_pose, observed_slice) -> residuals of one slice
res = piazzi.least_squares_batched(f, pb.x0.reshape(-1, 6), jac=torch.func.jacfwd(f), args=pb.metadata["slice_args"])
```

`metadata` also holds the volume, the planned poses, the observed slices and the true motion.

## What a problem holds

| Attribute | Contents |
|---|---|
| `name`, `title`, `reference` | the canonical name, a title, and where the problem and its optimum come from |
| `fun` | the residuals `r(x)`, shape `(m,)`, for the least-squares solvers (`None` for a scalar function) |
| `objective(x)` | the scalar objective for the minimisers: the cost `0.5 * ‖r‖²`, or the literature's own function when it differs (`scipy.rosen`) |
| `starts`, `x0` | the starting points, the first being `x0`: the Moré-Garbow-Hillstrom problems have `x0`, `10 * x0` and `100 * x0` (projected onto the bounds), the NIST problems their start 1 and start 2 |
| `bounds` | lower and upper bounds, or `None` |
| `x_star`, `optimal_cost` | the known minimiser (the certified parameters of NIST) and the minimum of `0.5 * ‖r‖²`, where known |
| `manifold`, `blocks` | for bundle adjustment, the manifold of the parameters, and for bundle adjustment and slice-to-volume registration the {class}`piazzi.ResidualBlocks` with the sparse normal equations |
| `metadata` | what else the family says: the NIST difficulty level and data, the sizes of a bundle adjustment, the parameters of the problem |

## Running and scoring

```python
pb = piazzi.benchmark.get_problem("mgh.pb12")  # Box three-dimensional, with bounds
res = piazzi.least_squares(pb.fun, pb.starts[1], method="trf", bounds=pb.bounds)
print(f"{pb.log_relative_error(res.fun.item()):.1f} correct digits of the cost")  # Ceres counts 4 as solved

pb = piazzi.benchmark.get_problem("scipy.rosen", n=10)
res = piazzi.minimize(pb.objective, pb.x0)  # a minimiser takes the scalar objective
```

Two measures count correct digits, as the original benchmarks do. {meth}`~piazzi.benchmark.BenchmarkProblem.log_relative_error` compares a cost with `optimal_cost`, as Ceres Solver does. {meth}`~piazzi.benchmark.BenchmarkProblem.parameter_digits` compares the parameters with `x_star`, as NIST does: the number of correct digits of the least accurate parameter, at most 11, with the interchangeable terms of the Lanczos and Gauss models put in order first.

A bundle adjustment is solved from its blocks on its manifold, as in the {doc}`bundle adjustment notebook <../examples/bundle_adjustment>`:

```python
pb = piazzi.benchmark.get_problem("bal.ladybug_49")
res = piazzi.least_squares_system(
    pb.blocks.system,
    pb.x0,
    method="lm",
    manifold=pb.blocks.manifold,
    value_fun=pb.blocks.value,
    damping="marquardt",
    max_step=1e3,
    linear_solver=piazzi.schur_solver(n_eliminate=3 * pb.metadata["n_points"], block_size=3),
)
```

## Benchmark CLI

List the solver adapters and generate an offline smoke report:

```bash
python -m piazzi.benchmark list-solvers
python -m piazzi.benchmark run --smoke --out report.json
python -m piazzi.benchmark report report.json --html report.html
```

Use `--suite mgh`, `--suite nist` or `--suite bal`, or repeat `--problem`
and `--solver` to select a smaller comparison. `--bounded` includes the
bounded variants of selected MGH problems. `--start` takes a zero-based index
and can be repeated. `--max-iter` sets the per-case budget; SciPy least
squares takes it as a function-evaluation budget. For MPS use
`--device mps --dtype float32`. Smoke runs use only problems without
downloaded data, start index 0 by default and at most three iterations.
Pass `--nist-settings` to use the same tolerances, solver variants and
budgets as the NIST notebook and its slow regression test. List those
solver names with `list-solvers --nist-settings`.

Use `run --mgh-settings --out mgh.json` to run the MGH regression benchmark:
its seven solvers on all 35 problems from their three starts, and `trf`,
`dogleg-box` (dogleg with `region="box"`) and `lbfgs` (L-BFGS-B) on the ten
problems with Gay's bounds, named `mgh.pb4:bounded` and so on in the report. This preset
uses 1,000 iterations for the residual solvers, 5,000 for the scalar
minimisers and strong Wolfe line search for L-BFGS. List these solvers with
`list-solvers --mgh-settings`.

`run --bal-settings --out bal.json` runs the BAL regression benchmark: `lm`,
`gn`, `dogleg` and `trf` of `least_squares_system` with `schur_solver`, 100
iterations, and `lm` and `gn` with their step capped at 1,000, on the five
problems of its slow tier (Ladybug 49 and 73, Trafalgar 21 and 50, Dubrovnik
16; about five minutes in all). `--problem` runs others, such as the large ones of the
very slow tier (up to ten minutes per run).

NLopt's local algorithms ({func}`piazzi.nlopt.minimize`, with the
`piazzi[nlopt]` extra) are opt-in: every list of solvers offers them, but a run
includes them only when `--solver` names them, so no default run, regression
test or notebook depends on NLopt. They are `nlopt-LN_BOBYQA`,
`nlopt-LD_LBFGS` and so on (`nlopt LN_BOBYQA` with `--nist-settings`, as the
other names of that preset), and `list-solvers` marks them. Their budget is
NLopt's `maxeval`, a number of evaluations (an NLopt iteration is an
evaluation that lowers the best value): 1,000 by default, and 20,000 with
`--nist-settings` or `--mgh-settings`, which run them on both the published
and the bounded problems. They stop when the value changes by less than
`ftol_rel = 1e-15` or every variable by less than `xtol_rel = 1e-10`, relative
to its size. They run with `final_poll=True`, so that a run reported as converged
has been checked with the objective, at up to `2 n` more evaluations (see
{doc}`backends`). For example:

```bash
python -m piazzi.benchmark run --mgh-settings --solver nlopt-LN_BOBYQA --solver nlopt-LD_SLSQP --out mgh-nlopt.json
python -m piazzi.benchmark run --nist-settings --suite nist --solver "nlopt LN_BOBYQA" --out nist-nlopt.json
```

CMA-ES ({func}`piazzi.cma.minimize`, with the `piazzi[cma]` extra) is opt-in in
the same way: `cma`, with cma's defaults and a starting standard deviation of
`sigma0 = 0.5` in every variable, and `cma-relative`, with that deviation scaled
by the size of each variable at the start (`x_scale = abs(x0)`, 1 where `x0` is
0), as the variables of the NIST problems range from about 1e-6 to 1e3
(`cma relative` with `--nist-settings`). Both are seeded (`seed = 0`), so a run
is repeatable, and their budget is cma's `maxfevals`, 20,000 evaluations in
every preset, which cma checks after each generation. Like NLopt's, they run
with `final_poll=True`. For example:

```bash
python -m piazzi.benchmark run --mgh-settings --solver cma --solver cma-relative --out mgh-cma.json
python -m piazzi.benchmark run --nist-settings --suite nist --solver cma --solver "cma relative" --out nist-cma.json
```

The JSON report has a schema version, run metadata, a problem table and
one row per solver and starting point. The three evaluation counts come
directly from the solver. On least-squares problems all adapters use the
same half-squared residual norm, including the scalar minimisers. Failures
and unsupported solver/problem combinations are recorded as rows so an
individual solver failure does not stop the sweep. `solved` uses known
optima where available, separately from the solver's convergence flag: the
`converged` status is what the solver reported, which the report does not check
(see [issue 151](https://github.com/cai4cai/torch-piazzi/issues/151)). The run
metadata records the command line, so that a report can be repeated.

`python -m piazzi.benchmark report report.json --html report.html` writes an
interactive page that works offline, and the {doc}`published reports
<../benchmark-reports>` show the archived runs in the same way, with a
selector for the piazzi version and the runner: see
[Reading a report](#reading-a-report) below. Commit the JSON
at `docs/benchmarks/<version>/<runner>.json` to include it in the Sphinx build:

```bash
uv run python -m piazzi.benchmark run --mgh-settings --runner linux-x86-cpu \
  --out docs/benchmarks/<version>/linux-x86-cpu.json
```

Replace `<version>` with the piazzi version without its local part (the
`+g...` suffix of a development build: the commit is recorded in the report)
and choose a runner label that identifies the machine and device. The report
records the Python and PyTorch versions, device, dtype, solver settings and
command used for that run. The counts of a run can differ on another platform,
since rounding differs between CPUs, libraries and PyTorch builds.

The CLI uses the same eight BAL problems as the benchmark registry and regression tests.
A BAL problem has no certified optimum: its runs are scored against the lowest cost known
(`metadata["best_known_cost"]`, recorded in the report as `best_known_cost`), as the
regression test scores them, and a run at or below it has the most digits. A problem with
neither (`scipy.bvp`, the scalar-only problems) is scored against the best cost that any run
of it reached in the sweep, recorded as `best_observed_cost`: an empirical reference that
makes the best run solved by construction. The solver's own `converged` flag stays a
separate column.

The default starts are the first three of each problem (`--start` selects others). The report
is rewritten after each problem, so an interrupted run leaves what has run. A problem that
cannot be built (a download that failed, a start that does not exist) is listed under
`failures` in the report and printed to the standard error, the sweep goes on, and the
command exits with status 1. The git commit and dirty flag of a run are recorded only when
piazzi runs from its own checkout.

## Reading a report

A report shows the same runs in four views, under one row of filters: the
**measure** (the weighted cost of the evaluations, one kind of evaluation, or
the elapsed time),
the **problems** (a family such as `mgh` or `nist`, Gay's bounded variants
`mgh:bounded`, or a search on the name), and the **solvers** to compare
(ticked in the legend). Every view follows the filters.

A *case* is a problem from one starting point. A run *solves* its case when it
reaches the known optimum to the number of digits of its benchmark: 4 correct
digits of the cost for MGH and the SciPy problems, as Ceres Solver counts them,
5 correct digits of every parameter for NIST StRD, 4 digits of the lowest cost
known for BAL, and 4 digits of the best cost that any run of the report reached
for a problem with neither. Whether the solver *reported* convergence is a separate thing: a run can
stop with `converged=True` without solving its case (at another stationary
point, or on a stopping test that triggered too early, as in
[issue 151](https://github.com/cai4cai/torch-piazzi/issues/151)).

### Solved by which solver

The matrix has a row per problem and a block per solver, with a cell per
starting point. A solved run is shaded by its cost on the chosen measure
relative to the cheapest selected solver that solved the same case: the
strongest shade is the cheapest (or a tie with it), then within 2, 4 and 8
times, and beyond. The other cells say why the case was not solved, with a
glyph as well as a colour:

| Cell | Meaning |
|---|---|
| shaded `1` | solved, and the cheapest of the selected solvers on this case (or tied with it) |
| shaded | solved; the shade is its cost relative to the cheapest |
| outlined | solved, but the measure counts nothing for this solver (a least-squares solver has no `n_fun_grad`) |
| grey `·` | not solved, and the solver did not report convergence (budget or another stop) |
| red `!` | not solved, but the solver reported convergence |
| dark `×` | an exception, or a non-finite result |
| dashed | the solver did not run on this problem (no bounds, no residuals, ...) |

Hover over a cell for its numbers and message, and click a problem to list its
runs in the table below.

### Performance profiles

A performance profile (Dolan and Moré, 2002) compares solvers on a set of
cases $P$ in one picture. For each case $p$ and solver $s$, let $t_{p,s}$ be the
cost of the run (evaluations or time), or $\infty$ if it did not solve the
case. The *performance ratio* is the cost relative to the best solver on that
case,

$$
r_{p,s} = \frac{t_{p,s}}{\min_{s'} t_{p,s'}},
$$

and the profile of solver $s$ is the fraction of the cases that it solved within
a factor $\tau$ of the best,

$$
\rho_s(\tau) = \frac{\left|\{p \in P : r_{p,s} \le \tau\}\right|}{|P|}, \qquad \tau \ge 1.
$$

The report draws $\rho_s$ as a step function with $\tau$ on a log scale. Read
it from both ends:

- At $\tau = 1$, $\rho_s(1)$ is the fraction of the cases on which $s$ was the
  cheapest (a tie counts for every solver in it): its *efficiency*.
- At the right, $\rho_s(\tau)$ levels off at the fraction of the cases that $s$
  solved at all: its *robustness*. A case that no solver solved keeps every curve
  below 100 %.
- In between, $\rho_s(2)$ is the fraction solved within twice the cost of the
  best, and so on. A curve that is higher everywhere is better; curves that cross
  trade efficiency for robustness.

Hover over the plot to read every solver's $\rho_s(\tau)$ at a given $\tau$.

Every curve of a profile must be over the same cases, and the solvers do not
all run the same problems: the solvers that take bounds also run Gay's bounded
problems, which the others cannot. All solvers are selected at first, and the
report splits the cases by which of the selected solvers ran them, with a
performance profile, a data profile and a summary for each group. For the MGH
archive, that is the seven solvers of the unbounded problems on their 105 cases,
and `trf`, `lbfgs` and `dogleg-box` on the 30 bounded ones. Untick solvers or
filter the problems to compare others. A per-kind measure (`n_fun_grad`, `n_fun`,
`n_system`) compares only the solvers that count that kind: the least-squares
solvers count `n_fun` and `n_system`, the minimisers `n_fun_grad` and `n_fun`.
Evaluations of different kinds do not cost the same, so the default measure
weighs them, in units of one value-only evaluation, with the weights of
{meth}`piazzi.OptimizeResult.evaluation_cost`:

$$
\text{cost} = n_\text{fun} + 2\,n_\text{fun\_grad} + w\,n_\text{system}.
$$

A value and its gradient by reverse-mode autograd cost about two values. The
weight $w$ of an evaluation of second-order information depends on how the
solver builds it, and the runner records it with each run (`system_cost`):

| Solver | What `n_system` counts | $w$ |
|---|---|---:|
| `lm`, `gn`, `dogleg`, `trf`, SciPy's and PyPose's least squares | a dense Jacobian by forward-mode autograd | $1 + n$ |
| `lm-schur` and the other solvers of residual blocks | the Jacobians of the blocks | $1 + k$ |
| SciPy's Newton-type minimisers | a Hessian-vector product | 2 |

Here $n$ is the number of variables (the dimension of the tangent space on a
manifold) and $k$ the number that the residuals of one observation see
({attr}`piazzi.ResidualBlocks.observation_tangent_size`, 12 for a bundle
adjustment). These weights are a model: an objective whose gradient costs more
than two values (a renderer, for example) costs otherwise. The per-kind
measures count one kind without weights, for like-for-like comparisons, and
time includes everything but depends on the machine.

Two cautions (Gould and Scott, 2016). A performance profile compares each
solver with the best *of the selected ones*: adding or removing a solver can
change the curves of the others, and even their order beyond $\tau = 1$. And the
curve of a solver at $\tau = 2$ does not say that it is "twice as slow" as
another: only that it solved that fraction of the cases within twice the best
cost of all. To compare two solvers with each other, select only those two.

### Data profiles

A data profile (Moré and Wild, 2009) answers another question: what fraction of
the cases does a solver solve within a given budget? The budget is counted in
*simplex gradients*, $\alpha = t_{p,s} / (n_p + 1)$ with $n_p$ the number of
variables of the problem, the cost of estimating one gradient by forward
differences, so that problems of different sizes count alike:

$$
d_s(\alpha) = \frac{\left|\{p \in P : t_{p,s} \le \alpha\,(n_p + 1)\}\right|}{|P|}.
$$

Unlike a performance profile, the curve of a solver does not depend on the
other solvers. The report draws data profiles for the evaluation measures, not
for time.

### Summary and runs

The summary table of each group gives, on its cases, how many each solver
solved, on how many it was the cheapest, within 2 and 4 times the cheapest, and
how many it reported as converged without solving them. The runs table lists
every run that matches the filters; click a column heading to sort it, and
choose a status to see, say, only the runs that stopped on their budget.

### References

- E. D. Dolan and J. J. Moré, [Benchmarking optimization software with performance profiles](https://doi.org/10.1007/s101070100263), *Mathematical Programming* 91(2), 201-213, 2002.
- J. J. Moré and S. M. Wild, [Benchmarking derivative-free optimization algorithms](https://doi.org/10.1137/080724083), *SIAM Journal on Optimization* 20(1), 172-191, 2009.
- N. Gould and J. Scott, [A note on performance profiles for benchmarking software](https://doi.org/10.1145/2950048), *ACM Transactions on Mathematical Software* 43(2), article 15, 2016.
- A. S. Siqueira and D. Orban, [An introduction to BenchmarkProfiles.jl](https://jso.dev/tutorials/introduction-to-benchmarkprofiles/), JuliaSmoothOptimizers tutorials.

## Data

The NIST and BAL files are downloaded the first time that a problem needs them, and kept. They go to `PIAZZI_DATA_DIR` if that environment variable is set; otherwise to `data/downloads/` of the repository, when piazzi runs from a clone of it; otherwise to a per-user cache folder (`~/.cache/piazzi/downloads`, `~/Library/Caches/piazzi/downloads` or `%LOCALAPPDATA%\piazzi\downloads`). piazzi never writes into the folder that you started Python from. The sources, sizes and terms of use are in [`data/README.md`](https://github.com/cai4cai/torch-piazzi/blob/main/data/README.md).
