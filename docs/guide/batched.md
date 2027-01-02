# Many independent problems

{func}`piazzi.least_squares_batched`, {func}`piazzi.least_squares_system_batched` and {func}`piazzi.minimize_batched` solve many independent problems of the same shape in one run: one pose per frame or per slice, one curve per pixel, or many random restarts of one fit. Problem `i` starts from `x0[i]` and runs its own copy of the method (`"lm"`, `"gn"`, `"dogleg"` or `"trf"` for least squares, `"lbfgs"`, `"bfgs"` or `"hzcg"` for a scalar objective): its own damping, radius or line search, step acceptance, stopping rules, evaluation counts and message, as if it were solved alone. What is shared is the evaluation: each round, the problems that need the full system (or the value and gradient) are evaluated by one call of your batched function on just their rows, and those that need the loss alone by another.

```python
t = torch.linspace(0, 1, 20, dtype=torch.float64)
y = 2 * torch.exp(-torch.tensor([[1.0], [2.0], [3.0]], dtype=torch.float64) * t)  # three curves


def residuals(p, y):  # a batch of k points, with the rows of y that go with them
    return p[:, :1] * torch.exp(-p[:, 1:] * t) - y


res = piazzi.least_squares_batched(residuals, torch.ones(3, 2, dtype=torch.float64), args=(y,))
res.x, res.converged, res.message  # one row per problem
```

## The batched function

- `fun(x, *args)` receives `x` of shape `(k, *shape)` and returns residuals of shape `(k, ...)` (or, for {func}`piazzi.minimize_batched`, losses of shape `(k,)`). `k` changes from call to call: it is the number of problems that need that evaluation now. A problem that has stopped is never evaluated again.
- Data shared by every problem (a volume, a point-spread function, the sample times above) goes in a closure. Per-problem data goes in `args`: tensors, or nested containers of tensors, with a leading dimension of size `B`, which the solver slices with the same rows as `x`, in the same order. A function that needs each row's problem number gets it by passing `torch.arange(B)` (or frame IDs, or seeds) in `args`.
- **Rows are independent**: row `j` of the output depends only on row `j` of `x` and of `args`, and nothing is cached by position between calls.
- A function written for one problem becomes one for a batch with {func}`torch.func.vmap`; a kernel that is batched already (a renderer, a resampler of many slices at once) is used as it is.

Without `jac`, the Jacobian comes from forward-mode autodiff in one call of `fun` on the batch repeated `n` times (`n` the number of variables, or of tangent coordinates on a manifold), each copy moving along one coordinate. This relies on the rows being independent and needs no `vmap` of `fun`. On a manifold, the points move with the manifold's batched `plus` (see {class}`~piazzi.Manifold`). `jac(x, *args)` of shape `(k, m, n)` replaces it. {func}`piazzi.least_squares_system_batched` takes a batched system instead, `system(x, *args) -> (loss, g, H)` of shapes `(k,)`, `(k, n)` and `(k, n, n)`, and an optional batched `value_fun`.

The result, a {class}`~piazzi.BatchedOptimizeResult`, has the fields of an {class}`~piazzi.OptimizeResult` with a row per problem: tensors with a leading dimension of `B` (`x`, `fun`, the counts, `converged`), and lists (`message`, `aux`). `res.row(i)` is problem `i`'s own {class}`~piazzi.OptimizeResult`, and `res.evaluation_cost()` gives each problem's weighted count of evaluations, as {meth}`piazzi.OptimizeResult.evaluation_cost` does for one.

Robust losses, bounds (shared, or one row per problem, as a `(lb, ub)` pair or a tensor of `(min, max)` rows), manifolds, `has_aux` and the keyword arguments of {func}`piazzi.gauss_newton`, {func}`piazzi.dogleg` and {func}`piazzi.trf` work as for one problem. `callback(info)` is called after every iteration of each problem with its own {class}`~piazzi.IterationInfo`, whose `problem` is the problem's row of `x0`, and returning `True` stops that problem alone. `verbose=True` (or `verbose=k`) prints each problem's iterations (every `k`-th of them) with {func}`piazzi.print_progress`, under one header, with the problem's row of `x0` in a first column; a large batch prints a row per problem per iteration, so `k` thins it. `max_batch` caps the problems in one call, for functions whose batch would not fit in memory. `x_scale` is a float, a tensor of shape `(n,)` shared by all problems, or one of shape `(B, n)` with a scale per problem: each problem runs in its own scaled coordinates, as a single run does, and the normal equations of a call are rescaled for its problems (with autodiff, the Jacobian is taken in `x` and rescaled, as a single run does with `jac`). `x_scale="jac"` is not supported in batched runs: its scales are observed along one run; `method="trf"` refuses `x_scale` in batched runs as in single ones (it scales its variables itself). A linear solver that works on the Jacobian (`linear_solver="qr"` or `"lsmr"`) is refused, since a batched system gives the normal equations of each problem.

## Scalar objectives

{func}`piazzi.minimize_batched` is {func}`piazzi.minimize` for a batch: `fun(x, *args)` returns one loss per row, of shape `(k,)`, and each problem runs its own {func}`piazzi.lbfgs`, {func}`piazzi.bfgs` or {func}`piazzi.hzcg`, with the solver's settings in `options`, as in {func}`piazzi.minimize`.

```python
targets = torch.tensor([[1.0, 2.0], [-1.0, 0.5], [3.0, -2.0]], dtype=torch.float64)


def fun(x, target):  # one loss per row
    return ((x - target) ** 2).sum(-1) + 0.1 * (x**4).sum(-1)


res = piazzi.minimize_batched(fun, torch.zeros(3, 2, dtype=torch.float64), "lbfgs", args=(targets,))
res.x, res.converged, res.n_fun_grad  # 13, 11 and 13 evaluations: each problem's own
```

- **The gradients of a call come from one backward on the sum of its losses.** Because the rows are independent, that gives each row its own gradient. On a manifold, they are taken through one batched `plus` of tangent steps from the points (see {class}`~piazzi.Manifold`). Through {func}`piazzi.minimize` on the same batched function called on one row (`lambda x: fun(x[None], *rows)[0]`), a Euclidean problem takes the same path as in a batch run by the generators (`vectorised=False`, or fewer than 16 problems), bit for bit, since the reductions are those of the batched function either way. On a manifold, the batched `plus` can round differently from a single point's, depending on the PyTorch version, so a row can end a few ulps from its single run.
- **Armijo searches defer their gradients.** With `line_search="armijo"`, `"gll"` or `"zh_average"` (the default of `lbfgs` and `bfgs`), each trial is evaluated with its autograd graph kept, as in a single run. After a call of trials, the problems that accept theirs get their gradients from one backward through that call's graph, which is then let go, before the next call. A backward for some rows of a call costs about as much as one for all of them, so when the problems of a call are out of step (some accept, others reject and backtrack), the batch pays for backward passes that a loop would skip; the counts are those of single runs (a rejected trial is one `n_fun`, an accepted one `n_fun_grad`). The strong Wolfe and Hager-Zhang searches need the gradient of every trial, and have no such cost.
- `value_fun` goes in `options`, batched like `fun`. `bounds` (L-BFGS-B, `method="lbfgs"`) and `x_scale` are shared or given one row per problem, as for least squares. `callback`, `verbose` and `max_batch` work as above.
- `state_device` works as for least squares (below): each problem's solver state (its point, gradient and curvature history) stays on the CPU by default (see the timings below).
- `vectorised` works as for least squares: from 16 problems, `lbfgs`, `bfgs` and `hzcg` with any line search run in vectorised phases (below); with `bounds`, only problems of at most 4,000 variables do. On a manifold, a problem may then differ from its single run in the last bits.

## How it works, and what it costs

The solvers ({func}`piazzi.gauss_newton`, {func}`piazzi.dogleg`, {func}`piazzi.trf`, {func}`piazzi.lbfgs`, {func}`piazzi.bfgs` and {func}`piazzi.hzcg`) are written as generators: where they used to call your function, they yield a request for an evaluation and receive its output back. For one problem, a driver answers each request by calling your function, as before: the same calls in the same order, and the same results. For a batch, a driver runs one generator per problem, groups the pending requests by kind, and answers each group with one call. So each problem goes through exactly the code it would run alone, and a fix to a stopping rule applies to both.

Each problem's solver state is kept on `state_device`, the CPU by default, in the dtype of `x0`. The points of a call move to the device of `x0` together, and the results come back together (`g` and `H` to `solve_device` in `solve_dtype`), so the per-problem decisions never wait on the device problem by problem. Those decisions, and the solve of each problem's normal equations, still run once per problem in Python: about 0.4 ms per problem on the exponential fit below, whatever the batch size. For problems whose evaluation costs more than that, this is close to the cost of the evaluations alone.

The per-problem decisions read each problem's small tensors one at a time, which on an accelerator waits for the device at every read. `state_device` keeps the state elsewhere than the device of `x0`, where the user's function runs, as `solve_device` does for the normal equations; it must support the dtype of `x0` (MPS has no float64). On the exponential fits below on MPS in float32, keeping the state on MPS rather than the CPU made `lm` 7.6 to 10 times slower (512 and 2,048 problems) and `trf` 6.1 to 7.6 times slower, so the CPU is the default; a device whose small reads cost less, or problems with a larger state, may balance differently.

### Vectorised phases of the least-squares methods

For every `method`, the per-problem Python work can go too. With `vectorised=True`, or by default (`"auto"`) from 16 problems, the problems that are at the same stage advance together in tensor operations on one entry per problem: the linear solves in one batched LU (for `trf`, one batched eigendecomposition), the trial points, the acceptance test, the damping or radius update and the stopping tests. These are the rules of a single run, written once for numbers and for tensors, not a second solver: the trust-region loop once for `lm` and `dogleg`, each with its own step and update, Gauss-Newton's line-search loop, and Trust Region Reflective's loop. Dog-leg solves once per new point (its Gauss-Newton step, with the ridge raised where the solve gives no descent step) and, after a rejection, cuts the same path through the Cauchy and Gauss-Newton points at the smaller radius, for every problem at once. Gauss-Newton's problems search together: those whose full step fails the Armijo test (or the non-monotone one, `line_search="gll"` or `"zh_average"`) halve it and are evaluated again in one call, while the others move on to their next step. Trust Region Reflective decomposes the scaled curvature once per new point; each problem's step is then the Gauss-Newton step where it fits in the trust region, or one on its boundary, found by a short root finding whose evaluations are computed for all the problems at once. With bounds, a problem whose step leaves the box also weighs the reflected and the Cauchy steps.

The phases of `lm` and `dogleg` leave the rare rules to the generators: a failed solve, a Marquardt damping beyond the largest number of the solve dtype (which the generator rescales), a step that does not move `x` or repeats the last rejected point, and, for `lm`, the evidence at a minimiser that needs a Gauss-Newton step of its own and the noise-floor verdicts (dog-leg's need no solve, and the phases reach them themselves). A problem that meets one of them is handed to its generator, which resumes at the start of that iteration with the evaluations that the phases made, so nothing is evaluated twice, and runs the problem to its end. The phases of `gn` and `trf` implement every rule of the runs that they cover, and hand nothing off. On the tests' batches of 64 fits, in float32 and float64, with and without a `value_fun`, every problem of `lm`, `gn` and `dogleg` takes its generator's path bit for bit, hand-offs included. With `trf`, a problem's step can differ from its generator's in the last bits, because a single run's products with the eigenvectors round differently from batched ones: the messages and counts are the same, and the points agree to rounding, except for a rare problem that stops one iteration earlier or later at the noise floor of its loss (8 of 26,624 runs, all with a `step_tol` of 1e-12 or 0).

The phases cover `lm`, `gn` and traditional `dogleg` in the ellipsoid (not `dogleg_type="subspace"` or `region="box"`) without bounds, and `trf` with `tr_solver="exact"` (the default), with or without bounds, shared or one row per problem. They run without `callback`, `verbose` or `has_aux`, with a manifold and an `x_scale` shared by all problems, the default dense linear solver and the state on the CPU. Any other run uses the generators, and `vectorised=True` then raises a {class}`ValueError` that says why. `vectorised=False` always uses the generators. Below about 16 problems, the fixed cost of a round's tensor operations outweighs the per-problem work that they save.

### Vectorised phases of L-BFGS, BFGS and HZCG

For `method="lbfgs"` and `method="bfgs"` of {func}`piazzi.minimize_batched` the problems at the same stage advance together too: each problem's direction from its own curvature pairs (the two-loop recursion over a stack of each problem's pairs, newest last) or its own dense inverse Hessian, the first trial step, the Armijo test (against the reference loss of `"gll"` and `"zh_average"`), the backtracking by quadratic interpolation, the curvature update with its noise checks, and the stopping tests after a failed search or an accepted step. The rules are those of a single run, written once for numbers and tensors (in `piazzi._lbfgs` and `piazzi._line_search`). The trials of a round are one call of `fun` with its graph kept, and the problems that accept theirs get their gradients from one backward through it, as with the generators. The strong Wolfe and Hager-Zhang searches (`line_search="strong_wolfe"` and `"hager_zhang"`) branch too much to run as tensor masks, so each problem's search runs the rules of a single run's on numbers, as for `hzcg` below, and every trial is a value-and-gradient evaluation. Every rule of these runs is in the phases, so no problem leaves them. With `bounds` (L-BFGS-B), shared or one row per problem, the generalised Cauchy points and the subspace steps of a round are computed together for the problems that store as many curvature pairs, and each trial stays in its problem's box. The phases cover runs with or without `bounds`, without `callback`, `verbose`, `has_aux` or `value_fun`, with a manifold and an `x_scale` shared by all problems and the state on the CPU.

For `method="hzcg"` (with the Hager-Zhang search, `line_search="hager_zhang"`, the default, or the strong Wolfe search), the phases start each iteration of every problem together (its slope, step cap and first length), evaluate the trials of all the searches that wait for one in one call (every trial needs its gradient), reuse the evaluations of points already evaluated since the last accepted one, and apply the stopping tests, the cycle test and the conjugate update together. The search itself branches too much to run as tensor masks: each problem's search runs the rules of a single run's on numbers (a generator of the step lengths to try), and the phases answer the questions of all the searches at once (the loss and slope at a step, and whether two steps' points are told apart). The same conditions as for L-BFGS apply.

The generic minimisers compute their dot products as a product and a sum over the last dimension, and the products of BFGS's inverse Hessian with one batched matrix product (a batch of one in a single run), in single runs and in the phases alike (`torch.dot` and a plain `H @ v`, which no batched operator reproduces, round differently; L-BFGS-B's Cauchy point and subspace step take sums of elementwise products for the small matrix products too, up to about 160 variables with 10 pairs, and leave the larger ones to the BLAS, so larger bounded problems can differ from their generators in the last bits), so on the tests' batches of 64 Rosenbrock problems, in float32 and float64, every problem in the phases takes its generator's path bit for bit, as it does on NIST's BoxBOD, whose searches go round cycles at the rounding floor. On a manifold, the phases retract with one batched `plus`, which can round differently, so a problem can differ from its generator in the last bits, and its path can diverge near a tolerance. All 4,000 float32 registrations on SE(3) of the slow sweep test (1,000 for each of four orders of computing the residual) still converge at their minimisers with `lbfgs` in the phases, with `step_tol=1e-6` and with the default options.

Batched products and reductions can round differently from one problem at a time, and the result of a batched kernel can depend on how many rows share the call. A problem solved in a batch can then differ from its single-problem run in the last bits, and its path can diverge near a tolerance (an extra iteration, a different verdict). Compare batched results with single-problem ones to a tolerance, and rate-based tests by their failure rates, not by seeds.

## Timings

Fits of `a exp(-b t)` to 24 noisy samples, two parameters, from `(1, 1)`, with Levenberg-Marquardt (`lm`) and Trust Region Reflective (`trf`): a loop over {func}`piazzi.least_squares` against one call of {func}`piazzi.least_squares_batched`. Medians of five runs after a warm-up (three for the loops of 512 problems or more), one CPU thread, an Apple M2 Pro, PyTorch 2.15.

| Method | Device, dtype | Jacobian | Problems | Loop (ms) | Batched (ms) | Speed-up |
|---|---|---|---:|---:|---:|---:|
| `lm` | CPU, float64 | analytic | 512 | 234 | 198 | 1.2 |
| `lm` | CPU, float64 | autodiff | 512 | 1,265 | 227 | 5.6 |
| `lm` | CPU, float64 | autodiff | 2,048 | 5,036 | 944 | 5.3 |
| `lm` | MPS, float32 | analytic | 512 | 3,548 | 282 | 12.6 |
| `lm` | MPS, float32 | autodiff | 2,048 | 20,408 | 1,150 | 17.7 |
| `trf` | CPU, float64 | analytic | 512 | 420 | 352 | 1.2 |
| `trf` | CPU, float64 | autodiff | 2,048 | 5,751 | 1,552 | 3.7 |
| `trf` | MPS, float32 | analytic | 512 | 4,606 | 436 | 10.6 |
| `trf` | MPS, float32 | autodiff | 2,048 | 23,808 | 1,657 | 14.4 |

With an analytic Jacobian on the CPU, the evaluation is so cheap that the per-problem work dominates either way (about 0.4 ms per problem for `lm` and 0.7 ms for `trf`, which does more work per iteration). With autodiff, one batched forward-mode call replaces a `jacfwd` per problem. On MPS, where every small operation of the loop waits on the device, the batch moves that work to the CPU.

The float32 rigid registrations of the slow test `test_float32_registration_sweep_converges` (30 points on SE(3), 1,000 seeds for each of four ways of computing the residual), with autodiff, in one call of 1,000 problems per order against a loop (the ranges are over the four orders):

| Method | Device | Loop (s) | Batched (s) | Speed-up | Problems not at the minimiser |
|---|---|---:|---:|---:|---|
| `lm` | CPU | 15.8 to 16.7 | 1.25 to 1.41 | 11.7 to 13.0 | none, either way |
| `lm` | MPS | 45.4 to 49.0 | 1.37 to 1.47 | 30.8 to 34.5 | none, either way |
| `trf` | CPU | 27.2 to 28.7 | 2.87 to 3.08 | 9.2 to 9.7 | none, either way |
| `trf` | MPS | 73.8 to 75.9 | 2.84 to 2.96 | 25.3 to 26.4 | none, either way |

The `lm` and `trf` rows of these two tables are the generators (`vectorised=False`, the only mode when they were measured). The vectorised phases on the same exponential fits, against the generators and the vectorised Levenberg-Marquardt of PR 181 (which has none of the rare rules), with an analytic Jacobian unless stated, medians of five runs after a warm-up:

| Device, dtype | Problems | Generators (ms) | Phases (ms) | Speed-up | PR 181 (ms) |
|---|---:|---:|---:|---:|---:|
| CPU, float64 | 1 | 0.8 | 2.8 | 0.3 | 2.5 |
| CPU, float64 | 16 | 5.4 | 2.9 | 1.9 | |
| CPU, float64 | 512 | 226 | 8.8 | 25.6 | 7.7 |
| CPU, float64 | 2,048 | 905 | 17.4 | 52.1 | 14.8 |
| CPU, float64, autodiff | 2,048 | 944 | 20.7 | 45.6 | |
| MPS, float32 | 512 | 312 | 107 | 2.9 | 192 |
| MPS, float32 | 2,048 | 1,079 | 269 | 4.0 | 209 |

The phases of `dogleg` on the same fits, measured in another session, with `lm`'s measured alongside (the machine ran slower than for the table above: `lm`'s phases took 10.4 and 18.6 ms on 512 and 2,048 problems, the same on `main` before dog-leg's phases):

| Method | Device, dtype | Jacobian | Problems | Generators (ms) | Phases (ms) | Speed-up |
|---|---|---|---:|---:|---:|---:|
| `dogleg` | CPU, float64 | analytic | 16 | 9.0 | 5.3 | 1.7 |
| `dogleg` | CPU, float64 | analytic | 512 | 284 | 11.9 | 23.9 |
| `dogleg` | CPU, float64 | analytic | 2,048 | 1,257 | 21.4 | 58.7 |
| `dogleg` | CPU, float64 | autodiff | 2,048 | 1,197 | 23.3 | 51.3 |
| `dogleg` | MPS, float32 | analytic | 512 | 355 | 108 | 3.3 |
| `dogleg` | MPS, float32 | analytic | 2,048 | 1,288 | 228 | 5.6 |
| `lm` | CPU, float64 | analytic | 2,048 | 776 | 20.8 | 37.2 |
| `lm` | MPS, float32 | analytic | 2,048 | 904 | 257 | 3.5 |

The phases of Gauss-Newton on the same fits, with `lm`'s measured alongside, on another machine (one thread of a cloud Intel Xeon at 2.8 GHz, several times slower than the M2 Pro and noisier: medians of 11 runs up to 32 problems and of three from 512, after a warm-up). Compare the two methods with each other here, not with the tables above:

| Method | Device, dtype | Jacobian | Problems | Generators (ms) | Phases (ms) | Speed-up |
|---|---|---|---:|---:|---:|---:|
| `gn` | CPU, float64 | analytic | 1 | 4.7 | 15.4 | 0.3 |
| `gn` | CPU, float64 | analytic | 8 | 22.0 | 24.0 | 0.9 |
| `gn` | CPU, float64 | analytic | 12 | 37.7 | 28.9 | 1.3 |
| `gn` | CPU, float64 | analytic | 16 | 47.2 | 13.7 | 3.4 |
| `gn` | CPU, float64 | analytic | 32 | 78.7 | 18.5 | 4.3 |
| `gn` | CPU, float64 | analytic | 512 | 1,574 | 37.9 | 41.5 |
| `gn` | CPU, float64 | analytic | 2,048 | 5,519 | 56.8 | 97.1 |
| `gn` | CPU, float64 | autodiff | 16 | 52.1 | 28.4 | 1.8 |
| `gn` | CPU, float64 | autodiff | 2,048 | 5,185 | 81.9 | 63.3 |
| `gn` | CPU, float32 | analytic | 8 | 19.5 | 19.2 | 1.0 |
| `gn` | CPU, float32 | analytic | 16 | 43.6 | 39.0 | 1.1 |
| `gn` | CPU, float32 | analytic | 32 | 74.5 | 26.1 | 2.9 |
| `gn` | CPU, float32 | analytic | 2,048 | 5,525 | 151 | 36.6 |
| `lm` | CPU, float64 | analytic | 16 | 45.2 | 15.8 | 2.9 |
| `lm` | CPU, float64 | analytic | 2,048 | 6,155 | 68.6 | 89.8 |
| `lm` | CPU, float32 | analytic | 2,048 | 7,075 | 1,154 | 6.1 |

The two break even at 8 to 16 problems, as `lm` does. In float32, where these fits end at the noise floor of the loss, Gauss-Newton gains more than `lm`: its phases weigh that evidence themselves, where `lm`'s hand those problems to their generators. On 250 of the float32 registrations on SE(3) (autodiff, `max_step=100`), `gn` takes 2.6 to 2.9 s in the generators and 0.51 to 0.65 s in the phases on that machine, 4.5 to 5.2 times faster over the four orders, with no problem off its minimiser either way.

The phases of Trust Region Reflective on the same fits, on that cloud machine with other jobs on its other cores, without bounds and with bounds that are active for many of the problems:

| Method | Bounds | Dtype (CPU) | Jacobian | Problems | Generators (ms) | Phases (ms) | Speed-up |
|---|---|---|---|---:|---:|---:|---:|
| `trf` | none | float64 | analytic | 1 | 9.1 | 25.6 | 0.4 |
| `trf` | none | float64 | analytic | 8 | 38.8 | 30.0 | 1.3 |
| `trf` | none | float64 | analytic | 12 | 71.8 | 31.8 | 2.3 |
| `trf` | none | float64 | analytic | 16 | 91.2 | 27.7 | 3.3 |
| `trf` | none | float64 | analytic | 32 | 260 | 62.5 | 4.2 |
| `trf` | none | float64 | analytic | 512 | 4,641 | 132 | 35.1 |
| `trf` | none | float64 | analytic | 2,048 | 14,884 | 139 | 107.0 |
| `trf` | none | float64 | autodiff | 16 | 136 | 47.8 | 2.8 |
| `trf` | none | float64 | autodiff | 2,048 | 16,919 | 240 | 70.6 |
| `trf` | none | float32 | analytic | 1 | 8.6 | 22.0 | 0.4 |
| `trf` | none | float32 | analytic | 8 | 57.5 | 55.7 | 1.0 |
| `trf` | none | float32 | analytic | 16 | 104 | 70.9 | 1.5 |
| `trf` | none | float32 | analytic | 32 | 282 | 75.6 | 3.7 |
| `trf` | none | float32 | analytic | 512 | 3,988 | 213 | 18.8 |
| `trf` | none | float32 | analytic | 2,048 | 17,404 | 195 | 89.3 |
| `trf` | `(0, 1.4)` | float64 | analytic | 1 | 14.9 | 32.8 | 0.5 |
| `trf` | `(0, 1.4)` | float64 | analytic | 8 | 92.1 | 47.4 | 1.9 |
| `trf` | `(0, 1.4)` | float64 | analytic | 12 | 132 | 47.5 | 2.8 |
| `trf` | `(0, 1.4)` | float64 | analytic | 16 | 266 | 58.7 | 4.5 |
| `trf` | `(0, 1.4)` | float64 | analytic | 32 | 498 | 75.5 | 6.6 |
| `trf` | `(0, 1.4)` | float64 | analytic | 512 | 7,932 | 153 | 51.7 |
| `trf` | `(0, 1.4)` | float64 | analytic | 2,048 | 29,513 | 272 | 108.5 |
| `trf` | `(0, 1.4)` | float64 | autodiff | 16 | 248 | 113 | 2.2 |
| `trf` | `(0, 1.4)` | float64 | autodiff | 2,048 | 30,484 | 309 | 98.6 |
| `trf` | `(0, 1.4)` | float32 | analytic | 1 | 17.5 | 40.0 | 0.4 |
| `trf` | `(0, 1.4)` | float32 | analytic | 8 | 58.0 | 33.4 | 1.7 |
| `trf` | `(0, 1.4)` | float32 | analytic | 16 | 210 | 82.6 | 2.5 |
| `trf` | `(0, 1.4)` | float32 | analytic | 32 | 298 | 77.1 | 3.9 |
| `trf` | `(0, 1.4)` | float32 | analytic | 512 | 5,707 | 173 | 33.0 |
| `trf` | `(0, 1.4)` | float32 | analytic | 2,048 | 18,975 | 206 | 92.2 |

The two break even below 8 problems in float64 and at about 8 in float32, so the threshold of 16 is safe for `trf` too. With bounds, the generators take about twice as long per problem (more iterations, and three candidate steps where one leaves the box), and the phases gain as much. On 250 of the float32 registrations on SE(3) (autodiff), `trf` takes 5.2 to 6.2 s in the generators and 0.48 to 0.67 s in the phases, 8 to 11 times faster over the four orders, with no problem off its minimiser either way.

On the float32 registrations, `lm`'s phases take 0.41 to 0.51 s per 1,000 problems on the CPU and on MPS, against 1.27 to 1.39 s for the generators (2.6 to 3.1 times faster, with no problem off its minimiser either way): there the autodiff evaluations on SE(3) are most of the time.

### Scalar objectives

The same float32 registrations with {func}`piazzi.minimize_batched` (`lbfgs`, Armijo, `max_iter=2000`, `step_tol=1e-6`, the gradient from autograd), one call of 1,000 problems per order against a loop of {func}`piazzi.minimize`, one CPU thread, the same machine. On MPS, with the problems' states on the CPU (the default) or on the device (`state_device="mps"`). The loops ran 100 problems per order on the CPU and 20 of one order on MPS; MPS was timed on one order.

| Device | States | Loop (ms per problem) | Batched (ms per problem) | Speed-up | Problems not at the minimiser |
|---|---|---:|---:|---:|---|
| CPU | CPU | 126 to 131 | 55.8 to 56.7 | 2.2 to 2.3 | none, either way |
| MPS | CPU | 1,801 | 125.5 | 14.4 | none, either way |
| MPS | MPS | 1,801 | 930.4 | 1.9 | none, either way |

A registration takes about 200 L-BFGS iterations, and the per-problem work of its rules (the two-loop recursion, the trial points on SE(3), the stopping tests) is about 0.28 ms per iteration whatever the batch: on the CPU that is most of the batched time, so the batch gains less than with `lm`, whose runs are a few iterations long. With the states on MPS, every scalar decision of every problem waits on the device. The table above is of the generators (`vectorised=False`, the only mode when it was measured). The vectorised phases take that work away: on the same registrations (two of the orders, one call of 1,000 problems each, one CPU thread, the states on the CPU):

| Device | Generators (s per 1,000 problems) | Phases (s per 1,000 problems) | Speed-up | Problems not at the minimiser, generators and phases |
|---|---:|---:|---:|---|
| CPU | 59.0 to 59.6 | 2.37 to 2.68 | 22 to 25 | none; 1 per order |
| MPS | 129 to 138 | 6.5 to 8.3 | 16 to 21 | 1 in one order; none |

These were measured while single runs still took their dot products from `torch.dot`, which rounds differently (the generators now pass the sweep on the CPU, and the phases still miss one problem per order).

On the Rosenbrock problems of the tests (4 variables, `max_iter=300`, float64, one CPU thread, the best of two or three runs), the phases are 12 and 48 times faster than the generators for `lbfgs` on 512 and 2,048 problems (154 and 169 ms against 1,862 and 8,021 ms), 18 and 37 times for `bfgs` (82 and 164 ms against 1,452 and 6,122 ms), and as fast on 16. For `hzcg` (`max_iter=2000`, about 230 evaluations per problem), they are 7.5 and 6.7 times faster on 512 and 2,048 problems (1,468 and 6,444 ms against 10,967 and 43,328 ms) and 1.2 times on 16: the rules of each problem's Hager-Zhang search still run in Python, and are most of the remaining time.

With bounds (L-BFGS-B), on the same Rosenbrock problems in the box `(0, 0.8)`, which is active at every solution, on another machine (one thread of a cloud Intel Xeon at 2.1 GHz, medians of three to seven runs, one run of the generators from 512 problems):

| Dtype (CPU) | Problems | Generators (ms) | Phases (ms) | Speed-up |
|---|---:|---:|---:|---:|
| float64 | 1 | 22.7 | 35.7 | 0.6 |
| float64 | 8 | 131 | 64.3 | 2.0 |
| float64 | 16 | 257 | 69.2 | 3.7 |
| float64 | 32 | 516 | 79.5 | 6.5 |
| float64 | 512 | 8,307 | 342 | 24.3 |
| float64 | 2,048 | 34,274 | 1,337 | 25.6 |
| float32 | 1 | 20.6 | 32.8 | 0.6 |
| float32 | 8 | 115 | 59.5 | 1.9 |
| float32 | 16 | 223 | 67.4 | 3.3 |
| float32 | 32 | 442 | 78.6 | 5.6 |
| float32 | 512 | 7,006 | 302 | 23.2 |

The gain shrinks as the problems grow, because the tensor work of each problem outweighs its Python work. On a separable quartic in a box, 25 iterations in float64 on the same machine, the phases and the generators break even between 3,000 and 5,000 variables, so `"auto"` uses the generators above 4,000:

| Problems | Variables | Generators (ms) | Phases (ms) | Speed-up |
|---:|---:|---:|---:|---:|
| 16 | 1,000 | 663 | 236 | 2.8 |
| 16 | 3,000 | 925 | 735 | 1.3 |
| 16 | 5,000 | 1,266 | 1,312 | 0.96 |
| 16 | 20,000 | 3,904 | 6,721 | 0.58 |
| 64 | 1,000 | 3,155 | 996 | 3.2 |
| 64 | 3,000 | 3,713 | 3,214 | 1.2 |
| 64 | 10,000 | 9,342 | 12,724 | 0.73 |

A problem with many variables: TV-regularised denoising of 8 images (`0.5 |x - y|^2 + 0.1 sum(sqrt(0.01 + |grad x|^2))`), 100 L-BFGS iterations with Armijo, float32, medians of three runs after a warm-up.

| Device | Variables per problem | Loop (s) | Batched, states on the CPU (s) | Batched, states on the device (s) |
|---|---:|---:|---:|---:|
| CPU | 65,536 | 0.83 | 1.00 | |
| CPU | 1,048,576 | 13.66 | 19.22 | |
| MPS | 65,536 | 4.65 | 1.59 | 3.18 |
| MPS | 1,048,576 | 8.05 | 6.28 | 6.55 |

Keeping the states on the CPU was the faster placement on every workload measured, even at a million variables per problem, where each gradient crosses to the CPU and each problem's history is applied there: the device saves those transfers but waits on every scalar decision. On the CPU, the batch is slower than the loop for these large problems. The Armijo trials of a call defer their gradients, and the problems of a call are out of step: a backward through the call's graph computes every row's gradient while only those that accepted need it (with 262,144 variables, 2.4 s of backward passes against 0.6 s in the loop). With strong Wolfe or Hager-Zhang every trial needs its gradient and there is no such waste; on MPS, the batch still wins.
