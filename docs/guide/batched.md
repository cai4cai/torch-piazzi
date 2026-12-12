# Many independent problems

{func}`piazzi.least_squares_batched` and {func}`piazzi.least_squares_system_batched` solve many independent problems of the same shape in one run: one pose per frame or per slice, one curve per pixel, or many random restarts of one fit. Problem `i` starts from `x0[i]` and runs its own copy of the method (`"lm"`, `"gn"`, `"dogleg"` or `"trf"`): its own damping or radius, step acceptance, line search, stopping rules, evaluation counts and message, as if it were solved alone. What is shared is the evaluation: each round, the problems that need the full system are evaluated by one call of your batched function on just their rows, and those that need the loss alone by another.

```python
t = torch.linspace(0, 1, 20, dtype=torch.float64)
y = 2 * torch.exp(-torch.tensor([[1.0], [2.0], [3.0]], dtype=torch.float64) * t)  # three curves


def residuals(p, y):  # a batch of k points, with the rows of y that go with them
    return p[:, :1] * torch.exp(-p[:, 1:] * t) - y


res = piazzi.least_squares_batched(residuals, torch.ones(3, 2, dtype=torch.float64), args=(y,))
res.x, res.converged, res.message  # one row per problem
```

## The batched function

- `fun(x, *args)` receives `x` of shape `(k, *shape)` and returns residuals of shape `(k, ...)`. `k` changes from call to call: it is the number of problems that need that evaluation now. A problem that has stopped is never evaluated again.
- Data shared by every problem (a volume, a point-spread function, the sample times above) goes in a closure. Per-problem data goes in `args`: tensors, or nested containers of tensors, with a leading dimension of size `B`, which the solver slices with the same rows as `x`, in the same order. A function that needs each row's problem number gets it by passing `torch.arange(B)` (or frame IDs, or seeds) in `args`.
- **Rows are independent**: row `j` of the output depends only on row `j` of `x` and of `args`, and nothing is cached by position between calls.
- A function written for one problem becomes one for a batch with {func}`torch.func.vmap`; a kernel that is batched already (a renderer, a resampler of many slices at once) is used as it is.

Without `jac`, the Jacobian comes from forward-mode autodiff in one call of `fun` on the batch repeated `n` times (`n` the number of variables, or of tangent coordinates on a manifold), each copy moving along one coordinate. This relies on the rows being independent and needs no `vmap` of `fun`. On a manifold, the points move with the manifold's batched `plus` (see {class}`~piazzi.Manifold`). `jac(x, *args)` of shape `(k, m, n)` replaces it. {func}`piazzi.least_squares_system_batched` takes a batched system instead, `system(x, *args) -> (loss, g, H)` of shapes `(k,)`, `(k, n)` and `(k, n, n)`, and an optional batched `value_fun`.

Robust losses, bounds (shared, or one row per problem), manifolds, `has_aux` and the keyword arguments of {func}`piazzi.gauss_newton`, {func}`piazzi.dogleg` and {func}`piazzi.trf` work as for one problem. `callback(info)` is called after every iteration of each problem with its own {class}`~piazzi.IterationInfo`, whose `problem` is the problem's row of `x0`, and returning `True` stops that problem alone. `verbose=True` (or `verbose=k`) prints each problem's iterations (every `k`-th of them) with {func}`piazzi.print_progress`, under one header, with the problem's row of `x0` in a first column; a large batch prints a row per problem per iteration, so `k` thins it. `max_batch` caps the problems in one call, for functions whose batch would not fit in memory. `x_scale` is a float, a tensor of shape `(n,)` shared by all problems, or one of shape `(B, n)` with a scale per problem: each problem runs in its own scaled coordinates, as a single run does, and the normal equations of a call are rescaled for its problems (with autodiff, the Jacobian is taken in `x` and rescaled, as a single run does with `jac`). `x_scale="jac"` is not supported in batched runs: its scales are observed along one run; `method="trf"` refuses `x_scale` in batched runs as in single ones (it scales its variables itself). The generic minimisers (`lbfgs`, `bfgs`, `hzcg`) have no batched mode yet.

## How it works, and what it costs

The solvers of {func}`piazzi.gauss_newton`, {func}`piazzi.dogleg` and {func}`piazzi.trf` are written as generators: where they used to call your function, they yield a request for an evaluation and receive its output back. For one problem, a driver answers each request by calling your function, as before: the same calls in the same order, and the same results. For a batch, a driver runs one generator per problem, groups the pending requests by kind, and answers each group with one call. So each problem goes through exactly the code it would run alone, and a fix to a stopping rule applies to both.

Each problem's solver state is kept on the CPU, in the dtype of `x0`. The points of a call move to the device of `x0` together, and the results come back together (`g` and `H` to `solve_device` in `solve_dtype`), so the per-problem decisions never wait on the device problem by problem. Those decisions, and the solve of each problem's normal equations, still run once per problem in Python: about 0.4 ms per problem on the exponential fit below, whatever the batch size. For problems whose evaluation costs more than that, this is close to the cost of the evaluations alone.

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
