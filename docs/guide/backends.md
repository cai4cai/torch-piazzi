# Third-party backends

piazzi also has thin wrappers around third-party solvers, so you can compare backends on the same problem. Each wrapper takes PyTorch functions (converting to the backend's arrays where it needs them) and returns the same {class}`~piazzi.OptimizeResult` as the native solvers. The backends are optional dependencies, and `import piazzi` does not load them.

```bash
pip install "piazzi[scipy,torchmin,nlopt,cma]"
```

```python
import piazzi.scipy

res = piazzi.scipy.least_squares(fun, x0, loss="cauchy", f_scale=0.1)  # same fun and x0 as piazzi.least_squares
res = piazzi.scipy.minimize(cost, x0, method="L-BFGS-B")  # same cost and x0 as piazzi.minimize

import piazzi.torchmin

res = piazzi.torchmin.minimize(cost, x0, "trust-exact")
res = piazzi.minimize(cost, x0, method="torchmin-trust-exact")  # the same, by name

import piazzi.nlopt

res = piazzi.nlopt.minimize(cost, x0, "LN_BOBYQA", options={"maxeval": 500})

import piazzi.cma

res = piazzi.cma.minimize(cost, x0, sigma0=0.3, options={"maxfevals": 5000, "seed": 1})
```

## SciPy

{func}`piazzi.scipy.least_squares` wraps {func}`scipy.optimize.least_squares`:

- `fun` and the result use tensors. The Jacobian comes from forward-mode autodiff by default, as in {func}`piazzi.least_squares`; `jac` can also be a PyTorch callable or SciPy's `"2-point"` / `"3-point"`.
- A PyTorch `loss` callable is supported, with derivatives from autograd.
- `bounds`, `x_scale` and `diff_step` may hold tensors.
- `callback(info)` and `verbose=` work as for the native solvers (SciPy 1.16 or later); piazzi's `verbose` takes the place of SciPy's own.
- Other keyword arguments (`method`, `ftol`, ...) go to SciPy, and `result.raw` holds SciPy's own result.

{func}`piazzi.scipy.minimize` wraps {func}`scipy.optimize.minimize`, with the calling convention of {func}`piazzi.minimize` and any SciPy method:

- By default each evaluation returns the value and its autograd gradient together; gradient-free methods (Nelder-Mead, Powell, COBYLA, COBYQA) get no gradient.
- Second-order information comes from autograd too: with neither `hess` nor `hessp` given, Newton-CG, trust-ncg and trust-krylov use exact Hessian-vector products (`hessp="autodiff"`, a double backward pass), and trust-exact and dogleg the exact Hessian (`hess="autodiff"`). Pass `hess=None` for SciPy's own behaviour (finite-difference Hessian-vector products for Newton-CG, an error for the trust-region methods), `hess="2-point"`, or a callable or `scipy.optimize.BFGS()`. Autodiff Hessians differentiate the gradient again, so they need a twice-differentiable objective: a custom `autograd.Function` without a double backward raises, and a piecewise-linear one (`relu`, `abs`) has zero curvature almost everywhere. Try `hess=None` (Newton-CG) or `hess="2-point"` in those cases. Hessian-vector products reuse the graph of the gradient evaluation at the same point.
- `callback(info)` gets an {class}`~piazzi.IterationInfo` and can stop the run by returning `True`, and `verbose=True` prints a table of the run as for the native solvers.
- `bounds` may hold tensors, and other keyword arguments (`tol`, `constraints`, ...) go to SciPy, with SciPy's `options`.

The wrappers count the calls they make rather than relaying SciPy's `nfev` / `njev` / `nhev`, so finite-difference evaluations are included in `n_fun`, and Hessian (or Hessian-vector product) evaluations appear in `n_system`. Derivative-free minimisers run the objective under `torch.no_grad()` and count actual calls in `n_fun`. They expect a deterministic objective: repeated requests reuse the saved loss. Auxiliary outputs are retained for the eight most recent calls, the lowest value and the point SciPy last reported as its iterate, which `callback` receives with its saved value and auxiliary output. Any call needed to obtain the final point's loss or missing auxiliary output also counts in `n_fun`.

SciPy works in float64 on the CPU; the wrappers convert at each call, and `fun` runs in the dtype and on the device of `x0`.

**`x_scale` and manifolds.** The wrappers use what SciPy supports itself and adapt the rest; the [manifolds guide](manifolds.md#third-party-backends) explains the strategy.

- {func}`piazzi.scipy.least_squares` passes `x_scale` to SciPy unchanged, with or without a manifold: a float, a tensor, or `"jac"` (SciPy's scaling by the columns of the Jacobian). Without it, SciPy uses its own default: 1, or `"jac"` for `method="lm"` from SciPy 1.16.
- {func}`piazzi.scipy.minimize` has no `x_scale` in SciPy, so SciPy works in `y = x / x_scale`, an exact change of variables: `fun` receives `x0 + x_scale * (y - y0)`, `bounds` are converted by the same map, and a callable `jac`, `hess` or `hessp` by the chain rule. `constraints` do not combine with it.
- With `manifold=`, both optimise the tangent coordinates `delta` of a chart fixed at `x0`, `x = manifold.plus(x0, delta)`, for the whole run, since SciPy runs its own loop. Away from `x0` the chart distorts directions, which SciPy's model does not know about, and SciPy's tolerances relative to its variables, such as `xtol`, are relative to `delta`, the distance from `x0`, so they are stricter near the start. Nelder-Mead's first simplex is then `0.05` along each tangent coordinate (SciPy's own default would be 0.00025 at `delta = 0`, which stalls in float32). Finite bounds, `constraints`, `jac_sparsity` and callable derivatives (which would be with respect to `x`, not `delta`) are not supported with a manifold.

In every case, the objective, callbacks and `result.x` see `x` itself, and `result.raw` keeps SciPy's own variables.

## PyPose

{func}`piazzi.pypose.least_squares` runs [PyPose](https://github.com/pypose/pypose)'s `pypose.optim.GaussNewton` (`method="gn"`) or `pypose.optim.LevenbergMarquardt` (`method="lm"`, the default) on a residual function, with the calling convention of {func}`piazzi.least_squares` (`pip install "piazzi[pypose]"`):

```python
import piazzi.pypose

res = piazzi.pypose.least_squares(fun, x0, method="lm", solver="cholesky", strategy="adaptive")
```

- `solver` takes `"pinv"`, `"lstsq"`, `"cholesky"` or `"cg"` (or a PyPose solver object), and `strategy` the damping strategy of Levenberg-Marquardt, `"constant"`, `"adaptive"` or `"trust_region"` (or a PyPose strategy object). `solver_options` and `strategy_options` hold their constructor arguments.
- Everything runs on the device and in the dtype of `x0`, including PyPose's linear solves (piazzi's native solvers solve in float64 on the CPU by default).
- The cost is `0.5 * sum(r^2)` as in {func}`piazzi.least_squares` (PyPose's own loss is twice that), and `callback(info)` and `verbose=` work as for the native solvers. Robust kernels and weights are not wrapped.

**Manifolds: piazzi's conventions, PyPose's updates.** The wrapper makes PyPose behave like piazzi rather than following PyPose's own approach. In PyPose, the variables are `LieTensor` parameters of an `nn.Module` (a pose stored as a translation and a quaternion, 7 numbers), and the cost is written with group operations on them. Here, as for the native solvers (see {doc}`manifolds`), `x0`, the point `fun` receives, `info.x` and `result.x` are plain tensors in their stored form, a 4 x 4 matrix for a pose, and the manifold is given as `manifold=`. The wrapper converts the point to a `LieTensor` for PyPose and back, and lets PyPose apply its own update, `X <- Exp(delta) X` (on the left, with the group exponential). It does not emulate other updates, so a manifold is accepted only where that update is exactly its `plus`. {class}`piazzi.pypose.SE3` (`pivot=` optional) and {class}`piazzi.pypose.SO3` build these settings of {class}`~piazzi.SE3` and {class}`~piazzi.SO3`; they are ordinary piazzi manifolds, so the native solvers accept them too:

| `manifold=` | What PyPose optimises | Update |
|---|---|---|
| `None` or {class}`~piazzi.Euclidean` | the plain tensor `x` (or `y = x / x_scale` with `x_scale=`) | `x <- x + delta` |
| {class}`~piazzi.SE3` with `side="left"`, `retraction="exp"` and no pivot | a `pypose.SE3` | `T <- Exp(delta) T` |
| {class}`~piazzi.SE3` with `side="left"`, `retraction="exp"` and a pivot `c` | a `pypose.SE3` holding `Y = C^-1 T`, with `C` the translation by `c` | `Y <- Exp(delta) Y`, which is `T <- C Exp(delta) C^-1 T` |
| {class}`~piazzi.SO3` with `side="left"` | a `pypose.SO3` | `R <- Exp(delta) R` |
| anything else, including the default {class}`~piazzi.SE3` (`side="right"`, `retraction="decoupled"`) | (raises `ValueError`) | |

With a pivot, `fun` receives `T = C Y`, so PyPose's own update of `Y` is exactly the pivoted update of `T`, a rotation about `c`. The step `delta` is the tangent vector of `piazzi.SE3`'s own `plus`, and the stopping test measures it. Put the pivot at the centre of the object, as for the native solvers (see {doc}`manifolds`): a left update with no pivot rotates about the world origin, which couples rotation and translation for an object far from it. `x0` is first moved onto the manifold with `manifold.project`, as the native solvers do. PyPose stores the rotation as a quaternion, so the matrices `fun` receives are rebuilt from it and can differ from `x0` by rounding. The wrapper never runs PyPose in a fixed chart about `x0`: a manifold PyPose cannot update raises instead. `x_scale` works on plain vectors, where PyPose optimises `y = x / x_scale` and `fun` receives `x0 + x_scale * (y - y0)`, an exact change of variables (so `fun` receives `x0` itself first, and the step test of `step_tol` is relative to `max|y|`). PyPose has no way to scale its Lie group updates, so `x_scale` with {class}`~piazzi.SE3` or {class}`~piazzi.SO3` raises. Gauss-Newton steps do not depend on `x_scale` anyway; it only changes how Levenberg-Marquardt damps.

`x0` can also be a `pypose.LieTensor`, without `manifold=` or `x_scale=`, for a cost written with PyPose's group operations: `fun` then receives a `LieTensor` and `result.x` is one, as in PyPose.

PyPose's optimisers take one step per call and have no stopping rules or line search, and their `step` evaluates the model at the same point several times (for the residuals, inside the Jacobian and for the loss). The wrapper therefore adds what piazzi's guarantees need:

- **Stopping and convergence.** It runs up to `max_iter` steps and accepts a step only if the cost went down. The run converges when an accepted step is below `step_tol` (relative to `max|x|`, or `max|y|` with `x_scale`; absolute in the tangent space of a Lie group) and lowered the cost by less than `step_tol` times itself, or the cost is zero. A step that does not decrease the cost is undone (the previous point is returned) and ends the run unconverged, unless it is below `step_tol` and within rounding noise of the old cost, which counts as converged. Gauss-Newton takes full steps, so from a bad start it can diverge: the wrapper then returns the starting point and says so in `message`. A non-finite cost is never accepted, and `x` is never worse than `x0`.
- **Evaluation counts.** `n_system` counts the Jacobian evaluations (each also computes the residuals at its point), and `n_fun` the plain residual evaluations, every one at a point not evaluated before: the wrapper answers PyPose's repeated evaluations from a memo. Levenberg-Marquardt's rejected trials each cost one `n_fun`. `n_fun_grad` is always 0.

PyPose itself pins `torch==2.*` and depends on `pytest`; piazzi's tests run against PyPose 0.9.0 and 0.9.5. A step whose gradient `J^T r` is exactly zero at a nonzero cost (usually a `fun` that is not differentiable in `x`) ends the run unconverged, with a message saying so.

PyPose's Gauss-Newton and Levenberg-Marquardt are the same algorithms as {func}`piazzi.gauss_newton` and {func}`piazzi.levenberg_marquardt`, so this wrapper is mainly a benchmark reference (see the Rosenbrock notebook, where piazzi's Levenberg-Marquardt needs fewer evaluations and its Gauss-Newton has the line search PyPose's lacks). Its use is the `LieTensor` parameters, when the rest of a model is written with PyPose.

## pytorch-minimize

{func}`piazzi.torchmin.minimize` wraps [pytorch-minimize](https://github.com/rfeinman/pytorch-minimize) (`torchmin`, MIT licence), which implements SciPy-style solvers in PyTorch: BFGS, L-BFGS, conjugate gradient, Newton-CG, Newton-exact and the trust-region methods (dogleg, trust-ncg, trust-exact, trust-krylov). It has the calling convention of {func}`piazzi.minimize`, and importing the module registers each method in {data}`piazzi.MINIMIZE_METHODS` as `"torchmin-bfgs"`, `"torchmin-trust-exact"`, ...

- Nothing leaves PyTorch: `fun` and the solver run on the device and in the dtype of `x0`, with gradients, Hessians and Hessian-vector products from autograd (the Newton-type and trust-region methods need a twice-differentiable objective).
- `has_aux`, `verbose=`, and `callback(info)` with the value and `aux` at each iterate, work as for the native solvers. torchmin's own callback only receives `x`; the wrapper looks the value up among the evaluations it has made, so the callback costs no extra evaluation.
- torchmin has neither `x_scale` nor manifolds of its own (see [Third-party backends](manifolds.md#third-party-backends)). With `x_scale=` alone, it works in `y = x / x_scale`, an exact change of variables; with `manifold=`, in the tangent coordinates of a chart fixed at `x0`, which distorts directions away from `x0`. The objective, callbacks and `result.x` see `x`; `raw.x` holds torchmin's own variables.
- Every evaluation torchmin makes is a value-and-gradient one, so `n_fun_grad` is the number of calls to `fun`, and `n_fun` and `n_system` are zero: Hessians and Hessian-vector products are autograd passes through an evaluation, which the wrapper cannot see, so they are not counted.
- `result.converged` is torchmin's `success` and a finite value, plus a check of the gradient at the result: at most 1e-3 of the gradient at `x0`, or `options["gtol"]` if you give one. Without it, torchmin's default for the method also counts, but only where the gradient is as small relative to the loss: that default is an absolute number (`1e-5` or `1e-4`), so with a loss in small units torchmin stops far from the minimiser, or at `x0` (0.2.0), and reports success. If a run starts next to a minimiser where the loss is 0, give a `gtol` in the units of your loss (Newton-CG and Newton-exact have none in torchmin: there it only sets the gradient that `converged` accepts, and does not stop the run). BFGS, L-BFGS, Newton-CG and Newton-exact also report success when a step or a decrease falls below `xtol`; a stall at a large gradient is reported as not converged. `message` says so in both cases. They stop before moving to the last trial point, so `x` can then differ from the last `info.x` the callback saw.

Things to know about torchmin itself (0.1.0 to 0.2.0): the trust-region methods compute the gradient and Hessian at every trial point, rejected ones included; Newton-CG and Newton-exact evaluate the point their line search accepts a second time; `trust-krylov` raises `RuntimeError("reducible T matrix encountered.")` when its Lanczos process breaks down, which it does on Rosenbrock; 0.2.0 computes Hessians with {mod}`torch.func`, so the objective of a Newton or trust-region method must be one that its transforms accept, and adds the options `hess_mode` and `hess_chunk_size`; and its tolerance options differ per method (`gtol` for the quasi-Newton, conjugate-gradient and trust-region methods, `xtol` for the Newton ones). `torchmin.least_squares` is not wrapped: it has no callback, supports only a one-dimensional `x`, and evaluates the residual twice at every accepted point; use {func}`piazzi.least_squares`.

## NLopt

{func}`piazzi.nlopt.minimize` wraps [NLopt](https://nlopt.readthedocs.io/) through its Python bindings (`pip install "piazzi[nlopt]"`), for its derivative-free algorithms (BOBYQA, COBYLA, NEWUOA, Nelder-Mead, Sbplx, PRAXIS), its gradient-based ones (L-BFGS, MMA, CCSA, SLSQP, truncated Newton) and its global ones (DIRECT, CRS, ISRES, ESCH, MLSL, StoGO). It has the calling convention of {func}`piazzi.scipy.minimize`; `method` is the name of an NLopt algorithm (`"LN_BOBYQA"` by default), and `options` holds NLopt's settings by the names of its setters without `set_` (`maxeval`, which defaults to 1000, `xtol_rel`, `ftol_rel`, `initial_step`, ...).

- Algorithms named `LD_*` and `GD_*` get the value and its autograd gradient, counted in `n_fun_grad`; `LN_*` and `GN_*` get value-only evaluations under `torch.no_grad()`, counted in `n_fun`. `fun` runs in the dtype and on the device of `x0`; NLopt works in float64 on the CPU.
- NLopt has no iterations: an iteration here is an evaluation that lowers the best value so far. `callback(info)` is called at those, and can stop the run by returning `True`. The result is the best point evaluated.
- A non-finite value or gradient stops the run (NLopt cannot step back from one) and returns the best finite point, unconverged. `message` gives NLopt's reason for stopping, and `converged` is described below.
- `bounds` are NLopt's own, in the forms {func}`piazzi.lbfgs` takes; an `x0` outside the box is projected onto it. `LN_NEWUOA` would ignore them, so it refuses them (use `LN_BOBYQA`), and the global algorithms need finite bounds on every variable. Prefer `LN_BOBYQA` to `LN_NEWUOA_BOUND` too: in NLopt 2.11, `LN_NEWUOA_BOUND` loops forever inside NLopt on the NIST problem Hahn1, where nothing can interrupt it.
- NLopt has neither `x_scale` nor manifolds of its own: as for {func}`piazzi.scipy.minimize`, `x_scale=` alone is the exact change of variables `y = x / x_scale` (`bounds` are converted by the same map), and `manifold=` a chart fixed at `x0`, which does not combine with `bounds`. In both cases `initial_step` defaults to one `x_scale` (within what the bounds allow), rather than NLopt's own `abs(y0)`, which would undo the scaling: COBYLA and BOBYQA rescale their variables by the initial step.

### When is an NLopt run converged?

By default, `converged` is NLopt's own claim: `True` when NLopt stops on `ftol_*` (`FTOL_REACHED`) or `xtol_*` (`XTOL_REACHED`). It costs nothing, but it is not a check that a minimiser was reached. These tolerances only say that the last step changed the value or the point very little, and a search that stalls meets them too. On the NIST problems, 103 of the 272 runs of NLopt's local algorithms that NLopt reported as converged had a wrong answer.

Pass `final_poll=True` for a claim that the objective itself backs. When NLopt reports that the search has settled, the wrapper evaluates `fun` a small step either side of the final point along each variable, as a pattern search polls its mesh:

- **The step** is `eps ** (1/3)` of the size of each variable: 6e-6 in float64, 5e-3 in float32. The size is `max(abs(x_i), x_scale_i)`, with `x_scale` 1 by default. With `manifold=`, the variables are the tangent coordinates of the chart fixed at `x0`, and the size is `max(abs(delta_i), 1)` in units of `x_scale`. The points stay inside the box.
- **The test:** if a point is lower than the final value by more than its rounding noise (`8 * eps * abs(fun)`), the run did not reach a minimiser to working precision. That lower point is returned, with `converged=False` and a message that says so. Otherwise `converged=True`. A non-finite value counts as a higher one.
- **The cost:** up to `2 n` value-only evaluations, counted in `n_fun`, once, at the end of a run that NLopt reports as settled. The poll stops at the first lower point, and a run stopped by a limit is not polled. They come on top of `maxeval`: NLopt has already stopped, so a run can end with up to `2 n` more evaluations than `maxeval`.
- **`ROUNDOFF_LIMITED`**, which BOBYQA reports at an exact minimiser (a quadratic solved to the last bit), is polled too, and converges if the poll passes. Without the poll it is never converged.

With the poll, the NIST runs reported as converged at a wrong answer fell from 103 of 272 to 47 of 217, and on the MGH problems from 183 of 804 to 104 of 713. Some solved runs lose their claim, because the poll found a slightly lower point next to where NLopt stopped. The remaining wrong claims are mostly runs that settled at another local minimum, or in a narrow valley that runs at an angle to the variables, which a poll along the variables cannot see.

`SUCCESS`, the generic stop of the gradient-based algorithms, is never converged, polled or not. On the NIST problems it also came on plateaus where the model saturates (DanWood, BoxBOD) and in ill-conditioned valleys (Lanczos), where the poll sees no lower point: 32 of its 70 runs would have passed the poll at a wrong answer. The benchmark runs NLopt with `final_poll=True` (see {doc}`benchmark`).

## CMA-ES

{func}`piazzi.cma.minimize` wraps the covariance matrix adaptation evolution strategy of the [cma](https://github.com/CMA-ES/pycma) package (`pip install "piazzi[cma]"`): a derivative-free, population-based method, which samples a generation of points around a mean, moves the mean towards the best of them and adapts the step size and the covariance of the samples as it goes. It searches more globally than a local method, so it is a baseline for problems with several nearby minima (a registration that can lose track, say), at the cost of many more evaluations. It has the calling convention of {func}`piazzi.scipy.minimize`, with `sigma0` (the initial standard deviation, 0.5 by default: cma recommends about a quarter of the range in which the minimiser is expected) and cma's options in `options` (`popsize`, `maxfevals`, `tolfun`, ...; see `cma.CMAOptions()`).

- Every evaluation is value-only, under `torch.no_grad()`, and counted in `n_fun`: `x0` first (so the result is never worse than `x0`), then each point of each generation, then the mean of the final distribution when cma stops on its own criteria (cma's `eval_final_mean`). An iteration is a generation: `callback(info)` gets the best point so far after each one and can stop the run by returning `True`. The result is the best point evaluated, and `result.raw` is the `cma.CMAEvolutionStrategy`.
- `fun_batch(X)` evaluates a whole generation at once, for objectives that render or evaluate a batch in one call: `X` has shape `(popsize, *x0.shape)`, and it returns values of shape `(popsize,)` (and, with `has_aux=True`, an `aux` whose tensors have a leading `popsize` dimension, so the best point's entry can be sliced out). It counts as `popsize` evaluations, so `n_fun` counts evaluations, not calls, and stays comparable with the other solvers: a batch lowers the time per evaluation, not their number. The batch size varies: the final poll (below) sends up to `2 n` points in one batch, so `fun_batch` must accept any number of points.
- A run is deterministic: `options["seed"]` (0 by default) seeds a NumPy generator of the run's own. cma's own `seed` option reseeds NumPy's global generator, which the wrapper leaves alone. The run is quiet: by default cma writes data files into `outcmaes/`, prints a table and reads options from a file `cma_signals.in` in the working directory at every iteration, and the wrapper turns all three off.
- A non-finite value is never accepted: the point is ranked below every finite point of its generation, and the run goes on (cma itself would replace a NaN by the median value of the generation, after a warning). A generation with no finite value stops the run.
- `bounds` are cma's own, in the forms {func}`piazzi.lbfgs` takes; an `x0` outside the box is projected onto it. A variable whose bounds are equal is fixed at them, and cma optimises the others (cma itself requires `lb < ub`). Both of cma's boundary handlers evaluate `fun` only inside the box: the default `BoundTransform` maps every sample into it, and `BoundaryHandler=cma.BoundPenalty` evaluates the nearest point in the box and ranks it by its value plus a penalty. With `BoundPenalty`, many samples can land on the same corner and stop the run with `tolflatfitness` (cma suggests `tolflatfitness=10`). cma also caps each standard deviation at a third of the width of the box.
- `x_scale` is cma's `CMA_stds`: the standard deviation of coordinate `i` starts at `sigma0 * x_scale[i]`, and cma's tolerances stay in the units of `x`. A manifold goes through a chart fixed at `x0` (see {doc}`manifolds`), in which `sigma0`, `x_scale` and `tolx` are in tangent coordinates; it does not combine with `bounds`.
- cma does not support one variable ("may bail or work poorly", in its own words), so the wrapper refuses a problem with fewer than two (tangent) coordinates.

### When is a CMA-ES run converged?

cma's tolerances are absolute: `tolfun=1e-11` stops the run when the values of the last generations agree to 1e-11, in the units of `fun`, whatever their size. They say that the search has settled, not that it reached a minimiser. On the NIST problems, trusting cma's `tolfun` and `tolx` gave `converged=True` at a wrong answer in 25 of 87 runs: on problems whose minimum is close to zero (Lanczos stopped at a cost of 1e-11, where the certified one is about 1e-25), on flat stretches, and at other local minima.

So a run converged only when cma stops because the search has settled (`tolfun`, `tolfunhist`, `tolfunrel`, `tolx`, `tolstagnation` or `tolxstagnation`) and the checks below pass. Both use `h = eps ** (1/3)` (6e-6 in float64, 5e-3 in float32) and the size of each variable, `max(abs(x_i), x_scale_i)`:

- **The spread check, always.** The final distribution must be narrow: its standard deviation in each variable is at most `h` times the size of the variable at the mean. It costs nothing, and it sees narrow, ill-conditioned valleys, along which the distribution stays wide.
- **The final poll, with `final_poll=True`.** As for NLopt, `fun` is evaluated a step of `h` times the size of each variable either side of the best point (inside the box): up to `2 n` points (fewer when the best point is on a bound), in one batch through `fun_batch` when given, counted in `n_fun`. None may be lower than the best value beyond its rounding noise; a lower point becomes the result. It is evidence from the objective itself, for a run that settled with a narrow distribution away from a minimiser. It is made only for a run that passed the spread check.

When a check fails, `message` says which, and smaller tolerances (`tolfun`, `tolfunhist`) let the run go on. A run that stops on `tolflatfitness` (a generation of equal values: a plateau, or in float32 values that round to the same number) or on a limit has not converged. In float32, a run at a minimum whose value is far from zero therefore usually ends on `tolflatfitness`, unconverged, even when `x` is as accurate as float32 values allow; set `tolfun` to the rounding of the values there.

Each check misses what the other sees. On the NIST problems in float64, the runs reported as converged at a wrong answer, for `cma` and `cma relative`, were 1 and 4 with the spread check alone, 10 and 10 with the poll alone, and 1 and 3 with both. The poll has a cost besides its evaluations: with Gay's bounds, most minimisers lie on a bound, and cma's samples end a little inside the box. The poll's step onto the bound is lower there, so the run returns that point, unconverged (7 of each setting's solved runs, with the same digits).

Convergence means that the search settled at a minimiser, which may be a local one: the remaining wrong claims in the benchmarks are mostly runs that settled at another local minimum, such as Freudenstein and Roth's at a cost of 24.49. With `--nist-settings` and `--mgh-settings` (20,000 evaluations, seed 0, float64, `final_poll=True`), the two settings of `piazzi.benchmark` gave:

| Problems | Setting | Runs | Solved | `converged` | `converged`, wrong answer | Median `n_fun` |
|---|---|---:|---:|---:|---:|---:|
| NIST StRD | `cma` | 54 | 34 | 35 | 1 | 2046 |
| NIST StRD | `cma relative` | 54 | 34 | 34 | 3 | 1715 |
| MGH | `cma` | 104 | 74 | 60 | 7 | 2078 |
| MGH | `cma-relative` | 104 | 77 | 66 | 10 | 2207 |
| MGH, Gay's bounds | `cma` | 30 | 22 | 8 | 1 | 1068 |
| MGH, Gay's bounds | `cma-relative` | 30 | 22 | 9 | 1 | 1164 |

`cma-relative` scales the initial deviation by `abs(x0)` (see {doc}`benchmark`). For comparison, a native least-squares solver such as `lm` needs a few dozen evaluations on most of these problems: CMA-ES is a global baseline, not a replacement for a local method.
