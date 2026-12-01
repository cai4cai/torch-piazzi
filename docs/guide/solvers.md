# Solvers

piazzi has two layers of solvers:

- **High-level interfaces**, modelled on SciPy: {func}`~piazzi.least_squares`, {func}`~piazzi.least_squares_system` and {func}`~piazzi.minimize`. They take the objective in its most natural form (residuals or a scalar), choose a method by name, and pass the method's settings through. Start here.
- **Method-specific solvers**: {func}`~piazzi.gauss_newton`, {func}`~piazzi.levenberg_marquardt`, {func}`~piazzi.dogleg`, {func}`~piazzi.trf`, {func}`~piazzi.lbfgs`, {func}`~piazzi.bfgs` and {func}`~piazzi.hzcg`. These are the algorithms the high-level interfaces call, with every setting exposed. Call them directly when you want one method's full control; to choose the method by name for a curvature that you build yourself, use {func}`~piazzi.least_squares_system`.

## High-level interfaces

| Function | Objective | Methods |
|---|---|---|
| {func}`~piazzi.least_squares` | residuals `r(x)`, with an optional robust loss | Like `scipy.optimize.least_squares`: `method="lm"` (default, Levenberg-Marquardt), `"gn"` (Gauss-Newton), `"dogleg"` (trust region) or `"trf"` (trust region reflective). Every method takes `bounds`. Other keyword arguments (`max_iter`, `step_tol`, `damping`, `linear_solver`, ...) go to the method's solver. |
| {func}`~piazzi.least_squares_batched` | residuals and a dense Jacobian for one problem, with a batch of starts and optional per-item data | Batched Levenberg-Marquardt with separate damping, stopping rules and evaluation counts for each fit. See {ref}`independent-batched-fits`. |
| {func}`~piazzi.least_squares_system` | a `system(x)` that you assemble yourself (a {class}`~piazzi.LocalQuadraticModel`, or the tuple `(loss, g, H)`) | The same methods as {func}`~piazzi.least_squares` (`"lm"`, `"gn"`, `"dogleg"`, `"trf"`), chosen by name, with `manifold=`, `x_scale=`, `bounds=` and `value_fun=` (the loss alone, for the trial points that are only compared). For a fused kernel that gives `JᵀJ` or the Jacobian without the residuals' own Jacobian machinery, and to compare the methods on it. |
| {func}`~piazzi.minimize` | scalar `f(x)`, gradient from autograd | Like {func}`scipy.optimize.minimize`. `method` names a solver in {data}`piazzi.MINIMIZE_METHODS` (`"lbfgs"`, the default, `"bfgs"` and `"hzcg"`), with its settings in `options`. `method` can also be a `torch.optim` optimiser class (see {doc}`torch-optim`). With `bounds=`, `method="lbfgs"` runs L-BFGS-B (see below). |

Both accept `manifold=` (see {doc}`manifolds`), `has_aux=` and `callback=`, and return an {class}`~piazzi.OptimizeResult`. {func}`piazzi.scipy.least_squares` and {func}`piazzi.scipy.minimize` have the same calling conventions and run SciPy's methods instead (see {doc}`backends`).

## Method-specific solvers

| Function | Needs | Method |
|---|---|---|
| {func}`~piazzi.gauss_newton` with `method="lm"`, or {func}`~piazzi.levenberg_marquardt` | a `system(x)` (model or `(loss, g, H)`) | Levenberg-Marquardt with Nielsen's damping update. |
| {func}`~piazzi.gauss_newton` with `method="gn"` | a `system(x)` (model or `(loss, g, H)`) | Gauss-Newton with Armijo backtracking, or its non-monotone GLL or Zhang-Hager average variant (`line_search="gll"` or `"zh_average"`). |
| {func}`~piazzi.dogleg` | a `system(x)` (model or `(loss, g, H)`) | Powell's dog-leg trust region, as in Ceres Solver: one linear solve per accepted step, and a rejected trial only halves the radius and re-truncates the same path (its first trial adapts between a full and a value-only evaluation, `first_trial="auto"`; without a `value_fun` every trial is a full evaluation, kept if it is accepted). `dogleg_type="subspace"` minimises the model over the span of the gradient and the Gauss-Newton step. |
| {func}`~piazzi.trf` | a `system(x)` (model or `(loss, g, H)`) | Trust Region Reflective, as in SciPy's `method="trf"`, with optional bounds `lb <= x <= ub`. The Coleman-Li scaling keeps iterates strictly inside the bounds and shapes the trust region; the best of the trust-region, reflected and Cauchy steps is taken. `tr_solver="exact"` solves the subproblem accurately (More's algorithm, an eigendecomposition per linearisation, dense `H`); `"subspace"` works in the plane of the gradient and an approximate Gauss-Newton step and handles a sparse `H`. Without bounds it is a trust-region method with no damping parameter to tune. |
| {func}`~piazzi.lbfgs` | `f(x)`, gradient from autograd | L-BFGS with Armijo backtracking (the default), GLL, Zhang-Hager average, strong Wolfe or Hager-Zhang. Backtracking defers the backward pass until the trial is accepted. Strong Wolfe and Hager-Zhang need a gradient on every trial, so even a rejected trial costs one `n_fun_grad`. |
| {func}`~piazzi.bfgs` | `f(x)`, gradient from autograd | BFGS with a dense `(n, n)` inverse Hessian instead of L-BFGS's limited memory, and the same five line searches, stopping rules and evaluation counts. For problems with few variables (rigid or affine registration, calibration, small shape models) and expensive evaluations: the `O(n^2)` work per iteration is negligible there, and the full curvature history can save iterations and gradient evaluations (about 7 % fewer weighted renders on the {doc}`X-ray registration notebook <../examples/xray_registration>`, with 6 variables). No bounds; use {func}`~piazzi.lbfgs` for large `n`. |
| {func}`~piazzi.hzcg` | `f(x)`, gradient from autograd | Hager-Zhang nonlinear conjugate gradients, with a Hager-Zhang (default) or strong Wolfe line search, a fixed number of state vectors and gradient-based stopping. Every trial costs a value-and-gradient evaluation. |

{func}`~piazzi.residual_model` is the building block between the two layers: it turns residuals into the `system(x)` that {func}`~piazzi.gauss_newton` needs, a {class}`~piazzi.LocalQuadraticModel` of `(0.5‖r‖², Jᵀr, JᵀJ)` or its robust equivalent, which also holds the Jacobian `J` and the residuals. A `system` you write yourself may return that model or the plain tuple `(loss, g, H)`, and {func}`~piazzi.least_squares_system` solves it with the method of your choice: `res = piazzi.least_squares_system(system, x0, method="gn")` (`method="lm"` to compare). {func}`~piazzi.robust_weights` applies a robust loss to the residuals of such a system, and `jac=` of {func}`~piazzi.least_squares` takes a Jacobian that you compute instead of autodiff.

## Hager-Zhang nonlinear conjugate gradients

{func}`piazzi.hzcg`, also available as `minimize(fun, x0, method="hzcg")`, uses the original safeguarded Hager-Zhang direction update. It keeps a fixed number of state vectors between iterations instead of a curvature-pair history or a dense inverse Hessian. The line search also keeps its bounded trial cache: total storage is `O(n * (max_backtracks + 1))`, plus the last eight iterates and their gradients, kept to detect a cycle.

The default `line_search="hager_zhang"` uses the same search as L-BFGS; `"strong_wolfe"` is also available. Every trial costs a value-and-gradient evaluation (`n_fun_grad`), and the accepted evaluation starts the next iteration. A failed conjugate-direction search retries with steepest descent; a failed steepest-descent search ends with `converged=False`. Hager-Zhang's approximate Wolfe conditions may accept a loss increase of at most `hz_epsilon * abs(loss)` (`hz_epsilon=1e-6` by default); set it to zero for monotone steps.

By default HZCG tests the gradient against a dtype-dependent fraction of its initial max-norm (`gradient below rounding tolerance`). An explicit `gtol` is absolute; `gtol=0` tests only for an exactly zero gradient. A CG direction is not an estimate of distance to a minimiser. A failed search or a small change in loss does not establish convergence by itself. Near a minimiser whose gradient's rounding noise is above that relative test (a start close to the minimiser makes the test strict), the Hager-Zhang search can go round a cycle of neighbouring points, accepting rises within `hz_epsilon`; when a step repeats an earlier one, HZCG stops at the lowest point of the cycle with `converged=False` (`iterates cycle`) instead of repeating it until `max_iter`.

`x_scale`, `has_aux`, `callback`, `verbose` and `manifold` follow the scalar-solver conventions. With a manifold, successive gradients and directions use the same tangent-coordinate convention as L-BFGS, without vector transport; this is not a general Riemannian CG method. Bounds are supported by L-BFGS-B, rather than HZCG.

```python
res = piazzi.minimize(fun, x0, method="hzcg", options={"gtol": 1e-6, "max_iter": 500})
```

## Solving the linear systems by QR or LSMR

Levenberg-Marquardt and Gauss-Newton solve `(JᵀJ + diag(damping)) d = -Jᵀr` by default, which squares the condition number of `J`. `linear_solver="qr"` ({func}`piazzi.qr_solver`) solves the same damped problem from a QR factorisation of `J`, as MINPACK and SciPy's `method="lm"` do: `JᵀJ` is never formed, and the factorisation of `J` is done once per linearisation and reused when a rejected trial raises the damping. It costs the same number of evaluations. On the NIST StRD benchmark it solves the same runs as the normal equations (the problems are well enough scaled with `damping="marquardt"`); it matters on ill-conditioned problems, for example a degree-11 polynomial fit in the monomial basis (`cond(J) ≈ 1e8`), where Gauss-Newton with the normal equations ends 3 000 times further from the solution after using up a budget of 100 iterations, while QR stops after 5. It needs the Jacobian, so it works with {func}`~piazzi.least_squares` and a system built with {meth}`~piazzi.LocalQuadraticModel.from_jacobian`, not with `dogleg`, `trf` or a `(loss, g, H)` system, which raise a `ValueError`.

`linear_solver="lsmr"` ({func}`piazzi.lsmr_solver`) is the iterative counterpart: LSMR needs only products with `J` and `Jᵀ`, so there is no factorisation and no copy of `J` (QR makes one temporary copy and costs `O(m n²)`), which matters for a large `J`, sparse (COO, CSR or CSC, in a system built with `from_jacobian`) or dense. On a dense `J` the better of the two depends on `n` and on the conditioning, since LSMR needs more iterations the worse the damped problem is: for `m = 30000` and `n = 1500` one step took 0.4 s with LSMR and 2.5 s with QR when `J` was well conditioned, while QR was 7 to 50 times faster at a condition number of 1e2 to 1e3, and about 10 times faster at `n = 40`. The condition number is not squared either. The steps are inexact, and their accuracy is the accuracy of the fit: with LSMR's usual tolerance of `1e-6` the NIST benchmark loses digits on its ill-conditioned problems (35 of 54 runs solved by `lm`, against 52), so the tolerances default to `1e-10`, with which it solves exactly the runs that the normal equations solve, at the same cost. Loosen `atol` and `btol` through {func}`~piazzi.lsmr_solver` for a large problem. It needs the optional dependency, `pip install "piazzi[sparse]"`.

## Choosing a solver

- **You have residuals** (a model minus data, reprojection errors, point-to-point distances): use {func}`~piazzi.least_squares`. Gauss-Newton curvature usually converges in far fewer evaluations than a quasi-Newton method.
- **You have a scalar objective** that isn't a sum of squares (a likelihood, an image similarity measure): use {func}`~piazzi.minimize`.
- **You build the normal equations yourself** (for example per-observation Jacobians assembled into a sparse `JᵀJ`, or a fused kernel that gives `JᵀJ` or `J`): pass a `system(x)`, a {class}`~piazzi.LocalQuadraticModel` or the tuple `(loss, g, H)`, to {func}`~piazzi.least_squares_system`, which runs the method that you name (`"lm"`, `"gn"`, `"dogleg"` or `"trf"`). Use {func}`~piazzi.gauss_newton` directly for one method's full control. {class}`~piazzi.ResidualBlocks` assembles such a system from the residual of one observation. See {doc}`sparse`.

`method="lm"` (the default) adapts its damping to how well the model predicts each step, which makes it the safer choice. `method="gn"` takes the undamped step with a backtracking line search; with SciPy's curvature model and mostly outlying residuals it copes better than Levenberg-Marquardt (see {doc}`least-squares`).

If the damped LM solve raises `torch.linalg.LinAlgError`, LM increases the damping and
retries on the same model without evaluating a trial. If it runs out of retries or cannot
increase damping further, it returns its current iterate with `converged=False` and
`message="damped linear solve failed"`. After a failed solve the damping jumps to at least
the rounding level of the linear solve, and accepted steps no longer lower it below the level
that worked; without a failure there is no floor. Gauss-Newton falls back to a steepest-descent line search
on a failed main solve. In either method, a failed optional distance-estimating solve
cannot establish convergence by the step tolerance.

`method="dogleg"` (trust region) solves the normal equations once per accepted step and reuses that solve for every rejected trial, so it suits problems where the linear solve costs more than an objective evaluation. It wants an accurate Gauss-Newton step: use a direct linear solver, or a tight tolerance for conjugate gradients (Ceres refuses iterative solvers for dog-leg). It takes `initial_radius` (default 1, in the units of `x`) instead of `max_step`. The trust region is the ellipsoid `‖D s‖ ≤ radius`, with `D = I` or, with `damping="marquardt"`, `D = sqrt(diag(H))`.

## L-BFGS line searches

{func}`~piazzi.lbfgs` and {func}`~piazzi.bfgs` offer five line searches through `line_search`:

- `"armijo"` (the default) backtracks until the sufficient-decrease condition holds. A rejected trial costs a forward pass only (`n_fun`), and the backward pass runs once, at the accepted point. This is the cheapest choice when the objective is expensive, but `sᵀy > 0` is not guaranteed, so pairs with non-positive curvature are skipped.
- `"strong_wolfe"` brackets and zooms with cubic interpolation until the strong Wolfe conditions hold (`c1` and `c2`), as in {class}`torch.optim.LBFGS` and Ceres. The curvature condition keeps every pair positive, but each trial point needs its gradient, so a rejected trial costs a full `n_fun_grad` and `value_fun` is ignored.

- `"hager_zhang"` is the line search of CG_DESCENT (Hager and Zhang, 2006): bracketing, then secant steps and bisection. It accepts a point that satisfies the Wolfe conditions or the *approximate* Wolfe conditions, which compare slopes instead of values, so they stay meaningful near a minimiser where the loss differences are lost in rounding noise (typically in float32, or near a zero residual). `hz_epsilon` (default `1e-6`) bounds how far such a step may raise the loss, relative to the loss; `hz_epsilon=0` keeps every step monotone. Like strong Wolfe, each trial costs an `n_fun_grad`, and `value_fun` is ignored.
- `"gll"` replaces the current loss in Armijo's acceptance bound with the largest of the last `gll_memory` accepted losses (default 10).
- `"zh_average"` replaces it with the Zhang-Hager weighted average of accepted losses (`zh_eta=0.85` by default). It is the non-monotone search of Zhang and Hager (2004), not the `"hager_zhang"` line search above. Both non-monotone searches may accept increases up to their reference-loss bound and return the best accepted point (the latest one whose loss is within rounding noise of the lowest), with matching auxiliary output. Their callbacks expose the current iterate and `best_fun`. A stopping rule met at an iterate whose loss is higher than that point's by more than rounding noise says nothing about the point returned, so the run then reports `converged=False`, and its `message` says so. Use `gll_memory=1` or `zh_eta=0` to recover ordinary Armijo.

The same two searches replace the Armijo backtracking of {func}`~piazzi.gauss_newton` with `method="gn"` (and so of `least_squares(..., method="gn")`), with the same `line_search`, `gll_memory` and `zh_eta` arguments; `trf` has no line search, and the one that Levenberg-Marquardt and `dogleg` (in its ellipsoid) run with bounds is Ceres's projected Armijo search, capped by `max_line_search_iter`: all three reject these arguments with a `ValueError`. On the Rosenbrock residuals from `(-1.2, 1)`, Gauss-Newton needs 21 system evaluations and 14 value-only ones with Armijo, 17 and 10 with GLL, and 19 and 12 with the Zhang-Hager average.

On the Rosenbrock function from `(-1.2, 1)`, strong Wolfe needs fewer iterations than Armijo (36 against 42) but not fewer evaluations (45 value-and-gradient evaluations against 43 plus 7 forward passes), and it matches the counts of Ceres and of PyTorch's L-BFGS (see the {doc}`Rosenbrock notebook <../examples/rosenbrock>`). Hager-Zhang needs the fewest iterations (34) and the most evaluations (49). Try the Wolfe searches on non-convex problems where Armijo skips many pairs, and Hager-Zhang where rounding noise stops the other searches near the minimiser; keep Armijo when a rejected trial must stay cheap.

**Bounds for `minimize`.** `minimize(f, x0, bounds=(lb, ub))` runs L-BFGS-B (Byrd, Lu, Nocedal and Zhu, 1995) in {func}`~piazzi.lbfgs`: each iteration finds the generalised Cauchy point of the limited-memory model along the projected gradient path, minimises the model over the variables free there, and searches along the result. `bounds` is a `(lb, ub)` pair of floats or tensors of the shape of `x0` (`-inf`/`inf` for none), an `(n, 2)` tensor of `(min, max)` rows, or a {class}`scipy.optimize.Bounds`, the formats of the SciPy wrappers; an `x0` outside the box is projected onto it, and every iterate is feasible. A solution on a bound is reached exactly (unlike `trf`, whose iterates stay strictly inside). The optimality measure for `gtol` is the projected gradient `P(x - g) - x`. All five line searches work: the Armijo variants backtrack from a unit step, and strong Wolfe and Hager-Zhang may extrapolate up to the largest step that stays in the box, which finds the scale of a badly scaled problem much faster (Brown badly scaled from `(100, 100)` needs it). The direction is computed on the CPU in float64. Bounds do not combine with `manifold=`, other than {class}`~piazzi.Euclidean`; they do with `x_scale` (below).

For **bounds**, use `least_squares(fun, x0, method="trf", bounds=(lb, ub))`, with `lb` and `ub` floats or tensors of the shape of `x0` (`-inf` and `inf` for none). The iterates stay strictly inside the bounds (an `x0` on a bound is moved just inside it), so the result is never exactly on one: it is within about `step_tol` of an active bound. `gtol` is judged on SciPy's scaled gradient `v * g`, which vanishes at a bound-constrained minimiser. Like `dogleg`, `trf` takes `initial_radius` (by default the size of `x0` in the scaled variables, as in SciPy) and `first_trial`.

`method="lm"`, `"gn"` and `"dogleg"` (in either trust region) take `bounds=(lb, ub)` too, and their iterates can land exactly on an active bound. Coordinates with equal bounds are fixed, and the starting point must be feasible.

- In the default elliptical region, the bounds are handled as in Ceres Solver: the usual dog-leg step (traditional or subspace, either `damping`), then a projected Armijo line search along `P(x + a s)`, where `P` clips to the bounds. Every point of the line search after the first is a value-only trial, so it costs `n_fun` (with a `value_fun`) and no linear solve. `max_line_search_iter` (20, as in Ceres) caps it, and `0` turns it off. Ceres's search can creep towards a bound in tiny steps, so piazzi departs from it in four ways that {func}`~piazzi.dogleg` documents: coordinates on a bound whose gradient or Gauss-Newton step points outwards are pinned, a failed trial cut by a bound is followed by the step to the first bound, and a rejection shrinks the radius to the step that the line search would try next.
- Levenberg-Marquardt (`method="lm"`) is handled as in Ceres Solver too, whose default it is: the damped step, then the same projected Armijo search, with the damping following the gain ratio of the unprojected step, and the same pinning and step to the first bound (see {func}`~piazzi.gauss_newton`). Gauss-Newton (`method="gn"`) keeps its own halving search, along the projected path.
- `region="box"` intersects a rectangular trust region with the remaining feasible range on each axis, as SciPy's `dogbox` does. It requires traditional dogleg and identity damping in Euclidean coordinates (`x_scale` allowed).

On the ten MGH problems with Gay's bounds, from their three starts (the benchmark's settings, with `max_step=1`), both dogleg regions solve 26 of the 30 runs, with 836 evaluations in all for the ellipsoid and 699 for the box; `trf` solves 29, Gauss-Newton 25 and Levenberg-Marquardt 24 (3,033 evaluations). Brown badly scaled needs steps of about `1e6`: with `max_step=1e7`, Levenberg-Marquardt solves it too. No bounded method supports `manifold=`, other than {class}`~piazzi.Euclidean` for `lm`, `gn`, `dogleg` and L-BFGS-B (`trf` refuses any).

**`x_scale` with bounds.** Levenberg-Marquardt, Gauss-Newton, dogleg (both regions; `x_scale="jac"` included for these three) and L-BFGS-B take `x_scale` with `bounds`. `x` stays in its own units, where the bounds are, and the step, the gaps to the bounds and the projected gradient (for `gtol`) are in the scaled coordinates: the run takes the steps of the problem in `y = x / x_scale` with the bounds divided by `x_scale` (step for step, down to the counts, when the scale is a power of two, so that the change of variables is exact). A coordinate whose scaled step reaches a bound lands on it exactly, where `x + x_scale * step` could round to an ulp short. `trf` does not take `x_scale` at all: it scales its variables itself.

**TRF on manifolds.** With no bounds, `trf` accepts `manifold=`. The trust region and `step_tol` use tangent coordinates, and `xtol` compares ambient points after retraction. The default `initial_radius` is 1 in the scaled tangent coordinates. The objective and callback see ambient points, as for `dogleg`, and `x0` is moved onto the manifold first. A value-only trial that would be accepted is checked with the full system, and accepted if its loss is within the rounding noise of the current loss.

## Damping and step limits

`damping="marquardt"` scales the Levenberg-Marquardt damping by the largest `diag(H)` seen so far during the run, as MINPACK does (`trf` scales its variables the same way), the Gauss-Newton ridge by the current `diag(H)`, and the dog-leg trust region by the current `sqrt(diag(H))`, as Ceres does. Use it when parameters have very different units; it is close to SciPy's `x_scale="jac"` for `method="lm"`, which also changes the coordinates (below). To say how large each variable is instead, pass `x_scale=` (as in SciPy, a float or a tensor): {func}`~piazzi.least_squares`, {func}`~piazzi.lbfgs` and {func}`~piazzi.bfgs` then work in `y = x / x_scale`, so that the identity Hessian of L-BFGS and BFGS, the identity damping, `max_step` and `step_tol` are measured in comparable units; see the [manifolds guide](manifolds.md) for poses.

`x_scale="jac"` is SciPy's scaling by the Jacobian, for {func}`~piazzi.least_squares` and {func}`~piazzi.least_squares_system` with `method="lm"`, `"gn"` or `"dogleg"`: the variables are scaled by the inverse column norms of `J` (`sqrt(diag(H))`), the largest seen at the points evaluated so far, so the scale only grows, as in SciPy's `lm`, `trf` and `dogbox`. It takes the `J` or `H` that the iteration already has, so it costs no evaluation, and a rejected trial leaves the coordinates of the current model as they are. The difference from `damping="marquardt"` is what is scaled. Marquardt damping regularises the step (the damping, the ridge, the trust region) and leaves the coordinates alone. `x_scale="jac"` changes the coordinates, so `max_step`, `step_tol` and `gtol` (and the `initial_radius` of `dogleg`) are measured in the scaled variables (`xtol` stays relative to the stored `x`), and a run takes the same steps whatever the units of the variables. Use it when the variables have different units and you want that, with Marquardt damping when only the regularisation matters. The two do not combine (both scale by `diag(H)`): `x_scale="jac"` with `damping="marquardt"` raises a `ValueError`, as it does with `method="trf"` (which scales its variables itself), and a matrix-free model without `diag=`. The generic minimisers have no Jacobian, so `lbfgs`, `bfgs` and `hzcg` accept a number or a tensor only.

:::{tip}
**Far starts.** If `method="lm"` creeps far from the minimum and ends with `converged=False` (`max_iter reached`) and a loss that hardly decreases, try a much smaller initial damping, `tau=1e-14` (the default is `1e-3`). The first trial is then an almost undamped Gauss-Newton step, which is rejected, and the damping rises until a trial is accepted: the first step is the longest that decreases the loss, which can lead out of a valley that the default ends in. piazzi's `lm` solves the NIST problem MGH10 from its first starting point only this way, while `method="trf"` and SciPy's `lm` solve it without ({doc}`../examples/nist_strd`).

The price is several rejected trials (value-only with a `value_fun`) in the first iteration and up to about twice the evaluations on easy problems, which is why the default stays. The path depends abruptly on `tau`, so try a few values (`1e-8`, `1e-14`, `1e-20`), and check `converged` and the final loss: a lucky first step can also land on a plateau. On that benchmark `method="trf"` is the most robust of piazzi's methods from far starts.
:::

Steps of Gauss-Newton and Levenberg-Marquardt are capped so that no coordinate moves more than `max_step` (default 1); the dog-leg trust region plays that role for `method="dogleg"`. Set it for the units of your problem: a large translation in millimetres needs a larger cap.

## Results and stopping

For CG, iterative Schur and LSMR, `n_linear_iter` in the callback and result
counts reported linear iterations, including work from rejected trials and
convergence checks. It is separate from `n_system`: many linear iterations
can reuse one system evaluation. Direct solvers and custom solvers without
linear iteration statistics do not add to the count.

With one of these iterative linear solvers, `inexact_linear=True` lets
Gauss-Newton and Levenberg-Marquardt use looser tolerances far from the
solution. The relaxed value is the relative residual of CG and iterative Schur
and the `atol` and `btol` of LSMR; it tightens as the gradient goes down and
never goes beyond the solver's configured tolerance. Tests of the
distance to the minimiser use the uncapped undamped solve at the original
tolerance and verify its normal-equation residual; where that fails (a
singular `H`), the lightly ridged solve at the original tolerance judges the
distance instead. Inexact LM rejects a loss
increase even at the rounding floor, which can increase rejected trials in float32.

Every solver returns an {class}`~piazzi.OptimizeResult` with `x`, `fun`, `aux`, evaluation counts, `converged` and `message`. `converged` means a minimiser was reached to working precision or a user-specified tolerance was met: the step fell below `step_tol`, the gradient is zero or below `gtol`, or another enabled tolerance was met. The step judged against `step_tol` is one that estimates the distance to the minimiser (the full Gauss-Newton or L-BFGS step, Levenberg-Marquardt's undamped Gauss-Newton step, or the dog-leg method's Gauss-Newton step), so heavy damping (a large `tau`) or a long backtracking line search cannot end a run early, and a step too small to change `x` at all is never accepted. HZCG instead uses the gradient criterion described above. In float32, Gauss-Newton, Levenberg-Marquardt, dog-leg and L-BFGS also recognise a minimiser once the predicted decrease falls below the rounding noise of the loss (for dog-leg, of a trial step below `step_tol`, which also ends runs whose Gauss-Newton step is no distance estimate because `H` is singular at the minimiser), or once a Newton-like step no longer moves `x` beyond a few units in the last place of each entry (message `step below the resolution of x`). The second rule catches minimisers near a zero residual, where the loss's rounding noise is absolute rather than relative to the loss.

Three optional tolerances add stopping rules to {func}`~piazzi.gauss_newton` (and so {func}`~piazzi.least_squares`), {func}`~piazzi.dogleg`, {func}`~piazzi.lbfgs`, {func}`~piazzi.bfgs` and {func}`~piazzi.hzcg` (and so {func}`~piazzi.minimize`). The table shows the messages for these stopping rules:

| Keyword | Stops when | `message` |
|---|---|---|
| `gtol` | the max-norm of the gradient (of the tangent gradient on a manifold) is at most `gtol`, at any point including `x0` | `gradient below gtol` |
| `ftol` | an accepted step changes the loss by at most `ftol * max(abs(f_old), abs(f_new))` (Ceres's `function_tolerance`). HZCG applies this test to uncapped steps and reports `converged=False` if the gradient test did not pass. | `function change below ftol` |
| `xtol` | the step's 2-norm is at most `xtol * (xtol + norm(x))`. HZCG measures the actual accepted movement; the other solvers use their distance-estimating step. | `step below xtol` (HZCG), `step below step_tol` (other solvers) |

`xtol` is scale-free, where `step_tol` is an absolute length (the norms are those of the stored point, as in Ceres: on a manifold, the change of its entries, not of the tangent step, whose radians and lengths have no common scale): it treats a translation in millimetres and a rotation in radians alike. A heavily damped Levenberg-Marquardt step can change the loss little far from a minimiser, and a relative `ftol` never triggers while the loss goes to zero (a zero-residual fit). An explicit `gtol` uses the plain max-norm of the gradient, which is Ceres's `gradient_tolerance` for unbounded parameters (Ceres measures `x - Plus(x, -g)`) and SciPy's for `trf` and `dogbox` without bounds. The SciPy backends (`piazzi.scipy`) use SciPy's own on-by-default `ftol`, `xtol` and `gtol` of `1e-8`; the native methods listed in the table default to zero except for HZCG's relative gradient test. Pass the same explicit values when comparing iteration counts. SciPy's `lm` instead tests the cosine between the columns of `J` and the residual, and SciPy's bounded methods use a scaled or free-variable gradient; piazzi has no counterpart of these yet.

A step that is accepted but leaves `x` unchanged would be repeated by every later iteration, so {func}`~piazzi.lbfgs` and {func}`~piazzi.bfgs` end the run at once: as converged (`predicted decrease below rounding noise`) when the model predicted no measurable decrease, as at a minimiser whose gradient is of rounding size rather than exactly zero, and otherwise as not converged (`step does not change x`).

The evaluation counts are split by kind, because their costs differ: `n_fun_grad` (value and gradient), `n_fun` (value only, from a `value_fun`, as in a line search) and `n_system` (normal equations). A value-only evaluation is one whose gradient is never computed: a rejected Armijo trial, which skips the backward pass, or a call of the derivative-free methods of {func}`piazzi.scipy.minimize` (Nelder-Mead, Powell, COBYLA, COBYQA), which run the objective under `torch.no_grad()`. To compare solvers that ask for different kinds, weigh the counts into one number with {meth}`~piazzi.OptimizeResult.evaluation_cost`, in units of one value-only evaluation: by default a value-and-gradient evaluation counts 2 and a second-order one `1 + n` for `n` variables, and `res.evaluation_cost(fun=1, fun_grad=3.5, system=40)` uses the costs you measured for your own objective.

The least-squares solvers are monotone. In practice that holds up to rounding errors: a step below `step_tol` may raise the loss by at most `8 * eps * |loss|`, where the two points cannot be told apart, so that a run at its minimiser to working precision can end there rather than be rejected forever. Every native solver also records the lowest finite loss it evaluated, and its point, in `res.recorded_best_fun` and `res.recorded_best_x`. Any evaluation counts: a rejected trial or a value-only one included. The record changes nothing in the run, and the solver neither returns that point as `x` nor checks it for convergence. It can lie below `res.fun`. A monotone solver accepts a rise within rounding noise ([#99](https://github.com/cai4cai/torch-piazzi/issues/99): `gn`, `lm`, `dogleg` and `trf` can end a few ulps above a point they evaluated), and a trust-region method rejects a decrease that falls short of its model's prediction. A value-only loss comes from `value_fun`, which may differ from the system's loss by rounding noise. The third-party wrappers leave both fields `None`.

## Callbacks

`callback(info)` receives an {class}`~piazzi.IterationInfo` after every iteration, accepted or not: the current point and value, the value at the start of the iteration, whether the step was accepted, and the evaluation counts so far (`info.n_fun_grad`, `info.n_fun`, `info.n_system`), and `info.best_fun`, which is the lowest value evaluated so far for non-monotone `torch.optim` methods, the loss of the point that would be returned for the GLL and Zhang-Hager average searches, and just `info.fun` for every other solver and wrapper. Plot progress against those counts rather than iterations, which hide the evaluations a line search spends: `info.evaluation_cost()` ({meth}`~piazzi.IterationInfo.evaluation_cost`) gives the weighted count so far, so a callback alone can draw a cost curve without counting calls inside `fun`. Return `True` to stop the run.

To watch a run, pass `verbose=True` to any solver or wrapper. It prints a table of the run, one row per iteration, in the spirit of Ceres Solver's per-iteration summary, and your own `callback` still runs after it:

```python
t = torch.linspace(0, 1, 20, dtype=torch.float64)
y = 2 * torch.exp(-3 * t)
x0 = torch.tensor([1.0, 1.0], dtype=torch.float64)
res = piazzi.least_squares(lambda p: p[0] * torch.exp(-p[1] * t) - y, x0, verbose=True)
```

```text
 iter            fun  rel_decrease      step  n_fun_grad   n_fun  n_system
    0   3.876612e-01     7.208e-01  accepted           0       0         2
    1   3.996416e-03     9.897e-01  accepted           0       0         3
    ...
```

Pass `verbose=10` to print every tenth iteration. The table comes from {func}`piazzi.print_progress`, a ready-made callback: use `callback=piazzi.print_progress(file=...)` to write it elsewhere than standard output.
