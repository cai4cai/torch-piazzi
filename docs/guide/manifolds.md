# Manifolds: poses and rotations

Pass `manifold=` to {func}`~piazzi.least_squares`, {func}`~piazzi.gauss_newton`, {func}`~piazzi.lbfgs` or {func}`~piazzi.minimize` to keep `x` on a constrained set, as Ceres Solver's [`Manifold`](https://ceres-solver.readthedocs.io/latest/nnls_modeling.html#manifold) does. A manifold supplies `plus(x, delta)`, which moves `x` by a tangent vector. The solver takes its Jacobian or gradient with respect to `delta` at zero, by autodiff through `plus`, and applies each step as `x <- plus(x, step)`. A pose in 3D, i.e. a 6 degree-of-freedom object represented as a 4x4 matrix, therefore gives a 6-column Jacobian, and every iterate stays a rigid transform.

## How piazzi optimises on a manifold

### Three spaces

Take a rotation as the running example. Three different spaces are involved, and it helps to keep them apart.

| Space | What it is | For {class}`~piazzi.SO3` | For {class}`~piazzi.SE3` | Where you meet it |
|---|---|---|---|---|
| Ambient space | How a point is stored: a tensor of shape `ambient_shape` | 9 numbers (a 3 x 3 matrix) | 16 numbers (a 4 x 4 matrix) | `x0`, the argument of your `fun`, `result.x`, `info.x` |
| Manifold | The ambient tensors that are valid points | the rotation matrices, 3 degrees of freedom | the rigid transforms, 6 degrees of freedom | the points the solver evaluates `fun` at |
| Tangent space at `x` | The directions in which `x` can move while staying on the manifold, written in a basis of coordinates | 3 numbers, a rotation vector `w` in radians | 6 numbers, `(rho, omega)`: a translation then a rotation vector | steps, gradients, Jacobian columns, `max_step`, `step_tol`, `gtol`, `x_scale` |

**The ambient space** is plain storage. A 3 x 3 tensor can hold any matrix; only some of those are rotations. piazzi keeps points in this form so that your objective is ordinary PyTorch code (`T[:3, :3] @ p + T[:3, 3]`) and needs no special tensor type.

**The manifold** is the subset of ambient tensors that are valid points, here the 3 x 3 matrices with `R^T R = I` and `det R = 1`. It is curved: the average of two rotation matrices is not a rotation, so a solver cannot simply add a step to `x` as it would on plain vectors. It has fewer degrees of freedom (3) than the ambient space has numbers (9).

**The tangent space at `x`** is the set of velocities of curves on the manifold that pass through `x`: the directions in which `x` can move to first order. It is a vector space, so steps can be added, scaled and compared in it, and it has exactly as many dimensions as the manifold has degrees of freedom. Each manifold class fixes a basis for it, and piazzi works with the coordinates in that basis, a plain vector `delta` of length `tangent_size(x)`. For {class}`~piazzi.SO3` with the default `side="right"`, `delta` is a rotation vector in the body frame: an axis times an angle in radians. There is one tangent space per point; the tangent spaces at two different rotations are different spaces, even if both are described by 3 numbers.

### The retraction connects them

A manifold class supplies one operation that connects the tangent space to the manifold: `plus(x, delta)`, written x ⊞ δ in Ceres. It moves the point `x` along the tangent vector `delta` and returns a point on the manifold:

- `plus(x, 0) == x`, and for a small `delta` the point moves, to first order, along the tangent vector whose coordinates are `delta`;
- for {class}`~piazzi.SO3`, `plus(R, w) = R @ so3_exp(w)`;
- for {class}`~piazzi.Euclidean`, `plus(x, delta) = x + delta`, which is how the solvers behave without a manifold.

In the mathematical vocabulary, `plus(x, ·)` is a *retraction* at `x` written in tangent coordinates: it is smooth, maps `0` to `x`, and its derivative at `0` maps the coordinates one-to-one onto the tangent space. Near `delta = 0`, `delta -> plus(x, delta)` is therefore a local parametrisation of the manifold around `x`, a *chart* centred at `x`. It need not be the exponential map of a metric: the default retraction of {class}`~piazzi.SE3` updates rotation and translation separately, and `retraction="exp"` uses the group exponential instead. Both agree to first order, which is all a step's model sees.

For a Lie group such as SO(3) or SE(3), the tangent coordinates at every point are those of the Lie algebra (the tangent space at the identity), carried to `x` by the group product: on the right for `side="right"` (body frame) or on the left for `side="left"` (world frame). The same `delta` therefore means "rotate by this vector in the body frame" at every point, which is why the coordinates feel the same everywhere even though the tangent spaces differ. A `pivot` keeps this but changes the basis: {class}`~piazzi.SE3` with `pivot=c` uses the increment `C D C^-1`, with `C` the translation by `c`, so its coordinates are those of the Lie algebra in a basis conjugated by `C`, in which `omega` rotates about `c` rather than about the frame's origin.

### What a solver does with them

Every iteration of a piazzi solver works in the chart centred at the current point `x`:

1. It looks at the objective through the chart, `delta -> fun(plus(x, delta))`, and differentiates it at `delta = 0` by autodiff through `plus`. This gives the gradient (or the Jacobian of the residuals) in tangent coordinates: 3 columns for a rotation, not 9.
2. It computes a step `delta` in those coordinates, exactly as it would for a plain vector: a Gauss-Newton or Levenberg-Marquardt step, an L-BFGS direction and line search, a trust-region step.
3. It moves to `plus(x, delta)`. The next iteration starts again at step 1, with a new chart centred at the new point.

So the chart moves with the iterate, and no step is taken far from the point its model was built at. This matters because no parametrisation of the rotations by 3 numbers is both one-to-one and smooth everywhere: Euler angles have gimbal lock, and rotation vectors reach every rotation within a half-turn but give two vectors for each half-turn and get increasingly distorted beyond it. A chart centred at the current point is only ever used near its centre, where it is undistorted. (A local solver can still work in one chart fixed for a whole run, as long as the chart's derivative stays invertible along the way; [Third-party backends](#third-party-backends) explains when piazzi does that, and what it costs.)

Consequences worth knowing:

- **Your objective sees ambient points only, and only points on the manifold.** `fun` receives a 3 x 3 rotation matrix, never a tangent vector. The solver first moves `x0` onto the manifold with `project` (for {class}`~piazzi.SO3`, the nearest rotation), and every later point comes out of `plus`, which stays on the manifold to working precision. `fun` can be any function of the stored tensor; it does not need to enforce `R^T R = I` itself.
- **`x0` and `result.x` are points, not coordinates.** You pass `torch.eye(3)` and get a rotation matrix back. There is no fixed origin and no global set of coordinates: the tangent coordinates exist only relative to the current point.
- **Tolerances and limits are measured in tangent coordinates.** `max_step` caps each component of the step (radians for a rotation, the units of `x` for a translation), `step_tol` tests its size, and `gtol` tests the gradient with respect to `delta`. Pick them in those units.
- **The minimisers are those of `fun` restricted to the manifold.** The chart changes how the solver gets there, not where it ends: at a minimiser, the gradient with respect to `delta` is zero whichever retraction is used.

For readers who know Riemannian optimisation: the gradient with respect to `delta` at `0` is the Riemannian gradient expressed in the coordinate basis, for the metric in which that basis is orthonormal (the bi-invariant metric of SO(3), with `w` in radians). The solvers use only first-order information about the retraction. Gauss-Newton and Levenberg-Marquardt rebuild their model in each new chart, so they need nothing more; L-BFGS and BFGS keep their curvature pairs in tangent coordinates and reuse them in the next chart without vector transport, which is exact on plain vectors and a first-order approximation on a curved manifold. `x_scale` (below) is a fixed linear change of the tangent coordinates, `delta = x_scale * y`, so it changes the basis, and with it the metric that `max_step`, `step_tol`, `gtol` and the identity starting Hessian of L-BFGS refer to, but not the minimisers.

## Built-in manifolds

| Manifold | Stored as | Tangent | Notes |
|---|---|---|---|
| {class}`~piazzi.Euclidean` | any tensor | same size | The default behaviour; a shape is only needed inside `Product`. |
| {class}`~piazzi.Subset` | vector | free entries | Holds some entries fixed, like Ceres's `SubsetManifold`. |
| {class}`~piazzi.SO3` | 3 x 3 rotation | 3 | `R @ so3_exp(w)` (body frame), or `so3_exp(w) @ R` with `side="left"`. |
| {class}`~piazzi.SE3` | 4 x 4 rigid transform | 6, `(rho, omega)` | `retraction="exp"` uses the true SE(3) exponential (a screw motion). `pivot` sets the point that rotations turn about. |
| {class}`~piazzi.Product` | flat vector | sum | Use `M.join(...)` to build `x0` and `M.split(x)` to unpack it, for example a pose plus camera intrinsics. |

After composing, {class}`~piazzi.SO3` and {class}`~piazzi.SE3` re-orthonormalise the rotation with one Newton-Schulz step of the polar decomposition, `R <- R - 0.5 R (R^T R - I)` (written so that the correction, a small matrix, is computed almost without rounding). Without it, the rounding errors of the matrix products accumulate: after 10,000 float32 updates a rotation was about 1e-5 off orthogonal, enough for slightly non-rigid cameras to fit bundle-adjustment data better than any rigid ones. With it, the error stays at the level of a single update (about 1e-7 in float32). The step squares the distance to SO(3) and leaves the derivative of `plus` at `delta = 0` unchanged, at the cost of two 3 x 3 products. It corrects rounding, not arbitrary matrices, so the solvers first move `x0` to the nearest rotation with the manifold's `project` method (Newton's iteration for the polar decomposition, which converges from any matrix with a positive determinant). This matters when `x0` is only roughly a rotation, for example a float32 result refined in float64, which is orthogonal only to about 1e-7: without it, a starting matrix that fits the data better than any rotation was reported as converged although it is not a rotation. A rotation that is already orthogonal to working precision is left unchanged, and a matrix with a negative determinant (a reflection) raises `ValueError`.

The manifolds also provide `minus(y, x)`, which inverts `plus`. The solvers don't use it, but it measures errors between points. {func}`~piazzi.so3_exp`, {func}`~piazzi.so3_log`, {func}`~piazzi.se3_exp`, {func}`~piazzi.se3_log` and {func}`~piazzi.so3_hat` work on batches, with finite derivatives in forward and reverse mode, including at the identity and near a half-turn.

## Rigid registration

```python
P, Q = ...  # matching 3D points, Q ~ R @ p + t
res = piazzi.least_squares(lambda T: P @ T[:3, :3].T + T[:3, 3] - Q, torch.eye(4), manifold=piazzi.SE3(pivot=P.mean(0)))
res.x  # a 4 x 4 rigid transform
```

**Set the pivot for registration.** Put `pivot` at the centre of the object. If the object sits far from the origin, a rotation about the origin also moves it a long way. Rotation and translation are then strongly coupled and Gauss-Newton crawls. In the tests, a point set 140 units from the origin converges in 5 Gauss-Newton iterations with the pivot at its centre, and has not converged after 10 without it.

**Scale the tangent coordinates when they have different units.** The first three tangent coordinates of `SE3` are a translation, in the units of `x`, and the last three a rotation in radians. For an object 100 units from the pivot, a radian moves it 100 times more than a unit of translation, so the cost is badly scaled in these coordinates. Gauss-Newton steps are not affected (they carry the curvature), but L-BFGS starts from an identity Hessian, Levenberg-Marquardt damps with the identity, and `max_step`, `step_tol` and the step of {func}`~piazzi.finite_difference` are all measured in tangent coordinates. Give the solver an `x_scale`, as in SciPy's {func}`scipy.optimize.least_squares`: the size of a unit change of each coordinate, so that the solver works in `y = x / x_scale`:

```python
scale = torch.tensor([100.0] * 3 + [1.0] * 3)  # a unit of y: 100 units of translation, or 1 radian
res = piazzi.minimize(cost, torch.eye(4), "lbfgs", manifold=piazzi.SE3(pivot=P.mean(0)), x_scale=scale)
```

`x_scale` is accepted by {func}`~piazzi.least_squares`, {func}`~piazzi.lbfgs`, {func}`~piazzi.bfgs`, {func}`~piazzi.hzcg`, {func}`~piazzi.minimize` (with `method="lbfgs"`, `"bfgs"` or `"hzcg"`, and the `torch.optim` and pytorch-minimize methods) and {func}`~piazzi.finite_difference` (give it the same value as the solver), and by the SciPy and PyPose wrappers (see [Third-party backends](#third-party-backends)), with or without a manifold: on a plain vector it scales the variables. The objective, the callbacks and the result see `x` itself; the solution is the same, only the path to it changes. For a {class}`~piazzi.Product`, give one entry per tangent coordinate of all the blocks, in order (for example 7 for an `SE3` pose and one `Euclidean(1)` factor). In the tests (60 points about 100 units from the pivot, L-BFGS with an Armijo line search) the scale reduces the value-and-gradient evaluations from 78 to 17 in float64 and from 41 to 12 in float32. `max_step`, `step_tol` and `gtol` are then measured in the scaled coordinates (a scale of 100 on a translation of 100 units is a step of 1, and the gradient with respect to `y` is 100 times larger), so values chosen for unscaled coordinates may need adjusting. This is also how to give rotation and translation separate limits: a scalar cap or tolerance `t` limits coordinate `i` to `t * x_scale[i]` in `x`, so with the scale above `max_step=0.1` caps a step at 10 units of translation and 0.1 rad of rotation, and `step_tol` stops on the same proportions. The ratio between the limits is the ratio of the scales, so it follows from the conditioning of the problem rather than being set separately. For SciPy's `x_scale="jac"`, which takes the scale from the Jacobian as the run goes (per tangent coordinate on a manifold), pass `x_scale="jac"` to {func}`~piazzi.least_squares` or {func}`~piazzi.least_squares_system` with `method="lm"`, `"gn"` or `"dogleg"`; it is not `damping="marquardt"`, which leaves the coordinates alone (see the [solvers guide](solvers.md)). A good scale is the ratio of the sensitivities of the cost to a unit of each coordinate (here, the distance of the data from the pivot), which you can estimate from the columns of the Jacobian at the start.

**Limit the step with `max_step` only if you need to.** There is no cap by default, except for Gauss-Newton, which moves no tangent coordinate by more than the largest entry of the stored point, or 1 if that is larger (for a pose, the size of its translation). A cap applies to every tangent component, radians and translation units alike, so a small one, chosen for the rotation, slows down a large translation; give an `x_scale` too in that case.

## Design choices

Ceres Solver, PyPose and piazzi follow the same model, described above: points are kept in their stored form, steps are computed in tangent coordinates, and a retraction applied at the current point re-centres the chart after every step. They differ in where the retraction lives and in what your cost function receives.

| Library | Points (inputs and outputs) | Your cost function receives | Steps | Where the retraction lives | Chart |
|---|---|---|---|---|---|
| Ceres Solver | stored form, for example a quaternion (4 numbers) | the stored numbers (`double` arrays) | tangent coordinates | a `Manifold` attached to each parameter block, with `Plus` and its Jacobian written by hand | re-centred every step |
| PyPose | stored form, a `LieTensor` (7 numbers `[t, q]` for SE3) | `LieTensor` parameters of an `nn.Module`, used through group operations | tangent coordinates, padded with zeros to the stored size in the dense path | the tensor type: `add_` is `Exp(delta) * X`, a left update | re-centred every step |
| piazzi | stored form, a plain tensor (a 4 x 4 matrix for {class}`~piazzi.SE3`) | a plain tensor, used with ordinary PyTorch code | tangent coordinates | a {class}`~piazzi.Manifold` passed to the solver; its derivative comes from autodiff through `plus` | re-centred every step |

piazzi's wrappers of third-party solvers keep piazzi's conventions; see [Third-party backends](#third-party-backends) below.

Two choices matter most in practice for pose problems:

- **Which point rotations are about.** Ceres's quaternion manifold and PyPose perturb on the left (about the world origin); for an object far from the origin a small rotation then also moves it a long way, which couples rotation and translation. {class}`~piazzi.SE3` perturbs on the right by default and takes a `pivot`.
- **Decoupled vs screw retraction, and SE(3) vs `Product(SO3, R^3)`.** All of these describe the same set of poses, so they share minimisers. The decoupled and screw retractions have identical derivatives at `delta = 0`, so they give the same Gauss-Newton step and differ only in the curve along which it is applied. A product with a world-frame translation has a Jacobian that differs by an invertible linear map; Gauss-Newton steps are invariant to that, but Levenberg-Marquardt damping, L-BFGS scaling and `max_step` are not. The decoupled update (`rho` added as a body-frame translation) is the simpler default; the true SE(3) exponential is available as `retraction="exp"`.

The design follows Ceres's `Manifold`, which keeps parameters as plain tensors. The [`_manifolds.py`](https://github.com/cai4cai/torch-piazzi/blob/main/src/piazzi/_manifolds.py) module docstring compares it with Ceres, [PyPose](https://github.com/pypose/pypose) and [GeoTorch](https://github.com/lezcano/geotorch), and [`tests/test_ceres_manifolds.py`](https://github.com/cai4cai/torch-piazzi/blob/main/tests/test_ceres_manifolds.py) ports Ceres's manifold and rotation tests.

## Third-party backends

The wrappers of other libraries ({doc}`backends` and {doc}`torch-optim`) keep piazzi's conventions: `x0`, the point `fun` receives, `info.x` and `result.x` are tensors in their stored form, and the manifold and the scaling are given as `manifold=` and `x_scale=`. Behind that interface, each wrapper follows one rule: **where the library supports a feature itself, use it as it is; otherwise adapt it exactly where that is possible, and through a fixed chart, or not at all, where it is not.**

| Backend | `x_scale` | `manifold=` |
|---|---|---|
| {func}`piazzi.scipy.least_squares` | SciPy's own, including `"jac"` | fixed chart at `x0` |
| {func}`piazzi.scipy.minimize` | exact change of variables, `y = x / x_scale` (scaled tangent coordinates with a manifold) | fixed chart at `x0` |
| {func}`piazzi.pypose.least_squares` | exact change of variables, plain vectors only | PyPose's own Lie group updates, where they are the manifold's `plus`; otherwise an error |
| pytorch-minimize, `torch.optim` | exact change of variables (scaled tangent coordinates with a manifold) | fixed chart at `x0` |
| {func}`piazzi.nlopt.minimize` | exact change of variables (scaled tangent coordinates with a manifold), with a default `initial_step` of one `x_scale` | fixed chart at `x0` |
| {func}`piazzi.cma.minimize` | cma's own `CMA_stds` (a standard deviation of `sigma0 * x_scale` per coordinate, tangent coordinates with a manifold) | fixed chart at `x0` |

**PyPose's own updates.** PyPose updates a `LieTensor` on the left with the group exponential, `X <- Exp(delta) X`, and re-centres its chart at every step, as piazzi does. {func}`piazzi.pypose.least_squares` converts the point to a `LieTensor` and back when that update is exactly the manifold's `plus`: {class}`piazzi.pypose.SE3` (`SE3(side="left", retraction="exp")`, with or without a pivot) and {class}`piazzi.pypose.SO3` (`SO3(side="left")`). Any other manifold, the default `SE3()` included, raises rather than being emulated.

**An exact change of variables for `x_scale`.** On plain vectors, a solver with no scaling of its own can work in `y = x / x_scale`: `fun` receives `x0 + x_scale * (y - y0)`, with `y0 = x0 / x_scale`. This is linear, so it is exact everywhere, unlike a chart: bounds convert by the same map (the point is clamped to the box, which rounding in the map could leave by an ulp), and derivatives by the chain rule. The solver's variables have the size of `x / x_scale` rather than being an offset from `x0`, so its tolerances relative to its variables keep their meaning, and `fun` receives `x0` itself first.

**A fixed chart for a manifold.** A library with no manifolds of its own, which runs its own loop, cannot re-centre a chart at every step. The wrapper then gives it the tangent coordinates `delta` of one chart fixed at `x0` for the whole run, `x = manifold.plus(x0, delta)`, with `delta` starting at zero (scaled by `x_scale` where the library does not scale them itself). This is the chart of the first iteration of a native solver, kept for the whole run. Its two costs:

- it distorts directions away from `x0`. At `delta = 0`, the chart's coordinates are the tangent coordinates at `x0`. Elsewhere, a change of `delta` is a change of the tangent coordinates at the current point only up to an invertible linear map, which varies along the run (for a rotation, the right or left Jacobian of SO(3)), so a unit step moves the point by different amounts in different directions. The library's model (an identity starting Hessian, damping, `x_scale`, tolerances) does not know about that map. The chart itself stays usable wherever the derivative of `plus(x0, ·)` is invertible; it need not be one-to-one, since a local method does not mind that two values of `delta` give the same point. For {class}`~piazzi.SO3` and {class}`~piazzi.SE3`, that covers every rotation (one a half-turn from `x0` is at `abs(omega) = pi`), and the chart degenerates only as `abs(omega)` approaches `2 pi`, which a run reaches only by overshooting far past the solution. `torch.optim.LBFGS` in a fixed chart registers SE(3) poses rotated by up to 179 degrees from `x0` (see the script below);
- the library's tolerances relative to the size of its variables (SciPy's `xtol`, say) are relative to `delta`, the distance from `x0`, which starts at zero, so they are stricter near the start. Tolerances on the value or the gradient are not affected.

**Re-centring in `torch.optim`.** The `torch.optim` wrapper runs the loop itself, so it can move the chart to the new point after every iteration, as the native solvers do: `options={"manifold_recentering": True}` in {func}`piazzi.minimize`. The gradient in the new chart comes from the gradient with respect to the point at the last evaluation, pulled back through `plus`, so re-centring costs no evaluation. The optimiser's state (L-BFGS's history, Adam's moments) carries over from one chart to the next without transport, and that makes re-centring the slower option in practice, probably because L-BFGS's history then mixes coordinates of different charts. On SE(3) registrations from 30 to 179 degrees (20 starts each, float32 and float64), `torch.optim.LBFGS` solved essentially every run either way, but needed 1.2 to 2 times more evaluations with re-centring than in the fixed chart (59 against 30 at 150 degrees in float64). So the fixed chart is the default. The comparison is [`scripts/manifold_recentering.py`](https://github.com/cai4cai/torch-piazzi/blob/main/scripts/manifold_recentering.py), which prints the table in under half a minute; run it again after changing either chart.

A parametrisation by the Lie algebra, `X = Exp(xi)`, would be a fixed chart too, anchored at the identity instead of at `x0`. It starts where `Exp` already distorts directions (the further `x0` is from the identity, the more), and in SE(3) its translation coordinates are not the translation, so rotation and translation are coupled. The chart at `x0` is that parametrisation moved to the starting point (exactly for `retraction="exp"` without a pivot, and to first order otherwise), where it is undistorted.

## Writing your own manifold

Subclass {class}`~piazzi.Manifold`, set `ambient_shape` (the shape a point is stored in, or `None` for any shape) and implement `tangent_size(x)` and `plus(x, delta)`; `minus(y, x)` is optional. The solvers only need `plus` and its derivative at `delta = 0`, which they take by autodiff, so `plus` must be differentiable in forward mode (`torch.func.jacfwd`).

`plus` must also take a batch of points: `delta` of shape `(*batch, tangent_size)` and `x` of shape `(*batch, ambient_size)` or `(*batch, *ambient_shape)`, moved point by point, returning the shape of `x`. The leading dimensions of `delta` say which dimensions are the batch, so a single point is the case of a 1-D `delta`. {class}`~piazzi.ResidualBlocks` moves all the blocks of a group in one call, and {func}`piazzi.least_squares_batched` the points of all the problems in a call when it takes the Jacobian by autodiff. Write it with `...` for the leading dimensions (`x.reshape(*delta.shape[:-1], 4, 4)`, `R @ dR`, `(R @ t[..., None])[..., 0]`), as the built-in manifolds do; `torch.func.vmap(plus)` is the fallback for code that only handles one point. `minus` and `entry_scale`, if you override them, must take a batch the same way, `(*batch, *ambient_shape)` or `(*batch, ambient_size)`: {class}`~piazzi.ResidualBlocks` calls them on all the blocks of a group, and the `ambient_shape` tells the batch apart from the point (the built-in manifolds do this; {class}`~piazzi.Euclidean` needs a shape for a batched `minus`). The default `entry_scale`, `abs(x)`, already does.

Optionally override `entry_scale(x)`, the size each entry of a point is computed at. The solvers treat a change of a few units in the last place of it as rounding noise when they decide that a Newton-like step no longer moves `x`. The default, `|x|`, suits independent coordinates; {class}`~piazzi.SO3` and {class}`~piazzi.SE3` use 1 for rotation-matrix entries, whose rows have norm 1.

Override `project(x)` if your `plus` corrects the point (as {class}`~piazzi.SO3` re-orthonormalises it): the solvers call it once on `x0`, before evaluating anything, so that the first step does not make an unpredicted jump onto the manifold. It receives a point, flattened or in `ambient_shape`, or a batch of shape `(n, *ambient_shape)` (from {class}`~piazzi.ResidualBlocks`), and must return a point already on the manifold unchanged, bit for bit. The default returns `x`.
