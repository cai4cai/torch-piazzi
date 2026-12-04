# Large sparse problems

`system(x)` may return `H` as a sparse COO or CSR tensor, as in bundle adjustment, where `JᵀJ` has millions of entries but is 99.7 % zeros. {func}`~piazzi.gauss_newton` (or {func}`~piazzi.least_squares_system`, which chooses the method by name) then needs only the diagonal of `H` and products with it. The `linear_solver` argument chooses how the damped system `(H + diag(damping)) d = -g` is solved:

| Linear solver | Notes |
|---|---|
| {func}`piazzi.dense_solver` | Direct `torch.linalg.solve`. This is the default for a dense `H`. |
| {func}`piazzi.cg_solver` | Preconditioned conjugate gradients from [torchsparsegradutils](https://github.com/cai4cai/torchsparsegradutils). This is the default for a sparse `H`. It accepts your own preconditioner, for example block-Jacobi. It is an optional dependency: `pip install "piazzi[sparse]"`. |
| {func}`piazzi.qr_solver` | QR of the Jacobian instead of the normal equations, so that `JᵀJ` is never formed and the condition number is not squared. It needs a dense `J` (a sparse one makes it raise), which {func}`piazzi.least_squares` gives it (`linear_solver="qr"`, or {func}`piazzi.LocalQuadraticModel.from_jacobian` in your own system); with a `(loss, g, H)` system it raises a `ValueError`. It is for ill-conditioned problems, not large sparse ones (see below). |
| {func}`piazzi.lsmr_solver` | LSMR on the Jacobian, from products with `J` and `Jᵀ` only: no `JᵀJ`, no factorisation and no copy of `J`, which can be dense or sparse (COO, CSR or CSC). It needs the Jacobian, not `H` (see below), and the same optional dependency as the CG solver. Its tolerances are tight by default (`1e-10`); loosen them for a large problem. |
| {func}`piazzi.schur_solver` | Schur complement for the arrow-shaped normal equations of a bundle adjustment: it eliminates the block-diagonal points (`schur_solver(n_eliminate=3 * n_points, block_size=3)`, cameras first) and solves an exact reduced system for the cameras. The point–camera coupling stays sparse; each point contributes only to the coordinates it couples. The reduced camera matrix remains dense. Blocks are checked and cached with the model so that a rejected trial does not read them again. |
| {func}`piazzi.iterative_schur_solver` | The same elimination, but CG on the reduced camera system instead of a dense Cholesky: `S = U - W V⁻¹ Wᵀ` is never formed (only products with sparse `U` and `W` and the small blocks of `V⁻¹`), so memory stays that of `H` and it reaches many more cameras than `schur_solver`, at the price of an approximate step (like Ceres's `ITERATIVE_SCHUR`). It takes `tol`, `max_iter` and a Jacobi preconditioner built from the diagonal of `S`, and needs torchsparsegradutils. |
| any `solver(model, damping) -> d` | See {data}`piazzi.LinearSolver`. |

For a solver that works on the Jacobian, `system(x)` returns a {class}`~piazzi.LocalQuadraticModel` built with `from_jacobian(loss, r, J)` (the weighted residuals and Jacobian for a robust loss, with `J` dense or sparse) instead of the tuple; `H` is then only formed if a solver reads it, and for a sparse `J` it is a sparse `H` (so the default solver is CG). A system that creates new tensors at every call, such as the sparse `H` here, saves a copy of `H` by returning a `LocalQuadraticModel(loss, g, H)`, which the solver keeps without copying (a tuple is copied, since a system may reuse its buffers): do not modify those tensors afterwards.

`damping="marquardt"` (see {doc}`solvers`) is usually needed on these problems, whose parameters have very different scales.

{class}`piazzi.ResidualBlocks` assembles such a sparse `JᵀJ` for you. You write the residual of one observation, say which blocks of the parameters each observation uses (`index`) and how each kind of block is parametrised (a manifold per group), and it computes the per-observation Jacobians with `vmap(jacfwd)` through the manifolds' `plus`, accumulates the gradient and the blocks of `H` into a sparse COO matrix (the sparsity pattern is computed once per device), and applies a robust `loss` elementwise. `blocks.system` is the `system` for the solvers and `blocks.manifold` their `manifold`; a fixed parameter is a {class}`piazzi.Subset` manifold.

The {doc}`bundle adjustment notebook <../examples/bundle_adjustment>` uses it for the cameras and points, and compares the CG solver with {func}`piazzi.schur_solver`, on the CPU and on a GPU.

## Matrix-free problems

When even `J` or `H` is too large to hold (a deformable registration with hundreds of thousands of parameters, where a fused kernel computes `v ↦ Jᵀ(J v)` or the products `J v` and `Jᵀ u` but never the matrix), the model can be matrix-free:

- `LocalQuadraticModel.from_operator(loss, g, matvec, diag=None)` gives `H` as the function `v ↦ H v`. The default solver is CG ({func}`piazzi.cg_solver`).
- `LocalQuadraticModel.from_jacobian(loss, r, (jvp, vjp, shape), diag=None)` gives `J` as the products `v ↦ J v` and `u ↦ Jᵀ u` (`shape` is `(m, n)`), for {func}`piazzi.lsmr_solver` (or CG, through `JᵀJ v`, with the default `linear_solver`).

Neither has an `H`: reading it raises a `ValueError`, and so do the solvers that need it ({func}`piazzi.dense_solver`, {func}`piazzi.schur_solver`, the dog-leg and trust-region methods, and {func}`piazzi.qr_solver`, which needs a dense `J`). {func}`piazzi.least_squares_system` with `method="lm"` or `"gn"`, `x_scale=` and the usual stopping tests work as they do on a stored matrix. The products run on the device and in the dtype of `x`, wherever the solve is placed (`solve_device`, `solve_dtype`): the vectors cross to your function and back.

The diagonal of `H` is the one thing that costs `n` products for an operator, so it is optional:

| `diag=` | `damping="marquardt"` | `damping="identity"` | CG preconditioner |
|---|---|---|---|
| given (a vector, or a function called once; a kernel can often accumulate the squared column norms of `J` for free) | works | works | Jacobi |
| not given | raises a `ValueError` that says why | works: the scale of `H` that sets the initial damping and the ridge is estimated once, at the first point: the largest eigenvalue (initial damping) from 10 power-iteration products, and the mean diagonal (the ridge of Gauss-Newton) from 10 Hutchinson probes | none |

The estimate and the products of CG and LSMR are not counted in the result (`n_system` and `n_fun` count evaluations of your `system`, not products; a counter for them is #77).
