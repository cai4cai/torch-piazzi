# Separable problems and correlation

Many models are linear in some of their parameters: a sum of exponentials with unknown amplitudes, a spline with unknown coefficients, a warped signal with an unknown gain and offset. Write such a model as $y \approx \Phi(\theta)\, c$, where the basis $\Phi(\theta)$ of shape `(N, k)` depends nonlinearly on $\theta$ and the coefficients $c$ enter linearly. For a given $\theta$, the best $c$ is a linear least-squares fit, so it need not be an optimisation variable.

## Variable projection

{func}`piazzi.varpro_residual` returns the residual of that inner fit, $r = P^\perp_{\Phi(\theta)}\, y$, together with the best coefficients. Minimising $\tfrac12 \lVert r \rVert^2$ over $\theta$ alone is the variable projection (VarPro) method of Golub and Pereyra: the same minimisers as the joint fit over $(\theta, c)$, with fewer parameters and no starting guess for $c$. Call it inside your residual function and pass `has_aux=True`, so that the coefficients at the solution come back in `res.aux`:

```python
def residuals(rates):
    Phi = torch.stack([torch.exp(-rates[0] * t), torch.exp(-rates[1] * t), torch.ones_like(t)], -1)
    return piazzi.varpro_residual(Phi, y)  # (r, c)


res = piazzi.least_squares(residuals, torch.tensor([0.1, 1.0]), has_aux=True)
rates, coefficients = res.x, res.aux
```

Forgetting `has_aux=True` raises a {class}`TypeError` that says so. {func}`piazzi.scipy.least_squares` takes `has_aux` too.

It is a differentiable tensor function, not a solver, so everything else is unchanged: the Jacobian comes from autodiff through the projection, value-only evaluations (rejected steps) skip the Jacobian, and methods, robust losses, manifolds and callbacks work as usual. It adds a QR factorisation of the `(N, k)` basis to each evaluation, which is negligible next to an expensive model.

- **Jacobian.** `jacobian="full"` (the default) differentiates through the QR factorisation, which gives the exact Jacobian of Golub and Pereyra. `jacobian="kaufman"` gives Kaufman's approximation $-P^\perp (\partial\Phi)\, c$, which drops a term proportional to the residual. The two agree when the fit is exact, and the residuals and coefficients are the same for both. In the {doc}`notebook <../examples/variable_projection>`, the full Jacobian converges from slightly more starts, in slightly fewer iterations.
- **Other solvers.** The reduced cost $\tfrac12 \lVert r \rVert^2$ is an ordinary function of $\theta$, so {func}`piazzi.minimize` (L-BFGS) can minimise it too. Its gradient is $-(\partial\Phi\, c)^\top r$: since the cost is minimal in $c$, its derivative is that at fixed $c$. Both Jacobian options give this exact gradient and differ only in the Gauss-Newton curvature $J^\top J$, so `jacobian` matters only for {func}`piazzi.least_squares`.
- **Weights.** `weights` (non-negative, of shape `(N,)`, cast to the dtype of `Phi`, so a boolean mask works) weigh the squared residuals, and the residual is $W^{1/2}(y - \Phi c)$. A weight may depend on $\theta$, such as a mask of the region where two signals overlap: where it is zero, the residual and its derivative are zero. A negative weight raises a {class}`ValueError`.
- **Blocks.** Leading dimensions are batch dimensions with their own coefficients: `Phi` of shape `(B, N, k)` and `y` of shape `(B, N)` fit `B` independent blocks.
- **Rank.** The basis needs full column rank (at least `k` rows with a positive weight, independent columns). Where the basis is rank-deficient to working precision (two equal rates, say), the coefficients are not determined, and `r` and `c` are NaN, so the solver rejects that trial point. Without this check, QR would return a finite residual projected off an arbitrary extra direction, with a cost below the true one.

## Correlation

When the linear parameters are a gain and an offset, $g \approx a f + b$, the fit is a correlation: {func}`piazzi.correlation_residual` returns residuals whose cost decreases with the weighted Pearson correlation $\rho$ of `f` and `g`, and is unchanged by any gain and offset of either. Both signals may depend on $\theta$, as when two images are warped towards each other.

| Mode | Residual | Cost $\tfrac12 \lVert r \rVert^2$ | Maximises |
|---|---|---|---|
| `absolute=True` (default) | $v - \rho\, u$ | $\tfrac12 (1 - \rho^2)$ | $\lvert\rho\rvert$ |
| `absolute=False` | $u - v$ | $1 - \rho$ | $\rho$ |

Here $u$ and $v$ are `f` and `g`, centred and normalised with the weights. With `g` fixed, `absolute=True` is VarPro with the basis $[f,\ 1]$ divided by a constant, so it takes the same steps. `absolute=False` keeps the sign of the correlation, which matters when a negatively correlated alignment is wrong rather than inverted. Its cost is a poorer Gauss-Newton model far from the solution, and in the notebook it needed more than twice as many evaluations from some far-off starts, and ran out of iterations from two. Recover the gain and offset afterwards with one call of {func}`piazzi.varpro_residual` at the solution.

## Gauge directions

A parameter of $\theta$ that only rescales or mixes the columns of $\Phi$, or that only rescales or offsets `f` or `g`, does not change the residual: it is a null direction of the Jacobian. It belongs in $c$, not in $\theta$. Levenberg-Marquardt copes if one is left in (its damping keeps the step finite), but the solution along it is arbitrary.

## Example

The {doc}`variable projection notebook <../examples/variable_projection>` fits a sum of two exponentials from 120 starts: with Levenberg-Marquardt, VarPro converges from all 120 and the joint fit from 87, in about half the iterations, and the elimination helps L-BFGS on the scalar cost ({func}`piazzi.minimize`) as much (119 starts against 88), at more than twice the evaluations of Levenberg-Marquardt. It also compares the full and Kaufman Jacobians, and aligns two signals with an unknown gain and offset, including an inverted contrast, comparing these residuals with L-BFGS on the correlation coefficient itself.

## Avoiding a dense Jacobian

For many observations and few parameters, pass `jacobian_mode="products"` to
{func}`piazzi.least_squares`. It gets the gradient and normal equations from one
residual evaluation, using one Jacobian product per tangent coordinate
followed by a transpose product. It stores the small normal matrix rather
than the residual-by-parameter Jacobian. This trades repeated derivative
products for lower peak memory: for `n` tangent parameters, the current
implementation runs `n` sequential double-pullback products and `n` transpose
products, so it can be slower than batched forward autodiff at large `n`.
It works with both correlation and
variable projection under the default linear loss:

```python
result = piazzi.least_squares(residuals, x0, jacobian_mode="products")
```

Use the default `jacobian_mode="forward"` when supplying `jac`, using a robust
loss, or choosing a linear solver that reads the Jacobian (`"qr"` or `"lsmr"`).
