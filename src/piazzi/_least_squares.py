"""Nonlinear least squares, like ``scipy.optimize.least_squares``, on top of :func:`gauss_newton`."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import torch
import torch.utils._pytree as pytree

from ._common import OptimizeResult, detach_tree, quiet_jvp_warnings
from ._dogleg import dogleg
from ._gauss_newton import gauss_newton
from ._linear_solvers import resolve_linear_solver
from ._local_quadratic_model import LocalQuadraticModel
from ._losses import Loss, check_loss, robust_cost, robust_terms
from ._manifolds import Euclidean, JacobianScaled, Manifold, Scaled, XScale, scaled_manifold
from ._sparse import scale_rows
from ._trf import trf

__all__ = ["least_squares", "least_squares_system", "residual_model"]


def _residuals(out, has_aux: bool) -> torch.Tensor:
    """The residual tensor of ``fun``'s output, with a clear error for a forgotten ``has_aux``."""
    if has_aux:
        if not isinstance(out, (tuple, list)) or len(out) != 2:
            raise ValueError("with has_aux=True the residual function must return (residuals, aux)")
        out = out[0]
    elif not isinstance(out, torch.Tensor):
        raise TypeError(
            f"the residual function returned a {type(out).__name__}, not a tensor; if it returns "
            "(residuals, aux), as piazzi.varpro_residual does, pass has_aux=True"
        )
    return out


def residual_model(
    residual_fun: Callable,
    has_aux: bool = False,
    *,
    loss: Loss = "linear",
    f_scale: float = 1.0,
    curvature: str = "irls",
    manifold: Manifold | None = None,
    jac: Callable | None = None,
    jacobian_mode: str = "forward",
) -> Callable:
    """Build a system from residuals, for :func:`piazzi.gauss_newton`.

    The returned ``system(x)`` gives a :class:`piazzi.LocalQuadraticModel` of the cost
    ``F = 0.5 * sum(C^2 * rho(z))`` with ``z = (r / C)^2`` and ``C = f_scale``, as in
    :func:`scipy.optimize.least_squares`, made by :meth:`~piazzi.LocalQuadraticModel.from_jacobian`. With
    the default ``loss="linear"`` this is ``F = 0.5 * ||r||^2``, ``g = J^T r`` and ``H = J^T J``. For a
    robust loss the gradient is ``g = J^T (rho'(z) * r)`` and ``H = J^T diag(w) J``, with weights ``w`` set
    by ``curvature``; the model holds the weighted pair ``sqrt(w) * J`` and the residuals that go with it
    (Ceres Solver's corrector), so that ``g`` and ``H`` are those and a solver that works on the Jacobian,
    such as :func:`piazzi.qr_solver`, solves the same problem (:func:`piazzi.robust_weights` computes the weighted
    pair). ``H`` is only formed if a solver reads it. The Jacobian ``J`` of shape ``(m, n)`` comes from
    forward-mode autodiff (:func:`torch.func.jacfwd`), which is cheap when there are few parameters, or from
    ``jac``. For large or structured problems, write ``system`` by hand and reduce ``J^T J`` without
    materialising ``J``, and solve it with :func:`piazzi.least_squares_system`.

    Args:
        residual_fun (Callable): ``residual_fun(x) -> r``, or ``(r, aux)`` with
            ``has_aux=True``, where ``r`` is a tensor of residuals of any shape (flattened
            to ``(m,)``) and ``x`` has the shape of the point passed to ``system``.
        has_aux (bool, optional): whether ``residual_fun`` also returns an auxiliary output
            (any tree of tensors), which ``system`` then returns as a fourth element.
            Default: ``False``

    Keyword Args:
        loss (str or Callable, optional): a name from :data:`piazzi.LOSSES`
            (``"linear"``, ``"huber"``, ``"soft_l1"``, ``"cauchy"``, ``"arctan"``), or a
            callable ``rho(z)`` written in PyTorch and applied elementwise, whose derivatives
            come from autograd. Default: ``"linear"``
        f_scale (float, optional): soft margin ``C`` between inlier and outlier residuals,
            in the units of ``r``. Default: ``1.0``
        curvature (str, optional): the weights ``w`` of ``H = J^T diag(w) J`` for a robust
            loss. The gradient does not depend on it, so the choice changes the path, not
            the minimiser. Default: ``"irls"``

            - ``"irls"``: ``w = rho'(z)``, as in iteratively reweighted least squares.
              Ceres Solver uses the same weights for losses with ``rho'' <= 0``, which
              includes every built-in loss.
            - ``"scipy"``: ``w = max(rho'(z) + 2 * rho''(z) * z, eps)``, the model of
              :func:`scipy.optimize.least_squares`. It is more accurate for inliers, but for
              outliers the bracket is negative and floored at ``eps``. When most residuals
              start as outliers, ``H`` is then nearly singular and Levenberg-Marquardt can
              stall; ``method="gn"`` copes better.
        manifold (Manifold, optional): keeps ``x`` on a manifold. ``J`` is then the
            Jacobian of ``delta -> r(manifold.plus(x, delta))`` at ``delta = 0``, so ``g``
            and ``H`` are in tangent coordinates (for example 6 columns for
            :class:`piazzi.SE3`). Pass the same manifold to :func:`piazzi.gauss_newton`.
            Default: ``None``
        jac (Callable, optional): ``jac(x) -> J``, the Jacobian of the residuals at ``x``, as a tensor of shape
            ``(m, n)`` (dense, or sparse COO, CSR or CSC) with ``n`` the size of ``x`` or, with a ``manifold``,
            its tangent space, in place of autodiff. ``residual_fun`` is still called for the residuals (and the
            auxiliary output), so ``jac`` does not have to repeat that work. Default: ``None``, autodiff
        jacobian_mode (str, optional): ``"forward"`` builds the Jacobian by forward-mode autodiff
            when ``jac`` is not supplied. ``"products"`` builds the normal equations column by
            column using autodiff products with ``J`` and ``J^T`` from one residual evaluation,
            without storing ``J``. It requires ``loss="linear"`` and ``jac=None``.
            Default: ``"forward"``

    Returns:
        Callable: ``system(x) -> model``, a :class:`piazzi.LocalQuadraticModel` with ``g`` of shape ``(n,)``,
        ``H`` of shape ``(n, n)`` and, with ``has_aux``, the auxiliary output as ``model.aux``.
        The model also holds the Jacobian ``J`` and residuals ``r`` when available; product
        mode does not provide them to Jacobian-based solvers such as ``"qr"`` and ``"lsmr"``.

    See Also:
        - :func:`piazzi.least_squares`: the high-level interface, which builds and solves this system
          for you.
        - :func:`piazzi.least_squares_system`: solves a system, from this builder or written by hand, with any method.
        - :func:`piazzi.robust_weights`: the weighting of a robust loss, for a system written by hand.
    """
    check_loss(loss, f_scale, curvature=curvature)
    robust = loss != "linear"
    if jacobian_mode not in ("forward", "products"):
        raise ValueError(f"jacobian_mode must be 'forward' or 'products', got {jacobian_mode!r}")
    if jacobian_mode == "products" and (jac is not None or robust):
        raise ValueError("jacobian_mode='products' requires jac=None and loss='linear'")

    def system(x):
        if jac is not None:
            return _model_from_jac(x)
        shape = x.shape
        # jacfwd passes only tensors through has_aux, so aux is split into its tensor leaves
        # (returned through jacfwd) and the rest (kept here), and put back together below.
        static = {}

        def flat(xf) -> tuple[torch.Tensor, tuple[Any, ...]]:
            out = residual_fun(xf.reshape(shape))
            r = _residuals(out, has_aux)
            if has_aux:
                aux = out[1]
                leaves, static["spec"] = pytree.tree_flatten(aux)
                static["leaves"] = leaves
                tensors = [leaf for leaf in leaves if isinstance(leaf, torch.Tensor)]
                return r.reshape(-1), (r.reshape(-1), tensors)
            return r.reshape(-1), (r.reshape(-1),)

        def rebuild(tensors):
            it = iter(tensors)
            leaves = [next(it) if isinstance(leaf, torch.Tensor) else leaf for leaf in static["leaves"]]
            return pytree.tree_unflatten(leaves, static["spec"])

        with quiet_jvp_warnings():
            if jacobian_mode == "products":
                if manifold is None:
                    return model_from_products(flat, x.reshape(-1), rebuild)
                delta = x.new_zeros(manifold.tangent_size(x))
                plus = manifold.plus
                return model_from_products(lambda d: flat(plus(x, d)), delta, rebuild)
            if manifold is None:
                J, extra = torch.func.jacfwd(flat, has_aux=True)(x.reshape(-1))
            else:
                delta = x.new_zeros(manifold.tangent_size(x))
                if delta.numel() == 0:  # every parameter fixed: J has no columns (jacfwd cannot do this)
                    _, extra = flat(manifold.plus(x, delta))
                    J = extra[0].new_zeros(extra[0].numel(), 0)
                else:
                    plus = manifold.plus
                    J, extra = torch.func.jacfwd(lambda d: flat(plus(x, d)), has_aux=True)(delta)
        r, aux = extra[0], (rebuild(extra[1]) if has_aux else None)
        if J.dtype != r.dtype:
            # pytorch/pytorch#207479: under jacfwd, a 0-d float32 tensor combined with a Python scalar (as in
            # 1e4 * x[0] * x[1] - 1.0) gets a float64 tangent, so J comes out float64 for float32 residuals and the
            # products with r fail. The float64 tangent is only more precise: cast it to the residuals' dtype.
            # Remove when #207479 is fixed in a PyTorch release (see docs/contributing.md).
            J = J.to(r.dtype)
        return weighted_model(r, J, aux)

    def model_from_products(flat, point, rebuild):
        evaluation = torch.func.vjp(flat, point, has_aux=True)
        assert len(evaluation) == 3  # vjp includes the auxiliary output when has_aux=True
        r, transpose, extra = evaluation
        (g,) = transpose(r)
        n = point.numel()
        if n:
            # Transpose the pullback with respect to its cotangent to get J v from the same forward pass.
            forward = torch.func.vjp(lambda u: transpose(u)[0], torch.zeros_like(r))[1]
            basis = torch.eye(n, dtype=point.dtype, device=point.device)
            H = torch.stack([transpose(forward(v)[0])[0] for v in basis.unbind()], dim=1)
        else:
            H = point.new_zeros((0, 0))
        aux = rebuild(extra[1]) if has_aux else None
        # g and H are new tensors: from_normal would copy them again
        return LocalQuadraticModel._from_system_output((0.5 * torch.dot(r, r), g, H, aux), True, copy=False)

    def weighted_model(r, J, aux):
        if not robust:
            return LocalQuadraticModel.from_jacobian(0.5 * torch.dot(r, r), r, J, aux)
        loss_val, d1, w = robust_terms(r, loss, f_scale, curvature)
        if bool((w >= 0).all()):  # the usual case: a weighted least-squares problem
            sqrt_w = w.sqrt()
            return LocalQuadraticModel.from_jacobian(
                loss_val, sqrt_w * r if curvature == "irls" else d1 * r / sqrt_w, scale_rows(J, sqrt_w), aux
            )
        # A loss with a negative derivative and the irls weights: no weighted pair has J_w^T J_w = J^T diag(w) J, so
        # the (indefinite) normal equations are formed as they are, and a solver that needs J cannot be used.
        H = _transposed_product(J, scale_rows(J, w))
        return LocalQuadraticModel(loss_val, torch.adjoint(J).matmul(d1 * r), H, detach_tree(aux))

    def _model_from_jac(x):
        assert jac is not None
        out = residual_fun(x)
        r = _residuals(out, has_aux).reshape(-1)
        J = jac(x)
        n = x.numel() if manifold is None else manifold.tangent_size(x)
        if tuple(J.shape) != (r.numel(), n):
            raise ValueError(
                f"jac must return a Jacobian of shape {(r.numel(), n)} (residuals by "
                f"{'variables' if manifold is None else 'tangent coordinates'}), got {tuple(J.shape)}"
            )
        return weighted_model(r, J, out[1] if has_aux else None)

    return system


def _transposed_product(A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
    """``A^T @ B`` for two dense or sparse matrices (sparse ones through COO, where the product is implemented)."""
    if A.layout == torch.strided:
        return A.T @ B
    A = A if A.layout == torch.sparse_coo else A.to_sparse_coo()
    B = B if B.layout == torch.sparse_coo else B.to_sparse_coo()
    return A.T @ B


def _scale_system(system: Callable, manifold: Scaled, has_aux: bool) -> Callable:
    """``system`` in the variables of a ``Scaled`` manifold, ``x = scale * y``: ``g`` and ``J`` times ``scale``."""

    def scaled(x):
        model = LocalQuadraticModel._from_system_output(system(x), has_aux, copy=False)
        return model._scaled(manifold._scale_for(x, model.g))

    return scaled


def _jacobian_scale_system(system: Callable, manifold: JacobianScaled, has_aux: bool) -> Callable:
    """``system`` in the variables of ``x_scale="jac"``: each model in the coordinates ``manifold`` chooses for it."""

    def scaled(x):
        model = LocalQuadraticModel._from_system_output(system(x), has_aux, copy=False)
        if not model.has_diag:
            raise ValueError("x_scale='jac' needs the Jacobian or diag(H): this matrix-free model has no diagonal")
        return model._scaled(manifold.observe(x, model))

    return scaled


def _is_jac(x_scale: XScale | None) -> bool:
    return isinstance(x_scale, str) and x_scale == "jac"


def _check_x_scale(
    x_scale: XScale | None, method: str, region: str | None, damping: str | None = None, bounds: object = None
) -> None:
    """Refuse an ``x_scale`` that the method cannot use, before it becomes a scaled manifold."""
    if x_scale is None:
        return
    if _is_jac(x_scale) and damping == "marquardt":
        raise ValueError("x_scale='jac' does not combine with damping='marquardt': both scale by diag(H)")
    if method == "trf":
        raise ValueError("x_scale is not supported by method='trf'; it scales its variables itself (see damping)")
    if method == "dogleg" and region == "box":
        # The box is the trust region intersected with the bounds, both in x: a scaled box is not implemented (#52).
        raise ValueError("x_scale is not supported by method='dogleg' with region='box'")
    if method == "dogleg" and bounds is not None:
        # x_scale is a change of coordinates, which bounds in x do not follow; damping="marquardt" scales the ellipsoid.
        raise ValueError("x_scale is not supported by method='dogleg' with bounds; use damping='marquardt'")


def _dispatch(
    system: Callable, x0: torch.Tensor, *, method: str, has_aux: bool, manifold: Manifold | None, bounds, **kwargs
) -> OptimizeResult:
    """Run the solver that ``method`` names, for :func:`least_squares` and :func:`least_squares_system`."""
    if method in ("trf", "dogleg") and any(k in kwargs for k in ("line_search", "gll_memory", "zh_eta")):
        raise ValueError(f"line_search, gll_memory and zh_eta need method='gn': method={method!r} has no line search")
    if method == "trf":
        return trf(system, x0, bounds=bounds, has_aux=has_aux, manifold=manifold, **kwargs)
    if method == "dogleg":
        return dogleg(system, x0, has_aux=has_aux, manifold=manifold, bounds=bounds, **kwargs)
    if bounds is not None:
        raise ValueError(f"bounds need method='trf' or method='dogleg', got method={method!r}")
    return gauss_newton(system, x0, method=method, has_aux=has_aux, manifold=manifold, **kwargs)


def least_squares_system(
    system: Callable,
    x0: torch.Tensor,
    *,
    method: str = "lm",
    has_aux: bool = False,
    manifold: Manifold | None = None,
    x_scale: XScale | None = None,
    bounds: tuple | None = None,
    value_fun: Callable | None = None,
    **kwargs,
) -> OptimizeResult:
    """Minimise an objective given as a pre-assembled system, with the method of your choice.

    This is :func:`piazzi.least_squares` for a ``system`` that you assemble yourself, for example a fused kernel that
    computes ``J^T r`` and ``J^T J`` for a registration problem without ever materialising the Jacobian. The method
    is a name, so comparing Gauss-Newton, Levenberg-Marquardt, dog-leg and Trust Region Reflective on it is a
    one-word change.
    The loss is the system's business (:func:`piazzi.robust_weights` applies a robust loss to residuals), so there are
    no ``loss``, ``f_scale`` or ``curvature`` arguments; :func:`piazzi.residual_model` builds a system from residuals.

    Args:
        system (Callable): ``system(x) -> model``, a :class:`piazzi.LocalQuadraticModel`, or the tuple
            ``(loss, g, H)`` (``(loss, g, H, aux)`` with ``has_aux=True``), as for :func:`piazzi.gauss_newton`.
            ``x`` has the shape of ``x0`` (or is a point on ``manifold``), and ``g`` and ``H`` (or the Jacobian) are
            in the tangent coordinates of ``manifold``.
        x0 (Tensor): starting point, of any shape, or a point on ``manifold``.

    Keyword Args:
        method (str, optional): ``"lm"`` (Levenberg-Marquardt), ``"gn"`` (Gauss-Newton), ``"dogleg"``
            (:func:`piazzi.dogleg`) or ``"trf"`` (:func:`piazzi.trf`).
            Default: ``"lm"``
        has_aux (bool, optional): whether ``system`` also gives an auxiliary output, returned detached in
            ``result.aux`` and ``info.aux``. Default: ``False``
        manifold (Manifold, optional): keeps ``x`` on a manifold (see :class:`piazzi.Manifold`); cannot be combined
            with ``bounds``. Default: ``None``
        x_scale (float, Tensor or str, optional): the characteristic size of each variable, as in
            :func:`piazzi.least_squares`. ``system`` stays in the variables ``x``: ``g``, ``H`` and ``J`` are
            rescaled for the solver, which makes new tensors (another copy of ``J`` or ``H``). ``x_scale="jac"`` is
            SciPy's scaling by the column norms of ``J``, as in :func:`piazzi.least_squares`, taken from the
            model's ``J`` or ``diag(H)`` (a matrix-free model needs ``diag=``). Not supported by ``method="trf"`` or
            ``method="dogleg"`` with ``region="box"`` or ``bounds``. Default: ``None``
        bounds (tuple, optional): ``(lb, ub)`` for ``method="trf"`` or ``method="dogleg"``.
            See :func:`piazzi.trf` and :func:`piazzi.dogleg`. Default: ``None``
        value_fun (Callable, optional): ``value_fun(x) -> loss``, the loss alone, which the solvers use for the
            trial points that they only need to compare (a rejected trial of Levenberg-Marquardt, a line-search
            step), counted in ``n_fun``. Without it every such trial is a full evaluation of ``system``, counted in
            ``n_system``, whose result is kept and used if the trial is accepted. Default: ``None``
        **kwargs: other keyword arguments of the method's solver: :func:`piazzi.gauss_newton`,
            :func:`piazzi.dogleg` or :func:`piazzi.trf`, as for :func:`piazzi.least_squares`.

    Returns:
        OptimizeResult: as for :func:`piazzi.gauss_newton`.

    See Also:
        - :func:`piazzi.least_squares`: the same for residuals, with a robust loss.
        - :func:`piazzi.residual_model`: builds a ``system`` from residuals.
        - :func:`piazzi.gauss_newton`, :func:`piazzi.dogleg` and :func:`piazzi.trf`: the solvers it runs, which
          document the other keyword arguments.
        - :class:`piazzi.LocalQuadraticModel`: what a ``system`` returns.

    Example::

        >>> A = torch.tensor([[1.0, 0.0], [1.0, 1.0], [1.0, 2.0]])
        >>> b = torch.tensor([1.0, 2.0, 2.5])
        >>> def system(x):
        ...     r = A @ x - b
        ...     return 0.5 * r @ r, A.T @ r, A.T @ A  # a fused kernel would not form A
        >>> for method in ["lm", "gn", "dogleg"]:
        ...     res = piazzi.least_squares_system(system, torch.zeros(2), method=method)
        ...     print(method, torch.allclose(res.x, torch.tensor([1.0833, 0.75]), atol=1e-3))
        lm True
        gn True
        dogleg True
    """
    _check_x_scale(x_scale, method, kwargs.get("region"), kwargs.get("damping"), bounds)
    if _is_jac(x_scale):
        scaled = JacobianScaled(Euclidean() if manifold is None else manifold)
        system = _jacobian_scale_system(system, scaled, has_aux)
    else:
        scaled = scaled_manifold(manifold, x_scale)
        if x_scale is not None:
            assert isinstance(scaled, Scaled)  # scaled_manifold gives a Scaled manifold when there is an x_scale
            system = _scale_system(system, scaled, has_aux)
    if value_fun is not None:
        kwargs["value_fun"] = value_fun
    return _dispatch(system, x0, method=method, has_aux=has_aux, manifold=scaled, bounds=bounds, **kwargs)


def least_squares(
    fun: Callable,
    x0: torch.Tensor,
    *,
    loss: Loss = "linear",
    f_scale: float = 1.0,
    method: str = "lm",
    has_aux: bool = False,
    curvature: str = "irls",
    manifold: Manifold | None = None,
    x_scale: XScale | None = None,
    bounds: tuple | None = None,
    jac: Callable | None = None,
    jacobian_mode: str = "forward",
    **kwargs,
) -> OptimizeResult:
    """Minimise a sum of squared residuals, like :func:`scipy.optimize.least_squares`.

    Minimises ``0.5 * sum(f_scale^2 * rho((r / f_scale)^2))`` with ``r = fun(x)``. This
    builds a system with :func:`piazzi.residual_model` and solves it, as
    :func:`piazzi.least_squares_system` does, using the residuals alone, without the Jacobian, for
    value-only evaluations. With a ``manifold`` such as :class:`piazzi.SE3`, ``x0`` is a
    point on it (a ``(4, 4)`` pose) and every iterate stays on it.

    Args:
        fun (Callable): ``fun(x) -> r``, or ``(r, aux)`` with ``has_aux=True``, where ``r``
            is a tensor of residuals of any shape and ``x`` has the shape of ``x0``.
        x0 (Tensor): starting point, of any shape, or a point on ``manifold``.

    Keyword Args:
        loss (str or Callable, optional): a name from :data:`piazzi.LOSSES` or a callable
            ``rho(z)``, as in :func:`piazzi.residual_model`. Default: ``"linear"``
        f_scale (float, optional): soft margin between inlier and outlier residuals, in the
            units of ``r``. Default: ``1.0``
        method (str, optional): ``"lm"`` (Levenberg-Marquardt), ``"gn"`` (Gauss-Newton),
            ``"dogleg"`` (Powell's dog-leg trust region, :func:`piazzi.dogleg`) or ``"trf"`` (Trust
            Region Reflective, :func:`piazzi.trf`).
            Default: ``"lm"``
        has_aux (bool, optional): whether ``fun`` also returns an auxiliary output (any tree
            of tensors), returned detached in ``result.aux`` and ``info.aux``.
            Default: ``False``
        curvature (str, optional): ``"irls"`` or ``"scipy"``, as in
            :func:`piazzi.residual_model`. Default: ``"irls"``
        manifold (Manifold, optional): keeps ``x`` on a manifold (see
            :class:`piazzi.Manifold`); cannot be combined with ``bounds``. Default: ``None``
        x_scale (float, Tensor or str, optional): the characteristic size of each variable, as in
            :func:`scipy.optimize.least_squares`: the solver works in ``y = x / x_scale``, that is, ``x`` changes by
            ``x_scale * y``. It balances what is measured in the variables' own coordinates: the identity damping
            of Levenberg-Marquardt and the trust region of the dog-leg (``damping="identity"``), ``max_step``, and
            the step of :func:`piazzi.finite_difference` (give it the same ``x_scale``). A float, or a tensor with one
            entry per variable (per tangent coordinate with a ``manifold``, for example 6 for
            :class:`piazzi.SE3`: three translations and three rotations in radians; for a :class:`piazzi.Product`,
            one entry per tangent coordinate of all the blocks, in order), positive and finite. ``fun`` and the
            result see ``x`` itself, but the stopping tests on the gradient and the step (``gtol``, ``step_tol``) and
            ``max_step`` are measured in the scaled coordinates. ``x_scale="jac"`` is SciPy's scaling by the
            Jacobian: the variables are scaled by the inverse column norms of ``J`` (``sqrt(diag(H))``), the
            largest seen at the points evaluated so far, which only grows as in SciPy's ``lm``, ``trf`` and
            ``dogbox`` (a column of zeros at ``x0`` counts as 1). It uses the ``J`` or ``H`` that each
            iteration has, so it adds no evaluation; the scale of a point is that of the coordinates its
            model is in, so a rejected trial does not change them. It is the same change of coordinates as
            ``x_scale=`` with those numbers, so ``max_step``, ``gtol`` and ``step_tol`` are measured in the
            scaled variables, and a run no longer depends on the units of the variables. It needs a method
            with the Jacobian or ``diag(H)`` (``"lm"``, ``"gn"``, ``"dogleg"``, a matrix-free model needs
            ``diag=``) and does not combine with ``damping="marquardt"``, which scales by the same
            ``diag(H)``. Not supported by ``method="trf"``, which scales its variables by itself (see
            ``damping``), or by ``method="dogleg"`` with ``region="box"`` or ``bounds``. Default: ``None``
        bounds (tuple, optional): ``(lb, ub)``, each a float or a tensor of the shape of ``x0``
            (``-inf`` / ``inf`` for none), for ``method="trf"`` or ``method="dogleg"`` (either ``region``);
            see :func:`piazzi.trf` and :func:`piazzi.dogleg`. Default: ``None``
        jac (Callable, optional): ``jac(x) -> J``, the Jacobian of ``fun`` at ``x`` of shape ``(m, n)``, in place of
            autodiff, as in :func:`scipy.optimize.least_squares` (with a ``manifold``, in tangent coordinates, see
            :func:`piazzi.residual_model`). ``fun`` is still called for the residuals. Default: ``None``
        jacobian_mode (str, optional): ``"forward"`` or ``"products"``, as in :func:`piazzi.residual_model`.
            Use ``"products"`` to avoid storing the Jacobian for a linear-loss problem with many residuals
            and few parameters. It requires ``jac=None`` and ``loss="linear"`` and cannot use a solver
            that needs the Jacobian or residuals, such as ``"qr"`` or ``"lsmr"``. Default: ``"forward"``
        **kwargs: other keyword arguments of the method's solver: :func:`piazzi.gauss_newton`,
            :func:`piazzi.dogleg` (``method="dogleg"``) or :func:`piazzi.trf` (``method="trf"``).
            ``max_iter``, ``step_tol``, ``ftol``, ``gtol``, ``xtol``, ``damping``, ``linear_solver``,
            ``callback`` and ``verbose`` are common to all three; ``max_step``, ``tau``, ``gn_ridge`` and
            the line-search settings belong to :func:`piazzi.gauss_newton`, ``initial_radius`` and
            ``dogleg_type`` to :func:`piazzi.dogleg`, and ``tr_solver`` to :func:`piazzi.trf`. A keyword
            the chosen method does not have raises a :class:`TypeError`.

    Note:
        From a far start, ``method="lm"`` can end in a valley and creep until ``max_iter``. Try ``tau=1e-14``, a
        much smaller initial damping than the default ``1e-3``, as described in :func:`piazzi.gauss_newton`.

    Returns:
        OptimizeResult: as for :func:`piazzi.gauss_newton`. ``result.fun`` is the cost, not
        the residuals.

    See Also:
        - :func:`piazzi.gauss_newton`: the method this runs (``method="lm"`` or ``"gn"``), which
          documents the other keyword arguments.
        - :func:`piazzi.dogleg`: the method that ``method="dogleg"`` runs.
        - :func:`piazzi.trf`: the method that ``method="trf"`` runs, with bounds.
        - :func:`piazzi.residual_model`: the system this builds from ``fun``.
        - :func:`piazzi.least_squares_system`: the same for a system that you assemble yourself.
        - :func:`piazzi.scipy.least_squares`: the same problem with SciPy's solvers.

    Example::

        >>> t = torch.linspace(0, 4, 40)
        >>> y = 2.5 * torch.exp(-1.3 * t)
        >>> y[::10] += 2.0  # outliers
        >>> def residuals(theta):
        ...     return theta[0] * torch.exp(-theta[1] * t) - y
        >>> res = piazzi.least_squares(residuals, torch.tensor([1.0, 0.5]), loss="cauchy", f_scale=0.1)
        >>> res.x
        tensor([2.5026, 1.3005])
    """
    _check_x_scale(x_scale, method, kwargs.get("region"), kwargs.get("damping"), bounds)
    if jacobian_mode == "products":
        chosen = kwargs.get("linear_solver")
        # "qr" and "lsmr" are named here rather than resolved: resolving "lsmr" imports an optional dependency
        needs_jacobian = chosen in ("qr", "lsmr")
        if not needs_jacobian and not isinstance(chosen, str):
            needs_jacobian = bool(
                {"J", "J_dense", "r"}.intersection(getattr(resolve_linear_solver(chosen), "requires", ()))
            )
        if needs_jacobian:
            raise ValueError("jacobian_mode='products' cannot use a linear solver that requires J or r")
    jac_scale = _is_jac(x_scale)
    # "jac" scales by the Jacobian that the system gives, so the system is built in the plain variables.
    scaled = (
        JacobianScaled(Euclidean() if manifold is None else manifold)
        if jac_scale
        else scaled_manifold(manifold, x_scale)
    )
    # Without jac, autodiff through the scaled manifold gives the Jacobian in the scaled variables directly.
    system = residual_model(
        fun,
        has_aux,
        loss=loss,
        f_scale=f_scale,
        curvature=curvature,
        manifold=scaled if jac is None and not jac_scale else manifold,
        jac=jac,
        jacobian_mode=jacobian_mode,
    )
    if jac_scale:
        assert isinstance(scaled, JacobianScaled)
        system = _jacobian_scale_system(system, scaled, has_aux)
    elif jac is not None and x_scale is not None:
        assert isinstance(scaled, Scaled)
        system = _scale_system(system, scaled, has_aux)

    def value_fun(x):
        return robust_cost(_residuals(fun(x), has_aux).reshape(-1), loss, f_scale)

    kwargs.setdefault("value_fun", value_fun)
    return _dispatch(system, x0, method=method, has_aux=has_aux, manifold=scaled, bounds=bounds, **kwargs)
