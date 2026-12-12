"""Residuals that each depend on a few small blocks of the parameters, assembled into sparse normal equations."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from typing import NamedTuple

import torch

from ._local_quadratic_model import LocalQuadraticModel
from ._losses import Loss, check_loss, robust_cost, robust_weights
from ._manifolds import Manifold
from ._tensors import quiet_jvp_warnings

__all__ = ["ResidualBlocks"]


class _Group(NamedTuple):
    manifold: Manifold
    n: int  # blocks in the group
    size: int  # ambient size of one block
    shape: tuple[int, ...]  # ambient shape of one block
    tangent: int  # tangent size of one block


class _BlockManifold(Manifold):
    """The groups of blocks as one manifold; each group's blocks move together, by its manifold's batched ``plus``."""

    def __init__(self, groups: list[_Group]):
        self.groups = groups
        self.ambient_shape = (sum(g.n * g.size for g in groups),)
        self._tangent = sum(g.n * g.tangent for g in groups)

    def tangent_size(self, x):
        return self._tangent

    def _apply(self, fn: Callable, x: torch.Tensor, *others: torch.Tensor, tangent: bool = False) -> torch.Tensor:
        # Each group's blocks as one batch, (n, *shape), through the manifold's batched operations.
        out, offset, t_offset = [], 0, 0
        for g in self.groups:
            xb = x.reshape(-1)[offset : offset + g.n * g.size].reshape(g.n, *g.shape)
            extra = []
            for o in others:
                if tangent:  # the tangent vector delta of plus
                    extra.append(o.reshape(-1)[t_offset : t_offset + g.n * g.tangent].reshape(g.n, g.tangent))
                else:  # the second point of minus
                    extra.append(o.reshape(-1)[offset : offset + g.n * g.size].reshape(g.n, *g.shape))
            out.append(fn(g.manifold)(xb, *extra).reshape(-1))
            offset += g.n * g.size
            t_offset += g.n * g.tangent
        return torch.cat(out)

    def plus(self, x, delta):
        return self._apply(lambda m: m.plus, x, delta, tangent=True).reshape(x.shape)

    def minus(self, y, x):
        # The tangent vectors at x that reach y, one per block: they come back in the tangent layout.
        return self._apply(lambda m: m.minus, y, x)

    def project(self, x):
        # Once per solve: each group's manifold projects its blocks as one batch (n, *shape).
        out, offset = [], 0
        for g in self.groups:
            xb = x.reshape(-1)[offset : offset + g.n * g.size].reshape(g.n, *g.shape)
            out.append(g.manifold.project(xb).reshape(-1))
            offset += g.n * g.size
        return torch.cat(out).reshape(x.shape)

    def entry_scale(self, x):
        return self._apply(lambda m: m.entry_scale, x).reshape(x.shape)


class ResidualBlocks:
    """Sparse normal equations from residuals that each depend on a few small blocks of the parameters.

    Many large problems have this shape: a bundle adjustment has thousands of observations, and each depends on
    one camera and one 3D point, a pose graph on two poses, a registration on one pose. The Jacobian of one
    residual with respect to the blocks that it sees is small; ``J^T J`` is sparse; and writing the batched
    Jacobian, the scatter of the blocks into ``g`` and ``H`` and the sparse indices by hand is most of the code.
    ``ResidualBlocks`` does it from the residual of one observation:

    - the Jacobian of each residual with respect to its blocks comes from forward-mode autodiff through the
      manifold of the block (:func:`torch.func.jacfwd` of ``plus`` at ``delta = 0``), batched over the observations
      by :func:`torch.vmap`;
    - ``g`` and ``H`` are accumulated block by block into a sparse COO ``H``, whose sparsity pattern is computed
      once for the indices and reused at every evaluation, so that an evaluation sorts nothing;
    - a robust loss is applied elementwise to the residuals, as in :func:`piazzi.residual_model`.

    The parameter vector ``x`` is the concatenation of the groups, each a run of ``count`` blocks of
    ``manifold.ambient_size`` entries; the tangent coordinates (of ``g`` and ``H``) follow the same order, with
    ``tangent_size`` per block. Put the variables to eliminate last to use :func:`piazzi.schur_solver`.

    Args:
        residual (Callable): ``residual(*blocks, *data) -> r``, the residuals of ONE observation as a tensor of any
            shape (flattened to ``(m,)``), written in PyTorch. ``blocks`` has one point per entry of ``index``, in
            the ambient shape of its manifold (or flat if the manifold has none), and ``data`` is one slice of
            each tensor of ``data``.
        groups (sequence of tuple): ``(manifold, count)`` for each group of parameter blocks: the
            :class:`piazzi.Manifold` of one block, with a fixed ``ambient_shape`` and a ``plus`` (and, if overridden,
            ``minus`` and ``entry_scale``) that take a batch of blocks (see :class:`piazzi.Manifold`; for example
            ``Product(SE3(), Euclidean(3))`` for a camera with its intrinsics, or :class:`piazzi.Subset` to keep
            some entries of a block fixed), and the number of blocks.
        index (sequence of Tensor): for each argument of ``residual``, an integer tensor of shape ``(n_obs,)`` with
            the block of the argument's group that each observation uses.
        data (sequence of Tensor, optional): per-observation data, each of shape ``(n_obs, ...)``, for example the
            measured pixels. Default: ``()``

    Keyword Args:
        arguments (sequence of int, optional): for each argument of ``residual``, the position in ``groups`` of the
            group that it comes from. Default: ``None``, which is ``0, 1, ...`` (one argument per group). Give the
            same position twice for a residual that couples two blocks of one group, such as a pose graph.
        loss (str or Callable, optional): a name from :data:`piazzi.LOSSES` or a callable ``rho(z)``, applied to
            every residual entry as in :func:`piazzi.residual_model`. Default: ``"linear"``
        f_scale (float, optional): soft margin between inlier and outlier residuals, in the units of ``r``.
            Default: ``1.0``
        curvature (str, optional): ``"irls"`` or ``"scipy"``, as in :func:`piazzi.residual_model` (``"irls"`` needs
            a loss with a non-negative derivative). Default: ``"irls"``

    Attributes:
        manifold (Manifold): the groups as one manifold, to pass as ``manifold=`` to the solver. Its ``plus``
            is batched over the blocks of each group.
        tangent_sizes (tuple of int): the number of tangent coordinates of each group.
        tangent_size (int): the number of tangent coordinates in all.
        observation_tangent_size (int): the number of tangent coordinates that the residuals of one observation
            depend on, the sum over the arguments of ``residual`` of the tangent size of their blocks (12 for a
            bundle adjustment: a camera of 9 and a point of 3). Forward-mode autodiff builds their Jacobian with
            this many derivative products, so an evaluation of ``system`` costs about ``1 + observation_tangent_size``
            evaluations of the residuals.

    See Also:
        - :func:`piazzi.least_squares_system`: solves ``blocks.system`` (give it ``blocks.manifold`` and
          ``value_fun=blocks.value``).
        - :func:`piazzi.schur_solver`: its natural linear solver for a bundle adjustment.
        - :func:`piazzi.residual_model`: the same for residuals that are not blocked, with a dense Jacobian.

    Example::

        >>> z = torch.tensor([[1.0, 2.0], [3.0, 5.0], [4.0, 4.0]])
        >>> offset = piazzi.Euclidean(2)
        >>> blocks = piazzi.ResidualBlocks(  # three points p_i and one shared offset o: r_i = p_i + o - z_i
        ...     lambda p, o, z: p + o - z,
        ...     groups=[(piazzi.Euclidean(2), 3), (offset, 1)],
        ...     index=[torch.arange(3), torch.zeros(3, dtype=torch.long)],
        ...     data=(z,),
        ... )
        >>> x = torch.zeros(8)  # 3 points of 2 entries, then the offset
        >>> model = blocks.system(x)
        >>> model.g.tolist()
        [-1.0, -2.0, -3.0, -5.0, -4.0, -4.0, -8.0, -11.0]
        >>> model.H.to_dense()[6:, 6:]
        tensor([[3., 0.],
                [0., 3.]])
        >>> res = piazzi.least_squares_system(
        ...     blocks.system, x, manifold=blocks.manifold, value_fun=blocks.value, linear_solver="dense"
        ... )
        >>> bool(res.fun < 1e-10)  # every residual can be zeroed (the problem is not unique: p and o trade a shift)
        True
    """

    def __init__(
        self,
        residual: Callable,
        groups: Sequence[tuple[Manifold, int]],
        index: Sequence[torch.Tensor],
        data: Sequence[torch.Tensor] = (),
        *,
        arguments: Sequence[int] | None = None,
        loss: Loss = "linear",
        f_scale: float = 1.0,
        curvature: str = "irls",
    ):
        check_loss(loss, f_scale, curvature=curvature)
        if not groups:
            raise ValueError("groups must not be empty")
        self._groups = []
        for manifold, count in groups:
            if manifold.ambient_shape is None:
                raise ValueError(f"{type(manifold).__name__} needs a fixed ambient_shape to be a block")
            if count < 1:
                raise ValueError(f"every group needs at least one block, got count={count!r}")
            shape = manifold.ambient_shape
            tangent = manifold.tangent_size(torch.zeros(shape))
            self._groups.append(_Group(manifold, count, math.prod(shape), shape, tangent))
        args = list(range(len(index))) if arguments is None else list(arguments)
        if len(args) != len(index):
            raise ValueError(f"arguments has {len(args)} entries, index has {len(index)}: one of each per argument")
        if arguments is None and len(index) != len(groups):
            raise ValueError("without `arguments`, give one index tensor per group")
        if any(not 0 <= a < len(self._groups) for a in args):
            raise ValueError(f"arguments must be positions in groups (0 to {len(self._groups) - 1}), got {args!r}")
        if not index:
            raise ValueError("index must have one tensor per argument of residual, got none")
        n_obs = index[0].shape[0]
        if n_obs < 1:
            raise ValueError("there must be at least one observation")
        for k, idx in enumerate(index):
            if idx.dim() != 1 or idx.shape[0] != n_obs:
                raise ValueError(f"index[{k}] must have shape ({n_obs},), got {tuple(idx.shape)}")
            if idx.is_floating_point():
                raise ValueError(f"index[{k}] must be an integer tensor")
            group = self._groups[args[k]]
            if int(idx.min()) < 0 or int(idx.max()) >= group.n:
                raise ValueError(f"index[{k}] has entries outside the {group.n} blocks of its group")
        for k, d in enumerate(data):
            if d.shape[:1] != (n_obs,):
                raise ValueError(f"data[{k}] must have {n_obs} rows (one per observation), got shape {tuple(d.shape)}")
        self._residual, self._arguments = residual, args
        self._index, self._data = tuple(index), tuple(data)
        self._loss, self._f_scale, self._curvature = loss, f_scale, curvature
        self._ambient = [sum(g.n * g.size for g in self._groups[:i]) for i in range(len(self._groups))]
        self._tangent = [sum(g.n * g.tangent for g in self._groups[:i]) for i in range(len(self._groups))]
        self.tangent_sizes = tuple(g.n * g.tangent for g in self._groups)
        self.tangent_size = sum(self.tangent_sizes)
        self.observation_tangent_size = sum(self._groups[a].tangent for a in args)
        self._ambient_size = sum(g.n * g.size for g in self._groups)
        self.manifold: Manifold = _BlockManifold(self._groups)
        self._cache: dict = {}  # per device: the indices and the sparsity pattern
        self._data_cache: dict = {}  # per device and dtype: the data

    # -- layout ---------------------------------------------------------------------------------------------------

    def _blocks(self, x: torch.Tensor) -> tuple[torch.Tensor, ...]:
        """The block of each argument for each observation, in the ambient shape: ``(n_obs, *shape)``."""
        if x.numel() != self._ambient_size:
            raise ValueError(f"x has {x.numel()} entries, the groups have {self._ambient_size}")
        flat = x.reshape(-1)
        per_group = [
            flat[off : off + g.n * g.size].reshape(g.n, *g.shape)
            for off, g in zip(self._ambient, self._groups, strict=True)
        ]
        indices = self._device_state(x.device)["index"]
        return tuple(per_group[a][idx] for a, idx in zip(self._arguments, indices, strict=True))

    def _device_state(self, device: torch.device) -> dict:
        """The indices on ``device`` and the sparsity pattern of H, computed once per device."""
        state = self._cache.get(device)
        if state is not None:
            return state
        index = [idx.to(device=device, dtype=torch.long) for idx in self._index]
        t_sizes = [self._groups[a].tangent for a in self._arguments]
        n = self.tangent_size
        rows, cols = [], []
        for a in range(len(index)):
            for b in range(a, len(index)):
                ra = self._tangent[self._arguments[a]] + index[a][:, None, None] * t_sizes[a]
                rb = self._tangent[self._arguments[b]] + index[b][:, None, None] * t_sizes[b]
                r = (ra + torch.arange(t_sizes[a], device=device)[None, :, None]).expand(-1, t_sizes[a], t_sizes[b])
                c = (rb + torch.arange(t_sizes[b], device=device)[None, None, :]).expand(-1, t_sizes[a], t_sizes[b])
                rows.append(r.reshape(-1))
                cols.append(c.reshape(-1))
                if a != b:  # the transposed block, at the transposed coordinates, with the same values
                    rows.append(c.reshape(-1))
                    cols.append(r.reshape(-1))
        key = torch.cat(rows) * n + torch.cat(cols)
        unique, destination = torch.unique(key, return_inverse=True)  # sorted: row-major, so already coalesced
        state = {
            "index": index,
            "destination": destination,
            "pattern": torch.stack([unique // n, unique % n]),
            "n_unique": unique.numel(),
        }
        self._cache[device] = state
        return state

    # -- evaluation -----------------------------------------------------------------------------------------------

    def _data_on(self, x: torch.Tensor) -> tuple[torch.Tensor, ...]:
        """The per-observation data on the device of ``x``, floating-point data in its dtype: converted once."""
        key = (x.device, x.dtype)
        if key not in self._data_cache:
            self._data_cache[key] = tuple(
                d.to(device=x.device, dtype=x.dtype) if d.is_floating_point() else d.to(x.device) for d in self._data
            )
        return self._data_cache[key]

    def _jacobians(self, x: torch.Tensor):
        """``(r, [J_k])``: the residuals ``(n_obs, m)`` and the Jacobian of each argument ``(n_obs, m, t_k)``."""
        blocks = self._blocks(x)
        manifolds = [self._groups[a].manifold for a in self._arguments]
        shapes = [self._groups[a].shape for a in self._arguments]
        residual = self._residual

        def moved(deltas, point_blocks, point_data):
            points = [
                m.plus(b, d).reshape(s) for m, b, d, s in zip(manifolds, point_blocks, deltas, shapes, strict=True)
            ]
            r = residual(*points, *point_data).reshape(-1)
            return r, r

        zeros = tuple(torch.zeros(self._groups[a].tangent, dtype=x.dtype, device=x.device) for a in self._arguments)
        data = self._data_on(x)
        with quiet_jvp_warnings():
            jac, r = torch.vmap(torch.func.jacfwd(moved, argnums=0, has_aux=True), in_dims=(None, 0, 0))(
                zeros, blocks, data
            )
        # pytorch/pytorch#207479: a residual that combines a 0-d float32 tensor with a Python scalar gets float64
        # tangents under jacfwd. Cast the Jacobians to the residuals' dtype; remove when #207479 is fixed in a PyTorch
        # release (see docs/contributing.md).
        return r, [j if j.dtype == r.dtype else j.to(r.dtype) for j in jac]

    def _residuals(self, x: torch.Tensor) -> torch.Tensor:
        blocks = self._blocks(x)
        residual = self._residual
        data = self._data_on(x)
        return torch.vmap(lambda b, d: residual(*b, *d).reshape(-1), in_dims=(0, 0))(blocks, data)

    def system(self, x: torch.Tensor) -> LocalQuadraticModel:
        """The loss, gradient and sparse ``H`` at ``x``, as a :class:`piazzi.LocalQuadraticModel`.

        ``loss``, ``g`` and the values of ``H`` are new at every call, so the solvers keep them without a copy; the
        sparse indices of ``H`` are the pattern cached for the indices, shared by every model, and must not be
        modified in place.

        Args:
            x (Tensor): the parameters, of shape ``(sum(count * ambient_size),)``, on any device and in any
                floating-point dtype.

        Returns:
            LocalQuadraticModel: ``loss``, ``g`` of shape ``(tangent_size,)`` and a sparse COO ``H`` of shape
            ``(tangent_size, tangent_size)``, in the tangent coordinates of :attr:`manifold`.
        """
        with torch.no_grad():
            state = self._device_state(x.device)
            r, jacobians = self._jacobians(x)
            if self._loss == "linear":
                loss, r_w = 0.5 * (r * r).sum(), r
            else:
                loss, flat, scale = robust_weights(r.reshape(-1), self._loss, self._f_scale, self._curvature)
                r_w = flat.reshape(r.shape)
                weights = scale.reshape(r.shape)[..., None]
                jacobians = [weights * j for j in jacobians]
            g = torch.zeros(self.tangent_size, dtype=x.dtype, device=x.device)
            values = []
            for a, (arg, J) in enumerate(zip(self._arguments, jacobians, strict=True)):
                group = self._groups[arg]
                view = g[self._tangent[arg] : self._tangent[arg] + group.n * group.tangent].view(group.n, group.tangent)
                view.index_add_(0, state["index"][a], (J.mT @ r_w[..., None])[..., 0])
            for a in range(len(jacobians)):
                for b in range(a, len(jacobians)):
                    block = (jacobians[a].mT @ jacobians[b]).reshape(-1)
                    values.append(block)
                    if a != b:
                        values.append(block)
            h_values = torch.zeros(state["n_unique"], dtype=x.dtype, device=x.device)
            h_values.index_add_(0, state["destination"], torch.cat(values))
            n = self.tangent_size
            H = torch.sparse_coo_tensor(state["pattern"], h_values, (n, n), check_invariants=False, is_coalesced=True)
            return LocalQuadraticModel(loss, g, H)

    def value(self, x: torch.Tensor) -> torch.Tensor:
        """The loss at ``x`` alone, without the Jacobian: for the trial points that a solver only compares.

        Args:
            x (Tensor): the parameters, as for :meth:`system`.

        Returns:
            Tensor: the loss, a scalar tensor, equal to ``system(x).loss``.
        """
        with torch.no_grad():
            r = self._residuals(x).reshape(-1)
            return 0.5 * (r * r).sum() if self._loss == "linear" else robust_cost(r, self._loss, self._f_scale)
