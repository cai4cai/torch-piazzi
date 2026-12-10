"""Value-only evaluation of a population of points, for the backends that ask for several at once.

A population method (CMA-ES in :mod:`piazzi.cma`) evaluates many independent points per iteration. The user may give
``fun_batch(X)``, which evaluates them in one call (rendering a batch of images, say), or only ``fun``, which is then
called once per point. Either way every point counts as one value-only evaluation (``n_fun``), so that the counts stay
comparable with the other solvers: ``n_fun`` counts evaluations, not calls.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import torch

from ._tensors import detach_tree, split_aux

__all__ = ["evaluate_population"]


def evaluate_population(
    fun: Callable, fun_batch: Callable | None, points: torch.Tensor, has_aux: bool
) -> tuple[torch.Tensor, Callable[[int], Any]]:
    """The values of ``fun`` at each of ``points``, and a function that gives the ``aux`` of one of them.

    Evaluated under :func:`torch.no_grad`. With ``fun_batch``, ``fun_batch(points)`` returns the values of shape
    ``(k,)``, or ``(values, aux)`` with ``has_aux=True``, where every tensor leaf of ``aux`` has a leading dimension of
    size ``k``; without it, ``fun`` is called with each point in turn and must return a scalar (or ``(value, aux)``).
    Each point is a copy, so that the user's function cannot change the caller's tensors.

    Args:
        fun (Callable): the objective of one point.
        fun_batch (Callable or None): the objective of a batch of points, used instead of ``fun`` when given.
        points (Tensor): the points, of shape ``(k, *shape)``.
        has_aux (bool): whether the functions return ``(value, aux)``.

    Returns:
        tuple: the values, a detached tensor of shape ``(k,)``, and
        ``aux_at(i)``, which returns a detached copy of the ``aux`` of point ``i`` (``None`` without ``has_aux``).
    """
    k = points.shape[0]
    with torch.no_grad():
        if fun_batch is not None:
            values, aux = split_aux(fun_batch(points.clone()), has_aux)
            if not isinstance(values, torch.Tensor) or values.shape != (k,):
                shape = tuple(values.shape) if isinstance(values, torch.Tensor) else type(values).__name__
                raise ValueError(f"fun_batch must return values of shape ({k},) for {k} points, not {shape}")
            values = values.detach()

            def aux_at(i: int) -> Any:
                return _slice_tree(aux, i, k)

            return values, aux_at
        values_list, aux_list = [], []
        for point in points:
            value, aux = split_aux(fun(point.clone()), has_aux)
            if not isinstance(value, torch.Tensor) or value.numel() != 1:
                shape = tuple(value.shape) if isinstance(value, torch.Tensor) else type(value).__name__
                raise ValueError(f"fun must return a scalar, not {shape}")
            values_list.append(value.detach().reshape(()))
            aux_list.append(aux)
    return torch.stack(values_list), lambda i: detach_tree(aux_list[i], clone=True)


def _slice_tree(aux: Any, i: int, k: int) -> Any:
    """Entry ``i`` of every tensor leaf of a nested dict, list or tuple, detached and copied."""
    if isinstance(aux, torch.Tensor):
        if aux.dim() == 0 or aux.shape[0] != k:
            raise ValueError(
                f"with fun_batch, every tensor in aux must have a leading dimension of size {k}, the number of "
                f"points; got shape {tuple(aux.shape)}"
            )
        return aux[i].detach().clone()
    if isinstance(aux, dict):
        return {key: _slice_tree(v, i, k) for key, v in aux.items()}
    if isinstance(aux, (list, tuple)):
        items = (_slice_tree(v, i, k) for v in aux)
        return type(aux)(*items) if isinstance(aux, tuple) and hasattr(aux, "_fields") else type(aux)(items)
    return aux
