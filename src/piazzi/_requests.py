"""Evaluation requests: the solvers ask for evaluations, and a driver answers them.

A solver that supports batched runs (:func:`piazzi.gauss_newton` and :func:`piazzi.dogleg`) is written as a generator
that yields an :class:`Evaluation` whenever it needs the system or the loss at a point, and receives the user
function's raw output back. It turns that output into a model, counts it and records it itself (through its
:class:`~piazzi._evaluation.SystemEvaluator`), so that a driver only calls functions:

- :func:`run`, the single-problem driver, calls the user's own function at each request, as the solver used to do
  itself: the same calls in the same order, so that a single problem's results do not change.
- :func:`piazzi._batched.run_batched` drives one generator per problem and answers the pending requests of a round
  that have the same kind with one call of the user's batched function.

Helpers that evaluate (a line search) are generators too, and pass their requests up with ``yield from``. A loop
written once as a generator of plain steps (:func:`piazzi._line_search.backtrack_steps`) is run synchronously by
:func:`drive` and inside another generator by :func:`relay`.
"""

from __future__ import annotations

from collections.abc import Callable, Generator
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, TypeVar

import torch

if TYPE_CHECKING:
    from ._evaluation import SystemEvaluator

__all__ = ["SYSTEM", "VALUE", "Evaluation", "Requests", "drive", "relay", "run"]

SYSTEM = "system"  # the full system (loss, gradient and curvature, or the residuals and Jacobian): one n_system
VALUE = "value"  # the loss alone, from value_fun: one n_fun

R = TypeVar("R")
S = TypeVar("S")
A = TypeVar("A")


@dataclass(slots=True)
class Evaluation:
    """A solver's request for an evaluation.

    Attributes:
        kind (str): :data:`SYSTEM` or :data:`VALUE`.
        x (Tensor): the point, flat, of shape ``(n,)``: the solver's own tensor, which a driver must not change.
        evaluator (SystemEvaluator): the solver's evaluator, which calls the user's function in a single-problem run.
    """

    kind: str
    x: torch.Tensor
    evaluator: SystemEvaluator


Requests = Generator[Evaluation, Any, R]
"""A solver run as a generator: it yields evaluation requests and returns its result."""


def run(requests: Requests[R]) -> R:
    """Run a solver's requests on a single problem: answer each with the user's own function."""
    try:
        request = next(requests)
        while True:
            request = requests.send(request.evaluator.call(request))
    except StopIteration as stop:
        return stop.value


def drive(steps: Generator[S, A, R], answer: Callable[[S], A]) -> R:
    """Run a generator of plain steps synchronously: ``answer`` each step that it yields."""
    try:
        step = next(steps)
        while True:
            step = steps.send(answer(step))
    except StopIteration as stop:
        return stop.value


def relay(steps: Generator[S, A, R], answer: Callable[[S], Requests[A]]) -> Requests[R]:
    """Run a generator of plain steps inside a solver's requests: ``answer(step)`` is itself a generator of requests."""
    try:
        step = next(steps)
        while True:
            step = steps.send((yield from answer(step)))
    except StopIteration as stop:
        return stop.value
