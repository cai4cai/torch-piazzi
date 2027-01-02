"""Evaluation requests: the solvers ask for evaluations, and a driver answers them.

A solver that supports batched runs (:func:`piazzi.gauss_newton`, :func:`piazzi.dogleg`, :func:`piazzi.trf`,
:func:`piazzi.lbfgs`, :func:`piazzi.bfgs` and :func:`piazzi.hzcg`) is written as a generator that yields an
:class:`Evaluation` whenever it needs the system, the value and gradient, or the loss at a point, and receives the user
function's raw output back. It turns that output into a model (or a loss and gradient), counts it and records it itself
(through its :class:`~piazzi._evaluation.SystemEvaluator` or :class:`~piazzi._evaluation.ScalarEvaluator`), so that a
driver only calls functions:

- :func:`run`, the single-problem driver, calls the user's own function at each request, as the solver used to do
  itself: the same calls in the same order, so that a single problem's results do not change.
- :class:`piazzi._batch_driver.BatchDriver` drives one generator per problem and answers the pending requests of a round
  that have the same kind with one call of the user's batched function.

A solver is written once, as a generator function decorated with :func:`solver`, which makes the public function that
runs it on a single problem; :func:`requests_of` gives the generator back, for a batched run. Helpers that evaluate (a
line search) are generators too, and pass their requests up with ``yield from``. A loop
written once as a generator of plain steps (:func:`piazzi._line_search.backtrack_steps`) is run synchronously by
:func:`drive` and inside another generator by :func:`relay`.
"""

from __future__ import annotations

import functools
import inspect
from collections.abc import Callable, Generator
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, ParamSpec, TypeVar, cast

import torch

if TYPE_CHECKING:
    from ._evaluation import ScalarEvaluator, SystemEvaluator

__all__ = [
    "FUN_GRAD",
    "GRADIENT",
    "SYSTEM",
    "TRIAL",
    "VALUE",
    "Evaluation",
    "Requests",
    "drive",
    "relay",
    "requests_of",
    "run",
    "solver",
]

SYSTEM = "system"  # the full system (loss, gradient and curvature, or the residuals and Jacobian): one n_system
VALUE = "value"  # the loss alone, from value_fun: one n_fun
FUN_GRAD = "fun_grad"  # a scalar objective's value and gradient: one n_fun_grad
TRIAL = "trial"  # a scalar objective's value, with its autograd graph kept for a GRADIENT request that may follow
GRADIENT = "gradient"  # the gradient of the TRIAL just answered, by a backward through its graph: one n_fun_grad

R = TypeVar("R")
P = ParamSpec("P")
S = TypeVar("S")
A = TypeVar("A")


@dataclass(slots=True)
class Evaluation:
    """A solver's request for an evaluation.

    The kinds are :data:`SYSTEM` and :data:`VALUE` for the least-squares solvers, and :data:`FUN_GRAD`, :data:`VALUE`,
    :data:`TRIAL` and :data:`GRADIENT` for the scalar minimisers (:class:`~piazzi._evaluation.ScalarEvaluator`). A
    :data:`GRADIENT` request asks for the gradient of the :data:`TRIAL` that its solver has just been answered,
    ``pending`` being that reply's handle; a solver makes it as its next request or not at all, so that a driver can
    answer the gradients of a call's rows with one backward through that call's graph, and then free it.

    Attributes:
        kind (str): :data:`SYSTEM`, :data:`VALUE`, :data:`FUN_GRAD`, :data:`TRIAL` or :data:`GRADIENT`.
        x (Tensor): the point, flat, of shape ``(n,)``: the solver's own tensor, which a driver must not change.
        evaluator (SystemEvaluator or ScalarEvaluator): the solver's evaluator, which calls the user's function in a
            single-problem run.
        pending (Any): for :data:`GRADIENT`, the handle of the trial; else ``None``.
    """

    kind: str
    x: torch.Tensor
    evaluator: SystemEvaluator | ScalarEvaluator
    pending: Any = None


Requests = Generator[Evaluation, Any, R]
"""A solver run as a generator: it yields evaluation requests and returns its result."""


def run(requests: Requests[R]) -> R:
    """Run a solver's requests on a single problem: answer each with the user's own function.

    The user's function is called outside the handler of :class:`StopIteration`, which only ever reads the end of the
    generator: a function that raises it (a stray ``next()``) is an error that propagates, not a finished solve.
    """
    try:
        request = next(requests)
    except StopIteration as stop:
        return stop.value
    while True:
        answer = request.evaluator.call(request)
        try:
            request = requests.send(answer)
        except StopIteration as stop:
            return stop.value
        finally:
            del answer  # the user's raw output (a model) must not stay alive through the next evaluation


def drive(steps: Generator[S, A, R], answer: Callable[[S], A]) -> R:
    """Run a generator of plain steps synchronously: ``answer`` each step that it yields (outside the handler)."""
    try:
        step = next(steps)
    except StopIteration as stop:
        return stop.value
    while True:
        reply = answer(step)
        try:
            step = steps.send(reply)
        except StopIteration as stop:
            return stop.value
        finally:
            del reply  # held by the generator if it needs it, not here through the next answer


def relay(steps: Generator[S, A, R], answer: Callable[[S], Requests[A]]) -> Requests[R]:
    """Run a generator of plain steps inside a solver's requests: ``answer(step)`` is itself a generator of requests."""
    try:
        step = next(steps)
    except StopIteration as stop:
        return stop.value
    while True:
        reply = yield from answer(step)
        try:
            step = steps.send(reply)
        except StopIteration as stop:
            return stop.value
        finally:
            del reply  # held by the generator if it needs it, not here through the next answer


def solver(requests: Callable[P, Requests[R]]) -> Callable[P, R]:
    """The public solver of a generator function of requests: it takes the same arguments and runs it with :func:`run`.

    The generator function is written once, with the solver's signature, defaults and docstring; the solver keeps them
    (``functools.wraps``, and a signature whose return annotation is the result's), and :func:`requests_of` gives the
    generator function back, so that a batched run creates one generator per problem with the solver's arguments.
    """

    @functools.wraps(requests)
    def solve(*args: P.args, **kwargs: P.kwargs) -> R:
        return run(requests(*args, **kwargs))

    signature = inspect.signature(requests)
    annotation = signature.return_annotation
    result = annotation.removeprefix("Requests[").removesuffix("]") if isinstance(annotation, str) else annotation
    setattr(solve, "__signature__", signature.replace(return_annotation=result))  # noqa: B010
    return solve


def requests_of(solve: Callable[P, R]) -> Callable[P, Requests[R]]:
    """The generator function of requests behind a solver made by :func:`solver`."""
    requests = inspect.unwrap(solve)
    if requests is solve:
        raise TypeError(f"{getattr(solve, '__name__', solve)!r} is not a solver made by piazzi._requests.solver")
    return cast(Callable[P, Requests[R]], requests)  # functools.wraps keeps the generator function as __wrapped__
