"""Tests of the structured logging of solver runs (#207)."""

import json
import logging

import pytest
import torch

import piazzi

D = torch.float64
t = torch.linspace(0, 1, 20, dtype=D)
y = 2 * torch.exp(-3 * t)
X0 = torch.tensor([1.0, 1.0], dtype=D)


def residuals(p):
    return p[0] * torch.exp(-p[1] * t) - y


def batched_residuals(p, y_):
    return p[:, :1] * torch.exp(-p[:, 1:] * t) - y_


def cost(p):
    return 0.5 * residuals(p).square().sum()


# name of the logger -> a run of that solver
RUNS = {
    "lm": lambda **kw: piazzi.least_squares(residuals, X0, method="lm", **kw),
    "gn": lambda **kw: piazzi.least_squares(residuals, X0, method="gn", **kw),
    "dogleg": lambda **kw: piazzi.least_squares(residuals, X0, method="dogleg", **kw),
    "trf": lambda **kw: piazzi.least_squares(residuals, X0, method="trf", **kw),
    "lbfgs": lambda **kw: piazzi.minimize(cost, X0, method="lbfgs", **kw),
    "bfgs": lambda **kw: piazzi.minimize(cost, X0, method="bfgs", **kw),
    "hzcg": lambda **kw: piazzi.minimize(cost, X0, method="hzcg", **kw),
}


class Collect(logging.Handler):
    """Keeps the records without formatting them, as a handler that only counts or forwards them would."""

    def __init__(self):
        super().__init__(logging.DEBUG)
        self.records: list[logging.LogRecord] = []

    def emit(self, record):
        self.records.append(record)


@pytest.fixture
def collect():
    logger = logging.getLogger("piazzi")
    handler, level = Collect(), logger.level
    logger.addHandler(handler)
    logger.setLevel(logging.DEBUG)
    yield handler
    logger.removeHandler(handler)
    logger.setLevel(level)


def test_silent_by_default():
    logger = logging.getLogger("piazzi")
    assert any(isinstance(h, logging.NullHandler) for h in logger.handlers)
    assert not logging.getLogger("piazzi.lm").isEnabledFor(logging.INFO)  # the root's WARNING applies


@pytest.mark.parametrize("name", RUNS)
def test_every_solver_logs_its_start_iterations_and_end(name, collect):
    infos = []
    res = RUNS[name](callback=infos.append)
    records = [r for r in collect.records if r.name == f"piazzi.{name}"]
    levels = [r.levelno for r in records]
    assert levels[0] == logging.INFO and levels[-1] == logging.INFO
    assert levels.count(logging.INFO) == 2
    iterations = [r for r in records if r.levelno == logging.DEBUG]
    assert [r.iteration for r in iterations] == [i.iteration for i in infos]
    assert [r.accepted for r in iterations] == [i.accepted for i in infos]
    end = records[-1]
    assert end.converged is res.converged and end.verdict == res.message
    assert (end.n_fun_grad, end.n_fun, end.n_system) == (res.n_fun_grad, res.n_fun, res.n_system)
    assert float(end.fun) == res.fun.item()
    assert float(iterations[-1].fun) == infos[-1].fun.item()
    assert iterations[-1].info.iteration == infos[-1].iteration  # the IterationInfo is the DEBUG payload


def test_records_are_json_serialisable_by_a_formatter(collect):
    RUNS["lm"]()
    for r in collect.records:
        row = {k: float(v) if isinstance(v, piazzi._logging.LazyScalar) else v for k, v in r.__dict__.items()}
        json.dumps({k: row[k] for k in ("solver", "levelname") if k in row})
        assert r.getMessage()  # the lazily read loss formats


def test_logging_does_not_change_the_run(collect):
    quiet = logging.getLogger("piazzi")
    quiet.setLevel(logging.WARNING)
    off = RUNS["lm"]()
    quiet.setLevel(logging.DEBUG)
    on = RUNS["lm"]()
    assert torch.equal(on.x, off.x) and on.n_iter == off.n_iter
    assert (on.n_fun_grad, on.n_fun, on.n_system) == (off.n_fun_grad, off.n_fun, off.n_system)


@pytest.mark.parametrize("name", RUNS)
def test_a_disabled_logger_reads_nothing_from_tensors(name, monkeypatch):
    calls = []
    original = torch.Tensor.item

    def counting(self):
        calls.append(1)
        return original(self)

    logging.getLogger("piazzi").setLevel(logging.WARNING)
    monkeypatch.setattr(torch.Tensor, "item", counting)
    RUNS[name]()
    disabled = len(calls)
    assert disabled > 0  # the solver reads its own scalars

    # Enabled and collected without formatting: the same reads (the records hold the loss lazily).
    logger = logging.getLogger("piazzi")
    handler = Collect()
    logger.addHandler(handler)
    logger.setLevel(logging.DEBUG)
    logger.propagate = False  # pytest's own handler on the root logger formats every record, which reads the loss
    try:
        calls.clear()
        RUNS[name]()
        assert len(calls) == disabled
        assert handler.records
        # A handler that formats the records does read the loss.
        calls.clear()
        for r in handler.records:
            r.getMessage()
        assert calls
    finally:
        logger.propagate = True
        logger.removeHandler(handler)
        logger.setLevel(logging.NOTSET)


def test_non_finite_trial_is_a_warning(collect):
    def r(p):  # the step to 3 leaves the domain, where the residual is not finite
        return torch.where(p > 1.5, torch.full_like(p, float("nan")), p - 3.0)

    piazzi.least_squares(r, torch.tensor([0.0], dtype=D), method="dogleg")
    warnings = [x for x in collect.records if x.levelno == logging.WARNING]
    assert warnings
    assert warnings[0].name == "piazzi.dogleg" and "non-finite" in warnings[0].getMessage()
    assert isinstance(warnings[0].iteration, int)


def test_batched_generator_runs_carry_their_problem(collect):
    x0 = torch.stack([X0, X0 + 0.5, X0 - 0.5])
    piazzi.least_squares_batched(batched_residuals, x0, args=(y.expand(3, -1),), method="lm", vectorised=False)
    ends = [
        r for r in collect.records if r.name == "piazzi.lm" and r.levelno == logging.INFO and hasattr(r, "converged")
    ]
    assert sorted(r.problem for r in ends) == [0, 1, 2]
    summary = [r for r in collect.records if r.name == "piazzi.batched"]
    assert summary[0].vectorised is False and summary[0].batch_size == 3
    assert float(summary[-1].n_converged) == 3
    assert not any(hasattr(r, "problem") for r in collect.records if r.name == "piazzi.batched")


def test_batched_phases_log_one_record_per_batch(collect):
    batch = 40
    x0 = X0.expand(batch, -1) + torch.linspace(0, 0.5, batch, dtype=D)[:, None]
    piazzi.least_squares_batched(batched_residuals, x0, args=(y.expand(batch, -1),), method="lm", vectorised=True)
    # One record at each end of the batch; the phases do not log per problem. A problem they hand to its generator
    # (what they do not cover) logs as a single run does, with its row.
    batched = [r for r in collect.records if r.name == "piazzi.batched"]
    assert collect.records[0] is batched[0] and collect.records[-1] is batched[-1] and len(batched) == 2
    assert batched[0].vectorised is True
    assert float(batched[1].n_converged) == batch
    assert all(hasattr(r, "problem") for r in collect.records if r.name == "piazzi.lm")


def test_the_fallback_to_generators_gives_its_reason(collect):
    x0 = X0.expand(40, -1).clone()
    piazzi.least_squares_batched(
        batched_residuals,
        x0,
        args=(y.expand(40, -1),),
        callback=lambda info: None,
        method="lm",
    )
    first = collect.records[0]
    assert first.vectorised is False and first.reason == "a callback or verbose"
