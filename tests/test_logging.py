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
    iterations = [r for r in records if r.levelno == logging.DEBUG and not hasattr(r, "event")]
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
    # One record at each end of the batch. A problem that the phases hand to its generator (what they do not cover)
    # logs as a single run does, with its row.
    batched = [r for r in collect.records if r.name == "piazzi.batched" and not hasattr(r, "event")]
    assert collect.records[0] is batched[0] and len(batched) == 2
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


# --- decision points ---------------------------------------------------------------------------------------------


def rosenbrock(p):
    return torch.stack([10 * (p[1] - p[0] ** 2), 1 - p[0]])


def events(collect, name, event):
    return [r for r in collect.records if r.name == f"piazzi.{name}" and getattr(r, "event", None) == event]


@pytest.mark.parametrize("name", RUNS)
def test_every_evaluation_is_logged_once(name, collect):
    res = RUNS[name]()
    logged = events(collect, name, "evaluation")
    assert len(logged) == res.n_fun_grad + res.n_fun + res.n_system
    last = logged[-1]
    # The counts at the record: an accepted trial's gradient is counted just after its record.
    assert last.n_fun_grad <= res.n_fun_grad and last.n_fun <= res.n_fun and last.n_system <= res.n_system
    assert last.n_fun_grad + last.n_fun + last.n_system >= len(logged) - 1
    assert isinstance(last.fun, float)  # the value that the report already read, not a lazy tensor


def test_a_rejected_trust_region_step_is_logged_with_its_gain_ratio(collect):
    res = piazzi.least_squares(rosenbrock, torch.tensor([-1.2, 1.0], dtype=D), method="dogleg")
    rejected = events(collect, "dogleg", "step_rejected")
    assert rejected and res.converged
    assert all(r.rho <= 0.25 or r.rho != r.rho or r.pred >= 0 for r in rejected)
    assert {"iteration", "pred", "fun_trial", "fun_start"} <= set(rejected[0].__dict__)


def test_lbfgs_logs_skipped_pairs(collect):
    piazzi.minimize(lambda p: 0.5 * rosenbrock(p).square().sum(), torch.tensor([-1.2, 1.0], dtype=D), method="lbfgs")
    skipped = events(collect, "lbfgs", "pair_skipped")
    assert skipped
    assert all(r.noisy or r.sy <= 1e-8 for r in skipped)  # rounding noise, or no positive curvature


def test_lbfgs_logs_failed_searches(collect):
    def scaled(p):  # float32 and a small loss scale: the line search reaches the rounding of the loss
        return 1e-9 * 0.5 * rosenbrock(p).square().sum()

    piazzi.minimize(scaled, torch.tensor([-1.2, 1.0]), method="lbfgs")
    failed = events(collect, "lbfgs", "line_search_failed")
    assert failed and failed[0].failures == 1 and failed[0].from_memory in (True, False)


def test_gauss_newton_logs_its_fall_back_to_steepest_descent(collect):
    def system(x):  # a concave model: the Gauss-Newton step is not a descent direction
        return 0.5 * (x**2).sum(), x.clone(), -torch.eye(x.numel(), dtype=x.dtype)

    piazzi.gauss_newton(system, torch.tensor([1.0, 2.0], dtype=D), method="gn", max_iter=5)
    assert events(collect, "gn", "gradient_step")


# --- the vectorised phases ---------------------------------------------------------------------------------------


def test_phases_log_each_problem_that_ends_and_one_record_per_round(collect):
    batch = 40
    x0 = X0.expand(batch, -1) + torch.linspace(0, 0.5, batch, dtype=D)[:, None]
    res = piazzi.least_squares_batched(batched_residuals, x0, args=(y.expand(batch, -1),), method="lm", vectorised=True)
    ended = [r for r in collect.records if getattr(r, "event", None) == "problem_ended"]
    from_generators = {
        r.problem for r in collect.records if r.name == "piazzi.lm" and getattr(r, "converged", None) is not None
    }
    # Every problem has one end record: from the phases, or from its generator after a hand-off.
    assert sorted({r.problem for r in ended} | from_generators) == list(range(batch))
    by_problem = {r.problem: r for r in ended}
    for i, r in by_problem.items():
        assert r.converged == bool(res.converged[i]) and r.verdict == res.message[i] and r.n_iter == res.n_iter[i]
    rounds = [r for r in collect.records if getattr(r, "event", None) == "round"]
    assert rounds and [r.round for r in rounds] == list(range(1, len(rounds) + 1))
    assert sorted(i for r in rounds for i in r.ended) == sorted(by_problem)
    assert rounds[-1].active == 0 and rounds[0].active <= batch


def test_round_records_are_logged_for_generators_too(collect):
    x0 = torch.stack([X0, X0 + 0.5])
    piazzi.least_squares_batched(batched_residuals, x0, args=(y.expand(2, -1),), method="lm", vectorised=False)
    assert [r for r in collect.records if getattr(r, "event", None) == "round"]


def test_the_phases_read_no_more_from_tensors_with_logging_on(monkeypatch):
    batch = 40
    x0 = X0.expand(batch, -1) + torch.linspace(0, 0.5, batch, dtype=D)[:, None]

    def run():
        piazzi.least_squares_batched(batched_residuals, x0, args=(y.expand(batch, -1),), method="lm", vectorised=True)

    calls = []
    original = torch.Tensor.item
    monkeypatch.setattr(torch.Tensor, "item", lambda self: (calls.append(1), original(self))[1])
    logger = logging.getLogger("piazzi")
    logger.setLevel(logging.WARNING)
    run()
    disabled = len(calls)
    handler = Collect()
    logger.addHandler(handler)
    logger.setLevel(logging.DEBUG)
    logger.propagate = False
    try:
        calls.clear()
        run()
        assert handler.records and len(calls) == disabled
    finally:
        logger.propagate = True
        logger.removeHandler(handler)
        logger.setLevel(logging.NOTSET)


# --- verbose and the log -----------------------------------------------------------------------------------------


@pytest.mark.parametrize("name", ["lm", "dogleg", "lbfgs", "hzcg"])
def test_progress_handler_prints_the_table_of_verbose(name, capsys):
    import io

    RUNS[name](verbose=True)
    expected = capsys.readouterr().out
    out = io.StringIO()
    handler = piazzi.ProgressHandler(file=out)
    logger = logging.getLogger("piazzi")
    logger.addHandler(handler)
    logger.setLevel(logging.DEBUG)
    try:
        RUNS[name]()
    finally:
        logger.removeHandler(handler)
        logger.setLevel(logging.NOTSET)
    assert out.getvalue() == expected and expected


def test_progress_handler_prints_the_problem_of_a_batched_run():
    import io

    out = io.StringIO()
    handler = piazzi.ProgressHandler(file=out)
    logger = logging.getLogger("piazzi")
    logger.addHandler(handler)
    logger.setLevel(logging.DEBUG)
    try:
        x0 = torch.stack([X0, X0 + 0.5])
        piazzi.least_squares_batched(batched_residuals, x0, args=(y.expand(2, -1),), method="lm", vectorised=False)
    finally:
        logger.removeHandler(handler)
        logger.setLevel(logging.NOTSET)
    lines = out.getvalue().splitlines()
    assert lines[0].split()[0] == "problem" and {line.split()[0] for line in lines[1:]} == {"0", "1"}


def test_progress_handler_checks_every():
    with pytest.raises(ValueError, match="every"):
        piazzi.ProgressHandler(every=0)
