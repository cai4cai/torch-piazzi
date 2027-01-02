"""Tests of the structured logging of solver runs (#207)."""

import concurrent.futures
import contextlib
import importlib
import importlib.util
import io
import json
import logging
import math
import threading
import typing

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


@contextlib.contextmanager
def capturing(handler=None, level=logging.DEBUG):
    """Log to ``handler`` (a :class:`Collect` by default) at ``level``, and to nobody else.

    Not propagating keeps pytest's own handler off the records: it formats each of them, which reads the loss.
    """
    logger = logging.getLogger("piazzi")
    handler = Collect() if handler is None else handler
    saved = logger.level, logger.propagate
    logger.addHandler(handler)
    logger.setLevel(level)
    logger.propagate = False
    try:
        yield handler
    finally:
        logger.removeHandler(handler)
        logger.setLevel(saved[0])
        logger.propagate = saved[1]


@pytest.fixture(autouse=True)
def fresh_warnings():
    """Each test sees the first run of a wrapper in the process: the limits are said once."""
    from piazzi import _logging

    _logging._warned.clear()


@pytest.fixture
def collect():
    with capturing() as handler:
        yield handler


@pytest.fixture
def item_calls(monkeypatch):
    """The list that grows by one at each ``Tensor.item`` call."""
    calls = []
    original = torch.Tensor.item

    def counting(self):
        calls.append(1)
        return original(self)

    monkeypatch.setattr(torch.Tensor, "item", counting)
    return calls


def phases_run(batch=40):
    """A batched Levenberg-Marquardt run that the vectorised phases cover."""
    x0 = X0.expand(batch, -1) + torch.linspace(0, 0.5, batch, dtype=D)[:, None]
    args = (y.expand(batch, -1),)
    return piazzi.least_squares_batched(batched_residuals, x0, args=args, method="lm", vectorised=True)


def test_silent_by_default():
    logger = logging.getLogger("piazzi")
    assert any(isinstance(h, logging.NullHandler) for h in logger.handlers)
    root = logging.getLogger()
    saved = root.level, logger.level
    root.setLevel(logging.WARNING)
    logger.setLevel(logging.NOTSET)
    try:
        assert not logging.getLogger("piazzi.lm").isEnabledFor(logging.INFO)
    finally:
        root.setLevel(saved[0])
        logger.setLevel(saved[1])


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
    assert not any(isinstance(v, torch.Tensor) for r in records for v in r.__dict__.values())  # nothing retained


def test_records_are_json_serialisable_by_a_formatter(collect):
    RUNS["lm"]()
    for r in collect.records:
        row = {k: float(v) if isinstance(v, piazzi._logging.LazyScalar) else v for k, v in r.__dict__.items()}
        json.dumps({k: row[k] for k in ("solver", "levelname") if k in row})
        assert r.getMessage()  # the lazily read loss formats


def test_logging_does_not_change_the_run():
    with capturing(level=logging.WARNING):
        off = RUNS["lm"]()
    with capturing():
        on = RUNS["lm"]()
    assert torch.equal(on.x, off.x) and on.n_iter == off.n_iter
    assert (on.n_fun_grad, on.n_fun, on.n_system) == (off.n_fun_grad, off.n_fun, off.n_system)


@pytest.mark.parametrize("name", RUNS)
def test_a_disabled_logger_reads_nothing_from_tensors(name, item_calls):
    with capturing(level=logging.WARNING):
        RUNS[name]()
    disabled = len(item_calls)
    assert disabled > 0  # the solver reads its own scalars

    # Enabled and collected without formatting: the same reads (the records hold the loss lazily).
    with capturing() as handler:
        item_calls.clear()
        RUNS[name]()
        assert handler.records and len(item_calls) == disabled
    # A handler that formats the records does read the loss.
    item_calls.clear()
    for r in handler.records:
        r.getMessage()
    assert item_calls


def test_non_finite_trial_is_a_warning(collect):
    def r(p):  # the step to 3 leaves the domain, where the residual is not finite
        return torch.where(p > 1.5, torch.full_like(p, float("nan")), p - 3.0)

    piazzi.least_squares(r, torch.tensor([0.0], dtype=D), method="dogleg")
    warnings = [x for x in collect.records if x.levelno == logging.WARNING]
    assert warnings
    assert warnings[0].name == "piazzi.dogleg" and "non-finite" in warnings[0].getMessage()
    assert warnings[0].event == "non_finite_trial" and isinstance(warnings[0].iteration, int)


@pytest.mark.parametrize("bounds", [None, (-5.0, 5.0)], ids=["free", "bounded"])
@pytest.mark.parametrize("method", ["lm", "dogleg"])
def test_a_non_finite_system_after_a_value_only_trial_is_a_warning(collect, method, bounds):
    """One warning for each trial that value_fun accepted and the system, without a value there, rejects."""
    lost = []

    def system(x):
        inside = bool(x.abs() < 0.9)
        lost.append(inside)
        return torch.tensor(math.nan, dtype=D) if inside else 0.25 * (x**4).sum(), x**3, torch.diag(3 * x**2)

    options = {"tau": 1e-3} if method == "lm" else {"first_trial": "value"}
    x0 = torch.tensor([-1.0], dtype=D)
    res = piazzi.least_squares_system(
        system, x0, method=method, value_fun=lambda x: 0.25 * (x**4).sum(), bounds=bounds, max_iter=20, **options
    )
    warnings = [r for r in collect.records if r.levelno == logging.WARNING]
    assert torch.isfinite(res.fun) and sum(lost) > 0
    assert [r.event for r in warnings] == ["non_finite_trial"] * sum(lost)
    assert all(r.name == f"piazzi.{method}" and math.isnan(r.fun) for r in warnings)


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
    assert summary[-1].getMessage() == "lm: 3 of 3 problems converged"  # a count, not 3.000000e+00
    assert not any(hasattr(r, "problem") for r in collect.records if r.name == "piazzi.batched")


def test_batched_phases_log_one_record_at_each_end_of_the_batch(collect):
    phases_run()
    # One record at each end of the batch. A problem that the phases hand to its generator (what they do not cover)
    # logs as a single run does, with its row, and its run resumes, not starts.
    batched = [r for r in collect.records if r.name == "piazzi.batched" and not hasattr(r, "event")]
    assert collect.records[0] is batched[0] and len(batched) == 2
    assert batched[0].vectorised is True
    assert float(batched[1].n_converged) == 40
    solver_records = [r for r in collect.records if r.name == "piazzi.lm"]
    assert all(hasattr(r, "problem") for r in solver_records)
    assert not events(collect, "lm", "start")
    assert all(r.event in ("resumed", "end", "evaluation") or not hasattr(r, "event") for r in solver_records)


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


# --- the run's number --------------------------------------------------------------------------------------------


@pytest.mark.parametrize("name", RUNS)
def test_every_record_of_a_run_carries_its_number(name, collect):
    RUNS[name]()
    first = {r.run for r in collect.records}
    collect.records.clear()
    RUNS[name]()
    second = {r.run for r in collect.records}
    assert len(first) == len(second) == 1 and max(second) > max(first)


@pytest.mark.parametrize("vectorised", [False, True])
@pytest.mark.parametrize("entry", ["least_squares", "minimize"])
def test_a_batched_run_has_one_number(entry, vectorised, collect):
    x0 = X0.expand(40, -1) + torch.linspace(0, 0.5, 40, dtype=D)[:, None]
    args = (y.expand(40, -1),)
    if entry == "least_squares":
        piazzi.least_squares_batched(batched_residuals, x0, args=args, method="lm", vectorised=vectorised)
    else:
        fun = lambda p, y_: 0.5 * batched_residuals(p, y_).square().sum(-1)  # noqa: E731
        piazzi.minimize_batched(fun, x0, args=args, vectorised=vectorised)
    assert {"round", None} <= {getattr(r, "event", None) for r in collect.records}
    assert len({r.run for r in collect.records}) == 1  # the batch's records and its problems'


def test_concurrent_runs_are_told_apart(collect):
    barrier = threading.Barrier(2, timeout=30)

    def run(_):
        def callback(info):
            if info.iteration == 0:
                barrier.wait()  # both runs are under way

        return RUNS["lbfgs"](callback=callback)

    with concurrent.futures.ThreadPoolExecutor(2) as pool:
        results = list(pool.map(run, range(2)))
    runs = {r.run for r in collect.records}
    assert len(runs) == 2
    for number in runs:
        mine = [r.iteration for r in collect.records if r.run == number and not hasattr(r, "event")]
        assert mine == list(range(results[0].n_iter))


def test_a_run_inside_a_batched_callback_is_not_of_the_batch(collect):
    def callback(info):
        if info.iteration == 0 and info.problem == 1:
            RUNS["lbfgs"]()

    x0 = torch.stack([X0, X0 + 0.5])
    piazzi.least_squares_batched(batched_residuals, x0, args=(y.expand(2, -1),), method="lm", callback=callback)
    inner = [r for r in collect.records if r.name == "piazzi.lbfgs"]
    batch = {r.run for r in collect.records if r.name != "piazzi.lbfgs"}
    assert inner and not any(hasattr(r, "problem") for r in inner)
    assert len(batch) == 1 and len({r.run for r in inner} | batch) == 2


def test_a_run_inside_a_batched_linear_solver_is_not_of_the_batch(collect):
    from piazzi._linear_solvers import resolve_linear_solver

    dense = resolve_linear_solver("dense")

    def linear_solver(*args, **kwargs):
        RUNS["lbfgs"]()
        return dense(*args, **kwargs)

    x0 = torch.stack([X0, X0 + 0.5])
    piazzi.least_squares_batched(
        batched_residuals, x0, args=(y.expand(2, -1),), method="gn", linear_solver=linear_solver
    )
    inner = [r for r in collect.records if r.name == "piazzi.lbfgs"]
    batch = [r for r in collect.records if r.name != "piazzi.lbfgs"]
    assert inner and not any(hasattr(r, "problem") for r in inner)
    assert len({r.run for r in batch}) == 1 and not {r.run for r in batch} & {r.run for r in inner}
    assert {r.problem for r in batch if r.name == "piazzi.gn"} == {0, 1}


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
    res = phases_run(batch)
    ended = [r for r in collect.records if getattr(r, "event", None) == "problem_ended"]
    from_generators = {r.problem for r in events(collect, "lm", "end")}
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


def test_the_phases_read_no_more_from_tensors_with_logging_on(item_calls):
    with capturing(level=logging.WARNING):
        phases_run()
    disabled = len(item_calls)
    with capturing() as handler:
        item_calls.clear()
        phases_run()
        assert handler.records and len(item_calls) == disabled


# --- verbose and the log -----------------------------------------------------------------------------------------


@pytest.mark.parametrize("name", ["lm", "dogleg", "lbfgs", "hzcg"])
def test_progress_handler_prints_the_table_of_verbose(name, capsys):
    RUNS[name](verbose=True)
    expected = capsys.readouterr().out
    out = io.StringIO()
    with capturing(piazzi.ProgressHandler(file=out)):
        RUNS[name]()
    assert out.getvalue() == expected and expected


def test_progress_handler_prints_the_problem_of_a_batched_run():
    out = io.StringIO()
    with capturing(piazzi.ProgressHandler(file=out)):
        x0 = torch.stack([X0, X0 + 0.5])
        piazzi.least_squares_batched(batched_residuals, x0, args=(y.expand(2, -1),), method="lm", vectorised=False)
    lines = out.getvalue().splitlines()
    assert lines[0].split()[0] == "problem" and {line.split()[0] for line in lines[1:]} == {"0", "1"}


def test_records_hold_no_tensors_and_the_callback_does_not_share_with_the_log(collect):
    seen = []

    def callback(info):
        seen.append(float(info.fun))
        info.fun.zero_()  # a callback that writes into its copy
        info.x.zero_()

    RUNS["lm"](callback=callback)
    logged = [float(r.fun) for r in collect.records if r.name == "piazzi.lm" and not hasattr(r, "event")]
    assert (logged == seen and logged[-1] > 0) or logged[-1] == seen[-1]
    assert not any(isinstance(v, torch.Tensor) for r in collect.records for v in r.__dict__.values())


@pytest.mark.parametrize("module", ["nlopt", "cma"])
def test_wrappers_print_the_shared_table_for_verbose(module, capsys):
    backend(module).minimize(cost, X0, verbose=True)
    lines = capsys.readouterr().out.splitlines()
    assert lines[0].split() == ["iter", "fun", "rel_decrease", "step", "n_fun_grad", "n_fun", "n_system"]


@contextlib.contextmanager
def silenced():
    """An application that silenced every record of its process."""
    logging.disable(logging.CRITICAL)
    try:
        yield
    finally:
        logging.disable(logging.NOTSET)


@pytest.mark.parametrize("name", ["lm", "lbfgs"])
def test_verbose_prints_whatever_the_loggers_and_changes_none(name, capsys):
    loggers = [logging.getLogger(n) for n in ("piazzi", f"piazzi.{name}")]
    before = [(logger.level, list(logger.handlers)) for logger in loggers]
    known = set(logging.Logger.manager.loggerDict)
    with capturing(level=logging.INFO) as handler:
        RUNS[name](verbose=True)
    expected = capsys.readouterr().out
    assert len(expected.splitlines()) > 2
    assert [r.event for r in handler.records] == ["start", "end"]  # the application gets its INFO records only
    with silenced():
        RUNS[name](verbose=True)
    assert capsys.readouterr().out == expected
    assert [(logger.level, list(logger.handlers)) for logger in loggers] == before
    assert set(logging.Logger.manager.loggerDict) == known


def test_verbose_and_the_log_get_the_same_iterations(collect, capsys):
    RUNS["lm"](verbose=True)
    printed = [int(line.split()[0]) for line in capsys.readouterr().out.splitlines()[1:]]
    assert printed == [r.iteration for r in collect.records if not hasattr(r, "event")]


def test_verbose_prints_only_its_own_run(capsys):
    """A solver called in the objective (or the callback) of a verbose run is not printed."""

    def outer(p):
        RUNS["lbfgs"]()
        return cost(p)

    res = piazzi.minimize(outer, X0, verbose=True, callback=lambda info: RUNS["gn"]() and None)
    assert len(capsys.readouterr().out.splitlines()) == res.n_iter + 1


def test_verbose_reads_the_losses_of_the_printed_rows_only(item_calls):
    RUNS["lbfgs"]()
    plain = len(item_calls)
    item_calls.clear()
    RUNS["lbfgs"](verbose=1000)  # iteration 0 only: the loss after it and at its start
    assert len(item_calls) == plain + 2


def test_progress_handler_prints_a_header_per_batched_run():
    out = io.StringIO()
    x0, args = torch.stack([X0, X0 + 0.5]), (y.expand(2, -1),)
    with capturing(piazzi.ProgressHandler(file=out)):
        for _ in range(2):
            piazzi.least_squares_batched(batched_residuals, x0, args=args, method="lm", vectorised=False)
        phases_run()
    assert 2 <= sum("problem" in line for line in out.getvalue().splitlines()) <= 3  # phases: only hand-offs print


def test_progress_handler_prints_the_header_of_a_run_that_another_overtakes():
    """The outer run starts first, but the solver in its objective prints first."""
    inner = []

    def outer(p):
        inner.append(RUNS["bfgs"]())
        return cost(p)

    out = io.StringIO()
    with capturing(piazzi.ProgressHandler(file=out)):
        piazzi.minimize(outer, X0)
    lines = out.getvalue().splitlines()
    first_rows = [i for i, line in enumerate(lines) if line.split()[0] == "0"]
    assert len(first_rows) == len(inner) + 1 and all(lines[i - 1].split()[0] == "iter" for i in first_rows)


def test_progress_handler_ignores_the_records_of_other_libraries():
    out = io.StringIO()
    logger = logging.Logger("other")
    logger.addHandler(piazzi.ProgressHandler(file=out))
    logger.debug("step", extra={"iteration": 3})
    assert out.getvalue() == ""


def test_verbose_in_both_places_is_refused_clearly():
    with pytest.raises(TypeError, match="not both"):
        piazzi.minimize(cost, X0, verbose=True, options={"verbose": True})


def test_the_annotations_of_print_progress_resolve():
    assert typing.get_type_hints(piazzi.print_progress)["every"] is int


def test_progress_handler_checks_every():
    with pytest.raises(ValueError, match="every"):
        piazzi.ProgressHandler(every=0)


# --- the wrappers of third-party solvers -------------------------------------------------------------------------


def backend(name):
    """``piazzi.<name>``, or a skip when its third-party package is missing (the import of ``piazzi.<name>`` raises
    ImportError, which ``importorskip`` does not skip on). The package is looked up, not imported: PyPose needs
    piazzi's stand-in for ``torch.jit.script``, which PyTorch 2.16 removed, so ``piazzi.pypose`` must import it."""
    if importlib.util.find_spec(name) is None:
        pytest.skip(f"{name} is not installed")
    return importlib.import_module(f"piazzi.{name}")


# logger -> a run of a wrapper, which takes a callback
WRAPPERS = {
    "scipy": lambda **kw: backend("scipy").minimize(cost, X0, method="BFGS", **kw),
    "scipy-ls": lambda **kw: backend("scipy").least_squares(residuals, X0, **kw),
    "nlopt": lambda **kw: backend("nlopt").minimize(cost, X0, **kw),
    "cma": lambda **kw: backend("cma").minimize(cost, X0, **kw),
    "torchmin": lambda **kw: backend("torchmin").minimize(cost, X0, **kw),
    "pypose": lambda **kw: backend("pypose").least_squares(residuals, X0, **kw),
    "torch_optim": lambda **kw: piazzi.minimize(cost, X0, method=torch.optim.LBFGS, **kw),
}


def needs_iterations(name):
    """Skip a test of the iterations of ``piazzi.scipy.least_squares``, which SciPy before 1.16 cannot report."""
    if name == "scipy-ls":
        import inspect

        optimize = pytest.importorskip("scipy.optimize")
        if "callback" not in inspect.signature(optimize.least_squares).parameters:
            pytest.skip("SciPy reports no iterations of least_squares before 1.16")


def logger_of(name):
    return "scipy" if name == "scipy-ls" else name


@pytest.mark.parametrize("name", WRAPPERS)
def test_a_wrapper_logs_its_start_its_iterations_and_its_end(name, collect):
    needs_iterations(name)
    infos = []
    res = WRAPPERS[name](callback=infos.append)
    records = [r for r in collect.records if r.name == f"piazzi.{logger_of(name)}"]
    starts = [r for r in records if getattr(r, "event", None) == "start"]
    ends = [r for r in records if getattr(r, "event", None) == "end"]
    assert len(starts) == 1 and len(ends) == 1 and records[0] is starts[0] and records[-1] is ends[-1]
    assert starts[0].levelno == logging.INFO and "2 variables" in starts[0].getMessage()
    end = ends[0]
    assert end.converged is res.converged and end.verdict == res.message and end.n_iter == res.n_iter
    assert float(end.fun) == pytest.approx(res.fun.item())
    assert (end.n_fun_grad, end.n_fun, end.n_system) == (res.n_fun_grad, res.n_fun, res.n_system)
    iterations = [r for r in records if r.levelno == logging.DEBUG and not hasattr(r, "event")]
    assert [r.iteration for r in iterations] == [i.iteration for i in infos] and iterations
    assert [r.accepted for r in iterations] == [i.accepted for i in infos]
    assert not any(isinstance(v, torch.Tensor) for r in records for v in r.__dict__.values())
    assert len({r.run for r in records}) == 1


@pytest.mark.parametrize("name", WRAPPERS)
def test_a_wrapper_warns_at_the_start_that_the_log_is_limited(name, collect):
    WRAPPERS[name]()
    warnings = [r for r in collect.records if r.levelno == logging.WARNING]
    assert len(warnings) == 1 and warnings[0].event == "limited"
    assert warnings[0].name == f"piazzi.{logger_of(name)}" and "third-party solver" in warnings[0].getMessage()
    first = [r for r in collect.records if r.name == f"piazzi.{logger_of(name)}"][:2]
    assert [r.event for r in first] == ["start", "limited"]


@pytest.mark.parametrize("name", WRAPPERS)
def test_the_limits_are_said_once_per_process_and_backend(name, collect):
    WRAPPERS[name]()
    WRAPPERS[name]()
    logger = f"piazzi.{logger_of(name)}"
    warnings = [r for r in collect.records if r.levelno == logging.WARNING and r.name == logger]
    starts = [r for r in collect.records if getattr(r, "event", None) == "start" and r.name == logger]
    assert len(warnings) == 1 and len(starts) == 2  # both runs start and end; only the first warns


@pytest.mark.parametrize("name", WRAPPERS)
def test_a_wrapper_run_is_the_same_with_logging_on_and_off(name):
    with capturing(level=logging.WARNING):
        off = WRAPPERS[name]()
    with capturing():
        on = WRAPPERS[name]()
    assert torch.equal(on.x, off.x) and on.n_iter == off.n_iter
    assert (on.n_fun_grad, on.n_fun, on.n_system) == (off.n_fun_grad, off.n_fun, off.n_system)


@pytest.mark.parametrize("name", WRAPPERS)
def test_a_disabled_wrapper_log_writes_nothing(name):
    with capturing(level=logging.CRITICAL) as handler:
        WRAPPERS[name]()
    assert not handler.records


@pytest.mark.parametrize("name", WRAPPERS)
def test_the_callback_of_a_wrapper_still_stops_the_run(name, collect):
    needs_iterations(name)
    infos = []

    def stop_at_once(info):
        infos.append(info)
        return True

    WRAPPERS[name](callback=stop_at_once)
    assert len(infos) == 1
    assert len([r for r in collect.records if getattr(r, "event", None) == "end"]) == 1


@pytest.mark.parametrize("name", WRAPPERS)
def test_progress_handler_prints_the_rows_of_a_wrapper(name):
    needs_iterations(name)
    out = io.StringIO()
    with capturing(piazzi.ProgressHandler(file=out)):
        WRAPPERS[name]()
    lines = out.getvalue().splitlines()
    assert lines and lines[0].split()[:2] == ["iter", "fun"]


@pytest.mark.parametrize("name", WRAPPERS)
def test_verbose_of_a_wrapper_prints_the_table_of_print_progress(name, capsys):
    from piazzi import _logging

    needs_iterations(name)
    with capturing(level=logging.CRITICAL):
        WRAPPERS[name](verbose=2)
        printed = capsys.readouterr().out
        WRAPPERS[name](callback=piazzi.print_progress(every=2))
    assert printed == capsys.readouterr().out and len(printed.splitlines()) >= 2
    assert not _logging._warned  # the limits of the log are still to be said


def test_verbose_of_minimize_reaches_the_methods_of_a_backend_and_of_the_user(capsys, monkeypatch):
    def mine(fun, x0, *, has_aux, callback, **options):  # the documented signature: no verbose
        assert not options
        return piazzi.lbfgs(fun, x0, has_aux=has_aux, callback=callback)

    monkeypatch.setitem(piazzi.MINIMIZE_METHODS, "mine", mine)
    infos = []
    piazzi.minimize(cost, X0, method="mine", verbose=True, callback=infos.append)
    printed = capsys.readouterr().out
    assert len(printed.splitlines()) == len(infos) + 1
    piazzi.minimize(cost, X0, verbose=True)
    assert capsys.readouterr().out == printed
    pytest.importorskip("torchmin")
    piazzi.minimize(cost, X0, method="torchmin-bfgs", verbose=True)
    printed = capsys.readouterr().out
    piazzi.minimize(cost, X0, method="torchmin-bfgs", callback=piazzi.print_progress())
    assert printed == capsys.readouterr().out and printed


def test_verbose_leaves_the_verbose_of_a_user_method_alone(capsys, monkeypatch):
    seen = []

    def mine(fun, x0, *, has_aux, callback, verbose=0, **options):
        seen.append(verbose)
        return piazzi.lbfgs(fun, x0, has_aux=has_aux, callback=callback)

    monkeypatch.setitem(piazzi.MINIMIZE_METHODS, "mine", mine)
    res = piazzi.minimize(cost, X0, method="mine", verbose=True, options={"verbose": 3})
    assert seen == [3] and len(capsys.readouterr().out.splitlines()) == res.n_iter + 1


@pytest.mark.parametrize("verbose", [False, True])
def test_an_optimiser_gets_its_own_verbose_option(verbose, capsys):
    seen = []

    class Optimiser(torch.optim.SGD):
        def __init__(self, params, lr=0.01, verbose=False):
            super().__init__(params, lr=lr)
            seen.append(verbose)

    options = {"verbose": "own", "max_iter": 2}
    piazzi.minimize(cost, X0, method=Optimiser, verbose=verbose, options=options)
    assert set(seen) == {"own"} and len(capsys.readouterr().out.splitlines()) == (3 if verbose else 0)


def test_a_solver_that_reports_no_iterations_says_so(collect):
    from piazzi._logging import logged_backend

    @logged_backend("fake", iterations=lambda: False)
    def minimize(fun, x0, *, callback=None):
        assert callback is None  # the log adds no callback to a solver that cannot report iterations
        return piazzi.OptimizeResult(x=x0, fun=fun(x0), aux=None, n_iter=0, converged=True, message="done")

    minimize(cost, X0)
    warning = [r for r in collect.records if r.levelno == logging.WARNING]
    assert len(warning) == 1 and "no iterations" in warning[0].getMessage()
    assert [getattr(r, "event", None) for r in collect.records] == ["start", "limited", "end"]


def test_a_wrapper_warning_reaches_a_logger_that_logs_warnings_only(fresh_warnings):
    with capturing(level=logging.WARNING) as handler:
        WRAPPERS["torch_optim"]()
    assert [r.event for r in handler.records] == ["limited"]


def test_a_wrapper_that_raises_logs_an_error_record(collect):
    from piazzi._logging import logged_backend

    @logged_backend("fake")
    def minimize(fun, x0, *, callback=None):
        raise ValueError("bad option")

    with pytest.raises(ValueError, match="bad option"):
        minimize(cost, X0)
    errors = [r for r in collect.records if r.levelno == logging.ERROR]
    assert len(errors) == 1 and errors[0].event == "error" and errors[0].error == "ValueError"
    assert errors[0].verdict == "bad option"
    assert not [r for r in collect.records if getattr(r, "event", None) == "end"]


def test_a_wrapper_leaves_a_bad_call_to_the_wrapper(collect):
    mod = backend("scipy")
    errors = (TypeError, AttributeError, ValueError)
    with pytest.raises(errors) as logged:
        mod.minimize(cost, [1.0, 2.0])
    with capturing(level=logging.CRITICAL), pytest.raises(errors) as plain:
        mod.minimize(cost, [1.0, 2.0])
    assert type(logged.value) is type(plain.value)


@pytest.mark.parametrize("method", ["Nelder-Mead", "Powell", "L-BFGS-B", "TNC"])
def test_scipy_results_do_not_depend_on_the_log(method):
    mod = backend("scipy")
    with capturing(level=logging.WARNING):
        off = mod.minimize(cost, X0, method=method)
    with capturing():
        on = mod.minimize(cost, X0, method=method)
    assert torch.equal(on.x, off.x) and on.n_iter == off.n_iter
