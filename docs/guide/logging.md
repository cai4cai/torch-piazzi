# Logging

Every run reports what it does through the standard {mod}`logging` module, so that an application configures piazzi as it does any other library. The `piazzi` logger has a {class}`logging.NullHandler` and nothing is printed until you add a handler. `verbose=True` prints its table whatever the loggers' levels, and {class}`piazzi.ProgressHandler` prints the same table for every run that is logged (below); the loggers are for filtering, recording and structured output.

```python
import logging

logging.basicConfig(format="%(name)s %(levelname)s %(message)s")
logging.getLogger("piazzi").setLevel(logging.INFO)  # the start and the end of every run
logging.getLogger("piazzi.lbfgs").setLevel(logging.DEBUG)  # and every iteration of L-BFGS

res = piazzi.minimize(fun, x0)
```

## Loggers and levels

One logger per solver, all children of `piazzi`, so that `logging.getLogger("piazzi")` sets them all.

| Logger | Records |
|:--|:--|
| `piazzi.lm`, `piazzi.gn` | {func}`piazzi.gauss_newton` with `method="lm"` and `"gn"` (also {func}`piazzi.least_squares`) |
| `piazzi.dogleg`, `piazzi.trf` | {func}`piazzi.dogleg` and {func}`piazzi.trf` |
| `piazzi.lbfgs`, `piazzi.bfgs` | {func}`piazzi.lbfgs` and {func}`piazzi.bfgs` |
| `piazzi.hzcg` | {func}`piazzi.hzcg` |
| `piazzi.batched` | a batched run as a whole |
| `piazzi.scipy`, `piazzi.nlopt`, `piazzi.cma`, `piazzi.torchmin`, `piazzi.pypose`, `piazzi.torch_optim` | the wrappers of third-party solvers, see [Third-party solvers](#third-party-solvers) |

| Level | Record |
|:--|:--|
| `DEBUG` | one per iteration, accepted or not, as the callback sees it; one per evaluation (`event="evaluation"`); the decision points below; in a batched run, one per round |
| `INFO` | the start of a run, and its end: the verdict (`converged`, `message`), the iterations and the evaluation counts. In a batched run, one record at each end of the batch: the path taken (vectorised phases, or one generator per problem and why) and how many problems converged |
| `WARNING` | an event to look at: a non-finite trial value, rejected (`lm`, `dogleg` and `trf`, which share the trust-region loop) |

### Decision points

A `DEBUG` record with an `event` field says what a run decided. Its fields are Python numbers that the solver already holds.

| `event` | Logger | Meaning |
|:--|:--|:--|
| `evaluation` | every solver | an evaluation of the objective (a line-search or trust-region trial included), with `fun` as a float and the counts at that point |
| `step_rejected` | `lm`, `dogleg`, `trf` | a trust-region trial that was not accepted: `rho` (gain ratio), `pred`, `fun_trial`, `fun_start` |
| `gradient_step` | `gn` | the Gauss-Newton step was not a descent direction (or its solve failed): steepest descent instead |
| `restart` | `lbfgs`, `bfgs`, `hzcg` | the direction was not a descent direction (or a conjugate search failed): restart from steepest descent |
| `line_search_failed` | `lbfgs`, `bfgs` | a line search found no acceptable step: how many in a row, and whether from the memory |
| `pair_skipped` | `lbfgs`, `bfgs` | a curvature pair `(s, y)` was left out of the memory: rounding noise (`noisy`) or no positive curvature (`sy`) |
| `cycle` | `hzcg` | the iterates went round a cycle |

The stopping rule that ended a run is in its `INFO` end record (`verdict`, the same text as `OptimizeResult.message`).

### Third-party solvers

The wrappers of SciPy, NLopt, CMA-ES, pytorch-minimize, PyPose and the {class}`torch.optim.Optimizer` methods (`piazzi.minimize` with a class as `method`) write the same start, iteration and end records, with `method` as a field. The solver itself evaluates and decides where piazzi cannot see, so its evaluations and decision points are not logged, and the start record of the first run of a backend in the process is followed by a `WARNING` (`event="limited"`, said once per process and backend, so that a loop of runs does not repeat it) that says so: the log has the start, the iterations the solver reports to its callback, and the end. A solver that cannot report iterations at all (`piazzi.scipy.least_squares` before SciPy 1.16) says that its log has none.

If the solver raises, an `ERROR` record (`event="error"`, with `error` and `verdict`) takes the place of the end record and the exception propagates. With `DEBUG` enabled a wrapper installs a `callback` of its own for the log, which only reads what it gets and passes the user's `callback` its `IterationInfo` and its answer (so the user's `callback` can still stop the run). A solver may behave differently when it has a callback (SciPy's derivative-free methods take a copy of the iterate at each step), so a `DEBUG` log can cost a little more than an `INFO` one, but the results stay the same. With the logger disabled the wrapper runs as if the logging were not there.

## Fields

Every record carries its data as attributes, so that a JSON formatter or a log collector needs no parsing of the text:

| Field | In | Meaning |
|:--|:--|:--|
| `solver` | all but `round` and `problem_ended` | the solver's name, as in the logger's |
| `run` | all | the run's number: unique in the process and increasing, but not consecutive. A batched run has one, shared by its problems and its `piazzi.batched` records |
| `iteration` | `DEBUG`, `WARNING` | the iteration |
| `accepted` | `DEBUG` (iterations) | whether the iteration's step was accepted |
| `fun` | `DEBUG`, `INFO` (end) | the objective after the iteration (a float for an evaluation), the final one at the end |
| `fun_start` | `DEBUG` (iterations) | the objective at the start of the iteration |
| `n_fun_grad`, `n_fun`, `n_system`, `n_linear_iter` | `DEBUG`, `INFO` (end) | the evaluations so far, by kind |
| `converged`, `verdict`, `n_iter` | `INFO` (end) | the result's `converged`, `message` and `n_iter` |
| `event` | all but iterations | `start`, `limited` (a third-party solver's `WARNING`), `resumed` (a problem handed to its generator by the vectorised phases), `end`, `problem_ended`, `round`, or the name of a decision (above); an iteration record has none |
| `problem` | all, in a batched run | the row of `x0` of the problem the record belongs to |
| `batch_size`, `vectorised`, `reason`, `n_converged` | `piazzi.batched` | the batch, whether it ran in vectorised phases, why not, and the problems that converged |
| `round`, `active`, `ended` | `piazzi.batched`, `DEBUG` | a round of the batched driver: the problems still running, and the rows that the vectorised phases ended in it (a problem in its own generator has its own end record) |

`fun` (except in an evaluation record) and `n_converged` are lazy scalars: `float(record.fun)` or `%s` reads the value. A record holds no tensor, so a handler that keeps records (`QueueHandler`, `MemoryHandler`, `caplog`) does not keep the iterates of a run alive; the loss it holds is a copy, not the solver's tensor, and the {class}`piazzi.IterationInfo` of a `callback` is not shared with the log.

The runs of a solver share its logger, and `run` tells them apart, for example two threads that run L-BFGS at the same time, or a solver called inside another run's objective. To follow one run, filter on it:

```python
handler.addFilter(lambda record: getattr(record, "run", None) == 17)  # other libraries' records have none
```

The number is a field and not part of the logger's name (`piazzi.lbfgs.17`) because `logging` keeps every named logger until the process ends, and nobody could configure a logger whose name is not known before the run. Processes count separately: use it with the record's `process` when several write to one log.

In a batched run, the records of a problem that runs in its own generator carry its `problem`. The vectorised phases (`vectorised="auto"`, with no callback) advance the whole batch at once, so they log per problem only when it ends (`piazzi.batched`, `INFO`, `event="problem_ended"`, with `problem`, `converged`, `verdict` and `n_iter`), and once per round for the batch (`DEBUG`, `event="round"`: the problems still running and the rows that ended in it), not an iteration record per problem: that would be a Python loop over the rows at every step, which the phases exist to avoid. A problem that they hand to its generator logs from there on as a single run does, starting with a `resumed` record in place of `start`. For every problem's iterations, pass a `callback` (it moves the run to the generators, and the `piazzi.batched` record says so).

## Printing the table from the log

{class}`piazzi.ProgressHandler` is a {class}`logging.Handler` that prints, from the fields of each `DEBUG` iteration record, the table of `verbose=True`:

```python
logging.getLogger("piazzi").addHandler(piazzi.ProgressHandler(every=5))
logging.getLogger("piazzi").setLevel(logging.DEBUG)
```

`verbose=True` uses the same handler and the same records, but privately: the run gives its iteration records to a `ProgressHandler` of its own, not through the logger. So `verbose` changes no logger's level or handlers, prints only the run it was passed to (not one that its objective makes, nor another thread's), and prints even if the application silenced the loggers. With both `verbose=True` and a `ProgressHandler` on the logger, the run is printed twice. In a batched run, `verbose` needs every problem's iterations and so keeps the run off the vectorised phases, as a `callback` does.

{func}`piazzi.print_progress` is a `callback` that prints the same table, for a `file` of your choice.

## A disabled logger costs nothing

Reading a scalar from a GPU tensor (`.item()`) synchronises the device, so logging must never add one. The solvers test `Logger.isEnabledFor` before they build a record, and a record holds only Python numbers the run already has and the loss as a lazy scalar, which a handler reads when it formats the record. So:

- with the loggers disabled (the default), a run makes the same evaluations and the same reads from the device as one without logging;
- enabling a logger changes neither what a run evaluates nor when it synchronises; only a handler that formats `fun` reads it, once per record;
- the two copies of the loss that an iteration record holds are made only when `DEBUG` is enabled, and are device copies, not reads.

`tests/test_logging.py` checks this by counting the calls of `Tensor.item` in a run with logging off and with a handler that collects the records without formatting them.

## Why not `torch._logging`

PyTorch's `torch._logging` (`TORCH_LOGS`) is built for `torch.compile`: its artefact names are registered inside PyTorch, and the module is private. The standard library gives the same filtering by logger name, and works with any application's logging set-up.
