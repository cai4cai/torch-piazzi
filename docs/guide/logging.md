# Logging

Every run reports what it does through the standard {mod}`logging` module, so that an application configures piazzi as it does any other library. The `piazzi` logger has a {class}`logging.NullHandler` and nothing is printed until you add a handler. `verbose=True` and {func}`piazzi.print_progress` still print their table; the loggers are for filtering, recording and structured output.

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

| Level | Record |
|:--|:--|
| `DEBUG` | one per iteration, accepted or not, as the callback sees it |
| `INFO` | the start of a run, and its end: the verdict (`converged`, `message`), the iterations and the evaluation counts. In a batched run, one record at each end of the batch: the path taken (vectorised phases, or one generator per problem and why) and how many problems converged |
| `WARNING` | an event to look at: a non-finite trial value, rejected (`lm`, `dogleg` and `trf`, which share the trust-region loop) |

The records cover the runs' start, iterations and end, and the non-finite trials of the trust-region loop. The decision points inside the line searches and the stopping rules have no record yet.

## Fields

Every record carries its data as attributes, so that a JSON formatter or a log collector needs no parsing of the text:

| Field | In | Meaning |
|:--|:--|:--|
| `solver` | all | the logger's solver name |
| `iteration`, `accepted` | `DEBUG`, `WARNING` | the iteration, and whether its step was accepted (`DEBUG`) |
| `fun`, `fun_start` | `DEBUG`, `INFO` (end) | the objective after the iteration and at its start, the final one at the end |
| `n_fun_grad`, `n_fun`, `n_system`, `n_linear_iter` | `DEBUG`, `INFO` (end) | the evaluations so far, by kind |
| `info` | `DEBUG` | the {class}`piazzi.IterationInfo` that a callback would get |
| `converged`, `verdict`, `n_iter` | `INFO` (end) | the result's `converged`, `message` and `n_iter` |
| `problem` | all, in a batched run | the row of `x0` of the problem the record belongs to |
| `batch_size`, `vectorised`, `reason`, `n_converged` | `piazzi.batched` | the batch, whether it ran in vectorised phases, why not, and the problems that converged |

`fun` and `n_converged` are lazy scalars: `float(record.fun)` or `%s` reads the value.

In a batched run, the iterations of a problem that runs in its own generator carry its `problem`. The vectorised phases (`vectorised="auto"`, with no callback) advance the whole batch at once, so they write the two `piazzi.batched` records and no per-problem record; a problem that they hand to its generator logs from there on. Pass a `callback` to log every problem's iterations (it moves the run to the generators, and `piazzi.batched` says so).

## A disabled logger costs nothing

Reading a scalar from a GPU tensor (`.item()`) synchronises the device, so logging must never add one. The solvers test `Logger.isEnabledFor` before they build a record, and a record holds only Python numbers the run already has and the loss as a lazy scalar, which a handler reads when it formats the record. So:

- with the loggers disabled (the default), a run makes the same evaluations and the same reads from the device as one without logging;
- enabling a logger changes neither what a run evaluates nor when it synchronises; only a handler that formats `fun` reads it, once per record;
- the clone of the iterate that `info` holds is made only when `DEBUG` is enabled, and is a device copy, not a read.

`tests/test_logging.py` checks this by counting the calls of `Tensor.item` in a run with logging off and with a handler that collects the records without formatting them.

## Why not `torch._logging`

PyTorch's `torch._logging` (`TORCH_LOGS`) is built for `torch.compile`: its artefact names are registered inside PyTorch, and the module is private. The standard library gives the same filtering by logger name, and works with any application's logging set-up.
