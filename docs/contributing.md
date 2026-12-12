# Contributing

Development uses [uv](https://docs.astral.sh/uv/):

```bash
uv sync --group dev --group notebooks
uv run ruff check .
uv run ruff format --check .
npx --yes @biomejs/biome@2.6.10 check .   # when JavaScript or CSS changed (needs node; the files are listed in biome.json)
uv run pyright
uv run pytest -q
uv run python scripts/execute_notebooks.py   # when the library or a notebook changed
uv run pytest -m slow tests/test_nist_benchmark.py tests/test_mgh_benchmark.py   # when a change could alter solver behaviour, or a solver is added
uv run pytest -m slow tests/test_bal_benchmark.py   # when a change could alter a solver on a manifold, the Schur solver or ResidualBlocks
```

The slow test runs every piazzi solver on the NIST StRD benchmark and compares with a stored baseline (`tests/nist_baseline.json`, regenerated with `uv run python scripts/nist_baseline.py`). It fails on regressions only; after a confirmed improvement, regenerate the baseline so that the gain is kept. The default `pytest` run and CI skip it.

The Moré-Garbow-Hillstrom benchmark works the same way (`tests/test_mgh_benchmark.py`, `tests/mgh_baseline.json`, `uv run python scripts/mgh_baseline.py`), with the bounded solvers (`trf`, `lm`, `gn`, `dogleg` in both regions, and `lbfgs` as L-BFGS-B) also run on the ten problems with Gay's bounds, except that its solved runs of `trf`, `lm` and `lbfgs` with a margin of digits also run in the default `pytest` run (about 10 s); the other runs are marked slow.

The bundle adjustment benchmark (`tests/test_bal_benchmark.py`, `tests/bal_baseline.json`, `uv run python scripts/bal_baseline.py`) runs `lm`, `gn`, `dogleg` and `trf` with the Schur solver on the `bal.*` problems, scored against the best known cost of each problem, as there is no certified optimum. It has two tiers: a subset of five problems is marked `slow` (about six minutes), and the larger problems are marked `very_slow` (about 45 minutes), which `-m slow` leaves out: run them with `uv run pytest -m very_slow tests/test_bal_benchmark.py`, and regenerate their baseline with `scripts/bal_baseline.py --large`. The runs are on the CPU in float64; to run them on a GPU in float32, pass `--bal-device mps` (or `cuda`) and `--bal-dtype float32` to pytest, and `--bal-placement device` to solve the normal equations there too. Each such configuration has its own baseline, `tests/bal_baseline.<config>.json`, made with the same options of the script (`scripts/bal_baseline.py --device mps --dtype float32`).

To build this documentation:

```bash
uv sync --group docs
uv run sphinx-build -W --keep-going docs docs/_build/html
```

## Supported versions

piazzi requires Python 3.11 or later and PyTorch 2.15 or later; the optional extras need SciPy 1.11 (`piazzi[scipy]`; the `least_squares` callbacks need SciPy 1.16) and torchsparsegradutils 0.2.7 (`piazzi[sparse]`). CI tests the oldest and newest Pythons that PyTorch supports (3.11 and 3.15) with the latest dependencies, plus Python 3.11 with the lowest version of every direct dependency that `pyproject.toml` allows (`uv pip install --resolution lowest-direct`). Raise a floor in `pyproject.toml` when code needs a newer version, and the lowest-versions job then tests it.

## The @claude bot

Maintainers can mention `@claude` in an issue, a PR comment or a review, and Claude Code works on it in GitHub Actions (`.github/workflows/claude.yml`), following `AGENTS.md`. From an issue it pushes a `claude/...` branch and opens a draft PR; on a PR it commits to the PR's branch. Only the maintainers listed in the workflow can start it (aymuos15, tvercaut and theo-barfoot), and PRs from forks are skipped (the bot says so in a comment and the run fails, instead of ending green). On a PR that the bot itself opened (author `claude[bot]`, a `claude/...` branch of this repository) it may run the tests and linters, so that it can act on review comments; on a PR from any other bot, such as Dependabot, the action denies every command that runs code from the checkout (`restrict_untrusted_prs`, see `claude.yml`).

A repository admin installs the [Claude GitHub App](https://github.com/apps/claude) once. Each maintainer who
wants to use the bot runs `claude setup-token` signed in to their own Claude account and stores the token
as a repository Actions secret (with an admin's help if needed):

| GitHub account | Actions secret |
|---|---|
| `aymuos15` | `CLAUDE_CODE_OAUTH_TOKEN_54958228` |
| `tvercaut` | `CLAUDE_CODE_OAUTH_TOKEN_1614505` |
| `theo-barfoot` | `CLAUDE_CODE_OAUTH_TOKEN_44871137` |

Claude usage counts against the requester's subscription. Without a configured token the workflow stops
before Claude starts. Only the requester can re-run their job. To request work on an existing issue, write
a new `@claude` comment. Rotate your secret when the token expires; to opt out, remove the secret and revoke
the token. Only opt in if you are comfortable entrusting your token to this repository's Actions workflows.

Put `haiku`, `sonnet` or `opus` right after the first mention to choose Claude Haiku 5.5, Sonnet 5.5 or Opus 5.5
for that task, for example `@claude opus review the Schur solver change`. Without a keyword the bot uses Sonnet 5.5.
Quoted lines (starting with `>`) and fenced code blocks are ignored, and a word that is not one of the three gives
the default (`claude.yml`, the step "Choose the model"). A larger model uses more of your own subscription, and a
model that your account cannot use makes the run fail within seconds, with an error and no reason: write the
mention without a keyword to get the default. The run log shows the model that was used (`"model"` in the SDK
options).

The bot runs on a single-use GitHub Actions VM (CPU only) and may use `uv run` (tests, linters and one-off scripts),
`uv pip` and `uv lock` (a package and the lock file), read-only `git` (with `fetch`, `ls-remote` and
`branch`), and `gh` to open, read, edit and comment on PRs and to read issues, but not to merge, close or approve one. Its edit tool may change files in `src/`, `tests/`, `docs/`,
`notebooks/` and `scripts/`, `README.md`, `pyproject.toml`, `uv.lock`, `conftest.py`, `data/README.md` and the git-ignored `local_sandbox/` for scratch scripts (the
`--allowedTools` of `claude.yml`). That list is not a limit: `uv run` can run any code, including any package from
PyPI, and Claude Code's `acceptEdits` mode, which is used because auto mode was not available in the run that we
checked, also lets file commands such as `mkdir`, `rm` or `sed` run in the checkout. The sandbox, the protected `main`,
the code-owner review of `.github/` and `AGENTS.md`, and the fact that the GitHub App cannot push workflow files are
what limit it. A command that needs approval is denied, because nobody can approve it in CI. `uv sync` is not allowed:
the job has the CPU build of torch, and a sync would replace it with the CUDA wheels. The commands run in a sandbox
with the tokens removed from their environment (best effort), and they can reach only PyPI, download.pytorch.org,
GitHub, the NIST and BAL data hosts and the documentation hosts below (the `settings` of `claude.yml`; Claude Code
adds the `WebFetch` hosts to the sandbox's). `WebFetch` runs outside that sandbox: it reads the documentation of the
project's tools (python.org, pytorch.org, scipy.org, numpy.org, pytest.org, astral.sh for uv and ruff, sphinx-doc.org,
ceres-solver.org, with their subdomains, and pyright's, MyST's, piazzi's own and GitHub's documentation hosts). A fetch
of any other host is denied, and `WebSearch` is disabled.
The token git pushes with stays readable in `.git/config` until the job ends, when the action revokes it, and it
cannot push to `main`, which needs a reviewed PR. The bot reads everything in the thread it is started on: do not start it on a thread with text from outsiders that you have not read.

## Releases and versioning

Versions follow PEP 440 and are derived from `v*` git tags by `hatch-vcs` (`src/piazzi/_version.py` is generated at build time and gitignored). Between tags, builds get a `.devN+g<hash>` suffix (plus a `.dYYYYMMDD` date suffix when the working tree has local changes). While the API is settling, releases use `0.x` versions, starting with `0.1.0a1` alpha pre-releases.

Releases are built and uploaded by `.github/workflows/publish.yml` using PyPI Trusted Publishing (OIDC), so no API tokens or secrets are stored in the repository.

### One-time repository setup

1. In the GitHub repository settings, ensure the `testpypi` and `pypi` deployment environments exist (with any desired branch/tag protection or reviewer rules on `pypi`).
2. On TestPyPI and PyPI, configure Trusted Publishing (or a Pending Publisher before the first upload) pointing to this repository, `.github/workflows/publish.yml`, and the matching environment name (`testpypi` or `pypi`).

### Testing a release on TestPyPI

1. Verify that `ruff`, `pyright`, `pytest`, the notebooks, and `sphinx-build` pass on the branch or tag you want to test.
2. Open **Actions → publish → Run workflow** (`workflow_dispatch`) on GitHub and choose the branch or tag to test. Because TestPyPI rejects `+...` local version identifiers, `publish.yml` strips any `+...` suffix via `SETUPTOOLS_SCM_PRETEND_VERSION` when triggered via `workflow_dispatch`, allowing dry runs from untagged commits as well as tags.
3. Verify the uploaded package in a clean virtual environment before publishing to PyPI:

```bash
pip install --index-url https://test.pypi.org/simple/ --extra-index-url https://pypi.org/simple piazzi==<version>
```

### Publishing a release to PyPI

1. On `main`, move the items under `## Unreleased` in `docs/changelog.md` into a new section for the release version (for example `## 0.1.0a2`) and merge that PR before tagging.
2. In GitHub **Releases → Draft a new release**, create a tag matching the version with a `v` prefix (for example `v0.1.0a2`) targeting `main`.
3. Check **Set as a pre-release** for `a` / `b` / `rc` versions, add the release notes, and click **Publish release**.
4. The `publish-pypi` job builds from the clean tag (with no local version suffix), validates metadata with `twine check`, and uploads the distributions and build attestations to PyPI.
5. Verify the rendered PyPI project page and test installing the published version into a clean environment.

## Workarounds for upstream bugs

Each workaround says, in a comment next to it, which upstream bug it avoids and when to remove it, and the test suite fails if it is removed while the bug is still there. When the PyTorch floor is raised, check this list and remove the workarounds that are no longer needed.

| Workaround | Upstream bug | Remove when | Test that fails without it |
|---|---|---|---|
| `quiet_jvp_warnings` in `src/piazzi/_tensors.py` filters a `FutureWarning` | Forward-mode AD loads PyTorch's JVP decompositions, which call `torch.jit.script` (PyTorch 2.15 and earlier). It warns that `torch.jit.script` is deprecated and, on Python 3.14+, that it "is not supported in Python 3.14+". Fixed by [pytorch/pytorch#203621](https://github.com/pytorch/pytorch/pull/203621), after 2.15.0 | The PyTorch floor includes that fix, and neither warning appears on the newest Python in CI | Any test that runs `jacfwd` (warnings are errors), on every Python |
| `keepdim=True` in `_exp_coeffs` in `src/piazzi/_manifolds.py`; the cast of `J` to the residuals' dtype in `residual_model` (`src/piazzi/_least_squares.py`) and of the blocks' Jacobians in `ResidualBlocks` (`src/piazzi/_residual_blocks.py`), for users' residuals and the benchmark's | In `torch.func` forward-mode AD (`jvp`, `jacfwd`), a 0-dim float32 tensor combined with a Python scalar gets a float64 tangent, which then breaks matmuls with float32 tensors (PyTorch 2.15; [pytorch/pytorch#207479](https://github.com/pytorch/pytorch/issues/207479), a follow-up to the incompletely fixed [#160513](https://github.com/pytorch/pytorch/issues/160513)) | #207479 is fixed in a PyTorch release: remove `keepdim` in `_exp_coeffs` and the casts of the Jacobian in `residual_model` and `ResidualBlocks`, and run the tests | `test_exp_derivative_at_zero_is_finite_and_exact[fwd]` and `test_least_squares_se3_float32` in `tests/test_manifolds.py`; `test_float32_residuals_with_scalar_arithmetic_give_a_float32_jacobian` and `test_float32_benchmark_problems_run` in `tests/test_least_squares_system.py`; `test_float32_residual_with_scalar_arithmetic` in `tests/test_residual_blocks.py` |
| `product_matrix` in `src/piazzi/_sparse.py`: a `UserWarning` filter around `to_sparse_csr`; the CSR copy is made from a rebuilt COO matrix (`_rebuilt`); a Metal kernel for MPS (`src/piazzi/_mps_csr.py`), with COO kept where it cannot be compiled | PyTorch 2.15 warns "Sparse CSR tensor support is in beta state" on every creation of a CSR tensor; `to_sparse_csr` reads the indices of a COO matrix flagged as coalesced as if they were contiguous, and the `to_sparse_coo()` of a dense MPS tensor has indices of strides `(1, 2)` (PyTorch 2.15; [pytorch/pytorch#202122](https://github.com/pytorch/pytorch/issues/202122), fixed on `main` by [#202883](https://github.com/pytorch/pytorch/pull/202883) after the 2.15.0 release); MPS has no CSR products | A PyTorch release no longer warns (drop the filter), the PyTorch floor includes the fix of #202122 (drop `_rebuilt`), MPS supports CSR products (drop the kernel) | `test_creating_the_csr_copy_is_quiet`, `test_mps_product_uses_the_metal_kernel_and_matches_coo` in `tests/test_sparse_products.py`; `test_csr_copy_of_a_coo_matrix_with_strided_indices_is_right` (the rebuild) |
| `quiet_torchmin_warnings` and the import filter in `src/piazzi/torchmin/` | pytorch-minimize 0.1.0 decorates a class with `torch.jit.script` when imported (a `FutureWarning`: deprecated, and on Python 3.14+ not supported), and its exact trust-region solver calls the deprecated `torch.triangular_solve` | A torchmin release no longer does either | Any test of `piazzi.torchmin` (warnings are errors); `test_problems[*-trust-exact]` for `triangular_solve` |
| The closure in `torch_optimizer` (`src/piazzi/_torch_optim.py`) returns a large finite value and a zero gradient at a point where the value or gradient is not finite; `fun` is not called at a non-finite `x`; an exception raised by `opt.step` after a non-finite point ends the run | `torch.optim.LBFGS` with `line_search_fn="strong_wolfe"` raises `IndexError` (`t = bracket[low_pos]` in `_strong_wolfe`) when the objective is NaN at a trial point, because every comparison with NaN is false, so `low_pos` is 1 for a one-element bracket; with `+inf` its cubic interpolation returns a NaN step, and the rest of the line search evaluates `fun` at `x = NaN` (PyTorch 2.15; [pytorch/pytorch#207480](https://github.com/pytorch/pytorch/issues/207480)) | #207480 is fixed in a PyTorch release: `torch.optim.LBFGS` handles a NaN or `inf` trial point (shrinks the step), and the tests pass with the closure returning the raw loss | `test_lbfgs_strong_wolfe_survives_a_non_finite_trial_point[*]` and `test_an_exception_from_the_optimiser_after_a_non_finite_point_ends_the_run_at_the_best_point` in `tests/test_torch_optim.py` |
| `loss.detach().clone()` and the gradient hook in `wrapped` in `src/piazzi/torchmin/_minimize.py` | torchmin updates the value it was given in place (`f[...] = f_new`), and copies gradients in place, which fails on an expanded view such as the gradient of a sum | torchmin copies values and accepts non-contiguous gradients | `test_callback_info_and_aux` (`fun_start` is corrupted without the clone); `test_problems[square_1d-*]` (the hook) |
| The warning filter around the generations in `src/piazzi/cma/_minimize.py` (`_ALLEVIATE_MESSAGE`) | cma 4.x reports re-parametrising an ill-conditioned covariance matrix (`conditioncov_alleviate`) as a `UserWarning` about injected solutions, which the wrapper never uses: information rather than a problem, but an error under `filterwarnings = ["error"]` and in users' code that does the same | cma stops reporting it as a warning | `test_an_ill_conditioned_problem_runs_without_warnings` in `tests/test_cma_backend.py` |
| The warning filter around `import cma` in `src/piazzi/cma/__init__.py` | cma 4.x (`cma/s.py`) imports matplotlib when it is imported, for its plots, and emits a `UserWarning` when matplotlib is missing, as in the CI test jobs, where warnings are errors | cma no longer warns when matplotlib is missing | `test_import_is_quiet_without_matplotlib` in `tests/test_cma_backend.py` |
| `LN_NEWUOA_BOUND` left out of `NLOPT_ALGORITHMS` in `src/piazzi/benchmark/_runner.py` | In NLopt 2.11, `LN_NEWUOA_BOUND` loops forever inside NLopt on `nist.strd.Hahn1` from start 0, after about 1,500 evaluations, while holding the GIL, so nothing can interrupt it (reproduced with `nlopt` directly) | An NLopt release finishes that run | None automated, since the failure is a hang: run `python -m piazzi.benchmark run --nist-settings --suite nist --problem nist.strd.Hahn1 --start 0 --solver "nlopt LN_NEWUOA_BOUND"` after adding it back |
| The marker `python_version < '3.15'` on `nlopt` in the `dev` group of `pyproject.toml`, and `# pyright: reportMissingImports=false` at the top of `src/piazzi/nlopt/__init__.py` and `_minimize.py` | NLopt publishes no wheels for Python 3.15 ([DanielBok/nlopt-python#66](https://github.com/DanielBok/nlopt-python/issues/66)), so the CI job on 3.15 cannot install it; its tests skip there | NLopt installs on the newest Python in CI | The `test (3.15)` CI job: `uv pip install --group dev` (the marker) and `pyright` (the comments) |

## Adding a solver

A solver lives in a private module of `src/piazzi/` (`_dogleg.py`, `_trf.py`, ...), is exported by `__init__.py`, listed in its group page of `docs/api/` and in the summary table of `docs/api/index.rst`, and runs in the benchmarks: `SOLVERS` or `GENERIC` in the solver cell of `notebooks/nist_strd.ipynb`, `MGH_SOLVERS` (and `MGH_BOUNDED_SOLVERS` if it takes bounds) and, for a least-squares method that works on manifolds, `BAL_SOLVERS` in `src/piazzi/benchmark/_runner.py`, with the baselines regenerated as described above.

A solver builds on private modules that hold, once, what the [conventions](https://github.com/cai4cai/torch-piazzi/blob/main/AGENTS.md) require of every solver. `_tensors.py` has the tensor and device helpers (`check_x0`, `transfer`, `retract`, `detach_tree`), and `_stopping.py` the tests behind the stopping rules (tolerances, rounding noise, the resolution of `x`). A solver on the normal equations (`system(x) -> model`) also uses these:

- **`_results.py` and `_evaluation.py`: reporting and evaluation.** `_results.py` has the public `IterationInfo` and `OptimizeResult`, and `RunReport(shape, callback)`, which holds the counts (`n_fun_grad`, `n_fun`, `n_system`, `n_linear_iter`; pass `run.counts.count_linear` as the `report_iterations` hook of a linear solve) and builds the callback's `IterationInfo` (`run.notify(...)`) and the `OptimizeResult` (`run.result(...)`) from the point that the solver passes, so there is no second copy of its state; the callback gets its own copy of every tensor. `lbfgs` and `hzcg` report through it too. `SystemEvaluator` (`_evaluation.py`) evaluates the full system (`evaluator.system(x)`, one `n_system`) and the trial points that are only compared (`evaluator.trial(x)`: one `n_fun` with a `value_fun`; without one, the full system, whose model the solver keeps if it accepts the trial). It gives every user function its own copy of the point, copies a tuple's `g` and `H` once, and prepares the model for the solve (`normal=True` forms `H` and lets the Jacobian go; `require_h` refuses a matrix-free model for a solver that reads `H`). When to ask for which evaluation stays with the solver.
- **`_requests.py`: evaluations as requests.** `gauss_newton` and `dogleg` (`gauss_newton_requests`, `dogleg_requests`), the trust-region loop and the projected line search are generators: where they evaluate, they `yield from evaluator.request_system(x)` or `evaluator.request_trial(x)`, which yield an `Evaluation` (its kind and point) and turn the raw output sent back into `(loss, aux, model)`, counted and recorded, as `evaluator.system` and `evaluator.trial` do. `run(requests)` answers each request with the user's own function, so a single problem makes the same calls as before; `piazzi._batched.run_batched` drives one generator per problem and answers each round's requests of a kind with one batched call. A helper that evaluates is a generator too (`yield from`); a loop written once as a generator of plain steps, such as `backtrack_steps`, runs with a function (`drive`) or inside a solver's requests (`relay`). The public solver is the generator run by `run`, with the same signature (a test checks it), so a batched run can create one generator per problem with the user's keyword arguments.
- **`_trust_region.py`: the loop of a trust-region method.** As in Ceres Solver's `TrustRegionMinimizer`, `trust_region(strategy, run, evaluator, x, ...)` owns the iteration: the checks at each new point (finite model, zero or small projected gradient, the active bounds as a `Box`), the evaluation of each trial (`first_trial`, and a repeated trial point, whose loss is reused), with bounds Ceres's projected line search along the step, the gain ratio and the acceptance rule (`min_gain`, a strict decrease with bounds), and the stopping rules and their messages (`step_tol` through the strategy's distance estimate, `ftol`, `gtol`, `max_rejections`, `max_iter`, the callback). The method is a *strategy* (the `TrustRegionStrategy` protocol), which `dogleg` (`DoglegStrategy`) and Levenberg-Marquardt (`LevenbergMarquardt` in `_gauss_newton.py`) implement: `start` (the initial radius or damping), `linearise` (the model at a new point, with its pinned coordinates), `compute_step` (the step, or None if its solve failed, after which `step_invalid` raises the damping), `step_accepted` (update the radius or damping; whether the estimate of the distance to the minimiser is below `step_tol`) and `step_rejected` (update the radius or damping; whether the rejection counts, and any evidence that ends the run, such as a predicted decrease below the rounding noise). The `Trial` that the last two receive says what happened: the step taken, its prediction, the loss, the gain ratio, and whether it was repeated, searched or cut by a bound.

The meaning of a step and its evidence of convergence stay with the method: a damped step that is short says nothing about the distance to the minimiser, nor does a gradient step. `trf` keeps its own loop (its iterates stay strictly inside the bounds and its steps reflect off them, which the projected search does not do), and so does Gauss-Newton, a line-search method; both use `_results.py` and `_evaluation.py`. Gauss-Newton's loop is a generator of requests, as the trust-region loop is; `trf`'s still calls the evaluator directly, so it has no batched mode yet.

A change to this shared code must leave every run as it was unless it says otherwise. The benchmarks check outcomes and counts, not paths: to check a refactoring, record each run's callbacks (iteration, acceptance, the bits of `x` and of the loss, the counts) and result on `main` and on the branch, over the solvers and their options (bounds, damping, `x_scale`, float32, with and without `value_fun`), and compare them exactly.

## Checking the workflows

`.github/workflows/lint.yml` runs `actionlint` and `zizmor` on the workflows. Actions are pinned to a commit hash with the release as a comment, and Dependabot updates both. The two tools are pinned by hand, in `lint.yml` and in the command list of `AGENTS.md` (three places in all): to update one, change the version in those places together, run both commands from `AGENTS.md` and fix what they report.

## Conventions

The conventions contributors (human or AI) are expected to follow, from evaluation counting to float32 tolerances and notebook outputs, are in [AGENTS.md](https://github.com/cai4cai/torch-piazzi/blob/main/AGENTS.md). Planned work is tracked in the [GitHub issues](https://github.com/cai4cai/torch-piazzi/issues).
