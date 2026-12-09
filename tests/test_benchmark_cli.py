"""Command-line benchmark runs use the registry and report actual solver counts."""

import importlib.util
import json
import math

import pytest
import torch
from mgh_benchmark import run as run_mgh

import piazzi
from piazzi.benchmark import BenchmarkProblem, _cli, _runner, get_problem
from piazzi.benchmark._cli import main
from piazzi.benchmark._report import render_html, render_report, report_data


def test_smoke_report_records_native_counts_and_renders_html(tmp_path):
    output, html = tmp_path / "smoke.json", tmp_path / "smoke.html"
    args = ["run", "--smoke", "--problem", "mgh.pb1", "--solver", "lm", "--runner", "<test>"]
    assert main([*args, "--out", str(output)]) == 0
    report = json.loads(output.read_text())
    assert report["schema_version"] == 1
    (row,) = report["runs"]
    problem = get_problem("mgh.pb1", device="cpu")
    result = piazzi.least_squares(problem.fun, problem.x0, max_iter=3)
    assert row["problem"] == "mgh.pb1" and row["start"] == 0  # as asked for, not its canonical name scipy.rosen
    assert row["objective"] == result.fun.item() and row["status"] == "max_iter"
    assert (row["n_fun_grad"], row["n_fun"], row["n_system"]) == (result.n_fun_grad, result.n_fun, result.n_system)
    assert main(["report", str(output), "--html", str(html)]) == 0
    assert "&lt;test&gt;" in html.read_text()
    assert "Performance profile" in html.read_text()


def test_report_includes_bounded_variants_and_skips_incompatible_solvers(tmp_path):
    output = tmp_path / "bound.json"
    args = ["run", "--smoke", "--problem", "mgh.pb4", "--bounded", "--solver", "bfgs"]  # BFGS takes no bounds
    assert main([*args, "--out", str(output)]) == 0
    unbounded, bounded = json.loads(output.read_text())["runs"]
    assert not unbounded["parameters"]["bounded"]
    assert bounded["parameters"]["bounded"] and bounded["status"] == "unsupported"
    assert bounded["n_system"] == 0


@pytest.mark.parametrize("problem", ["bal.ladybug_49", "nist.strd.MGH09"])
def test_smoke_rejects_downloaded_problems_before_constructing_them(tmp_path, monkeypatch, capsys, problem):
    def fail(*args, **kwargs):
        pytest.fail("smoke constructed a downloaded benchmark problem")

    monkeypatch.setattr("piazzi.benchmark._cli.get_problem", fail)
    with pytest.raises(SystemExit) as exc:
        main(["run", "--smoke", "--problem", problem, "--out", str(tmp_path / "report.json")])
    assert exc.value.code == 2
    assert "downloaded data" in capsys.readouterr().err


def test_runner_reports_solver_exceptions(monkeypatch):
    def fail(*args, **kwargs):
        raise RuntimeError("solver failed")

    monkeypatch.setattr(_runner, "solve", fail)
    row = _runner.run_case(get_problem("mgh.pb1"), 0, "lm", 3)
    assert row["status"] == "exception"
    assert row["message"] == "RuntimeError: solver failed"
    assert row["objective"] is None and row["elapsed_time"] >= 0


def test_report_rejects_unknown_schema(tmp_path, capsys):
    input_path = tmp_path / "unknown.json"
    input_path.write_text('{"schema_version": 999, "runs": []}')
    with pytest.raises(SystemExit) as exc:
        main(["report", str(input_path), "--html", str(tmp_path / "report.html")])
    assert exc.value.code == 2
    assert "unsupported benchmark report schema" in capsys.readouterr().err


def test_cli_uses_shared_nist_options_and_records_the_budget(tmp_path):
    output = tmp_path / "nist.json"
    assert (
        main(["run", "--smoke", "--nist-settings", "--problem", "mgh.pb1", "--solver", "lm qr", "--out", str(output)])
        == 0
    )
    (row,) = json.loads(output.read_text())["runs"]
    residual, _ = _runner.nist_solvers()
    solver, budget = residual["lm qr"]
    assert budget == 2000
    result = _runner.solve_nist(get_problem("mgh.pb1"), 0, "lm qr", solver, 3)
    assert row["settings"]["max_step"] == "inf"
    assert row["settings"]["budget"] == 3
    assert row["objective"] == result.fun.item() and row["n_system"] == result.n_system


@pytest.mark.parametrize(
    ("solver", "budget", "line_search"), [("lm", 1000, None), ("lbfgs", 5000, "strong_wolfe"), ("hzcg", 5000, None)]
)
def test_cli_uses_mgh_regression_settings(tmp_path, solver, budget, line_search):
    output = tmp_path / "mgh.json"
    args = ["run", "--mgh-settings", "--problem", "mgh.pb1", "--start", "0", "--solver", solver]
    assert main([*args, "--out", str(output)]) == 0
    report = json.loads(output.read_text())
    assert report["run"]["mgh_settings"]
    (row,) = report["runs"]
    assert row["settings"]["budget"] == budget
    assert row["settings"].get("line_search") == line_search
    expected = run_mgh(solver, "mgh.pb1", 0)
    assert row["solved"] and expected["lre"] >= 4
    assert row["status"] == "converged" and expected["converged"]  # the solver's own flag, named as such
    assert row["converged"] == expected["converged"]
    assert row["n_fun_grad"] + row["n_fun"] + row["n_system"] == expected["evals"]


def test_torchmin_adapter_passes_the_budget_as_an_option():
    pytest.importorskip("torchmin")
    row = _runner.run_case(get_problem("mgh.pb1"), 0, "torchmin-l-bfgs", 3)
    assert row["status"] != "exception", row["message"]
    assert 0 < row["iter"] <= 3


@pytest.mark.parametrize("solver", ["scipy-l-bfgs-b", "scipy-nelder-mead"])
def test_scipy_minimize_receives_bounds_in_per_coordinate_order(solver):
    pytest.importorskip("scipy")
    problem = get_problem("mgh.pb4", bounded=True)
    row = _runner.run_case(problem, 0, solver, 4)
    assert row["status"] != "exception", row["message"]
    assert row["objective"] is not None


def test_git_info_is_only_recorded_for_a_piazzi_checkout(tmp_path):
    """A package inside someone else's repository (a virtual environment in a project) is not a piazzi checkout."""
    import shutil
    import subprocess

    if shutil.which("git") is None:
        pytest.skip("git is not installed")
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    package = tmp_path / "venv" / "src" / "piazzi" / "benchmark"
    package.mkdir(parents=True)
    assert _cli._git_info(package) == (None, None)


def test_a_problem_that_cannot_be_built_does_not_lose_the_other_reports(tmp_path, monkeypatch, capsys):
    real = _cli.get_problem

    def flaky(name, **kwargs):
        if name == "mgh.pb4":
            raise OSError("download failed")
        return real(name, **kwargs)

    monkeypatch.setattr(_cli, "get_problem", flaky)
    output = tmp_path / "partial.json"
    args = ["run", "--smoke", "--problem", "mgh.pb1", "--problem", "mgh.pb4", "--solver", "lm", "--out", str(output)]
    assert main(args) == 1
    report = json.loads(output.read_text())
    assert [row["problem"] for row in report["runs"]] == ["mgh.pb1"]
    assert report["failures"][0]["problem"] == "mgh.pb4" and "download failed" in report["failures"][0]["message"]
    assert "download failed" in capsys.readouterr().err


def test_an_out_of_range_start_is_reported_for_the_problem_and_the_sweep_goes_on(tmp_path):
    output = tmp_path / "start.json"
    assert (
        main(["run", "--smoke", "--problem", "mgh.pb1", "--solver", "lm", "--start", "99", "--out", str(output)]) == 1
    )
    report = json.loads(output.read_text())
    assert report["runs"] == [] and "no start at index 99" in report["failures"][0]["message"]


def test_without_a_known_optimum_solved_is_scored_against_the_best_run(tmp_path):
    """A solver that claims convergence at a worse point than another's is not solved (scipy.bvp has no optimum)."""
    output = tmp_path / "bvp.json"
    assert (
        main(
            [
                "run",
                "--problem",
                "scipy.bvp",
                "--solver",
                "lm",
                "--solver",
                "gn",
                "--max-iter",
                "1",
                "--out",
                str(output),
            ]
        )
        == 0
    )
    report = json.loads(output.read_text())
    (problem,) = report["problems"]
    rows = report["runs"]
    costs = [row["objective"] for row in rows if row["objective"] is not None]
    assert problem["optimal_cost"] is None and problem["best_observed_cost"] == min(costs)
    for row in rows:
        if row["objective"] is not None:
            assert row["solved"] == (row["objective"] <= problem["best_observed_cost"] * (1 + 1e-4))


@pytest.mark.parametrize("name", ["scipy.rosen", "mgh.pb1"])
def test_the_default_starts_are_the_first_three_whatever_the_name(tmp_path, name):
    """The same problem under its two names has the same starts (it has five, the first three are the paper's)."""
    output = tmp_path / "starts.json"
    assert main(["run", "--problem", name, "--solver", "lm", "--max-iter", "2", "--out", str(output)]) == 0
    assert [row["start"] for row in json.loads(output.read_text())["runs"]] == [0, 1, 2]


def test_a_budget_stop_of_a_wrapper_is_a_max_iter_status():
    pytest.importorskip("scipy")
    row = _runner.run_case(get_problem("mgh.pb1"), 0, "scipy-ls-trf", 2)
    assert row["status"] == "max_iter", row


def test_schur_variants_are_told_apart_by_their_field_and_not_by_their_name():
    assert _runner.SOLVERS["lm-schur"].schur == "direct"
    assert _runner.SOLVERS["lm-iterative-schur"].schur == "iterative"


def _profile_row(problem, solver, solved, n_fun_grad=0, n_system=0, parameters=None):
    return {
        "problem": problem,
        "solver": solver,
        "parameters": parameters or {},
        "start": 0,
        "status": "converged" if solved else "max_iter",
        "solved": solved,
        "nvar": 2,
        "n_fun_grad": n_fun_grad,
        "n_fun": 0,
        "n_system": n_system,
    }


def test_the_report_records_and_shows_the_command(tmp_path):
    output = tmp_path / "r.json"
    args = ["run", "--smoke", "--problem", "mgh.pb1", "--solver", "lm", "--out", str(output)]
    assert main(args) == 0
    report = json.loads(output.read_text())
    assert report["run"]["command"].startswith("python -m piazzi.benchmark run --smoke --problem mgh.pb1")
    assert "<code>python -m piazzi.benchmark run --smoke" in render_report(report)


@pytest.mark.parametrize("solver", ["trf", "lm", "gn", "dogleg", "dogleg-box", "lbfgs"])
def test_the_mgh_preset_runs_the_bounded_solvers_of_the_regression_test(tmp_path, solver):
    output = tmp_path / "mgh.json"
    assert main(["run", "--mgh-settings", "--problem", "mgh.pb4", "--start", "1", "--out", str(output)]) == 0
    runs = json.loads(output.read_text())["runs"]
    bounded = {row["solver"]: row for row in runs if row["parameters"]["bounded"]}
    assert sorted(bounded) == [
        "dogleg",
        "dogleg-box",
        "gn",
        "lbfgs",
        "lm",
        "trf",
    ]  # the bounded solvers of the regression test
    assert {row["solver"] for row in runs if not row["parameters"]["bounded"]} == set(_runner.MGH_SOLVERS)
    expected = run_mgh(solver, "mgh.pb4:bounded", 1)
    row = bounded[solver]
    assert row["converged"] == expected["converged"]
    assert row["n_fun_grad"] + row["n_fun"] + row["n_system"] == expected["evals"]


def test_backends_run_problems_on_a_manifold():
    pytest.importorskip("scipy")
    from piazzi.benchmark import BenchmarkProblem

    manifold = piazzi.SE3()
    x0 = torch.eye(4, dtype=torch.float64)
    target = manifold.plus(x0, torch.tensor([0.3, -0.2, 0.1, 0.1, 0.05, -0.15], dtype=torch.float64))
    problem = BenchmarkProblem(
        name="test.se3",
        title="SE(3) fit",
        fun=lambda T: (T - target).reshape(-1),
        starts=(x0,),
        optimal_cost=0.0,
        manifold=manifold,
    )
    for solver in ("scipy-ls-trf", "trf"):  # piazzi's trf keeps x on a manifold since #127
        row = _runner.run_case(problem, 0, solver, 100)
        assert row["status"] == "converged", (solver, row["message"])
        assert row["solved"]


def test_report_data_names_the_variants_and_keeps_the_counts():
    rows = [
        _profile_row("mgh.pb4", "trf", True, n_system=3, parameters={"bounded": False}),
        _profile_row("mgh.pb4", "dogleg-box", False, n_system=4, parameters={"bounded": True}),
        _profile_row("mgh.pb1", "trf", True, n_fun_grad=7, parameters={"bounded": False}),
    ]
    data = report_data({"schema_version": 1, "run": {"runner": "t"}, "runs": rows})
    assert data["solvers"] == ["trf", "dogleg-box"]
    assert [(p["label"], p["group"]) for p in data["problems"]] == [
        ("mgh.pb4", "mgh"),
        ("mgh.pb4:bounded", "mgh:bounded"),
        ("mgh.pb1", "mgh"),
    ]
    assert [(r["p"], r["s"], r["solved"], r["fg"], r["sys"]) for r in data["runs"]] == [
        (0, 0, True, 0, 3),
        (1, 1, False, 0, 4),
        (2, 0, True, 7, 0),
    ]


def test_the_embedded_data_cannot_close_its_script_element():
    row = dict(_profile_row("p", "lm", True, n_system=5), message="</script><script>alert(1)</script>")
    report = {"schema_version": 1, "run": {"runner": "t"}, "runs": [row]}
    html = render_report(report, themed=True)
    assert html.count("</script>") == 1 and 'data-heading="h3"' in html
    embedded = html[html.index('type="application/json">') + len('type="application/json">') : html.index("</script>")]
    assert json.loads(embedded)["runs"][0]["message"] == row["message"]


def test_the_standalone_report_inlines_its_script_and_stylesheet(tmp_path):
    report = {"schema_version": 1, "run": {"runner": "t"}, "runs": [_profile_row("p", "lm", True, n_system=5)]}
    html = render_html(report)
    assert "globalThis.PiazziBenchmark" in html and ".pz-report" in html
    assert 'data-heading="h2"' in html


def test_an_alias_is_filed_under_the_suite_it_was_asked_for(tmp_path):
    # mgh.pb1 is an alias of scipy.rosen: an MGH report filed Rosenbrock under scipy, out of the mgh filter.
    output = tmp_path / "mgh.json"
    assert main(["run", "--smoke", "--suite", "mgh", "--solver", "lm", "--out", str(output)]) == 0
    report = json.loads(output.read_text())
    assert [p["name"] for p in report["problems"]] == ["mgh.pb1", "mgh.pb4"]
    assert report["problems"][0]["canonical_name"] == "scipy.rosen"
    assert {p["group"] for p in report_data(report)["problems"]} == {"mgh"}


def test_system_cost_weighs_a_system_by_how_the_solver_builds_it():
    # A dense Jacobian by forward mode costs 1 + n; residual blocks 1 + the coordinates that one residual sees; a
    # Hessian-vector product about one value and gradient. Summing n_system as 1 favoured the system solvers, and
    # weighing every system as 1 + n would have charged a bundle adjustment thousands per Schur system.
    euclid = piazzi.Euclidean
    blocks = piazzi.ResidualBlocks(
        lambda a, b: a[:2] - b,
        groups=[(euclid(3), 2), (euclid(2), 3)],
        index=[torch.tensor([0, 1, 1]), torch.tensor([0, 1, 2])],
    )
    assert blocks.observation_tangent_size == 3 + 2
    blocked = BenchmarkProblem(
        name="test.blocks",
        title="blocks",
        fun=lambda x: x,
        starts=(torch.zeros(12),),
        blocks=blocks,
        metadata={"n_points": 0},
    )
    assert _runner.system_cost(blocked, _runner.SOLVERS["lm-schur"]) == 1 + 5
    mgh4 = get_problem("mgh.pb4")
    assert _runner.system_cost(mgh4, _runner.SOLVERS["lm"]) == 1 + 2
    assert _runner.system_cost(mgh4, _runner.SOLVERS["lbfgs"]) == 2
    assert _runner.run_case(mgh4, 0, "lm", 3)["system_cost"] == 3


def test_the_bal_preset_takes_the_regression_test_problems_and_solvers():
    args = _cli._parser().parse_args(["run", "--bal-settings", "--out", "unused.json"])
    assert _cli._problem_names(args) == list(_runner.BAL_PROBLEMS)
    assert list(_cli._solver_settings(args)) == ["lm", "gn", "dogleg", "trf"]
    args = _cli._parser().parse_args(["run", "--bal-settings", "--problem", "bal.venice_52", "--out", "unused.json"])
    assert _cli._problem_names(args) == ["bal.venice_52"]


def test_the_bal_preset_has_no_smoke_run(tmp_path, capsys):
    with pytest.raises(SystemExit) as exc:
        main(["run", "--bal-settings", "--smoke", "--out", str(tmp_path / "r.json")])
    assert exc.value.code == 2
    assert "downloaded data" in capsys.readouterr().err


@pytest.mark.slow
def test_the_bal_preset_matches_the_regression_test(tmp_path):
    bal_benchmark = pytest.importorskip("bal_benchmark")
    try:
        bal_benchmark.load_data("bal.ladybug_49")
    except (OSError, ValueError) as err:
        pytest.skip(f"BAL data unavailable: {err}")
    output = tmp_path / "bal.json"
    args = ["run", "--bal-settings", "--problem", "bal.ladybug_49", "--solver", "lm", "--out", str(output)]
    assert main(args) == 0
    report = json.loads(output.read_text())
    (row,) = report["runs"]
    expected = bal_benchmark.run("lm", "bal.ladybug_49", 0)
    assert row["n_fun_grad"] + row["n_fun"] + row["n_system"] == expected["evals"]
    assert row["converged"] == expected["converged"]
    assert row["objective"] == pytest.approx(expected["cost"], rel=1e-12)
    # Scored against the best known cost, as the regression test scores it, not against the best run of the sweep.
    assert math.floor(row["digits"] * 10) / 10 == expected["lre"]
    assert "best_observed_cost" not in report["problems"][0]
    assert report["problems"][0]["best_known_cost"] is not None


# NLopt: opt-in solvers of every preset, which no default run, regression test or notebook includes


def _args(*argv):
    return _cli._parser().parse_args(["run", *argv, "--out", "unused.json"])


@pytest.mark.parametrize("preset", [[], ["--nist-settings"], ["--mgh-settings"]])
def test_nlopt_solvers_are_offered_but_run_only_when_named(preset):
    args = _args(*preset)
    registry = _cli._solver_settings(args)
    nlopt = {name for name, (solver, _) in registry.items() if solver.backend == "nlopt"}
    assert len(nlopt) == len(_runner.NLOPT_ALGORITHMS)
    assert all(registry[name][0].opt_in for name in nlopt)
    solvers, bounded = _cli._selected_solvers(args, registry)
    assert not nlopt & (set(solvers) | set(bounded))
    named = sorted(nlopt)[0]
    assert _cli._selected_solvers(_args(*preset, "--solver", named), registry) == ([named], [named])


def test_the_nist_notebook_solvers_do_not_include_nlopt():
    # The notebook and tests/test_nist_benchmark.py take their solvers from nist_solvers: NLopt stays out of them, and
    # out of the MGH regression test's solvers, so neither baseline depends on NLopt.
    residual, scalar = _runner.nist_solvers()
    assert all(solver.backend != "nlopt" for solver, _ in (*residual.values(), *scalar.values()))
    mgh = (*_runner.MGH_SOLVERS.values(), *_runner.MGH_BOUNDED_SOLVERS.values())
    assert all(solver.backend != "nlopt" for solver, _ in mgh)


def test_nlopt_runs_the_mgh_preset_on_published_and_bounded_problems(tmp_path):
    pytest.importorskip("nlopt")
    output = tmp_path / "mgh.json"
    args = ["run", "--mgh-settings", "--problem", "mgh.pb4", "--bounded", "--start", "0"]
    assert main([*args, "--solver", "nlopt-LN_BOBYQA", "--out", str(output)]) == 0
    report = json.loads(output.read_text())
    assert report["run"]["software"]["nlopt"] is not None
    rows = {row["parameters"]["bounded"]: row for row in report["runs"]}
    assert sorted(rows) == [False, True]
    for row in rows.values():
        assert row["status"] != "exception", row["message"]
        assert row["settings"]["backend"] == "nlopt" and row["settings"]["budget"] == _runner.MGH_NLOPT_BUDGET
        assert row["n_fun_grad"] == 0 and row["n_fun"] > 0  # BOBYQA uses values only
    assert rows[True]["solved"]


def test_nlopt_runs_in_the_benchmark_confirm_convergence_with_the_final_poll(monkeypatch):
    # piazzi.nlopt polls only on request (final_poll=False by default); the benchmark asks for it, so that a run it
    # reports as converged has been checked with the objective.
    pytest.importorskip("nlopt")
    import piazzi.nlopt

    seen = []
    minimize = piazzi.nlopt.minimize

    def spy(*args, **kwargs):
        seen.append(kwargs.get("final_poll"))
        return minimize(*args, **kwargs)

    monkeypatch.setattr(piazzi.nlopt, "minimize", spy)
    _runner.run_case(get_problem("nist.strd.Misra1a"), 0, "nlopt-LN_NELDERMEAD", 7)
    assert seen == [True]


def test_cma_runs_in_the_benchmark_confirm_convergence_with_the_final_poll(monkeypatch):
    pytest.importorskip("cma")
    import piazzi.cma

    seen = []
    minimize = piazzi.cma.minimize

    def spy(*args, **kwargs):
        seen.append(kwargs.get("final_poll"))
        return minimize(*args, **kwargs)

    monkeypatch.setattr(piazzi.cma, "minimize", spy)
    _runner.run_case(get_problem("nist.strd.Misra1a"), 0, "cma", 20)
    assert seen == [True]


def test_nlopt_budget_is_maxeval_and_its_stop_is_a_max_iter_status():
    pytest.importorskip("nlopt")
    row = _runner.run_case(get_problem("nist.strd.Misra1a"), 0, "nlopt-LN_NELDERMEAD", 7)
    assert row["status"] == "max_iter", row
    assert row["n_fun"] == 7 and row["message"] == "MAXEVAL_REACHED"


def test_nlopt_runs_a_gradient_based_algorithm_on_a_nist_problem():
    pytest.importorskip("nlopt")
    solver, budget = _runner.nist_nlopt_solvers()["nlopt LD_SLSQP"]
    row = _runner.run_case(get_problem("nist.strd.Misra1a"), 1, "nlopt LD_SLSQP", budget, solver)
    assert row["status"] != "exception", row["message"]
    assert row["n_fun_grad"] > 0  # and value-only calls in its line search, in n_fun
    assert row["settings"]["ftol_rel"] == _runner.NLOPT_TOLERANCES["ftol_rel"]


def test_nlopt_refuses_bounds_with_a_manifold_as_unsupported():
    pytest.importorskip("nlopt")  # without NLopt, the row reports the missing dependency first
    manifold = piazzi.SO3()
    problem = BenchmarkProblem(
        name="test.so3-box",
        title="SO(3) in a box",
        fun=lambda R: (R - torch.eye(3, dtype=torch.float64)).reshape(-1),
        starts=(torch.eye(3, dtype=torch.float64),),
        optimal_cost=0.0,
        manifold=manifold,
        bounds=(torch.full((9,), -1.0, dtype=torch.float64), torch.ones(9, dtype=torch.float64)),
    )
    row = _runner.run_case(problem, 0, "nlopt-LN_BOBYQA", 10)
    assert row["status"] == "unsupported" and "manifold" in row["message"]


# CMA-ES: opt-in solvers of every preset, like NLopt's

needs_cma = pytest.mark.skipif(importlib.util.find_spec("cma") is None, reason="cma is not installed")


@pytest.mark.parametrize("preset", [[], ["--nist-settings"], ["--mgh-settings"]])
def test_cma_solvers_are_offered_but_run_only_when_named(preset):
    args = _args(*preset)
    registry = _cli._solver_settings(args)
    cma = {name for name, (solver, _) in registry.items() if solver.backend == "cma"}
    assert len(cma) == len(_runner.CMA_SETTINGS)
    assert all(registry[name][0].opt_in and registry[name][1] == _runner.CMA_BUDGET for name in cma)
    solvers, bounded = _cli._selected_solvers(args, registry)
    assert not cma & (set(solvers) | set(bounded))
    assert _cli._selected_solvers(_args(*preset, "--solver", "cma"), registry) == (["cma"], ["cma"])


def test_the_notebook_and_regression_solvers_do_not_include_cma():
    residual, scalar = _runner.nist_solvers()
    mgh = (*_runner.MGH_SOLVERS.values(), *_runner.MGH_BOUNDED_SOLVERS.values())
    assert all(solver.backend != "cma" for solver, _ in (*residual.values(), *scalar.values(), *mgh))


@needs_cma
def test_cma_runs_the_mgh_preset_on_published_and_bounded_problems(tmp_path):
    output = tmp_path / "mgh.json"
    args = ["run", "--mgh-settings", "--problem", "mgh.pb4", "--bounded", "--start", "0"]
    assert main([*args, "--solver", "cma-relative", "--out", str(output)]) == 0
    report = json.loads(output.read_text())
    assert report["run"]["software"]["cma"] is not None
    rows = {row["parameters"]["bounded"]: row for row in report["runs"]}
    assert sorted(rows) == [False, True]
    for row in rows.values():
        assert row["status"] != "exception", row["message"]
        assert row["settings"]["backend"] == "cma" and row["settings"]["seed"] == 0
        assert row["n_fun_grad"] == 0 and row["n_fun"] > 0


@needs_cma
def test_cma_budget_is_maxfevals_and_its_stop_is_a_max_iter_status():
    row = _runner.run_case(get_problem("nist.strd.Misra1a"), 0, "cma", 30)
    assert row["status"] == "max_iter", row
    assert "maxfevals" in row["message"] and not row["converged"]


def test_cma_refuses_bounds_with_a_manifold_and_a_single_variable():
    pytest.importorskip("cma")  # without cma, the rows report the missing dependency first
    problem = BenchmarkProblem(
        name="test.so3-box",
        title="SO(3) in a box",
        fun=lambda R: (R - torch.eye(3, dtype=torch.float64)).reshape(-1),
        starts=(torch.eye(3, dtype=torch.float64),),
        optimal_cost=0.0,
        manifold=piazzi.SO3(),
        bounds=(torch.full((9,), -1.0, dtype=torch.float64), torch.ones(9, dtype=torch.float64)),
    )
    row = _runner.run_case(problem, 0, "cma", 10)
    assert row["status"] == "unsupported" and "manifold" in row["message"]
    line = BenchmarkProblem(
        name="test.line", title="A line", fun=lambda x: x - 1, starts=(torch.zeros(1, dtype=torch.float64),)
    )
    row = _runner.run_case(line, 0, "cma", 10)
    assert row["status"] == "unsupported" and "two variables" in row["message"]


def test_cma_relative_is_unsupported_on_a_manifold():
    # Regression: cma-relative dropped its x_scale on a manifold, so it ran as cma while its row said abs(x0).
    pytest.importorskip("cma")
    problem = BenchmarkProblem(
        name="test.so3",
        title="SO(3)",
        fun=lambda R: (R - torch.eye(3, dtype=torch.float64)).reshape(-1),
        starts=(torch.eye(3, dtype=torch.float64),),
        optimal_cost=0.0,
        manifold=piazzi.SO3(),
    )
    row = _runner.run_case(problem, 0, "cma-relative", 10)
    assert row["status"] == "unsupported" and "plain vectors" in row["message"]
    assert _runner.run_case(problem, 0, "cma", 10)["status"] != "unsupported"
