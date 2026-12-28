"""Tests of ``piazzi.torchmin``: pytorch-minimize behind piazzi's calling convention."""

import copy
import itertools
import subprocess
import sys
from collections import namedtuple
from importlib.metadata import version
from pathlib import Path

import pytest
import torch
from problems import SCALAR_PROBLEMS, entropy, rosen

import piazzi

try:
    import piazzi.torchmin as pzt
except ImportError:  # pytorch-minimize is optional
    pzt = None

needs_torchmin = pytest.mark.skipif(pzt is None, reason="pytorch-minimize is not installed")

# trust-krylov is left out of the problem tests: torchmin raises "reducible T matrix
# encountered" when its Lanczos process exhausts the space (see test_trust_krylov_upstream_failure).
METHODS = ["bfgs", "l-bfgs", "cg", "newton-cg", "newton-exact", "dogleg", "trust-ncg", "trust-exact"]
# BFGS and L-BFGS also stop on |f change| <= xtol (1e-8 by default), which can be before the gradient is small.
STRICT = {"bfgs": {"xtol": 1e-14, "gtd_tol": 0.0}, "l-bfgs": {"xtol": 1e-14, "gtd_tol": 0.0}}
SCALAR_IDS = [p.name for p in SCALAR_PROBLEMS]


def test_import_piazzi_does_not_import_torchmin():
    code = "import sys, piazzi; assert 'torchmin' not in sys.modules and 'piazzi.torchmin' not in sys.modules"
    subprocess.run([sys.executable, "-c", code], check=True)


TORCHMIN_TESTS = [
    ("tests/test_benchmark_cli.py::test_torchmin_adapter_passes_the_budget_as_an_option", "not slow"),
    ("tests/test_nist_benchmark.py::test_no_regression[torchmin cg|Thurber|1]", "slow"),
]


@pytest.mark.parametrize(("node_id", "marker"), TORCHMIN_TESTS)
def test_the_tests_that_need_torchmin_skip_when_it_is_missing(node_id, marker):
    """``piazzi.torchmin`` raises a plain ImportError without pytorch-minimize, which ``pytest.importorskip`` does not
    skip on (it only skips on ModuleNotFoundError): these tests failed in CI's job with only the required dependencies.
    Run them in their own process with ``torchmin`` blocked: they must skip."""
    root = Path(__file__).resolve().parent.parent
    code = (
        "import sys; sys.modules['torchmin'] = None; import pytest; "
        f"sys.exit(pytest.main(['-q', '-p', 'no:cacheprovider', '-m', {marker!r}, {node_id!r}]))"
    )
    run = subprocess.run([sys.executable, "-c", code], cwd=root, capture_output=True, text=True)
    assert run.returncode == 0 and "1 skipped" in run.stdout, run.stdout[-2000:] + run.stderr[-500:]


@needs_torchmin
@pytest.mark.parametrize(("node_id", "marker"), TORCHMIN_TESTS)
def test_the_tests_that_need_torchmin_run_in_a_fresh_process(node_id, marker):
    """``pytest.importorskip("torchmin")`` imported pytorch-minimize without ``piazzi.torchmin``'s stand-in for
    ``torch.jit.script``, which PyTorch 2.16 removed. That raised AttributeError, which ``importorskip`` does not
    catch, so these tests failed in a process where nothing had imported ``piazzi.torchmin`` first (``pytest -m slow``
    on the NIST benchmark: 486 failures). Run in their own process, that error must not occur. The outcome of the
    benchmark run itself is not asserted: it is compared with a baseline made on macOS, which another platform's
    rounding may miss, and is not what this test is about."""
    root = Path(__file__).resolve().parent.parent
    run = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "-m", marker, node_id],
        cwd=root,
        capture_output=True,
        text=True,
    )
    output = run.stdout + run.stderr
    assert "no attribute 'script'" not in output, output[-2000:]
    assert " error" not in output.splitlines()[-1], output[-2000:]  # a collection or setup error


@needs_torchmin
@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("problem", SCALAR_PROBLEMS, ids=SCALAR_IDS)
def test_problems(problem, method):
    """SciPy: CheckOptimize (entropy), test_rosenbrock, test_result_x_shape_when_len_x_is_one."""
    if (problem.name, method) == ("entropy", "dogleg"):
        pytest.skip("torchmin's dogleg fails its Cholesky factorisation on a Hessian that is not positive definite")
    res = pzt.minimize(problem.fun, problem.x0, method, options={"max_iter": 2000, **STRICT.get(method, {})})
    assert res.converged, res.message
    assert res.x.shape == problem.x0.shape and res.x.dtype == problem.x0.dtype
    assert res.fun.item() == pytest.approx(problem.fun(problem.x_opt).item(), abs=1e-6)
    if problem.name != "entropy":  # whose minimiser is not unique in its first entry
        assert torch.allclose(res.x, problem.x_opt, atol=1e-2), res.x
    assert torch.allclose(res.fun, problem.fun(res.x))


@needs_torchmin
@pytest.mark.parametrize("method", METHODS)
def test_counts_are_the_calls_made(method):
    calls = []

    def fun(x):
        calls.append(x.detach().clone())
        return rosen(x)

    res = pzt.minimize(fun, torch.tensor([-1.2, 1.0], dtype=torch.float64), method)
    assert res.n_fun_grad == len(calls) == res.raw.nfev
    assert res.n_fun == 0 and res.n_system == 0
    repeats = len(calls) - len({tuple(c.tolist()) for c in calls})
    if method in ("newton-cg", "newton-exact"):
        # torchmin evaluates the point its line search accepts a second time, to build the Hessian.
        assert repeats > 0
    else:
        assert repeats == 0


@needs_torchmin
@pytest.mark.parametrize("method", ["l-bfgs", "trust-exact", "newton-cg"])
def test_callback_info_and_aux(method):
    infos = []
    x0 = torch.tensor([-1.2, 1.0], dtype=torch.float64)
    res = pzt.minimize(
        lambda x: (rosen(x), {"x0": x[0]}),
        x0,
        method,
        has_aux=True,
        callback=lambda info: infos.append(info),
    )
    assert [i.iteration for i in infos] == list(range(res.n_iter))
    for i in infos:
        assert i.x.shape == x0.shape and not i.fun.requires_grad and not i.aux["x0"].requires_grad
        assert torch.allclose(i.fun, rosen(i.x)) and torch.equal(i.aux["x0"], i.x[0])
    assert infos[-1].n_fun_grad <= res.n_fun_grad
    assert torch.equal(res.aux["x0"], res.x[0]) and torch.allclose(res.fun, rosen(res.x))
    assert torch.allclose(infos[-1].x, res.x, atol=1e-4)
    assert torch.equal(infos[0].fun_start, rosen(x0))
    # The iterates were cloned for the callback: later iterations did not overwrite them.
    assert len({tuple(i.x.tolist()) for i in infos}) > 1


@needs_torchmin
def test_callback_stops_and_reports_the_stopping_point():
    seen = []

    def callback(info):
        seen.append(info)
        return info.iteration == 2

    res = pzt.minimize(rosen, torch.tensor([-1.2, 1.0], dtype=torch.float64), "bfgs", callback=callback)
    assert len(seen) == res.n_iter == 3
    assert not res.converged and "callback" in res.message
    assert torch.equal(res.x, seen[-1].x) and torch.allclose(res.fun, rosen(res.x))


@needs_torchmin
def test_rejected_trust_region_step_is_not_accepted():
    infos = []
    pzt.minimize(rosen, torch.tensor([-1.2, 1.0], dtype=torch.float64), "trust-exact", callback=infos.append)
    rejected = [i for i in infos if not i.accepted]
    assert rejected  # this start has rejected steps
    for a, b in itertools.pairwise(infos):
        if not b.accepted:
            assert torch.equal(a.x, b.x)


@needs_torchmin
def test_x0_is_not_modified_or_aliased():
    x0 = torch.tensor([-1.2, 1.0], dtype=torch.float64)
    keep = x0.clone()
    points = []
    res = pzt.minimize(lambda x: (points.append(x), rosen(x))[1], x0, "bfgs")
    assert torch.equal(x0, keep)
    assert res.x.data_ptr() != x0.data_ptr()
    assert all(p.data_ptr() != x0.data_ptr() for p in points)


@needs_torchmin
def test_float32():
    x0 = torch.tensor([-1.2, 1.0])
    res = pzt.minimize(rosen, x0, "l-bfgs", options={"gtol": 1e-3, "xtol": 1e-6})
    assert res.x.dtype == torch.float32 and res.fun.dtype == torch.float32
    assert torch.allclose(res.x, torch.ones(2), atol=1e-2)


@needs_torchmin
def test_x_of_any_shape():
    res = pzt.minimize(lambda x: ((x - 3.0) ** 2).sum(), torch.zeros(2, 3, dtype=torch.float64), "trust-exact")
    assert res.x.shape == (2, 3) and torch.allclose(res.x, torch.full((2, 3), 3.0, dtype=torch.float64))


@needs_torchmin
def test_direct_wrapper_supports_fixed_anchor_manifold():
    x0 = torch.zeros(3, dtype=torch.float64)
    result = pzt.minimize(rosen, x0, "trust-exact", manifold=piazzi.Euclidean())
    reference = pzt.minimize(rosen, x0, "trust-exact")
    assert result.converged and reference.converged
    torch.testing.assert_close(result.x, reference.x)


@needs_torchmin
def test_bad_arguments():
    x0 = torch.zeros(2, dtype=torch.float64)
    with pytest.raises(ValueError, match="method"):
        pzt.minimize(rosen, x0, "nelder-mead")
    with pytest.raises(ValueError, match="callback"):
        pzt.minimize(rosen, x0, options={"callback": print})
    with pytest.raises(TypeError, match="floating"):
        pzt.minimize(rosen, torch.zeros(2, dtype=torch.int64))
    assert pzt.minimize(rosen, x0, "L-BFGS").converged  # case insensitive
    options = {"max_iter": 3}
    pzt.minimize(rosen, x0, options=options)
    assert options == {"max_iter": 3}  # not modified


@needs_torchmin
def test_nonfinite_value_is_not_converged():
    res = pzt.minimize(lambda x: x.sum() * torch.nan, torch.ones(2, dtype=torch.float64), "l-bfgs")
    assert not res.converged


@needs_torchmin
def test_registered_in_minimize_methods():
    x0 = torch.tensor([-1.2, 1.0], dtype=torch.float64)
    res = piazzi.minimize(rosen, x0, method="torchmin-trust-exact", options={"gtol": 1e-8})
    ref = pzt.minimize(rosen, x0, "trust-exact", options={"gtol": 1e-8})
    assert torch.equal(res.x, ref.x) and res.n_fun_grad == ref.n_fun_grad
    assert {f"torchmin-{m}" for m in pzt.METHODS} <= set(piazzi.MINIMIZE_METHODS)
    chart = piazzi.minimize(
        rosen, x0, method="torchmin-trust-exact", manifold=piazzi.Euclidean(), options={"gtol": 1e-8}
    )
    torch.testing.assert_close(chart.x, ref.x)


@needs_torchmin
def test_entropy_matches_native_value():
    x0 = torch.zeros(3, dtype=torch.float64)
    res = pzt.minimize(entropy, x0, "trust-exact")
    ref = piazzi.minimize(entropy, x0, options={"max_iter": 2000, "step_tol": 1e-10})
    assert res.fun.item() == pytest.approx(ref.fun.item(), abs=1e-8)


@needs_torchmin
def test_trust_krylov_upstream_failure():
    """torchmin's trust-krylov raises when its Lanczos process breaks down; piazzi does not hide it."""
    with pytest.raises(RuntimeError, match="reducible"):
        pzt.minimize(rosen, torch.tensor([-1.2, 1.0], dtype=torch.float64), "trust-krylov")


@needs_torchmin
@pytest.mark.parametrize("method", ["bfgs", "l-bfgs", "newton-exact"])
def test_xtol_stall_at_a_large_gradient_is_not_converged(method):
    options = {"xtol": 0.5}  # torchmin then reports success after a step or a decrease below 0.5
    res = pzt.minimize(rosen, torch.tensor([-1.2, 1.0], dtype=torch.float64), method, options=options)
    assert res.raw.success and res.raw.grad.abs().max() > 1e-2
    assert not res.converged and "not a minimiser" in res.message


@needs_torchmin
@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("scale", [1e-5, 1e-7, 1e-9])
def test_converged_scale_invariant(scale, method):
    """In small units the gradient is below torchmin's absolute gtol everywhere: it stops far from the minimiser (0.2.0
    can stop at x0) and reports success, which piazzi passed on."""
    x0 = torch.tensor([-1.2, 1.0], dtype=torch.float64)
    res = pzt.minimize(lambda x: scale * rosen(x), x0, method)
    if (res.x - 1).abs().max() > 0.1:
        assert not res.converged
        assert not res.raw.success or "not a minimiser" in res.message


@needs_torchmin
@pytest.mark.parametrize("method", ["bfgs", "cg", "trust-exact"])
def test_a_small_gradient_at_the_start_converges(method):
    """At a minimiser from the start, the gradient cannot fall to a fraction of its first value: torchmin's default
    counts where the gradient is small for the loss, in any units, a gtol of the user's always, and so does a zero."""

    def fun(x, scale=1.0, offset=1.0):
        return scale * (0.5 * (x - 3).square().sum() + offset)

    near = torch.full((2,), 3 + 1e-6, dtype=torch.float64)
    for scale in (1.0, 1e-3):
        res = pzt.minimize(lambda x, scale=scale: fun(x, scale), near, method)
        assert res.converged == res.raw.success, res.message  # BFGS of 0.1.x fails there: too small a descent
    res = pzt.minimize(lambda x: fun(x, offset=0.0), near, method, options={"gtol": 1e-5})
    assert res.converged == res.raw.success, res.message
    res = pzt.minimize(lambda x: fun(x, offset=0.0), torch.full_like(near, 3.0), method, options={"gtol": 1e-5})
    assert res.converged == res.raw.success


@needs_torchmin
@pytest.mark.parametrize("method", ["newton-cg", "newton-exact"])
def test_the_newton_methods_accept_gtol(method):
    """torchmin's Newton methods have no gtol (they raised TypeError), but piazzi's check of the gradient needs one for
    a run that starts next to a minimiser where the loss is 0. It does not stop the run, and options is not changed."""

    def fun(x):
        return (x - 1).pow(4).sum()

    near = torch.full((2,), 1 + 1e-5, dtype=torch.float64)
    res = pzt.minimize(fun, near, method)
    assert res.raw.success and not res.converged and "not a minimiser" in res.message
    options = {"gtol": 1e-10}
    given = pzt.minimize(fun, near, method, options=options)
    assert given.converged, given.message
    assert options == {"gtol": 1e-10}
    assert given.n_iter == res.n_iter and torch.equal(given.x, res.x)
    assert not pzt.minimize(fun, near, method, options={"gtol": 1e-30}).converged


@needs_torchmin
@pytest.mark.parametrize("method", METHODS)
def test_the_results_are_ordinary_tensors(method):
    """torchmin 0.2.0 evaluates the objective inside torch.func transforms: result.fun and info.fun_start were
    their wrappers, which have no storage and cannot be copied or saved."""
    infos = []
    res = pzt.minimize(
        lambda x: (rosen(x), {"r": 2 * x}),
        torch.tensor([-1.2, 1.0], dtype=torch.float64),
        method,
        has_aux=True,
        callback=infos.append,
    )
    for result in (res, infos[0], infos[-1]):
        for t in (result.x, result.fun, result.aux["r"]):
            assert torch.equal(copy.deepcopy(t), t) and t.data_ptr() != 0
    assert torch.equal(copy.deepcopy(infos[-1].fun_start), infos[-1].fun_start)


@needs_torchmin
@pytest.mark.parametrize("method", ["newton-exact", "trust-exact"])
def test_forward_mode_hessians(method):
    if tuple(map(int, version("pytorch-minimize").split(".")[:2])) < (0, 2):
        pytest.skip("hess_mode is new in pytorch-minimize 0.2.0")
    x0 = torch.tensor([-1.2, 1.0], dtype=torch.float64)
    res = pzt.minimize(rosen, x0, method, options={"hess_mode": "jacfwd"})
    assert res.converged and torch.allclose(res.x, torch.ones_like(x0), atol=1e-4)
    assert res.n_fun_grad == res.raw.nfev


@needs_torchmin
def test_callback_stop_without_a_recorded_evaluation_evaluates_again(monkeypatch):
    from piazzi.torchmin import _minimize

    monkeypatch.setattr(_minimize, "_HISTORY", 0)  # every lookup misses
    res = pzt.minimize(
        rosen, torch.tensor([-1.2, 1.0], dtype=torch.float64), "bfgs", callback=lambda info: info.iteration == 1
    )
    assert torch.isfinite(res.fun) and torch.allclose(res.fun, rosen(res.x))
    assert res.n_fun_grad == res.raw.nfev + 1


@needs_torchmin
def test_aux_is_not_shared_between_callback_and_result():
    seen = []

    def callback(info):
        seen.append(info.aux["r"])
        info.aux["r"].zero_()  # a callback is free to scribble on what it is handed

    res = pzt.minimize(
        lambda x: (rosen(x), {"r": x.detach() * 1.0}),
        torch.tensor([-1.2, 1.0], dtype=torch.float64),
        "bfgs",
        has_aux=True,
        callback=callback,
    )
    assert torch.equal(res.aux["r"], res.x) and res.aux["r"].abs().sum() > 0


@needs_torchmin
def test_namedtuple_aux_keeps_its_type():
    aux_type = namedtuple("Aux", "point loss")
    seen = []
    res = pzt.minimize(
        lambda x: (rosen(x), aux_type(x, rosen(x))),
        torch.tensor([-1.2, 1.0], dtype=torch.float64),
        "bfgs",
        has_aux=True,
        callback=lambda info: seen.append(info.aux),
    )
    assert seen and all(isinstance(aux, aux_type) for aux in seen)
    assert isinstance(res.aux, aux_type) and torch.equal(res.aux.point, res.x)
    assert not res.aux.point.requires_grad and not res.aux.loss.requires_grad
