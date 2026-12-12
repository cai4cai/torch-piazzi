"""Batched least squares: each problem runs its own solver, evaluated with the others in batched calls.

Several cases are ported from PR 181 (``least_squares_batched`` as a vectorised Levenberg-Marquardt, by Marshall-mk
and aymuos15), rewritten for batched callables and checked against the single-problem solver, which the batched runs
share their rules with.
"""

import inspect

import pytest
import torch

import piazzi
from piazzi._dogleg import dogleg_requests
from piazzi._gauss_newton import gauss_newton_requests
from piazzi._trf import trf_requests

D = torch.float64
METHODS = ["lm", "gn", "dogleg", "trf"]
NO_MAX_STEP = ("dogleg", "trf")  # methods without max_step
SCALABLE = ["lm", "gn", "dogleg"]  # methods that take x_scale


def exponential(p, t, y):
    return p[:, :1] * torch.exp(-p[:, 1:] * t) - y


def exponential_jac(p, t, y):
    decay = torch.exp(-p[:, 1:] * t)
    return torch.stack((decay, -p[:, :1] * t * decay), dim=-1)


def exponential_batch(B, dtype=D, noise=0.01, seed=0):
    gen = torch.Generator().manual_seed(seed)
    t = torch.linspace(0, 2, 24, dtype=dtype).expand(B, -1)
    true = torch.stack([1 + torch.rand(B, generator=gen, dtype=dtype), 0.5 + torch.rand(B, generator=gen, dtype=dtype)])
    y = true[0][:, None] * torch.exp(-true[1][:, None] * t) + noise * torch.randn(B, 24, generator=gen, dtype=dtype)
    return torch.ones(B, 2, dtype=dtype), (t, y)


def alone(fun, x0, args, jac=None, **options):
    """Each problem solved by itself with the single-problem solver, on the same batched function (one row)."""
    out = []
    for i in range(len(x0)):
        rows = tuple(a[i : i + 1] for a in args)
        out.append(
            piazzi.least_squares(
                lambda p, rows=rows: fun(p[None], *rows)[0],
                x0[i],
                jac=None if jac is None else (lambda p, rows=rows: jac(p[None], *rows)[0]),
                **options,
            )
        )
    return out


def exponential_system(p, t, y):
    r, J = exponential(p, t, y), exponential_jac(p, t, y)
    return 0.5 * (r * r).sum(-1), (J.mT @ r[..., None])[..., 0], J.mT @ J


def exponential_value(p, t, y):
    r = exponential(p, t, y)
    return 0.5 * (r * r).sum(-1)


def alone_system(system, x0, args, value_fun=None, bounds=None, **options):
    """Each problem solved by itself with least_squares_system, on the same batched functions (one row)."""
    out = []
    for i in range(len(x0)):
        rows = tuple(a[i : i + 1] for a in args)
        if bounds is not None:
            options["bounds"] = tuple(b[i] if b.dim() == x0.dim() else b for b in bounds)
        out.append(
            piazzi.least_squares_system(
                lambda p, rows=rows: tuple(o[0] for o in system(p[None], *rows)),
                x0[i],
                value_fun=None if value_fun is None else (lambda p, rows=rows: value_fun(p[None], *rows)[0]),
                **options,
            )
        )
    return out


def path(res):
    return res.n_iter, res.n_system, res.n_fun, res.converged, res.message


@pytest.mark.parametrize("method", METHODS)
def test_each_problem_follows_its_single_problem_path(method):
    """Every problem of a batch takes the same iterations, evaluations and stopping verdict as alone, to the same
    point, bit for bit, when the batched functions compute each row as a call of one row does (here, on the CPU)."""
    x0, args = exponential_batch(64)
    x0[3] = torch.tensor([100.0, 10.0], dtype=D)  # a far start, with rejected trials
    options = {"method": method, "max_iter": 200, **({} if method in NO_MAX_STEP else {"max_step": 10.0})}
    res = piazzi.least_squares_system_batched(exponential_system, x0, args=args, value_fun=exponential_value, **options)
    singles = alone_system(exponential_system, x0, args, exponential_value, **options)
    assert [path(res.row(i)) for i in range(64)] == [path(s) for s in singles]
    torch.testing.assert_close(res.x, torch.stack([s.x for s in singles]), rtol=0, atol=0)
    torch.testing.assert_close(res.fun, torch.stack([s.fun for s in singles]), rtol=0, atol=0)
    assert res.converged.all() and len(set(res.n_iter.tolist())) > 1  # the problems stop at different times
    assert res.n_fun.sum() > 0


@pytest.mark.parametrize("method", METHODS)
def test_least_squares_rows_match_least_squares(method):
    """least_squares_batched forms the loss and normal equations of a call with batched reductions, which may round
    differently from least_squares in the last bits: the results agree to rounding."""
    x0, args = exponential_batch(32)
    res = piazzi.least_squares_batched(exponential, x0, args=args, jac=exponential_jac, method=method)
    singles = alone(exponential, x0, args, exponential_jac, method=method)
    torch.testing.assert_close(res.x, torch.stack([s.x for s in singles]), rtol=0, atol=1e-8)
    torch.testing.assert_close(res.fun, torch.stack([s.fun for s in singles]), rtol=1e-12, atol=0)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("damping", ["identity", "marquardt"])
def test_batched_exponential_fits_match_independent_solves(dtype, damping):
    expected = torch.tensor([[2.5, 1.3], [1.2, 0.7], [3.0, 2.2]], dtype=dtype)
    t = torch.linspace(0, 3, 32, dtype=dtype).expand(3, -1)
    y = expected[:, :1] * torch.exp(-expected[:, 1:] * t)
    x = torch.tensor([[2.5, 1.3], [1.0, 0.5], [1.0, 0.5]], dtype=dtype)
    result = piazzi.least_squares_batched(exponential, x, jac=exponential_jac, args=(t, y), damping=damping)
    singles = alone(exponential, x, (t, y), exponential_jac, damping=damping)
    assert result.converged.all() and all(s.converged for s in singles)
    assert (result.n_iter[0].item(), result.n_system[0].item(), result.n_fun[0].item()) == (0, 1, 0)  # starts there
    tol = 2e-5 if dtype == torch.float32 else 1e-6
    torch.testing.assert_close(result.x, torch.stack([s.x for s in singles]), atol=tol, rtol=0)
    torch.testing.assert_close(result.x, expected, atol=tol, rtol=0)


def test_results_follow_the_problems_when_the_batch_is_shuffled_or_split():
    x0, (t, y) = exponential_batch(48)
    x0 = x0 + 0.3 * torch.randn(x0.shape, generator=torch.Generator().manual_seed(1), dtype=D)
    res = piazzi.least_squares_batched(exponential, x0, args=(t, y), jac=exponential_jac)
    order = torch.randperm(48, generator=torch.Generator().manual_seed(2))
    shuffled = piazzi.least_squares_batched(
        exponential, x0[order], args=(t[order], y[order]), jac=exponential_jac, max_batch=5
    )
    torch.testing.assert_close(shuffled.x, res.x[order], rtol=0, atol=0)
    for name in ("n_iter", "n_system", "n_fun", "converged"):
        assert torch.equal(getattr(shuffled, name), getattr(res, name)[order]), name
    assert shuffled.message == [res.message[i] for i in order.tolist()]


@pytest.mark.parametrize("method", METHODS)
def test_a_finished_problem_is_never_evaluated_again(method):
    """The user's function, instrumented by row ID (passed in args), is asked for exactly the evaluations that each
    problem counts: rows of calls are only those of unfinished problems."""
    x0, (t, y) = exponential_batch(16)
    x0[3] = torch.tensor([100.0, 10.0], dtype=D)  # a far start, with rejected trials
    calls = {"system": torch.zeros(16, dtype=torch.long), "value": torch.zeros(16, dtype=torch.long)}

    def system(p, t, y, ids):
        calls["system"][ids] += 1
        r, J = exponential(p, t, y), exponential_jac(p, t, y)
        return 0.5 * (r * r).sum(-1), (J.mT @ r[..., None])[..., 0], J.mT @ J

    def value(p, t, y, ids):
        calls["value"][ids] += 1
        r = exponential(p, t, y)
        return 0.5 * (r * r).sum(-1)

    res = piazzi.least_squares_system_batched(
        system,
        x0,
        args=(t, y, torch.arange(16)),
        value_fun=value,
        method=method,
        max_iter=200,
        **({} if method in NO_MAX_STEP else {"max_step": 10.0}),
    )
    assert torch.equal(calls["system"], res.n_system)
    assert torch.equal(calls["value"], res.n_fun)
    assert res.n_fun.sum() > 0 and len(set(res.n_iter.tolist())) > 1


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_rejected_nonfinite_trials_do_not_affect_other_rows(dtype):
    x0 = torch.zeros(3, 1, dtype=dtype)
    targets = torch.tensor([[0.25], [2.0], [0.0]], dtype=dtype)
    limits = torch.tensor([[1.0], [0.1], [1.0]], dtype=dtype)

    def residual(x, target, limit):
        return torch.where(x.abs() < limit, x - target, torch.nan)

    def jacobian(x, target, limit):
        return x.new_ones(len(x), 1, 1)

    options = {"max_step": torch.inf, "max_rejections": 2}
    args = (targets, limits)
    result = piazzi.least_squares_batched(residual, x0, jac=jacobian, args=args, **options)
    singles = alone(residual, x0, args, jacobian, **options)
    assert result.converged.tolist() == [True, False, True]
    assert result.message[1] == "too many rejected steps in a row"
    assert result.x[1].item() == 0
    assert [path(result.row(i)) for i in range(3)] == [path(s) for s in singles]
    assert result.n_fun_grad.tolist() == [0, 0, 0]


def test_invalid_start_and_singular_row_have_independent_status():
    x0 = torch.tensor([[torch.nan], [1.0], [1.0], [0.0]])
    slopes = torch.tensor([[1.0], [0.0], [1.0], [torch.nan]])

    def residual(x, slope):
        return slope * x - 2

    def jacobian(x, slope):
        return slope[:, :, None]

    result = piazzi.least_squares_batched(residual, x0, jac=jacobian, args=(slopes,))
    singles = alone(residual, x0, (slopes,), jacobian)
    assert result.converged.tolist() == [s.converged for s in singles] == [False, True, True, False]
    assert result.message == [s.message for s in singles]
    assert result.x[2].item() == pytest.approx(2.0)


def test_a_failed_solve_in_one_row_leaves_the_others_as_alone():
    """A singular system (no initial damping, a zero Jacobian column) in one row: its solve fails, its damping rises
    and it converges, while the other rows take their single-problem paths."""
    A = torch.tensor([[[1.0, 0.0], [0.0, 0.0]], [[1.0, 0.0], [0.0, 1.0]], [[2.0, 1.0], [1.0, 3.0]]], dtype=D)
    y = torch.tensor([[2.0, 0.0], [1.0, 2.0], [1.0, 1.0]], dtype=D)

    def residual(x, A, y):
        return (A @ x[..., None])[..., 0] - y

    def jacobian(x, A, y):
        return A

    x0 = torch.zeros(3, 2, dtype=D)
    result = piazzi.least_squares_batched(residual, x0, jac=jacobian, args=(A, y), tau=0.0)
    singles = alone(residual, x0, (A, y), jacobian, tau=0.0)
    assert result.converged.all(), result.message
    assert [path(result.row(i)) for i in range(3)] == [path(s) for s in singles]
    assert result.n_iter[0] > result.n_iter[1]  # the singular row rejected its failed solves


def test_rows_with_different_loss_scales_use_relative_damping():
    targets = torch.full((3, 1), 0.5)
    scales = torch.tensor([[1e-9], [1.0], [1e9]])
    result = piazzi.least_squares_batched(
        lambda x, target, scale: scale * (x - target),
        torch.zeros_like(targets),
        jac=lambda x, target, scale: scale[:, :, None],
        args=(targets, scales),
    )
    assert result.converged.all(), result.message
    torch.testing.assert_close(result.x, targets)
    assert result.n_iter.unique().numel() == 1


def test_float32_noisy_fits_converge_as_alone():
    """At a float32 minimiser with nonzero residuals, rounding noise keeps the Gauss-Newton step above step_tol; the
    batched rows stop converged, as least_squares does (PR 181's regression test)."""
    gen = torch.Generator().manual_seed(0)
    B = 32
    t = torch.linspace(0, 4, 40).expand(B, -1)
    params = torch.stack(
        [1 + torch.rand(B, generator=gen), 0.5 + torch.rand(B, generator=gen), 0.1 * torch.rand(B, generator=gen)], -1
    )
    y = params[:, :1] * torch.exp(-params[:, 1:2] * t) + params[:, 2:] + 0.05 * torch.randn(B, 40, generator=gen)

    def residual(p, t, y):
        return p[:, :1] * torch.exp(-p[:, 1:2] * t) + p[:, 2:] - y

    x0 = torch.tensor([1.0, 1.0, 0.0]).repeat(B, 1)
    result = piazzi.least_squares_batched(residual, x0, args=(t, y))
    singles = alone(residual, x0, (t, y))
    assert all(s.converged for s in singles)
    assert result.converged.all(), result.message
    torch.testing.assert_close(result.fun, torch.stack([s.fun for s in singles]), rtol=1e-5, atol=0)


@pytest.mark.parametrize("method", METHODS)
def test_autodiff_jacobian_matches_the_analytic_one(method):
    x0, args = exponential_batch(32)
    auto = piazzi.least_squares_batched(exponential, x0, args=args, method=method)
    exact = piazzi.least_squares_batched(exponential, x0, args=args, jac=exponential_jac, method=method)
    assert auto.converged.all() and exact.converged.all()
    torch.testing.assert_close(auto.x, exact.x, rtol=0, atol=1e-12)
    assert torch.equal(auto.n_fun, exact.n_fun) and torch.equal(auto.n_system, exact.n_system)


@pytest.mark.parametrize("loss", ["soft_l1", "cauchy"])
@pytest.mark.parametrize("curvature", ["irls", "scipy"])
def test_robust_losses_match_least_squares(loss, curvature):
    x0, (t, y) = exponential_batch(8)
    y = y.clone()
    y[:, ::6] += 2.0  # outliers
    options = {"loss": loss, "f_scale": 0.1, "curvature": curvature}
    res = piazzi.least_squares_batched(exponential, x0, args=(t, y), jac=exponential_jac, **options)
    singles = alone(exponential, x0, (t, y), exponential_jac, **options)
    torch.testing.assert_close(res.x, torch.stack([s.x for s in singles]), rtol=0, atol=1e-10)
    torch.testing.assert_close(res.fun, torch.stack([s.fun for s in singles]), rtol=1e-12, atol=0)


def test_aux_is_returned_per_problem():
    x0, (t, y) = exponential_batch(4)

    def residual(p, t, y):
        r = exponential(p, t, y)
        return r, {"max": r.abs().amax(-1), "label": "fit"}

    res = piazzi.least_squares_batched(residual, x0, args=(t, y), has_aux=True)
    assert len(res.aux) == 4 and all(a["label"] == "fit" and a["max"].shape == () for a in res.aux)
    torch.testing.assert_close(torch.stack([a["max"] for a in res.aux]), exponential(res.x, t, y).abs().amax(-1))


def test_registration_on_se3_with_autodiff():
    """Rigid registrations of point sets, one per problem, on SE(3): the autodiff Jacobian maps plus over the batch."""
    gen = torch.Generator().manual_seed(0)
    B = 6
    P = torch.randn(B, 20, 3, generator=gen, dtype=D)
    T_true = torch.stack([piazzi.se3_exp(0.5 * torch.randn(6, generator=gen, dtype=D)) for _ in range(B)])
    Q = P @ T_true[:, :3, :3].mT + T_true[:, None, :3, 3]

    def residual(T, P, Q):
        return P @ T[:, :3, :3].mT + T[:, None, :3, 3] - Q

    x0 = torch.eye(4, dtype=D).repeat(B, 1, 1)
    res = piazzi.least_squares_batched(residual, x0, args=(P, Q), manifold=piazzi.SE3())
    singles = alone(residual, x0, (P, Q), manifold=piazzi.SE3())
    assert res.converged.all(), res.message
    torch.testing.assert_close(res.x, T_true, rtol=0, atol=1e-9)
    assert [path(res.row(i))[:3] for i in range(B)] == [path(s)[:3] for s in singles]


@pytest.mark.parametrize("method", METHODS)
def test_bounds_shared_and_per_problem(method):
    x0, (t, y) = exponential_batch(6)
    x0[:, 1] = 0.5
    lb = torch.tensor([0.0, 0.0], dtype=D)
    ub = torch.tensor([[1.5, 10.0]], dtype=D).repeat(6, 1)
    ub[::2, 1] = 0.8  # some problems have a tighter bound on the rate
    options = {"bounds": (lb, ub), "method": method}
    res = piazzi.least_squares_system_batched(
        exponential_system, x0, args=(t, y), value_fun=exponential_value, **options
    )
    singles = alone_system(exponential_system, x0, (t, y), exponential_value, **options)
    assert [path(res.row(i)) for i in range(6)] == [path(s) for s in singles]
    torch.testing.assert_close(res.x, torch.stack([s.x for s in singles]), rtol=0, atol=0)
    assert bool((res.x <= ub).all()) and bool((res.x >= lb).all())
    # The tight bound is active (trf's iterates stay strictly inside the box: within rounding of it).
    on_bound = (res.x[::2, 1] - 0.8).abs() <= (1e-8 if method == "trf" else 0)
    assert bool(on_bound.any())


def test_callback_gets_each_problem_and_stops_it_alone():
    x0, (t, y) = exponential_batch(3)
    seen = []

    def callback(info):
        seen.append((info.problem, info.iteration))
        info.x.fill_(99.0)  # the callback's own copy
        return info.problem == 1 and info.iteration == 1

    before = x0.clone()
    res = piazzi.least_squares_batched(exponential, x0, args=(t, y), jac=exponential_jac, callback=callback)
    assert res.message[1] == "stopped by callback" and res.n_iter[1].item() == 2
    assert res.converged[0] and res.converged[2]
    assert torch.equal(x0, before) and not bool((res.x == 99.0).any())
    for i in range(3):  # each problem's own iterations, in order
        assert [it for j, it in seen if j == i] == list(range(res.n_iter[i].item()))


def test_value_only_trials_use_value_fun():
    x0, (t, y) = exponential_batch(8)
    x0[0] = torch.tensor([100.0, 10.0], dtype=D)
    res = piazzi.least_squares_batched(exponential, x0, args=(t, y), jac=exponential_jac, method="dogleg")
    assert res.n_fun[0] > 0  # rejected trials: residuals only
    assert torch.equal(res.n_fun_grad, torch.zeros(8, dtype=torch.long))


def test_result_rows_are_optimize_results():
    x0, args = exponential_batch(3)
    res = piazzi.least_squares_batched(exponential, x0, args=args)
    assert len(res) == 3
    row = res.row(2)
    assert isinstance(row, piazzi.OptimizeResult) and row.converged and row.message == res.message[2]
    assert row.recorded_best_fun is not None and row.recorded_best_fun <= row.fun


def test_invalid_arguments():
    x0, (t, y) = exponential_batch(3)
    with pytest.raises(TypeError, match="args must hold tensors"):
        piazzi.least_squares_batched(exponential, x0, args=(t, 1.0))
    with pytest.raises(ValueError, match="leading dimension of size 3"):
        piazzi.least_squares_batched(exponential, x0, args=(t[:2], y))
    with pytest.raises(ValueError, match="method must be one of"):
        piazzi.least_squares_batched(exponential, x0, args=(t, y), method="dogbox")
    with pytest.raises(ValueError, match="x_scale is not supported by method='trf'"):
        piazzi.least_squares_batched(exponential, x0, args=(t, y), method="trf", x_scale=2.0)
    with pytest.raises(ValueError, match="verbose must be"):
        piazzi.least_squares_batched(exponential, x0, args=(t, y), verbose=-1)
    with pytest.raises(ValueError, match="x_scale='jac' is not supported in a batched run"):
        piazzi.least_squares_batched(exponential, x0, args=(t, y), x_scale="jac")
    with pytest.raises(ValueError, match=r"a scale per problem needs \(3, n\)"):
        piazzi.least_squares_batched(exponential, x0, args=(t, y), x_scale=torch.ones(2, 2, dtype=D))
    with pytest.raises(ValueError, match="jac must return Jacobians of shape"):
        piazzi.least_squares_batched(exponential, x0, args=(t, y), jac=lambda p, t, y: exponential_jac(p, t, y)[0])
    with pytest.raises(ValueError, match="must return loss of shape"):
        piazzi.least_squares_system_batched(lambda x: (x.sum(), x, x), x0)
    with pytest.raises(ValueError, match="at least one problem"):
        piazzi.least_squares_batched(exponential, x0[:0], args=(t[:0], y[:0]))
    with pytest.raises(ValueError, match="max_batch"):
        piazzi.least_squares_batched(exponential, x0, args=(t, y), max_batch=0)


@pytest.mark.parametrize(
    ("public", "requests"),
    [(piazzi.gauss_newton, gauss_newton_requests), (piazzi.dogleg, dogleg_requests), (piazzi.trf, trf_requests)],
)
def test_the_request_generators_take_the_arguments_of_the_solvers(public, requests):
    """The batched runs call the generators with the solvers' keyword arguments: their signatures must not drift."""
    a, b = inspect.signature(public), inspect.signature(requests)
    assert list(a.parameters.values()) == list(b.parameters.values())


def test_a_system_that_reuses_its_output_buffers_does_not_change_kept_losses():
    """A fused system may write into the same output tensors at every call (AGENTS.md): the losses that the problems
    keep across calls are copies, as g and H are."""
    x0, args = exponential_batch(8)
    x0[3] = torch.tensor([100.0, 10.0], dtype=D)
    buffers = {}

    def reuse(name, value):
        if name not in buffers or buffers[name].shape != value.shape:
            buffers[name] = torch.empty_like(value)
        return buffers[name].copy_(value)

    def system(p, t, y):
        loss, g, H = exponential_system(p, t, y)
        return reuse("loss", loss), reuse("g", g), reuse("H", H)

    def value(p, t, y):
        return reuse("value", exponential_value(p, t, y))

    options = {"max_iter": 200, "max_step": 10.0}
    res = piazzi.least_squares_system_batched(system, x0, args=args, value_fun=value, **options)
    fresh = piazzi.least_squares_system_batched(
        exponential_system, x0, args=args, value_fun=exponential_value, **options
    )
    assert [path(res.row(i)) for i in range(8)] == [path(fresh.row(i)) for i in range(8)]
    torch.testing.assert_close(res.fun, fresh.fun, rtol=0, atol=0)


def test_replies_do_not_alias_the_user_outputs():
    """The losses sent to the problems are copies: a value_fun (or system) that writes into the same output buffer at
    the next call must not change a loss a problem keeps, such as a rejected trial's, reused for a repeated point."""
    from piazzi._batched import _system_replies, _value_replies

    values = torch.tensor([1.0, 2.0, 3.0], dtype=D)
    replies = _value_replies(values, 3)
    loss, g, H = values.clone(), torch.ones(3, 2, dtype=D), torch.ones(3, 2, 2, dtype=D)
    system = _system_replies((loss, g, H), 3, False, "cpu", D)
    values.fill_(99.0)
    loss.fill_(99.0)
    assert [r.item() for r in replies] == [1.0, 2.0, 3.0]
    assert [r[0].item() for r in system] == [1.0, 2.0, 3.0]


def test_print_progress_works_as_a_batched_callback(capsys):
    x0, args = exponential_batch(2)
    res = piazzi.least_squares_batched(exponential, x0, args=args, callback=piazzi.print_progress())
    assert res.converged.all()
    lines = capsys.readouterr().out.splitlines()
    assert lines[0].split()[:2] == ["problem", "iter"] and sum("problem" in line for line in lines) == 1
    rows = [line.split() for line in lines[1:]]
    assert len(rows) == int(res.n_iter.sum())
    for i in range(2):  # each problem's own iterations, in order, with its own counts at the end
        mine = [r for r in rows if r[0] == str(i)]
        assert [int(r[1]) for r in mine] == list(range(int(res.n_iter[i])))
        assert int(mine[-1][-1]) == int(res.n_system[i])


@pytest.mark.parametrize("verbose", [True, 2])
def test_verbose_prints_each_problem_before_the_callback(capsys, verbose):
    x0, args = exponential_batch(3)
    order = []

    def callback(info):
        order.append("callback")
        return info.problem == 2 and info.iteration == 0

    res = piazzi.least_squares_batched(exponential, x0, args=args, verbose=verbose, callback=callback)
    lines = capsys.readouterr().out.splitlines()
    assert lines[0].split()[0] == "problem" and sum("problem" in line for line in lines) == 1
    every = 1 if verbose is True else verbose
    expected = sum(len(range(0, int(n), every)) for n in res.n_iter)
    assert len(lines) - 1 == expected
    assert res.message[2] == "stopped by callback"  # the callback still runs, after the printer, and still stops


def test_print_progress_reprints_its_header_for_a_new_batched_run(capsys):
    x0, args = exponential_batch(2)
    printer = piazzi.print_progress()
    piazzi.least_squares_batched(exponential, x0, args=args, callback=printer)
    piazzi.least_squares_batched(exponential, x0, args=args, callback=printer)
    assert sum(line.split()[0] == "problem" for line in capsys.readouterr().out.splitlines()) == 2


X_SCALES = {
    "float": lambda B: 0.5,
    "shared": lambda B: torch.tensor([2.0, 0.25], dtype=D),
    "per-problem": lambda B: torch.linspace(0.5, 4.0, 2 * B, dtype=D).reshape(B, 2),
}


@pytest.mark.parametrize("method", SCALABLE)
@pytest.mark.parametrize("kind", list(X_SCALES))
def test_x_scale_gives_each_problem_its_single_problem_path(method, kind):
    """Each problem runs in its own scaled coordinates, exactly as least_squares_system with that problem's x_scale."""
    x0, args = exponential_batch(12)
    x0[3] = torch.tensor([100.0, 10.0], dtype=D)
    x_scale = X_SCALES[kind](12)
    options = {"method": method, "max_iter": 200, **({} if method in NO_MAX_STEP else {"max_step": 10.0})}
    res = piazzi.least_squares_system_batched(
        exponential_system, x0, args=args, value_fun=exponential_value, x_scale=x_scale, **options
    )
    singles = []
    for i in range(12):
        rows = tuple(a[i : i + 1] for a in args)
        scale = x_scale[i] if kind == "per-problem" else x_scale
        singles.append(
            piazzi.least_squares_system(
                lambda p, rows=rows: tuple(o[0] for o in exponential_system(p[None], *rows)),
                x0[i],
                value_fun=lambda p, rows=rows: exponential_value(p[None], *rows)[0],
                x_scale=scale,
                **options,
            )
        )
    assert [path(res.row(i)) for i in range(12)] == [path(s) for s in singles]
    torch.testing.assert_close(res.x, torch.stack([s.x for s in singles]), rtol=0, atol=0)
    unscaled = piazzi.least_squares_system_batched(
        exponential_system, x0, args=args, value_fun=exponential_value, **options
    )
    assert [path(res.row(i)) for i in range(12)] != [path(unscaled.row(i)) for i in range(12)]  # the scale acts


@pytest.mark.parametrize("method", SCALABLE)
def test_x_scale_with_bounds(method):
    x0, (t, y) = exponential_batch(6)
    x0[:, 1] = 0.5
    bounds = (torch.tensor([0.0, 0.0], dtype=D), torch.tensor([1.5, 0.8], dtype=D))
    options = {"method": method, "bounds": bounds}
    x_scale = torch.tensor([[1.0, 0.5]] * 3 + [[4.0, 2.0]] * 3, dtype=D)
    res = piazzi.least_squares_system_batched(
        exponential_system, x0, args=(t, y), value_fun=exponential_value, x_scale=x_scale, **options
    )
    for i in range(6):
        rows = (t[i : i + 1], y[i : i + 1])
        single = piazzi.least_squares_system(
            lambda p, rows=rows: tuple(o[0] for o in exponential_system(p[None], *rows)),
            x0[i],
            value_fun=lambda p, rows=rows: exponential_value(p[None], *rows)[0],
            x_scale=x_scale[i],
            **options,
        )
        assert path(res.row(i)) == path(single)
        torch.testing.assert_close(res.x[i], single.x, rtol=0, atol=0)


@pytest.mark.parametrize("method", SCALABLE)
def test_least_squares_batched_x_scale_matches_least_squares(method):
    """With autodiff, the batched run rescales the Jacobian in x, as least_squares does with jac: same to rounding."""
    x0, args = exponential_batch(16)
    x_scale = torch.tensor([3.0, 0.2], dtype=D)
    res = piazzi.least_squares_batched(exponential, x0, args=args, x_scale=x_scale, method=method)
    singles = alone(exponential, x0, args, exponential_jac, x_scale=x_scale, method=method)
    # Including dogleg's row 1, which stalls at its minimiser alone too: the loss rounds by more than its noise bound.
    assert res.converged.tolist() == [s.converged for s in singles]
    torch.testing.assert_close(res.x, torch.stack([s.x for s in singles]), rtol=0, atol=1e-8)
