"""The vectorised phases of the batched least-squares methods with the options that a single run has.

Bounds, every step of dog-leg and of ``trf``, scales per problem, an auxiliary output, a callback and ``verbose``,
against the problems' generators (``vectorised=False``). The fits have four parameters, on which a single run's products
(``torch.dot``, ``H @ v``, one linear solve) round differently from a batch's: the ``same_rounding`` fixture gives
single runs the batch's kernels, and every problem must then take its generator's path bit for bit. A rule that differs
shows as another path, and rounding cannot hide it or be mistaken for one.
"""

import collections
import itertools
import math

import pytest
import torch
from test_batched_least_squares import path

import piazzi
import piazzi._trf

D = torch.float64
B = 12


@pytest.fixture
def same_rounding(monkeypatch):
    """Give the products and solves of single vectors the kernels that a batch of them uses."""
    matmul, solve = torch.Tensor.__matmul__, torch.linalg.solve

    def product(a, b):
        return matmul(a[None], b[None, :, None])[0, :, 0] if a.dim() == 2 and b.dim() == 1 else matmul(a, b)

    def batched_solve(A, b):
        d, info = torch.linalg.solve_ex(A[None].expand(2, -1, -1), b[None].expand(2, -1))
        return solve(A, b) if int(info[0]) else d[0]  # which raises

    monkeypatch.setattr(torch, "dot", lambda a, b: (a * b).sum(-1))
    monkeypatch.setattr(torch.Tensor, "__matmul__", product)
    monkeypatch.setattr(torch.linalg, "solve", batched_solve)


def one_by_one(function):
    """``function`` of a batch, computed row by row: a row's rounding does not depend on its neighbours."""

    def rows(x, *args):
        out = [function(x[i : i + 1], *(a[i : i + 1] for a in args)) for i in range(len(x))]
        return tuple(map(torch.cat, zip(*out, strict=True))) if isinstance(out[0], tuple) else torch.cat(out)

    return rows


def residuals(x, t, y):
    return x[:, :1] * torch.exp(-x[:, 1:2] * t) + x[:, 2:3] * torch.exp(-x[:, 3:] * t) - y


@one_by_one
def value(x, t, y):
    return 0.5 * residuals(x, t, y).square().sum(-1)


@one_by_one
def system(x, t, y):
    one, two = torch.exp(-x[:, 1:2] * t), torch.exp(-x[:, 3:] * t)
    J = torch.stack([one, -t * x[:, :1] * one, two, -t * x[:, 2:3] * two], dim=-1)
    r = residuals(x, t, y)
    # Sums rather than matrix products, whose rounding can depend on where the operands lie in memory.
    g, H = (J * r[..., None]).sum(1), (J[..., :, None] * J[..., None, :]).sum(1)
    return 0.5 * r.square().sum(-1), g, H


def fits(dtype, noise, seed=0):
    """Fits of two exponentials: starts far from the solutions, the data, and the true parameters."""
    gen = torch.Generator().manual_seed(seed)

    def normal(*shape):
        return torch.randn(*shape, generator=gen, dtype=D)

    t = torch.linspace(0, 2, 25, dtype=D).expand(B, 25)
    true = torch.tensor([1.5, 0.7, 1.0, 3.0], dtype=D) * (1 + 0.3 * normal(B, 4))
    y = residuals(true, t, 0.0) + noise * normal(B, 25)
    x0 = true * (1 + 0.6 * normal(B, 4))
    return x0.to(dtype), (t.to(dtype), y.to(dtype)), true.to(dtype)


def limits(kind, true):
    """Bounds: shared, or each problem's own, with some active at the solution, infinite, or fixing a coordinate."""
    if kind is None:
        return None
    if kind == "shared":
        return 0.0, torch.tensor([2.0, 2.0, 2.0, 4.0], dtype=true.dtype)
    lb, ub = true - 0.3, true + 0.01
    lb[1::3, 0] = true[1::3, 0]
    ub[::2] = math.inf
    if kind == "fixed":  # which trf does not take
        lb[:, 2] = ub[:, 2] = true[:, 2]
        lb[5] = ub[5] = true[5]
    return lb, ub


def start(x0, bounds):
    if bounds is None:
        return x0
    lb, ub = (torch.as_tensor(b, dtype=x0.dtype).expand_as(x0) for b in bounds)
    return torch.minimum(torch.maximum(x0, lb), ub)


def same_runs(run):
    """The same results, bit for bit, from the generators and the phases; returns those of the phases."""
    a, b = run(False), run(True)
    assert [path(a.row(i)) for i in range(len(a))] == [path(b.row(i)) for i in range(len(b))]
    for field in ("x", "fun", "recorded_best_x", "recorded_best_fun"):
        torch.testing.assert_close(getattr(a, field), getattr(b, field), rtol=0, atol=0, equal_nan=True)
    return b


STEPS = [
    {"method": "lm"},
    {"method": "lm", "damping": "marquardt"},
    {"method": "lm", "tau": 1e-14, "max_step": 0.3},
    {"method": "gn"},
    {"method": "gn", "damping": "marquardt"},
    {"method": "gn", "line_search": "gll"},
    {"method": "gn", "gn_ridge": 0.1, "max_step": 0.5},
    {"method": "dogleg"},
    {"method": "dogleg", "damping": "marquardt", "first_trial": "value"},
    {"method": "dogleg", "dogleg_type": "subspace", "initial_radius": 0.1},
    {"method": "dogleg", "dogleg_type": "subspace", "damping": "marquardt"},
    {"method": "dogleg", "region": "box"},
    {"method": "dogleg", "region": "box", "initial_radius": 0.1, "first_trial": "system"},
    {"method": "trf", "tr_solver": "subspace"},
    {"method": "trf", "tr_solver": "subspace", "damping": "marquardt", "initial_radius": 0.1},
]


@pytest.mark.parametrize("bounds", [None, "shared", "fixed"])
@pytest.mark.parametrize("options", STEPS, ids=str)
def test_each_problem_takes_its_generators_path(options, bounds, same_rounding):
    kind = "own" if bounds == "fixed" and options["method"] == "trf" else bounds
    for seed, (dtype, noise, value_fun) in enumerate([(D, 0.02, value), (D, 0.0, None), (torch.float32, 0.02, value)]):
        x0, args, true = fits(dtype, noise, seed)
        box = limits(kind, true)
        x0 = start(x0, box)
        res = same_runs(
            lambda v, x0=x0, args=args, box=box, value_fun=value_fun: piazzi.least_squares_system_batched(
                system, x0, args=args, bounds=box, value_fun=value_fun, max_iter=30, vectorised=v, **options
            )
        )
        if box is not None:
            lb, ub = (torch.as_tensor(b, dtype=dtype).expand_as(res.x) for b in box)
            assert ((res.x >= lb) & (res.x <= ub)).all()
            assert kind != "fixed" or res.message[5] == "no free parameters"


@pytest.mark.parametrize("bounds", [None, "shared", "fixed"])
@pytest.mark.parametrize("scale", ["shared", "own"])
@pytest.mark.parametrize("options", [o for o in STEPS if o["method"] != "trf"][::2], ids=str)
def test_scales_shared_and_per_problem(options, scale, bounds, same_rounding):
    for dtype in (D, torch.float32):
        x0, args, true = fits(dtype, 0.02)
        box = limits(bounds, true)
        x0 = start(x0, box)
        x_scale = torch.tensor([1.0, 0.5, 2.0, 3.0], dtype=D)
        if scale == "own":
            x_scale = torch.exp(torch.randn(B, 4, generator=torch.Generator().manual_seed(1), dtype=D))
        settings = {"args": args, "bounds": box, "x_scale": x_scale, "value_fun": value, "max_iter": 30, **options}
        same_runs(
            lambda v, x0=x0, settings=settings: piazzi.least_squares_system_batched(
                system, x0, vectorised=v, **settings
            )
        )


def test_a_scale_per_problem_on_a_manifold():
    """Each step is scaled by the row of its problem before the retraction, whichever problems step together."""
    gen = torch.Generator().manual_seed(1)
    points = torch.randn(B, 10, 3, generator=gen, dtype=D)
    eye = torch.eye(4, dtype=D).expand(B, 4, 4).clone()
    T = piazzi.SE3().plus(eye.reshape(B, 16), 0.4 * torch.randn(B, 6, generator=gen, dtype=D)).reshape(B, 4, 4)
    moved = points @ T[:, :3, :3].mT + T[:, None, :3, 3]

    def registration(x, points, moved):
        pose = x.reshape(-1, 4, 4)
        return (points @ pose[:, :3, :3].mT + pose[:, None, :3, 3] - moved).reshape(len(x), -1)

    scale = torch.exp(torch.randn(B, 6, generator=gen, dtype=D))
    for method in ("lm", "gn", "dogleg"):
        a, b = (
            piazzi.least_squares_batched(
                registration,
                eye,
                args=(points, moved),
                manifold=piazzi.SE3(),
                x_scale=scale,
                method=method,
                vectorised=v,
            )
            for v in (False, True)
        )
        assert b.converged.all() and a.message == b.message and torch.equal(a.n_iter, b.n_iter)
        torch.testing.assert_close(b.x, T, atol=1e-7, rtol=0)
        torch.testing.assert_close(b.x, a.x, atol=1e-12, rtol=0)


@pytest.mark.parametrize("bounds", [None, "fixed"])
@pytest.mark.parametrize("options", STEPS, ids=str)
def test_the_evaluations_are_those_of_the_generators(options, bounds, same_rounding):
    """Each problem's evaluations, logged by its row: those that it counts, and those of its generator."""
    if options["method"] == "trf" and bounds is not None:
        bounds = "own"
    x0, args, true = fits(D, 0.02)
    box = limits(bounds, true)
    x0, ids, logs = start(x0, box), torch.arange(B), {}
    for vectorised in (False, True):
        log = logs[vectorised] = collections.Counter()

        def logged(kind, function, log=log):
            def call(x, t, y, ids):
                log.update((kind, i, tuple(point)) for i, point in zip(ids.tolist(), x.tolist(), strict=True))
                return function(x, t, y)

            return call

        res = piazzi.least_squares_system_batched(
            logged("system", system),
            x0,
            args=(*args, ids),
            value_fun=logged("value", value),
            bounds=box,
            max_iter=30,
            vectorised=vectorised,
            **options,
        )
        for kind, counts in (("system", res.n_system), ("value", res.n_fun)):
            rows = collections.Counter()
            for (k, i, _), n in log.items():
                rows[i] += n * (k == kind)
            assert [rows[i] for i in range(B)] == counts.tolist()
    assert logs[True] == logs[False]


def awkward(kind, x):
    """One problem's ``(loss, g, H)`` where solves fail, curvatures are not positive, or the loss has no value."""
    if kind == "indefinite":
        q = torch.tensor([1.0, -0.5, -0.1, 0.3], dtype=D)
        return (q * x**2 / 2 + x**4 / 4).sum(), q * x + x**3, torch.diag(q + 3 * x**2)
    if kind == "concave":
        return 1e-3 * x.sum(), torch.full_like(x, 1e-3), -torch.eye(4, dtype=D)
    if kind == "flat":
        return x.sum(), torch.ones_like(x), torch.zeros(4, 4, dtype=D)
    if kind == "rank":
        A = torch.tensor([[1.0, 2.0, 0.0, 1.0], [2.0, 4.0, 0.0, 1.0], [0.0, 0.0, 0.0, 1.0]], dtype=D)
        r = A @ x - torch.tensor([1.0, 3.0, 0.5], dtype=D)
        return 0.5 * (r * r).sum(), A.T @ r, A.T @ A
    f, near = 0.25 * (x**4).sum(), bool((x.abs() < 0.7).any())
    if kind == "wall":
        return f if not near else f * torch.nan, x**3, torch.diag(3 * x**2)
    assert kind == "model"  # of no value near the minimiser
    return f, x**3, torch.diag(3 * x**2) * (torch.nan if near else 1.0)


@pytest.mark.parametrize("bounded", [False, True], ids=["free", "bounded"])
@pytest.mark.parametrize("kind", ["indefinite", "concave", "flat", "rank", "wall", "model"])
@pytest.mark.parametrize(
    "options",
    [
        {"method": "lm"},
        {"method": "lm", "tau": 0.0},
        {"method": "lm", "tau": 0.0, "damping": "marquardt"},
        {"method": "gn"},
        {"method": "dogleg"},
        {"method": "dogleg", "dogleg_type": "subspace"},
        {"method": "dogleg", "region": "box"},
        {"method": "trf", "tr_solver": "subspace"},
    ],
    ids=str,
)
def test_awkward_models(options, kind, bounded, same_rounding):
    """Failed solves, steps uphill, and trials that only ``value_fun`` can evaluate."""
    x0 = 2 * torch.randn(12, 4, generator=torch.Generator().manual_seed(2), dtype=D)
    if kind in ("wall", "model"):
        x0 = x0.abs() + 0.8
    box = (x0 - torch.tensor([0.0, 0.5, 9.0, 1.0], dtype=D), x0 + 2.0) if bounded else None
    if bounded and options["method"] == "trf":
        box = (x0 - 0.5, x0 + 2.0)

    def system(x):
        return tuple(torch.stack(column) for column in zip(*(awkward(kind, row) for row in x), strict=True))

    def value_fun(x):
        return 0.25 * (x**4).sum(-1) if kind == "wall" else system(x)[0]

    for function in (None, value_fun):
        same_runs(
            lambda v, function=function: piazzi.least_squares_system_batched(
                system, x0, value_fun=function, bounds=box, max_iter=15, vectorised=v, **options
            )
        )


def test_a_failed_solve_with_bounds_raises_the_damping(same_rounding):
    """A singular model without damping, on and off a bound: the damping rises until the solve succeeds."""
    A = torch.tensor([[1.0, 2.0], [2.0, 4.0]], dtype=D)

    def system(x):
        r = x @ A.T - torch.tensor([1.0, 3.0], dtype=D)
        return 0.5 * (r * r).sum(-1), r @ A, (A.T @ A).expand(len(x), 2, 2)

    x0 = torch.linspace(0, 1, 16, dtype=D)[:, None].expand(16, 2).clone()
    res = same_runs(lambda v: piazzi.least_squares_system_batched(system, x0, bounds=(0.0, 1.0), tau=0.0, vectorised=v))
    assert res.converged.all()
    torch.testing.assert_close(res.x @ A[0], torch.full((16,), 1.4, dtype=D), atol=1e-6, rtol=0)


METHODS = [o for o in STEPS if set(o) <= {"method", "dogleg_type", "region", "tr_solver"}] + [
    {"method": "gn", "line_search": "gll"},
    {"method": "trf"},
]


@pytest.mark.parametrize("bounds", [None, "shared"])
@pytest.mark.parametrize("options", METHODS, ids=str)
def test_callbacks_see_the_iterations_of_the_generators(options, bounds, same_rounding):
    """Every iteration, accepted or not, with the same counts, losses, points and auxiliary outputs; ``True`` stops
    that problem alone. The callback writes into what it gets, which are its own copies."""
    x0, args, true = fits(D, 0.02)
    box = limits(bounds, true)
    x0, seen = start(x0, box), {}

    def with_aux(x, t, y):
        loss, g, H = system(x, t, y)
        return loss, g, H, {"double": 2 * loss, "name": "fit"}

    def run(vectorised):
        log = seen[vectorised] = collections.defaultdict(list)

        def callback(info):
            best = None if info.best_fun is None else info.best_fun.item()
            assert info.x.shape == (4,) and info.aux["double"].item() == 2 * info.fun.item()
            log[info.problem].append(
                (
                    (info.iteration, info.accepted, info.n_fun, info.n_system, info.n_fun_grad),
                    (info.x.tolist(), info.fun.item(), info.fun_start.item(), best),
                )
            )
            info.x.fill_(99.0)
            info.fun.fill_(99.0)
            info.aux["double"].fill_(99.0)
            return info.problem == 3 and info.iteration == 2

        return piazzi.least_squares_system_batched(
            with_aux,
            x0,
            args=args,
            bounds=box,
            value_fun=value,
            has_aux=True,
            callback=callback,
            max_iter=30,
            vectorised=vectorised,
            **options,
        )

    res = same_runs(run)
    assert seen[True] == seen[False]
    assert res.message[3] == "stopped by callback" and res.n_iter[3] == 3 and not res.converged[3]
    assert all(aux["name"] == "fit" for aux in res.aux)


def test_rejected_and_failed_iterations_reach_the_callback(same_rounding):
    """A solve that fails and a rejected trial are iterations of the callback too, where it can stop the run."""
    A = torch.tensor([[1.0, 2.0], [2.0, 4.0]], dtype=D)

    def system(x):
        r = x @ A.T - torch.tensor([1.0, 3.0], dtype=D)
        return 0.5 * (r * r).sum(-1), r @ A, (A.T @ A).expand(len(x), 2, 2)

    x0, seen = torch.zeros(4, 2, dtype=D), {}

    def run(vectorised):
        log = seen[vectorised] = collections.defaultdict(list)

        def callback(info):
            log[info.problem].append((info.iteration, info.accepted, info.n_system))
            return info.problem == 0

        return piazzi.least_squares_system_batched(system, x0, tau=0.0, callback=callback, vectorised=vectorised)

    res = same_runs(run)
    assert seen[True] == seen[False]
    assert seen[True][0] == [(0, False, 1)] and res.message[0] == "stopped by callback"
    assert res.converged[1:].all()


@pytest.mark.parametrize("options", METHODS, ids=str)
def test_aux_is_each_problems_own_at_its_point(options):
    """A system that reuses its buffers: each problem keeps its own copy, that of the point it returns."""
    x0, args, _ = fits(D, 0.02)
    buffer = torch.empty(B, 4, dtype=D)

    def with_aux(x, t, y):
        kept = buffer[: len(x)]
        kept.copy_(x)
        return *system(x, t, y), {"x": kept, "shared": "label"}

    for max_batch in (None, 5):
        res = piazzi.least_squares_system_batched(
            with_aux, x0, args=args, has_aux=True, value_fun=value, max_batch=max_batch, vectorised=True, **options
        )
        for i in range(B):
            assert torch.equal(res.aux[i]["x"], res.x[i]) and res.aux[i]["shared"] == "label"


def test_verbose_prints_the_rows_of_the_generators(capsys):
    """One header, then each problem's iterations with its row in the first column, before the callback."""
    x0, args, _ = fits(D, 0.02)
    printed = {}
    for options in ({"method": "lm"}, {"method": "trf", "bounds": (-50.0, 50.0)}):
        for vectorised in (False, True):
            order = []

            def callback(info, order=order):
                order.append(len(capsys.readouterr().out.splitlines()))

            piazzi.least_squares_system_batched(
                one_by_one(system), x0, args=args, verbose=True, vectorised=vectorised, **options
            )
            lines = capsys.readouterr().out.splitlines()
            printed[vectorised] = lines
            piazzi.least_squares_system_batched(
                system, x0, args=args, verbose=True, callback=callback, vectorised=vectorised, **options
            )
            assert all(n >= 1 for n in order)
        headers = [[line for line in printed[v] if "problem" in line] for v in (False, True)]
        assert headers[0] == headers[1] and len(headers[0]) == 1
        rows = [[line.split()[:2] for line in printed[v] if line.split()[0].isdigit()] for v in (False, True)]
        assert len(rows[0]) == len(rows[1]) and {row[0] for row in rows[1]} == {str(i) for i in range(B)}


def test_a_loss_robust_to_outliers_with_bounds(same_rounding):
    for options, loss in itertools.product(({"method": "lm"}, {"method": "gn"}, {"method": "dogleg"}), ("cauchy",)):
        x0, args, true = fits(D, 0.05)
        box = limits("shared", true)
        x0 = start(x0, box)
        a, b = (
            piazzi.least_squares_batched(
                residuals, x0, args=args, bounds=box, loss=loss, f_scale=0.1, vectorised=v, **options
            )
            for v in (False, True)
        )
        torch.testing.assert_close(a.fun, b.fun, rtol=1e-6, atol=0)


def test_the_bounds_of_every_problem_are_checked():
    """The checks of a single run, for each problem, not just the first: phases and generators refuse alike."""
    x0, args, _ = fits(D, 0.0)
    lb, ub = torch.full_like(x0, -50.0), torch.full_like(x0, 50.0)
    outside, empty = lb.clone(), lb.clone()
    outside[7, 1], empty[7, 1] = x0[7, 1] + 1.0, 60.0
    for lower, match in ((outside, "outside bounds"), (empty, "bound")):
        errors = []
        for vectorised in (False, True):
            with pytest.raises(ValueError, match=match) as caught:
                piazzi.least_squares_system_batched(system, x0, args=args, bounds=(lower, ub), vectorised=vectorised)
            errors.append(str(caught.value))
        assert errors[0] == errors[1]


@pytest.mark.parametrize("scales", ["none", "shared", "own"])
@pytest.mark.parametrize("space", ["plain", "bounds", "manifold"])
def test_the_default_step_cap_of_gauss_newton(space, scales):
    """The cap follows the size of each problem's point, in the units of its own ``x_scale``, as in a single run."""
    gen = torch.Generator().manual_seed(3)
    target = 40.0 * torch.rand(B, 3, dtype=D, generator=gen) + 5.0
    x0 = torch.rand(B, 3, dtype=D, generator=gen)
    options = {"method": "gn", "args": (target,), "callback": None}
    if space == "bounds":
        options["bounds"] = (-1.0, 60.0)
    if space == "manifold":
        options["manifold"] = piazzi.Subset(3, [1])
    n = 2 if space == "manifold" else 3
    if scales != "none":
        shape = (B, n) if scales == "own" else (n,)
        options["x_scale"] = torch.exp(4.0 * torch.rand(shape, dtype=D, generator=gen) - 2.0)
    points = []
    for vectorised in (False, True):
        seen = {}
        options["callback"] = lambda info, seen=seen: seen.setdefault(info.problem, []).append(info.x.clone()) and None
        res = piazzi.least_squares_batched(
            lambda x, target: torch.atan(0.1 * (x - target)), x0, vectorised=vectorised, **options
        )
        points.append((res, seen))
    (a, seen_a), (b, seen_b) = points
    assert a.message == b.message and a.n_iter.tolist() == b.n_iter.tolist()
    for i in range(B):
        torch.testing.assert_close(torch.stack(seen_a[i]), torch.stack(seen_b[i]), rtol=1e-9, atol=1e-9)
    first = torch.stack([seen_b[i][0] for i in range(B)])
    assert bool(((first - x0).abs().amax(-1) > 0.5).any())


@pytest.mark.parametrize("vectorised", [False, True])
@pytest.mark.parametrize("line_search", ["gll", "zh_average"])
def test_aux_of_a_problem_without_free_coordinates(line_search, vectorised):
    """A non-monotone search that never starts has no best point: the auxiliary output is that of the start."""
    x0 = torch.arange(6, dtype=D).reshape(3, 2)

    def with_aux(x):
        return 0.5 * (x * x).sum(-1), x[:, :0], x.new_zeros(len(x), 0, 0), {"x": x}

    res = piazzi.least_squares_system_batched(
        with_aux,
        x0,
        method="gn",
        line_search=line_search,
        has_aux=True,
        manifold=piazzi.Subset(2, [0, 1]),
        vectorised=vectorised,
    )
    assert set(res.message) == {"no free parameters"}
    assert torch.equal(torch.stack([aux["x"] for aux in res.aux]), x0)


@pytest.mark.parametrize("extras", ["none", "bounds", "reports"])
@pytest.mark.parametrize("options", METHODS, ids=str)
def test_the_state_does_not_follow_the_default_device(options, extras):
    """The phases keep their state on the CPU under another default device (here meta): made on that device, the masks
    could not index the CPU's points, and a run of 16 problems failed under ``torch.set_default_device("cuda")``."""
    x0, args, true = fits(torch.float32, 0.02)
    settings = {"value_fun": value, "args": args, "max_iter": 30, "vectorised": True, **options}
    if extras == "bounds":
        settings["bounds"] = box = limits("own", true)
        x0 = start(x0, box)
    if extras == "reports":
        settings |= {"callback": lambda info: None, "has_aux": True}

    def function(x, *args):
        return (*system(x, *args), {"x": x}) if extras == "reports" else system(x, *args)

    expected = piazzi.least_squares_system_batched(function, x0, **settings)
    with torch.device("meta"):
        res = piazzi.least_squares_system_batched(function, x0, **settings)
    assert res.x.device.type == "cpu" and res.n_iter.device.type == "cpu"
    assert torch.equal(res.x, expected.x) and res.message == expected.message
