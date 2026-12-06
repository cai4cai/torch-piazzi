"""Tests of :func:`piazzi.schur_solver` on small bundle-adjustment-shaped problems."""

import importlib.util

import pytest
import torch

import piazzi
from piazzi._local_quadratic_model import LocalQuadraticModel

CSR_BETA = pytest.mark.filterwarnings("ignore:Sparse (CSR|CSC|BSR|BSC) tensor support is in beta:UserWarning")
N_CAM, CAM_DOF, N_PT, PT_DOF = 3, 4, 8, 3
N_R, N_E = N_CAM * CAM_DOF, N_PT * PT_DOF


def arrow_jacobian(dtype=torch.float64, seed=0):
    """The rows of an observation (camera c, point p) see the 4 variables of camera c and the 3 of point p only."""
    gen = torch.Generator().manual_seed(seed)
    rows = []
    for p in range(N_PT):
        for c in range(N_CAM):
            if (p + c) % 3 == 2:  # a point is not seen by every camera
                continue
            block = torch.zeros(3, N_R + N_E, dtype=dtype)  # 3 residuals: the problem has more rows than unknowns
            block[:, c * CAM_DOF : (c + 1) * CAM_DOF] = torch.randn(3, CAM_DOF, generator=gen, dtype=dtype)
            block[:, N_R + p * PT_DOF : N_R + (p + 1) * PT_DOF] = torch.randn(3, PT_DOF, generator=gen, dtype=dtype)
            rows.append(block)
    J = torch.cat(rows)
    r = torch.randn(J.shape[0], generator=gen, dtype=dtype)
    return J, r


def model_of(H, J, r):
    return LocalQuadraticModel.from_normal(0.5 * r @ r, J.T @ r, H)


def solver():
    return piazzi.schur_solver(n_eliminate=N_E, block_size=PT_DOF)


def damping_of(kind, dtype=torch.float64):
    n = N_R + N_E
    if kind == "uniform":
        return torch.full((n,), 0.3, dtype=dtype)
    return torch.linspace(0.05, 2.0, n, dtype=dtype)  # Marquardt-like: one value per variable


@CSR_BETA
@pytest.mark.parametrize("layout", ["dense", "coo", "csr", "csc"])
@pytest.mark.parametrize("kind", ["uniform", "per-variable"])
def test_the_schur_step_is_the_dense_step(layout, kind):
    J, r = arrow_jacobian()
    H = J.T @ J
    H = {"dense": H, "coo": H.to_sparse_coo(), "csr": H.to_sparse_csr(), "csc": H.to_sparse_csc()}[layout]
    damping = damping_of(kind)
    expected = piazzi.dense_solver(model_of(J.T @ J, J, r), damping)
    d = solver()(model_of(H, J, r), damping)
    torch.testing.assert_close(d, expected, rtol=1e-9, atol=1e-11)


def test_duplicates_of_an_uncoalesced_coo_matrix_are_summed():
    J, r = arrow_jacobian()
    H = (J.T @ J).to_sparse_coo()
    idx, val = H.indices(), H.values()
    # every entry stored twice, as half its value each
    twice = torch.sparse_coo_tensor(
        torch.cat([idx, idx], dim=1), torch.cat([val / 2, val / 2]), H.shape, check_invariants=True
    )
    assert not twice.is_coalesced()
    damping = damping_of("uniform")
    expected = piazzi.dense_solver(model_of(J.T @ J, J, r), damping)
    torch.testing.assert_close(solver()(model_of(twice, J, r), damping), expected, rtol=1e-9, atol=1e-11)


def test_float32_gives_a_float32_step_close_to_the_dense_one():
    J, r = arrow_jacobian(torch.float32)
    damping = damping_of("uniform", torch.float32)
    expected = piazzi.dense_solver(model_of(J.T @ J, J, r), damping)
    d = solver()(model_of((J.T @ J).to_sparse_coo(), J, r), damping)
    assert d.dtype == torch.float32
    torch.testing.assert_close(d, expected, rtol=2e-3, atol=2e-4)


def test_an_indefinite_reduced_matrix_falls_back_to_lu():
    """Cholesky fails on S (a float32 rounding in practice, here a matrix that is not positive definite)."""
    J, r = arrow_jacobian()
    H = J.T @ J
    H[:N_R, :N_R] -= 50.0 * torch.eye(N_R, dtype=torch.float64)  # S = U - W V^-1 W^T is then indefinite
    damping = damping_of("uniform")
    assert torch.linalg.cholesky_ex(H + torch.diag(damping))[1].item() != 0  # the dense system is indefinite too
    expected = torch.linalg.solve(H + torch.diag(damping), -(J.T @ r))
    d = solver()(model_of(H.to_sparse_coo(), J, r), damping)
    torch.testing.assert_close(d, expected, rtol=1e-8, atol=1e-10)


def test_the_blocks_of_h_are_read_once_per_model():
    J, r = arrow_jacobian()
    model = model_of((J.T @ J).to_sparse_coo(), J, r)
    step = solver()
    step(model, damping_of("uniform"))
    key = f"schur:{N_E}:{PT_DOF}"
    cached = model._cache[key]
    for value in (1.0, 10.0):  # a rejected trial raises the damping
        d = step(model, torch.full((N_R + N_E,), value, dtype=torch.float64))
        assert model._cache[key] is cached
        expected = torch.linalg.solve(J.T @ J + value * torch.eye(N_R + N_E, dtype=torch.float64), -(J.T @ r))
        torch.testing.assert_close(d, expected, rtol=1e-9, atol=1e-11)


def test_sparse_couplings_allow_partial_and_uncoupled_point_blocks():
    J, r = arrow_jacobian()
    # Do not assume all rows of W^T in a point share the same pattern: applying V^-1 can fill a missing entry.
    J[:3, N_R] = 0
    J[:, -PT_DOF:] = 0
    H = J.T @ J
    sparse_model = model_of(H.to_sparse_coo(), J, r)
    damping = damping_of("per-variable")
    step = solver()(sparse_model, damping)
    torch.testing.assert_close(step, piazzi.dense_solver(model_of(H, J, r), damping), rtol=1e-9, atol=1e-11)
    cached = sparse_model._cache[f"schur:{N_E}:{PT_DOF}"]
    (transpose,) = [block for block in cached if isinstance(block, torch.Tensor) and block.shape == (N_E, N_R)]
    assert transpose.layout == torch.sparse_coo


@pytest.mark.parametrize("budget", [1, 50, 300])
def test_batches_and_row_tiles_give_the_dense_step(monkeypatch, budget):
    # Points have degree 8 or 12 here: a budget of 1 or 50 splits a point into tiles of rows, 300 batches points.
    monkeypatch.setattr(piazzi._linear_solvers, "_SCHUR_SCRATCH_ENTRIES", budget)
    J, r = arrow_jacobian()
    H = J.T @ J
    damping = damping_of("per-variable")
    step = solver()(model_of(H.to_sparse_coo(), J, r), damping)
    torch.testing.assert_close(step, piazzi.dense_solver(model_of(H, J, r), damping), rtol=1e-9, atol=1e-11)


@pytest.mark.parametrize("budget", [None, 64])
def test_small_point_contributions_accumulate_before_subtraction(monkeypatch, budget):
    # Each correction is below the resolution of U in float32, but their sum affects the step. With a budget of
    # 64, the 2048 points take 32 batches, which must all be summed before the subtraction.
    if budget is not None:
        monkeypatch.setattr(piazzi._linear_solvers, "_SCHUR_SCRATCH_ENTRIES", budget)
    n_points = 2048
    points = torch.arange(1, n_points + 1)
    zero = torch.zeros_like(points)
    diagonal = torch.arange(n_points + 1)
    indices = torch.stack([torch.cat([diagonal, zero, points]), torch.cat([diagonal, points, zero])])
    coupling = 1e-4
    values = torch.ones(3 * n_points + 1, dtype=torch.float32)
    values[n_points + 1 :] = coupling
    H = torch.sparse_coo_tensor(indices, values, (n_points + 1, n_points + 1), check_invariants=False)
    g = values.new_zeros(n_points + 1)
    g[0] = 1.0
    model = LocalQuadraticModel.from_normal(g.new_zeros(()), g, H)
    step = piazzi.schur_solver(n_points, block_size=1)(model, torch.zeros_like(g))
    torch.testing.assert_close(step[0], g.new_tensor(-1 / (1 - n_points * coupling**2)), rtol=0, atol=2e-7)


def test_an_eliminated_part_that_is_not_block_diagonal_is_refused():
    J, r = arrow_jacobian()
    H = J.T @ J
    H[N_R, N_R + PT_DOF] = H[N_R + PT_DOF, N_R] = 0.5  # couples point 0 and point 1
    with pytest.raises(ValueError, match="block diagonal"):
        solver()(model_of(H.to_sparse_coo(), J, r), damping_of("uniform"))
    # The wrong block size is the same mistake.
    J, r = arrow_jacobian()
    with pytest.raises(ValueError, match="block diagonal"):
        piazzi.schur_solver(n_eliminate=N_E, block_size=1)(
            model_of((J.T @ J).to_sparse_coo(), J, r), damping_of("uniform")
        )


@pytest.mark.parametrize(
    ("n_eliminate", "block_size"),
    [(0, 3), (7, 3), (3, 0), (3, -1), (2, 3)],
    ids=["zero", "not-a-multiple", "no-block", "negative", "smaller"],
)
def test_invalid_arguments_are_refused(n_eliminate, block_size):
    with pytest.raises(ValueError, match=r"block_size|n_eliminate"):
        piazzi.schur_solver(n_eliminate=n_eliminate, block_size=block_size)


def test_eliminating_every_variable_is_refused_at_the_solve():
    J, r = arrow_jacobian()
    model = model_of((J.T @ J).to_sparse_coo(), J, r)
    with pytest.raises(ValueError, match="no variable to keep"):
        piazzi.schur_solver(n_eliminate=N_R + N_E, block_size=PT_DOF)(model, damping_of("uniform"))


def linear_problem(seed=1):
    """A least-squares problem with the arrow structure: residuals J x - b, so every solver reaches the same minimum."""
    J, r = arrow_jacobian(seed=seed)
    b = -r
    return J, b


@pytest.mark.parametrize("method", ["lm", "gn"])
@pytest.mark.parametrize("damping", ["identity", "marquardt"])
def test_gauss_newton_with_the_schur_solver_reaches_the_same_minimum(method, damping):
    J, b = linear_problem()
    Hs = (J.T @ J).to_sparse_coo()

    def system(x):
        r = J @ x - b
        return LocalQuadraticModel.from_normal(0.5 * r @ r, J.T @ r, Hs)

    x0 = torch.zeros(N_R + N_E, dtype=torch.float64)
    exact = torch.linalg.lstsq(J, b[:, None]).solution[:, 0]
    options = {"method": method, "damping": damping, "step_tol": 1e-10, "max_iter": 200, "max_step": 1e3}
    dense = piazzi.gauss_newton(system, x0, linear_solver="dense", **options)
    schur = piazzi.gauss_newton(system, x0, linear_solver=solver(), **options)
    assert dense.converged and schur.converged, (dense.message, schur.message)
    torch.testing.assert_close(schur.x, exact, rtol=1e-6, atol=1e-8)
    # An exact step is the same step: the first iterates agree. (The last iterations of a run that starts from an
    # exact solution only move rounding noise, which differs between platforms, so the counts are not compared.)
    for n in (1, 2):
        first = {**options, "max_iter": n}
        torch.testing.assert_close(
            piazzi.gauss_newton(system, x0, linear_solver=solver(), **first).x,
            piazzi.gauss_newton(system, x0, linear_solver="dense", **first).x,
            rtol=1e-8,
            atol=1e-10,
        )


def test_a_sparse_jacobian_model_gives_the_schur_solver_its_h():
    """A model made with from_jacobian forms H on demand: the solver reads it like any other model."""
    J, b = linear_problem()
    Js = J.to_sparse_coo()

    def system(x):
        r = J @ x - b
        return LocalQuadraticModel.from_jacobian(0.5 * r @ r, r, Js)

    x0 = torch.zeros(N_R + N_E, dtype=torch.float64)
    res = piazzi.gauss_newton(system, x0, linear_solver=solver(), step_tol=1e-10, max_step=1e3)
    exact = torch.linalg.lstsq(J, b[:, None]).solution[:, 0]
    assert res.converged
    torch.testing.assert_close(res.x, exact, rtol=1e-6, atol=1e-8)


# The iterative variant: CG on the reduced system.
NEEDS_CG = pytest.mark.skipif(
    importlib.util.find_spec("torchsparsegradutils") is None, reason="needs torchsparsegradutils"
)


def iterative(**kwargs):
    return piazzi.iterative_schur_solver(n_eliminate=N_E, block_size=PT_DOF, **kwargs)


@NEEDS_CG
@CSR_BETA
@pytest.mark.parametrize("layout", ["dense", "coo", "csr", "csc"])
@pytest.mark.parametrize("kind", ["uniform", "per-variable"])
@pytest.mark.parametrize("preconditioner", ["jacobi", None])
def test_the_iterative_step_is_the_dense_step_to_the_tolerance(layout, kind, preconditioner):
    J, r = arrow_jacobian()
    H = J.T @ J
    H = {"dense": H, "coo": H.to_sparse_coo(), "csr": H.to_sparse_csr(), "csc": H.to_sparse_csc()}[layout]
    damping = damping_of(kind)
    expected = piazzi.dense_solver(model_of(J.T @ J, J, r), damping)
    d = iterative(tol=1e-12, preconditioner=preconditioner)(model_of(H, J, r), damping)
    torch.testing.assert_close(d, expected, rtol=1e-7, atol=1e-9)


@NEEDS_CG
def test_the_jacobi_preconditioner_uses_the_diagonal_of_the_reduced_matrix():
    """With few iterations a good preconditioner is closer to the exact step than none."""
    J, r = arrow_jacobian()
    model = model_of((J.T @ J).to_sparse_coo(), J, r)
    damping = damping_of("per-variable")
    expected = schur_step = solver()(model, damping)
    errors = {}
    for p in ("jacobi", None):
        d = iterative(tol=1e-12, max_iter=3, preconditioner=p)(model, damping)
        errors[p] = (d - expected).norm() / schur_step.norm()
    assert errors["jacobi"] < errors[None]


@NEEDS_CG
def test_the_iterative_solver_reads_h_once_per_model():
    J, r = arrow_jacobian()
    model = model_of((J.T @ J).to_sparse_coo(), J, r)
    it = iterative()
    it(model, damping_of("uniform"))
    key = f"iterative_schur:{N_E}:{PT_DOF}"
    cached = model._cache[key]
    it(model, damping_of("per-variable"))
    assert model._cache[key] is cached


@NEEDS_CG
@pytest.mark.parametrize(
    "make",
    [
        lambda n_e: piazzi.schur_solver(n_e, PT_DOF),
        lambda n_e: piazzi.iterative_schur_solver(n_e, PT_DOF, tol=1e-12),
    ],
    ids=["dense", "iterative"],
)
def test_the_block_cache_depends_on_the_split(make):
    """Another split of the same model is read again (and refused here), not served from the first split's blocks."""
    J, r = arrow_jacobian()
    model = model_of((J.T @ J).to_sparse_coo(), J, r)
    damping = damping_of("uniform")
    make(N_E)(model, damping)
    # Eliminating one block more takes in a block of variables that is coupled to the points.
    with pytest.raises(ValueError, match="block diagonal"):
        make(N_E + PT_DOF)(model, damping)


@NEEDS_CG
def test_float32():
    J, r = arrow_jacobian(dtype=torch.float32)
    H = (J.T @ J).to_sparse_coo()
    damping = damping_of("uniform", torch.float32)
    expected = piazzi.dense_solver(model_of(J.T @ J, J, r), damping)
    d = iterative(tol=1e-6)(model_of(H, J, r), damping)
    torch.testing.assert_close(d, expected, rtol=1e-3, atol=1e-4)


@NEEDS_CG
@pytest.mark.parametrize("method", ["lm", "gn"])
def test_levenberg_marquardt_with_the_iterative_solver_reaches_the_minimum(method):
    J, b = linear_problem()
    Hs = (J.T @ J).to_sparse_coo()

    def system(x):
        r = J @ x - b
        return LocalQuadraticModel.from_normal(0.5 * r @ r, J.T @ r, Hs)

    x0 = torch.zeros(N_R + N_E, dtype=torch.float64)
    exact = torch.linalg.lstsq(J, b[:, None]).solution[:, 0]
    res = piazzi.gauss_newton(
        system, x0, method=method, linear_solver=iterative(tol=1e-10), step_tol=1e-10, max_iter=200, max_step=1e3
    )
    assert res.converged, res.message
    torch.testing.assert_close(res.x, exact, rtol=1e-6, atol=1e-8)


@NEEDS_CG
def test_the_iterative_solver_checks_the_structure_of_h():
    J, r = arrow_jacobian()
    H = (J.T @ J).clone()
    H[N_R, N_R + PT_DOF] = H[N_R + PT_DOF, N_R] = 1.0  # couples two points
    with pytest.raises(ValueError, match="block diagonal"):
        iterative()(model_of(H.to_sparse_coo(), J, r), damping_of("uniform"))
    with pytest.raises(ValueError, match="no variable to keep"):
        piazzi.iterative_schur_solver(n_eliminate=N_R + N_E, block_size=PT_DOF)(
            model_of((J.T @ J).to_sparse_coo(), J, r), damping_of("uniform")
        )


@NEEDS_CG
@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"n_eliminate": 7}, "n_eliminate"),
        ({"n_eliminate": 6, "block_size": 0}, "block_size"),
        ({"n_eliminate": 6, "tol": 0.0}, "tol"),
        ({"n_eliminate": 6, "preconditioner": "ilu"}, "preconditioner"),
    ],
)
def test_invalid_iterative_arguments_are_refused(kwargs, match):
    with pytest.raises(ValueError, match=match):
        piazzi.iterative_schur_solver(**kwargs)


@NEEDS_CG
def test_a_non_positive_diagonal_of_the_reduced_matrix_does_not_blow_up_the_preconditioner():
    """Rounding can leave diag(S) = diag(U) + damping - diag(W V^-1 W^T) at or below zero (here: an H that makes it
    negative): the Jacobi preconditioner must stay on the scale of diag(U) + damping, not divide by a tiny number."""
    J, r = arrow_jacobian()
    H = (J.T @ J).clone()
    H[0, 0] *= 1e-3  # the first camera variable now has a negative diagonal in S
    model = model_of(H.to_sparse_coo(), J, r)
    damping = torch.full((N_R + N_E,), 1e-9, dtype=torch.float64)
    step = iterative(tol=1e-8)
    seen = {}
    real_cg = step.linear_cg

    def spy(matmul, rhs, **kwargs):
        seen["scale"] = kwargs["preconditioner"](torch.ones(N_R, dtype=torch.float64))
        return real_cg(matmul, rhs, **kwargs)

    step.linear_cg = spy
    step(model, damping)
    assert seen["scale"].max() < 1e12


@NEEDS_CG
def test_a_non_finite_cg_result_gives_the_scaled_gradient_step():
    J, r = arrow_jacobian()
    model = model_of((J.T @ J).to_sparse_coo(), J, r)
    damping = damping_of("uniform")
    step = iterative()
    step.linear_cg = lambda matmul, rhs, **kwargs: torch.full_like(rhs, float("nan"))
    d = step(model, damping)
    diag_h = torch.diagonal(J.T @ J) + damping
    torch.testing.assert_close(d, -(J.T @ r) / diag_h)


@NEEDS_CG
@pytest.mark.parametrize("kind", ["uniform", "per-variable"])
def test_schur_jacobi_uses_the_reduced_diagonal_blocks(kind):
    J, r = arrow_jacobian()
    H = J.T @ J
    damping = damping_of(kind)
    V = H[N_R:, N_R:] + torch.diag(damping[N_R:])
    cross = H[:N_R, N_R:]
    reduced = H[:N_R, :N_R] + torch.diag(damping[:N_R]) - cross @ torch.linalg.solve(V, cross.T)
    step = iterative(tol=1e-10, preconditioner="schur-jacobi", preconditioner_block_size=CAM_DOF)
    actual_cg = step.linear_cg

    def spy(matmul, rhs, **kwargs):
        indices = range(0, N_R, CAM_DOF)
        blocks = torch.block_diag(*(reduced[i : i + CAM_DOF, i : i + CAM_DOF] for i in indices))
        expected = torch.linalg.solve(blocks, rhs)
        torch.testing.assert_close(kwargs["preconditioner"](rhs), expected)
        return actual_cg(matmul, rhs, **kwargs)

    step.linear_cg = spy
    solution = step(model_of(H.to_sparse_coo(), J, r), damping)
    torch.testing.assert_close(solution, piazzi.dense_solver(model_of(H, J, r), damping), rtol=1e-8, atol=1e-10)


@NEEDS_CG
def test_schur_model_preconditioner_sees_retained_damping_separately():
    J, r = arrow_jacobian()
    H = J.T @ J
    damping = damping_of("per-variable")
    V = H[N_R:, N_R:] + torch.diag(damping[N_R:])
    cross = H[:N_R, N_R:]
    reduced = H[:N_R, :N_R] - cross @ torch.linalg.solve(V, cross.T)

    class Preconditioner:
        requires = frozenset({"matvec", "diag"})

        def prepare(self, model, dc):
            assert "H" not in model.capabilities
            torch.testing.assert_close(dc, damping[:N_R])
            torch.testing.assert_close(model.diag(), reduced.diagonal())
            scale = 1.0 / (model.diag() + dc)
            torch.testing.assert_close(model.matvec(scale), reduced @ scale)
            return lambda v: torch.full_like(v, float("nan"))

    solver = iterative(preconditioner=Preconditioner())
    model = model_of(H.to_sparse_coo(), J, r)
    counted = []
    solution = model._solve(damping, solver, report_iterations=counted.append)
    torch.testing.assert_close(solution, -(J.T @ r) / (H.diagonal() + damping))
    assert counted == [0]


@NEEDS_CG
def test_schur_jacobi_replaces_a_block_that_is_rounding_noise():
    # H = J^T J with J = [I, w I] is singular: its Schur complement S = I - w I (w^2 I)^-1 w I is exactly zero, and
    # only rounding leaves a positive diagonal near eps. Factorising that block would make the preconditioner about
    # 1/eps; the guard uses diag(U) + damping instead, as scalar Jacobi does.
    w = 1 - 2.0**-53
    J = torch.cat([torch.eye(2, dtype=torch.float64), w * torch.eye(2, dtype=torch.float64)], dim=1)
    H, r = J.T @ J, torch.tensor([1.0, -1.0], dtype=torch.float64)
    step = piazzi.iterative_schur_solver(
        n_eliminate=2, block_size=2, preconditioner="schur-jacobi", preconditioner_block_size=2
    )
    actual_cg = step.linear_cg
    applied = []

    def spy(matmul, rhs, **kwargs):
        applied.append(kwargs["preconditioner"](torch.ones(2, dtype=torch.float64)))
        return actual_cg(matmul, rhs, **kwargs)

    step.linear_cg = spy
    step(model_of(H.to_sparse_coo(), J, r), torch.zeros(4, dtype=torch.float64))
    assert len(applied) == 1
    torch.testing.assert_close(applied[0], torch.ones(2, dtype=torch.float64))
