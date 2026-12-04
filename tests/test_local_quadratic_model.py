"""Tests of :class:`piazzi.LocalQuadraticModel` and of systems that return one."""

import pytest
import torch

import piazzi

# What every model with a stored H gives a linear solver.
BASIC = frozenset({"H", "matvec", "diag"})

CSR_BETA = pytest.mark.filterwarnings("ignore:Sparse (CSR|CSC|BSR|BSC) tensor support is in beta:UserWarning")


def quadratic_system(x):
    A = torch.tensor([[2.0, 0.5], [0.5, 1.0]], dtype=x.dtype)
    b = torch.tensor([1.0, -1.0], dtype=x.dtype)
    r = A @ x - b
    return 0.5 * torch.dot(r, r), A.T @ r, A.T @ A


def as_model(x):
    return piazzi.LocalQuadraticModel.from_normal(*quadratic_system(x))


@pytest.mark.parametrize("method", ["lm", "gn"])
def test_system_returning_a_model_matches_the_tuple(method):
    x0 = torch.tensor([3.0, 3.0], dtype=torch.float64)
    a = piazzi.gauss_newton(quadratic_system, x0, method=method)
    b = piazzi.gauss_newton(as_model, x0, method=method)
    assert torch.equal(a.x, b.x)
    assert (a.n_iter, a.n_system, a.n_fun, a.message) == (b.n_iter, b.n_system, b.n_fun, b.message)


@pytest.mark.parametrize("solver", [piazzi.dogleg, piazzi.trf])
def test_other_solvers_accept_a_model(solver):
    x0 = torch.tensor([3.0, 3.0], dtype=torch.float64)
    a, b = solver(quadratic_system, x0), solver(as_model, x0)
    assert torch.equal(a.x, b.x)
    assert (a.n_iter, a.n_system, a.n_fun) == (b.n_iter, b.n_system, b.n_fun)


def test_model_with_aux():
    def system(x):
        loss, g, H = quadratic_system(x)
        return piazzi.LocalQuadraticModel.from_normal(loss, g, H, aux={"x": x})

    res = piazzi.gauss_newton(system, torch.tensor([3.0, 3.0], dtype=torch.float64), has_aux=True)
    assert torch.equal(res.aux["x"], res.x)


def test_from_normal_copies_and_flattens():
    g, H = torch.ones(2, 1), torch.eye(2)
    m = piazzi.LocalQuadraticModel.from_normal(torch.tensor(1.0), g, H)
    g.zero_(), H.zero_()  # a system may reuse its output buffers
    assert m.g.shape == (2,) and m.g.sum() == 2 and m.H.sum() == 2


@CSR_BETA
def test_is_finite_and_diag_and_matvec_dense_and_sparse():
    H = torch.tensor([[2.0, 1.0], [1.0, 3.0]])
    v = torch.tensor([1.0, 2.0])
    for mat in (H, H.to_sparse_coo(), H.to_sparse_csr(), H.to_sparse_csc()):
        m = piazzi.LocalQuadraticModel.from_normal(torch.tensor(0.0), torch.ones(2), mat)
        assert m._is_finite()
        assert torch.allclose(m.diag(), torch.tensor([2.0, 3.0]))
        assert torch.allclose(m.matvec(v), H @ v)
        assert m._is_sparse == (mat.layout != torch.strided)
    bad = piazzi.LocalQuadraticModel.from_normal(torch.tensor(0.0), torch.ones(2), H * torch.tensor(float("nan")))
    assert not bad._is_finite()
    assert not piazzi.LocalQuadraticModel.from_normal(
        torch.tensor(0.0), torch.tensor([1.0, float("inf")]), H
    )._is_finite()


@pytest.mark.parametrize("layout", ["dense", "sparse"])
def test_the_diagonal_of_h_is_computed_once_per_model(layout, monkeypatch):
    """Levenberg-Marquardt reads diag(H) several times per iteration; for a sparse H each read is a pass over it."""
    import piazzi._local_quadratic_model as lqm

    calls, diagonal = [], lqm.diagonal

    def counting_diagonal(H):
        calls.append(H)
        return diagonal(H)

    monkeypatch.setattr(lqm, "diagonal", counting_diagonal)

    def system(x):
        loss, g, H = quadratic_system(x)
        return piazzi.LocalQuadraticModel.from_normal(loss, g, H.to_sparse_coo() if layout == "sparse" else H)

    m = system(torch.tensor([3.0, 3.0], dtype=torch.float64))
    assert m.diag() is m.diag() and len(calls) == 1
    calls.clear()
    res = piazzi.gauss_newton(
        system, torch.tensor([3.0, 3.0], dtype=torch.float64), damping="marquardt", linear_solver=piazzi.dense_solver
    )
    assert res.converged and 0 < len(calls) <= res.n_system


def test_to_changes_dtype():
    m = piazzi.LocalQuadraticModel.from_normal(torch.tensor(0.0), torch.ones(2), torch.eye(2))
    m64 = m._to("cpu", torch.float64)
    assert m64.g.dtype == m64.H.dtype == torch.float64


def test_solve_matches_the_dense_solution_and_the_default_solver():
    H = torch.tensor([[4.0, 1.0], [1.0, 3.0]], dtype=torch.float64)
    g = torch.tensor([1.0, -2.0], dtype=torch.float64)
    damping = torch.tensor([0.5, 0.25], dtype=torch.float64)
    m = piazzi.LocalQuadraticModel.from_normal(torch.tensor(0.0, dtype=torch.float64), g, H)
    expected = torch.linalg.solve(H + torch.diag(damping), -g)
    assert torch.allclose(m._solve(damping), expected)
    assert torch.allclose(m._solve(damping, piazzi.dense_solver), expected)


def test_solve_uses_the_prescribed_solver_and_never_records_a_graph():
    seen = []

    def solver(model, damping):
        seen.append((model, torch.is_grad_enabled()))
        return -model.g

    m = piazzi.LocalQuadraticModel.from_normal(torch.tensor(0.0), torch.ones(2), torch.eye(2))
    with torch.enable_grad():
        d = m._solve(torch.zeros(2), solver)
    assert torch.equal(d, -torch.ones(2))
    assert seen == [(m, False)]


def test_solve_checks_what_the_solver_requires():
    def needs_jacobian(model, damping):
        raise AssertionError("must not run")

    needs_jacobian.requires = {"J"}  # type: ignore[attr-defined]
    m = piazzi.LocalQuadraticModel.from_normal(torch.tensor(0.0), torch.ones(2), torch.eye(2))
    assert m.capabilities == BASIC
    with pytest.raises(ValueError, match=r"needs.*J"):
        m._solve(torch.zeros(2), needs_jacobian)

    def needs_h(model, damping):
        return -model.g

    needs_h.requires = {"H"}  # type: ignore[attr-defined]
    assert torch.equal(m._solve(torch.zeros(2), needs_h), -torch.ones(2))


def test_a_solver_that_requires_something_missing_stops_the_run_before_any_step():
    def needs_jacobian(model, damping):
        raise AssertionError("must not run")

    needs_jacobian.requires = {"J"}  # type: ignore[attr-defined]
    with pytest.raises(ValueError, match=r"needs.*J"):
        piazzi.gauss_newton(
            quadratic_system, torch.tensor([3.0, 3.0], dtype=torch.float64), linear_solver=needs_jacobian
        )


def test_a_returned_model_is_kept_and_a_returned_tuple_is_copied():
    from piazzi._local_quadratic_model import LocalQuadraticModel as M

    loss, g, H = torch.tensor(1.0), torch.ones(2), torch.eye(2)
    kept = M._from_system_output(M(loss, g, H), has_aux=False)
    assert kept.g.data_ptr() == g.data_ptr() and kept.H.data_ptr() == H.data_ptr()
    copied = M._from_system_output((loss, g, H), has_aux=False)
    assert copied.g.data_ptr() != g.data_ptr() and copied.H.data_ptr() != H.data_ptr()
    assert M.from_normal(loss, g, H).H.data_ptr() != H.data_ptr()


@pytest.mark.parametrize("method", ["lm", "gn"])
def test_a_tuple_system_that_reuses_its_buffers_is_safe_and_a_model_system_needs_no_copy(method):
    x0 = torch.tensor([3.0, 3.0], dtype=torch.float64)
    reference = piazzi.gauss_newton(quadratic_system, x0, method=method)

    g_buf, H_buf = torch.zeros(2, dtype=torch.float64), torch.zeros(2, 2, dtype=torch.float64)

    def reusing(x):  # writes into the same buffers at every call, as a fused kernel might
        loss, g, H = quadratic_system(x)
        g_buf.copy_(g), H_buf.copy_(H)
        return loss, g_buf, H_buf

    res = piazzi.gauss_newton(reusing, x0, method=method)
    assert torch.equal(res.x, reference.x) and res.n_system == reference.n_system

    def fresh_model(x):  # new tensors at every call: the solver may keep them without a copy
        loss, g, H = quadratic_system(x)
        return piazzi.LocalQuadraticModel(loss, g, H)

    res = piazzi.gauss_newton(fresh_model, x0, method=method)
    assert torch.equal(res.x, reference.x) and res.n_system == reference.n_system
