"""Products with a sparse COO ``H`` run on a CSR copy that is made once per model (issue #139)."""

import warnings

import pytest
import torch

import piazzi
from piazzi._sparse import product_matrix


def random_sparse_h(n=200, density=0.05, dtype=torch.float64, seed=0):
    gen = torch.Generator().manual_seed(seed)
    J = torch.randn(n + 20, n, generator=gen, dtype=dtype) * (torch.rand(n + 20, n, generator=gen) < density)
    return (J.T @ J).to_sparse_coo()


def test_product_matrix_converts_coo_once_and_leaves_the_rest():
    H, cache = random_sparse_h(), {}
    csr = product_matrix(H, cache)
    assert csr.layout == torch.sparse_csr
    assert product_matrix(H, cache) is csr
    dense = H.to_dense()
    assert product_matrix(dense, {}) is dense
    other = H.to_sparse_csc()
    assert product_matrix(other, {}) is other


def test_creating_the_csr_copy_is_quiet():
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # fails without the filter in product_matrix on PyTorch 2.15
        product_matrix(random_sparse_h(), {})


@pytest.mark.parametrize("dtype", [torch.float64, torch.float32])
def test_model_matvec_matches_the_coo_product(dtype):
    H = random_sparse_h(dtype=dtype)
    v = torch.randn(H.shape[0], dtype=dtype, generator=torch.Generator().manual_seed(1))
    model = piazzi.LocalQuadraticModel.from_normal(torch.tensor(1.0, dtype=dtype), torch.zeros_like(v), H)
    expected = (H @ v[:, None])[:, 0]
    tol = 1e-4 if dtype == torch.float32 else 1e-12
    torch.testing.assert_close(model.matvec(v), expected, rtol=tol, atol=tol * expected.abs().max().item())
    assert model._cache["csr"].layout == torch.sparse_csr
    model.matvec(v + 1)
    assert model._cache["csr"] is product_matrix(H, model._cache)  # one conversion for every product


needs_mps = pytest.mark.skipif(not torch.backends.mps.is_available(), reason="needs MPS")


@needs_mps
def test_mps_product_uses_the_metal_kernel_and_matches_coo():
    from piazzi._mps_csr import MetalCSRTensor
    from piazzi._sparse import matvec

    H = random_sparse_h(dtype=torch.float32).to("mps")
    v = torch.randn(H.shape[0], device="mps", generator=None)
    cache = {}
    P = product_matrix(H, cache)
    assert isinstance(P, MetalCSRTensor) and product_matrix(H, cache) is P
    expected = (H @ v[:, None])[:, 0]
    torch.testing.assert_close(matvec(P, v), expected, rtol=1e-4, atol=1e-4 * expected.abs().max().item())


@needs_mps
def test_mps_keeps_coo_where_the_kernel_does_not_apply(monkeypatch):
    import piazzi._mps_csr as mps_csr

    H = random_sparse_h(dtype=torch.float32).to("mps")
    mps_csr.metal_library.cache_clear()
    monkeypatch.setattr(mps_csr, "metal_library", lambda: None)  # a torch without compile_shader
    assert product_matrix(H, {}) is H
    empty = torch.sparse_coo_tensor(
        torch.zeros(2, 0, dtype=torch.long), torch.zeros(0), (4, 4), check_invariants=True
    ).to("mps")
    assert product_matrix(empty, {}) is empty


def test_cg_solver_multiplies_through_the_cached_csr_copy():
    pytest.importorskip("torchsparsegradutils")
    H = random_sparse_h(n=60, density=0.2) + torch.eye(60, dtype=torch.float64).to_sparse_coo() * 5
    g = torch.randn(60, dtype=torch.float64, generator=torch.Generator().manual_seed(2))
    model = piazzi.LocalQuadraticModel.from_normal(torch.tensor(1.0, dtype=torch.float64), g, H.coalesce())
    damping = torch.full((60,), 0.1, dtype=torch.float64)
    step = piazzi.cg_solver(tol=1e-12)(model, damping)
    assert "csr" in model._cache  # linear_cg passes (n, 1) vectors: they must not bypass the CSR copy
    expected = torch.linalg.solve(H.to_dense() + torch.diag(damping), -g)
    torch.testing.assert_close(step, expected, rtol=1e-6, atol=1e-8)


@needs_mps
def test_metal_csr_tensor_checks_its_input():
    from piazzi._mps_csr import MetalCSRTensor

    H = random_sparse_h(dtype=torch.float32).to("mps")
    unsorted = torch.sparse_coo_tensor(H.indices().flip(1), H.values().flip(0), H.shape, check_invariants=False)
    for bad in (unsorted, H.to_dense(), H.cpu(), H.to(torch.float16)):
        with pytest.raises(ValueError, match="MetalCSRTensor needs"):
            MetalCSRTensor(bad)
    P = MetalCSRTensor(H.coalesce())
    n = H.shape[0]
    for v in (torch.ones(n, 2, device="mps"), torch.ones(n - 1, device="mps")):
        with pytest.raises(ValueError, match="vector of shape"):
            P @ v
    for v in (torch.ones(n, dtype=torch.float16, device="mps"), torch.ones(n)):
        with pytest.raises(ValueError, match="vector on MPS"):
            P @ v


def test_csr_copy_of_a_coo_matrix_with_strided_indices_is_right():
    """The ``to_sparse_coo()`` of a dense MPS tensor has indices of strides (1, 2): to_sparse_csr misread them."""
    indices = torch.tensor([[0, 0, 1, 1], [0, 1, 0, 1]]).t().contiguous().t()
    values = torch.tensor([10.0, -8.0, -8.0, 15.0], dtype=torch.float64)
    H = torch.sparse_coo_tensor(indices, values, (2, 2), is_coalesced=True, check_invariants=False)
    assert not indices.is_contiguous()
    csr = product_matrix(H, {})
    torch.testing.assert_close(csr.to_dense(), torch.tensor([[10.0, -8.0], [-8.0, 15.0]], dtype=torch.float64))


def test_a_sound_coo_matrix_is_not_copied_for_the_csr_conversion():
    from piazzi._sparse import _rebuilt

    H = random_sparse_h().coalesce()
    assert _rebuilt(H) is H
