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
    assert model.matvec(v + 1) is not None
    assert model._cache["csr"] is product_matrix(H, model._cache)  # one conversion for every product


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="needs MPS")
def test_mps_keeps_coo():
    H = random_sparse_h(dtype=torch.float32).to("mps")
    assert product_matrix(H, {}) is H  # MPS has no CSR products: the workaround is only for MPS
