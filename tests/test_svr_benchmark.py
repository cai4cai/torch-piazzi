"""The slice-to-volume registration problem: the PSF of NiftyMIC, the slice model, and recovering the motion."""

import math

import pytest
import torch

import piazzi
import piazzi.benchmark
from piazzi.benchmark import _svr

# Three slices per stack keep the fits short; their slices cut the middle of the head, where all are well posed.
SMALL = {"n_slices": 3}
# The motion is recovered to these, per slice: translation in mm, rotation in radians (the solvers stop at about a
# hundredth of these in float64 and a tenth in float32).
TOLERANCES = {torch.float64: (1e-6, 1e-5), torch.float32: (1e-4, 1e-4)}


def motion_errors(x, truth):
    e = x.reshape(-1, 6) - truth.reshape(-1, 6)
    return e[:, :3].abs().amax(-1), e[:, 3:].norm(dim=-1)


def test_psf_covariance_is_niftymics():
    # niftymic/base/psf.py, PSF.get_gaussian_psf_covariance_matrix_from_spacing (checked against NiftyMIC's source):
    # (1.2 * spacing)^2 / (8 ln 2) in plane, thickness^2 / (8 ln 2) through it
    cov = _svr.psf_covariance((0.8, 0.9, 3.5))
    expected = torch.tensor([(1.2 * 0.8) ** 2, (1.2 * 0.9) ** 2, 3.5**2], dtype=torch.float64) / (8 * math.log(2))
    torch.testing.assert_close(cov, torch.diag(expected), rtol=1e-15, atol=0)


def test_psf_quadrature_has_the_moments_of_the_gaussian():
    spacing = (1.0, 1.0, 3.0)
    offsets, weights = _svr.psf_quadrature(spacing, points=(3, 3, 5))
    assert offsets.shape == (45, 3)
    torch.testing.assert_close(weights.sum(), torch.tensor(1.0, dtype=torch.float64))
    torch.testing.assert_close(weights @ offsets, torch.zeros(3, dtype=torch.float64), rtol=0, atol=1e-15)
    cov = _svr.psf_covariance(spacing)
    torch.testing.assert_close((weights[:, None] * offsets).T @ offsets, cov)
    sigma_w = cov[2, 2].sqrt()
    torch.testing.assert_close(weights @ offsets[:, 2] ** 4, 3 * sigma_w**4)  # exact with 5 nodes, not with 1


def test_the_three_stacks_are_orthogonal_proper_rotations():
    poses = _svr.stack_poses(2, 3.0)
    R = poses[:, :3, :3]
    torch.testing.assert_close(torch.linalg.det(R), torch.ones(6, dtype=torch.float64))
    normals = R[::2, :, 2]  # one slice per stack: axial, coronal, sagittal
    torch.testing.assert_close(normals.abs(), torch.eye(3, dtype=torch.float64)[[2, 1, 0]])
    centres = poses[:, :3, 3]  # the two slices of a stack are one thickness apart along its normal
    torch.testing.assert_close(centres[1::2] - centres[::2], 3.0 * normals)


def test_slices_are_linear_in_the_volume_with_the_autograd_adjoint():
    gen = torch.Generator().manual_seed(0)
    pixels = 8 * torch.rand(50, 3, generator=gen, dtype=torch.float64) - 4
    pixels[:, 2] = 0
    offsets, weights = _svr.psf_quadrature((1.0, 1.0, 3.0))
    pose = _svr.stack_poses(3, 3.0)[4] @ piazzi.se3_exp(torch.tensor([0.3, -0.2, 0.1, 0.05, 0.02, -0.04]).double())

    def acquire(volume):
        return _svr.slice_model(volume, 1.0, pixels, offsets, weights)(pose)

    v1, v2 = (torch.randn(12, 12, 12, generator=gen, dtype=torch.float64) for _ in range(2))
    torch.testing.assert_close(acquire(2 * v1 - 3 * v2), 2 * acquire(v1) - 3 * acquire(v2))
    u = torch.randn(50, generator=gen, dtype=torch.float64)
    y, adjoint = torch.func.vjp(acquire, v1)
    torch.testing.assert_close((y * u).sum(), (v1 * adjoint(u)[0]).sum())


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_the_true_motion_has_zero_cost_and_the_blocks_agree(dtype):
    pb = piazzi.benchmark.get_problem("svr.registration", dtype=dtype, **SMALL)
    assert pb.fun is not None and pb.x_star is not None and pb.blocks is not None
    assert pb.n == 6 * 9 and pb.optimal_cost == 0.0
    r0 = pb.fun(pb.x0)
    assert r0.shape == (9 * 32 * 32,) and r0.dtype == dtype
    assert 0.5 * r0.square().sum() > 1  # the slices moved
    # rounding of the slices to dtype and of a sum of 45 weighted samples, relative to the intensities
    scale = pb.metadata["observed"].abs().max()
    assert pb.fun(pb.x_star).abs().max() < 50 * torch.finfo(dtype).eps * scale
    model = pb.blocks.system(pb.x0)
    torch.testing.assert_close(model.loss, 0.5 * r0.square().sum())


def test_noisy_slices_have_no_known_optimum():
    pb = piazzi.benchmark.get_problem("svr.registration", noise=0.05, **SMALL)
    assert pb.x_star is None and pb.optimal_cost is None
    assert pb.fun is not None and pb.fun(pb.metadata["true_motion"].reshape(-1)).std() > 0.04


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_batched_levenberg_marquardt_recovers_every_slice(dtype):
    pb = piazzi.benchmark.get_problem("svr.registration", dtype=dtype, **SMALL)
    f = pb.metadata["slice_residual"]
    truth = pb.metadata["true_motion"]
    res = piazzi.least_squares_batched(
        f, torch.zeros_like(truth), jac=torch.func.jacfwd(f), args=pb.metadata["slice_args"]
    )
    trans, rot = motion_errors(res.x, truth)
    trans_tol, rot_tol = TOLERANCES[dtype]
    assert (trans < trans_tol).all() and (rot < rot_tol).all(), (trans.max(), rot.max())
    assert res.converged.all(), res.message
    # each slice converges in a handful of iterations; 20 is NiftyMIC's evaluation budget for a slice
    assert (res.n_system > 0).all() and (res.n_system <= 20).all()


def test_one_coupled_fit_with_the_blocks_recovers_the_motion():
    pb = piazzi.benchmark.get_problem("svr.registration", **SMALL)
    assert pb.blocks is not None and pb.x_star is not None
    # dense_solver: the sparse H's default, cg_solver, needs the optional torchsparsegradutils (piazzi[sparse])
    res = piazzi.least_squares_system(
        pb.blocks.system, pb.x0.clone(), value_fun=pb.blocks.value, linear_solver=piazzi.dense_solver
    )
    trans, rot = motion_errors(res.x, pb.x_star)
    assert res.converged, res.message
    assert (trans < 1e-6).all() and (rot < 1e-5).all()
