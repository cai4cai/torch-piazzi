"""Tests of the port of NiftyMIC in ``piazzi.benchmark._niftymic``.

The port is compared with NiftyMIC itself (SimpleITK 1.2.4, ITK 4.13, NiftyReg) outside the test suite; these tests
check the properties of its pieces: ITK's geometry and rounding rules, the filters, the transforms, the optimisers,
the acquisition operator and the reconstruction.
"""

import math

import pytest
import torch

from piazzi.benchmark._niftymic import _filters, _itk_geometry, _itk_registration
from piazzi.benchmark._niftymic._image import Image

F64 = torch.float64


def _rotation(angles):
    a, b, c = (torch.tensor(v, dtype=F64) for v in angles)
    rx = torch.tensor([[1, 0, 0], [0, a.cos(), -a.sin()], [0, a.sin(), a.cos()]], dtype=F64)
    ry = torch.tensor([[b.cos(), 0, b.sin()], [0, 1, 0], [-b.sin(), 0, b.cos()]], dtype=F64)
    rz = torch.tensor([[c.cos(), -c.sin(), 0], [c.sin(), c.cos(), 0], [0, 0, 1]], dtype=F64)
    return rz @ ry @ rx


def test_itk_rounding_rounds_halves_up():
    x = torch.tensor([-2.5, -1.5, -0.5, -0.25, 0.0, 0.5, 1.5, 2.5, 2.75], dtype=F64)
    assert _itk_geometry.round_half_integer_up(x).tolist() == [-2, -1, 0, 0, 0, 1, 2, 3, 3]
    assert _itk_geometry.floor(x).tolist() == torch.floor(x).tolist()


def test_index_to_point_and_back():
    direction = _rotation((0.1, 0.4, -0.7))
    image = Image(
        torch.zeros(4, 5, 6, dtype=F64),
        torch.tensor([10.0, -3.0, 7.5], dtype=F64),
        torch.tensor([0.8, 0.9, 3.0], dtype=F64),
        direction,
    )
    geometry = _itk_geometry.ItkGeometry.of(image)
    index = torch.tensor([[0, 0, 0], [5, 4, 3], [2, 1, 3]], dtype=F64)
    p = geometry.index_to_point(index)
    assert torch.allclose(p, image.origin + index @ image.index_to_world().T, rtol=0, atol=1e-13)
    assert torch.allclose(geometry.point_to_continuous_index(p), index, rtol=0, atol=1e-13)


def test_recursive_gaussians_keep_a_constant_and_smooth():
    spacing = torch.tensor([0.8, 0.9, 1.1], dtype=F64)
    flat = torch.full((8, 9, 10), 5.0, dtype=F64)
    for smooth in (_filters.smoothing_recursive_yvv, _filters.smoothing_recursive_gaussian):
        out = smooth(flat, 1.0, spacing)
        assert out.dtype == F64
        assert torch.allclose(out, flat, rtol=1e-6)
        g = torch.Generator().manual_seed(1)
        noise = torch.rand(8, 9, 10, generator=g, dtype=F64)
        assert smooth(noise, 1.0, spacing)[2:-2, 2:-2, 2:-2].std() < noise.std() / 2


def test_gradient_recursive_gaussian_rotates_into_world_axes():
    spacing = torch.tensor([1.0, 1.0, 1.0], dtype=F64)
    x = torch.arange(24, dtype=F64).expand(24, 24, 24)
    ramp = 2.0 * x  # rises along the index axis x, the first of ITK's axes
    local = _filters.gradient_recursive_gaussian(ramp, 1.0, spacing, torch.eye(3, dtype=F64))[8:-8, 8:-8, 8:-8]
    assert (local[..., 0] > 0).all()
    assert (local[..., 1:].abs() < 1e-3 * local[..., 0:1]).all()
    assert torch.allclose(local[..., 0], local[..., 0].mean().expand_as(local[..., 0]), rtol=1e-6)
    direction = _rotation((0.2, -0.4, 0.7))
    world = _filters.gradient_recursive_gaussian(ramp, 1.0, spacing, direction)[8:-8, 8:-8, 8:-8]
    assert torch.allclose(world, local @ direction.T, rtol=0, atol=1e-12)


def test_convergence_value_is_itks_bspline_slope():
    window = torch.tensor([[-0.55, -0.6, -0.66, -0.7, -0.71, -0.8, -0.82, -0.9, -0.93, -1.0]], dtype=F64)  # improving
    total = window.abs().sum(-1) + 3.0  # ITK's total counts every value added, not only the window's
    value = _itk_registration.convergence_value(window, total)
    # weights 1 - p and p at p = n / 9 (the last at 1 - 1e-4), phi_k = sum z t^3 / w2 / sum t^2
    z = window[0] / total[0]
    p = torch.arange(10, dtype=F64) / 9
    p[-1] = 1 - 1e-4
    t = torch.stack([1 - p, p])
    w2 = (t * t).sum(0)
    phi = (z * t**3 / w2).sum(-1) / (t * t).sum(-1)
    assert math.isclose(float(value), float(phi[0] - phi[1]), rel_tol=1e-12)
    assert float(value) > 0  # a falling metric gives a positive convergence value


def test_versor_update_composes_rotations():
    g = torch.Generator().manual_seed(4)
    centre = torch.tensor([[1.0, 2.0, 3.0]], dtype=F64)
    base = torch.cat([torch.tensor([[0.05, -0.02, 0.1]], dtype=F64), torch.randn(1, 3, generator=g, dtype=F64)], 1)
    u = torch.tensor([[0.02, 0.03, -0.01, 0.5, -0.25, 0.125]], dtype=F64)
    new = _itk_registration.update_parameters(base, u)
    r_base = _itk_registration.set_parameters(base, centre).rotation[0]
    r_new = _itk_registration.set_parameters(new, centre).rotation[0]
    angle = float(u[0, :3].norm())
    axis = u[0, :3] / angle
    k = torch.tensor([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]], dtype=F64)
    r_u = torch.eye(3, dtype=F64) + math.sin(angle) * k + (1 - math.cos(angle)) * k @ k
    assert torch.allclose(r_new, r_base @ r_u, rtol=0, atol=1e-14)
    assert torch.equal(new[0, 3:], base[0, 3:] + u[0, 3:])
    zero = _itk_registration.update_parameters(base, torch.zeros_like(u))
    assert torch.equal(zero, base)


def test_set_parameters_renormalises_a_unit_versor():
    centre = torch.zeros(1, 3, dtype=F64)
    p = torch.tensor([[0.0, 0.6, 0.8, 1.0, 2.0, 3.0]], dtype=F64)
    state = _itk_registration.set_parameters(p, centre)
    assert float(state.versor[0, :3].norm()) < 1.0
    assert torch.allclose(state.rotation[0] @ state.rotation[0].T, torch.eye(3, dtype=F64), atol=1e-9)
    assert torch.equal(state.offset[0], p[0, 3:])  # about the origin, the offset is the translation


def _image(shape, origin, spacing, direction):
    return Image(
        torch.zeros(shape, dtype=F64),
        torch.tensor(origin, dtype=F64),
        torch.tensor(spacing, dtype=F64),
        torch.tensor(direction, dtype=F64),
    )


def test_mask_object_tests_half_voxels_as_itk():
    image = _image((3, 4, 5), [0.0, 0.0, 0.0], [1.0, 1.0, 1.0], torch.eye(3).tolist())
    mask = torch.zeros(3, 4, 5, dtype=torch.uint8)
    mask[1, 1:3, 1:4] = 1
    obj = _itk_registration.MaskObject.of(image, mask)
    # ITK 4's bounding box runs from the corner index to index + size of the mask's non-zero region: x in [1, 4]
    points = torch.tensor(
        [
            [1.0, 1.0, 1.0],  # a voxel of the mask, on the bounding box's edge
            [0.99, 1.0, 1.0],  # rounds into the mask, but outside the bounding box
            [3.5, 2.0, 1.0],  # half-way rounds up, to x = 4: outside the mask
            [3.49, 2.0, 1.0],  # rounds to x = 3: in the mask
            [2.0, 2.0, 1.5],  # rounds up to z = 2: outside
            [2.0, 2.5, 1.0],  # rounds up to y = 3: outside
            [2.0, 1.5, 1.0],  # rounds up to y = 2: in the mask
        ],
        dtype=F64,
    )
    assert obj.inside(points).tolist() == [True, False, False, True, False, False, True]
    empty = _itk_registration.MaskObject.of(image, torch.zeros_like(mask))
    assert not empty.inside(points).any()


def test_itk_registration_recovers_a_shifted_slice_stack():
    from piazzi.benchmark._niftymic._stacks import Stack

    n = 24
    z, y, x = torch.meshgrid(*(torch.arange(n, dtype=F64) for _ in range(3)), indexing="ij")
    blob = torch.exp(-((x - 11.0) ** 2 / 30 + (y - 12.5) ** 2 / 20 + (z - 12.0) ** 2 / 40))
    blob = blob + 0.5 * torch.exp(-((x - 15.0) ** 2 / 8 + (y - 9.0) ** 2 / 12 + (z - 14.0) ** 2 / 10))
    volume = Image(blob, torch.zeros(3, dtype=F64), torch.ones(3, dtype=F64), torch.eye(3, dtype=F64))
    volume_mask = (blob > 0.05).to(torch.uint8)
    shift = torch.tensor([0.6, -0.4, 0.0], dtype=F64)
    planes = blob[9:15]  # six axial slices, taken from the volume at its own grid
    stack_image = Image(
        planes.clone(),
        torch.tensor([0.0, 0.0, 9.0], dtype=F64) - shift,
        torch.ones(3, dtype=F64),
        torch.eye(3, dtype=F64),
    )
    stack = Stack("s", stack_image, (planes > 0.05).to(torch.uint8), 1.0, list(range(6)))
    batch, rows = _itk_registration.slice_batch([stack])
    moving = _itk_registration.Moving.of(volume, volume_mask)
    result = _itk_registration.register_slices(batch, moving)
    assert len(rows) == 6
    # the slices were placed shifted by -shift: the registration moves them back by about +shift
    moved = result.transform[:, :3, 3]
    assert torch.allclose(moved[:, :2], shift[:2].expand(6, 2), atol=0.1)
    assert (result.value < -0.95).all()


def _rigid(angles, translation):
    m = torch.eye(4, dtype=F64)
    m[:3, :3] = _rotation(angles)
    m[:3, 3] = torch.tensor(translation, dtype=F64)
    return m


def test_avg2_is_the_mean_in_the_matrix_logarithm():
    from piazzi.benchmark._niftymic._reg_aladin import avg2

    a = _rigid((0.3, -0.2, 1.1), (4.0, -2.0, 7.5))
    b = _rigid((-0.1, 0.5, 0.2), (-3.0, 1.0, 2.0))
    assert torch.allclose(avg2(a, a), a, atol=1e-12)
    assert torch.allclose(avg2(a, torch.linalg.inv(a)), torch.eye(4, dtype=F64), atol=1e-12)
    linalg = pytest.importorskip("scipy.linalg")
    expected = linalg.expm((linalg.logm(a.numpy()) + linalg.logm(b.numpy())) / 2).real
    assert torch.allclose(avg2(a, b), torch.from_numpy(expected), atol=1e-10)


def test_rigid_fit_recovers_a_rigid_transform():
    from piazzi.benchmark._niftymic._reg_aladin import lts, rigid_fit

    g = torch.Generator().manual_seed(5)
    p = torch.randn(200, 3, generator=g, dtype=F64) * 20
    t = _rigid((0.2, -0.3, 0.5), (3.0, -1.0, 2.0))
    q = p @ t[:3, :3].T + t[:3, 3]
    assert torch.allclose(rigid_fit(p, q), t, atol=1e-10)
    outliers = q.clone()
    outliers[:40] += torch.randn(40, 3, generator=g, dtype=F64) * 30  # a fifth of the matches wrong
    assert torch.allclose(lts(p, outliers), t, atol=1e-6)


def test_moving_slices_composes_their_motions():
    from piazzi.benchmark._niftymic._stacks import Stack

    image = Image(
        torch.zeros(5, 6, 7, dtype=F64),
        torch.tensor([1.0, -2.0, 3.0], dtype=F64),
        torch.tensor([0.8, 0.8, 4.0], dtype=F64),
        _rotation((0.1, 0.2, -0.3)),
    )
    stack = Stack("s", image, torch.ones(5, 6, 7, dtype=torch.uint8), 4.0, list(range(5)))
    before_origin, before_direction = stack.slice_origin.clone(), stack.slice_direction.clone()
    planes = torch.arange(5)
    total = torch.eye(4, dtype=F64)
    for angles, translation, centre in (
        ((0.1, 0.0, 0.2), (1.0, 2.0, 3.0), (5.0, 5.0, 5.0)),
        ((-0.3, 0.1, 0.0), (0.0, -1.0, 0.5), (-2.0, 0.0, 1.0)),
    ):
        a = _rotation(angles)
        t, c = torch.tensor(translation, dtype=F64), torch.tensor(centre, dtype=F64)
        stack.move_slices(planes, a.expand(5, 3, 3), t.expand(5, 3), c.expand(5, 3))
        step = torch.eye(4, dtype=F64)  # x -> A (x - c) + t + c
        step[:3, :3] = a
        step[:3, 3] = t + c - a @ c
        total = step @ total
    assert torch.allclose(stack.slice_motion, total.expand(5, 4, 4), atol=1e-12)
    assert torch.allclose(stack.slice_origin, before_origin @ total[:3, :3].T + total[:3, 3], atol=1e-12)
    assert torch.allclose(stack.slice_direction, total[:3, :3] @ before_direction, atol=1e-12)


def test_sample_linear_gradient_is_the_one_sided_derivative():
    from piazzi.benchmark._niftymic._image import sample_linear, sample_linear_gradient

    g = torch.Generator().manual_seed(3)
    volume = torch.rand(5, 6, 7, generator=g, dtype=F64)
    n = torch.tensor([7.0, 6.0, 5.0], dtype=F64)
    inside = torch.rand(200, 3, generator=g, dtype=F64) * (n - 1)
    nodes = torch.randint(0, 4, (50, 3), generator=g).to(F64)  # on grid nodes, where interpolation has a kink
    edges = torch.tensor([[-0.3, 2.0, 2.0], [6.2, 2.0, 2.0], [3.0, 5.0, 2.0], [3.0, 2.0, 4.4]], dtype=F64)
    c = torch.cat([inside, nodes, edges])
    h = 1e-7
    forward = torch.stack([(sample_linear(volume, c + h * e) - sample_linear(volume, c)) / h for e in torch.eye(3)], -1)
    got = sample_linear_gradient(volume, c)
    assert torch.allclose(got, forward, atol=1e-6)
    assert (got[200:250].abs().sum(-1) > 0).all()  # a node is not a zero of the derivative
    # the edges are replicated: zero along the axis that leaves the buffer
    assert [got[-4, 0], got[-3, 0], got[-2, 1], got[-1, 2]] == [0.0, 0.0, 0.0, 0.0]


def _slices_of_a_blob(offset):
    from piazzi.benchmark._niftymic._stacks import Stack

    n = 24
    z, y, x = torch.meshgrid(*(torch.arange(n, dtype=F64) for _ in range(3)), indexing="ij")
    blob = torch.exp(-((x - 11.0) ** 2 / 30 + (y - 12.5) ** 2 / 20 + (z - 12.0) ** 2 / 40))
    blob = blob + 0.5 * torch.exp(-((x - 15.0) ** 2 / 8 + (y - 9.0) ** 2 / 12 + (z - 14.0) ** 2 / 10))
    volume = Image(blob, torch.zeros(3, dtype=F64), torch.ones(3, dtype=F64), torch.eye(3, dtype=F64))
    planes = blob[9:15]
    image = Image(
        planes.clone(),
        torch.tensor([0.0, 0.0, 9.0], dtype=F64) - offset,
        torch.ones(3, dtype=F64),
        torch.eye(3, dtype=F64),
    )
    stack = Stack("s", image, (planes > 0.05).to(torch.uint8), 1.0, list(range(6)))
    return volume, (blob > 0.05).to(torch.uint8), stack


@pytest.mark.parametrize("on_grid", [True, False])
def test_piazzi_registration_jacobian_is_the_derivative_of_the_residuals(on_grid):
    # On the grid (the start of every registration when the volume's grid shares the stack's pixels), every pixel is
    # on a node, where an automatic derivative of the interpolation gave zero and the solvers did not move
    from piazzi.benchmark._niftymic import _piazzi_registration

    offset = torch.zeros(3, dtype=F64) if on_grid else torch.tensor([0.31, -0.22, 0.17], dtype=F64)
    volume, volume_mask, stack = _slices_of_a_blob(offset)
    batch, _ = _itk_registration.slice_batch([stack])
    fun, jac = _piazzi_registration.residual_functions(_itk_registration.Moving.of(volume, volume_mask))
    x = torch.zeros(6, dtype=F64)
    for i in range(6):
        a = (batch.points[i], batch.values[i], batch.valid[i], batch.centre[i])
        J = jac(x, *a)
        h = 1e-7
        if on_grid:  # translations only: they move every pixel the same way, into the cell the derivative uses
            fd = torch.stack([(fun(x + h * e, *a) - fun(x, *a)) / h for e in torch.eye(6, dtype=F64)[3:]], -1)
            assert (J[:, 3:].norm(dim=0) > 0).all()
            assert torch.allclose(J[:, 3:], fd, atol=1e-5)
        else:
            fd = torch.stack([(fun(x + h * e, *a) - fun(x - h * e, *a)) / (2 * h) for e in torch.eye(6, dtype=F64)], -1)
            assert torch.allclose(J, fd, atol=1e-5)


@pytest.mark.parametrize("method", ["batched", "scipy"])
def test_piazzi_registration_recovers_a_shifted_slice_stack(method):
    if method == "scipy":
        pytest.importorskip("scipy")
    from piazzi.benchmark._niftymic import _piazzi_registration

    shift = torch.tensor([0.6, -0.4, 0.0], dtype=F64)
    volume, volume_mask, stack = _slices_of_a_blob(shift)
    batch, _ = _itk_registration.slice_batch([stack])
    result = _piazzi_registration.solve(batch, _itk_registration.Moving.of(volume, volume_mask), method)
    assert torch.allclose(result.x[:, 3:5], shift[:2].expand(6, 2), atol=0.05)
    assert (result.fun < 0.01).all()  # 1 - corr


def test_piazzi_registration_residuals_are_nan_where_no_pixel_is_left():
    # They were zero there, the best possible value, and SciPy's TRF stopped at a versor of norm 1.05 in the smoke run
    from piazzi.benchmark._niftymic import _piazzi_registration

    volume, volume_mask, stack = _slices_of_a_blob(torch.zeros(3, dtype=F64))
    batch, _ = _itk_registration.slice_batch([stack])
    fun, jac = _piazzi_registration.residual_functions(_itk_registration.Moving.of(volume, volume_mask))
    a = (batch.points[2], batch.values[2], batch.valid[2], batch.centre[2])
    assert torch.isfinite(fun(torch.zeros(6, dtype=F64), *a)).all()
    not_a_rotation = torch.tensor([0.3, 0.1, 0.99, 0.0, 0.0, 0.0], dtype=F64)
    far_away = torch.tensor([0.0, 0.0, 0.0, 100.0, 0.0, 0.0], dtype=F64)
    for x in (not_a_rotation, far_away):
        assert torch.isnan(fun(x, *a)).all()
        assert torch.isnan(jac(x, *a)).all()


def test_slice_operator_averages_and_has_its_transpose():
    from piazzi.benchmark._niftymic._operators import SliceOperator

    volume, _, first = _slices_of_a_blob(torch.tensor([0.31, -0.22, 0.17], dtype=F64))
    _, _, second = _slices_of_a_blob(torch.tensor([-0.4, 0.13, 0.5], dtype=F64))
    second.thickness = 2.5
    op = SliceOperator([first, second], volume)
    ones = torch.ones(volume.data.shape, dtype=F64)
    # each pixel inside is a weighted average of the volume, and a pixel outside is 0
    expected = op.inside.to(F64)
    assert torch.allclose(op.forward_flat(ones), expected, atol=1e-14)
    g = torch.Generator().manual_seed(0)
    x = torch.rand(volume.data.shape, generator=g, dtype=F64)
    r = torch.randn(op.n_pixels, generator=g, dtype=F64)
    assert math.isclose(float(op.forward_flat(x) @ r), float((x * op.adjoint_flat(r)).sum()), rel_tol=1e-12)
    # a smooth volume is close to itself at the pixels' centres
    assert (
        op.forward_flat(volume.data)[op.inside] - first.image.data.reshape(-1).repeat(2)[op.inside]
    ).abs().max() < 0.2


def test_tikhonov_with_scipy_and_piazzi_lsmr_agree():
    pytest.importorskip("scipy")
    from piazzi.benchmark._niftymic._operators import tikhonov

    volume, _, stack = _slices_of_a_blob(torch.zeros(3, dtype=F64))
    grid = volume.with_data(torch.zeros_like(volume.data))
    a = tikhonov([stack], grid, 0.1, 10, 1.0, solver="scipy")
    b = tikhonov([stack], grid, 0.1, 10, 1.0, solver="piazzi")
    assert torch.allclose(a, b, rtol=0, atol=1e-10 * float(a.abs().max()))
    assert float(a.max()) > 0


def test_building_the_slice_operator_is_quiet():
    import warnings

    from piazzi.benchmark._niftymic._operators import SliceOperator

    volume, _, stack = _slices_of_a_blob(torch.tensor([0.31, -0.22, 0.17], dtype=F64))
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # fails without the filter in _operators._csr on PyTorch 2.15
        SliceOperator([stack], volume)


def test_slice_operator_gives_the_same_products_with_and_without_its_cache():
    from piazzi.benchmark._niftymic._operators import SliceOperator

    volume, _, first = _slices_of_a_blob(torch.tensor([0.31, -0.22, 0.17], dtype=F64))
    _, _, second = _slices_of_a_blob(torch.tensor([-0.4, 0.13, 0.5], dtype=F64))
    g = torch.Generator().manual_seed(0)
    x = torch.rand(volume.data.shape, generator=g, dtype=F64)
    cached = SliceOperator([first, second], volume, cache_bytes=1 << 30)
    r = torch.randn(cached.n_pixels, generator=g, dtype=F64)
    expected = (cached.forward_flat(x), cached.adjoint_flat(r))
    assert len(cached._cache) == 12  # every slice
    used = (1 << 30) - cached._cache_left
    partly = SliceOperator([first, second], volume, cache_bytes=used // 2)
    none = SliceOperator([first, second], volume, cache_bytes=0)
    for _ in range(2):  # the second products use what the first cached
        for op in (cached, partly, none):
            assert torch.equal(op.forward_flat(x), expected[0])
            assert torch.equal(op.adjoint_flat(r), expected[1])
    assert 0 < len(partly._cache) < 12 and not none._cache
