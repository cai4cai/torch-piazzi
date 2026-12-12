"""Tests of the port of NiftyMIC's ITK arithmetic in ``piazzi.benchmark._niftymic``.

The port is validated against NiftyMIC itself (SimpleITK 1.2.4, ITK 4.13) outside the test suite; these tests check
the properties that make it ITK's: the order of its sums, its rounding, its float32 steps and its thread layout.
"""

import math
import os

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


def test_vnl_matrix_inverse_is_an_inverse():
    g = torch.Generator().manual_seed(0)
    for _ in range(20):
        m = torch.randn(3, 3, generator=g, dtype=F64) + 3 * torch.eye(3, dtype=F64)
        inv = torch.tensor(_itk_geometry.vnl_matrix_inverse(m.tolist()), dtype=F64)
        assert torch.allclose(inv @ m, torch.eye(3, dtype=F64), atol=1e-14)
    m = _rotation((0.3, -0.2, 1.1)) * torch.tensor([0.8, 0.8, 4.0], dtype=F64)
    inv = torch.tensor(_itk_geometry.vnl_matrix_inverse(m.tolist()), dtype=F64)
    assert torch.allclose(inv, torch.linalg.inv(m), rtol=0, atol=1e-15)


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


def test_yvv_runs_in_float32_as_itk_builds_it():
    g = torch.Generator().manual_seed(1)
    volume = torch.rand(6, 7, 8, generator=g, dtype=F64) * 100
    spacing = torch.tensor([0.8, 0.9, 1.1], dtype=F64)
    out = _filters.smoothing_recursive_yvv(volume, 1.0, spacing)
    assert out.dtype == F64
    assert torch.equal(out, out.float().double())  # every value is a float32
    # a constant is (nearly) kept: the recursion's gain is 1 up to float32 rounding
    flat = _filters.smoothing_recursive_yvv(torch.full((6, 7, 8), 5.0, dtype=F64), 1.0, spacing)
    assert torch.allclose(flat, torch.full_like(flat, 5.0), rtol=1e-5)


def test_smoothing_stores_float32_between_passes():
    g = torch.Generator().manual_seed(2)
    volume = torch.rand(6, 7, 8, generator=g, dtype=F64)
    spacing = torch.tensor([1.0, 1.0, 2.0], dtype=F64)
    out = _filters.smoothing_recursive_gaussian(volume, 2.0, spacing)
    assert torch.equal(out, out.float().double())
    direction = _rotation((0.2, 0.0, 0.3))
    grad = _filters.gradient_recursive_gaussian(volume, 1.0, spacing, direction, float_output=True)
    assert torch.equal(grad, grad.float().double())


def test_thread_bands_follow_itks_region_splitter():
    bands = _itk_registration.thread_bands(3, 266, 80)
    assert len(bands) == 67  # ceil(266 / 4) pieces of ceil(266 / 80) = 4 rows
    assert [len(b) for b in bands[:-1]] == [12] * 66 and len(bands[-1]) == 6
    assert [i for band in bands for i in band] == list(range(3 * 266))
    assert _itk_registration.thread_bands(3, 5, 1) == [list(range(15))]
    assert len(_itk_registration.thread_bands(3, 5, 128)) == 5


def test_itk_default_threads(monkeypatch):
    for name in ("ITK_NUMBER_OF_THREADS_ENV_LIST", "NSLOTS", "ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS", "MY_SLOTS"):
        monkeypatch.delenv(name, raising=False)
    online = max(min(os.sysconf("SC_NPROCESSORS_ONLN"), 128), 1)
    assert _itk_registration.itk_default_threads() == online
    monkeypatch.setenv("NSLOTS", "7")
    assert _itk_registration.itk_default_threads() == 7
    monkeypatch.setenv("ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS", " 3abc")  # the last one set wins, read by atoi
    assert _itk_registration.itk_default_threads() == 3
    monkeypatch.setenv("ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS", "500")
    assert _itk_registration.itk_default_threads() == 128
    monkeypatch.setenv("ITK_NUMBER_OF_THREADS_ENV_LIST", "MY_SLOTS")
    monkeypatch.delenv("ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS")
    assert _itk_registration.itk_default_threads() == online  # NSLOTS is no longer consulted
    monkeypatch.setenv("MY_SLOTS", "2")
    assert _itk_registration.itk_default_threads() == 2


def test_thread_sums_add_in_itks_order():
    g = torch.Generator().manual_seed(3)
    nx, ny, threads = 5, 9, 4
    terms = torch.randn(2, nx * ny, 2, generator=g, dtype=F64) * torch.logspace(-8, 8, nx * ny, dtype=F64)[:, None]
    skip = torch.rand(2, nx * ny, generator=g) < 0.3
    terms = torch.where(skip[..., None], torch.full_like(terms, -0.0), terms)
    bands = _itk_registration.thread_bands(nx, ny, threads)
    layout = torch.full((2, len(bands), max(len(b) for b in bands)), -1, dtype=torch.long)
    for t, band in enumerate(bands):
        layout[:, t, : len(band)] = torch.tensor(band)
    got = _itk_registration._thread_sums(terms, layout)
    for n in range(2):
        for k in range(2):
            total = 0.0
            for band in bands:
                part = 0.0
                for i in band:
                    if not skip[n, i]:
                        part += float(terms[n, i, k])
                total += part
            assert float(got[n, k]) == total  # the same bits, not just close


def test_convergence_value_is_itks_bspline_slope():
    window = torch.tensor([[-0.55, -0.6, -0.66, -0.7, -0.71, -0.8, -0.82, -0.9, -0.93, -1.0]], dtype=F64)  # improving
    total = window.abs().sum(-1) + 3.0  # ITK's total counts every value added, not only the window's
    value = _itk_registration.convergence_value(window, total, threads=80)
    # the same fit in float64: weights 1 - p and p at p = n / 9 (the last at 1 - 1e-4), phi_k = sum z t^3 / w2 / sum t^2
    z = window[0] / total[0]
    p = torch.arange(10, dtype=F64) / 9
    p[-1] = 1 - 1e-4
    t = torch.stack([1 - p, p])
    w2 = (t * t).sum(0)
    phi = (z * t**3 / w2).sum(-1) / (t * t).sum(-1)
    assert math.isclose(float(value), float(phi[0] - phi[1]), rel_tol=1e-6)
    assert float(value) > 0  # a falling metric gives a positive convergence value
    for threads in (1, 2, 3, 10):  # the fit's threads split the points, which changes the float32 rounding only
        other = _itk_registration.convergence_value(window, total, threads=threads)
        assert math.isclose(float(other), float(value), rel_tol=1e-6)
    assert torch.equal(_itk_registration.convergence_value(window, total, threads=11), value)  # one thread has all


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
    batch, rows = _itk_registration.slice_batch([stack], threads=4)
    moving = _itk_registration.Moving.of(volume, volume_mask)
    result = _itk_registration.register_slices(batch, moving)
    assert len(rows) == 6
    # the slices were placed shifted by -shift: the registration moves them back by about +shift
    moved = result.transform[:, :3, 3]
    assert torch.allclose(moved[:, :2], shift[:2].expand(6, 2), atol=0.1)
    assert (result.value < -0.95).all()


def test_fma_is_rounded_once():
    from fractions import Fraction

    from piazzi.benchmark._niftymic import _numpy_blas

    g = torch.Generator().manual_seed(5)
    n = 20000
    a = torch.randn(n, generator=g, dtype=F64) * torch.exp(torch.randn(n, generator=g, dtype=F64) * 8)
    b = torch.randn(n, generator=g, dtype=F64) * torch.exp(torch.randn(n, generator=g, dtype=F64) * 8)
    c = -(a * b) * (1 + torch.randn(n, generator=g, dtype=F64) * 1e-12)  # cancellation, where fma and a b + c differ
    c[::3] = torch.randn(n // 3 + 1, generator=g, dtype=F64)[: len(c[::3])]
    got = _numpy_blas.fma(a, b, c)
    exact = [
        float(Fraction(x) * Fraction(y) + Fraction(z))
        for x, y, z in zip(a.tolist(), b.tolist(), c.tolist(), strict=True)
    ]
    assert got.tolist() == exact
    assert (got != a * b + c).any()  # the test does exercise the difference
    zeros = torch.tensor([0.0, -0.0, 0.0, -0.0], dtype=F64)
    signs = _numpy_blas.fma(zeros, torch.tensor([1.0, 1.0, -1.0, -1.0], dtype=F64), torch.tensor([-0.0] * 4, dtype=F64))
    assert [math.copysign(1, v) for v in signs.tolist()] == [1, -1, -1, 1]


def test_ddot_splits_as_openblas():
    from fractions import Fraction

    from piazzi.benchmark._niftymic import _numpy_blas

    g = torch.Generator().manual_seed(6)
    for n in (3, 16, 37, 10000, 10001, 23457):
        x = torch.randn(n, generator=g, dtype=F64) * 100
        y = torch.randn(n, generator=g, dtype=F64) * 100
        got = float(_numpy_blas.ddot(x, y))
        exact = float(sum(Fraction(u) * Fraction(v) for u, v in zip(x.tolist(), y.tolist(), strict=True)))
        assert math.isclose(got, exact, rel_tol=1e-12)
    # one part of at most 15 elements is a chain of fused multiply-adds from 0
    x = torch.tensor([1e16, 1.0, -1e16], dtype=F64)
    y = torch.tensor([1.0, 1.0, 1.0], dtype=F64)
    assert float(_numpy_blas.ddot(x, y)) == 0.0  # (1e16 + 1) rounds to 1e16 before -1e16 is added


def test_correctly_rounded_asin_and_atan2():
    from piazzi.benchmark._niftymic import _libm

    g = torch.Generator().manual_seed(7)
    for s in (torch.rand(200, generator=g, dtype=F64) * 0.6 - 0.3).tolist():
        assert abs(_libm.asin(s) - math.asin(s)) <= math.ulp(math.asin(s))
    for y, x in (torch.rand(200, 2, generator=g, dtype=F64) * 2 - 1).tolist():
        assert abs(_libm.atan2(y, x) - math.atan2(y, x)) <= math.ulp(math.atan2(y, x))
    assert _libm.atan2(1.0, 1.0) == math.pi / 4  # a quarter of the double nearest pi is the nearest to pi / 4


def test_euler_matrix_is_the_rotation_through_its_angles():
    centre = torch.zeros(4, 3, dtype=F64)
    p = torch.tensor(
        [[0.01, -0.02, 0.03, 0, 0, 0], [0.2, 0.1, -0.3, 1, 2, 3], [0, 0, 0, 0, 0, 0], [-0.4, 0.05, 0.1, 0, 0, 0]]
    )
    rotation = _itk_registration.set_parameters(p.to(F64), centre).rotation
    euler = _itk_registration.euler_matrix(rotation)
    assert torch.allclose(euler, rotation, rtol=0, atol=1e-15)
    assert torch.equal(euler[2], torch.eye(3, dtype=F64))


# exp(x) in NiftyMIC's image (glibc 2.28, __exp_fma on an AMD EPYC 7742): the first twelve are arguments where
# glibc 2.39 rounds the other way, the others three from each branch of the algorithm
GLIBC_228_EXP = [
    ("-0x1.2afcbc9c354cbp-19", "0x1.ffffb540d64dcp-1"),
    ("-0x1.e83640814d7dbp-19", "0x1.ffff85f27e6bfp-1"),
    ("-0x1.cb34abb3fdb25p-19", "0x1.ffff8d32e1f1ep-1"),
    ("-0x1.4a303938a9c33p-8", "0x1.fd6d48b70d1d8p-1"),
    ("-0x1.7d346504699ebp-8", "0x1.fd07cdc19dc50p-1"),
    ("-0x1.11c9e183886a1p-29", "0x1.ffffffeee361ep-1"),
    ("-0x1.e4c7c69b8156dp-4", "0x1.c6d9df91786dcp-1"),
    ("-0x1.612c956c5ece1p-19", "0x1.ffffa7b4e241ep-1"),
    ("-0x1.00eca05b529cdp-8", "0x1.fdff284337992p-1"),
    ("-0x1.0461f43a11529p-19", "0x1.ffffbee78714ep-1"),
    ("-0x1.6f03fb86d1f00p-6", "0x1.f4a884676358bp-1"),
    ("-0x1.68be40d0de814p-21", "0x1.ffffe9741c721p-1"),
    ("-0x1.fd86c3f90dd07p-30", "0x1.fffffff013c9ep-1"),
    ("-0x1.4599aa8176ed9p-29", "0x1.ffffffeba6655p-1"),
    ("-0x1.7f96d8ffc076ep-31", "0x1.fffffffa01a4ap-1"),
    ("-0x1.edfc135507a00p-24", "0x1.fffffc2407dd1p-1"),
    ("-0x1.400f2410593a2p-28", "0x1.ffffffd7fe1b8p-1"),
    ("-0x1.3ee78d9a83aadp-26", "0x1.ffffff608c395p-1"),
    ("-0x1.d6a8598f63a75p-13", "0x1.ffe29652b68b2p-1"),
    ("-0x1.255436b21cb83p-18", "0x1.ffff6d55f9a89p-1"),
    ("-0x1.de1c1e03703b0p-8", "0x1.fc4742861deb0p-1"),
    ("-0x1.af747d5febb21p-6", "0x1.f2b169369da3ep-1"),
    ("-0x1.94a4a7e7ab265p-2", "0x1.58de84f9e061dp-1"),
    ("-0x1.7dd5e486118d2p-6", "0x1.f434a2e0a531cp-1"),
    ("-0x1.0dfcf2fafd427p+0", "0x1.64ad55a942317p-2"),
    ("-0x1.26268d15d0436p+1", "0x1.9b760ff3b18e4p-4"),
    ("-0x1.a7016aeaa78ecp+4", "0x1.d01631c8a861ap-39"),
    ("-0x1.9c829e8d7c2a5p+5", "0x1.8680e7565b2b7p-75"),
    ("-0x1.0ef5c186a8c9bp+5", "0x1.194a9b6dafbe5p-49"),
    ("-0x1.1df5d479eb74fp+6", "0x1.d12d0fd4cd396p-104"),
]


def test_exp_is_glibc_228():
    from piazzi.benchmark._niftymic import _libm

    try:
        _libm._tables(torch.device("cpu"))
    except OSError as error:  # the tables are downloaded from glibc's repository
        pytest.skip(f"glibc's tables are not available: {error}")
    x = torch.tensor([float.fromhex(a) for a, _ in GLIBC_228_EXP], dtype=F64)
    expected = torch.tensor([float.fromhex(b) for _, b in GLIBC_228_EXP], dtype=F64)
    assert torch.equal(_libm.exp(x), expected)
    assert torch.equal(_libm.exp(x.reshape(5, 6)), expected.reshape(5, 6))


# np.sum, mean and std(ddof=1) of NumPy 1.19 in NiftyMIC's image, of x = randn(n) * exp(2 randn(n)) drawn from
# np.random.RandomState(9) in NiftyMIC's image: three vectors per size, of the sizes below in turn.
NUMPY_119_SIZES = [1, 2, 5, 7, 8, 9, 15, 16, 17, 100, 127, 128, 129, 130, 255, 256, 257, 1000, 4096, 8191, 8192]
NUMPY_119_SUMS = {
    8193: [
        ("-0x1.be798f55adf47p+6", "-0x1.be6b9bf8ce2e0p-7", "0x1.015ee749993cdp+6"),
        ("-0x1.56d50f862bbedp+10", "-0x1.56ca59336223cp-3", "0x1.490d5eca96b20p+5"),
        ("-0x1.1fede4317f17ep+11", "-0x1.1fe4e50a56c53p-2", "0x1.bbd9614503ca8p+4"),
    ],
    9000: [
        ("-0x1.7ee7bc7adbe6fp+10", "-0x1.5c87620ee3ebfp-3", "0x1.4851c6fe2ffddp+5"),
        ("0x1.4a0ff072e6334p+11", "0x1.2c6e14e376bd2p-2", "0x1.286ba8f9b047fp+5"),
        ("-0x1.177235007a07ap+11", "-0x1.fcb754e1b151fp-3", "0x1.f04fe5737d23dp+5"),
    ],
    16384: [
        ("-0x1.9539cf00e9c50p+12", "-0x1.9539cf00e9c50p-2", "0x1.64f97c1ac7ebbp+5"),
        ("0x1.09469a1007d1ap+11", "0x1.09469a1007d1ap-3", "0x1.5459b48b96308p+5"),
        ("0x1.2410df693eca7p+12", "0x1.2410df693eca7p-2", "0x1.0105c34552d31p+5"),
    ],
    20000: [
        ("-0x1.40f1c5478e178p+12", "-0x1.06eaec2898724p-2", "0x1.3a9a53f5eefe8p+5"),
        ("0x1.84451ea5522f5p+11", "0x1.3e121ed6e4b55p-3", "0x1.35dab6a069fe4p+5"),
        ("0x1.4777ee64b4c94p+13", "0x1.0c431e391a72ep-1", "0x1.6ad95bf0a4bbep+5"),
    ],
}


def test_numpy_sum_adds_buffers_of_8192():
    np = pytest.importorskip("numpy")
    from piazzi.benchmark._niftymic import _libm, _numpy_blas

    try:
        _libm._tables(torch.device("cpu"))
    except OSError as error:
        pytest.skip(f"glibc's tables are not available: {error}")
    r = np.random.RandomState(9)

    def draw(n):
        # NumPy 1.19's np.exp is glibc's; a later NumPy's may differ in the last bit
        x = torch.tensor(r.randn(n), dtype=F64) * _libm.exp(torch.tensor(r.randn(n) * 2, dtype=F64))
        r.randn(n)  # y
        r.randn(n)
        r.rand(n)  # the mask
        return x

    for n in NUMPY_119_SIZES:
        for _ in range(3):
            draw(n)
    for n, cases in NUMPY_119_SUMS.items():
        for total, mean, std in cases:
            x = draw(n)
            assert _numpy_blas.numpy_sum(x) == float.fromhex(total)
            assert _numpy_blas.numpy_mean(x) == float.fromhex(mean)
            assert _numpy_blas.numpy_std(x, 1) == float.fromhex(std)


NIFTYREG_AVG2 = [  # (A, B, reg_mat44_avg2(A, B)) as NiftyReg 1.5.68 computes them, by row
    (
        (
            "0x1.0000000000000p+0 -0x1.08d9420000000p-30 -0x1.5ecd920000000p-30 0x1.3b56820000000p-24 "
            "-0x1.08d9420000000p-30 0x1.fffffe0000000p-1 -0x1.1bd52a0000000p-27 0x1.6b14f20000000p-20 "
            "-0x1.5ecd920000000p-30 -0x1.1bd52a0000000p-27 0x1.0000000000000p+0 0x1.407de40000000p-23 "
            "0x0.0p+0 0x0.0p+0 0x0.0p+0 0x1.0000000000000p+0"
        ),
        (
            "0x1.0000000000000p+0 0x1.08d9440000000p-30 0x1.5ecd920000000p-30 -0x1.3b56820000000p-24 "
            "0x1.08d9440000000p-30 0x1.0000020000000p+0 0x1.1bd52c0000000p-27 -0x1.6b14f40000000p-20 "
            "0x1.5ecd920000000p-30 0x1.1bd52c0000000p-27 0x1.0000000000000p+0 -0x1.407de60000000p-23 "
            "0x0.0p+0 0x0.0p+0 0x0.0p+0 0x1.0000000000000p+0"
        ),
        (
            "0x1.0000000000000p+0 0x0.0p+0 -0x1.0000000000000p-54 0x1.0000000000000p-102 "
            "0x0.0p+0 0x1.0000000000000p+0 0x0.0p+0 0x0.0p+0 "
            "-0x1.8000000000000p-53 0x0.0p+0 0x1.0000000000000p+0 -0x1.0000000000000p-47 "
            "0x0.0p+0 0x0.0p+0 0x0.0p+0 0x1.0000000000000p+0"
        ),
    ),
    (
        (
            "0x1.0000000000000p+0 0x1.08d9440000000p-30 0x1.5ecd920000000p-30 -0x1.3b56820000000p-24 "
            "0x1.08d9440000000p-30 0x1.0000020000000p+0 0x1.1bd52c0000000p-27 -0x1.6b14f40000000p-20 "
            "0x1.5ecd920000000p-30 0x1.1bd52c0000000p-27 0x1.0000000000000p+0 -0x1.407de60000000p-23 "
            "0x0.0p+0 0x0.0p+0 0x0.0p+0 0x1.0000000000000p+0"
        ),
        (
            "0x1.0000000000000p+0 -0x1.08d9420000000p-30 -0x1.5ecd920000000p-30 0x1.3b56820000000p-24 "
            "-0x1.08d9420000000p-30 0x1.fffffe0000000p-1 -0x1.1bd52a0000000p-27 0x1.6b14f20000000p-20 "
            "-0x1.5ecd920000000p-30 -0x1.1bd52a0000000p-27 0x1.0000000000000p+0 0x1.407de40000000p-23 "
            "0x0.0p+0 0x0.0p+0 0x0.0p+0 0x1.0000000000000p+0"
        ),
        (
            "0x1.0000000000000p+0 0x0.0p+0 -0x1.0000000000000p-54 0x1.0000000000000p-102 "
            "0x0.0p+0 0x1.0000000000000p+0 0x0.0p+0 0x0.0p+0 "
            "-0x1.8000000000000p-53 0x0.0p+0 0x1.0000000000000p+0 -0x1.0000000000000p-47 "
            "0x0.0p+0 0x0.0p+0 0x0.0p+0 0x1.0000000000000p+0"
        ),
    ),
    (
        (
            "0x1.0002ae0000000p+0 0x1.e7725c0000000p-12 -0x1.e349520000000p-12 0x1.c35c600000000p+2 "
            "0x1.e594920000000p-11 0x1.001af40000000p+0 0x1.997c5c0000000p-10 -0x1.1b39700000000p+4 "
            "0x1.1aa71c0000000p-14 -0x1.71bcac0000000p-11 0x1.ff994c0000000p-1 -0x1.d6ad5a0000000p+1 "
            "0x0.0p+0 0x0.0p+0 0x0.0p+0 0x1.0000000000000p+0"
        ),
        (
            "0x1.0007840000000p+0 0x1.3cf1f40000000p-11 -0x1.31ae100000000p-12 0x1.c35c600000000p+2 "
            "0x1.b5f98c0000000p-10 0x1.002dcc0000000p+0 0x1.0e27600000000p-10 -0x1.1b39700000000p+4 "
            "0x1.1c32280000000p-13 -0x1.de9ed00000000p-11 0x1.ff82c40000000p-1 -0x1.d6ad5a0000000p+1 "
            "0x0.0p+0 0x0.0p+0 0x0.0p+0 0x1.0000000000000p+0"
        ),
        (
            "0x1.0005180000000p+0 0x1.1855500000000p-11 -0x1.8a78a40000000p-12 0x1.c35c600000000p+2 "
            "0x1.545ff80000000p-10 0x1.0024600000000p+0 0x1.53d1520000000p-10 -0x1.1b39700000000p+4 "
            "0x1.a99b5c0000000p-14 -0x1.a82d7e0000000p-11 0x1.ff8e080000000p-1 -0x1.d6ad580000000p+1 "
            "0x0.0p+0 0x0.0p+0 0x0.0p+0 0x1.0000000000000p+0"
        ),
    ),
    (
        (
            "0x1.6451740000000p+0 -0x1.11f2420000000p-4 -0x1.2bb77e0000000p-1 0x1.8d8d320000000p+2 "
            "-0x1.6629ec0000000p-4 0x1.4b9bde0000000p-1 -0x1.1af5160000000p-2 -0x1.902d6e0000000p+3 "
            "-0x1.cc18ac0000000p-8 -0x1.062ade0000000p-3 0x1.057d280000000p+0 0x1.25cc000000000p+5 "
            "0x0.0p+0 0x0.0p+0 0x0.0p+0 0x1.0000000000000p+0"
        ),
        (
            "0x1.4fd4ea0000000p+0 -0x1.2e566a0000000p-3 -0x1.3879760000000p-1 0x1.8d8d320000000p+2 "
            "0x1.6a4c920000000p-6 0x1.2773580000000p-1 -0x1.102c5c0000000p-3 -0x1.902d6e0000000p+3 "
            "-0x1.1a47880000000p-3 -0x1.d997600000000p-3 0x1.0418ec0000000p+0 0x1.25cc000000000p+5 "
            "0x0.0p+0 0x0.0p+0 0x0.0p+0 0x1.0000000000000p+0"
        ),
        (
            "0x1.5a18a80000000p+0 -0x1.c408440000000p-4 -0x1.30ff880000000p-1 0x1.8c20d40000000p+2 "
            "-0x1.c979ce0000000p-6 0x1.3b21180000000p-1 -0x1.9e700a0000000p-3 -0x1.9097460000000p+3 "
            "-0x1.27ff5e0000000p-4 -0x1.7787da0000000p-3 0x1.056f1e0000000p+0 0x1.2593840000000p+5 "
            "0x0.0p+0 0x0.0p+0 0x0.0p+0 0x1.0000000000000p+0"
        ),
    ),
    (
        (
            "-0x1.27fde40000000p-5 -0x1.7beb540000000p-1 0x1.1536660000000p-1 0x1.cf794e0000000p+3 "
            "0x1.18054a0000000p-3 0x1.5744fc0000000p-1 0x1.9cec880000000p+0 0x1.01b2200000000p+3 "
            "-0x1.20da840000000p-2 0x1.7509540000000p+0 -0x1.4e9f400000000p-4 0x1.a598100000000p+1 "
            "0x0.0p+0 0x0.0p+0 0x0.0p+0 0x1.0000000000000p+0"
        ),
        (
            "0x1.d260ee0000000p-3 -0x1.7e3aae0000000p-1 0x1.3f1b7c0000000p-2 0x1.cf794e0000000p+3 "
            "0x1.1b9d540000000p-2 0x1.d118740000000p-2 0x1.5ff4d20000000p+0 0x1.01b2200000000p+3 "
            "-0x1.61ea820000000p-1 0x1.faa06e0000000p+0 -0x1.34aa060000000p-2 0x1.a598100000000p+1 "
            "0x0.0p+0 0x0.0p+0 0x0.0p+0 0x1.0000000000000p+0"
        ),
        (
            "-0x1.81b9f60000000p-4 0x1.e3bfc80000000p-3 -0x1.7feee20000000p-1 0x1.7536d80000000p+3 "
            "-0x1.8481fa0000000p-2 0x1.a477640000000p+0 0x1.2af0840000000p-3 0x1.30118c0000000p+3 "
            "0x1.5817cc0000000p-2 0x1.245b520000000p-2 0x1.95c9a00000000p+0 0x1.df1e060000000p-1 "
            "0x0.0p+0 0x0.0p+0 0x0.0p+0 0x1.0000000000000p+0"
        ),
    ),
]


@pytest.mark.parametrize("case", range(len(NIFTYREG_AVG2)))
def test_avg2_is_niftyregs(case):
    # The first two are reg_aladin's averages of a stack registered to its own copy, where the result is the
    # identity up to rounding: an exact logarithm gives the identity, and only Eigen's order of operations gives
    # NiftyReg's entries of 2^-54 and 2^-102. The others are random affine pairs, up to a rotation of about 1.2.
    from piazzi.benchmark._niftymic._reg_aladin import avg2

    a, b, expected = (
        torch.tensor([float.fromhex(v) for v in m.split()], dtype=torch.float32) for m in NIFTYREG_AVG2[case]
    )
    got = avg2(a.reshape(4, 4), b.reshape(4, 4)).reshape(-1)
    assert got.tolist() == expected.tolist()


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
    batch, _ = _itk_registration.slice_batch([stack], threads=4)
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
    batch, _ = _itk_registration.slice_batch([stack], threads=4)
    result = _piazzi_registration.solve(batch, _itk_registration.Moving.of(volume, volume_mask), method)
    assert torch.allclose(result.x[:, 3:5], shift[:2].expand(6, 2), atol=0.05)
    assert (result.fun < 0.01).all()  # 1 - corr


def test_piazzi_registration_residuals_are_nan_where_no_pixel_is_left():
    # They were zero there, the best possible value, and SciPy's TRF stopped at a versor of norm 1.05 in the smoke run
    from piazzi.benchmark._niftymic import _piazzi_registration

    volume, volume_mask, stack = _slices_of_a_blob(torch.zeros(3, dtype=F64))
    batch, _ = _itk_registration.slice_batch([stack], threads=4)
    fun, jac = _piazzi_registration.residual_functions(_itk_registration.Moving.of(volume, volume_mask))
    a = (batch.points[2], batch.values[2], batch.valid[2], batch.centre[2])
    assert torch.isfinite(fun(torch.zeros(6, dtype=F64), *a)).all()
    not_a_rotation = torch.tensor([0.3, 0.1, 0.99, 0.0, 0.0, 0.0], dtype=F64)
    far_away = torch.tensor([0.0, 0.0, 0.0, 100.0, 0.0, 0.0], dtype=F64)
    for x in (not_a_rotation, far_away):
        assert torch.isnan(fun(x, *a)).all()
        assert torch.isnan(jac(x, *a)).all()


def _sqrt_cases():
    g = torch.Generator().manual_seed(0)
    x = torch.exp(torch.empty(20000, dtype=F64).uniform_(-600, 600, generator=g))
    special = [float.fromhex("0x1.41b8af73fdd09p-12"), 1.0, 2.0, 4.0, 0.25, 3.0, 2.0**-899, 2.0**899]
    return torch.cat([torch.tensor(special, dtype=F64), x])


def test_sqrt_is_correctly_rounded():
    # torch.sqrt on the CPU gave 0x1.1efc4aa8b132fp-6 for the first case, an ulp above C's sqrt, which moved one slice
    # of NiftyMIC's first slice-to-volume registration (ITK's EstimateStepScale) by an ulp on the CPU but not on the GPU
    from piazzi.benchmark._niftymic import _libm

    x = _sqrt_cases()
    expected = torch.tensor([math.sqrt(v) for v in x.tolist()], dtype=F64)
    assert torch.equal(_libm.sqrt(x), expected)
    assert _libm.sqrt(x[:1]).item() == float.fromhex("0x1.1efc4aa8b132ep-6")
    special = torch.tensor([0.0, -0.0, math.inf, 1e-320], dtype=F64)
    assert torch.equal(_libm.sqrt(special), torch.sqrt(special))
    assert torch.isnan(_libm.sqrt(torch.tensor([-1.0, math.nan], dtype=F64))).all()
    x32 = x[(x > 1e-30) & (x < 1e30)].to(torch.float32)
    expected32 = torch.tensor([math.sqrt(v) for v in x32.tolist()], dtype=F64).to(torch.float32)
    assert torch.equal(_libm.sqrt(x32), expected32)


@pytest.mark.parametrize("direction", [math.inf, 0.0])
def test_sqrt_corrects_a_root_an_ulp_away(monkeypatch, direction):
    # On a platform whose torch.sqrt is correctly rounded, the test above cannot fail: here it is an ulp off on purpose
    from piazzi.benchmark._niftymic import _libm

    exact = torch.sqrt
    monkeypatch.setattr(torch, "sqrt", lambda t: torch.nextafter(exact(t), torch.full_like(t, direction)))
    x = _sqrt_cases()
    expected = torch.tensor([math.sqrt(v) for v in x.tolist()], dtype=F64)
    assert torch.equal(_libm.sqrt(x), expected)


def test_slice_operator_adds_in_itks_order():
    # The products replay the sums of ITK's filters through precomputed orders; this adds the same weights one by one
    from piazzi.benchmark._niftymic._operators import SliceOperator

    volume, _, first = _slices_of_a_blob(torch.tensor([0.31, -0.22, 0.17], dtype=F64))
    _, _, second = _slices_of_a_blob(torch.tensor([-0.4, 0.13, 0.5], dtype=F64))
    second.thickness = 2.5
    threads = 5
    op = SliceOperator([first, second], volume, threads, exact=False)
    g = torch.Generator().manual_seed(0)
    x = torch.rand(volume.data.shape, generator=g, dtype=F64)
    r = torch.randn(op.n_pixels, generator=g, dtype=F64)
    pixel, voxel, weight = op.pixel.tolist(), op.voxel.tolist(), op.weight.tolist()
    flat = x.reshape(-1).tolist()
    sums, norm = [0.0] * op.n_pixels, [0.0] * op.n_pixels
    for p, v, w in zip(pixel, voxel, weight, strict=True):
        sums[p] += flat[v] * w
        norm[p] += w
    inside = op.inside.tolist()
    expected = [s / n if i else 0.0 for s, n, i in zip(sums, norm, inside, strict=True)]
    assert op.forward_flat(x).tolist() == expected
    # the adjoint: each slice's threads (bands of rows) in raster order, then the threads, then the slices
    total, first_pixel, pair = {}, 0, 0
    for n, sy, sx in op.shapes:
        per = math.ceil(sy / threads)
        for _ in range(n):
            images = {}
            while pair < len(pixel) and pixel[pair] < first_pixel + sy * sx:
                p, v, w = pixel[pair], voxel[pair], weight[pair]
                image = images.setdefault(((p - first_pixel) // sx) // per, {})
                image[v] = image.get(v, 0.0) + (r[p] * w) / norm[p]
                pair += 1
            in_slice = {}
            for t in sorted(images):
                for v, value in images[t].items():
                    in_slice[v] = in_slice.get(v, 0.0) + value
            for v, value in in_slice.items():
                total[v] = total.get(v, 0.0) + value
            first_pixel += sy * sx
    expected = [0.0] * x.numel()
    for v, value in total.items():
        expected[v] = value
    assert op.adjoint_flat(r).reshape(-1).tolist() == expected


DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


@pytest.mark.parametrize("device", DEVICES)
def test_divide_and_reciprocal_are_correctly_rounded(device):
    # PyTorch on CUDA divides by a number through its reciprocal, which moved NiftyMIC's reconstructions by an ulp on
    # the GPU (the right-hand side y / x_scale); 1 / x runs torch.reciprocal, which may differ from C on the CPU
    from piazzi.benchmark._niftymic import _libm

    g = torch.Generator().manual_seed(0)
    x = torch.exp(torch.empty(20000, dtype=F64).uniform_(-30, 30, generator=g))
    for b in (3059.5603167044883, 0.7, 1.1, 3.0, 2.8571428571428572):
        expected = torch.tensor([v / b for v in x.tolist()], dtype=F64)
        assert torch.equal(_libm.divide(x.to(device), b).cpu(), expected)
    expected = torch.tensor([1 / v for v in x.tolist()], dtype=F64)
    assert torch.equal(_libm.reciprocal(x.to(device)).cpu(), expected)


def test_slices_compose_their_stored_affine():
    # NiftyMIC composes each motion correction with the slice's stored affine; rebuilding it from the slice's direction
    # (which is the affine times diag(1 / spacing), rounded) moved most slice directions by an ulp from cycle 2 on
    from piazzi.benchmark._niftymic import _numpy_blas
    from piazzi.benchmark._niftymic._itk_registration import euler_matrix
    from piazzi.benchmark._niftymic._stacks import Stack

    n = 20
    spacing = torch.tensor([0.78125, 0.78125, 5.0], dtype=F64)
    image = Image(
        torch.zeros(n, 8, 8, dtype=F64), torch.tensor([1.0, -2.0, 3.0], dtype=F64), spacing, torch.eye(3, dtype=F64)
    )
    stack = Stack("s", image, torch.ones(n, 8, 8, dtype=torch.uint8), 5.0, list(range(n))).copied()
    g = torch.Generator().manual_seed(0)
    planes = torch.arange(n)
    expected = (stack.slice_affine.clone(), stack.slice_origin.clone())
    for _ in range(2):
        a, b, c = (torch.rand(n, generator=g, dtype=F64) - 0.5 for _ in range(3))
        rx = torch.zeros(n, 3, 3, dtype=F64)
        rx[:, 0, 0], rx[:, 1, 1], rx[:, 2, 2] = 1.0, torch.cos(a), torch.cos(a)
        rx[:, 1, 2], rx[:, 2, 1] = -torch.sin(a), torch.sin(a)
        rz = torch.zeros(n, 3, 3, dtype=F64)
        rz[:, 2, 2], rz[:, 0, 0], rz[:, 1, 1] = 1.0, torch.cos(b), torch.cos(b)
        rz[:, 0, 1], rz[:, 1, 0] = -torch.sin(b), torch.sin(b)
        matrix = euler_matrix(rz @ rx)
        translation = torch.randn(n, 3, generator=g, dtype=F64)
        centre = torch.randn(n, 3, generator=g, dtype=F64) * 10 + c[:, None]
        stack.move_slices(planes, matrix, translation, centre)
        affine, offset, _ = _numpy_blas.compose(
            (matrix, translation, centre), (expected[0], expected[1], torch.zeros(n, 3, dtype=F64))
        )
        expected = (affine, offset)
    assert torch.equal(stack.slice_direction, _numpy_blas.direction_from_affine(expected[0], spacing))
    assert torch.equal(stack.slice_origin, _numpy_blas.origin_from_affine(expected[0], expected[1]))
