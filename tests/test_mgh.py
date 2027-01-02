"""The 35 Moré-Garbow-Hillstrom problems of ``piazzi.benchmark``: the set, the parameters, the starts, the minima.

The residuals were checked against independent implementations of the paper's functions when they were written: they
agree to rounding at random points for every problem and for several sizes, and so do the starting points.
``F_AT_X0`` freezes ``|r(x0)|^2`` of that version, so a change to a formula or a data table shows.
"""

import warnings

import pytest
import torch

import piazzi
import piazzi.benchmark

get_problem = piazzi.benchmark.get_problem

NUMBERS = range(2, 36)  # problem 1 is scipy.rosen, with the alias mgh.pb1

# |r(x0)|^2 at the standard start of every problem, with its default parameters
F_AT_X0 = {
    2: 4.0050000000e02, 3: 1.1352617173e00, 4: 9.9999800000e11, 5: 1.4203125000e01, 6: 4.1713061620e03,
    7: 2.5000000000e03, 8: 4.1681695862e01, 9: 3.8881069912e-06, 10: 1.6936078094e09, 11: 1.3597103658e00,
    12: 4.3172276777e02, 13: 2.1500000000e02, 14: 1.9192000000e04, 15: 5.3131722721e-03, 16: 7.9266933370e06,
    17: 8.7902629354e-01, 18: 7.7907007566e-01, 19: 2.0934195142e00, 20: 3.0000000000e01, 21: 1.2100000000e02,
    22: 4.3000000000e02, 23: 8.8506264000e02, 24: 2.3400088055e00, 25: 2.1985511625e06, 26: 7.0757594662e-03,
    27: 2.7324804783e02, 28: 7.8851910126e-04, 29: 6.3416841579e-02, 30: 2.1000000000e01, 31: 3.6000000000e02,
    32: 2.5000000000e01, 33: 8.4985000000e04, 34: 1.5886000000e04, 35: 5.0943453742e-02,
}  # fmt: skip


def cost2(pb, x):
    return pb.fun(x).square().sum().item()


def test_the_set_is_complete():
    listing = piazzi.benchmark.list_problems("mgh")
    assert set(listing) == {"scipy.rosen", *(f"mgh.pb{k}" for k in NUMBERS)}
    assert listing["scipy.rosen"] == ("mgh.pb1",)
    assert get_problem("mgh.pb1").name == "scipy.rosen"


@pytest.mark.parametrize("k", NUMBERS)
def test_the_residuals_at_the_standard_start_do_not_change(k):
    pb = get_problem(f"mgh.pb{k}")
    assert cost2(pb, pb.x0) == pytest.approx(F_AT_X0[k], rel=1e-9)


@pytest.mark.parametrize("k", NUMBERS)
def test_a_problem_is_unbounded_and_has_the_three_starts_of_the_paper(k):
    pb = get_problem(f"mgh.pb{k}")
    assert pb.bounds is None
    assert len(pb.starts) == 3
    x0 = pb.x0
    for factor, start in zip((1.0, 10.0, 100.0), pb.starts, strict=True):
        # From the zero vector (Watson), the paper sets every entry to the factor
        expected = x0 * factor if x0.any() or factor == 1 else torch.full_like(x0, factor)
        assert torch.equal(start, expected)
    assert pb.title and pb.reference


@pytest.mark.parametrize("k", NUMBERS)
def test_the_known_minimiser_gives_the_minimum_of_the_paper(k):
    pb = get_problem(f"mgh.pb{k}")
    if pb.x_star is None:
        pytest.skip("the paper gives no unique minimiser")
    assert pb.optimal_cost is not None
    assert 0.5 * cost2(pb, pb.x_star) == pytest.approx(pb.optimal_cost, rel=1e-6, abs=1e-9)


# (number, parameters, start) whose minimum in the paper is reached from that start by a least-squares solver. From the
# starts 10 x0 and 100 x0, "lm" raises a LinAlgError (singular normal equations) on Powell singular and the rank-1
# linear problems, and stops in a local minimum on several others: the benchmark is what shows it.
REACHED = [(k, {}, 0) for k in NUMBERS if k not in (2, 26)] + [
    (26, {}, 2),  # the trigonometric function: lm and trf stop in a local minimum above 0, dogleg does not
    (20, {"n": 9}, 0),
    (20, {"n": 12}, 0),
    (23, {"n": 10}, 0),
    (24, {"n": 10}, 0),
    (35, {"n": 7, "m": 7}, 0),
    (35, {"n": 8, "m": 8}, 0),
    (35, {"n": 9, "m": 9}, 0),
    (35, {"n": 10, "m": 10}, 0),
]


@pytest.mark.parametrize(("k", "parameters", "start"), REACHED, ids=[f"pb{k}-{p}-start{s}" for k, p, s in REACHED])
def test_the_minimum_of_the_paper_is_reached(k, parameters, start):
    """One of the trust-region methods gets to the minimum that the paper lists (to 4 digits, or 1e-10 when it is
    0): a typo in the data of a problem, or in the minimum, would show. Problem 2 is left out: from these starts,
    solvers stop at its other minimum."""
    pb = get_problem(f"mgh.pb{k}", **parameters)
    assert pb.fun is not None
    assert pb.optimal_cost is not None
    best = float("inf")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for method in ("lm", "trf", "dogleg"):  # some problems are hard for one or two of them
            res = piazzi.least_squares(pb.fun, pb.starts[start].clone(), method=method, max_iter=2000, step_tol=1e-14)
            if torch.isfinite(res.fun):
                best = min(best, res.fun.item())
    if pb.optimal_cost == 0:
        assert best < 1e-10, best
    else:
        assert best == pytest.approx(pb.optimal_cost, rel=1e-4)


def test_freudenstein_and_roth_has_two_minima():
    pb = get_problem("mgh.pb2")
    assert pb.x_star is not None
    assert pb.x_star.tolist() == [5.0, 4.0]
    other = torch.tensor([11.41, -0.8968], dtype=torch.float64)  # the paper's local minimum, f = 48.9842...
    assert cost2(pb, other) == pytest.approx(48.9842, rel=1e-4)


def test_gulf_has_its_zero_at_the_paper_s_point_and_not_at_ceres_s_form():
    pb = get_problem("mgh.pb11")
    assert pb.x_star is not None
    assert pb.x_star.tolist() == [50.0, 25.0, 1.5]
    assert cost2(pb, pb.x_star) < 1e-28
    # Ceres Solver multiplies y_i, m and i (and uses 100 residuals): there, (50, 25, 1.5) is far from a minimum
    t = torch.arange(1, 101, dtype=torch.float64) / 100
    y = 25 + (-50 * torch.log(t)) ** (2 / 3)
    x = pb.x_star
    ceres = torch.exp(-((y * 100 * torch.arange(1, 101) * x[1]).abs() ** x[2]) / x[0]) - t
    assert ceres.square().sum() > 1.0


def test_the_parameters_and_their_defaults():
    assert get_problem("mgh.pb20").metadata["parameters"] == {"n": 6}
    assert get_problem("mgh.pb20", n=9).n == 9
    assert get_problem("mgh.pb35", n=4, m=6).metadata["parameters"] == {"n": 4, "m": 6}
    assert get_problem("mgh.pb35", n=4, m=6).fun(get_problem("mgh.pb35", n=4, m=6).x0).shape == (6,)
    assert get_problem("mgh.pb32").fun(get_problem("mgh.pb32").x0).shape == (10,)
    assert get_problem("mgh.pb6", m=4).title.endswith("(m=4)")
    with pytest.raises(TypeError, match=r"mgh.pb3 has no parameter n \(its parameters: none\)"):
        get_problem("mgh.pb3", n=2)
    with pytest.raises(TypeError, match=r"mgh.pb20 has no parameter m \(its parameters: n\)"):
        get_problem("mgh.pb20", m=3)


@pytest.mark.parametrize(
    ("k", "parameters", "message"),
    [
        (21, {"n": 3}, "multiple of 2"),
        (22, {"n": 6}, "multiple of 4"),
        (20, {"n": 40}, "between 2 and 31"),
        (11, {"m": 2}, "between 3 and 100"),
        (18, {"m": 5}, "at least 6"),
        (32, {"n": 5, "m": 4}, "n <= m"),
        (34, {"n": 2, "m": 4}, "3 <= n <= m"),
        (35, {"n": 6, "m": 5}, "n <= m"),
        (24, {"n": 1}, "at least 2"),
    ],
)
def test_sizes_that_the_problem_does_not_allow_are_rejected(k, parameters, message):
    with pytest.raises(ValueError, match=message):
        get_problem(f"mgh.pb{k}", **parameters)


def test_watson_starts_from_zero_and_scales_to_the_factor():
    pb = get_problem("mgh.pb20", n=4)
    assert pb.x0.tolist() == [0.0] * 4
    assert pb.starts[1].tolist() == [10.0] * 4
    assert pb.starts[2].tolist() == [100.0] * 4


def test_dtype_and_device_follow_the_request():
    for k in NUMBERS:
        pb = get_problem(f"mgh.pb{k}", dtype=torch.float32)
        assert pb.x0.dtype == torch.float32
        assert pb.fun(pb.x0).dtype == torch.float32, k


# The bounded variants of Gay and Ceres Solver


BOUNDED = (3, 4, 5, 7, 9, 11, 12, 14, 16, 18)


@pytest.mark.parametrize("k", BOUNDED)
def test_the_bounded_variants_have_bounds_projected_starts_and_gays_optimum(k):
    pb = get_problem(f"mgh.pb{k}", bounded=True)
    assert pb.bounds is not None
    lb, ub = pb.bounds
    assert lb.shape == ub.shape == pb.x0.shape
    assert (lb < ub).all()
    for start in pb.starts:
        assert ((start >= lb) & (start <= ub)).all()
    assert pb.x_star is None  # the unbounded minimiser is not what the bounds allow
    assert pb.optimal_cost is not None
    assert pb.metadata["parameters"]["bounded"] is True
    assert "bounded=True" in pb.title
    assert get_problem(f"mgh.pb{k}").bounds is None
    assert get_problem(f"mgh.pb{k}").metadata["parameters"]["bounded"] is False


def test_the_constrained_optima_are_known_for_ceres_and_gays_sizes_only():
    assert get_problem("mgh.pb11", bounded=True).optimal_cost is not None
    assert get_problem("mgh.pb11", bounded=True, m=10).optimal_cost is None
    assert get_problem("mgh.pb12", bounded=True, m=4).optimal_cost is None
    assert get_problem("mgh.pb16", bounded=True, m=20).optimal_cost is not None


# Constrained minimisers within Gay's bounds, found by a multi-start search: Ceres's sizes (m = 3) and Gay's own
@pytest.mark.parametrize(
    ("name", "m", "x", "optimum"),
    [
        ("mgh.pb12", 3, [1.154172593, 9.5, 0.9408023751], 0.30998153e-5),  # Ceres Solver
        ("mgh.pb12", 10, [1.037944132, 9.5, 0.9722275856], 1.14348e-4),  # Gay's table A.II
        ("mgh.pb11", 3, [10.0, 10.0, 0.9406027057], 0.58281431e-4),  # Ceres Solver
        ("mgh.pb11", 99, [10.0, 10.0, 0.6169611479], 5.12169),  # Gay's table A.II
    ],
)
def test_the_constrained_optima_are_those_of_the_sizes_of_ceres_and_gay(name, m, x, optimum):
    """The optimum that Ceres Solver lists for Box three-dimensional and Gulf is for 3 residuals, and Gay's own is for
    10 and 99: the stored optimum is that of the size, and the minimiser is feasible."""
    pb = get_problem(name, bounded=True, m=m)
    assert pb.bounds is not None
    point = torch.tensor(x, dtype=torch.float64)
    assert ((point >= pb.bounds[0]) & (point <= pb.bounds[1])).all()
    assert pb.optimal_cost == pytest.approx(optimum / 2)
    assert cost2(pb, point) == pytest.approx(optimum, rel=1e-5)
    assert get_problem(name, bounded=True, m=m + 1).optimal_cost is None  # no optimum for the other sizes


def test_gulf_within_gays_bounds_has_the_optimum_that_gay_lists():
    """5.8281431e-5 (of |r|^2) is the optimum of the 3-residual Gulf function in [0, 10]^3, as Ceres gives it."""
    pb = get_problem("mgh.pb11", bounded=True)
    assert pb.fun is not None
    assert pb.optimal_cost == pytest.approx(0.58281431e-4 / 2)
    res = piazzi.least_squares(pb.fun, pb.starts[0], method="trf", bounds=pb.bounds, max_iter=1000, step_tol=1e-12)
    assert pb.log_relative_error(res.fun.item()) >= 4.0


@pytest.mark.parametrize("k", [k for k in NUMBERS if k not in BOUNDED])
def test_a_problem_without_bounds_in_the_literature_cannot_be_bounded(k):
    with pytest.raises(ValueError, match="no bounds in the literature"):
        get_problem(f"mgh.pb{k}", bounded=True)


@pytest.mark.slow
def test_the_nist_problems_named_after_mgh_are_the_same_problems():
    """NIST's MGH09, MGH10 and MGH17 are problems 15, 10 and 17: the same data, and NIST's start 2 is x0 (and its start
    1 is 100 x0). They are not aliases because the two start lists differ."""
    for nist, k in (("MGH09", 15), ("MGH10", 10), ("MGH17", 17)):
        a, b = get_problem(f"nist.strd.{nist}"), get_problem(f"mgh.pb{k}")
        assert a.metadata["mgh"] == b.name
        assert a.name in b.reference and b.name in a.reference
        assert a.fun is not None
        assert b.fun is not None
        assert torch.allclose(a.starts[1], b.x0), nist
        assert torch.allclose(a.starts[0], 100 * b.x0), nist
        gen = torch.Generator().manual_seed(0)
        for _ in range(5):
            x = b.x0 * (1 + 0.1 * torch.randn(b.n, generator=gen, dtype=torch.float64))
            assert torch.allclose(a.fun(x).abs(), b.fun(x).abs(), rtol=1e-9, atol=1e-12), nist  # up to the sign


# Regression tests of the review of the full set


def test_the_helical_valley_is_defined_on_the_axis_x1_equals_0():
    """The paper leaves theta undefined at x1 = 0 (atan(x2 / 0)): the value there is the limit from x1 > 0, 1/4 times
    the sign of x2, so the residual is finite (it was NaN at the origin) and so is its Jacobian."""
    pb = get_problem("mgh.pb7")
    assert pb.fun is not None
    f = torch.float64
    assert pb.fun(torch.tensor([0.0, 0.0, 0.0], dtype=f)).tolist() == [-25.0, -10.0, 0.0]  # theta = 1/4
    assert pb.fun(torch.tensor([0.0, -1.0, 0.0], dtype=f)).tolist() == [25.0, 0.0, 0.0]  # theta = -1/4
    # (not at the origin: sqrt(x1^2 + x2^2) has a cone point there, and no Jacobian)
    for x2 in (1.0, -1.0):
        jacobian = torch.func.jacrev(pb.fun)(torch.tensor([0.0, x2, 0.5], dtype=f))
        assert torch.isfinite(jacobian).all(), x2
    # Elsewhere it is the paper's: continuous across x1 = 0 for x2 > 0, and the same as before at the start
    near = pb.fun(torch.tensor([1e-9, 1.0, 0.0], dtype=f))
    assert torch.allclose(near, pb.fun(torch.tensor([0.0, 1.0, 0.0], dtype=f)), atol=1e-6)
    assert cost2(pb, pb.x0) == pytest.approx(F_AT_X0[7], rel=1e-9)


def test_bounded_must_be_a_bool():
    for value in ("no", 0, 1, None):
        with pytest.raises(TypeError, match="bounded must be True or False"):
            get_problem("mgh.pb3", bounded=value)
    assert get_problem("mgh.pb3", bounded=False).bounds is None
    assert get_problem("mgh.pb3", bounded=True).bounds is not None


@pytest.mark.parametrize(("k", "parameters"), [(20, {"n": 6.0}), (11, {"m": 3.5}), (35, {"n": 5, "m": True})])
def test_the_sizes_must_be_integers(k, parameters):
    with pytest.raises(TypeError, match="must be an integer"):
        get_problem(f"mgh.pb{k}", **parameters)


def test_the_references_name_the_source_of_the_bounds_and_of_each_optimum():
    pb = get_problem("mgh.pb12", bounded=True)
    assert "Gay" in pb.reference
    assert "Ceres" in pb.reference
    assert "Gay's (1984)" in pb.reference and "table A.II" in pb.reference
