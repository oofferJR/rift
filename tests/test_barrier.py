"""Guards on the drawdown-barrier bound.

These lock the three properties that the whole prop-account analysis rests on,
including the counter-intuitive one (a negative-edge trader's expected payout
RISES with bet size). If someone "simplifies" the formula and breaks that sign,
the conclusion in CONTRACT 41 silently reverses, so it is asserted rather than
trusted.
"""
import numpy as np
import pytest

from core.barrier import barrier_exponent, size_for_exponent, trailing_barrier_bound


def test_a_driftless_account_banks_exactly_its_drawdown_limit():
    """E = dd at zero drift, for any bet size. The bound the firm sells against."""
    for sigma in (1.0, 10.0, 100.0, 1_000.0):
        assert trailing_barrier_bound(0.0, sigma, 10_000.0) == pytest.approx(10_000.0)


def test_the_driftless_limit_is_approached_with_the_right_curvature():
    """A 0/0 guard that only fires at exactly zero would hide a discontinuity.

    The bound expands as E/dd = 1 + x/2 + O(x^2) in the exponent x, so asserting
    "approximately dd" would pass on a formula that got the curvature wrong. The
    first-order term is asserted instead -- at mu = 1e-5 the 1e-5 relative
    deviation from dd is real, not floating-point noise.
    """
    dd = 10_000.0
    for mu in (1e-9, 1e-7, 1e-5, 1e-3):
        for s in (+1, -1):
            x = barrier_exponent(s * mu, 100.0, dd)
            got = trailing_barrier_bound(s * mu, 100.0, dd)
            assert got == pytest.approx(dd * (1 + x / 2), rel=1e-6)


def test_a_positive_edge_pays_exponentially_and_a_negative_one_is_capped():
    dd, sigma = 10_000.0, 300.0
    assert trailing_barrier_bound(+5.0, sigma, dd) > dd
    assert trailing_barrier_bound(+15.0, sigma, dd) > trailing_barrier_bound(+5.0, sigma, dd)
    for mu in (-1.0, -5.0, -15.0, -100.0):
        assert 0.0 < trailing_barrier_bound(mu, sigma, dd) < dd


def test_kelly_inverts_inside_the_barrier():
    """The load-bearing sign.

    Same per-unit edge and vol throughout; only size changes. With a POSITIVE
    edge the bound falls as size rises (bet small). With a NEGATIVE edge it
    RISES as size rises, toward dd but never past it -- which is why a losing
    trader inside somebody else's drawdown limit wants maximum variance.
    """
    dd, v = 10_000.0, 100.0
    # the approach to dd is only O(1/size): at 64x it has reached 0.86 dd, so a
    # test that wanted 0.9 dd by then would be asserting the wrong rate
    sizes = np.array([0.5, 1.0, 2.0, 4.0, 8.0, 64.0, 1_000.0])

    pos = trailing_barrier_bound(+10.0 * sizes, v * sizes, dd)
    assert np.all(np.diff(pos) < 0)

    neg = trailing_barrier_bound(-10.0 * sizes, v * sizes, dd)
    assert np.all(np.diff(neg) > 0)
    assert np.all(neg < dd)
    assert neg[-1] > 0.98 * dd         # converges up to the driftless bound
    assert trailing_barrier_bound(-10.0 * 64, v * 64, dd) == pytest.approx(8_588, rel=1e-3)


def test_the_exponent_is_what_carries_the_size_dependence():
    dd = 10_000.0
    base = barrier_exponent(10.0, 100.0, dd)
    for s in (2.0, 5.0, 10.0):
        assert barrier_exponent(10.0 * s, 100.0 * s, dd) == pytest.approx(base / s)
    assert size_for_exponent(base / 4, 10.0, 100.0, dd) == pytest.approx(4.0)


def test_monte_carlo_agrees_and_errs_in_the_direction_discrete_monitoring_implies():
    """Discrete monitoring lets a path survive an excursion that continuous
    monitoring would kill, so simulation should sit slightly ABOVE the bound."""
    rng = np.random.default_rng(7)
    dd, sigma, n = 10_000.0, 500.0, 6_000
    eq = np.zeros(n)
    hwm = np.zeros(n)
    idx = np.arange(n)
    banked = np.zeros(n)
    for _ in range(40_000):
        if idx.size == 0:
            break
        eq += rng.normal(0.0, sigma, size=idx.size)
        np.maximum(hwm, eq, out=hwm)
        br = (hwm - eq) >= dd
        if br.any():
            banked[idx[br]] = hwm[br]
            keep = ~br
            idx, eq, hwm = idx[keep], eq[keep], hwm[keep]
    assert idx.size == 0, "horizon too short to measure the bound"
    mc = banked.mean()
    assert mc == pytest.approx(dd, rel=0.12)
    assert mc > dd * 0.99
