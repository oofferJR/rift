"""Guards on annualizing funding at the right cadence.

`attach_funding` used to annualize every symbol with a literal `rate * 3 * 365`,
which is correct only for an 8-hourly perp. Binance runs TIAUSDT 4-hourly for its
entire history and SOLUSDT on 2-hourly stretches, so on those the literal
overstated `funding_ann` by 2x and 4x -- silently, and in the direction that
makes a carry trade look better than it is. CONTRACT 43 depends on this being
right across twenty symbols, so it is asserted rather than trusted.
"""
import numpy as np
import pandas as pd
import pytest

from data.panel import attach_funding


def _panel(ts_ms):
    return pd.DataFrame({"ts_ms": np.asarray(ts_ms, dtype="int64")})


def _settlements(monkeypatch, rows):
    """Stub load_funding so these tests touch no network and no cache."""
    f = pd.DataFrame(rows)
    monkeypatch.setattr("data.panel.load_funding", lambda sym, m: f)
    return f


H = 3_600_000
T0 = pd.Timestamp("2024-03-01T00:00:00Z").value // 10**6


def test_an_eight_hourly_perp_annualizes_at_three_settlements_a_day(monkeypatch):
    _settlements(monkeypatch, {"ts_ms": [T0], "funding_interval_hours": [8.0],
                               "funding_rate": [1e-4]})
    out = attach_funding(_panel([T0 + H]), "BTCUSDT")
    assert out["funding_ann"].iloc[0] == pytest.approx(1e-4 * 3 * 365)


def test_a_four_hourly_perp_is_not_annualized_as_if_it_were_eight(monkeypatch):
    """The actual regression: the old literal doubled this one."""
    _settlements(monkeypatch, {"ts_ms": [T0], "funding_interval_hours": [4.0],
                               "funding_rate": [1e-4]})
    out = attach_funding(_panel([T0 + H]), "TIAUSDT")
    assert out["funding_ann"].iloc[0] == pytest.approx(1e-4 * 6 * 365)
    assert out["funding_ann"].iloc[0] != pytest.approx(1e-4 * 3 * 365)


def test_the_same_rate_at_a_shorter_interval_annualizes_higher(monkeypatch):
    """Monotone in cadence: the interval must divide, never multiply."""
    prev = 0.0
    for ivl in (8.0, 4.0, 2.0, 1.0):
        _settlements(monkeypatch, {"ts_ms": [T0], "funding_interval_hours": [ivl],
                                   "funding_rate": [1e-4]})
        got = attach_funding(_panel([T0 + H]), "X")["funding_ann"].iloc[0]
        assert got > prev
        prev = got
    assert prev == pytest.approx(1e-4 * 24 * 365)


def test_a_symbol_that_changes_cadence_mid_history_uses_each_rows_own_interval(
        monkeypatch):
    """SOLUSDT really does this, so one global interval per symbol is not enough."""
    _settlements(monkeypatch, {
        "ts_ms": [T0, T0 + 8 * H, T0 + 10 * H],
        "funding_interval_hours": [8.0, 2.0, 2.0],
        "funding_rate": [1e-4, 1e-4, 2e-4]})
    out = attach_funding(_panel([T0 + H, T0 + 9 * H, T0 + 11 * H]), "SOLUSDT")
    assert out["funding_ann"].tolist() == pytest.approx(
        [1e-4 * 3 * 365, 1e-4 * 12 * 365, 2e-4 * 12 * 365])


def test_the_interval_is_exposed_rather_than_folded_away(monkeypatch):
    """The column has to survive the join, or the assumption becomes invisible."""
    _settlements(monkeypatch, {"ts_ms": [T0], "funding_interval_hours": [4.0],
                               "funding_rate": [1e-4]})
    out = attach_funding(_panel([T0 + H]), "TIAUSDT")
    assert "funding_interval_hours" in out.columns
    assert out["funding_interval_hours"].iloc[0] == 4.0


def test_funding_is_point_in_time_not_forward_looking(monkeypatch):
    """A bar BEFORE the first settlement gets NaN, never the rate set after it."""
    _settlements(monkeypatch, {"ts_ms": [T0], "funding_interval_hours": [8.0],
                               "funding_rate": [1e-4]})
    out = attach_funding(_panel([T0 - H, T0 + H]), "BTCUSDT")
    assert np.isnan(out["funding_ann"].iloc[0])
    assert np.isfinite(out["funding_ann"].iloc[1])


def test_a_missing_month_leaves_the_columns_present_and_null(monkeypatch):
    """Downstream code selects these columns by name; they must exist regardless."""
    def boom(sym, m):
        raise FileNotFoundError(m)
    monkeypatch.setattr("data.panel.load_funding", boom)
    out = attach_funding(_panel([T0]), "BTCUSDT")
    for col in ("funding_rate", "funding_interval_hours", "funding_age_min",
                "funding_ann"):
        assert col in out.columns
        assert out[col].isna().all()
