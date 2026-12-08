"""Tests for the round-number level overlay.

The first group pins the grid to the claim it is supposed to represent: at BTC
50,000 the levels must be the 1,000s and the 5,000s, and the same code must
produce the 10s and 50s at BTC 500 without being told the decade.

The second group is the one that earns its keep. A discretionary overlay is one
careless default away from being a backtest of hindsight, so there is a test
that a hand level is invisible before its `as_of`, a test that an undated level
is refused rather than assumed, and a test that the features built from the
ledger are byte-identical to the no-ledger case on bars that precede it.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from signal.levels import (HAND_FEATURES, LEVEL_FEATURES, MAJOR_TARGET,
                           MINOR_TARGET, HandLevels, anchor_price, break_events,
                           derive_level_features, grid_bounds, level_break_study,
                           nice_step, step_up)


def _panel(px: np.ndarray, start: str = "2026-01-01", rv: float = 0.60) -> pd.DataFrame:
    """A minimal panel with the columns the level features actually read."""
    n = len(px)
    dt = pd.date_range(start, periods=n, freq="5min", tz="UTC")
    p = pd.DataFrame({
        "ts_ms": (dt.astype("int64") // 10**6).to_numpy(),
        "dt": dt, "day": dt.date.astype(str), "perp": px.astype(float),
        "rv_1h": np.full(n, rv),
    })
    p["ret_1h"] = np.log(p["perp"] / p["perp"].shift(12))
    p["rv_bar"] = np.log(p["perp"] / p["perp"].shift(1)).fillna(0.0) ** 2
    return p


# ---------------------------------------------------------------------------
# the grid is the claim
# ---------------------------------------------------------------------------
def test_grid_at_50k_is_the_levels_in_the_claim():
    """50,000 -> 45,000 -> 42,000 must fall out of the grid, not be typed in."""
    anc = np.array([48_000.0])
    lo, hi, step = grid_bounds(np.array([42_400.0]), MINOR_TARGET, 0.0, anc)
    assert step[0] == 1_000.0 and lo[0] == 42_000.0
    LO, HI, STEP = grid_bounds(np.array([46_200.0]), MAJOR_TARGET, 0.0, anc)
    assert STEP[0] == 5_000.0 and LO[0] == 45_000.0 and HI[0] == 50_000.0


def test_grid_is_scale_free_over_four_decades():
    """The same code must find the 10s at BTC 500 and the 1,000s at BTC 50,000."""
    for px, want_minor in [(500.0, 10.0), (3_000.0, 50.0), (12_000.0, 100.0),
                           (50_000.0, 1_000.0), (104_000.0, 1_000.0)]:
        step = nice_step(np.array([px]), MINOR_TARGET)[0]
        assert step == want_minor, (px, step, want_minor)


def test_lattice_is_decimal_only():
    """2,500 is not a level. Every step is 1 or 5 times a power of ten."""
    px = np.arange(100.0, 300_000.0, 211.0)
    for st in (nice_step(px, MINOR_TARGET), step_up(nice_step(px, MINOR_TARGET))):
        mant = st / 10.0 ** np.floor(np.log10(st) + 1e-9)
        assert np.all(np.isclose(mant, 1.0) | np.isclose(mant, 5.0))


def test_major_grid_never_collapses_onto_the_minor_grid():
    """The bug a second percentage target would have introduced, pinned.

    With a 12% major target, every price between 33,333 and 41,667 selects the
    1,000 tier for BOTH grids and the air gap is identically zero -- across the
    range the 2022 bottom traded in for months.
    """
    px = np.arange(1_000.0, 250_000.0, 29.0)
    _, _, mn = grid_bounds(px, MINOR_TARGET, 0.0, px)
    _, _, mj = grid_bounds(px, MAJOR_TARGET, 0.0, px)
    assert (mj / mn).min() >= 2.0


def test_price_on_a_level_is_on_it_not_above_it():
    lo, hi, _ = grid_bounds(np.array([50_000.0]), MINOR_TARGET, 0.0, np.array([50_000.0]))
    assert lo[0] == 50_000.0 and hi[0] == 51_000.0


def test_placebo_offset_shifts_the_grid_but_not_the_spacing():
    anc = np.array([48_000.0] * 2)
    px = np.array([42_400.0, 42_600.0])
    lo0, hi0, s0 = grid_bounds(px, MINOR_TARGET, 0.0, anc)
    lo5, hi5, s5 = grid_bounds(px, MINOR_TARGET, 0.5, anc)
    assert np.all(s0 == s5)
    assert lo5[0] == 42_500.0 - 1_000.0 and hi5[0] == 42_500.0
    assert lo5[1] == 42_500.0 and hi5[1] == 43_500.0


def test_tier_is_chosen_from_the_anchor_not_from_spot():
    """Otherwise the grid re-scales the instant price crosses 50,000.

    That re-scale moves `below` by thousands of dollars with nothing happening
    in the market, registers as a downward break at a round number in the real
    arm only, and manufactures the very effect the study is testing for.
    """
    # The 3% target switches tier where 0.03 * px crosses 5,000, at 166,667.
    px = np.array([167_000.0, 166_000.0])
    anc = np.full(2, 166_500.0)
    _, _, pinned = grid_bounds(px, MINOR_TARGET, 0.0, anc)
    _, _, floating = grid_bounds(px, MINOR_TARGET, 0.0, None)
    assert pinned[0] == pinned[1]
    assert floating[0] != floating[1]


def test_anchor_is_trailing_and_point_in_time():
    px = np.concatenate([np.full(2_500, 40_000.0), np.full(2_500, 90_000.0)])
    a = anchor_price(_panel(px)["perp"])
    assert a.iloc[:287].isna().all()                  # one day of warm-up
    assert a.iloc[287] == 40_000.0
    assert a.iloc[2_500] == 40_000.0       # has not yet seen the new regime
    assert np.isclose(a.iloc[-1], 90_000.0)


# ---------------------------------------------------------------------------
# features
# ---------------------------------------------------------------------------
def test_distance_is_measured_in_sigma_not_in_percent():
    """The same 1% gap must read differently at 20% vol and at 100% vol.

    A percentage distance would make this a disguised volatility feature, and
    volatility is the baseline the whole ladder has to beat.
    """
    px = np.full(400, 42_400.0)
    d = {}
    for rv in (0.20, 1.00):
        f = derive_level_features(_panel(px, rv=rv))
        d[rv] = f["lvl_dn_sig"].iloc[-1]
    assert d[0.20] > 2.5 * d[1.00]


def test_air_gap_is_the_room_under_the_nearest_small_floor():
    """At 42,400 the small floor is 42,000 and the next big one is 40,000."""
    px = np.full(400, 42_400.0)
    f = derive_level_features(_panel(px)).iloc[-1]
    assert np.isclose(f["lvl_air_sig"], f["lvl_mj_dn_sig"] - f["lvl_dn_sig"])
    assert f["lvl_air_sig"] > 0


def test_downward_breaks_are_counted_in_levels_not_in_percent():
    px = np.concatenate([np.full(300, 45_600.0), np.linspace(45_600.0, 42_400.0, 12)])
    f = derive_level_features(_panel(px))
    assert f["lvl_break_dn_1h"].iloc[-1] >= 3.0     # 45, 44, 43 lost within the hour
    assert f["lvl_break_dn_1h"].iloc[290] == 0.0


def test_no_level_feature_looks_forward():
    """Truncating the panel must not change any feature on the bars that remain."""
    rng = np.random.default_rng(4)
    px = 45_000.0 * np.exp(np.cumsum(rng.normal(0, 0.0015, 900)))
    full = derive_level_features(_panel(px))
    cut = derive_level_features(_panel(px[:700]))
    cols = LEVEL_FEATURES
    pd.testing.assert_frame_equal(full[cols].iloc[:700].reset_index(drop=True),
                                  cut[cols].reset_index(drop=True))


# ---------------------------------------------------------------------------
# the discretionary ledger: hindsight is the only real risk here
# ---------------------------------------------------------------------------
def test_an_undated_hand_level_is_refused_not_defaulted():
    with pytest.raises(ValueError, match="as_of"):
        HandLevels.from_records([{"price": 45_000, "note": "support"}])


def test_a_hand_level_is_invisible_before_its_as_of():
    h = HandLevels.from_records([{"price": 45_000, "as_of": "2026-06-01T00:00:00Z"}])
    assert len(h.visible(pd.Timestamp("2026-05-31T23:59:00Z"))) == 0
    assert list(h.visible(pd.Timestamp("2026-06-01T00:00:00Z"))) == [45_000.0]


def test_hand_features_are_absent_before_the_level_was_written_down():
    """The headline consequence: a ledger started today cannot be backtested.

    This is the test that would fail if someone 'fixed' the NaNs by defaulting
    `as_of` to the start of history, which is the single change that would turn
    this module into a machine for manufacturing edge.
    """
    px = np.full(600, 45_400.0)
    p = _panel(px, start="2026-05-31T12:00:00")
    h = HandLevels.from_records([{"price": 45_000, "as_of": "2026-06-01T00:00:00Z"}])
    f = derive_level_features(p, hand=h)
    before = f["dt"] < pd.Timestamp("2026-06-01T00:00:00Z")
    assert f.loc[before, "lvl_hand_dn_sig"].isna().all()
    assert f.loc[~before, "lvl_hand_dn_sig"].notna().all()
    assert np.isclose(f.loc[~before, "lvl_hand_dn_sig"].iloc[0],
                      np.log(45_400.0 / 45_000.0) / (0.60 / np.sqrt(365 * 24)))


def test_mechanical_features_do_not_depend_on_the_ledger():
    """A hand level must not perturb the grid features it sits next to."""
    rng = np.random.default_rng(7)
    px = 45_000.0 * np.exp(np.cumsum(rng.normal(0, 0.0015, 500)))
    p = _panel(px)
    h = HandLevels.from_records([{"price": 44_123, "as_of": "2026-01-01T00:00:00Z"}])
    pd.testing.assert_frame_equal(derive_level_features(p)[LEVEL_FEATURES],
                                  derive_level_features(p, hand=h)[LEVEL_FEATURES])


def test_hand_levels_load_from_yaml_and_keep_their_order(tmp_path):
    y = tmp_path / "levels.yaml"
    y.write_text("levels:\n"
                 "  - price: 50000\n    as_of: 2026-02-01T00:00:00Z\n    note: b\n"
                 "  - price: 45000\n    as_of: 2026-01-01T00:00:00Z\n    note: a\n")
    h = HandLevels.from_yaml(y)
    assert [l.price for l in h.levels] == [45_000.0, 50_000.0]   # sorted by as_of
    assert list(h.visible("2026-01-15T00:00:00Z")) == [45_000.0]


def test_a_missing_ledger_is_empty_not_an_error(tmp_path):
    assert len(HandLevels.from_yaml(tmp_path / "nope.yaml")) == 0


# ---------------------------------------------------------------------------
# the break study
# ---------------------------------------------------------------------------
def test_breaks_are_de_clustered():
    """A slide through four levels in twenty minutes is one event, not four."""
    px = np.concatenate([np.full(300, 45_900.0), np.linspace(45_900.0, 41_900.0, 5),
                         np.full(300, 41_900.0)])
    ev = break_events(_panel(px), MAJOR_TARGET, 0.0, horizon_min=60, min_gap_bars=12)
    assert len(ev) == 1


def test_break_study_reports_pre_break_state_so_matching_can_be_checked():
    rng = np.random.default_rng(11)
    px = 45_000.0 * np.exp(np.cumsum(rng.normal(0, 0.002, 6_000)))
    st = level_break_study(_panel(px), MAJOR_TARGET, horizon_min=60, min_gap_bars=12,
                           n_boot=200)
    assert "pre-break rv_1h (should match)" in set(st.table["measure"])
    assert len(st.real) > 5 and len(st.placebo) > 5


def test_day_bootstrap_is_wider_than_the_event_level_test():
    """Overlapping events are not independent trials, and the inference says so.

    The Mann-Whitney p-value over events is reported alongside, not instead, so
    the gap between the two is visible rather than assumed away. On a random
    walk there is no real effect, so what is checked here is that the day
    bootstrap keeps zero inside its interval.
    """
    rng = np.random.default_rng(23)
    px = 45_000.0 * np.exp(np.cumsum(rng.normal(0, 0.002, 30_000)))
    st = level_break_study(_panel(px), MINOR_TARGET, horizon_min=240,
                           min_gap_bars=12, n_boot=500)
    fwd = st.table[~st.table["measure"].str.contains("should match")]
    assert fwd["lo95"].notna().all() and fwd["hi95"].notna().all()
    assert ((fwd["lo95"] <= 0) & (fwd["hi95"] >= 0)).all()


def test_reached_next_level_is_measured_against_the_level_not_a_percentage():
    px = np.concatenate([np.full(300, 45_200.0), np.full(12, 44_800.0),
                         np.full(12, 39_500.0), np.full(300, 39_500.0)])
    ev = break_events(_panel(px), MAJOR_TARGET, 0.0, horizon_min=60, min_gap_bars=1)
    assert len(ev) >= 1
    first = ev.iloc[0]
    # 45,000 lost; the floor now beneath price is 40,000, one level down.
    assert first["lost"] == 45_000.0 and first["next_dn"] == 40_000.0
    assert first["reached_next"] == 1.0


def test_break_study_on_a_flat_tape_is_empty_not_a_crash():
    st = level_break_study(_panel(np.full(500, 45_400.0)), MAJOR_TARGET)
    assert st.real.empty and st.placebo.empty
    assert st.table["boot_p"].isna().all() and st.table["mw_p"].isna().all()


def test_de_clustering_counts_bars_not_index_gaps():
    """A caller's filtered panel must not change what counts as one event.

    The frame carries its own bar positions for this reason. Computed from the
    index instead, a panel with rows dropped would read index gaps as elapsed
    bars and split one cascade into several 'independent' events -- which is
    exactly the inflation the de-clustering exists to prevent.
    """
    px = np.concatenate([np.full(300, 45_900.0), np.linspace(45_900.0, 41_900.0, 5),
                         np.full(300, 41_900.0)])
    p = _panel(px)
    assert len(break_events(p, MAJOR_TARGET, 0.0, horizon_min=60, min_gap_bars=12)) == 1
    # Same tape, but the caller handed us a frame with a hole punched in the
    # middle of the quiet stretch, leaving the slide itself intact.
    holed = pd.concat([p.iloc[:100], p.iloc[200:]]).reset_index(drop=True)
    assert len(break_events(holed, MAJOR_TARGET, 0.0, horizon_min=60, min_gap_bars=12)) == 1
    kept_index = pd.concat([p.iloc[:100], p.iloc[200:]])          # index 0-99, 200-604
    assert len(break_events(kept_index, MAJOR_TARGET, 0.0, horizon_min=60,
                            min_gap_bars=12)) == 1
