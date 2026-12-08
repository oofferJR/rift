"""Engine invariants, and a regression guard for every bug found during the build.

Each test named `test_regression_*` corresponds to a specific defect that made
the backtest report a materially wrong number. They are the most valuable tests
here: the engine was *running* in every one of those cases, just lying.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from core.config import Config
from core.schemas import Fidelity, LatencyProfile
from data.align import align_venues, staleness_report, to_l1
from data.synthetic import generate_stress_path
from signal.dislocation import (decay_curve, episodes, half_life_ms, scan_pairs)
from backtest.engine import run_backtest, select_candidates
from backtest import walkforward


@pytest.fixture(scope="module")
def synth():
    return generate_stress_path(seconds=7200, seed=7)


@pytest.fixture(scope="module")
def cascade_only():
    """OU deviation off: the only dislocation is the planted cascade, so the
    measured half-life must match the planted one."""
    return generate_stress_path(
        seconds=28800, seed=19, dev_scale_bps=0.0, jump_per_hour=0.0,
        cascade_per_hour=12.0, cascade_half_life_s=4.0,
        vol_of_vol=0.0, vol_persistence=1.0, trades_per_sec_base=25.0)


# --------------------------------------------------------------------------
# alignment / staleness
# --------------------------------------------------------------------------
def test_staleness_is_tracked_and_nonzero(synth):
    vd, _, _ = synth
    a = align_venues(vd, grid_ms=100)
    rep = staleness_report(a)
    assert not rep.empty
    assert (rep["median_age_ms"] > 0).all(), "staleness must be measured, not assumed zero"
    assert (rep["p99_age_ms"] >= rep["median_age_ms"]).all()


def test_crossed_quotes_are_flagged(synth):
    """bid_est > ask_est means the two one-sided samples are from different
    moments. Such rows must be marked so the detector can exclude them."""
    vd, _, _ = synth
    l1 = to_l1(list(vd.values())[0])
    assert "crossed" in l1.columns
    assert l1["crossed"].any(), "some crossed rows expected from a trade tape"
    assert (l1.loc[l1["crossed"], "bid_est"]
            > l1.loc[l1["crossed"], "ask_est"]).all()


def test_stricter_max_age_cannot_increase_edge(synth):
    """Real edge should be roughly flat in max_age; artifact scales with it.
    Loosening the filter must never *reduce* measured opportunity count."""
    vd, _, _ = synth
    a = align_venues(vd, grid_ms=100)
    tight = scan_pairs(a, fee_tier="vip", max_age_ms=200)
    loose = scan_pairs(a, fee_tier="vip", max_age_ms=5_000)
    assert len(loose) >= len(tight)


def _as_candles(vd_obj):
    """Genuinely resample a trade tape to 1-minute OHLC candles.

    Relabelling a tape's Fidelity is not enough and must not be: the candle
    reader needs real OHLC columns, and `to_l1` now says so instead of raising
    a bare KeyError on 'close'.
    """
    from data.sources import VenueData
    f = vd_obj.frame
    s = pd.Series(f["price"].to_numpy(float),
                  index=pd.to_datetime(f["ts_ms"].to_numpy("int64"), unit="ms", utc=True))
    o = s.resample("1min").ohlc().dropna()
    from data.align import dt_to_ms
    frame = pd.DataFrame({
        "ts_ms": dt_to_ms(o.index),
        "open": o["open"].to_numpy(), "high": o["high"].to_numpy(),
        "low": o["low"].to_numpy(), "close": o["close"].to_numpy(),
        "volume": 1.0,
    }).reset_index(drop=True)
    return VenueData(vd_obj.venue, vd_obj.base, Fidelity.CANDLE_1M, frame, "resampled")


def test_worst_fidelity_wins(synth):
    """One candle venue caps the whole study at candle fidelity.

    Relabelling the tape venue TRADES is legitimate — a synthetic frame has
    exactly the trades schema (ts_ms/price/qty/aggressor_sell). Leaving it
    SYNTHETIC would (correctly) dominate the label and defeat the test.
    """
    vd, _, _ = synth
    names = list(vd)
    tape = vd[names[1]]
    original = tape.fidelity
    tape.fidelity = Fidelity.TRADES
    try:
        a = align_venues({names[0]: _as_candles(vd[names[0]]), names[1]: tape},
                         grid_ms=1000)
        assert a.attrs["fidelity"] == Fidelity.CANDLE_1M
    finally:
        tape.fidelity = original


def test_synthetic_label_dominates(synth):
    """A synthetic venue makes the whole run a validation run."""
    vd, _, _ = synth
    names = list(vd)
    a = align_venues({names[0]: _as_candles(vd[names[0]]), names[1]: vd[names[1]]},
                     grid_ms=1000)
    assert a.attrs["fidelity"] == Fidelity.SYNTHETIC


def test_dt_to_ms_is_resolution_agnostic():
    """Regression guard: `astype("int64") // 1_000_000` assumed nanoseconds.
    pandas 3.x resampling gives datetime64[us], so that returned SECONDS and
    the regime join silently matched nothing."""
    from data.align import dt_to_ms
    want = 1_764_720_060_000
    base = pd.DatetimeIndex([pd.Timestamp(want, unit="ms", tz="UTC")])
    for unit in ("ns", "us", "ms", "s"):
        got = dt_to_ms(base.as_unit(unit))[0]
        assert got == want, f"unit={unit} gave {got}, want {want}"


def test_regime_join_actually_matches(synth):
    """The join must attach real forecasts, not silently fill defaults."""
    from signal.regime import attach_regime
    vd, _, _ = synth
    sc = scan_pairs(align_venues(vd, grid_ms=100), fee_tier="vip", max_age_ms=300)
    idx = pd.date_range("2025-12-03", periods=48, freq="1h", tz="UTC")
    t0 = sc["ts_ms"].iloc[0]
    idx = pd.to_datetime(
        np.linspace(t0 - 3_600_000, sc["ts_ms"].iloc[-1], 48).astype("int64"),
        unit="ms", utc=True)
    vp = pd.DataFrame({"ann_vol_hat": np.linspace(0.4, 1.2, 48),
                       "vol_pct": np.linspace(10, 99, 48),
                       "vol_state": ["CALM"] * 24 + ["CRISIS"] * 24}, index=idx)
    out = attach_regime(sc, vp)
    assert (out["ann_vol_forecast"] > 0).mean() > 0.9, "join matched almost nothing"
    assert out["vol_state"].nunique() > 1, "regime labels did not vary"


def test_mislabelled_frame_raises_a_clear_error(synth):
    """A trade tape labelled CANDLE_1M must fail loudly, not with KeyError."""
    vd, _, _ = synth
    obj = list(vd.values())[0]
    original = obj.fidelity
    obj.fidelity = Fidelity.CANDLE_1M
    try:
        with pytest.raises(ValueError, match="cannot be read as candles"):
            to_l1(obj)
    finally:
        obj.fidelity = original


# --------------------------------------------------------------------------
# decay measurement
# --------------------------------------------------------------------------
def test_recovers_planted_half_life(cascade_only):
    vd, gt, _ = cascade_only
    sc = scan_pairs(align_venues(vd, grid_ms=50), fee_tier="vip", max_age_ms=300)
    dc = decay_curve(sc, episodes(sc, min_net_bps=2.0), anchor="peak", min_peak_bps=40.0)
    h = half_life_ms(dc)
    assert h["r2"] > 0.95, f"bad exponential fit, r2={h['r2']:.3f}"
    err = abs(h["half_life_ms"] / 1000.0 - gt.cascade_half_life_s) / gt.cascade_half_life_s
    assert err < 0.15, f"half-life off by {err:.1%}"


def test_regression_decay_must_be_fitted_on_gross_not_net(cascade_only):
    """net = gross - a constant cost floor. Fitting log(A*exp(-kt) - C) with a
    line reads as much faster decay than the truth. Fitting net understated
    planted half-lives by 12-25%; gross recovers them."""
    vd, gt, _ = cascade_only
    sc = scan_pairs(align_venues(vd, grid_ms=50), fee_tier="vip", max_age_ms=300)
    dc = decay_curve(sc, episodes(sc, min_net_bps=2.0), anchor="peak", min_peak_bps=40.0)
    gross = half_life_ms(dc, stat="median_gross_bps")["half_life_ms"] / 1000.0
    net = half_life_ms(dc, stat="median_net_bps")["half_life_ms"] / 1000.0
    assert net < gross, "net fit should be biased short relative to gross"
    assert abs(gross - gt.cascade_half_life_s) < abs(net - gt.cascade_half_life_s)


def test_regression_onset_is_not_the_peak(synth):
    """Episode onset is a threshold CROSSING, so the gap is still widening
    there. Anchoring decay at onset makes mean edge RISE for a few hundred ms
    and any exponential fit meaningless."""
    vd, _, _ = synth
    sc = scan_pairs(align_venues(vd, grid_ms=50), fee_tier="vip", max_age_ms=300)
    ep = episodes(sc, min_net_bps=2.0)
    assert "peak_ms" in ep.columns and "time_to_peak_ms" in ep.columns
    assert ep["time_to_peak_ms"].median() > 0, "peak should lag onset"
    assert (ep["peak_net_bps"] >= ep["onset_net_bps"] - 1e-9).all()


def test_magnitude_stratification_separates_processes(synth):
    """Small OU wiggle and large cascades have different half-lives; pooling
    them yields a curve that describes neither."""
    vd, _, _ = synth
    sc = scan_pairs(align_venues(vd, grid_ms=50), fee_tier="vip", max_age_ms=300)
    ep = episodes(sc, min_net_bps=2.0)
    small = half_life_ms(decay_curve(sc, ep, anchor="peak", max_peak_bps=40.0))
    large = half_life_ms(decay_curve(sc, ep, anchor="peak", min_peak_bps=40.0))
    assert large["half_life_ms"] > small["half_life_ms"]


# --------------------------------------------------------------------------
# fills / accounting
# --------------------------------------------------------------------------
def test_regression_legged_losses_reach_the_metrics(synth):
    """`funded` means inventory permitted the attempt, NOT that it completed.
    Conflating them dropped every legged loss and produced a 100% win rate with
    a strictly positive worst case — arithmetically guaranteed, and meaningless."""
    vd, _, _ = synth
    r = run_backtest(vd, Config(fee_tier="vip"), grid_ms=50, compute_vol=False,
                     fill_model="trade_through")
    m = r.metrics
    assert m["legged_pct"] > 5, "need legged attempts for this test to mean anything"
    assert m["win_rate_pct"] < 99.9, "100% win rate is the bug signature"
    assert m["worst_bps"] < 0, "a latency arb must have losing attempts"
    assert m["max_drawdown_usd"] < 0, "zero drawdown is the same bug"
    legged = r.fills[r.fills["legged"]]
    assert legged["funded"].all(), "legged attempts moved capital: funded=True"
    assert (legged["realized_bps"] < 0).any()


def test_regression_notional_is_capital_actually_at_risk(synth):
    """An earlier version fell back to the configured clip whenever matched size
    was zero, scaling every legged LOSS to the full notional while scaling each
    capped WIN to its smaller fill — negative dollars beside positive bps."""
    vd, _, _ = synth
    r = run_backtest(vd, Config(fee_tier="vip"), grid_ms=50, compute_vol=False,
                     fill_model="trade_through")
    f = r.fills
    assert (f.loc[f["no_fill"], "notional_usd"] == 0).all(), "no fill => no capital"
    assert (f.loc[f["no_fill"], "realized_usd"] == 0).all()
    both = f[f["both_filled"]]
    np.testing.assert_allclose(
        both["notional_usd"], both["matched_sz"] * both["buy_fill_px"], rtol=1e-6)


def test_fill_models_bracket_the_answer(synth):
    """optimistic is an upper bound; trade_through requires positive evidence of
    executable liquidity. The true answer lies between."""
    vd, _, _ = synth
    cfg = Config(fee_tier="vip")
    opt = run_backtest(vd, cfg, grid_ms=50, compute_vol=False,
                       fill_model="optimistic").metrics
    tt = run_backtest(vd, cfg, grid_ms=50, compute_vol=False,
                      fill_model="trade_through").metrics
    assert opt["fill_rate_pct"] >= tt["fill_rate_pct"]
    assert opt["legged_pct"] <= tt["legged_pct"]
    assert opt["mean_realized_bps"] >= tt["mean_realized_bps"]


def test_latency_monotonically_destroys_edge(synth):
    """The core claim of the whole repo. Must hold on synthetic data where we
    control the decay, or the engine is not measuring latency at all."""
    from backtest.engine import latency_sweep
    vd, _, _ = synth
    sw = latency_sweep(vd, Config(fee_tier="vip"),
                       profiles=[LatencyProfile(feed_ms=f * .3, decide_ms=f * .05,
                                                order_ms=f * .65, jitter_ms=max(.5, f * .25))
                                 for f in (5, 50, 500, 2000)],
                       grid_ms=50, fill_model="trade_through",
                       fixed_cooldown_ms=500)
    assert sw["mean_realized_bps"].iloc[0] > sw["mean_realized_bps"].iloc[-1]
    assert sw["legged_pct"].iloc[0] < sw["legged_pct"].iloc[-1]
    # Opportunity set held constant, so differences are latency and nothing else.
    assert sw["n_attempts"].nunique() == 1


def test_higher_fees_reduce_edge(synth):
    from backtest.engine import fee_tier_sweep
    vd, _, _ = synth
    sw = fee_tier_sweep(vd, Config(), gate="all", grid_ms=50).set_index("fee_tier")
    assert sw.loc["vip", "mean_realized_bps"] > sw.loc["retail", "mean_realized_bps"]


# --------------------------------------------------------------------------
# candidate selection / gate
# --------------------------------------------------------------------------
def test_cooldown_prevents_pseudo_replication(synth):
    """A 3s episode spans 60 rows on a 50ms grid. Counting each as a trade
    inflates n ~60x and makes any t-stat meaningless."""
    vd, _, _ = synth
    sc = scan_pairs(align_venues(vd, grid_ms=50), fee_tier="vip", max_age_ms=300)
    cfg = Config(fee_tier="vip", min_net_bps=2.0)
    raw = (sc["net_bps"] >= 2.0).sum()
    picked = select_candidates(sc, cfg, gate="all")
    assert len(picked) < raw
    gaps = np.diff(picked["ts_ms"].to_numpy("int64"))
    assert (gaps >= 2 * cfg.latency.total_ms - 1).all(), "cooldown violated"


def test_walkforward_rejects_one_fat_window():
    """The gate exists to catch a result carried by a single window — which is
    exactly what the real 2026-12-03 VIP run turned out to be."""
    n = 400
    ts = np.arange(n, dtype="int64") * 1_000 + 1_700_000_000_000
    bps = np.concatenate([np.full(300, -1.0), np.full(100, 40.0)])
    fills = pd.DataFrame({
        "ts_ms": ts, "realized_bps": bps,
        "realized_usd": bps * 10.0, "funded": True,
    })
    v = walkforward.evaluate(fills, n_windows=4, min_trades=30, t_stat_min=2.0,
                             bootstrap=500, seed=1)
    assert not v.passed
    assert any("not positive" in r for r in v.reasons)


def test_walkforward_requires_positive_dollars_not_just_bps():
    """Positive mean bps with negative dollars is a real outcome here (wins are
    size-capped on both legs, losses only on one). A bps-only gate would pass a
    cash-losing strategy."""
    n = 200
    ts = np.arange(n, dtype="int64") * 1_000 + 1_700_000_000_000
    bps = np.full(n, 2.0)
    usd = np.where(np.arange(n) % 2 == 0, 1.0, -3.0)   # positive bps, negative cash
    v = walkforward.evaluate(
        pd.DataFrame({"ts_ms": ts, "realized_bps": bps, "realized_usd": usd,
                      "funded": True}),
        n_windows=4, min_trades=30, t_stat_min=2.0, bootstrap=500, seed=1)
    assert not v.passed
    assert any("dollar total" in r for r in v.reasons)


def test_min_z_rejects_a_structural_basis_but_keeps_a_real_deviation():
    """A pair with a permanent premium is not an arbitrage, however wide.

    Bybit's tape runs ~4.85bps under Binance's at the median, so a net_bps
    filter alone fires on every row of that pair forever. `dislocation_z` is
    what separates "this gap is large" from "this gap is unusual", and this is
    the test that the selector actually uses it.
    """
    import numpy as np
    import pandas as pd
    from core.config import Config
    from backtest.engine import select_candidates

    n = 400
    scan = pd.DataFrame({
        "ts_ms": np.arange(n, dtype="int64") * 10_000,
        "buy_venue": "bybit", "sell_venue": "binance",
        "net_bps": 5.0, "gross_bps": 5.0,
        # permanently wide, never unusual -- except for one genuine spike
        "dislocation_z": np.concatenate([np.zeros(n - 1), [8.0]]),
    })
    cfg = Config(min_net_bps=2.0)
    assert len(select_candidates(scan, cfg, cooldown_ms=0)) == n, \
        "without min_z the structural basis is taken on every row"
    picked = select_candidates(scan, cfg, cooldown_ms=0, min_z=3.0)
    assert len(picked) == 1, f"min_z should keep only the deviation, got {len(picked)}"
    assert picked["dislocation_z"].iloc[0] == 8.0

    with pytest.raises(ValueError, match="dislocation_z"):
        select_candidates(scan.drop(columns=["dislocation_z"]), cfg, min_z=3.0)


def test_carry_on_a_hedged_book_is_a_credit_not_a_charge():
    """The sign, which is the only interesting thing about this function.

    The deployment gate charged funding as a 3.00bps/day COST. Measured mean
    funding over 2020-2026 is +2.98bps/day and a hedged book is SHORT the perp,
    so it collects that. Getting this backwards put 6,858bps of phantom cost on
    a 2,151bps opportunity. CONTRACT 26.
    """
    from core.fees import net_carry_bps_per_day

    # measured full-history funding, 10.874% annualized, at zero opportunity cost
    credit = net_carry_bps_per_day(0.10874, risk_free_ann=0.0)
    assert credit > 0, "a short-perp hedge collects positive funding"
    assert credit == pytest.approx(0.10874 / 365 * 1e4 * 0.529, rel=1e-9)

    # the risk-free rate is what actually costs you, on the WHOLE book
    assert net_carry_bps_per_day(0.0, risk_free_ann=0.04) == pytest.approx(-1.0959, abs=1e-3)

    # rising rates eat the credit; the crossover is real and must not be hidden.
    # 2026 funding ran +0.93bps/DAY, which is 0.93/1e4*365 = 3.39% annualized --
    # the per-day and annualized forms are easy to swap and this one is the input.
    assert net_carry_bps_per_day(0.10874, risk_free_ann=0.04) > 0
    assert net_carry_bps_per_day(0.93 / 1e4 * 365, risk_free_ann=0.05) < 0
    assert net_carry_bps_per_day(0.93 / 1e4 * 365, risk_free_ann=0.0) > 0

    # unhedged is strictly worse than hedged whenever funding is positive,
    # because dropping the hedge drops the income, not the capital commitment
    for rf in (0.0, 0.02, 0.05):
        assert (net_carry_bps_per_day(0.10874, rf, hedged=False)
                < net_carry_bps_per_day(0.10874, rf, hedged=True))

    # a share outside [0, 1] is a mistake, not something to silently clip
    with pytest.raises(ValueError, match="fraction of the book"):
        net_carry_bps_per_day(0.05, btc_share=1.4)
