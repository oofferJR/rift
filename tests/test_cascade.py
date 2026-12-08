"""Tests for the futures panel, the liquidation proxy, and cascade prediction."""
from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd
import pytest

from core.logit import auc, average_precision, fit_logit, lift_at, score_all
from data.panel import FEATURE_SETS, derive_features, feature_columns
from signal import basis
from signal.cascade import label_cascade, purged_walkforward


# ---------------------------------------------------------------------------
# Synthetic panel: enough structure to exercise every code path deterministically
# ---------------------------------------------------------------------------
def _panel(n_days: int = 40, seed: int = 3, cascade_days=(10, 25)) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    per_day = 288
    n = n_days * per_day
    ts = 1_700_000_000_000 + np.arange(n) * 300_000
    # Vol clusters, and the planted cascade days get a big 1-minute move.
    vol = 0.0004 * np.exp(rng.normal(0, 0.3, n).cumsum() * 0.02)
    ret = rng.normal(0, 1, n) * vol
    px = 50_000 * np.exp(ret.cumsum())
    maxabs = np.abs(ret) * 1.8
    minret = -np.abs(ret) * 1.8
    for d in cascade_days:
        sl = slice(d * per_day + 100, d * per_day + 140)
        maxabs[sl] *= 12.0
        minret[sl] *= 12.0
    oi = 5e9 * np.exp(rng.normal(0, 0.01, n).cumsum())
    p = pd.DataFrame({
        "ts_ms": ts, "perp": px, "spot": px * (1 + 1e-4 * rng.normal(0, 1, n)),
        "mark": px, "high": px * 1.001, "low": px * 0.999,
        "basis_bps": -4.5 + rng.normal(0, 1, n),
        "basis_mean_bps": -4.5, "basis_absmax_bps": 5.0,
        "premium_bps": -4.0 + rng.normal(0, 1, n),
        "volume": np.abs(rng.normal(20, 5, n)), "trades": 3000.0,
        "taker_buy_volume": np.abs(rng.normal(10, 3, n)),
        "rv_bar": ret ** 2, "n_min": 5.0,
        "max_abs_min_ret": maxabs, "min_min_ret": minret,
        "open_interest": oi / 50_000, "open_interest_usd": oi,
        "toptrader_account_ls": 2.0 + rng.normal(0, .2, n),
        "toptrader_position_ls": 1.5 + rng.normal(0, .2, n),
        "all_account_ls": 2.5 + rng.normal(0, .2, n),
        "taker_vol_ls": 1.0 + rng.normal(0, .1, n),
        "depth_0p2pct_usd": 4e7 * np.exp(rng.normal(0, .1, n)),
        "depth_1pct_usd": 2e8, "depth_5pct_usd": 9e8,
        "depth_imb_0p2pct": rng.normal(0, .1, n), "depth_imb_1pct": rng.normal(0, .1, n),
        "bid_0p2pct_usd": 2e7, "ask_0p2pct_usd": 2e7,
        "funding_rate": 5e-5, "funding_age_min": 60.0, "funding_ann": 0.055,
    })
    p["volume_usd"] = p["volume"] * p["perp"]
    p["taker_buy_share"] = p["taker_buy_volume"] / p["volume"]
    p["day"] = pd.to_datetime(p["ts_ms"], unit="ms", utc=True).dt.date.astype(str)
    return derive_features(p, bar="5min")


# ---------------------------------------------------------------------------
# Labels: the forward window must be strictly forward
# ---------------------------------------------------------------------------
def test_label_is_strictly_forward():
    """A spike at bar k must label bars BEFORE k and never bar k itself."""
    p = _panel(n_days=6, cascade_days=())
    p["max_abs_min_ret"] = 0.0
    spike = 3 * 288 + 50
    p.loc[spike, "max_abs_min_ret"] = 0.05
    y = label_cascade(p, horizon_min=60, threshold=0.005, kind="abs")
    assert y.iloc[spike] == 0, "bar containing the spike must not be labelled 1"
    assert y.iloc[spike - 1] == 1, "the bar immediately before must be labelled 1"
    assert y.iloc[spike - 12] == 1, "12 bars (60 min) before is still in range"
    assert y.iloc[spike - 13] == 0, "13 bars before is out of the 60-min horizon"


def test_label_down_only_ignores_rallies():
    p = _panel(n_days=6, cascade_days=())
    p["max_abs_min_ret"] = 0.0
    p["min_min_ret"] = 0.0
    up = 2 * 288 + 50
    p.loc[up, "max_abs_min_ret"] = 0.05        # a big UP move only
    y_abs = label_cascade(p, 60, 0.005, "abs")
    y_dn = label_cascade(p, 60, 0.005, "down")
    assert y_abs.iloc[up - 1] == 1
    assert y_dn.iloc[up - 1] == 0, "an up move must not be a down cascade"


def test_label_tail_is_nan_not_zero():
    """The last horizon of bars cannot be labelled and must not be called 0."""
    p = _panel(n_days=5, cascade_days=())
    y = label_cascade(p, horizon_min=60, threshold=0.005)
    assert y.iloc[-1] != y.iloc[-1], "final bar label must be NaN"
    assert y.tail(12).isna().all(), "the whole final horizon must be NaN"


# ---------------------------------------------------------------------------
# Walk-forward: the purge is the thing that makes it out-of-sample
# ---------------------------------------------------------------------------
def test_walkforward_is_out_of_sample():
    p = _panel(n_days=60)
    y = label_cascade(p, 60, 0.005)
    cols = feature_columns("vol")
    wf = purged_walkforward(p, y, cols, train_days=20, test_days=10, min_pos=5)
    train_days_seen = set()
    for _, f in wf.folds[wf.folds["fitted"]].iterrows():
        train_days_seen.add(f["test_start"])
    oos_days = set(wf.oos["day"])
    assert oos_days, "walk-forward produced no out-of-sample rows"
    # Every OOS day must be at or after the first test window, never in the
    # initial training block.
    first_test = min(wf.folds[wf.folds["fitted"]]["test_start"])
    assert min(oos_days) >= first_test


def test_walkforward_purges_the_boundary():
    """Training rows whose forward label reaches the test window must be dropped."""
    p = _panel(n_days=50)
    y = label_cascade(p, 120, 0.005)      # long horizon -> more to purge
    wf = purged_walkforward(p, y, feature_columns("vol"), train_days=20,
                            test_days=10, min_pos=5)
    assert wf.n_purged > 0, "a 120-min horizon must purge boundary rows"


def test_walkforward_refuses_to_fit_on_too_few_events():
    p = _panel(n_days=40, cascade_days=())
    p["max_abs_min_ret"] = 1e-6          # no events anywhere
    y = label_cascade(p, 60, 0.005)
    with pytest.raises(ValueError, match="positive labels"):
        purged_walkforward(p, y, feature_columns("vol"), train_days=20,
                           test_days=10, min_pos=20)


# ---------------------------------------------------------------------------
# Logistic fitter
# ---------------------------------------------------------------------------
def test_logit_recovers_known_coefficients():
    rng = np.random.default_rng(5)
    n = 6000
    X = rng.normal(size=(n, 3))
    true = np.array([1.5, -1.0, 0.0])
    pr = 1 / (1 + np.exp(-(-1.5 + X @ true)))
    y = (rng.uniform(size=n) < pr).astype(float)
    f = fit_logit(X, y, names=["a", "b", "c"], l2=1e-6)
    assert f.converged
    assert abs(f.beta[1] - 1.5) < 0.15
    assert abs(f.beta[2] + 1.0) < 0.15
    assert abs(f.z[3]) < 2.5, "the null feature must not be significant"


def test_logit_clustering_inflates_se_when_residuals_correlate():
    """Clustered SEs must exceed plain robust SEs when clusters are correlated.

    This is the whole justification for clustering. Built with a cluster-level
    random effect so the within-cluster residuals genuinely co-move; with
    independent rows the two estimators agree and the test would prove nothing.
    """
    rng = np.random.default_rng(9)
    n_cl, per = 60, 50
    cl = np.repeat(np.arange(n_cl), per)
    x = rng.normal(size=n_cl * per)
    shock = np.repeat(rng.normal(0, 2.0, n_cl), per)     # cluster-level shock
    pr = 1 / (1 + np.exp(-(-1.0 + 0.5 * x + shock)))
    y = (rng.uniform(size=n_cl * per) < pr).astype(float)
    fc = fit_logit(x[:, None], y, names=["x"], l2=1e-6, clusters=cl)
    fr = fit_logit(x[:, None], y, names=["x"], l2=1e-6)
    assert fc.se[0] > fr.se[0] * 1.5, "intercept SE must inflate under clustering"
    assert fc.n_clusters == n_cl


def test_logit_l2_shrinks_slopes_but_not_intercept():
    rng = np.random.default_rng(4)
    X = rng.normal(size=(2000, 2))
    y = (rng.uniform(size=2000) < 1 / (1 + np.exp(-(X @ [2.0, -2.0])))).astype(float)
    loose = fit_logit(X, y, l2=1e-8)
    tight = fit_logit(X, y, l2=500.0)
    assert np.abs(tight.beta[1:]).sum() < np.abs(loose.beta[1:]).sum()
    # Intercept is unpenalized, so the predicted base rate stays honest.
    assert abs(tight.predict(X).mean() - y.mean()) < 0.05


def test_auc_and_lift_edge_cases():
    y = np.array([0, 0, 1, 1])
    assert auc(y, np.array([0.1, 0.2, 0.8, 0.9])) == 1.0
    assert auc(y, np.array([0.9, 0.8, 0.2, 0.1])) == 0.0
    assert auc(y, np.array([0.5, 0.5, 0.5, 0.5])) == 0.5, "all ties -> 0.5"
    assert np.isnan(auc(np.zeros(4), np.arange(4.0))), "no positives -> nan"
    # A perfect ranker's top decile is all positives, so lift = 1/base_rate.
    yy = np.zeros(1000); yy[:100] = 1
    s = np.linspace(1, 0, 1000)
    assert abs(lift_at(yy, s, 0.1) - 10.0) < 1e-9


def test_scores_report_base_rate():
    """Every score dict must carry the base rate; lift is meaningless without it."""
    y = np.zeros(500); y[:5] = 1
    sc = score_all(y, np.random.default_rng(1).uniform(size=500))
    assert abs(sc["base_rate"] - 0.01) < 1e-12
    assert sc["n_pos"] == 5


# ---------------------------------------------------------------------------
# Liquidation proxy
# ---------------------------------------------------------------------------
def test_liquidation_proxy_only_counts_oi_destruction():
    """Rising OI must never register as liquidation."""
    p = _panel(n_days=5, cascade_days=())
    p["open_interest_usd"] = np.linspace(5e9, 6e9, len(p))   # monotonically rising
    d = derive_features(p, bar="5min")
    assert (d["oi_destroyed_usd"].fillna(0) == 0).all(), \
        "OI that only rises cannot destroy any position"
    assert (d["liq_long_usd"].fillna(0) == 0).all()


def test_liquidation_proxy_splits_longs_from_shorts_by_direction():
    p = _panel(n_days=5, cascade_days=())
    n = len(p)
    # OI falls throughout; price falls in the first half, rises in the second.
    p["open_interest_usd"] = np.linspace(6e9, 5e9, n)
    px = np.concatenate([np.linspace(50_000, 45_000, n // 2),
                         np.linspace(45_000, 50_000, n - n // 2)])
    p["perp"] = px
    d = derive_features(p, bar="5min")
    first, second = slice(1, n // 2), slice(n // 2 + 1, n)
    assert d["liq_long_usd"].iloc[first].sum() > 0, "falling price -> long liquidations"
    assert d["liq_short_usd"].iloc[first].sum() == 0
    assert d["liq_short_usd"].iloc[second].sum() > 0, "rising price -> short liquidations"
    assert d["liq_long_usd"].iloc[second].sum() == 0


# ---------------------------------------------------------------------------
# Basis
# ---------------------------------------------------------------------------
def test_perp_leg_is_cheaper_than_spot_leg():
    """Regression guard: the perp leg once fell back to spot fees, overstating cost."""
    all_taker = basis.roundtrip_cost_bps("retail")
    assert all_taker < 4 * 10.0, "perp fees must not be charged at spot rates"
    assert all_taker == pytest.approx(30.0)
    assert basis.roundtrip_cost_bps("vip") < basis.roundtrip_cost_bps("retail")
    assert (basis.roundtrip_cost_bps("vip", maker_entry=True, maker_exit=True)
            < basis.roundtrip_cost_bps("vip"))


def test_carry_pnl_sign_follows_funding():
    """Long spot / short perp must EARN positive funding, not pay it."""
    p = _panel(n_days=40, cascade_days=())
    p["basis_bps"] = -4.5                     # flat basis: isolate the funding term
    hi = p.assign(funding_ann=0.20)
    lo = p.assign(funding_ann=-0.20)
    r_hi = basis.carry_study(hi, tier="vip", hold_hours=168.0)
    r_lo = basis.carry_study(lo, tier="vip", hold_hours=168.0)
    assert r_hi.gross_funding_bps > 0
    assert r_lo.gross_funding_bps < 0
    assert r_hi.net_bps > r_lo.net_bps


def test_carry_drift_sign_is_short_perp():
    """Regression guard: the drift term was once signed as if long the perp."""
    p = _panel(n_days=40, cascade_days=())
    p["funding_ann"] = 0.0
    n = len(p)
    # Basis RISES over the window. A short-perp book must LOSE on that.
    p["basis_bps"] = np.linspace(-8.0, 0.0, n)
    r = basis.carry_study(p, tier="vip", hold_hours=168.0)
    assert r.basis_drift_bps < 0, "rising basis must hurt a short-perp book"


def test_convergence_gross_is_positive_when_deviation_reverts():
    """Regression guard: a double sign flip once made reversion read as a loss."""
    rng = np.random.default_rng(2)
    p = _panel(n_days=60, cascade_days=())
    n = len(p)
    # Strongly mean-reverting basis around a constant level.
    b = np.zeros(n)
    for i in range(1, n):
        b[i] = 0.7 * b[i - 1] + rng.normal(0, 2.0)
    p["basis_bps"] = -4.5 + b
    t = basis.convergence_study(p, tier="vip", maker_entry=True, maker_exit=True,
                                lookback_bars=288)
    assert len(t) > 10
    assert t["gross_bps"].mean() > 0, \
        "entering against a mean-reverting deviation must profit before fees"
    assert t.attrs["win_rate_is_structural"] is True


def test_basis_half_life_recovers_planted_ar1():
    """A planted AR(1) must be recovered within tolerance."""
    rng = np.random.default_rng(6)
    n = 20_000
    phi = 0.95                                  # 5-min bars
    x = np.zeros(n)
    for i in range(1, n):
        x[i] = phi * x[i - 1] + rng.normal(0, 1)
    hl, r2, ar1 = basis.half_life(pd.Series(x), bar_min=5.0, max_lag=40)
    expected = -np.log(2) / np.log(phi) * 5.0   # ~67.6 min
    assert r2 > 0.95
    assert abs(hl - expected) / expected < 0.15, f"got {hl:.1f}, expected {expected:.1f}"


# ---------------------------------------------------------------------------
# Feature-set bookkeeping
# ---------------------------------------------------------------------------
def test_every_declared_feature_exists_in_the_panel():
    """A typo in FEATURE_SETS would otherwise surface as a silent dropna.

    Two sets -- `levels` and `hand` -- are built by signal.levels rather than by
    data.panel, so the panel is passed through that builder before the check.
    The guarantee is unchanged: every declared column must be produced by some
    builder in the repo. Excluding those two sets instead would leave the newest
    feature block as the only one a typo could silently empty.
    """
    from signal.levels import HandLevels, derive_level_features

    p = _panel(n_days=35)
    hand = HandLevels.from_records([{"price": float(p["perp"].median()),
                                     "as_of": "2000-01-01T00:00:00Z"}])
    p = derive_level_features(p, hand=hand)
    missing = {s: [c for c in cols if c not in p.columns]
               for s, cols in FEATURE_SETS.items()}
    missing = {k: v for k, v in missing.items() if v}
    assert not missing, f"declared features absent from panel: {missing}"


def test_feature_columns_dedupes_and_rejects_unknown():
    cols = feature_columns("vol", "vol", "flow")
    assert len(cols) == len(set(cols))
    with pytest.raises(KeyError, match="unknown feature set"):
        feature_columns("not_a_set")


def test_derive_features_leaves_no_infinities():
    """Regression guard: a zero denominator produced -inf and poisoned a column."""
    p = _panel(n_days=20, cascade_days=())
    p.loc[5:9, "volume_usd"] = 0.0
    p.loc[12, "depth_0p2pct_usd"] = 0.0
    p.loc[15, "open_interest_usd"] = 0.0
    d = derive_features(p, bar="5min")
    num = d.select_dtypes(include=[np.number])
    assert not np.isinf(num.to_numpy()).any(), "no feature may contain +/-inf"


# ---------------------------------------------------------------------------
# Data-convention guard. Needs cached data; skipped when absent.
# ---------------------------------------------------------------------------
def test_metrics_stamps_interval_end():
    """`metrics` stamps the interval END; klines stamp the START.

    This is the convention the whole panel join rests on, and it is the one
    arXiv:2608.03616 Appendix A reports as a source of spurious predictive
    power when got wrong. Rather than trust it, measure it: the metrics taker
    long/short ratio at T must match the kline-derived ratio of the bar
    STARTING at T-5min, and match nothing else. If Binance ever changes the
    convention this test fails loudly instead of the model quietly improving.
    """
    from datetime import date as _date

    from core.config import LAKE
    day = _date(2026, 12, 3)
    mp = LAKE / "binance_um" / "BTCUSDT" / "metrics" / f"{day.isoformat()}.parquet"
    kp = LAKE / "binance_um" / "BTCUSDT" / "klines_1m" / f"{day.isoformat()}.parquet"
    if not (mp.exists() and kp.exists()):
        pytest.skip("cached futures data not present")

    m = pd.read_parquet(mp).set_index("ts_ms")["taker_vol_ls"]
    k = pd.read_parquet(kp)
    k["bar"] = (k["ts_ms"] // 300_000) * 300_000
    g = k.groupby("bar").agg(buy=("taker_buy_volume", "sum"), vol=("volume", "sum"))
    kl = g["buy"] / (g["vol"] - g["buy"])

    corr = {}
    for lag_min in (-10, -5, 0, 5, 10):
        sh = kl.copy()
        sh.index = sh.index - lag_min * 60_000
        j = pd.concat([m.rename("met"), sh.rename("kl")], axis=1).dropna()
        corr[lag_min] = j["met"].corr(j["kl"])

    assert corr[-5] > 0.99, f"expected near-perfect match at -5min, got {corr}"
    assert max(v for k_, v in corr.items() if k_ != -5) < 0.5, \
        f"-5min must be the unique match, got {corr}"
