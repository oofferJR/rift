"""Volatility estimator and forecaster invariants."""
from __future__ import annotations

import numpy as np
import pytest

from vol.garch import fit_ewma, fit_garch
from vol.har import fit_har, har_target, rolling_forecast
from vol.realized import realized_measures


def _clustering_path(seconds=40 * 24 * 3600, seed=11, base_vol=0.70, skew=0.0):
    """Price path with AR(1) log-volatility, so RV is genuinely predictable.

    Needed for any test about HAR COEFFICIENTS. On constant-vol iid data there is
    no predictable variation in RV, every HAR coefficient is noise, and ratios of
    them are undefined — an early version of the leverage-effect test divided two
    such coefficients and got -16, which said nothing about the estimator.

    `skew` injects a leverage effect: negative returns get amplified volatility,
    so RS- should dominate RS+ when skew > 0 and match it when skew == 0.
    """
    rng = np.random.default_rng(seed)
    hours = seconds // 3600
    lv = np.empty(hours); lv[0] = np.log(base_vol)
    for i in range(1, hours):
        lv[i] = 0.99 * lv[i - 1] + 0.01 * np.log(base_vol) + rng.normal(0, 0.08)
    ts_parts, px_parts, p0 = [], [], 42_000.0
    t0 = 1_700_000_000_000
    for i in range(hours):
        sig = np.exp(lv[i]) / np.sqrt(365 * 24 * 3600)
        r = rng.normal(0, sig, 3600)
        if skew:
            r = np.where(r < 0, r * (1.0 + skew), r)
        path = p0 * np.exp(np.cumsum(r)); p0 = path[-1]
        ts_parts.append(t0 + i * 3_600_000 + np.arange(3600) * 1000)
        px_parts.append(path)
    return (np.concatenate(ts_parts).astype("int64"), np.concatenate(px_parts))


def _path(ann_vol=0.70, seconds=10 * 24 * 3600, seed=3, jump_at=None):
    rng = np.random.default_rng(seed)
    ts = (1_700_000_000_000 + np.arange(seconds) * 1000).astype("int64")
    r = rng.normal(0, ann_vol / np.sqrt(365 * 24 * 3600), seconds)
    if jump_at is not None:
        r[jump_at] += 0.03
    return ts, 42_000 * np.exp(np.cumsum(r))


def test_semivariance_decomposes_rv_exactly():
    """RV = RS+ + RS- is an identity, not an approximation."""
    ts, px = _path()
    m = realized_measures(ts, px, interval_min=5.0, bar="1D")
    assert len(m) > 5
    np.testing.assert_allclose(m["rv"], m["rs_pos"] + m["rs_neg"], rtol=1e-10)


def test_jump_isolated_on_the_jump_day():
    ts, px = _path(jump_at=5 * 24 * 3600 + 100)
    m = realized_measures(ts, px, interval_min=5.0, bar="1D")
    jd = m.index[5]
    assert m.loc[jd, "jump"] > 0
    assert m.loc[jd, "jump"] == m["jump"].max()
    # Bipower variation is jump-robust, so it must stay below RV on that day.
    assert m.loc[jd, "bv"] < m.loc[jd, "rv"]


def test_annualized_vol_recovers_input():
    ts, px = _path(ann_vol=0.70)
    m = realized_measures(ts, px, interval_min=5.0, bar="1D")
    assert 0.55 < m["ann_vol"].median() < 0.90


def test_har_target_is_strictly_forward_and_tail_is_nan():
    """The target must look forward and must NOT be filled at the tail."""
    ts, px = _path(seconds=40 * 24 * 3600)
    m = realized_measures(ts, px, interval_min=5.0, bar="1h")
    y = har_target(m, horizon=4)
    assert y.iloc[-4:].isna().all(), "tail target must stay NaN, not be ffilled"
    # row t holds the mean of rv over (t, t+h]
    expect = m["rv"].iloc[1:5].mean()
    assert np.isclose(np.exp(y.iloc[0]), expect, rtol=1e-9)


def test_har_rolling_forecast_has_no_lookahead():
    """A forecast must be unchanged by anything that happens after it."""
    ts, px = _clustering_path(seconds=60 * 24 * 3600, seed=11)
    m = realized_measures(ts, px, interval_min=5.0, bar="1h")
    full = rolling_forecast(m, horizon=1, model="har_rv", lags=(1, 8, 24),
                            min_train=200, refit_every=24, bar_minutes=60.0)
    cut = len(m) - 100
    trunc = rolling_forecast(m.iloc[:cut], horizon=1, model="har_rv", lags=(1, 8, 24),
                             min_train=200, refit_every=24, bar_minutes=60.0)
    common = full.index.intersection(trunc.index)
    assert len(common) > 50
    np.testing.assert_allclose(full.loc[common, "rv_hat"],
                               trunc.loc[common, "rv_hat"], rtol=1e-9)


def test_har_retransformation_is_applied():
    """predict_rv must exceed exp(predict_log): the +sigma^2/2 correction."""
    ts, px = _path(seconds=40 * 24 * 3600)
    m = realized_measures(ts, px, interval_min=5.0, bar="1h")
    f = fit_har(m, horizon=1, model="har_rv", lags=(1, 8, 24), bar_minutes=60.0)
    from vol.har import har_features
    X = har_features(m, lags=(1, 8, 24), model="har_rv").dropna().iloc[:20]
    assert f.sigma2 > 0
    assert (f.predict_rv(X) > np.exp(f.predict_log(X))).all()


@pytest.mark.parametrize("alpha,beta", [(0.08, 0.90), (0.15, 0.80)])
def test_garch_recovers_parameters(alpha, beta):
    """Regression guard: fitting raw returns stalled at x0 because omega ~1e-6
    and beta ~0.9 are 6 orders apart. Variance-normalized MLE fixed it."""
    rng = np.random.default_rng(5)
    n, omega = 6000, 1e-6
    s2 = np.empty(n); r = np.empty(n); s2[0] = omega / (1 - alpha - beta)
    for t in range(n):
        if t:
            s2[t] = omega + alpha * r[t - 1] ** 2 + beta * s2[t - 1]
        r[t] = rng.normal(0, np.sqrt(s2[t]))
    f = fit_garch(r, bar_minutes=60.0)
    assert abs(f.params["alpha"] - alpha) < 0.05
    assert abs(f.params["beta"] - beta) < 0.06
    assert f.params["alpha"] != 0.05 or alpha == 0.05  # not stuck at the start


def test_garch_loglik_on_raw_scale_beats_ewma():
    """Regression guard: loglik was reported on the normalized scale, making it
    incomparable to EWMA (-5404 vs +14377). Needs the Jacobian correction."""
    rng = np.random.default_rng(5)
    n, omega, alpha, beta = 5000, 1e-6, 0.08, 0.90
    s2 = np.empty(n); r = np.empty(n); s2[0] = omega / (1 - alpha - beta)
    for t in range(n):
        if t:
            s2[t] = omega + alpha * r[t - 1] ** 2 + beta * s2[t - 1]
        r[t] = rng.normal(0, np.sqrt(s2[t]))
    assert fit_garch(r, bar_minutes=60.0).loglik > fit_ewma(r, bar_minutes=60.0).loglik


def _rs_ratio(ts, px):
    m = realized_measures(ts, px, interval_min=5.0, bar="1h")
    f = fit_har(m, horizon=1, model="har_rs", lags=(1, 8, 24), bar_minutes=60.0)
    return (f.beta[f.names.index("log_rs_neg_d")],
            f.beta[f.names.index("log_rs_pos_d")])


def test_no_spurious_leverage_effect_on_symmetric_data():
    """The estimator must report asymmetry only when it is really there.

    Real BTC hourly bars give RS- about 5x RS+ (the leverage effect). Symmetric
    innovations must come back roughly 1x, or every asymmetry finding is an
    artifact of the estimator rather than a property of the market.
    """
    neg, pos = _rs_ratio(*_clustering_path(seconds=90 * 24 * 3600, seed=23, skew=0.0))
    assert neg > 0 and pos > 0, f"coefficients should be positive: {neg:.3f}, {pos:.3f}"
    assert 0.4 < neg / pos < 2.5, f"spurious asymmetry: {neg / pos:.2f}"


def test_detects_real_leverage_effect_when_planted():
    """The other half of the same claim: when downside vol IS amplified, RS-
    must dominate. A test that only checks the null can pass on a dead model."""
    neg, pos = _rs_ratio(*_clustering_path(seconds=90 * 24 * 3600, seed=23, skew=0.8))
    assert neg / pos > 1.5, f"failed to detect planted leverage effect: {neg / pos:.2f}"
