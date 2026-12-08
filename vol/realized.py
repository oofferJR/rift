"""Realized volatility estimators from intraday prices.

Everything here maps a stream of (ts_ms, price) into per-bar realized measures.
A "bar" is whatever coarse interval you are forecasting at — a day for regime
work, an hour for the intraday gating this repo actually needs. Nothing assumes
a trading calendar, because crypto has none: annualization is 365*24h flat.

Estimator choices and why:
  RV      sum of squared intraday returns. The workhorse. Biased upward by
          microstructure noise, which is why sampling interval matters.
  BV      bipower variation. Robust to jumps, so RV-BV isolates the jump part.
  J       jump component, max(RV-BV, 0). Jumps forecast future vol differently
          than continuous vol does, which is the whole point of HAR-J.
  RS+/RS- realized semivariance, split by return sign. RS- (downside) carries
          most of the predictive content in crypto — the leverage effect — and
          RV = RS+ + RS- exactly, so the split is free information.
  Parkinson / Garman-Klass  OHLC-only fallbacks for when all you have is candles.
          Roughly 5-7x more efficient than close-to-close at the same frequency.

Sampling frequency: the literature converges on 5-minute sampling for Bitcoin as
the best in-sample-fit/noise tradeoff, so that is the default. `signature_plot`
is here so you can re-derive that on your own data rather than taking it on
faith — if your venue's book is thinner than Binance's, your optimal sampling is
slower than 5 minutes.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

MS_PER_MIN = 60_000
MINUTES_PER_YEAR = 365.0 * 24.0 * 60.0


def _as_series(ts_ms, px) -> pd.Series:
    s = pd.Series(np.asarray(px, dtype=float),
                  index=pd.to_datetime(np.asarray(ts_ms, dtype="int64"), unit="ms", utc=True))
    return s[~s.index.duplicated(keep="last")].sort_index()


def sample_prices(ts_ms, px, interval_min: float = 5.0) -> pd.Series:
    """Last price in each `interval_min` bucket. Previous-tick interpolation.

    Previous-tick (not linear) on purpose: linear interpolation of prices
    manufactures returns that never happened and biases RV downward, which would
    flatter every vol forecast downstream.
    """
    s = _as_series(ts_ms, px)
    if s.empty:
        return s
    rule = f"{int(round(interval_min * 60))}s"
    return s.resample(rule).last().ffill().dropna()


def _log_returns(sampled: pd.Series) -> pd.Series:
    return np.log(sampled).diff().dropna()


def realized_measures(ts_ms, px, interval_min: float = 5.0,
                      bar: str = "1h") -> pd.DataFrame:
    """Per-bar realized measures from a tick/price stream.

    Returns a DataFrame indexed by bar end (UTC) with columns:
      rv, bv, jump, rs_pos, rs_neg, n_obs, ann_vol
    `rv` and friends are VARIANCES over one bar. `ann_vol` is the annualized vol
    decimal implied by that bar's rv, which is the human-readable version.
    """
    sampled = sample_prices(ts_ms, px, interval_min)
    r = _log_returns(sampled)
    if r.empty:
        return pd.DataFrame(columns=["rv", "bv", "jump", "rs_pos", "rs_neg",
                                     "n_obs", "ann_vol"])

    g = r.groupby(pd.Grouper(freq=bar))

    def _bv(x: pd.Series) -> float:
        a = x.to_numpy()
        if a.size < 2:
            return np.nan
        # mu1 = E|Z| for standard normal; scaling makes BV consistent for
        # integrated variance in the absence of jumps.
        mu1 = np.sqrt(2.0 / np.pi)
        scale = (a.size / (a.size - 1.0)) / (mu1 ** 2)
        return float(scale * np.sum(np.abs(a[1:]) * np.abs(a[:-1])))

    out = pd.DataFrame({
        "rv": g.apply(lambda x: float(np.sum(x.to_numpy() ** 2))),
        "bv": g.apply(_bv),
        "rs_pos": g.apply(lambda x: float(np.sum(np.clip(x.to_numpy(), 0, None) ** 2))),
        "rs_neg": g.apply(lambda x: float(np.sum(np.clip(x.to_numpy(), None, 0) ** 2))),
        "n_obs": g.size().astype(float),
    })
    out = out[out["n_obs"] >= 2].copy()
    out["jump"] = np.maximum(out["rv"] - out["bv"].fillna(out["rv"]), 0.0)

    bar_min = pd.Timedelta(bar).total_seconds() / 60.0
    out["ann_vol"] = np.sqrt(np.maximum(out["rv"], 0.0) * (MINUTES_PER_YEAR / bar_min))
    return out.dropna(subset=["rv"])


def parkinson_variance(high: np.ndarray, low: np.ndarray) -> np.ndarray:
    """OHLC range estimator. Use when you only have candles, not ticks."""
    h, l = np.asarray(high, float), np.asarray(low, float)
    with np.errstate(divide="ignore", invalid="ignore"):
        v = np.log(h / l) ** 2 / (4.0 * np.log(2.0))
    return np.nan_to_num(v, nan=0.0, posinf=0.0)


def garman_klass_variance(o, h, l, c) -> np.ndarray:
    """Adds the open-close term to Parkinson. Slightly more efficient, and more
    sensitive to bad opens — crypto candle feeds sometimes stamp a stale open."""
    o, h, l, c = (np.asarray(x, float) for x in (o, h, l, c))
    with np.errstate(divide="ignore", invalid="ignore"):
        v = 0.5 * np.log(h / l) ** 2 - (2.0 * np.log(2.0) - 1.0) * np.log(c / o) ** 2
    return np.nan_to_num(np.maximum(v, 0.0), nan=0.0, posinf=0.0)


def annualize(variance_per_bar: np.ndarray | float, bar_minutes: float) -> np.ndarray | float:
    """Variance over one bar -> annualized volatility decimal."""
    return np.sqrt(np.maximum(variance_per_bar, 0.0) * (MINUTES_PER_YEAR / bar_minutes))


def signature_plot(ts_ms, px, intervals_min=(0.25, 0.5, 1, 2, 5, 10, 15, 30),
                   bar: str = "1D") -> pd.DataFrame:
    """Mean RV as a function of sampling interval — the volatility signature plot.

    Microstructure noise inflates RV at fast sampling; the curve should fall and
    then flatten. Pick the interval where it stops falling. If it never flattens
    your price series has a stale-quote problem, not a sampling problem.
    """
    rows = []
    for iv in intervals_min:
        m = realized_measures(ts_ms, px, interval_min=float(iv), bar=bar)
        if m.empty:
            continue
        rows.append({"interval_min": float(iv),
                     "mean_rv": float(m["rv"].mean()),
                     "mean_ann_vol": float(m["ann_vol"].mean()),
                     "bars": int(len(m))})
    return pd.DataFrame(rows)
