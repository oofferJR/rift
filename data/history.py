"""Long-window history: a cheap volatility baseline, and stratified day sampling.

THE DATA ASYMMETRY THAT FORCES THIS MODULE.

Two different jobs need two very different amounts of data, and conflating them
is why the single-day study produced degenerate regime labels:

  The REGIME BASELINE needs months. A percentile is meaningless unless the
  trailing distribution contains contrasting regimes — over five days around a
  crash, "top 5% of vol" labels almost every bar. But it only needs coarse
  prices, and Binance 1s klines are ~2MB/day zipped, so six months is ~360MB
  and a few minutes of downloading.

  The DISLOCATION TAPES need millisecond prints from several venues. Bybit alone
  publishes ~11M trades/day; three venues over six months is ~2 billion rows.
  That is not a memory problem to optimize, it is a different order of magnitude.

So: build the baseline from the full long window, and study dislocation on a
SAMPLE of days drawn from it. `stratify_days` draws randomly WITHIN volatility
quintiles, which buys regime contrast without cherry-picking — and because the
quintiles are equal-sized by construction, a simple mean across strata is an
unbiased population estimate while the per-stratum numbers stay readable.

One honest distinction. Day SELECTION uses full-sample volatility, which is
legitimate experiment design: we are choosing which days to examine, and we
report every stratum rather than the flattering ones. The strategy's own regime
GATE remains strictly point-in-time and walk-forward (`signal.regime`). Those
are different things and only the second would be lookahead.
"""
from __future__ import annotations

import concurrent.futures as cf
from dataclasses import dataclass
from datetime import date, timedelta

import numpy as np
import pandas as pd

from data.sources import load_binance_klines_1s
from vol.realized import MINUTES_PER_YEAR, realized_measures


def day_range(start: date, end: date) -> list[date]:
    return [start + timedelta(days=i) for i in range((end - start).days + 1)]


def _measures_for_day(d: date, interval_min: float, bar: str):
    try:
        f = load_binance_klines_1s("BTCUSDT", d).frame
        m = realized_measures(f["ts_ms"].to_numpy(), f["close"].to_numpy(),
                              interval_min=interval_min, bar=bar)
        return d, m, None
    except Exception as e:
        return d, None, f"{type(e).__name__}: {e}"


def kline_measures(start: date, end: date, interval_min: float = 1.0,
                   bar: str = "1h", workers: int = 8) -> pd.DataFrame:
    """Hourly realized measures over a long window, built day by day.

    Returns measures, not prices — a day of 1s closes is 86,400 rows but its
    hourly measures are 24, so six months fits comfortably in memory and the
    expensive part (parsing) is cached on disk by `data.sources`.
    """
    days = day_range(start, end)
    parts, skipped = [], []
    with cf.ThreadPoolExecutor(max_workers=workers) as ex:
        for d, m, err in ex.map(lambda x: _measures_for_day(x, interval_min, bar), days):
            if err or m is None or m.empty:
                skipped.append(d)
            else:
                parts.append(m)
    if not parts:
        raise FileNotFoundError(f"no kline data in {start}..{end}")
    out = pd.concat(parts).sort_index()
    out = out[~out.index.duplicated(keep="last")]
    out.attrs["skipped_days"] = skipped
    out.attrs["span_days"] = len(days)
    return out


def daily_vol(measures: pd.DataFrame) -> pd.DataFrame:
    """Per-day annualized realized vol and downside share, from hourly measures.

    `down_share` = RS- / RV. The leverage-effect literature says downside
    semivariance carries most of the predictive content in crypto, and on real
    BTC it fitted ~5x the upside coefficient, so it is worth stratifying on as
    well as plain level.
    """
    g = measures.groupby(measures.index.date)
    rv = g["rv"].sum()
    hours = g.size()
    ann = np.sqrt(rv * (MINUTES_PER_YEAR / (hours * 60.0)))
    out = pd.DataFrame({
        "rv": rv, "hours": hours, "ann_vol": ann,
        "down_share": g["rs_neg"].sum() / g["rv"].sum().replace(0, np.nan),
        "jump_share": g["jump"].sum() / g["rv"].sum().replace(0, np.nan),
    })
    out.index = pd.to_datetime(out.index).date
    return out[out["hours"] >= 20]        # drop partial days


@dataclass
class DaySample:
    days: list[date]
    quintile: dict[date, int]
    ann_vol: dict[date, float]
    population: pd.DataFrame
    per_bucket: int

    def label(self, d: date) -> str:
        return f"Q{self.quintile[d]}"


def stratify_days(dv: pd.DataFrame, per_bucket: int = 6, n_buckets: int = 5,
                  seed: int = 7, always_include: list[date] | None = None) -> DaySample:
    """Random sample of days WITHIN volatility quintiles.

    Random within stratum, not "the most volatile days": picking extremes would
    guarantee the thesis and measure nothing. Equal-sized strata mean the
    cross-stratum mean is unbiased for the population.

    `always_include` force-adds named days (a known crash, say) so a specific
    event can be inspected; they are tagged with their true quintile and do not
    displace the random draw, so the aggregate stays interpretable.
    """
    d = dv.dropna(subset=["ann_vol"]).copy()
    if d.empty:
        raise ValueError("no usable days")
    d["q"] = pd.qcut(d["ann_vol"], n_buckets, labels=False, duplicates="drop") + 1

    rng = np.random.default_rng(seed)
    picked: list[date] = []
    for q, grp in d.groupby("q"):
        idx = list(grp.index)
        take = min(per_bucket, len(idx))
        picked.extend(rng.choice(idx, size=take, replace=False).tolist())
    for extra in (always_include or []):
        if extra in d.index and extra not in picked:
            picked.append(extra)

    picked = sorted(set(picked))
    return DaySample(days=picked,
                     quintile={k: int(d.loc[k, "q"]) for k in picked},
                     ann_vol={k: float(d.loc[k, "ann_vol"]) for k in picked},
                     population=d, per_bucket=per_bucket)


def baseline_vol_path(measures: pd.DataFrame, model: str = "har_rs",
                      lags: tuple[int, int, int] = (1, 8, 24),
                      min_train: int = 400, refit_every: int = 24,
                      pct_lookback: int = 2_160) -> pd.DataFrame:
    """Walk-forward vol path over the LONG window, for point-in-time regime labels.

    `pct_lookback=2160` is 90 days of hourly bars. That is the whole point of
    this module: the trailing percentile now has three months of history behind
    it, so CALM and CRISIS are distinguishable instead of every bar in a crash
    week labelling CRISIS against a baseline made of the same crash week.
    """
    from signal.regime import label_state
    from vol.har import rolling_forecast

    fc = rolling_forecast(measures, horizon=1, model=model, lags=lags,
                          min_train=min_train, refit_every=refit_every,
                          bar_minutes=60.0)
    if fc.empty:
        return fc
    out = fc[["ann_vol_hat", "ann_vol_actual"]].copy()
    r = out["ann_vol_hat"].rolling(pct_lookback, min_periods=240)
    out["vol_pct"] = 100.0 * r.rank(pct=True).shift(1).fillna(0.5)
    out["vol_state"] = out["vol_pct"].map(label_state)
    out["model"] = model
    shares = out["vol_state"].value_counts(normalize=True)
    out.attrs["degenerate"] = bool(len(shares) and shares.iloc[0] > 0.90)
    out.attrs["state_shares"] = shares.to_dict()
    return out
