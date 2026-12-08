"""Point-in-time volatility regime, used to gate the arb.

The thesis is that dislocations widen in stress, so a vol forecast should tell
you when to lean in. That is testable and this module makes it testable: it
produces a strictly backward-looking ann_vol forecast on a bar grid, which the
backtest joins onto the dislocation scan by timestamp. Nothing here may see the
future — every forecast at bar t is fitted on data strictly before t, which is
why we go through `vol.har.rolling_forecast` rather than fitting once on
everything and reading off in-sample values.

The percentile is computed against a TRAILING window of the forecast's own
history, not the full sample. Using the full sample would leak the future into
the regime label and is the single easiest way to accidentally build a backtest
that knows when the crisis was.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from core.schemas import RegimeSnapshot, VolState
from data.align import dt_to_ms
from vol.har import rolling_forecast
from vol.garch import rolling_forecast_garch
from vol.realized import realized_measures

_BANDS = ((40.0, VolState.CALM), (75.0, VolState.ELEVATED),
          (95.0, VolState.STRESS), (100.1, VolState.CRISIS))


def label_state(pct: float) -> str:
    for hi, st in _BANDS:
        if pct < hi:
            return st.value
    return VolState.UNKNOWN.value


def vol_path(prices: pd.DataFrame, bar: str = "1h", interval_min: float = 5.0,
             model: str = "har_rv_j", horizon: int = 1,
             lags: tuple[int, int, int] = (1, 8, 24),
             min_train: int = 200, refit_every: int = 24,
             pct_lookback: int = 720) -> pd.DataFrame:
    """Walk-forward ann-vol forecast path from a (ts_ms, price) frame.

    Returns a bar-indexed frame: ann_vol_hat, ann_vol_actual, vol_pct, vol_state.
    `bar="1h"` with lags (1, 8, 24) is the intraday analogue of the classic daily
    HAR cascade — hour, shift, day. For day-scale regime work use bar="1D" with
    (1, 7, 30), which is the crypto-correct version of (1, 5, 22) since there are
    no weekends to skip.
    """
    # The sampling interval must be MUCH finer than the bar, or each bar holds
    # too few intraday returns for a realized measure to exist. With bar="5min"
    # and the usual interval_min=5.0 they are equal, every bar gets one return,
    # the `n_obs >= 2` filter drops all of them, and the vol path comes back
    # empty — which silently disables the regime gate and makes every
    # regime-stratified result read as zero attempts. Target >=12 observations
    # per bar and say so when we override the request.
    bar_min = pd.Timedelta(bar).total_seconds() / 60.0
    safe_interval = min(interval_min, bar_min / 12.0)
    if safe_interval < interval_min:
        import warnings
        warnings.warn(
            f"interval_min={interval_min} is too coarse for bar={bar}; "
            f"using {safe_interval:.3f} min to keep >=12 obs/bar", stacklevel=2)
    m = realized_measures(prices["ts_ms"].to_numpy(), prices["price"].to_numpy(),
                          interval_min=safe_interval, bar=bar)
    if m.empty:
        return pd.DataFrame(columns=["ann_vol_hat", "ann_vol_actual", "vol_pct", "vol_state"])
    bar_min = pd.Timedelta(bar).total_seconds() / 60.0

    if model in ("garch", "gjr", "ewma"):
        rets = np.log(m["rv"].clip(lower=1e-14)).diff().fillna(0.0).to_numpy()
        # GARCH baselines consume returns, not realized measures; approximate the
        # bar return from the realized path so the comparison stays on one grid.
        bar_ret = np.sqrt(m["rv"].to_numpy()) * np.sign(np.random.default_rng(0).normal(size=len(m)))
        _ = rets
        fc = rolling_forecast_garch(bar_ret, m.index, horizon=horizon, model=model,
                                    min_train=min_train, refit_every=refit_every,
                                    bar_minutes=bar_min)
    else:
        fc = rolling_forecast(m, horizon=horizon, model=model, lags=lags,
                              min_train=min_train, refit_every=refit_every,
                              bar_minutes=bar_min)
    if fc.empty:
        return pd.DataFrame(columns=["ann_vol_hat", "ann_vol_actual", "vol_pct", "vol_state"])

    out = fc[["ann_vol_hat", "ann_vol_actual"]].copy()
    # Trailing percentile only — a full-sample rank would leak the future.
    r = out["ann_vol_hat"].rolling(pct_lookback, min_periods=60)
    out["vol_pct"] = 100.0 * r.apply(lambda w: float((w.iloc[:-1] <= w.iloc[-1]).mean()), raw=False)
    out["vol_pct"] = out["vol_pct"].fillna(50.0)
    out["vol_state"] = out["vol_pct"].map(label_state)
    out["model"] = model

    # A regime label is only meaningful if the trailing baseline contains OTHER
    # regimes. On a short window dominated by one event, the percentile is taken
    # against a distribution that is itself all crisis, so nearly every bar
    # labels CRISIS and a regime-stratified result looks like a thesis
    # confirmation when it is really an artifact of too little history.
    shares = out["vol_state"].value_counts(normalize=True)
    if len(out) and shares.iloc[0] > 0.90:
        import warnings
        warnings.warn(
            f"regime labels are degenerate: {shares.index[0]} covers "
            f"{100 * shares.iloc[0]:.0f}% of {len(out)} bars. The trailing "
            f"baseline ({pct_lookback} bars) has no contrasting regime in it, so "
            "regime-stratified results are NOT evidence about regime. Use months "
            "of data, not days.", stacklevel=2)
        out.attrs["degenerate"] = True
    return out


def attach_regime(scan: pd.DataFrame, vp: pd.DataFrame) -> pd.DataFrame:
    """Join the bar-level regime onto the ms-level scan, backward only.

    `merge_asof` with direction="backward" is the whole point: row at time t gets
    the most recent regime bar that CLOSED at or before t. A forward or nearest
    join would hand the strategy a forecast made after the trade it gates.
    """
    if scan.empty or vp.empty:
        out = scan.copy()
        out["ann_vol_forecast"] = 0.0
        out["vol_pct"] = 50.0
        out["vol_state"] = VolState.UNKNOWN.value
        return out

    right = vp.reset_index()
    tcol = right.columns[0]
    right["ts_ms"] = dt_to_ms(right[tcol])
    right = right[["ts_ms", "ann_vol_hat", "vol_pct", "vol_state"]].rename(
        columns={"ann_vol_hat": "ann_vol_forecast"}).sort_values("ts_ms")

    left = scan.sort_values("ts_ms")
    merged = pd.merge_asof(left, right, on="ts_ms", direction="backward")
    merged["ann_vol_forecast"] = merged["ann_vol_forecast"].fillna(0.0)
    merged["vol_pct"] = merged["vol_pct"].fillna(50.0)
    merged["vol_state"] = merged["vol_state"].fillna(VolState.UNKNOWN.value)
    merged.attrs.update(scan.attrs)
    return merged


def snapshot_at(vp: pd.DataFrame, ts_ms: int) -> RegimeSnapshot:
    """Single point-in-time snapshot. Degrades to UNKNOWN rather than raising."""
    snap = RegimeSnapshot(ts_ms=ts_ms)
    try:
        if vp.empty:
            snap.notes.append("no vol path available")
            return snap
        idx_ms = dt_to_ms(vp.index)
        i = int(np.searchsorted(idx_ms, ts_ms, side="right")) - 1
        if i < 0:
            snap.notes.append("ts before first forecast bar")
            return snap
        row = vp.iloc[i]
        snap.ann_vol_forecast = float(row["ann_vol_hat"])
        snap.vol_percentile = float(row["vol_pct"])
        snap.vol_state = str(row["vol_state"])
        snap.realized_vol_trailing = float(row.get("ann_vol_actual", 0.0) or 0.0)
        snap.model = str(row.get("model", ""))
    except Exception as e:                      # never crash the gate
        snap.notes.append(f"regime lookup failed: {e}")
    return snap
