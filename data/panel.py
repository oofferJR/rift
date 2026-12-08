"""The continuous feature panel: six futures sources on one 5-minute grid.

Why 5 minutes and not 1. `metrics` (open interest, positioning) publishes every
5 minutes and is the binding constraint. On a 1-minute grid every metrics value
would be forward-filled across five bars, which quintuples the row count without
adding one bit of information, inflates every t-statistic by roughly sqrt(5),
and makes a walk-forward split look five times better powered than it is. The
grid is set by the slowest real feature, not by the fastest available price.

What survives forward-filling and what does not:
  funding_rate   per settlement (8-hourly on most perps, 4-hourly on some --
                 see attach_funding), known in advance, constant between
                 settlements -- forward-filling is the correct representation.
  metrics        5-minutely, lands ON the grid -- no fill needed.
  bookDepth      ~25s, aggregated WITHIN the bar (last observation) -- no fill.
  klines         1m, aggregated within the bar -- no fill.
Nothing in this panel is filled forward across more than one bar except funding,
and that is flagged in `funding_age_min` so a model can discount it.

Every feature here is point-in-time: the value at `ts_ms` uses only data
timestamped at or before `ts_ms`. Targets are built separately, in
signal/cascade.py, so that the only forward-looking column in the repo lives
next to the code that is allowed to look forward.
"""
from __future__ import annotations

import gc
from dataclasses import dataclass
from datetime import date, timedelta

import numpy as np
import pandas as pd
from loguru import logger

from core.config import STORE, ensure_dirs
from data.futures import (load_book_depth, load_funding, load_futures_klines,
                          load_mark_price, load_metrics, load_premium_index)
from data.sources import load_binance_klines

MIN_PER_YEAR = 365 * 24 * 60


def day_range(start: date, end: date) -> list[date]:
    return [start + timedelta(days=i) for i in range((end - start).days + 1)]


def _bar_ms(bar: str) -> int:
    return int(pd.Timedelta(bar).total_seconds() * 1000)


def _floor_ms(ts: np.ndarray, step: int) -> np.ndarray:
    return (np.asarray(ts, dtype="int64") // step) * step


def panel_day(day: date, sym: str = "BTCUSDT", bar: str = "5min") -> pd.DataFrame:
    """One day of the panel. Raises FileNotFoundError if a required source is absent."""
    step = _bar_ms(bar)

    perp = load_futures_klines(sym, day, "1m")
    spot = load_binance_klines(sym, day, "1m").frame
    prem = load_premium_index(sym, day, "1m")
    met = load_metrics(sym, day)
    # Mark price is carried for reference and is not a feature anywhere, so a
    # missing markPriceKlines day (50 of them in early 2021) must not cost the
    # whole day. Required sources raise; optional ones degrade.
    try:
        mark = load_mark_price(sym, day, "1m")
    except FileNotFoundError:
        mark = pd.DataFrame({"ts_ms": prem["ts_ms"], "mark": np.nan})
    try:
        dep = load_book_depth(sym, day)
    except Exception as e:
        # Depth is optional, so ANY failure degrades to NaN rather than losing
        # the day. Catching only FileNotFoundError here let a single reset
        # connection abort a 2,286-day build after forty minutes.
        dep = None
        logger.warning(f"{day}: no bookDepth ({type(e).__name__}); depth features NaN")

    # --- minute-level merge of the four 1m price series -------------------
    px = perp.rename(columns={"close": "perp", "open": "perp_open",
                              "high": "perp_high", "low": "perp_low"})
    px = px.merge(spot[["ts_ms", "close", "volume", "taker_buy_base"]]
                  .rename(columns={"close": "spot", "volume": "spot_volume",
                                   "taker_buy_base": "spot_taker_buy"}),
                  on="ts_ms", how="inner")
    px = px.merge(prem[["ts_ms", "premium"]], on="ts_ms", how="left")
    px = px.merge(mark[["ts_ms", "mark"]], on="ts_ms", how="left")

    # The two bases. `basis_bps` is what you can lift (perp vs Binance spot);
    # `premium_bps` is what Binance pays funding on (perp vs composite index).
    px["basis_bps"] = (px["perp"] / px["spot"] - 1.0) * 1e4
    px["premium_bps"] = px["premium"] * 1e4
    px["logret"] = np.log(px["perp"]).diff()

    # --- aggregate minutes into bars -------------------------------------
    px["bar"] = _floor_ms(px["ts_ms"].to_numpy(), step)
    g = px.groupby("bar", sort=True)
    out = pd.DataFrame({
        "ts_ms": g["bar"].first().astype("int64"),
        "perp": g["perp"].last(),
        "spot": g["spot"].last(),
        "mark": g["mark"].last(),
        "high": g["perp_high"].max(),
        "low": g["perp_low"].min(),
        "basis_bps": g["basis_bps"].last(),
        "basis_mean_bps": g["basis_bps"].mean(),
        "basis_absmax_bps": g["basis_bps"].apply(lambda s: s.abs().max()),
        "premium_bps": g["premium_bps"].last(),
        "volume": g["volume"].sum(),
        "trades": g["trades"].sum(),
        "taker_buy_volume": g["taker_buy_volume"].sum(),
        # Realized variance from 1m returns inside the bar: the only reason to
        # keep minute data at all once the grid is coarser.
        "rv_bar": g["logret"].apply(lambda s: float(np.nansum(s.to_numpy() ** 2))),
        "n_min": g["logret"].count(),
        "max_abs_min_ret": g["logret"].apply(lambda s: float(np.nanmax(np.abs(s.to_numpy()))
                                                             if s.notna().any() else np.nan)),
        "min_min_ret": g["logret"].min(),
    }).reset_index(drop=True)
    out["volume_usd"] = out["volume"] * out["perp"]
    out["taker_buy_share"] = (out["taker_buy_volume"]
                              / out["volume"].replace(0.0, np.nan)).fillna(0.5)

    # --- metrics: lands on the grid, deliberately one bar stale -----------
    # Binance stamps `metrics` with the interval END and klines with the
    # interval START. Verified on this data, not assumed: the metrics taker
    # long/short ratio at time T correlates 0.9999 with the kline-derived ratio
    # of the bar STARTING at T-5min, and essentially zero at every other lag
    # (see tests/test_cascade.py::test_metrics_stamps_interval_end).
    #
    # So a metrics row stamped T describes [T-5, T]. Flooring it onto the bar
    # starting at T attaches it to [T, T+5] -- one bar in the PAST relative to
    # perfect alignment. That is deliberate and it is the safe direction:
    #
    #   too stale  -> features are a lower bound on predictive power
    #   too fresh  -> the feature describes the bar it is predicting, and the
    #                 model reports skill it does not have
    #
    # arXiv:2608.03616 Appendix A hit the second case: naive pairing produced a
    # "dark causality" that evaporated under correct alignment. Aligning metrics
    # to the bar it actually describes would also require assuming the
    # interval-end print is published with zero delay, which it is not. One bar
    # of staleness costs some signal and buys a result that cannot be an
    # artifact of the clock.

    met = met.copy()
    met["bar"] = _floor_ms(met["ts_ms"].to_numpy(), step)
    mcols = ["open_interest", "open_interest_usd", "toptrader_account_ls",
             "toptrader_position_ls", "all_account_ls", "taker_vol_ls"]
    magg = met.groupby("bar", sort=True)[mcols].last().reset_index()
    out = out.merge(magg.rename(columns={"bar": "ts_ms"}), on="ts_ms", how="left")

    # --- depth: last observation inside the bar ---------------------------
    # The 0.2% band is the one at the scale of a dislocation; the 1% band is
    # kept as the slower-moving backdrop. Deeper bands add nothing a model uses.
    dcols = ["depth_0p2pct_usd", "depth_1pct_usd", "depth_5pct_usd",
             "depth_imb_0p2pct", "depth_imb_1pct",
             "bid_0p2pct_usd", "ask_0p2pct_usd"]
    if dep is not None:
        dep = dep.copy()
        dep["bar"] = _floor_ms(dep["ts_ms"].to_numpy(), step)
        have = [c for c in dcols if c in dep.columns]
        dagg = dep.groupby("bar", sort=True)[have].last().reset_index()
        out = out.merge(dagg.rename(columns={"bar": "ts_ms"}), on="ts_ms", how="left")
    for c in dcols:
        if c not in out.columns:
            out[c] = np.nan

    out["day"] = day.isoformat()
    return out


def build_panel(days: list[date], sym: str = "BTCUSDT", bar: str = "5min",
                cache: bool = True) -> pd.DataFrame:
    """Stitch the daily panels, attach funding, and derive the trailing features.

    Trailing features are computed AFTER stitching so that lookbacks cross the
    midnight boundary. Computing them per day and concatenating would reset
    every lookback at 00:00 UTC and quietly blank out the first hours of each
    day -- a bug that is invisible in a tearsheet and fatal in a walk-forward.
    """
    ensure_dirs()
    cp = STORE / f"panel_{sym}_{bar}_{days[0].isoformat()}_{days[-1].isoformat()}.parquet"
    if cache and cp.exists():
        return pd.read_parquet(cp)

    frames, missing = [], []
    for i, d in enumerate(days):
        try:
            frames.append(panel_day(d, sym, bar))
        except Exception as e:
            # One unusable day costs one day. A 2,286-day build that dies on
            # day 1,900 and has to restart is worse than a build with a gap it
            # reports, and the gap is reported.
            missing.append((d.isoformat(), f"{type(e).__name__}: {e}"))
        if (i + 1) % 30 == 0:
            logger.info(f"panel {i+1}/{len(days)} days")
            gc.collect()
    if not frames:
        raise RuntimeError("no panel days built")
    if missing:
        logger.warning(f"{len(missing)} days skipped, e.g. {missing[:3]}")

    p = pd.concat(frames, ignore_index=True).sort_values("ts_ms").reset_index(drop=True)
    p = attach_funding(p, sym)
    p = derive_features(p, bar=bar)
    p.to_parquet(cp, index=False)
    logger.info(f"panel: {len(p):,} bars, {p['day'].nunique()} days -> {cp.name}")
    return p


def attach_funding(p: pd.DataFrame, sym: str = "BTCUSDT") -> pd.DataFrame:
    """Join realized funding, forward-filled, with its staleness exposed.

    Funding is the one feature it is correct to forward-fill: the rate is fixed
    at settlement and genuinely constant until the next one. `funding_age_min`
    is carried so a model is not fooled into treating an old print as fresh
    information.

    THE INTERVAL IS NOT ALWAYS EIGHT HOURS. Binance runs several perps on a
    4-hourly schedule -- TIAUSDT for its entire history -- and some on 2-hourly
    stretches. Each settlement therefore annualizes by its OWN
    `funding_interval_hours`, which the monthly files carry per row, rather than
    by a global `rate * 3 * 365`. That literal is what this function used to do,
    and on a 4-hourly symbol it overstated `funding_ann` by exactly 2x, silently
    and in the direction that makes a carry trade look better than it is.
    `funding_interval_hours` is kept as a column so the assumption is visible
    rather than folded away.
    """
    months = sorted({pd.Timestamp(ms, unit="ms", tz="UTC").strftime("%Y-%m")
                     for ms in (p["ts_ms"].min(), p["ts_ms"].max())})
    allm = pd.period_range(months[0], months[-1], freq="M").strftime("%Y-%m").tolist()
    fr = []
    for m in allm:
        try:
            fr.append(load_funding(sym, m))
        except FileNotFoundError:
            logger.warning(f"funding {m} not published yet")
    if not fr:
        p["funding_rate"] = np.nan
        p["funding_interval_hours"] = np.nan
        p["funding_age_min"] = np.nan
        p["funding_ann"] = np.nan
        return p
    f = pd.concat(fr, ignore_index=True).sort_values("ts_ms").reset_index(drop=True)
    f = f.rename(columns={"ts_ms": "funding_ts"})
    out = pd.merge_asof(
        p.sort_values("ts_ms"),
        f[["funding_ts", "funding_rate", "funding_interval_hours"]],
        left_on="ts_ms", right_on="funding_ts", direction="backward")
    out["funding_age_min"] = (out["ts_ms"] - out["funding_ts"]) / 60_000.0
    # Per-settlement rate -> annual, at that settlement's own cadence.
    out["funding_ann"] = (out["funding_rate"]
                          * (24.0 / out["funding_interval_hours"]) * 365.0)
    return out.drop(columns=["funding_ts"])


def derive_features(p: pd.DataFrame, bar: str = "5min") -> pd.DataFrame:
    """Trailing, point-in-time features. Nothing here looks forward."""
    bar_min = pd.Timedelta(bar).total_seconds() / 60.0
    per_hour = max(1, int(round(60.0 / bar_min)))
    per_day = per_hour * 24
    p = p.copy()

    # Realized vol over trailing windows, annualized from bar variance.
    for name, n in [("1h", per_hour), ("4h", 4 * per_hour), ("1d", per_day)]:
        var = p["rv_bar"].rolling(n, min_periods=max(2, n // 3)).sum()
        p[f"rv_{name}"] = np.sqrt(var.clip(lower=0.0)
                                  * (MIN_PER_YEAR / (n * bar_min)))
    # Downside share of trailing variance: the leverage effect as a feature.
    neg = p["rv_bar"].where(p["perp"].pct_change() < 0, 0.0)
    p["down_share_4h"] = (neg.rolling(4 * per_hour, min_periods=per_hour).sum()
                          / p["rv_bar"].rolling(4 * per_hour, min_periods=per_hour)
                          .sum().replace(0.0, np.nan))

    # Vol of vol, and where current vol sits in its own 30-day history. The
    # percentile matters more than the level: 40% annualized is calm in one
    # month and a crisis in another.
    p["rv_1h_pct30d"] = p["rv_1h"].rolling(30 * per_day, min_periods=per_day).rank(pct=True)
    p["rv_1h_chg"] = np.log(p["rv_1h"] / p["rv_1h"].shift(per_hour))

    # Open interest: the LEVEL is a slow-moving regime variable, the CHANGE is
    # the crowding signal. OI rising into a falling price is leveraged longs
    # adding -- the textbook setup for a liquidation cascade.
    oi = p["open_interest_usd"].replace(0.0, np.nan)
    p["oi_chg_1h"] = np.log(oi / oi.shift(per_hour))
    p["oi_chg_4h"] = np.log(oi / oi.shift(4 * per_hour))
    p["oi_chg_1d"] = np.log(oi / oi.shift(per_day))
    p["oi_pct30d"] = oi.rolling(30 * per_day, min_periods=per_day).rank(pct=True)
    p["ret_1h"] = np.log(p["perp"] / p["perp"].shift(per_hour))
    p["ret_4h"] = np.log(p["perp"] / p["perp"].shift(4 * per_hour))
    # OI up while price down: the interaction, not the two marginals.
    p["oi_up_px_down"] = p["oi_chg_4h"] * (-p["ret_4h"])

    # ---- Liquidation proxy from open-interest destruction ----------------
    # There is no free intraday liquidation feed. Binance's liquidationSnapshot
    # dumps stopped at 2024-10-14 for COIN-M and were never published for USD-M,
    # and bookTicker stopped at 2024-03-30; arXiv:2607.27070 reaches the same
    # conclusion independently. So the liquidation state is inferred, and the
    # inference has a real mechanism behind it rather than being a correlate:
    #
    #   ordinary selling TRANSFERS a position from one account to another and
    #   leaves open interest unchanged. Forced closure DESTROYS the position and
    #   open interest falls. So a fall in OI is closure, and a fall in OI during
    #   an adverse price move is forced closure.
    #
    # This is a proxy and is named one. It cannot separate a liquidation from a
    # voluntary stop-out, and it misses liquidations that are immediately
    # replaced by new positions inside the same 5-minute bar. It is an estimate
    # of notional de-levered, not a count of liquidations.
    d_oi = oi.diff()
    p["oi_destroyed_usd"] = (-d_oi).clip(lower=0.0)
    bar_ret = p["perp"].pct_change()
    # Longs are liquidated into falling prices, shorts into rising ones.
    p["liq_long_usd"] = p["oi_destroyed_usd"].where(bar_ret < 0, 0.0)
    p["liq_short_usd"] = p["oi_destroyed_usd"].where(bar_ret > 0, 0.0)
    # Intensity as a FRACTION of standing OI: $500M destroyed is a different
    # event on a $6bn book than on a $60bn one, and the level is not comparable
    # across six years of OI growth.
    p["liq_rate_1h"] = (p["oi_destroyed_usd"].rolling(per_hour, min_periods=2).sum()
                        / oi)
    p["liq_long_rate_1h"] = (p["liq_long_usd"].rolling(per_hour, min_periods=2).sum()
                             / oi)
    p["liq_skew_1h"] = (p["liq_long_usd"].rolling(per_hour, min_periods=2).sum()
                        - p["liq_short_usd"].rolling(per_hour, min_periods=2).sum()) / oi
    # Cumulative destruction over a day, as a fraction of standing OI. This, not
    # the peak-to-trough OI drawdown, is the measure that ranks real cascades:
    # on 2026-12-03 OI rebuilt as fast as it was destroyed, so the drawdown sat
    # at the 41st percentile of all days while $3.6bn of position was actually
    # force-closed. Drawdown measures where OI ended up; destruction measures
    # how much went through the liquidation engine to get there.
    p["liq_turnover_1d"] = (p["oi_destroyed_usd"].rolling(per_day, min_periods=per_hour)
                            .sum() / oi)

    # Positioning. Deviations from a trailing norm, because the raw ratios have
    # venue-specific levels that mean nothing in isolation.
    for c in ["toptrader_account_ls", "toptrader_position_ls",
              "all_account_ls", "taker_vol_ls"]:
        m = p[c].rolling(7 * per_day, min_periods=per_day).mean()
        s = p[c].rolling(7 * per_day, min_periods=per_day).std()
        p[f"{c}_z"] = (p[c] - m) / s.replace(0.0, np.nan)

    # Depth. Withdrawal is the point: `depth_chg_1h` going sharply negative is
    # market makers stepping back, which both precedes and amplifies a cascade.
    #
    # Measured at the 1% band, not the 0.2% band, and the reason is coverage
    # rather than preference. Binance added the +/-0.2% band to bookDepth
    # between 2026-01-10 and 2026-01-20; before that the published bands are
    # +/-1,2,3,4,5 only. Keying the depth features to 0.2% silently cut the
    # usable history from 1,435 days to 323 and moved the whole depth rung of
    # the ladder into 2026, where it could not be compared with anything. The
    # 1% band is coarser than where a taker actually lands, and that is the
    # price of a sample that spans more than one regime.
    d1 = p["depth_1pct_usd"].replace(0.0, np.nan)
    p["depth_chg_1h"] = np.log(d1 / d1.shift(per_hour))
    p["depth_pct30d"] = d1.rolling(30 * per_day, min_periods=per_day).rank(pct=True)
    p["depth_imb_chg_1h"] = p["depth_imb_1pct"] - p["depth_imb_1pct"].shift(per_hour)
    # Ratio of near to far depth: falls when the book hollows out close to mid
    # while size still rests further out, which is the shape of a thinning book.
    p["depth_shape"] = np.log(d1 / p["depth_5pct_usd"].replace(0.0, np.nan))
    # The touch band, where it exists (2026-01-20 onward). Not in any feature
    # set: carried so the coverage break stays visible instead of becoming a
    # column of NaNs that quietly shortens a later study.
    p["depth_touch_usd"] = p["depth_0p2pct_usd"]

    # Basis dynamics. Level, trailing volatility, and distance from its own norm.
    p["basis_vol_1h"] = p["basis_bps"].rolling(per_hour, min_periods=3).std()
    bm = p["basis_bps"].rolling(per_day, min_periods=per_hour).mean()
    bs = p["basis_bps"].rolling(per_day, min_periods=per_hour).std()
    p["basis_z"] = (p["basis_bps"] - bm) / bs.replace(0.0, np.nan)
    p["premium_vol_1h"] = p["premium_bps"].rolling(per_hour, min_periods=3).std()

    # Flow imbalance away from balanced, over an hour.
    p["taker_imb_1h"] = (p["taker_buy_share"].rolling(per_hour, min_periods=3).mean()
                         - 0.5)
    _vol1h = p["volume_usd"].rolling(per_hour, min_periods=3).sum().replace(0.0, np.nan)
    p["volume_chg_1h"] = np.log(_vol1h / _vol1h.shift(per_hour))
    # ---- Early-warning-signal indicators, as the literature defines them --
    # Detrend against a TRAILING mean (causal), then take rolling variance and
    # lag-1 autocorrelation. A centred detrend would use the future and is the
    # usual way this family of indicators gets accidentally made clairvoyant.
    for src, nm in [("taker_buy_share", "taker"), ("perp", "price")]:
        x = np.log(p[src].replace(0.0, np.nan)) if nm == "price" else p[src]
        resid = x - x.rolling(4 * per_hour, min_periods=per_hour).mean()
        p[f"{nm}_var_2h"] = resid.rolling(2 * per_hour, min_periods=per_hour // 2).var()
        p[f"{nm}_ac1_2h"] = (resid.rolling(2 * per_hour, min_periods=per_hour // 2)
                             .corr(resid.shift(1)))

    p["dt"] = pd.to_datetime(p["ts_ms"], unit="ms", utc=True)
    # A log ratio of a zero denominator is -inf, not a large number. Leaving
    # one in place standardizes to NaN and takes a whole coefficient with it.
    p = p.replace([np.inf, -np.inf], np.nan)
    return p


FEATURE_SETS: dict[str, list[str]] = {
    # The baseline a positioning model has to beat. If trailing vol alone
    # predicts cascades as well as the full set, the exotic features are
    # decoration and should be said to be.
    "vol": ["rv_1h", "rv_4h", "rv_1h_chg", "rv_1h_pct30d", "down_share_4h"],
    "flow": ["taker_imb_1h", "volume_chg_1h", "ret_1h", "ret_4h"],
    "positioning": ["oi_chg_1h", "oi_chg_4h", "oi_pct30d", "oi_up_px_down",
                    "toptrader_position_ls_z", "all_account_ls_z",
                    "taker_vol_ls_z", "funding_ann"],
    "depth": ["depth_chg_1h", "depth_pct30d", "depth_imb_1pct",
              "depth_imb_chg_1h", "depth_shape"],
    "basis": ["basis_bps", "basis_vol_1h", "basis_z", "premium_vol_1h"],
    # Inferred de-levering. Separate from `positioning` because positioning is a
    # STATE (how crowded) and this is a FLOW (how much is being forced out now).
    "liquidation": ["liq_rate_1h", "liq_long_rate_1h", "liq_skew_1h",
                    "liq_turnover_1d"],
    # arXiv:2607.27070 reports taker-ratio variance COMPRESSION before cascades
    # as its one population-level precursor (sign test p~0.014) while finding no
    # event-invariant single variable. Carried as its own set so the claim can be
    # tested on its own rather than buried in a 26-feature model.
    "ews": ["taker_var_2h", "taker_ac1_2h", "price_var_2h", "price_ac1_2h"],
    # Round-number structure. Built in signal/levels.py, not here, because it is
    # the only feature block with a discretionary sibling and the point-in-time
    # discipline that needs lives next to the ledger it protects. Distances are
    # in trailing-vol units, so none of these is a disguised vol feature.
    "levels": ["lvl_dn_sig", "lvl_up_sig", "lvl_mj_dn_sig", "lvl_mj_up_sig",
               "lvl_air_sig", "lvl_break_dn_1h", "lvl_mj_break_dn_4h",
               "lvl_closing_dn"],
    # The hand-entered overlay. Empty over any history that predates the ledger,
    # which is the whole point -- see signal/levels.HandLevels.
    "hand": ["lvl_hand_dn_sig", "lvl_hand_up_sig"],
}


def feature_columns(*sets: str) -> list[str]:
    cols: list[str] = []
    for s in sets:
        if s not in FEATURE_SETS:
            raise KeyError(f"unknown feature set {s!r}; have {sorted(FEATURE_SETS)}")
        cols += [c for c in FEATURE_SETS[s] if c not in cols]
    return cols
