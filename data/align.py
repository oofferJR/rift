"""Put multiple venues on one clock, and refuse to invent prices.

This module is where cross-venue arb research usually breaks, so the reasoning
is spelled out rather than assumed.

PROBLEM 1 — STALENESS MASQUERADING AS DISLOCATION.
If you forward-fill each venue's last price onto a common grid and difference
them, a venue that simply has not printed for 30 seconds looks violently
dislocated. In a cascade the thin venue is exactly the one that goes quiet, so
this artifact is strongest precisely when you want to trade, and it will
manufacture a beautiful backtest out of nothing. Every aligned row therefore
carries `age_ms` per venue, and the detector is required to filter on it. A gap
against a stale quote is not a gap; it is missing data.

PROBLEM 2 — A TRADE PRINT IS NOT AN EXECUTABLE PRICE.
A print says someone traded, not that you could have. To buy you need the ask;
to sell you need the bid. Using last-trade for both sides quietly gifts you half
a spread on each leg — on BTC majors that is ~1-2bps per leg, which is a large
fraction of the edge being measured.
The fix uses information the free tapes already carry: the aggressor flag. A
sell-aggressor trade hit the BID, a buy-aggressor trade lifted the ASK. So we
track the most recent price of each sign per venue and get a genuine L1 proxy,
with its own independent staleness. `bid_est`/`ask_est` are therefore real
touchable prices, not a mid with a fudge factor.

PROBLEM 3 — BAR CLOSE IS NOT A TIMESTAMP.
A 1-minute candle's close is the last trade in a 60-second window, which could
have happened anywhere inside it. Aligning candles to bar-open stamps introduces
up to 60s of phantom lead/lag between venues. Candle sources are therefore
stamped at bar END and flagged, and anything built from them is CANDLE fidelity.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from core.schemas import Fidelity
from data.sources import VenueData


def dt_to_ms(idx) -> np.ndarray:
    """DatetimeIndex / Series -> int64 epoch MILLISECONDS, whatever its unit.

    Do not replace this with `idx.astype("int64") // 1_000_000`. That hardcodes
    nanosecond resolution, and pandas does not guarantee it: resampling a
    millisecond-origin index yields datetime64[us] on pandas 3.x, so the naive
    expression silently returns SECONDS — timestamps 1000x too small. The
    failure is quiet and nasty: a backward merge_asof then matches nothing and
    the regime gate simply never fires, with no error anywhere.
    """
    i = pd.DatetimeIndex(idx)
    try:
        return i.as_unit("ms").astype("int64").to_numpy()
    except (AttributeError, TypeError):
        return i.astype("datetime64[ms]").astype("int64").to_numpy()


def _l1_from_trades(df: pd.DataFrame) -> pd.DataFrame:
    """Running bid/ask estimate from a trade tape, using the aggressor flag.

    Returns ts_ms, bid_est, ask_est, bid_age_ms, ask_age_ms, last_px.
    Rows where a side has never been seen yet are dropped — we do not guess.
    """
    ts = df["ts_ms"].to_numpy("int64")
    px = df["price"].to_numpy(float)
    sell_agg = df["aggressor_sell"].to_numpy(bool)

    n = ts.size
    bid = np.full(n, np.nan)
    ask = np.full(n, np.nan)
    bid_ts = np.zeros(n, "int64")
    ask_ts = np.zeros(n, "int64")

    cur_bid = np.nan
    cur_ask = np.nan
    cur_bid_ts = 0
    cur_ask_ts = 0
    for i in range(n):
        if sell_agg[i]:
            cur_bid, cur_bid_ts = px[i], ts[i]
        else:
            cur_ask, cur_ask_ts = px[i], ts[i]
        bid[i], ask[i] = cur_bid, cur_ask
        bid_ts[i], ask_ts[i] = cur_bid_ts, cur_ask_ts

    out = pd.DataFrame({
        "ts_ms": ts, "bid_est": bid, "ask_est": ask, "last_px": px,
        "bid_age_ms": ts - bid_ts, "ask_age_ms": ts - ask_ts,
    })
    # A crossed estimate (bid_est > ask_est) means our two one-sided samples are
    # from different moments and the market moved between them. Keep the row but
    # mark it; the detector treats crossed rows as untrustworthy.
    out["crossed"] = out["bid_est"] > out["ask_est"]
    return out.dropna(subset=["bid_est", "ask_est"]).reset_index(drop=True)


def _require(df: pd.DataFrame, cols: tuple[str, ...], who: str) -> None:
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise ValueError(
            f"{who} needs column(s) {missing}; got {list(df.columns)}. "
            "A trade tape (ts_ms/price/qty) cannot be read as candles — "
            "check the VenueData's Fidelity matches its frame.")


def _l1_from_candles(df: pd.DataFrame, bar_ms: int) -> pd.DataFrame:
    """Candle close as a single price, stamped at bar END.

    No bid/ask split is possible, so bid_est == ask_est == close. Any backtest
    built on this is a gap-existence study, not a fill study — the caller is
    responsible for stamping CANDLE fidelity on the result.
    """
    _require(df, ("ts_ms", "close"), "candle L1")
    ts_end = df["ts_ms"].to_numpy("int64") + bar_ms
    close = df["close"].to_numpy(float)
    return pd.DataFrame({
        "ts_ms": ts_end, "bid_est": close, "ask_est": close, "last_px": close,
        "bid_age_ms": np.full(ts_end.size, bar_ms // 2),
        "ask_age_ms": np.full(ts_end.size, bar_ms // 2),
        "crossed": np.zeros(ts_end.size, bool),
    })


def to_l1(vd: VenueData) -> pd.DataFrame:
    """Normalize any VenueData into the common L1 frame."""
    f = vd.frame
    if vd.fidelity in (Fidelity.TRADES, Fidelity.SYNTHETIC) and "aggressor_sell" in f.columns:
        _require(f, ("ts_ms", "price"), "trade L1")
        return _l1_from_trades(f)
    if vd.fidelity == Fidelity.CANDLE_1M:
        return _l1_from_candles(f, 60_000)
    if vd.fidelity == Fidelity.CANDLE_1S:
        return _l1_from_candles(f, 1_000)
    if "bid_px_0" in f.columns:       # L2 parquet
        return pd.DataFrame({
            "ts_ms": f["ts_ms"], "bid_est": f["bid_px_0"], "ask_est": f["ask_px_0"],
            "last_px": 0.5 * (f["bid_px_0"] + f["ask_px_0"]),
            "bid_age_ms": 0, "ask_age_ms": 0, "crossed": False,
        })
    raise ValueError(f"cannot build L1 from {vd.venue} at {vd.fidelity}")


def align_venues(venues: dict[str, VenueData], grid_ms: int = 100,
                 start_ms: int | None = None, end_ms: int | None = None) -> pd.DataFrame:
    """Merge venues onto a regular ms grid with explicit per-venue staleness.

    Forward-fill is used, which is correct — at time t the best estimate of a
    venue's quote IS its last observation — but every filled value is accompanied
    by the age that makes it interpretable. `grid_ms=100` is fine detail for a
    strategy whose round-trip latency is ~70ms; drop it to 10 for latency sweeps
    below 50ms, raise it to 1000 for day-scale regime work.

    Columns per venue v: {v}_bid, {v}_ask, {v}_bid_age, {v}_ask_age, {v}_crossed.
    Worst fidelity across venues is returned in the frame's `.attrs`, because a
    single CANDLE_1M venue caps the whole study at CANDLE_1M.
    """
    l1 = {v: to_l1(vd) for v, vd in venues.items()}
    l1 = {v: d for v, d in l1.items() if not d.empty}
    if not l1:
        raise ValueError("no venue produced usable L1 data")

    lo = max(int(d["ts_ms"].iloc[0]) for d in l1.values())
    hi = min(int(d["ts_ms"].iloc[-1]) for d in l1.values())
    if start_ms is not None:
        lo = max(lo, start_ms)
    if end_ms is not None:
        hi = min(hi, end_ms)
    if hi <= lo:
        raise ValueError("venues do not overlap in time")

    grid = np.arange(lo, hi + 1, grid_ms, dtype="int64")
    out = pd.DataFrame({"ts_ms": grid})

    for v, d in l1.items():
        src = d.sort_values("ts_ms")
        idx = np.searchsorted(src["ts_ms"].to_numpy("int64"), grid, side="right") - 1
        ok = idx >= 0
        idx = np.clip(idx, 0, len(src) - 1)
        take = src.iloc[idx].reset_index(drop=True)
        obs_ts = take["ts_ms"].to_numpy("int64")
        # Age at grid time = (grid - observation time) + the age the observation
        # already carried when it was recorded. Both components matter.
        out[f"{v}_bid"] = np.where(ok, take["bid_est"].to_numpy(), np.nan)
        out[f"{v}_ask"] = np.where(ok, take["ask_est"].to_numpy(), np.nan)
        out[f"{v}_bid_age"] = np.where(ok, (grid - obs_ts) + take["bid_age_ms"].to_numpy(), np.iinfo("int64").max)
        out[f"{v}_ask_age"] = np.where(ok, (grid - obs_ts) + take["ask_age_ms"].to_numpy(), np.iinfo("int64").max)
        out[f"{v}_crossed"] = np.where(ok, take["crossed"].to_numpy(), True)

    # Ranked least- to most-caveated. SYNTHETIC sorts LAST on purpose: it is not
    # poorer-quality market data, it is not market data at all, so one synthetic
    # venue makes the whole run a validation run and that must dominate every
    # other label in the report.
    order = [Fidelity.BOOK_L2, Fidelity.TRADES, Fidelity.CANDLE_1S,
             Fidelity.CANDLE_1M, Fidelity.SYNTHETIC]
    worst = max((vd.fidelity for vd in venues.values()),
                key=lambda f: order.index(f) if f in order else 99)
    out.attrs["fidelity"] = worst
    out.attrs["venues"] = list(l1)
    out.attrs["grid_ms"] = grid_ms
    return out.dropna(how="any", subset=[c for c in out.columns if c.endswith(("_bid", "_ask"))])


def staleness_report(aligned: pd.DataFrame) -> pd.DataFrame:
    """How fresh each venue actually is. Read this before trusting any gap.

    If a venue's p99 ask age is 20 seconds, then at a 100ms grid, 99th-percentile
    rows are comparing a live quote against a 20-second-old one and every
    'opportunity' there is fiction.
    """
    rows = []
    for v in aligned.attrs.get("venues", []):
        for side in ("bid", "ask"):
            a = aligned[f"{v}_{side}_age"].to_numpy(float)
            a = a[np.isfinite(a) & (a < 1e15)]
            if a.size == 0:
                continue
            rows.append({
                "venue": v, "side": side,
                "median_age_ms": float(np.median(a)),
                "p90_age_ms": float(np.percentile(a, 90)),
                "p99_age_ms": float(np.percentile(a, 99)),
                "max_age_ms": float(a.max()),
                "pct_over_1s": float(100.0 * np.mean(a > 1_000)),
            })
    return pd.DataFrame(rows)


def add_trailing_volume(aligned: pd.DataFrame, venues: dict[str, VenueData],
                        window_ms: int = 1_000) -> pd.DataFrame:
    """Trailing traded volume per venue, as a liquidity proxy for size capping.

    At TRADES fidelity we have no book depth, so there is no honest way to know
    how much size was resting at the touch. Trailing traded volume is the best
    available proxy and it is a CONSERVATIVE one in the direction that matters:
    in a cascade, volume spikes while resting depth collapses, so this proxy
    will tend to say liquidity was plentiful exactly when it was not. Any
    capacity number derived from it is an upper bound, and the only way to
    replace the bound with a measurement is BOOK_L2 data.
    """
    grid = aligned["ts_ms"].to_numpy("int64")
    out = aligned.copy()
    for v, vd in venues.items():
        f = vd.frame
        if "qty" not in f.columns:
            out[f"{v}_vol"] = np.nan
            continue
        ts = f["ts_ms"].to_numpy("int64")
        cum = np.concatenate([[0.0], np.cumsum(f["qty"].to_numpy(float))])
        hi = np.searchsorted(ts, grid, side="right")
        lo = np.searchsorted(ts, grid - window_ms, side="left")
        out[f"{v}_vol"] = cum[hi] - cum[lo]
    out.attrs.update(aligned.attrs)
    out.attrs["vol_window_ms"] = window_ms
    return out
