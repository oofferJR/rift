"""Binance USD-M futures bulk data: the basis, positioning, and depth.

This module is why the perp work is possible on free data at all. Binance
publishes, per day, with no key:

  metrics              open interest + three positioning ratios, every 5 min.
                       The cascade-prediction feature set.
  premiumIndexKlines   the perp premium over the index, per minute. THE BASIS,
                       already computed, in decimal (-0.00016 = -1.6bps).
  markPriceKlines      mark price per minute (funding-smoothed).
  fundingRate          realized funding, 8-hourly, monthly files.
  bookDepth            aggregate resting depth at +/-1..5% from mid, ~every 25s.
  aggTrades / trades   ms-stamped prints for execution fidelity.

`bookDepth` deserves attention because it fixes a known weakness elsewhere in
this repo. At trade-tape fidelity we capped order size by TRAILING TRADED VOLUME,
which is backwards in exactly the moment that matters: in a cascade, volume
spikes while resting depth collapses, so the proxy says liquidity is plentiful
precisely when it has evaporated. bookDepth measures the resting side directly,
so size caps and the liquidity-withdrawal signal both become observations
instead of guesses.

One caveat worth stating: bookDepth is AGGREGATE notional within a percentage
band, not a level-by-level book. You can ask "how much is resting within 1% of
mid" but not "what is the size at the third ask". That is enough for sizing and
for measuring withdrawal; it is not enough to model queue position.
"""
from __future__ import annotations

import io
import time
import zipfile
from datetime import date, timedelta

import numpy as np
import pandas as pd

from core.config import LAKE, ensure_dirs
from core.schemas import Fidelity
from data.align import dt_to_ms
from data.sources import VenueData, _client, _normalize_ts

FUT = "https://data.binance.vision/data/futures/um"

# Raw percentage -> column label. Keys are the exact published bands.
BAND_LABEL = {0.2: "0p2", 1.0: "1", 2.0: "2", 3.0: "3", 4.0: "4", 5.0: "5"}


def _cache(kind: str, sym: str, stamp: str) -> "object":
    ensure_dirs()
    d = LAKE / "binance_um" / sym / kind
    d.mkdir(parents=True, exist_ok=True)
    return d / f"{stamp}.parquet"


def _get_zip_csv(url: str, what: str, names: list[str] | None = None) -> pd.DataFrame:
    """Fetch one zipped CSV, coping with the fact that headers appeared partway through.

    Binance added header rows to these bulk CSVs only recently; files from the
    earlier years are headerless. Reading a headerless file with the default
    `header=0` silently consumes the first DATA row as the column names, so the
    frame comes back with columns called "1599523200000", "10379.30", ... and
    the caller's `df["open_time"]` raises KeyError. That looks exactly like "the
    file does not exist", and it cost 679 days of futures klines before being
    tracked down -- all of them present on the server the whole time.

    So the header is sniffed from the first byte of the first line rather than
    assumed: a line that starts with a digit is data.
    """
    # Retry transient transport failures. Over a few thousand day-files a reset
    # connection is routine, and without this one of them aborts an hour-long
    # panel build. A 404 is NOT transient and is raised immediately.
    payload = None
    last: Exception | None = None
    for attempt in range(4):
        try:
            with _client(timeout=240.0) as c:
                r = c.get(url)
            if r.status_code == 404:
                raise FileNotFoundError(f"{what} -> HTTP 404")
            if r.status_code != 200:
                raise FileNotFoundError(f"{what} -> HTTP {r.status_code}")
            payload = r.content
            break
        except FileNotFoundError:
            raise
        except Exception as e:                     # transport-level only
            last = e
            time.sleep(0.5 * 2 ** attempt)
    if payload is None:
        raise FileNotFoundError(f"{what} -> transport failed after 4 tries: {last!r}")
    with zipfile.ZipFile(io.BytesIO(payload)) as z:
        name = next(n for n in z.namelist() if n.endswith(".csv"))
        with z.open(name) as fh:
            first = fh.readline(256).decode("utf-8", "replace").lstrip()
        headerless = bool(first) and (first[0].isdigit() or first[0] == "-")
        if headerless and names is None:
            raise ValueError(f"{what} -> headerless CSV and no column names given")
        with z.open(name) as fh:
            df = (pd.read_csv(fh, header=None, names=names) if headerless
                  else pd.read_csv(fh))
    if df.empty:
        raise FileNotFoundError(f"{what} -> published but empty")
    df.columns = [str(c).strip() for c in df.columns]
    return df


_METRICS_COLS = ["create_time", "symbol", "sum_open_interest",
                 "sum_open_interest_value", "count_toptrader_long_short_ratio",
                 "sum_toptrader_long_short_ratio", "count_long_short_ratio",
                 "sum_taker_long_short_vol_ratio"]
_DEPTH_COLS = ["timestamp", "percentage", "depth", "notional"]
_FUNDING_COLS = ["calc_time", "funding_interval_hours", "last_funding_rate"]
_AGGTRADE_COLS = ["agg_trade_id", "price", "quantity", "first_trade_id",
                  "last_trade_id", "transact_time", "is_buyer_maker"]
_KLINE_COLS = ["open_time", "open", "high", "low", "close", "volume", "close_time",
               "quote_volume", "count", "taker_buy_volume", "taker_buy_quote_volume",
               "ignore"]


def _load_kline_family(kind: str, sym: str, day: date, interval: str,
                       value_name: str, use_cache: bool = True) -> pd.DataFrame:
    """markPriceKlines / premiumIndexKlines / indexPriceKlines share one schema.

    Note the filename convention: these live under <kind>/<SYM>/<interval>/ but
    the file itself is named <SYM>-<interval>-<date>.zip with NO kind in it.
    Guessing <SYM>-<kind>-<interval>-<date>.zip returns 404 for every one of
    them, which looks exactly like "this data does not exist".
    """
    cp = _cache(f"{kind}_{interval}", sym, day.isoformat())
    if use_cache and cp.exists():
        return pd.read_parquet(cp)
    url = f"{FUT}/daily/{kind}/{sym}/{interval}/{sym}-{interval}-{day.isoformat()}.zip"
    df = _get_zip_csv(url, f"{kind} {day}", names=_KLINE_COLS)
    out = pd.DataFrame({
        "ts_ms": _normalize_ts(df["open_time"].to_numpy()),
        f"{value_name}_open": df["open"].astype(float),
        f"{value_name}_high": df["high"].astype(float),
        f"{value_name}_low": df["low"].astype(float),
        f"{value_name}": df["close"].astype(float),
    }).sort_values("ts_ms").reset_index(drop=True)
    out.to_parquet(cp, index=False)
    return out


def load_premium_index(sym: str = "BTCUSDT", day: date | None = None,
                       interval: str = "1m") -> pd.DataFrame:
    """Perp premium over the spot index, in DECIMAL. Multiply by 1e4 for bps."""
    day = day or (date.today() - timedelta(days=2))
    return _load_kline_family("premiumIndexKlines", sym, day, interval, "premium")


def load_mark_price(sym: str = "BTCUSDT", day: date | None = None,
                    interval: str = "1m") -> pd.DataFrame:
    day = day or (date.today() - timedelta(days=2))
    return _load_kline_family("markPriceKlines", sym, day, interval, "mark")


def load_index_price(sym: str = "BTCUSDT", day: date | None = None,
                     interval: str = "1m") -> pd.DataFrame:
    day = day or (date.today() - timedelta(days=2))
    return _load_kline_family("indexPriceKlines", sym, day, interval, "index")


def load_futures_klines(sym: str = "BTCUSDT", day: date | None = None,
                        interval: str = "1m") -> pd.DataFrame:
    day = day or (date.today() - timedelta(days=2))
    cp = _cache(f"klines_{interval}", sym, day.isoformat())
    if cp.exists():
        return pd.read_parquet(cp)
    url = f"{FUT}/daily/klines/{sym}/{interval}/{sym}-{interval}-{day.isoformat()}.zip"
    df = _get_zip_csv(url, f"futures klines {day}", names=_KLINE_COLS)
    out = pd.DataFrame({
        "ts_ms": _normalize_ts(df["open_time"].to_numpy()),
        "open": df["open"].astype(float), "high": df["high"].astype(float),
        "low": df["low"].astype(float), "close": df["close"].astype(float),
        "volume": df["volume"].astype(float),
        "trades": df["count"].astype(float),
        "taker_buy_volume": df["taker_buy_volume"].astype(float),
    }).sort_values("ts_ms").reset_index(drop=True)
    # Taker buy share: >0.5 means aggressive buying dominated the bar. A cheap
    # order-flow imbalance measure that needs no tick data.
    out["taker_buy_share"] = (out["taker_buy_volume"]
                              / out["volume"].replace(0.0, np.nan)).fillna(0.5)
    out.to_parquet(cp, index=False)
    return out


def load_metrics(sym: str = "BTCUSDT", day: date | None = None) -> pd.DataFrame:
    """Open interest and positioning, every 5 minutes.

    Columns out: ts_ms, open_interest (contracts), open_interest_usd,
    toptrader_account_ls, toptrader_position_ls, all_account_ls, taker_vol_ls.

    The three long/short ratios measure different crowds: `toptrader_*` are the
    largest accounts (by count and by position size), `all_account_ls` is
    everybody, and `taker_vol_ls` is aggressive flow. They disagree before
    cascades, which is the point of keeping all four.
    """
    day = day or (date.today() - timedelta(days=2))
    cp = _cache("metrics", sym, day.isoformat())
    if cp.exists():
        return pd.read_parquet(cp)
    url = f"{FUT}/daily/metrics/{sym}/{sym}-metrics-{day.isoformat()}.zip"
    df = _get_zip_csv(url, f"metrics {day}", names=_METRICS_COLS)
    ts = pd.to_datetime(df["create_time"], utc=True, errors="coerce")
    out = pd.DataFrame({
        "ts_ms": dt_to_ms(ts),
        "open_interest": pd.to_numeric(df["sum_open_interest"], errors="coerce"),
        "open_interest_usd": pd.to_numeric(df["sum_open_interest_value"], errors="coerce"),
        "toptrader_account_ls": pd.to_numeric(df["count_toptrader_long_short_ratio"], errors="coerce"),
        "toptrader_position_ls": pd.to_numeric(df["sum_toptrader_long_short_ratio"], errors="coerce"),
        "all_account_ls": pd.to_numeric(df["count_long_short_ratio"], errors="coerce"),
        "taker_vol_ls": pd.to_numeric(df["sum_taker_long_short_vol_ratio"], errors="coerce"),
    }).dropna(subset=["ts_ms"]).sort_values("ts_ms").reset_index(drop=True)
    # Open interest on BTCUSDT perp is never zero. A zero or negative print is a
    # bad row, and left in place it produces a -100% OI drawdown that outranks
    # every real cascade in the sample -- which is exactly how it was found.
    bad = out["open_interest_usd"] <= 0
    if bad.any():
        out.loc[bad, ["open_interest", "open_interest_usd"]] = np.nan
    out.to_parquet(cp, index=False)
    return out


def load_book_depth(sym: str = "BTCUSDT", day: date | None = None) -> pd.DataFrame:
    """Cumulative resting notional within +/-0.2, 1, 2, 3, 4, 5% of mid, every 30s.

    Pivoted wide: ts_ms plus bid_<band>pct_usd / ask_<band>pct_usd, where band
    is one of 0p2, 1, 2, 3, 4, 5. Negative `percentage` in the raw file is the
    BID side (below mid).

    The notional is CUMULATIVE, not per-level: the 2% figure contains the 1%
    figure. So `bid_1pct_usd` answers "how much is resting within 1% below
    mid", and a per-band slice needs a difference. The 0p2 band -- 20bps, the
    scale of the dislocations this repo chases -- is the one that matters for
    sizing, and it is roughly 6% of the 5% band, which is why sizing off
    headline depth overstates what you can lift by more than an order of
    magnitude.

    This is the only direct observation of resting liquidity available free, and
    it is what makes `liquidity withdrawal` a measurement rather than a story.
    """
    day = day or (date.today() - timedelta(days=2))
    cp = _cache("bookdepth", sym, day.isoformat())
    if cp.exists():
        return pd.read_parquet(cp)
    url = f"{FUT}/daily/bookDepth/{sym}/{sym}-bookDepth-{day.isoformat()}.zip"
    df = _get_zip_csv(url, f"bookDepth {day}", names=_DEPTH_COLS)
    ts = pd.to_datetime(df["timestamp"], utc=True, errors="coerce")
    d = pd.DataFrame({
        "ts_ms": dt_to_ms(ts),
        "pct": pd.to_numeric(df["percentage"], errors="coerce"),
        "notional": pd.to_numeric(df["notional"], errors="coerce"),
    }).dropna()
    d["side"] = np.where(d["pct"] < 0, "bid", "ask")
    # Bands are +/-0.2, 1, 2, 3, 4, 5 percent. `.round()` maps 0.2 -> 0 and
    # loses the band closest to touch, which is the only one at the scale of
    # the dislocations this repo trades. Label from the value, never round it.
    d["band"] = d["pct"].abs().map(lambda v: BAND_LABEL.get(round(v, 1), f"{v:g}"))
    wide = (d.pivot_table(index="ts_ms", columns=["side", "band"],
                          values="notional", aggfunc="last")
            .sort_index())
    wide.columns = [f"{s}_{b}pct_usd" for s, b in wide.columns]
    out = wide.reset_index()
    for b in ("0p2", "1", "2", "5"):
        bc, ac = f"bid_{b}pct_usd", f"ask_{b}pct_usd"
        if bc in out.columns and ac in out.columns:
            out[f"depth_{b}pct_usd"] = out[bc] + out[ac]
            # Imbalance in [-1, 1]: +1 is all bid, -1 all ask. A sharp negative
            # swing is bids being pulled, which is how a cascade begins.
            tot = (out[bc] + out[ac]).replace(0.0, np.nan)
            out[f"depth_imb_{b}pct"] = ((out[bc] - out[ac]) / tot).fillna(0.0)
    out.to_parquet(cp, index=False)
    return out


def load_funding(sym: str = "BTCUSDT", month: str | None = None) -> pd.DataFrame:
    """Realized funding, one row per settlement. `month` as 'YYYY-MM'.

    `funding_interval_hours` is NOT always 8: TIAUSDT settles 4-hourly
    throughout and SOLUSDT has a 2-hourly stretch. Callers annualizing these
    rates must read that column rather than assume three settlements a day.
    """
    month = month or (date.today() - timedelta(days=40)).strftime("%Y-%m")
    cp = _cache("funding", sym, month)
    if cp.exists():
        return pd.read_parquet(cp)
    url = f"{FUT}/monthly/fundingRate/{sym}/{sym}-fundingRate-{month}.zip"
    df = _get_zip_csv(url, f"fundingRate {month}", names=_FUNDING_COLS)
    out = pd.DataFrame({
        "ts_ms": _normalize_ts(df["calc_time"].to_numpy()),
        "funding_interval_hours": pd.to_numeric(df["funding_interval_hours"], errors="coerce"),
        "funding_rate": pd.to_numeric(df["last_funding_rate"], errors="coerce"),
    }).dropna().sort_values("ts_ms").reset_index(drop=True)
    out.to_parquet(cp, index=False)
    return out


def load_futures_trades(sym: str = "BTCUSDT", day: date | None = None) -> VenueData:
    """Futures aggTrades, same schema as the spot loader so align.py accepts it."""
    day = day or (date.today() - timedelta(days=2))
    cp = _cache("aggtrades", sym, day.isoformat())
    if cp.exists():
        return VenueData("binance_perp", sym, Fidelity.TRADES,
                         pd.read_parquet(cp), "cached")
    url = f"{FUT}/daily/aggTrades/{sym}/{sym}-aggTrades-{day.isoformat()}.zip"
    df = _get_zip_csv(url, f"futures aggTrades {day}", names=_AGGTRADE_COLS)
    cols = {c.lower(): c for c in df.columns}
    tcol = cols.get("transact_time") or cols.get("timestamp") or cols.get("time")
    out = pd.DataFrame({
        "ts_ms": _normalize_ts(df[tcol].to_numpy()),
        "price": df[cols["price"]].astype(float),
        "qty": df[cols.get("quantity", cols.get("qty"))].astype(float),
        "aggressor_sell": df[cols["is_buyer_maker"]].astype(bool),
    }).sort_values("ts_ms").reset_index(drop=True)
    out.to_parquet(cp, index=False)
    return VenueData("binance_perp", sym, Fidelity.TRADES, out,
                     f"{len(out):,} futures aggTrades {day}")
