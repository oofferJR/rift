"""Free historical loaders, one per venue, plus the honest fidelity each gives.

THE AWKWARD FINDING, up front: the venue pair in the original thesis — Coinbase
vs Binance — is the one pair where free trade-level history is NOT available on
both sides.

  Binance   data.binance.vision publishes aggTrades and 1s klines for all of
            history, free, no key.                          -> Fidelity.TRADES
  Bybit     public.bybit.com publishes daily trade CSVs.     -> Fidelity.TRADES
  OKX       CDN publishes daily trade dumps.                 -> Fidelity.TRADES
  Coinbase  public REST gives 1-MINUTE CANDLES only. Its trade endpoint walks
            backwards by trade id and is not practical past a few days.
                                                            -> Fidelity.CANDLE_1M
  Kraken    REST OHLC returns ~720 bars. Full history is a manually-downloaded
            quarterly dump, not automatable.                 -> Fidelity.CANDLE_1M

What that means for the research, concretely: a Binance-vs-Coinbase backtest on
free data is a MID-PRICE study at 1-minute resolution. A one-minute candle hides
every sub-minute dislocation, which is where this entire strategy lives, and it
cannot tell you whether a gap was ever simultaneously executable. Such a result
is an upper bound on edge and is stamped CANDLE_1M so nobody quotes it as a P&L.

To get a defensible answer you either:
  (a) run the study on Binance/Bybit/OKX, where all three sides have real prints
      and ms timestamps — different venues than the thesis, honest fidelity; or
  (b) buy Coinbase tick data (Tardis.dev, CryptoHFTData) and plug it into
      `load_l2_parquet` below, which is the hook for exactly that.
Option (a) is the default here because it costs nothing and answers the
structural question — how fast does a cross-venue gap decay — which transfers
across venue pairs even though the fee math does not.
"""
from __future__ import annotations

import io
import zipfile
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from core.config import LAKE, ensure_dirs
from core.schemas import Fidelity

BINANCE_BASE = "https://data.binance.vision/data/spot/daily"
BYBIT_BASE = "https://public.bybit.com/trading"
OKX_BASE = "https://www.okx.com/cdn/okex/traderecords/trades/daily"
COINBASE_API = "https://api.exchange.coinbase.com"

# Binance switched SPOT timestamps from milliseconds to MICROseconds on
# 2025-01-01. A parser written for ms silently produces timestamps ~1000x in the
# future for every file after that date, which looks like a clock bug and gets
# "fixed" by the wrong person three days later. Detected by magnitude below.
_MICRO_CUTOVER = date(2025, 1, 1)


@dataclass
class VenueData:
    """Normalized output of any loader. `fidelity` travels with the data."""
    venue: str
    base: str
    fidelity: Fidelity
    frame: pd.DataFrame      # ts_ms index; cols depend on fidelity
    note: str = ""

    def __len__(self) -> int:
        return len(self.frame)


def _client(timeout: float = 60.0):
    import httpx
    return httpx.Client(timeout=timeout, follow_redirects=True,
                        headers={"User-Agent": "rift-backtest/0.1"})


def _cache_path(venue: str, base: str, kind: str, day: date) -> Path:
    ensure_dirs()
    d = LAKE / venue / base / kind
    d.mkdir(parents=True, exist_ok=True)
    return d / f"{day.isoformat()}.parquet"


def _normalize_ts(raw: np.ndarray) -> np.ndarray:
    """Coerce epoch ints of unknown unit to milliseconds.

    Magnitude test rather than a date rule, so it also catches second- and
    nanosecond-stamped files from third-party mirrors.
    """
    a = np.asarray(raw, dtype="float64")
    med = float(np.nanmedian(a))
    if med > 1e17:        # nanoseconds
        a = a / 1e6
    elif med > 1e14:      # microseconds
        a = a / 1e3
    elif med < 1e11:      # seconds
        a = a * 1e3
    return a.astype("int64")


# ---------------------------------------------------------------------------
# Binance — aggTrades (real prints, ms/us stamps)
# ---------------------------------------------------------------------------
def load_binance_trades(symbol: str = "BTCUSDT", day: date | None = None,
                        use_cache: bool = True) -> VenueData:
    day = day or (datetime.now(timezone.utc).date() - timedelta(days=2))
    cp = _cache_path("binance", symbol, "trades", day)
    if use_cache and cp.exists():
        return VenueData("binance", symbol, Fidelity.TRADES,
                         pd.read_parquet(cp), "cached")

    url = f"{BINANCE_BASE}/aggTrades/{symbol}/{symbol}-aggTrades-{day.isoformat()}.zip"
    with _client() as c:
        r = c.get(url)
        if r.status_code != 200:
            raise FileNotFoundError(f"binance aggTrades {day} -> HTTP {r.status_code}")
        payload = r.content

    cols = ["agg_id", "price", "qty", "first_id", "last_id", "ts",
            "is_buyer_maker", "is_best_match"]
    with zipfile.ZipFile(io.BytesIO(payload)) as z:
        name = z.namelist()[0]
        with z.open(name) as fh:
            head = fh.read(256).decode("utf-8", "replace")
        has_header = "price" in head.split("\n")[0].lower()
        with z.open(name) as fh:
            df = pd.read_csv(fh, header=0 if has_header else None,
                             names=None if has_header else cols)
    if has_header:
        df.columns = [str(c).strip().lower() for c in df.columns]
        ren = {"transact_time": "ts", "timestamp": "ts", "time": "ts",
               "quantity": "qty", "agg_trade_id": "agg_id"}
        df = df.rename(columns=ren)

    out = pd.DataFrame({
        "ts_ms": _normalize_ts(df["ts"].to_numpy()),
        "price": df["price"].astype(float).to_numpy(),
        "qty": df["qty"].astype(float).to_numpy(),
        # is_buyer_maker True => the aggressor was a SELLER (hit the bid).
        "aggressor_sell": df["is_buyer_maker"].astype(bool).to_numpy(),
    }).sort_values("ts_ms").reset_index(drop=True)

    out.to_parquet(cp, index=False)
    return VenueData("binance", symbol, Fidelity.TRADES, out,
                     f"{len(out):,} aggTrades {day}")


def load_binance_klines_1s(symbol: str = "BTCUSDT", day: date | None = None,
                           use_cache: bool = True) -> VenueData:
    """1-second OHLCV. Coarser than trades but ~20x smaller; good for vol work."""
    day = day or (datetime.now(timezone.utc).date() - timedelta(days=2))
    cp = _cache_path("binance", symbol, "k1s", day)
    if use_cache and cp.exists():
        return VenueData("binance", symbol, Fidelity.CANDLE_1S,
                         pd.read_parquet(cp), "cached")

    url = f"{BINANCE_BASE}/klines/{symbol}/1s/{symbol}-1s-{day.isoformat()}.zip"
    with _client() as c:
        r = c.get(url)
        if r.status_code != 200:
            raise FileNotFoundError(f"binance 1s klines {day} -> HTTP {r.status_code}")
        payload = r.content

    names = ["open_time", "open", "high", "low", "close", "volume", "close_time",
             "quote_volume", "trades", "taker_buy_base", "taker_buy_quote", "ignore"]
    with zipfile.ZipFile(io.BytesIO(payload)) as z:
        n = z.namelist()[0]
        with z.open(n) as fh:
            head = fh.read(200).decode("utf-8", "replace")
        has_header = "open_time" in head.lower() or "open" in head.split(",")[1:2]
        with z.open(n) as fh:
            df = pd.read_csv(fh, header=0 if has_header else None,
                             names=None if has_header else names)
    df.columns = [str(c).strip().lower() for c in df.columns][:len(df.columns)]
    out = pd.DataFrame({
        "ts_ms": _normalize_ts(df["open_time"].to_numpy()),
        "open": df["open"].astype(float), "high": df["high"].astype(float),
        "low": df["low"].astype(float), "close": df["close"].astype(float),
        "volume": df["volume"].astype(float),
    }).sort_values("ts_ms").reset_index(drop=True)
    out.to_parquet(cp, index=False)
    return VenueData("binance", symbol, Fidelity.CANDLE_1S, out,
                     f"{len(out):,} 1s bars {day}")


# ---------------------------------------------------------------------------
# Bybit — daily trade CSV (real prints)
# ---------------------------------------------------------------------------
def load_bybit_trades(symbol: str = "BTCUSDT", day: date | None = None,
                      use_cache: bool = True) -> VenueData:
    day = day or (datetime.now(timezone.utc).date() - timedelta(days=2))
    cp = _cache_path("bybit", symbol, "trades", day)
    if use_cache and cp.exists():
        return VenueData("bybit", symbol, Fidelity.TRADES,
                         pd.read_parquet(cp), "cached")

    url = f"{BYBIT_BASE}/{symbol}/{symbol}{day.isoformat()}.csv.gz"
    with _client() as c:
        r = c.get(url)
        if r.status_code != 200:
            raise FileNotFoundError(f"bybit trades {day} -> HTTP {r.status_code}")
        df = pd.read_csv(io.BytesIO(r.content), compression="gzip")

    df.columns = [str(c).strip() for c in df.columns]
    out = pd.DataFrame({
        "ts_ms": _normalize_ts(df["timestamp"].to_numpy()),
        "price": df["price"].astype(float).to_numpy(),
        "qty": df["size"].astype(float).to_numpy(),
        "aggressor_sell": (df["side"].astype(str).str.lower() == "sell").to_numpy(),
    }).sort_values("ts_ms").reset_index(drop=True)
    out.to_parquet(cp, index=False)
    return VenueData("bybit", symbol, Fidelity.TRADES, out,
                     f"{len(out):,} trades {day}")


# ---------------------------------------------------------------------------
# OKX — daily trade dump (real prints)
# ---------------------------------------------------------------------------
def load_okx_trades(symbol: str = "BTC-USDT", day: date | None = None,
                    use_cache: bool = True) -> VenueData:
    day = day or (datetime.now(timezone.utc).date() - timedelta(days=2))
    cp = _cache_path("okx", symbol, "trades", day)
    if use_cache and cp.exists():
        return VenueData("okx", symbol, Fidelity.TRADES,
                         pd.read_parquet(cp), "cached")

    stamp = day.strftime("%Y%m%d")
    url = f"{OKX_BASE}/{stamp}/{symbol}-trades-{day.isoformat()}.zip"
    with _client() as c:
        r = c.get(url)
        if r.status_code != 200:
            raise FileNotFoundError(f"okx trades {day} -> HTTP {r.status_code}")
        with zipfile.ZipFile(io.BytesIO(r.content)) as z:
            with z.open(z.namelist()[0]) as fh:
                df = pd.read_csv(fh)

    df.columns = [str(c).strip().lower() for c in df.columns]
    tcol = next(c for c in df.columns if "time" in c or c == "ts")
    pcol = next(c for c in df.columns if "price" in c)
    scol = next(c for c in df.columns if c in ("size", "sz", "qty", "amount"))
    side = next((c for c in df.columns if "side" in c), None)
    out = pd.DataFrame({
        "ts_ms": _normalize_ts(df[tcol].to_numpy()),
        "price": df[pcol].astype(float).to_numpy(),
        "qty": df[scol].astype(float).to_numpy(),
        "aggressor_sell": (df[side].astype(str).str.lower() == "sell").to_numpy()
                           if side else np.zeros(len(df), bool),
    }).sort_values("ts_ms").reset_index(drop=True)
    out.to_parquet(cp, index=False)
    return VenueData("okx", symbol, Fidelity.TRADES, out,
                     f"{len(out):,} trades {day}")


# ---------------------------------------------------------------------------
# Coinbase — 1m candles only (see module docstring)
# ---------------------------------------------------------------------------
def load_coinbase_candles(product: str = "BTC-USD", day: date | None = None,
                          granularity: int = 60,
                          use_cache: bool = True) -> VenueData:
    """Coinbase Exchange public candles. 300 bars per request, so a day of
    1-minute bars is 5 calls. Returns CANDLE_1M fidelity — mid-price study only.
    """
    day = day or (datetime.now(timezone.utc).date() - timedelta(days=2))
    cp = _cache_path("coinbase", product, f"c{granularity}", day)
    if use_cache and cp.exists():
        return VenueData("coinbase", product, Fidelity.CANDLE_1M,
                         pd.read_parquet(cp), "cached")

    start = datetime(day.year, day.month, day.day, tzinfo=timezone.utc)
    end = start + timedelta(days=1)
    rows: list[list] = []
    with _client() as c:
        cur = start
        step = timedelta(seconds=granularity * 300)
        while cur < end:
            stop = min(cur + step, end)
            r = c.get(f"{COINBASE_API}/products/{product}/candles",
                      params={"granularity": granularity,
                              "start": cur.isoformat(), "end": stop.isoformat()})
            if r.status_code == 200:
                rows.extend(r.json())
            cur = stop

    if not rows:
        raise FileNotFoundError(f"coinbase candles {day} -> empty")
    # Coinbase returns [time, low, high, open, close, volume] — note the order.
    df = pd.DataFrame(rows, columns=["time", "low", "high", "open", "close", "volume"])
    out = pd.DataFrame({
        "ts_ms": _normalize_ts(df["time"].to_numpy()),
        "open": df["open"].astype(float), "high": df["high"].astype(float),
        "low": df["low"].astype(float), "close": df["close"].astype(float),
        "volume": df["volume"].astype(float),
    }).drop_duplicates("ts_ms").sort_values("ts_ms").reset_index(drop=True)
    out.to_parquet(cp, index=False)
    return VenueData("coinbase", product, Fidelity.CANDLE_1M, out,
                     f"{len(out):,} {granularity}s candles {day}")


def load_l2_parquet(path: str | Path, venue: str, base: str = "BTC") -> VenueData:
    """Hook for PAID L2 data (Tardis.dev, CryptoHFTData) you bring yourself.

    Expected columns: ts_ms, and bid_px_0..N / bid_sz_0..N / ask_px_0..N /
    ask_sz_0..N. This is the only path to Fidelity.BOOK_L2 and therefore the only
    way to get a fill-quality answer rather than a gap-existence answer.
    """
    df = pd.read_parquet(path)
    if "ts_ms" not in df.columns:
        raise ValueError("L2 parquet needs a ts_ms column")
    df["ts_ms"] = _normalize_ts(df["ts_ms"].to_numpy())
    return VenueData(venue, base, Fidelity.BOOK_L2,
                     df.sort_values("ts_ms").reset_index(drop=True),
                     f"{len(df):,} L2 snapshots from {Path(path).name}")


LOADERS = {
    "binance": load_binance_trades,
    "bybit": load_bybit_trades,
    "okx": load_okx_trades,
    "coinbase": load_coinbase_candles,
}


def load_binance_klines(symbol: str = "BTCUSDT", day: date | None = None,
                        interval: str = "1m", use_cache: bool = True) -> VenueData:
    """Spot OHLCV at an arbitrary interval.

    Exists for the perp-spot basis: the tradeable basis is Binance perp against
    BINANCE SPOT, not against the composite index that `premiumIndexKlines`
    quotes. Those two differ by several bps in stress, and only the first is
    something you can actually lift.
    """
    day = day or (datetime.now(timezone.utc).date() - timedelta(days=2))
    cp = _cache_path("binance", symbol, f"k{interval}", day)
    if use_cache and cp.exists():
        fid = Fidelity.CANDLE_1S if interval.endswith("s") else Fidelity.CANDLE_1M
        return VenueData("binance", symbol, fid, pd.read_parquet(cp), "cached")

    url = f"{BINANCE_BASE}/klines/{symbol}/{interval}/{symbol}-{interval}-{day.isoformat()}.zip"
    with _client() as c:
        r = c.get(url)
        if r.status_code != 200:
            raise FileNotFoundError(f"binance {interval} klines {day} -> HTTP {r.status_code}")
        payload = r.content

    names = ["open_time", "open", "high", "low", "close", "volume", "close_time",
             "quote_volume", "trades", "taker_buy_base", "taker_buy_quote", "ignore"]
    with zipfile.ZipFile(io.BytesIO(payload)) as z:
        n = z.namelist()[0]
        with z.open(n) as fh:
            head = fh.read(200).decode("utf-8", "replace")
        has_header = "open_time" in head.lower()
        with z.open(n) as fh:
            df = pd.read_csv(fh, header=0 if has_header else None,
                             names=None if has_header else names)
    df.columns = [str(c).strip().lower() for c in df.columns][:len(df.columns)]
    out = pd.DataFrame({
        "ts_ms": _normalize_ts(df["open_time"].to_numpy()),
        "open": df["open"].astype(float), "high": df["high"].astype(float),
        "low": df["low"].astype(float), "close": df["close"].astype(float),
        "volume": df["volume"].astype(float),
        "trades": df["trades"].astype(float),
        "taker_buy_base": df["taker_buy_base"].astype(float),
    }).sort_values("ts_ms").reset_index(drop=True)
    out.to_parquet(cp, index=False)
    fid = Fidelity.CANDLE_1S if interval.endswith("s") else Fidelity.CANDLE_1M
    return VenueData("binance", symbol, fid, out, f"{len(out):,} {interval} bars {day}")
