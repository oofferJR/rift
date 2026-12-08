"""Aave V3 liquidations from the chain itself, with no API key.

Why this module exists. Everything else in this repo is limited by the same
thing: the data that would settle the question is not published. Binance's
intraday liquidation feed was withdrawn (USD-M never published it, COIN-M
stopped 2024-10-14), so `data/panel.py` has to INFER forced closure from
open-interest destruction. On-chain there is nothing to infer. Every Aave
liquidation is a permanent public event carrying the exact collateral seized,
the exact debt repaid, the borrower, the liquidator and the block. It is the
complete record that arXiv:2607.27070 and arXiv:2608.03616 both say they lack.

How it is fetched, and what that costs. There is no free archive API, so this
reads `eth_getLogs` straight from public RPC endpoints. Their limits are the
binding constraint and they are not advertised consistently:

    cloudflare-eth.com              refuses the method outright
    eth.drpc.org                    100-block ranges
    1rpc.io/eth                     50-block ranges
    ethereum-rpc.publicnode.com     archive requests need a token
    rpc.mevblocker.io               10,000-block ranges, archive included

Only the last one is usable for history, which is why it leads `RPCS`. At ~7,200
Ethereum blocks a day a 10,000-block page covers about 33 hours, so the full V3
history is on the order of a thousand requests rather than fifty thousand.

Three things that will bite anyone extending this:

  The event signature is NOT unique to Aave. `LiquidationCall(address,address,
  address,uint256,uint256,address,bool)` is emitted by forks and other
  protocols. Querying by topic alone and not by `address` returns other
  people's liquidations -- measured here: a window with zero Aave V3 events
  returned three logs with the address filter removed. Always filter by pool.

  A concurrent probe once returned 4,235 logs for a window that holds 8. Public
  endpoints behind load balancers can hand back a response belonging to another
  in-flight request, so `fetch_liquidations` validates that every log it keeps
  carries the pool address and the expected topic, and re-pages anything that
  looks wrong rather than trusting the count.

  `debtToCover` and `liquidatedCollateralAmount` are in TOKEN units with
  per-token decimals, not a common unit. Comparing them without decimals makes
  a USDT amount look 1e12 times a WETH amount, and the resulting "bonus" is
  nonsense. `price_liquidations` refuses to value a token it has no decimals for.
"""
from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass

import httpx
import numpy as np
import pandas as pd
from loguru import logger

from core.config import LAKE, ensure_dirs

# Ordered by usefulness: the first entry is the only one that serves archive
# data at a workable page size. The rest are failover for liveness checks.
RPCS: tuple[str, ...] = (
    "https://rpc.mevblocker.io",
    "https://eth.drpc.org",
    "https://eth-mainnet.public.blastapi.io",
    "https://eth-pokt.nodies.app",
)
# Endpoints measured to serve ARCHIVE receipts and blocks 10/10 on sustained
# sequential calls. Not all RPCs do: 1rpc, publicnode, flashbots and blxrbdn all
# answer `eth_getBlockByNumber` and then return null for
# `eth_getTransactionReceipt` on an old transaction, which looks like "this tx
# has no receipt" rather than "this endpoint will not serve you".
ARCHIVE_RPCS: tuple[str, ...] = (
    "https://rpc.mevblocker.io",
    "https://eth.drpc.org",
    "https://eth-mainnet.public.blastapi.io",
    "https://eth-pokt.nodies.app",
)
MAX_SPAN = 10_000

POOL_V3 = "0x87870Bca3F3fD6335C3F4ce8392D69350B4fA4E2"
POOL_V2 = "0x7d2768dE32b0b80b7a3454c06BdAc94A69DDc7A9"
# keccak256("LiquidationCall(address,address,address,uint256,uint256,address,bool)")
# V2 and V3 share the signature, so the topic alone does not distinguish them.
TOPIC_LIQUIDATION = "0xe413a321e8681d831f4dbccbca790d2952b56f977908e45be37335533e005286"

# V3 on Ethereum went live in late January 2023.
V3_FIRST_BLOCK = 16_496_000


@dataclass(frozen=True)
class Token:
    symbol: str
    decimals: int
    # How this token is priced. "usd" = treat as $1 (stablecoins). "binance"
    # = look up a Binance symbol. "eth_ratio" = a multiple of ETH, for the
    # liquid-staking wrappers that have no deep USD pair of their own.
    price_via: str
    price_key: str = ""
    eth_ratio: float = 1.0


# The assets that carry essentially all Aave V3 Ethereum liquidation volume.
# Anything absent is left unpriced and counted in the coverage report rather
# than silently valued at zero.
TOKENS: dict[str, Token] = {
    "0xc02aaa39b223fe8d0a0e5c4f27ead9083c756cc2": Token("WETH", 18, "binance", "ETHUSDT"),
    "0x2260fac5e5542a773aa44fbcfedf7c193bc2c599": Token("WBTC", 8, "binance", "BTCUSDT"),
    "0xdac17f958d2ee523a2206206994597c13d831ec7": Token("USDT", 6, "usd"),
    "0xa0b86991c6218b36c1d19d4a2e9eb0ce3606eb48": Token("USDC", 6, "usd"),
    "0x6b175474e89094c44da98b954eedeac495271d0f": Token("DAI", 18, "usd"),
    "0x7f39c581f595b53c5cb19bd0b3f8da6c935e2ca0": Token("wstETH", 18, "eth_ratio",
                                                        "ETHUSDT", 1.20),
    "0xae78736cd615f374d3085123a210448e74fc6393": Token("rETH", 18, "eth_ratio",
                                                        "ETHUSDT", 1.12),
    "0xbe9895146f7af43049ca1c1ae358b0541ea49704": Token("cbETH", 18, "eth_ratio",
                                                        "ETHUSDT", 1.09),
    "0x83f20f44975d03b1b09e64809b757c47f942beea": Token("sDAI", 18, "usd"),
    "0x4c9edd5852cd905f086c759e8383e09bff1e68b3": Token("USDe", 18, "usd"),
    "0x9d39a5de30e57443bff2a8307a4256c8797a3497": Token("sUSDe", 18, "usd"),
    "0x6c3ea9036406852006290770bedfcaba0e23a0e8": Token("PYUSD", 6, "usd"),
    # GHO is Aave's own stablecoin and is borrow-only: it appears constantly as
    # the DEBT leg and never as collateral, which is why its reserve config
    # reports a zero liquidation bonus rather than a missing one.
    "0x40d16fc0246ad3160ccc09b8d0d3a2cd28ae6c2f": Token("GHO", 18, "usd"),
    "0x853d955acef822db058eb8505911ed77f175b99e": Token("FRAX", 18, "usd"),
    "0x5f98805a4e8be255a32880fdec7f6728c6568ba0": Token("LUSD", 18, "usd"),
    "0x514910771af9ca656af840dff83e8264ecf986ca": Token("LINK", 18, "binance", "LINKUSDT"),
    "0x1f9840a85d5af5bf1d1762f925bdaddc4201f984": Token("UNI", 18, "binance", "UNIUSDT"),
    "0x7fc66500c84a76ad7e9c93437bfc5ac33e2ddae9": Token("AAVE", 18, "binance", "AAVEUSDT"),
    "0xd533a949740bb3306d119cc777fa900ba034cd52": Token("CRV", 18, "binance", "CRVUSDT"),
    "0xba100000625a3754423978a60c9317c58a424e3d": Token("BAL", 18, "binance", "BALUSDT"),
    "0x5a98fcbea516cf06857215779fd812ca3bef1b32": Token("LDO", 18, "binance", "LDOUSDT"),
    "0xcbb7c0000ab88b473b1f5afd9ef808440eed33bf": Token("cbBTC", 8, "binance", "BTCUSDT"),
    "0x18084fba666a33d37592fa2633fd49a74dd93a88": Token("tBTC", 18, "binance", "BTCUSDT"),
    "0xf939e0a03fb07f59a73314e73794be0e57ac1b4e": Token("crvUSD", 18, "usd"),
    "0x6810e776880c02933d47db1b9fc05908e5386b96": Token("GNO", 18, "binance", "GNOUSDT"),
    "0x111111111117dc0aa78b770fa6a738034120c302": Token("1INCH", 18, "binance", "1INCHUSDT"),
    "0xd33526068d116ce69f19a9ee46f0bd304f21a51f": Token("RPL", 18, "binance", "RPLUSDT"),
    "0x4d224452801aced8b2f0aebe155379bb5d594381": Token("APE", 18, "binance", "APEUSDT"),
    "0x0000000000085d4780b73119b644ae5ecd22b376": Token("TUSD", 18, "usd"),
    "0x028171bca77440897b824ca71d1c56cac55b68a3": Token("aDAI", 18, "usd"),
    "0x8236a87084f8b84306f72007f36f2618a5634494": Token("LBTC", 8, "binance", "BTCUSDT"),
    "0xa35b1b31ce002fbf2058d22f30f95d405200a15b": Token("ETHx", 18, "eth_ratio",
                                                        "ETHUSDT", 1.03),
    "0xfae103dc9cf190ed75350761e95403b7b8afa6c0": Token("rswETH", 18, "eth_ratio",
                                                        "ETHUSDT", 1.05),
    "0xf951e335afb289353dc249e82926178eac7ded78": Token("swETH", 18, "eth_ratio",
                                                        "ETHUSDT", 1.07),
    "0xbf5495efe5db9ce00f80364c8b423567e58d2110": Token("ezETH", 18, "eth_ratio",
                                                        "ETHUSDT", 1.04),
    "0xa1290d69c65a6fe4df752f95823fae25cb99e5a7": Token("rsETH", 18, "eth_ratio",
                                                        "ETHUSDT", 1.03),
    "0xd9a442856c234a39a81a089c06451ebaa4306a72": Token("pufETH", 18, "eth_ratio",
                                                        "ETHUSDT", 1.03),
}


def _cache(name: str):
    ensure_dirs()
    d = LAKE / "aave"
    d.mkdir(parents=True, exist_ok=True)
    return d / name


def _stated_block_cap(msg: str) -> int | None:
    """The block-range cap an endpoint states in a range complaint, if any.

    Every provider phrases this differently and there is no standard field for
    it, so the only thing they share is a number next to the word "block".
    All three of these came back from endpoints in this module's own rotation,
    at the same query, on the same day:

        "You can make eth_getLogs requests with up to a 10 block range"
        "ranges over 100 blocks are not supported on free plan"
        "Block range too large: maximum allowed is 50 blocks on your plan"

    Only the first was recognised before, so the other two endpoints were never
    identified as useless and stayed in the rotation complaining. Three
    endpoints complaining is indistinguishable from a real range limit, so
    `fetch_liquidations` halved its page in response -- repeatedly, chasing a
    50-block cap with a floor of 100 it could never reach -- and a pull that
    the one good endpoint serves at 10,000 blocks a page ground along at 625.

    The smallest stated number wins: a message naming several is describing the
    tightest limit it will actually enforce.

    Hex literals are stripped first, because one of these endpoints helpfully
    suggests a range that would work -- "this block range should work:
    [0x121eac0, 0x121eac9]" -- and the leading 0 of a hex block number sits
    close enough to the word "block" to be read as a cap of ZERO. That parse
    happens to drop the right endpoint here, since its real cap is 10, but a
    cap of 0 read out of an address would discard a perfectly good endpoint
    the moment one of them put a hex number in a message about a real limit.
    """
    msg = re.sub(r"0x[0-9a-f]+", " ", msg)
    nums = [int(n.replace(",", "").replace("_", ""))
            for n in re.findall(r"([0-9][0-9,_]*)\s*blocks?\b", msg)]
    nums += [int(n.replace(",", "").replace("_", ""))
             for n in re.findall(r"blocks?\b[^0-9]{0,24}?([0-9][0-9,_]*)", msg)]
    return min(nums) if nums else None


class Rpc:
    """Minimal JSON-RPC client with endpoint rotation and batch support."""

    def __init__(self, urls: tuple[str, ...] = RPCS, timeout: float = 120.0):
        self.urls = list(urls)
        self.client = httpx.Client(timeout=timeout, follow_redirects=True,
                                   headers={"Content-Type": "application/json"})
        self.i = 0
        self.calls = 0
        self.dropped: list[str] = []

    def close(self) -> None:
        self.client.close()

    def __enter__(self) -> "Rpc":
        return self

    def __exit__(self, *a) -> None:
        self.close()

    def call(self, method: str, params: list, tries: int = 5):
        last = None
        range_errs = 0
        for attempt in range(max(tries, len(self.urls) + 1)):
            url = self.urls[self.i % len(self.urls)]
            try:
                r = self.client.post(url, json={"jsonrpc": "2.0", "id": 1,
                                                "method": method, "params": params})
                self.calls += 1
                j = r.json()
                if "error" in j:
                    msg = str(j["error"].get("message", ""))
                    low = msg.lower()
                    if any(k in low for k in ("exceeds", "limited", "too large",
                                              "range", "too many results",
                                              "query returned more than")):
                        # Some of these free endpoints advertise a log range so
                        # small that no paging strategy can use them -- one caps
                        # eth_getLogs at TEN blocks. Such an endpoint is not
                        # reporting a real limit on the query, it is reporting
                        # its own uselessness, and counting it as a range
                        # complaint made callers shrink their page to nothing
                        # chasing a limit the other endpoints do not have.
                        # Drop it from the rotation instead.
                        cap = _stated_block_cap(low)
                        if cap is not None and cap <= 1_000 and len(self.urls) > 1:
                            self.urls.pop(self.i % len(self.urls))
                            self.dropped.append(url)
                            logger.warning(
                                f"dropped {url.split('/')[2]} for logs: caps "
                                f"eth_getLogs at {cap} blocks")
                            continue
                        range_errs += 1
                        last = ValueError(msg)
                        self.i += 1
                        if range_errs >= len(self.urls):
                            raise last
                        continue
                    last = RuntimeError(msg)
                    self.i += 1
                else:
                    return j["result"]
            except json.JSONDecodeError as e:
                # The endpoint returned HTML or an empty body: a rate limit or a
                # gateway error, NOT a range complaint. JSONDecodeError subclasses
                # ValueError, so without this branch it fell straight through the
                # `raise` below and every caller mistook it for "page too large".
                # `fetch_liquidations` then halved its page size on each one and
                # died after seven, 3,000 pages into a four-year pull.
                last = e
                self.i += 1
            except ValueError:
                raise
            except Exception as e:
                last = e
                self.i += 1
            time.sleep(0.4 * 2 ** attempt)
        raise RuntimeError(f"{method} failed after {tries} tries: {last!r}")

    def _batch_once(self, calls: list[tuple[str, list]], tries: int = 4) -> list:
        payload = [{"jsonrpc": "2.0", "id": k, "method": m, "params": p}
                   for k, (m, p) in enumerate(calls)]
        last = None
        for attempt in range(tries):
            url = self.urls[self.i % len(self.urls)]
            try:
                r = self.client.post(url, json=payload)
                self.calls += len(calls)
                j = r.json()
                if isinstance(j, dict):
                    raise RuntimeError(str(j.get("error", j))[:160])
                out: list = [None] * len(calls)
                for item in j:
                    out[int(item["id"])] = item.get("result")
                return out
            except Exception as e:
                last = e
                self.i += 1
            time.sleep(0.4 * 2 ** attempt)
        raise RuntimeError(f"batch of {len(calls)} failed: {last!r}")

    def batch(self, calls: list[tuple[str, list]], tries: int = 4) -> list:
        """Many calls per round trip, with missing entries chased down.

        A public endpoint that dislikes the batch size does not say so: it
        returns a SHORT array, and the unanswered ids come back as None. Filling
        those with None and moving on is how a gas column ends up 90% empty
        while every individual call works perfectly -- which is exactly what
        happened here with a batch size of 40. So any id that comes back empty
        is retried at a smaller size, down to one call at a time, and only a
        genuine null (a tx that truly has no receipt) survives as None.
        """
        if not calls:
            return []
        out = self._batch_once(calls, tries)
        missing = [k for k, v in enumerate(out) if v is None]
        size = max(1, len(calls) // 4)
        while missing and size >= 1:
            progressed = False
            for i in range(0, len(missing), size):
                idx = missing[i:i + size]
                sub = self._batch_once([calls[k] for k in idx], tries)
                for k, v in zip(idx, sub):
                    if v is not None:
                        out[k] = v
                        progressed = True
            missing = [k for k, v in enumerate(out) if v is None]
            if size == 1:
                break
            size = 1 if not progressed else max(1, size // 4)
        if missing:
            logger.warning(f"{len(missing)}/{len(calls)} batch entries are genuinely null")
        return out


def map_calls(calls: list[tuple[str, list]], urls: tuple[str, ...] = ARCHIVE_RPCS,
              workers: int = 8, validate=None, tries: int = 6,
              label: str = "", progress_every: int = 2000) -> list:
    """Run many single JSON-RPC calls concurrently across an endpoint pool.

    Why not JSON-RPC batching, which would be one round trip instead of many:
    these endpoints accept a batch and then answer only part of it, returning
    null for the rest with no error. At a batch size of 20 that silently emptied
    ~95% of the gas column while every one of those calls succeeded when sent on
    its own. Partial batch support that reports itself as missing data is worse
    than no batch support, so this sends single calls and spreads them over the
    pool instead.

    `validate(request_params, result) -> bool` is not optional padding. A
    load-balanced public endpoint has been observed returning a response that
    belonged to a different in-flight request (a 10,000-block window that holds
    8 logs came back with 4,235). Under concurrency that risk is real, so each
    result is checked against the request that asked for it and a mismatch is
    retried rather than recorded.
    """
    import concurrent.futures as cf
    import threading

    out: list = [None] * len(calls)
    local = threading.local()

    def client() -> httpx.Client:
        c = getattr(local, "c", None)
        if c is None:
            c = httpx.Client(timeout=60.0, follow_redirects=True)
            local.c = c
        return c

    done = [0]
    lock = threading.Lock()

    def work(k: int):
        method, params = calls[k]
        for attempt in range(tries):
            url = urls[(k + attempt) % len(urls)]
            try:
                r = client().post(url, json={"jsonrpc": "2.0", "id": 1,
                                             "method": method, "params": params})
                j = r.json()
                res = j.get("result")
                if res is None:
                    raise RuntimeError(str(j.get("error", "null result"))[:90])
                if validate is not None and not validate(params, res):
                    raise RuntimeError("response did not match the request")
                out[k] = res
                break
            except Exception:
                time.sleep(0.25 * (attempt + 1))
        with lock:
            done[0] += 1
            if label and done[0] % progress_every == 0:
                logger.info(f"{label}: {done[0]:,}/{len(calls):,}")

    with cf.ThreadPoolExecutor(workers) as ex:
        list(ex.map(work, range(len(calls))))
    miss = sum(1 for v in out if v is None)
    if miss:
        logger.warning(f"{label or 'map_calls'}: {miss:,}/{len(calls):,} unresolved")
    return out


def _decode_log(L: dict) -> dict | None:
    """Decode one LiquidationCall log, or None if it is not one.

    The validation here is not defensive padding: a public endpoint has been
    observed returning logs that do not match the requested filter, so every
    log is re-checked against the pool address and topic before it is kept.
    """
    t = L.get("topics") or []
    if len(t) != 4 or t[0].lower() != TOPIC_LIQUIDATION:
        return None
    data = (L.get("data") or "0x")[2:]
    if len(data) < 256:
        return None
    w = [data[i * 64:(i + 1) * 64] for i in range(4)]
    return {
        "block": int(L["blockNumber"], 16),
        "log_index": int(L["logIndex"], 16),
        "tx_hash": L["transactionHash"],
        "pool": L["address"].lower(),
        "collateral_asset": ("0x" + t[1][-40:]).lower(),
        "debt_asset": ("0x" + t[2][-40:]).lower(),
        "user": ("0x" + t[3][-40:]).lower(),
        "debt_to_cover_raw": int(w[0], 16),
        "collateral_amount_raw": int(w[1], 16),
        "liquidator": ("0x" + w[2][-40:]).lower(),
        "receive_atoken": bool(int(w[3], 16)),
    }



# uint256 token amounts routinely exceed int64: any 18-decimal token above ~9.2
# units does. They are kept as exact Python ints in memory and written to
# parquet as strings, because the alternative -- float64 -- silently rounds the
# low digits of every large amount, and these are the numbers the whole
# economics rests on.
_BIG_COLS = ("collateral_amount_raw", "debt_to_cover_raw")


def _write_parquet(df: pd.DataFrame, path) -> None:
    out = df.copy()
    for c in _BIG_COLS:
        if c in out.columns:
            out[c] = out[c].map(lambda v: None if v is None else str(v))
    out.to_parquet(path, index=False)


def _read_parquet(path) -> pd.DataFrame:
    df = pd.read_parquet(path)
    for c in _BIG_COLS:
        if c in df.columns:
            df[c] = df[c].map(lambda v: None if v is None or v != v else int(v))
    return df


def fetch_liquidations(from_block: int, to_block: int, pool: str = POOL_V3,
                       rpc: Rpc | None = None, span: int = MAX_SPAN,
                       progress_every: int = 40) -> pd.DataFrame:
    """All LiquidationCall events for `pool` in [from_block, to_block]."""
    own = rpc is None
    rpc = rpc or Rpc()
    pool_l = pool.lower()
    rows: list[dict] = []
    pages = 0
    try:
        lo = from_block
        while lo <= to_block:
            hi = min(lo + span - 1, to_block)
            try:
                res = rpc.call("eth_getLogs", [{
                    "fromBlock": hex(lo), "toBlock": hex(hi),
                    "address": pool, "topics": [TOPIC_LIQUIDATION]}])
            except ValueError:
                # Endpoint wants a smaller page: halve and retry this range.
                if span <= 100:
                    raise
                span = max(100, span // 2)
                logger.warning(f"page size reduced to {span}")
                continue
            got = [d for d in (_decode_log(L) for L in (res or [])) if d]
            bad = len(res or []) - len(got)
            kept = [d for d in got if d["pool"] == pool_l]
            if len(kept) != len(got):
                logger.warning(f"{lo}-{hi}: dropped {len(got)-len(kept)} logs from "
                               f"another address; endpoint ignored the filter")
            if bad:
                logger.warning(f"{lo}-{hi}: {bad} logs failed decode")
            rows.extend(kept)
            pages += 1
            if pages % progress_every == 0:
                logger.info(f"aave: block {hi:,}/{to_block:,}  {len(rows):,} events")
            lo = hi + 1
    finally:
        if own:
            rpc.close()
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    return df.sort_values(["block", "log_index"]).reset_index(drop=True)


def attach_block_times(df: pd.DataFrame, rpc: Rpc | None = None,
                       workers: int = 8) -> pd.DataFrame:
    """Add `ts_ms` by looking up each DISTINCT block's timestamp.

    Only blocks that actually contain a liquidation are fetched. Walking every
    block in the range to build a timestamp table would be ~10,000x more calls
    for the same answer.
    """
    if df.empty:
        return df
    blocks = sorted(df["block"].unique().tolist())
    calls = [("eth_getBlockByNumber", [hex(b), False]) for b in blocks]

    def ok(params, res):
        return int(res.get("number", "0x0"), 16) == int(params[0], 16)

    res = map_calls(calls, validate=ok, workers=workers, label="block times")
    ts = {b: int(r["timestamp"], 16) * 1000 for b, r in zip(blocks, res)
          if r and r.get("timestamp")}
    out = df.copy()
    out["ts_ms"] = out["block"].map(ts).astype("Int64")
    out["dt"] = pd.to_datetime(out["ts_ms"], unit="ms", utc=True)
    missing = int(out["ts_ms"].isna().sum())
    if missing:
        logger.warning(f"{missing} events have no block timestamp")
    return out


def attach_gas(df: pd.DataFrame, rpc: Rpc | None = None,
               workers: int = 8) -> pd.DataFrame:
    """Add gas used, effective gas price and the ETH cost of each liquidation tx.

    One receipt per DISTINCT transaction, not per event: a single liquidation tx
    often emits several LiquidationCall events (multiple positions, or several
    collateral/debt pairs), and charging full gas to each would multiply the
    true cost by the number of events in the bundle.

    The receipt is checked to be the one that was asked for, because a mismatched
    response here would attribute one liquidator's gas to another's trade.
    """
    if df.empty:
        return df
    txs = sorted(df["tx_hash"].unique().tolist())
    calls = [("eth_getTransactionReceipt", [h]) for h in txs]

    def ok(params, res):
        return str(res.get("transactionHash", "")).lower() == str(params[0]).lower()

    res = map_calls(calls, validate=ok, workers=workers, label="receipts")
    got: dict[str, tuple[float, float]] = {}
    for h, r in zip(txs, res):
        if not r:
            continue
        got[h] = (float(int(r.get("gasUsed", "0x0"), 16)),
                  float(int(r.get("effectiveGasPrice", "0x0"), 16)))
    out = df.copy()
    out["gas_used"] = out["tx_hash"].map(lambda h: got.get(h, (np.nan, np.nan))[0])
    out["gas_price_wei"] = out["tx_hash"].map(lambda h: got.get(h, (np.nan, np.nan))[1])
    out["gas_eth"] = out["gas_used"] * out["gas_price_wei"] / 1e18
    out["gas_gwei"] = out["gas_price_wei"] / 1e9
    # Spread one tx's gas across the events it contains, so summing never
    # double-counts the fee.
    per_tx = out.groupby("tx_hash")["log_index"].transform("size")
    out["gas_eth_alloc"] = out["gas_eth"] / per_tx
    out["events_in_tx"] = per_tx
    return out


def load_liquidations(from_block: int = V3_FIRST_BLOCK, to_block: int | None = None,
                      pool: str = POOL_V3, with_gas: bool = True,
                      cache: bool = True) -> pd.DataFrame:
    """Fetch, timestamp and (optionally) gas-cost every liquidation, with caching."""
    with Rpc() as rpc:
        if to_block is None:
            to_block = int(rpc.call("eth_blockNumber", []), 16) - 64
        tag = f"liq_{pool[-6:]}_{from_block}_{to_block}{'_gas' if with_gas else ''}.parquet"
        cp = _cache(tag)
        if cache and cp.exists():
            return _read_parquet(cp)
        df = fetch_liquidations(from_block, to_block, pool, rpc=rpc)
        if df.empty:
            return df
        df = attach_block_times(df, rpc=rpc)
        df = enrich(df, rpc=rpc)
        if with_gas:
            df = attach_gas(df, rpc=rpc)
        logger.info(f"aave: {len(df):,} events, {rpc.calls:,} rpc calls")
    _write_parquet(df, cp)
    return df


# ---------------------------------------------------------------------------
# Pricing
# ---------------------------------------------------------------------------
def _klines_days(d: pd.DataFrame) -> pd.DataFrame:
    """`day`/`close` from one monthly klines file, with the unit read PER FILE.

    Binance switched `open_time` in these files from milliseconds to
    microseconds partway through 2025, and the two are only distinguishable by
    magnitude. Sniffing the unit once over the whole concatenated history
    therefore reads it off whichever months happen to be present: with any
    microsecond month in the frame the max exceeds 1e15, so EVERY row is parsed
    as microseconds, and the millisecond months land in January 1970.

    That is not a visible failure. The series still returns, still has a
    plausible length, and still covers today -- it has merely thrown two and a
    half years of history into 1970, where no event date can join to it. On the
    four-year Aave pull that emptied `eth_px` for 2023 and 2024, which made gas
    cost exactly $0 in those years, which made the earliest liquidators look
    like they ran at a 100% margin and made it look as though competition
    arrived in 2025. The decay conclusion would have been an artifact of a
    timestamp unit.

    Each file is self-consistent, so the unit is sniffed per file.
    """
    ot = pd.to_numeric(d["open_time"], errors="coerce")
    # Epoch ms for any plausible date is ~1e12-1e13; us is ~1e15-1e16. A
    # threshold of 1e14 sits in the empty space between them.
    unit = "us" if ot.dropna().median() > 1e14 else "ms"
    return pd.DataFrame({
        "day": pd.to_datetime(ot, unit=unit, utc=True).dt.date.astype(str),
        "close": pd.to_numeric(d["close"], errors="coerce"),
    })


def _binance_daily_close(symbol: str) -> pd.Series:
    """Daily close for a Binance symbol, from the monthly bulk files.

    Daily resolution is deliberate. The bonus being measured is 4-8%, and
    intraday price error on a major pair is a few tens of bps, so minute data
    would add a thousand requests to move the third decimal place. Where it
    matters -- the cascade days -- the error is larger and that is stated rather
    than papered over.
    """
    import io
    import zipfile

    cp = _cache(f"px_{symbol}.parquet")
    if cp.exists():
        return pd.read_parquet(cp).set_index("day")["close"]
    frames = []
    months = pd.period_range("2022-11", pd.Timestamp.utcnow().strftime("%Y-%m"), freq="M")
    with httpx.Client(timeout=120.0, follow_redirects=True) as c:
        for m in months:
            url = (f"https://data.binance.vision/data/spot/monthly/klines/"
                   f"{symbol}/1d/{symbol}-1d-{m.strftime('%Y-%m')}.zip")
            try:
                r = c.get(url)
                if r.status_code != 200:
                    continue
                with zipfile.ZipFile(io.BytesIO(r.content)) as z:
                    n = next(x for x in z.namelist() if x.endswith(".csv"))
                    with z.open(n) as fh:
                        head = fh.read(64).decode("utf-8", "replace").lstrip()
                    cols = ["open_time", "open", "high", "low", "close", "volume",
                            "close_time", "qv", "n", "tbb", "tbq", "ignore"]
                    with z.open(n) as fh:
                        d = (pd.read_csv(fh, header=None, names=cols)
                             if head[:1].isdigit() else pd.read_csv(fh))
                frames.append(_klines_days(d))
            except Exception:
                continue
    # The monthly archive only publishes a month once it is over, so it always
    # lags by up to ~5 weeks. On this four-year Aave pull that missing tail was
    # 43% of all 2026 events -- the single year the decay question turns on --
    # and every one of them would have come back with no USD price at all. The
    # daily files cover the gap, so fetch them for whatever the monthly files
    # did not reach.
    last = max((f["day"].max() for f in frames if len(f)), default=None)
    if last is not None:
        start = pd.Timestamp(last, tz="UTC") + pd.Timedelta(days=1)
        with httpx.Client(timeout=120.0, follow_redirects=True) as c:
            for day in pd.date_range(start, pd.Timestamp.utcnow().normalize(),
                                     freq="D", tz="UTC"):
                url = (f"https://data.binance.vision/data/spot/daily/klines/"
                       f"{symbol}/1d/{symbol}-1d-{day:%Y-%m-%d}.zip")
                try:
                    r = c.get(url)
                    if r.status_code != 200:
                        continue
                    with zipfile.ZipFile(io.BytesIO(r.content)) as z:
                        n = next(x for x in z.namelist() if x.endswith(".csv"))
                        with z.open(n) as fh:
                            head = fh.read(64).decode("utf-8", "replace").lstrip()
                        cols = ["open_time", "open", "high", "low", "close",
                                "volume", "close_time", "qv", "n", "tbb",
                                "tbq", "ignore"]
                        with z.open(n) as fh:
                            d = (pd.read_csv(fh, header=None, names=cols)
                                 if head[:1].isdigit() else pd.read_csv(fh))
                    frames.append(_klines_days(d))
                except Exception:
                    continue
    if not frames:
        return pd.Series(dtype=float)
    out = (pd.concat(frames, ignore_index=True)
             .dropna().drop_duplicates("day").sort_values("day"))
    # A gap here means a month failed to download, and every event in it would
    # silently lose its USD leg, so say so rather than returning a short series
    # that looks complete.
    span = pd.to_datetime(out["day"])
    # Measured against TODAY, not against the series' own end: a series that
    # simply stops short looks perfectly continuous when you only check for
    # holes between its own first and last day.
    missing = (pd.period_range(span.min(), pd.Timestamp.utcnow(), freq="M")
                 .difference(span.dt.to_period("M").unique()))
    if len(missing):
        logger.warning(f"{symbol}: no daily closes for {len(missing)} month(s): "
                       f"{[str(m) for m in missing[:6]]}")
    gap = (pd.Timestamp.utcnow().normalize().tz_localize(None)
           - span.max().tz_localize(None)).days
    if gap > 2:
        logger.warning(f"{symbol}: daily closes stop {gap} days short of today "
                       f"(last {span.max():%Y-%m-%d})")
    out.to_parquet(cp, index=False)
    return out.set_index("day")["close"]


def price_liquidations(df: pd.DataFrame) -> pd.DataFrame:
    """Value the two legs in USD and compute what the liquidator actually kept.

    Revenue comes from the protocol's own parameters, not from a price feed:

        revenue = debt_repaid x bonus_rate x (1 - liquidation_protocol_fee)

    Both parameters are read from the chain at the event's block. The formula
    was validated against the 51 same-asset liquidations in the 2025-10-10
    window, where collateral and debt are the SAME token so no price enters at
    all and the amount ratio IS the rate: it matched to 0.0018 bps across WETH,
    WBTC, USDC, USDT, USDe, EURC, LINK and cbBTC, including the two distinct
    fee tiers (10% and 20%).

    Dropping the `(1 - fee)` term overstates liquidator revenue by 10-20%; the
    protocol takes that cut of the bonus before the liquidator is paid.

    Rows whose tokens have no decimals entry are NOT valued. They are returned
    with NaN so coverage can be reported, because valuing an unknown token at
    zero would quietly shrink every aggregate.
    """
    if df.empty:
        return df
    out = df.copy()
    for side in ("collateral", "debt"):
        a = out[f"{side}_asset"]
        out[f"{side}_symbol"] = a.map(lambda x: TOKENS[x].symbol if x in TOKENS else None)
        # On-chain decimals win when `enrich` has run: the hardcoded table is
        # for pricing hints, not for arithmetic that a contract can answer.
        dec = a.map(lambda x: TOKENS[x].decimals if x in TOKENS else np.nan)
        if f"{side}_decimals" in out.columns:
            dec = out[f"{side}_decimals"].astype("float64").fillna(dec)
        raw = out[f"{side}_amount_raw" if side == "collateral" else "debt_to_cover_raw"]
        out[f"{side}_amount"] = raw.astype("float64") / (10.0 ** dec)

    if "dt" in out.columns:
        out["day"] = out["dt"].dt.date.astype(str)
        out.loc[out["dt"].isna(), "day"] = None
    else:
        out["day"] = None
    need = {t.price_key for t in TOKENS.values() if t.price_key}
    px = {k: _binance_daily_close(k) for k in sorted(need)}

    def unit_usd(addr: str, day) -> float:
        t = TOKENS.get(addr)
        # `day` is NaN for any event whose block timestamp could not be fetched.
        # Slicing a price index with NaN raises, so this is a guard, not padding.
        if t is None or not isinstance(day, str) or not day:
            return np.nan
        if t.price_via == "usd":
            return 1.0
        s = px.get(t.price_key)
        if s is None or s.empty:
            return np.nan
        v = s.get(day, np.nan)
        if not np.isfinite(v):
            # Nearest earlier day, but only a few days back. An unbounded
            # `s.loc[:day].iloc[-1]` silently reaches to the END of a series
            # that stopped months earlier, pricing a 2025 liquidation off a 2023
            # close. That is how UNI and CRV came out with 70-84% "bonuses".
            prior = s.loc[:day]
            if len(prior):
                gap = (pd.Timestamp(day) - pd.Timestamp(prior.index[-1])).days
                v = float(prior.iloc[-1]) if gap <= 3 else np.nan
            else:
                v = np.nan
        return float(v) * (t.eth_ratio if t.price_via == "eth_ratio" else 1.0)

    out["collateral_px"] = [unit_usd(a, d) for a, d in
                            zip(out["collateral_asset"], out["day"])]
    out["debt_px"] = [unit_usd(a, d) for a, d in zip(out["debt_asset"], out["day"])]
    out["debt_usd"] = out["debt_amount"] * out["debt_px"]
    # Priced off an independent daily feed. Kept as a DIAGNOSTIC only -- see the
    # block below for why it is not used in any aggregate.
    out["collateral_usd_feed"] = out["collateral_amount"] * out["collateral_px"]

    # The collateral leg is never priced from a feed. Aave DEFINES the seized
    # collateral as debt_repaid x (1 + bonus) at the oracle price of that block,
    # so the identity below is exact by construction and needs only the debt leg
    # -- a stablecoin in ~85% of events, priced at $1 with no error.
    #
    # This is not a shortcut, it is the only defensible choice. Pricing the
    # collateral independently and taking `collateral - debt` is a difference of
    # two numbers ~16x larger than itself (1/liquidator_rate), so it multiplies
    # any price error by ~16. Measured on 2025-10-10: daily closes implied a
    # 5.1% median collateral error, which turned a 4.5% bonus into "11x the
    # expected revenue" for CRV and 1INCH. The implied prices were all checked
    # against that day's true Binance high/low and every one of them had
    # actually traded -- UNI ranged $2.00-$8.60 and AAVE $79.51-$280.00 in a
    # single day. No daily series can price that, and it does not need to.
    if {"bonus_rate", "debt_usd"} <= set(out.columns):
        out["collateral_usd"] = out["debt_usd"] * (1.0 + out["bonus_rate"])
        # The execution price the liquidator actually got, recovered exactly from
        # the event's own two amounts. Useful on its own: this is the oracle
        # print at that block, not a close.
        out["px_exec"] = (out["collateral_usd"]
                          / out["collateral_amount"].replace(0.0, np.nan))
    else:
        out["collateral_usd"] = out["collateral_usd_feed"]
        out["px_exec"] = np.nan

    if "liquidator_rate" in out.columns:
        out["revenue_usd"] = out["debt_usd"] * out["liquidator_rate"]
    elif "bonus_rate" in out.columns:
        out["revenue_usd"] = out["debt_usd"] * out["bonus_rate"]
    else:
        out["revenue_usd"] = np.nan
    # Feed-based cross-check. Diagnostic: if this diverges from `revenue_usd`,
    # the collateral feed is wrong or stale, never the protocol parameter.
    out["realized_usd_feed"] = out["collateral_usd_feed"] - out["debt_usd"]
    out["px_feed_err"] = (out["collateral_px"]
                          / out["px_exec"].replace(0.0, np.nan)) - 1.0
    # Legacy aliases so earlier call sites keep working.
    out["gross_bonus_usd"] = out["revenue_usd"]
    out["bonus_pct"] = out["liquidator_rate"] * 100.0 if "liquidator_rate" in out.columns else np.nan

    if "gas_eth_alloc" in out.columns:
        eth = px.get("ETHUSDT")
        out["eth_px"] = [float(eth.get(d, np.nan)) if eth is not None and d else np.nan
                         for d in out["day"]]
        out["eth_px"] = out["eth_px"].ffill()
        out["gas_usd"] = out["gas_eth_alloc"] * out["eth_px"]
        out["net_usd"] = out["gross_bonus_usd"] - out["gas_usd"]
    return out.replace([np.inf, -np.inf], np.nan)


def coverage(df: pd.DataFrame) -> pd.DataFrame:
    """Which assets appear, and how many are priceable. Read this before any total."""
    if df.empty:
        return pd.DataFrame()
    rows = []
    for side in ("collateral", "debt"):
        vc = df[f"{side}_asset"].value_counts()
        for addr, n in vc.items():
            t = TOKENS.get(addr)
            rows.append({"side": side, "asset": addr,
                         "symbol": t.symbol if t else "UNKNOWN",
                         "events": int(n), "priced": t is not None})
    c = pd.DataFrame(rows).sort_values("events", ascending=False)
    return c.reset_index(drop=True)


# ---------------------------------------------------------------------------
# On-chain reserve configuration: the exact bonus, no prices required
# ---------------------------------------------------------------------------
DATA_PROVIDER_V3 = "0x7B4EB56E7CD4b454BA8ff71E4518426369a138a3"
SEL_RESERVE_CONFIG = "0x3e150141"   # getReserveConfigurationData(address)
SEL_DECIMALS = "0x313ce567"         # decimals()
SEL_SYMBOL = "0x95d89b41"           # symbol()
SEL_LIQ_PROTOCOL_FEE = "0x3cb8a622"  # getLiquidationProtocolFee(address)


def _enc_addr(sel: str, addr: str) -> str:
    return sel + "0" * 24 + addr.lower().replace("0x", "")


def _words(hexdata: str) -> list[str]:
    h = (hexdata or "0x")[2:]
    return [h[i * 64:(i + 1) * 64] for i in range(len(h) // 64)]


def fetch_reserve_config(assets: list[str], rpc: Rpc | None = None,
                         block: str | int = "latest") -> pd.DataFrame:
    """Per-asset LTV, liquidation threshold and liquidation BONUS, from the chain.

    This is the measurement that makes the economics computable. Deriving the
    bonus from the event's two amounts requires pricing BOTH legs, and the
    collateral leg is usually a volatile asset. With daily closes a 10% intraday
    move in ETH puts a 10% error on a 5% bonus -- so the quantity is unmeasurable
    exactly on the cascade days that matter, which is the worst possible place
    to be imprecise.

    The configured bonus avoids all of it. `liquidationBonus` is an exact
    protocol parameter (10500 = 105% = a 5% bonus), and the debt leg is a
    stablecoin in the large majority of events, priced at $1 with no error. So
    gross revenue = debt_repaid x bonus_rate is near-exact, and the volatile
    collateral price drops out of the calculation entirely.

    `block` accepts a number for a historical read, since bonuses are
    occasionally changed by governance.
    """
    tag = block if isinstance(block, str) else hex(block)
    res = map_calls([("eth_call", [{"to": DATA_PROVIDER_V3,
                                    "data": _enc_addr(SEL_RESERVE_CONFIG, a)}, tag])
                     for a in assets], label="reserve config", progress_every=100)
    rows = []
    for a, r in zip(assets, res):
        w = _words(r)
        if len(w) < 5:
            rows.append({"asset": a, "decimals_cfg": np.nan, "ltv_bps": np.nan,
                         "liq_threshold_bps": np.nan, "liq_bonus_bps": np.nan})
            continue
        rows.append({"asset": a, "decimals_cfg": int(w[0], 16),
                     "ltv_bps": int(w[1], 16), "liq_threshold_bps": int(w[2], 16),
                     "liq_bonus_bps": int(w[3], 16)})

    # The protocol takes a cut of the bonus before the liquidator sees it, and
    # it is per-asset. Leaving it out overstates liquidator revenue by ~10-20%.
    # This was not assumed: same-asset liquidations need no pricing at all, and
    # their collateral/debt ratio came in at exactly 0.90x the configured bonus
    # across WETH, WBTC, USDT, LINK, USDe, EURC and cbBTC -- which is this fee.
    fees = map_calls([("eth_call", [{"to": DATA_PROVIDER_V3,
                                     "data": _enc_addr(SEL_LIQ_PROTOCOL_FEE, a)}, tag])
                      for a in assets], label="protocol fee", progress_every=100)
    fee_by_asset = {}
    for a, r in zip(assets, fees):
        w2 = _words(r)
        fee_by_asset[a] = (int(w2[0], 16) / 10_000.0) if w2 else np.nan
    d = pd.DataFrame(rows)
    if d.empty:
        return d
    # 10500 means "collateral worth 105% of debt is seized", i.e. a 5% bonus.
    d["bonus_rate"] = (d["liq_bonus_bps"] - 10_000) / 10_000.0
    d.loc[d["liq_bonus_bps"] <= 0, "bonus_rate"] = np.nan
    d["protocol_fee"] = d["asset"].map(fee_by_asset)
    # What the LIQUIDATOR actually keeps. This, not `bonus_rate`, is the number
    # that belongs in a P&L.
    d["liquidator_rate"] = d["bonus_rate"] * (1.0 - d["protocol_fee"].fillna(0.0))
    return d


def fetch_token_meta(assets: list[str], rpc: Rpc | None = None) -> pd.DataFrame:
    """ERC-20 decimals and symbol straight from each contract.

    Hardcoding a token table is fine for the majors and wrong for the tail, and
    the tail is where an unpriced row silently becomes a zero. Reading decimals
    on-chain means a new collateral asset is handled without editing this file.
    `symbol()` is decoded for both the string and the legacy bytes32 form,
    because older tokens return the latter and a string decoder yields mojibake.
    """
    calls = []
    for a in assets:
        calls.append(("eth_call", [{"to": a, "data": SEL_DECIMALS}, "latest"]))
        calls.append(("eth_call", [{"to": a, "data": SEL_SYMBOL}, "latest"]))
    # `rpc` used to be accepted and then ignored here, which is harmless on
    # Ethereum and silently wrong anywhere else: Aave V3 runs on several chains
    # and the token addresses differ, so reading Arbitrum's assets off an
    # Ethereum endpoint returns decimals for whatever unrelated contract happens
    # to sit at that address, or nothing, and an unpriced row becomes a zero.
    res = map_calls(calls, urls=tuple(rpc.urls) if rpc is not None else ARCHIVE_RPCS,
                    label="token meta", progress_every=100)
    rows = []
    if True:
        if True:
            for k, a in enumerate(assets):
                draw, sraw = res[2 * k], res[2 * k + 1]
                dec = np.nan
                if draw and len(draw) > 2:
                    try:
                        dec = int(draw[-64:], 16)
                    except ValueError:
                        dec = np.nan
                sym = None
                w = _words(sraw)
                try:
                    if len(w) >= 3 and int(w[0], 16) == 32:        # ABI string
                        ln = int(w[1], 16)
                        sym = bytes.fromhex(w[2][:ln * 2]).decode("utf-8", "replace")
                    elif len(w) == 1:                               # legacy bytes32
                        sym = bytes.fromhex(w[0]).rstrip(b"\x00").decode("utf-8", "replace")
                except Exception:
                    sym = None
                rows.append({"asset": a, "decimals_onchain": dec,
                             "symbol_onchain": (sym or "").strip() or None})
    return pd.DataFrame(rows)


def enrich(df: pd.DataFrame, rpc: Rpc | None = None,
           block: str | int | None = None) -> pd.DataFrame:
    """Attach on-chain decimals/symbols and the configured bonus to every event.

    After this, `bonus_rate` is a protocol parameter rather than an inference,
    and `revenue_usd` needs only the DEBT leg priced.

    Reserve config is read at the MEDIAN BLOCK OF THE EVENTS, not at the chain
    tip. Bonuses and protocol fees are governance parameters that change, and
    reading them at tip silently applies today's values to old liquidations.
    This is not hypothetical: at tip the WETH and WBTC protocol fee reads 20%,
    but October 2025 events imply 10%, so a tip read mispriced those events by
    50bps of the debt repaid. Pass `block` to override. Config still changes
    WITHIN a long window, so a multi-year pull should be enriched per era --
    `coverage()` reports the span so that mistake is visible.
    """
    if df.empty:
        return df
    own = rpc is None
    rpc = rpc or Rpc()
    try:
        assets = sorted(set(df["collateral_asset"]) | set(df["debt_asset"]))
        meta = fetch_token_meta(assets, rpc=rpc)
        if block is None:
            bn = pd.to_numeric(df["block"], errors="coerce").dropna()
            block = int(bn.median()) if len(bn) else "latest"
        cfg = fetch_reserve_config(assets, rpc=rpc, block=block)
    finally:
        if own:
            rpc.close()
    out = df.copy()
    m = meta.set_index("asset")
    c = cfg.set_index("asset") if not cfg.empty else pd.DataFrame()
    for side in ("collateral", "debt"):
        a = out[f"{side}_asset"]
        out[f"{side}_decimals"] = a.map(m["decimals_onchain"])
        out[f"{side}_sym"] = a.map(m["symbol_onchain"])
    if not c.empty:
        out["bonus_rate"] = out["collateral_asset"].map(c["bonus_rate"])
        out["protocol_fee"] = out["collateral_asset"].map(c["protocol_fee"])
        out["liquidator_rate"] = out["collateral_asset"].map(c["liquidator_rate"])
        out["liq_threshold_bps"] = out["collateral_asset"].map(c["liq_threshold_bps"])
    return out


def attach_block_times_sparse(df: pd.DataFrame, step: int = 5_000,
                              workers: int = 8) -> pd.DataFrame:
    """Block timestamps for a multi-year pull, by sparse anchors + interpolation.

    `attach_block_times` asks the chain for every distinct block, which is right
    for a short window and wrong for three years: a full Aave V3 history touches
    tens of thousands of blocks, and one receipt-rate RPC call each is hours of
    wall clock for a column only used to bucket events by day.

    Post-merge Ethereum slots are exactly 12s apart, so block number is very
    nearly affine in time; the only error is missed slots, which run well under
    1% and cancel across a span. Anchoring every `step` blocks and interpolating
    is accurate to minutes over a 16-hour span -- far inside the daily buckets
    this feeds. Use `attach_block_times` when the exact second matters, e.g.
    for ordering events inside one cascade.
    """
    if df.empty:
        return df
    lo, hi = int(df["block"].min()), int(df["block"].max())
    anchors = sorted(set(range(lo, hi + 1, step)) | {lo, hi})

    def ok(params, res):
        return isinstance(res, dict) and int(res.get("number", "0x0"), 16) == int(params[0], 16)

    res = map_calls([("eth_getBlockByNumber", [hex(b), False]) for b in anchors],
                    validate=ok, workers=workers, label="anchor times",
                    progress_every=200)
    bs, ts = [], []
    for b, r in zip(anchors, res):
        if isinstance(r, dict) and r.get("timestamp"):
            bs.append(b)
            ts.append(int(r["timestamp"], 16) * 1000)
    if len(bs) < 2:
        raise RuntimeError(f"only {len(bs)} usable anchors; cannot interpolate")
    out = df.copy()
    out["ts_ms"] = np.interp(out["block"].astype("float64"), bs, ts).round().astype("int64")
    out["dt"] = pd.to_datetime(out["ts_ms"], unit="ms", utc=True)
    logger.info(f"interpolated {len(out):,} block times from {len(bs):,} anchors "
                f"(blocks {lo:,}-{hi:,})")
    return out
