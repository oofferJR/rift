"""Is the Aave queue shorter on another chain? Six chains, prize vs queue.

Rewritten after the first attempt threw away three successful log pulls. The
fetch for ethereum, arbitrum and optimism had already run for 1-4 minutes each
when the PRICING step raised on a wrong column name, and because pricing sat
inside the same function the events went with it. Expensive IO is now saved the
moment it lands, exactly as the four-year pull checkpoints its chunks, and
pricing reads from disk afterwards.

Three other things the first attempt got wrong or did not know:

  * `fetch_token_meta` accepted an `rpc` and ignored it, calling `map_calls`
    against the default Ethereum pool. On any other chain that reads whatever
    contract happens to occupy the same address, so decimals came back empty and
    every debt would have priced to NaN -- or worse, to a plausible wrong
    number. Fixed in data/aave.py; this script depends on that fix.
  * Polygon's public node serves only ~30 days of logs, the others 180. Rather
    than quietly truncating everything to 30, each chain keeps its own window and
    is annualised by its OWN window length, with the window printed.
  * Six chains at once rate-limited base and avalanche into failures that looked
    like missing history. Three at a time.

Gas is still not charged, and on an L2 that is the whole cost: most of what a
liquidator pays is the L1 data fee, a separate `l1Fee` receipt field that
gasUsed x effectiveGasPrice does not include. Charging L2 gas the mainnet way
would make every L2 look nearly free to compete on. So this is the revenue side
only, which is what the queue question needs.
"""
import warnings; warnings.filterwarnings("ignore")
import sys, os, time, concurrent.futures as cf
import pandas as pd, numpy as np, data.aave as A
from loguru import logger
from rich.console import Console
from rich.table import Table
logger.remove(); logger.add(sys.stderr, level="ERROR")

S = "/private/tmp/claude-501/s/166282999828/scratchpad"
L2 = "0x794a61358D6845594F94dc1DB02A252b5b4814aD"
CHAINS = {
    "ethereum":  dict(url="https://rpc.mevblocker.io", pool=A.POOL_V3, span=10_000, days=180),
    "arbitrum":  dict(url="https://arb1.arbitrum.io/rpc", pool=L2, span=50_000, days=180),
    "optimism":  dict(url="https://mainnet.optimism.io", pool=L2, span=10_000, days=180),
    "base":      dict(url="https://base-rpc.publicnode.com",
                      pool="0xA238Dd80C259a72e81d7e4664a9801593F98d1c5", span=10_000, days=30),
    "avalanche": dict(url="https://avalanche-c-chain-rpc.publicnode.com", pool=L2, span=10_000, days=30),
    "polygon":   dict(url="https://polygon-bor-rpc.publicnode.com", pool=L2, span=10_000, days=30),
}
PX_SYM = {"WETH": "ETHUSDT", "ETH": "ETHUSDT", "WBTC": "BTCUSDT", "BTC.b": "BTCUSDT",
          "WBTC.e": "BTCUSDT", "cbBTC": "BTCUSDT", "LBTC": "BTCUSDT", "tBTC": "BTCUSDT",
          "LINK": "LINKUSDT", "AAVE": "AAVEUSDT", "WAVAX": "AVAXUSDT", "AVAX": "AVAXUSDT",
          "sAVAX": "AVAXUSDT", "WMATIC": "MATICUSDT", "MATIC": "MATICUSDT",
          "POL": "MATICUSDT", "WPOL": "MATICUSDT", "ARB": "ARBUSDT", "OP": "OPUSDT",
          "wstETH": "ETHUSDT", "rETH": "ETHUSDT", "weETH": "ETHUSDT", "cbETH": "ETHUSDT",
          "ezETH": "ETHUSDT", "osETH": "ETHUSDT", "rsETH": "ETHUSDT", "ETHx": "ETHUSDT",
          "SOL": "SOLUSDT", "CRV": "CRVUSDT", "SNX": "SNXUSDT", "BAL": None,
          "UNI": "UNIUSDT", "LDO": "LDOUSDT", "RPL": "RPLUSDT", "GHST": None,
          "STG": None, "SUSHI": "SUSHIUSDT", "DPI": None, "EURS": None, "miMATIC": None}
STABLE = {"USDC", "USDT", "DAI", "GHO", "USDe", "EURC", "sUSDe", "USDC.e", "USDT.e",
          "DAI.e", "FRAX", "LUSD", "MAI", "jEUR", "agEUR", "USDS", "crvUSD", "PYUSD",
          "RLUSD", "USD₮0", "USDbC", "USDT0", "sDAI", "stataUSDC", "USDGLO"}


def fetch_raw(name: str) -> dict:
    cfg, f = CHAINS[name], f"{S}/raw_{name}.parquet"
    if os.path.exists(f):
        return dict(chain=name, cached=True, events=len(A._read_parquet(f)))
    rpc = A.Rpc((cfg["url"],))
    t0 = time.time()
    try:
        tip = int(rpc.call("eth_blockNumber", []), 16)
        probe = max(1, tip - 200_000)
        t_now = int(rpc.call("eth_getBlockByNumber", [hex(tip - 1), False])["timestamp"], 16)
        t_old = int(rpc.call("eth_getBlockByNumber", [hex(probe), False])["timestamp"], 16)
        spb = (t_now - t_old) / max(1, tip - 1 - probe)
        lo = max(0, tip - int(cfg["days"] * 86400 / max(spb, 0.01)))
        df = A.fetch_liquidations(lo, tip, pool=cfg["pool"], rpc=rpc,
                                  span=cfg["span"], progress_every=10**9)
        # Save FIRST. Pricing can fail; a four-minute pull should not have to
        # be repeated because of it.
        A._write_parquet(df if len(df) else pd.DataFrame(columns=["block"]), f)
        return dict(chain=name, events=len(df), spb=spb, tip=tip, lo=lo,
                    secs=time.time() - t0, calls=rpc.calls, err="")
    except Exception as e:
        return dict(chain=name, events=-1, secs=time.time() - t0,
                    err=f"{type(e).__name__}: {str(e)[:80]}")
    finally:
        rpc.close()


print("fetching raw logs (3 chains at a time)...", flush=True)
meta = {}
with cf.ThreadPoolExecutor(3) as ex:
    for r in ex.map(fetch_raw, CHAINS):
        meta[r["chain"]] = r
        print(f"  {r['chain']:10} events {r.get('events'):>7,}  "
              f"{r.get('secs',0)/60:>4.1f}m  {r.get('err','')}", flush=True)

rows = []
for name, cfg in CHAINS.items():
    f = f"{S}/raw_{name}.parquet"
    if not os.path.exists(f):
        continue
    df = A._read_parquet(f)
    if not len(df) or "liquidator" not in df.columns:
        rows.append(dict(chain=name, days=cfg["days"], events=0)); continue
    rpc = A.Rpc((cfg["url"],))
    try:
        tm = A.fetch_token_meta(sorted(set(df.debt_asset.unique())), rpc=rpc)
    finally:
        rpc.close()
    df = df.merge(tm, left_on="debt_asset", right_on="asset", how="left")
    df["debt_amount"] = (pd.to_numeric(df.debt_to_cover_raw, errors="coerce")
                         / 10.0 ** df.decimals_onchain)
    px = {}
    for s in df.symbol_onchain.dropna().unique():
        if s in STABLE:
            px[s] = 1.0
        elif PX_SYM.get(s):
            ser = A._binance_daily_close(PX_SYM[s])
            px[s] = float(ser.iloc[-1]) if len(ser) else np.nan
        else:
            px[s] = np.nan
    df["debt_usd"] = df.debt_amount * df.symbol_onchain.map(px)
    df["revenue_usd"] = df.debt_usd * 0.045
    # A._write_parquet, not df.to_parquet: debt_to_cover_raw is a uint256 and
    # overflows C long. tests/test_liquidation.py has a guard named
    # test_uint256_amounts_survive_a_parquet_round_trip for exactly this.
    A._write_parquet(df, f"{S}/chain_{name}.parquet")
    g = df.groupby("liquidator").revenue_usd.sum().sort_values(ascending=False)
    sh = g / g.sum() * 100 if g.sum() else g * np.nan
    rows.append(dict(chain=name, days=cfg["days"], events=len(df),
                     liquidators=df.liquidator.nunique(),
                     unpriced=int(df.debt_usd.isna().sum()),
                     debt_usd=float(df.debt_usd.sum()),
                     rev_usd=float(df.revenue_usd.sum()),
                     hhi=float((sh ** 2).sum()),
                     top1=float(sh.iloc[0]) if len(sh) else np.nan,
                     med_ev=float(df.revenue_usd.median())))

R = pd.DataFrame(rows); R.to_csv(f"{S}/chains.csv", index=False)
c = Console(width=185, file=open(f"{S}/chains.txt", "w"))
c.print("\n[bold]Aave V3 across six chains: prize divided by queue[/bold]")
c.print("[dim]Revenue = debt x 0.045 (5% bonus less the 10% protocol fee). Gas NOT "
        "charged: on an L2 most of the real cost is the L1 data fee, a separate "
        "`l1Fee` receipt field, so charging L2 gas the mainnet way would make every "
        "L2 look free to compete on. Polygon's public node serves 30 days, the rest "
        "180, so each is annualised by its own window.[/dim]\n")
t = Table(title="", title_style="")
for col in ("chain", "days", "events", "liquidators", "revenue $",
            "rev/liquidator $", "ANNUALISED rev/liq $", "events/liq", "HHI",
            "top1 %", "median event $", "unpriced"):
    t.add_column(col, justify="right" if col != "chain" else "left")
for _, r in R[R.events > 0].sort_values("rev_usd", ascending=False).iterrows():
    per = r.rev_usd / r.liquidators
    t.add_row(r.chain, f"{int(r.days)}", f"{int(r.events):,}",
              f"{int(r.liquidators):,}", f"{r.rev_usd:,.0f}", f"{per:,.0f}",
              f"[bold]{per*365/r.days:,.0f}[/bold]",
              f"{r.events/r.liquidators:.1f}", f"{r.hhi:,.0f}", f"{r.top1:.1f}",
              f"{r.med_ev:,.0f}", f"{int(r.unpriced):,}")
c.print(t)
for _, r in R[R.events <= 0].iterrows():
    c.print(f"[yellow]{r.chain}: no events in window[/yellow]")
c.file.close()
print(open(f"{S}/chains.txt").read())
print("CHAINS DONE", flush=True)
