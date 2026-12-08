"""Is the Aave queue shorter somewhere else? Six chains, one comparable window.

The Ethereum result said you cannot fix crowding by bidding harder: among
liquidators with 50+ wins, aggression correlates -0.281 with margin. So the only
lever left is going where fewer people are looking. That is a measurable claim
and this measures it.

The metric that decides it is NOT the number of competitors. A chain with three
liquidators and no opportunity is worse than one with five hundred and a lot.
What matters is the prize divided by the queue: **revenue per liquidator**.

Deliberately NOT priced here: gas. On an L2 the fee a liquidator pays is mostly
the L1 data fee, which does not appear in gasUsed x effectiveGasPrice at all --
it is a separate `l1Fee` field on the receipt. Charging L2 gas the Ethereum way
would make every L2 look nearly free to compete on, which is exactly the kind of
flattering artifact CONTRACT 30 was written about. So this pass reports the
revenue side only and says so, and gas comes after a chain is worth the receipts.

Window: the same number of DAYS on every chain, not the same number of blocks.
Block times differ by ~50x across these chains, so a fixed block count would
compare three hours of Arbitrum against three weeks of Ethereum. Block time is
measured from the chain, not assumed.
"""
import warnings; warnings.filterwarnings("ignore")
import sys, json, time, concurrent.futures as cf
import pandas as pd, numpy as np, data.aave as A
from loguru import logger
from rich.console import Console
from rich.table import Table
logger.remove(); logger.add(sys.stderr, level="ERROR")

S = "/private/tmp/claude-501/s/166282999828/scratchpad"
DAYS = 180
L2 = "0x794a61358D6845594F94dc1DB02A252b5b4814aD"
CHAINS = {
    "ethereum":  dict(rpcs=("https://rpc.mevblocker.io",), pool=A.POOL_V3, span=10_000),
    "arbitrum":  dict(rpcs=("https://arb1.arbitrum.io/rpc",), pool=L2, span=50_000),
    "optimism":  dict(rpcs=("https://mainnet.optimism.io",), pool=L2, span=10_000),
    "polygon":   dict(rpcs=("https://polygon-bor-rpc.publicnode.com",), pool=L2, span=10_000),
    "base":      dict(rpcs=("https://base-rpc.publicnode.com",),
                      pool="0xA238Dd80C259a72e81d7e4664a9801593F98d1c5", span=10_000),
    "avalanche": dict(rpcs=("https://avalanche-c-chain-rpc.publicnode.com",), pool=L2, span=10_000),
}
# Stablecoins price at $1; everything else needs a Binance symbol.
PX_SYM = {"WETH": "ETHUSDT", "ETH": "ETHUSDT", "WBTC": "BTCUSDT",
          "BTC.b": "BTCUSDT", "WBTC.e": "BTCUSDT", "cbBTC": "BTCUSDT",
          "LINK": "LINKUSDT", "AAVE": "AAVEUSDT", "WAVAX": "AVAXUSDT",
          "AVAX": "AVAXUSDT", "WMATIC": "MATICUSDT", "MATIC": "MATICUSDT",
          "POL": "MATICUSDT", "WPOL": "MATICUSDT", "ARB": "ARBUSDT",
          "OP": "OPUSDT", "wstETH": "ETHUSDT", "rETH": "ETHUSDT",
          "weETH": "ETHUSDT", "cbETH": "ETHUSDT", "ezETH": "ETHUSDT",
          "WS": None, "SOL": "SOLUSDT", "sAVAX": "AVAXUSDT"}
STABLE = {"USDC", "USDT", "DAI", "GHO", "USDe", "EURC", "sUSDe", "USDC.e",
          "USDT.e", "DAI.e", "FRAX", "LUSD", "MAI", "jEUR", "agEUR", "USDS",
          "crvUSD", "PYUSD", "RLUSD", "USD₮0", "USDbC"}


def one_chain(name: str) -> dict:
    cfg = CHAINS[name]
    rpc = A.Rpc(cfg["rpcs"])
    t0 = time.time()
    try:
        tip = int(rpc.call("eth_blockNumber", []), 16)
        # Measure block time over a real interval rather than assuming it.
        probe = max(1, tip - 200_000)
        b_now = int(rpc.call("eth_getBlockByNumber", [hex(tip - 1), False])["timestamp"], 16)
        b_old = int(rpc.call("eth_getBlockByNumber", [hex(probe), False])["timestamp"], 16)
        sec_per_block = (b_now - b_old) / max(1, (tip - 1 - probe))
        nblocks = int(DAYS * 86400 / max(sec_per_block, 0.01))
        lo = max(0, tip - nblocks)
        df = A.fetch_liquidations(lo, tip, pool=cfg["pool"], rpc=rpc,
                                 span=cfg["span"], progress_every=10**9)
        out = dict(chain=name, tip=tip, sec_per_block=sec_per_block,
                   blocks=nblocks, events=len(df), secs=time.time() - t0,
                   rpc_calls=rpc.calls, err="")
        if len(df):
            # Token metadata is a handful of ERC20 calls, so pricing the debt
            # leg is cheap even though full `enrich` per chain is not.
            assets = sorted(set(df.debt_asset.unique()))
            meta = A.fetch_token_meta(assets, rpc=rpc)
            df = df.merge(meta, left_on="debt_asset", right_on="asset", how="left")
            df["debt_amount"] = (pd.to_numeric(df.debt_to_cover_raw, errors="coerce")
                                 / 10.0 ** df.decimals)
            px = {}
            for s in df.symbol.dropna().unique():
                if s in STABLE:
                    px[s] = 1.0
                else:
                    bs = PX_SYM.get(s)
                    if bs:
                        ser = A._binance_daily_close(bs)
                        px[s] = float(ser.iloc[-1]) if len(ser) else np.nan
                    else:
                        px[s] = np.nan
            df["debt_usd"] = df.debt_amount * df.symbol.map(px)
            df["revenue_usd"] = df.debt_usd * 0.045    # 5% bonus less 10% fee
            df.to_parquet(f"{S}/chain_{name}.parquet", index=False)
            g = df.groupby("liquidator").revenue_usd.sum().sort_values(ascending=False)
            share = g / g.sum() * 100 if g.sum() else g * np.nan
            out.update(liquidators=df.liquidator.nunique(),
                       debt_usd=float(df.debt_usd.sum()),
                       rev_usd=float(df.revenue_usd.sum()),
                       priced=int(df.debt_usd.notna().sum()),
                       hhi=float((share ** 2).sum()),
                       top1=float(share.iloc[0]) if len(share) else np.nan,
                       top3=float(share.head(3).sum()),
                       med_ev=float(df.revenue_usd.median()))
        rpc.close()
        return out
    except Exception as e:
        rpc.close()
        return dict(chain=name, events=-1, err=f"{type(e).__name__}: {str(e)[:70]}",
                    secs=time.time() - t0)


print(f"pulling {DAYS} days on {len(CHAINS)} chains...", flush=True)
with cf.ThreadPoolExecutor(6) as ex:
    rows = list(ex.map(one_chain, CHAINS))
for r in rows:
    print(f"  {r['chain']:10} events {r.get('events'):>7,}  "
          f"{r.get('secs',0)/60:.1f}m  calls {r.get('rpc_calls',0):,}  {r['err']}",
          flush=True)

R = pd.DataFrame(rows)
R.to_csv(f"{S}/chains.csv", index=False)
c = Console(width=180, file=open(f"{S}/chains.txt", "w"))
c.print(f"\n[bold]Aave V3, same {DAYS} days on every chain[/bold]  "
        f"(block time measured, not assumed)")
c.print("[dim]Revenue = debt x 0.045 (5% bonus less the 10% protocol fee). Gas "
        "is NOT charged: on an L2 most of the real fee is the L1 data fee, a "
        "separate `l1Fee` receipt field, and charging L2 gas the mainnet way "
        "would make every L2 look almost free to compete on.[/dim]\n")

t = Table(title="prize divided by queue", title_style="")
for col in ("chain", "block s", "events", "liquidators", "debt $", "revenue $",
            "rev per liquidator $", "ann. rev/liq $", "HHI", "top1 %",
            "median event $"):
    t.add_column(col, justify="right" if col != "chain" else "left")
ok = R[R.events > 0].sort_values("rev_usd", ascending=False)
for _, r in ok.iterrows():
    per = r.rev_usd / r.liquidators
    t.add_row(r.chain, f"{r.sec_per_block:.2f}", f"{int(r.events):,}",
              f"{int(r.liquidators):,}", f"{r.debt_usd:,.0f}", f"{r.rev_usd:,.0f}",
              f"{per:,.0f}", f"{per*365/DAYS:,.0f}", f"{r.hhi:,.0f}",
              f"{r.top1:.1f}", f"{r.med_ev:,.0f}")
c.print(t)
bad = R[R.events <= 0]
if len(bad):
    for _, r in bad.iterrows():
        c.print(f"[red]{r.chain}: {r.err or 'no events'}[/red]")
c.file.close()
print(open(f"{S}/chains.txt").read())
print("CHAINS DONE", flush=True)
