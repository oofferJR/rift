"""Four years of Aave V3 liquidations: did this edge decay the way the arb did?

The framing that matters, and the reason this needs gas receipts rather than
just the event log:

The cross-venue arb decayed because the SPREAD compressed -- the gross
opportunity itself got smaller (CONTRACT 29). An Aave liquidation bonus cannot
decay that way. It is a governance parameter, a fixed percentage of the debt
repaid, and no amount of competition moves it. revenue/debt in bps is therefore
close to constant BY CONSTRUCTION and says nothing about competition.

So if this edge is being competed away, it has to leak out somewhere else, and
the place is the priority fee: the winner of a liquidation is whoever pays the
most to be first, and that payment is a cost they hand to a validator. Gas as a
share of revenue is the competition metric here. If it rises toward 100% the
edge is going the same way the arb's did, just through a different channel.

Gas receipts are fetched once and cached, because that is the expensive part.
"""
import warnings; warnings.filterwarnings("ignore")
import sys, os, pandas as pd, numpy as np, data.aave as A
import backtest.liquidation as L
from rich.console import Console
from rich.table import Table
from loguru import logger
logger.remove(); logger.add(sys.stderr, level="WARNING")

S = "/private/tmp/claude-501/s/166282999828/scratchpad"
HIST = sys.argv[1] if len(sys.argv) > 1 else f"{S}/aave_hist.parquet"
TAG = "" if len(sys.argv) < 3 else "_" + sys.argv[2]
GAS = HIST.replace(".parquet", "_gas.parquet")
c = Console(width=170, file=open(f"{S}/aave_an{TAG}.txt", "w"))

df = A._read_parquet(HIST)
print(f"loaded {len(df):,} priced events", flush=True)

if os.path.exists(GAS):
    df = A._read_parquet(GAS)
    print(f"gas from cache ({df.gas_usd.notna().sum():,} priced)", flush=True)
else:
    ntx = df.tx_hash.nunique()
    print(f"fetching {ntx:,} receipts...", flush=True)
    # price_liquidations has to run AFTER attach_gas, not before. It only adds
    # `eth_px` when there are gas columns to convert, so on a frame priced
    # first and gassed second there is no ETH price to charge the fee at --
    # and faking one with today's ETH would overstate 2023 gas by ~2.5x, which
    # is exactly the direction that would invent a decay that is not there.
    df = A.price_liquidations(A.attach_gas(df))
    A._write_parquet(df, GAS)
    print(f"receipts done, {df.gas_usd.notna().sum():,} priced", flush=True)

df["year"] = pd.to_datetime(df["dt"]).dt.year
d = df[df.revenue_usd.notna()].copy()
d["gas_usd"] = d["gas_usd"].fillna(0.0)
d["net_usd"] = d["revenue_usd"] - d["gas_usd"]

c.print(f"\n[bold]Aave V3 Ethereum, {len(d):,} priced liquidations, "
        f"{d.dt.min():%Y-%m-%d} -> {d.dt.max():%Y-%m-%d}[/bold]")
c.print(f"debt repaid ${d.debt_usd.sum():,.0f}   gross bonus "
        f"${d.revenue_usd.sum():,.0f}   gas ${d.gas_usd.sum():,.0f}   "
        f"net ${d.net_usd.sum():,.0f}")

# ---------------------------------------------------------------- per year
t = Table(title="per year: the gross cannot decay, so watch the gas column",
          title_style="")
for col in ("year", "events", "debt $", "gross $", "gross bps", "gas $",
            "gas/gross %", "net $", "net bps", "median ev $"):
    t.add_column(col, justify="right" if col != "year" else "left")
for y, g in d.groupby("year"):
    gross, gas, debt = g.revenue_usd.sum(), g.gas_usd.sum(), g.debt_usd.sum()
    t.add_row(str(y), f"{len(g):,}", f"{debt:,.0f}", f"{gross:,.0f}",
              f"{gross/debt*1e4:,.0f}", f"{gas:,.0f}",
              f"[{'red' if gas/gross>0.5 else 'green'}]{gas/gross*100:.1f}[/]",
              f"{gross-gas:,.0f}", f"{(gross-gas)/debt*1e4:,.0f}",
              f"{g.revenue_usd.median():,.0f}")
c.print(t)

# ---------------------------------------------------- concentration per year
t2 = Table(title="concentration per year: is it consolidating?", title_style="")
for col in ("year", "liquidators", "HHI", "top1 %", "top3 %", "losers",
            "loser rev %", "verdict"):
    t2.add_column(col, justify="right" if col not in ("year", "verdict") else "left")
for y, g in d.groupby("year"):
    cp = L.competition(g)
    lrev = cp.losers.revenue.sum() / cp.revenue_usd * 100 if len(cp.losers) else 0.0
    t2.add_row(str(y), f"{cp.n_liquidators:,}", f"{cp.hhi:,.0f}",
               f"{cp.top1_share:.1f}", f"{cp.top3_share:.1f}",
               f"{len(cp.losers)}", f"{lrev:.1f}", cp.verdict)
c.print(t2)

# ------------------------------------------------- is losing a newcomer thing?
# A one-event liquidator with negative net is noise: one badly timed gas
# auction. A liquidator with dozens of WINS and negative net is structural --
# they are running a business that does not clear its own costs.
g = (d.groupby("liquidator")
      .agg(n=("revenue_usd", "size"), rev=("revenue_usd", "sum"),
           gas=("gas_usd", "sum"),
           years=("year", "nunique"), first=("dt", "min"), last=("dt", "max")))
g["net"] = g.rev - g.gas
g["margin"] = g.net / g.rev * 100
t3 = Table(title="does scale fix it? liquidators bucketed by how many they won",
           title_style="")
for col in ("wins", "liquidators", "revenue $", "gas/gross %", "net $",
            "median margin %", "share net-negative"):
    t3.add_column(col, justify="right" if col != "wins" else "left")
for lab, m in [("1", g.n == 1), ("2-9", g.n.between(2, 9)),
               ("10-49", g.n.between(10, 49)), ("50+", g.n >= 50)]:
    s = g[m]
    if not len(s):
        continue
    t3.add_row(lab, f"{len(s):,}", f"{s.rev.sum():,.0f}",
               f"{s.gas.sum()/s.rev.sum()*100:.1f}", f"{s.net.sum():,.0f}",
               f"{s.margin.median():.1f}",
               f"{(s.net < 0).mean()*100:.0f}%  ({(s.net<0).sum()}/{len(s)})")
c.print(t3)

# ---------------------------------------------------------------- persistence
t4 = Table(title="persistence: how many years each liquidator lasts",
           title_style="")
for col in ("years active", "liquidators", "revenue $", "share of revenue %",
            "median wins"):
    t4.add_column(col, justify="right" if col != "years active" else "left")
for y in sorted(g.years.unique()):
    s = g[g.years == y]
    t4.add_row(str(y), f"{len(s):,}", f"{s.rev.sum():,.0f}",
               f"{s.rev.sum()/g.rev.sum()*100:.1f}", f"{s.n.median():.0f}")
c.print(t4)

# ------------------------------------------------------------- the gas floor
t5 = Table(title="the gas floor: smallest position worth clearing, by year",
           title_style="")
for col in ("year", "median gwei", "median tx cost $", "breakeven debt $",
            "events below it", "share %"):
    t5.add_column(col, justify="right" if col != "year" else "left")
for y, gg in d.groupby("year"):
    if "gas_gwei" not in gg or gg.gas_gwei.notna().sum() == 0:
        continue
    gwei = gg.gas_gwei.median()
    # Cost of ONE liquidation tx at that year's gas price, charged in full --
    # a bundle's cost is shared, but the marginal decision is one tx.
    txc = (gg.gas_used.median() * gwei * 1e9 / 1e18) * gg.eth_px.median()
    rate = (gg.revenue_usd / gg.debt_usd).median()
    be = txc / rate
    below = (gg.debt_usd < be).sum()
    t5.add_row(str(y), f"{gwei:.1f}", f"{txc:,.0f}", f"{be:,.0f}",
               f"{below:,}", f"{below/len(gg)*100:.1f}")
c.print(t5)

# ---------------------------------------------------------- top liquidators
t6 = Table(title="top 12 by gross, all four years", title_style="")
for col in ("liquidator", "wins", "years", "first", "last", "gross $", "gas $",
            "net $", "margin %"):
    t6.add_column(col, justify="right" if col != "liquidator" else "left")
for addr, r in g.sort_values("rev", ascending=False).head(12).iterrows():
    t6.add_row(addr[:10] + ".." + addr[-4:], f"{int(r.n):,}", f"{int(r.years)}",
               f"{r.first:%Y-%m}", f"{r.last:%Y-%m}", f"{r.rev:,.0f}",
               f"{r.gas:,.0f}",
               f"[{'green' if r.net>0 else 'red'}]{r.net:,.0f}[/]",
               f"{r.margin:.1f}")
c.print(t6)

c.file.close()
print(open(f"{S}/aave_an{TAG}.txt").read())
