"""The two things that decide whether the reversal trade is real.

dir2 left the result resting on two unmeasured assumptions:

  1. SLIPPAGE WAS ASSUMED, NOT MEASURED. A ladder of 0/10/25/50bps was applied
     by hand, and which rung you pick decides the answer: at a 2% drop the trade
     dies by 25bps, at 5% it survives 50. That is not a detail, it IS the
     result. The panel carries order book depth, so measure what depth actually
     does at these entry bars instead of guessing.

  2. THE LOSS TAIL WAS NEVER SHOWN. A mean of +155bps with 72% winners says
     nothing about the 28%. Buying a 5% hourly crash sometimes means buying the
     first 5% of a 20% one. If the losing quarter is catastrophic the mean is a
     trap, because no real book survives to collect it. Mean, median and win
     rate all hide this; percentiles and the worst trade do not.

Also: per-year, so the 2024+ result is not resting on one good quarter.
"""
import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from rich.console import Console
from rich.table import Table

S = "/private/tmp/claude-501/s/166282999828/scratchpad"
PANEL = "store/panel_BTCUSDT_5min_2020-09-01_2026-12-04.parquet"
BAR_MIN, RT_VIP = 5, 3.4
c = Console(width=180, file=open(f"{S}/dir3.txt", "w"))

d = pd.read_parquet(PANEL, columns=["ts_ms", "dt", "day", "perp", "ret_1h",
                                    "funding_ann", "rv_1h", "depth_0p2pct_usd",
                                    "depth_1pct_usd", "depth_imb_0p2pct"])
d = d.sort_values("ts_ms").reset_index(drop=True)
d["year"] = pd.to_datetime(d.dt).dt.year
for h in (12, 24, 48):
    d[f"f{h}"] = np.log(d.perp.shift(-h) / d.perp) * 1e4
    d[f"fund{h}"] = d.funding_ann / 365.0 / 288.0 * h * 1e4


def decluster(mask, gap):
    keep, last = [], -10**9
    for i in np.flatnonzero(mask):
        if i - last >= gap:
            keep.append(i); last = i
    return np.array(keep, dtype=int)


# ---------------------------------------------------------------------------
# 1. What does the book actually look like at these entry bars?
# ---------------------------------------------------------------------------
t = Table(title="Measured book depth at the entry bar vs a normal bar",
          title_style="")
for col in ("entry rule", "n", "median depth 0.2% $", "vs normal", "depth 1% $",
            "vs normal", "median rv_1h", "vs normal"):
    t.add_column(col, justify="right" if col != "entry rule" else "left")
ok = d.depth_0p2pct_usd.notna()
base2 = d.loc[ok, "depth_0p2pct_usd"].median()
base1 = d.loc[ok, "depth_1pct_usd"].median()
baserv = d.loc[ok, "rv_1h"].median()
t.add_row("all bars (baseline)", f"{int(ok.sum()):,}", f"{base2:,.0f}", "1.00x",
          f"{base1:,.0f}", "1.00x", f"{baserv*100:.2f}%", "1.00x")
for drop in (-0.02, -0.03, -0.05):
    g = d[(d.ret_1h <= drop) & ok]
    if not len(g):
        continue
    m2, m1, mrv = (g.depth_0p2pct_usd.median(), g.depth_1pct_usd.median(),
                   g.rv_1h.median())
    t.add_row(f"drop <= {drop*100:.0f}%", f"{len(g):,}", f"{m2:,.0f}",
              f"[{'red' if m2<base2 else 'green'}]{m2/base2:.2f}x[/]",
              f"{m1:,.0f}", f"[{'red' if m1<base1 else 'green'}]{m1/base1:.2f}x[/]",
              f"{mrv*100:.2f}%", f"{mrv/baserv:.2f}x")
c.print(t)
c.print("[dim]Depth is what you pay slippage against. If it holds up at the "
        "entry bar, a punitive slippage assumption is too punitive; if it "
        "collapses, the optimistic rungs above are fiction.[/dim]\n")

# ---------------------------------------------------------------------------
# 2. The loss tail.
# ---------------------------------------------------------------------------
t2 = Table(title="The losing side: what the 28% actually costs", title_style="")
for col in ("drop", "hold", "n", "mean", "median", "p5", "p25", "WORST",
            "% up", "mean win", "mean loss", "win/loss"):
    t2.add_column(col, justify="right" if col != "drop" else "left")
store = {}
for drop in (-0.02, -0.03, -0.05):
    for h in (12, 24, 48):
        idx = decluster((d.ret_1h <= drop).values, max(12, h))
        g = d.iloc[idx]
        r = (g[f"f{h}"] - g[f"fund{h}"] - RT_VIP).dropna()
        if len(r) < 3:
            continue
        store[(drop, h)] = (r, g.loc[r.index])
        w, l = r[r > 0], r[r <= 0]
        t2.add_row(f"{drop*100:.0f}%", f"{h*BAR_MIN}m", f"{len(r):,}",
                   f"{r.mean():+.0f}", f"{r.median():+.0f}",
                   f"{np.percentile(r,5):+.0f}", f"{np.percentile(r,25):+.0f}",
                   f"[red]{r.min():+.0f}[/]", f"{(r>0).mean()*100:.0f}",
                   f"{w.mean():+.0f}" if len(w) else "-",
                   f"{l.mean():+.0f}" if len(l) else "-",
                   f"{abs(w.mean()/l.mean()):.2f}" if len(l) and l.mean() else "-")
c.print(t2)

# ---------------------------------------------------------------------------
# 3. Per year, so 2024+ is not resting on one quarter.
# ---------------------------------------------------------------------------
t3 = Table(title="Per year (3% and 5% rules, 1h hold, net of vip fee only)",
           title_style="")
for col in ("year", "3%: n", "3%: mean", "3%: % up", "3%: worst",
            "5%: n", "5%: mean", "5%: % up", "5%: worst"):
    t3.add_column(col, justify="right" if col != "year" else "left")
r3, g3 = store[(-0.03, 12)]
r5, g5 = store[(-0.05, 12)]
for y in sorted(d.year.unique()):
    a = r3[g3.year.values == y]
    b = r5[g5.year.values == y]
    t3.add_row(str(y),
               f"{len(a):,}", f"{a.mean():+.0f}" if len(a) else "-",
               f"{(a>0).mean()*100:.0f}" if len(a) else "-",
               f"{a.min():+.0f}" if len(a) else "-",
               f"{len(b):,}", f"{b.mean():+.0f}" if len(b) else "-",
               f"{(b>0).mean()*100:.0f}" if len(b) else "-",
               f"{b.min():+.0f}" if len(b) else "-")
c.print(t3)

# How much of the whole result is the single best day?
for key in ((-0.03, 12), (-0.05, 12)):
    r, g = store[key]
    tot = r.sum()
    byday = r.groupby(g.day.values).sum().sort_values(ascending=False)
    c.print(f"drop {key[0]*100:.0f}% / 1h: total {tot:+,.0f}bps over "
            f"{len(byday)} days. Best day {byday.iloc[0]:+,.0f} "
            f"({byday.iloc[0]/tot*100:.0f}% of it), top 3 days "
            f"{byday.head(3).sum()/tot*100:.0f}%. "
            f"Median day {byday.median():+.1f}bps.")
c.file.close()
print(open(f"{S}/dir3.txt").read())
