"""Availability of the funding trigger across the alt complex, by symbol and year.

CONTRACT 42's trigger is `funding_ann > 30%`. On BTC it has not fired since
2024. This asks whether it fires anywhere else, and if so when -- which decides
whether the alt version is a different bet or the same bet in more names.

Everything here is a RATE over a window, so each cell divides by its own
settlement count. A symbol that listed in 2023 contributes no 2021 denominator
rather than a zero, and the blanks are printed as blanks.

Annualization is per-settlement by its own `funding_interval_hours` (alt1.py).
"""
import warnings; warnings.filterwarnings("ignore")
import sys
import numpy as np, pandas as pd
from rich.console import Console
from rich.table import Table

S = "/private/tmp/claude-501/s/166282999828/scratchpad"
c = Console(width=215, file=open(f"{S}/alt2.txt", "w"))
TRIG, HOT = 30.0, 100.0

p = pd.read_parquet(f"{S}/alt_funding.parquet")
p["dt"] = pd.to_datetime(p.ts_ms, unit="ms", utc=True)
p["yr"] = p.dt.dt.year
SYMS = [s for s in ["BTCUSDT", "ETHUSDT", "BNBUSDT", "SOLUSDT", "XRPUSDT",
                    "ADAUSDT", "DOGEUSDT", "AVAXUSDT", "LINKUSDT", "DOTUSDT",
                    "LTCUSDT", "ATOMUSDT", "NEARUSDT", "APTUSDT", "ARBUSDT",
                    "OPUSDT", "SUIUSDT", "INJUSDT", "TIAUSDT", "FILUSDT"]
        if s in set(p.sym)]
YRS = sorted(p.yr.unique())
NOW = p.dt.max()

# ---- A. lifetime picture per symbol ------------------------------------
t = Table(title="A. Perp funding over each symbol's whole listed life (annualized %, "
                "each settlement by its own interval)", title_style="")
for col in ("symbol", "settlements", "from", "mean ann %", "median ann %", "p95 ann %",
            "max ann %", "% of time >30%", "% >100%", "% negative", "mean when >30%"):
    t.add_column(col, justify="right" if col != "symbol" else "left")
life = {}
for s in SYMS:
    d = p[p.sym == s]
    a = d.ann.to_numpy() * 100
    hi = a[a > TRIG]
    life[s] = dict(n=len(a), mean=a.mean(), hot=100 * (a > TRIG).mean())
    t.add_row(s, f"{len(a):,}", f"{d.dt.min():%Y-%m}", f"{a.mean():+.2f}",
              f"{np.median(a):+.2f}", f"{np.percentile(a, 95):+.1f}",
              f"{a.max():+.0f}", f"{100*(a>TRIG).mean():.2f}%",
              f"{100*(a>HOT).mean():.2f}%", f"{100*(a<0).mean():.1f}%",
              f"{hi.mean():+.0f}" if len(hi) else "-")
c.print(t)

# ---- B. the decisive table: trigger availability by year ---------------
t2 = Table(title=f"B. Share of settlements with funding_ann > {TRIG:.0f}%, by symbol and year "
                 "(blank = not listed that year)", title_style="")
t2.add_column("symbol")
for y in YRS:
    t2.add_column(str(y), justify="right")
t2.add_column("2025-26 combined", justify="right")
for s in SYMS:
    d = p[p.sym == s]
    cells = []
    for y in YRS:
        g = d[d.yr == y]
        if len(g) < 30:
            cells.append("")
        else:
            f = 100 * (g.ann * 100 > TRIG).mean()
            cells.append(f"[dim]0[/dim]" if f == 0 else
                         (f"[bold]{f:.1f}[/bold]" if f >= 5 else f"{f:.1f}"))
    g2 = d[d.yr >= 2025]
    recent = f"{100*(g2.ann*100>TRIG).mean():.2f}%" if len(g2) >= 30 else ""
    t2.add_row(s, *cells, recent)
c.print(t2)

# ---- C. mean funding by year: the drain, or the migration --------------
t3 = Table(title="C. Mean annualized funding % by symbol and year -- is the level "
                 "falling everywhere or only on BTC?", title_style="")
t3.add_column("symbol")
for y in YRS:
    t3.add_column(str(y), justify="right")
for s in SYMS:
    d = p[p.sym == s]
    cells = []
    for y in YRS:
        g = d[d.yr == y]
        cells.append("" if len(g) < 30 else f"{g.ann.mean()*100:+.1f}")
    t3.add_row(s, *cells)
c.print(t3)

# ---- D. right now ------------------------------------------------------
t4 = Table(title=f"D. The last 90 days (to {NOW:%Y-%m-%d}): is anything crowded today?",
           title_style="")
for col in ("symbol", "settlements", "mean ann %", "max ann %", "latest ann %",
            "% >30%", "verdict"):
    t4.add_column(col, justify="right" if col not in ("symbol", "verdict") else "left")
cut = NOW - pd.Timedelta(days=90)
rows = []
for s in SYMS:
    d = p[(p.sym == s) & (p.dt >= cut)]
    if len(d) < 30:
        continue
    a = d.ann.to_numpy() * 100
    rows.append((s, len(a), a.mean(), a.max(), a[-1], 100 * (a > TRIG).mean()))
for s, n, m, mx, last, fr in sorted(rows, key=lambda r: -r[2]):
    t4.add_row(s, f"{n:,}", f"{m:+.2f}", f"{mx:+.1f}", f"{last:+.2f}", f"{fr:.2f}%",
               "[green]trigger live[/green]" if fr > 1 else
               ("crowded-ish" if m > 10 else "[dim]quiet[/dim]"))
c.print(t4)

# ---- E. would alts be a different bet, or the same one? ----------------
# Align every symbol onto BTC's settlement grid and ask: when an alt is above
# the trigger, how often is BTC too? If the answer is "almost always", the alt
# book is BTC's trade in more names and diversifies nothing.
t5 = Table(title=f"E. Overlap with BTC: of the settlements where the alt is above "
                 f"{TRIG:.0f}%, how many have BTC above it too?", title_style="")
for col in ("symbol", "alt fires", "BTC also fires", "overlap %", "alt-only fires",
            "corr(ann, BTC ann)", "reading"):
    t5.add_column(col, justify="right" if col not in ("symbol", "reading") else "left")
b = p[p.sym == "BTCUSDT"][["ts_ms", "ann"]].rename(columns={"ann": "btc"}).sort_values("ts_ms")
for s in SYMS:
    if s == "BTCUSDT":
        continue
    d = p[p.sym == s][["ts_ms", "ann"]].sort_values("ts_ms")
    # Tolerance join: alt settlements land on the same 8h grid as BTC but a 4h
    # alt has twice as many, so an exact merge would silently drop half of them.
    j = pd.merge_asof(d, b, on="ts_ms", direction="nearest",
                      tolerance=2 * 3_600_000).dropna()
    if len(j) < 100:
        continue
    fa = j.ann * 100 > TRIG
    fb = j.btc * 100 > TRIG
    nf = int(fa.sum())
    both = int((fa & fb).sum())
    cor = float(np.corrcoef(j.ann, j.btc)[0, 1])
    t5.add_row(s, f"{nf:,}", f"{both:,}",
               f"{100*both/nf:.1f}%" if nf else "-", f"{nf-both:,}",
               f"{cor:+.2f}",
               "" if not nf else ("[red]same bet as BTC[/red]" if both / nf > 0.7
                                  else ("partly its own" if both / nf > 0.35
                                        else "[green]mostly its own[/green]")))
c.print(t5)
c.file.close()
print(open(f"{S}/alt2.txt").read())
