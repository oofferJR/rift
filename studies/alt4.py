"""What perp funding IS doing now, given the >30% trigger fires nowhere.

alt2.py settled the question that was asked: the CONTRACT 42 trigger
(funding_ann > 30%) is dead across all twenty names, 0.00-0.19% of settlements
in 2025-26 against 28-42% in 2021. This characterises what replaced it, from the
same funding data and nothing else.

Three things worth separating:

  1. THE BASE-RATE PIN, which says the opposite of what it looked like it
     would. Binance funding is a premium term plus a clamped interest term whose
     base is 0.01% per 8 hours -- 10.95% annualized however the interval is
     sliced. A settlement sitting AT that value carried no premium at all, so
     counting those is a threshold-free read on how much premium exists. It was
     natural to expect the pin to RISE as crowding drained. It falls instead, on
     every name: BTC 42% of settlements in 2024 to 9% in 2026. The premium did
     not go to zero, it started going NEGATIVE, which the rising negative share
     in table A says directly. The reading is not an un-crowded perp but a
     TWO-SIDED one -- what left is the structural long bias.
     BNBUSDT reads 0% in every year and that is not a bug: Binance runs it with
     a zero interest term, so its funding is pure premium and its median sits at
     exactly 0.00% instead of 10.95%.
  2. THE NEGATIVE SIDE. Several names now run persistently negative, which is
     the same mechanism with the sign flipped: shorts crowded rather than longs.
     The mirror trade is long perp / short spot, and that is the EXPENSIVE
     direction -- it needs a borrow the cash-and-carry does not. No borrow-rate
     history is in this repo or on data.binance.vision, and Binance's
     margin-rate endpoints are signed while this repo holds no keys by design, so
     the trade is NOT priced here and no claim is made about whether it clears.
     What IS computed is the threshold: the borrow rate it would have to beat,
     which is a statement this data can support on its own.
  3. HOW MANY BETS THE COMPLEX REALLY OFFERS. Twenty symbols is not twenty
     independent signals. n_eff = n / (1 + (n-1) * rho_bar), the same effective
     count used elsewhere in this repo.
"""
import warnings; warnings.filterwarnings("ignore")
import sys
import numpy as np, pandas as pd
from rich.console import Console
from rich.table import Table

S = "/private/tmp/claude-501/s/166282999828/scratchpad"
c = Console(width=215, file=open(f"{S}/alt4.txt", "w"))
BASE_ANN = 0.0001 * 3 * 365 * 100      # 10.95%: the clamped interest term
PAIR_FEES_BPS = 5.4                     # perp 3.4 + spot 2.0, VIP taker

p = pd.read_parquet(f"{S}/alt_funding.parquet")
p["dt"] = pd.to_datetime(p.ts_ms, unit="ms", utc=True)
p["yr"] = p.dt.dt.year
p["annp"] = p.ann * 100
SYMS = ["BTCUSDT", "ETHUSDT", "BNBUSDT", "SOLUSDT", "XRPUSDT", "ADAUSDT",
        "DOGEUSDT", "AVAXUSDT", "LINKUSDT", "DOTUSDT", "LTCUSDT", "ATOMUSDT",
        "NEARUSDT", "APTUSDT", "ARBUSDT", "OPUSDT", "SUIUSDT", "INJUSDT",
        "TIAUSDT", "FILUSDT"]
SYMS = [s for s in SYMS if s in set(p.sym)]
YRS = sorted(p.yr.unique())

# ---- A. complex-wide, one row per year ---------------------------------
t = Table(title="A. The whole complex by year: the drain is a market fact, not twenty "
                "separate ones", title_style="")
for col in ("year", "symbols live", "settlements", "mean ann %", "median ann %",
            "% of settlements >30%", "% >100%", "% negative",
            "% pinned AT the 10.95% base rate"):
    t.add_column(col, justify="right" if col != "year" else "left")
for y in YRS:
    d = p[p.yr == y]
    a = d.annp.to_numpy()
    pin = np.abs(a - BASE_ANN) < 0.05
    t.add_row(str(y), f"{d.sym.nunique()}", f"{len(d):,}", f"{a.mean():+.2f}",
              f"{np.median(a):+.2f}", f"{100*(a>30).mean():.2f}%",
              f"{100*(a>100).mean():.2f}%", f"{100*(a<0).mean():.1f}%",
              f"[bold]{100*pin.mean():.1f}%[/bold]")
c.print(t)

# ---- B. the negative side, per symbol, 2025-26 -------------------------
def longest_run(mask):
    best = run = 0
    for v in mask:
        run = run + 1 if v else 0
        best = max(best, run)
    return best

t2 = Table(title="B. The 2025-26 negative-funding regime per symbol, and what the "
                 "MIRROR trade (long perp / short spot) would need from borrow",
           title_style="")
for col in ("symbol", "settlements", "mean ann %", "% negative", "mean when negative",
            "longest negative run", "gross if always on", "borrow it must beat",
            "reading"):
    t2.add_column(col, justify="right" if col not in ("symbol", "reading") else "left")
rows = []
for s in SYMS:
    d = p[(p.sym == s) & (p.yr >= 2025)].sort_values("ts_ms")
    if len(d) < 100:
        continue
    a = d.annp.to_numpy()
    ivl = float(d.ivl_h.median())
    neg = a < 0
    runh = longest_run(neg) * ivl
    # Gross to the mirror trade held always-on = -mean(funding). Fees are paid
    # once per round trip; over a year of holding they are the annualized 5.4bps.
    gross = -a.mean()
    thresh = gross - PAIR_FEES_BPS / 100.0
    rows.append((s, len(d), a.mean(), 100 * neg.mean(), a[neg].mean() if neg.any() else np.nan,
                 runh, gross, thresh))
for s, n, m, fn, mn, runh, gross, thresh in sorted(rows, key=lambda r: r[2]):
    t2.add_row(s, f"{n:,}", f"{m:+.2f}", f"{fn:.1f}%",
               f"{mn:+.2f}" if mn == mn else "-",
               f"{runh:.0f}h ({runh/24:.1f}d)", f"{gross:+.2f}%",
               f"[bold]<{thresh:+.2f}%[/bold]" if thresh > 0 else "[dim]n/a[/dim]",
               "[green]pays the long[/green]" if thresh > 2 else
               ("marginal" if thresh > 0 else "[dim]still pays the short[/dim]"))
c.print(t2)

# ---- C. how many independent bets does the complex offer? --------------
# Pivot onto BTC's 8h grid so every symbol is sampled at the same instants.
grid = p[p.sym == "BTCUSDT"].ts_ms.to_numpy()
cols = {}
for s in SYMS:
    d = p[p.sym == s][["ts_ms", "annp"]].sort_values("ts_ms")
    j = pd.merge_asof(pd.DataFrame({"ts_ms": grid}), d, on="ts_ms",
                      direction="nearest", tolerance=2 * 3_600_000)
    cols[s] = j.annp.to_numpy()
M = pd.DataFrame(cols, index=pd.to_datetime(grid, unit="ms", utc=True))

t3 = Table(title="C. Effective number of independent funding bets in the complex, "
                 "n_eff = n / (1 + (n-1) * mean pairwise corr)", title_style="")
for col in ("window", "symbols", "mean pairwise corr", "n_eff",
            "firings (>30%) in window", "firings on a BTC-quiet settlement",
            "reading"):
    t3.add_column(col, justify="right" if col not in ("window", "reading") else "left")
for label, sub in (("2020-2026 (all)", M),
                   ("2021 only", M[M.index.year == 2021]),
                   ("2024 only", M[M.index.year == 2024]),
                   ("2025-2026", M[M.index.year >= 2025])):
    sub = sub.dropna(axis=1, how="all")
    if len(sub) < 50 or sub.shape[1] < 2:
        continue
    C = sub.corr().to_numpy()
    iu = np.triu_indices_from(C, 1)
    rho = float(np.nanmean(C[iu]))
    n = sub.shape[1]
    neff = n / (1 + (n - 1) * rho)
    fire = (sub > 30)
    btc_quiet = ~(sub["BTCUSDT"] > 30)
    nf = int(fire.to_numpy().sum())
    nq = int(fire[btc_quiet].to_numpy().sum())
    t3.add_row(label, f"{n}", f"{rho:+.2f}", f"[bold]{neff:.2f}[/bold]", f"{nf:,}",
               f"{nq:,}",
               "no firings at all" if nf == 0 else
               (f"{nq/nf:.0%} of firings add nothing to a BTC-only monitor"
                if nq / nf < 0.5 else
                f"{nq/nf:.0%} of firings are on names BTC misses"))
c.print(t3)

# ---- D. the base-rate pin over time, per symbol, recent only -----------
t4 = Table(title="D. Share of settlements pinned AT the 10.95% base rate (zero "
                 "premium). It FALLS -- the premium went negative rather than to "
                 "zero. BNBUSDT has no interest term, hence 0% throughout.",
           title_style="")
t4.add_column("symbol")
for y in YRS:
    t4.add_column(str(y), justify="right")
for s in SYMS:
    d = p[p.sym == s]
    cells = []
    for y in YRS:
        g = d[d.yr == y]
        if len(g) < 30:
            cells.append("")
        else:
            f = 100 * (np.abs(g.annp - BASE_ANN) < 0.05).mean()
            cells.append(f"[bold]{f:.0f}[/bold]" if f >= 40 else f"{f:.0f}")
    t4.add_row(s, *cells)
c.print(t4)
c.print(f"\n[bold]Costs and what is not priced[/bold]: the mirror-trade threshold in B "
        f"charges the {PAIR_FEES_BPS:.1f}bps pair round trip once over a year of holding "
        f"and nothing else. It does NOT price spot borrow (no history for it in this "
        f"repo or on data.binance.vision -- that is why the column is a threshold rather "
        f"than a P&L), margin top-ups on the long perp, or venue counterparty risk "
        f"(CONTRACT 26). A positive threshold in that column means 'worth pricing', "
        f"never 'an edge' -- the quantity it has to beat is the one thing here that "
        f"has not been measured.")
c.file.close()
print(open(f"{S}/alt4.txt").read())
