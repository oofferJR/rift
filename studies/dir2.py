"""Attack the reversal result four ways before believing it.

dir1 said: long the perp after a sharp trailing drop and you make 10-155bps net
of fees, monotone in the size of the drop and in the holding period, with
day-clustered CIs clear of zero. That is a big claim and the first pass had four
ways of being wrong. Each is fixed here, and each is reported separately so it
is visible which one costs what.

  1. OVERLAPPING HOLDS. dir1 declustered entries to 12 bars but held up to 96.
     Two entries an hour apart sharing an 8-hour window are very nearly the
     same observation, which inflates n and narrows the CI. Here the decluster
     gap is max(12, horizon), so no two trades of the same config overlap at
     all.

  2. A BULL-MARKET SAMPLE. Buying dips works mechanically while the trend is
     up, and this sample starts in Nov 2020. Split pre-2024 / 2024+, the same
     split that exposed the arb's decay in CONTRACT 29.

  3. CLUSTERED DAYS. 76 trades on six cascade days is six observations, not 76.
     Distinct days are counted and printed next to n.

  4. FEES ARE NOT THE COST. Entering a long the moment a 5% hourly drop is
     first observed means buying into the most violent part of a crash, where
     depth is gone. Charging 1.7bps taker and nothing else is the optimistic
     case by a wide margin, so net is shown across a slippage ladder.

And the question that decides whether any of the model work mattered: does the
SCORE add anything over the raw price drop? If "price fell 3% in an hour, buy"
captures it all, then the gate, the features and the AUC were never the trade.
"""
import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from rich.console import Console
from rich.table import Table

S = "/private/tmp/claude-501/s/166282999828/scratchpad"
PANEL = "store/panel_BTCUSDT_5min_2020-09-01_2026-12-04.parquet"
BAR_MIN = 5
HORIZONS = [12, 24, 48]            # 1h, 2h, 4h
RT_VIP = 3.4                       # binance_perp vip round trip, bps
SLIP = [0.0, 10.0, 25.0, 50.0]     # EXTRA round-trip slippage, bps

c = Console(width=185, file=open(f"{S}/dir2.txt", "w"))

px = pd.read_parquet(PANEL, columns=["ts_ms", "dt", "day", "perp", "ret_1h",
                                     "funding_ann", "depth_0p2pct_usd", "rv_1h"])
sc = pd.read_parquet(f"{S}/gate_oos.parquet", columns=["ts_ms", "p"])
d = px.merge(sc, on="ts_ms", how="inner").sort_values("ts_ms").reset_index(drop=True)
d["era"] = np.where(pd.to_datetime(d.dt).dt.year >= 2024, "2024+", "pre-2024")
for h in HORIZONS:
    d[f"f{h}"] = np.log(d.perp.shift(-h) / d.perp) * 1e4
    d[f"fund{h}"] = d.funding_ann / 365.0 / (24 * 60 / BAR_MIN) * h * 1e4
print(f"{len(d):,} bars, {d.day.nunique():,} days", flush=True)


def decluster(mask: np.ndarray, gap: int) -> np.ndarray:
    keep, last = [], -10**9
    for i in np.flatnonzero(mask):
        if i - last >= gap:
            keep.append(i); last = i
    return np.array(keep, dtype=int)


def boot_days(v: pd.Series, days: pd.Series, n=4000, seed=0):
    if len(v) < 3:
        return np.nan, np.nan, np.nan
    g = pd.DataFrame({"v": v.values, "d": days.values}).groupby("d")["v"]
    s, k = g.sum().values, g.count().values
    rng = np.random.default_rng(seed)
    pick = rng.integers(0, len(s), size=(n, len(s)))
    m = s[pick].sum(1) / k[pick].sum(1)
    return float(v.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def run(mask, h, sub=None):
    """One config: non-overlapping entries, long, funding paid, net of costs."""
    frame = d if sub is None else d[sub]
    m = mask if sub is None else (mask & sub.values)
    idx = decluster(m, max(12, h))
    g = d.iloc[idx]
    r = (g[f"f{h}"] - g[f"fund{h}"]).dropna()
    if len(r) < 3:
        return None
    days = g.day[r.index]
    mean, lo, hi = boot_days(r, days)
    return dict(n=len(r), days=days.nunique(), gross=mean, lo=lo, hi=hi,
                med=float(r.median()), pos=float((r > 0).mean() * 100),
                **{f"net{int(s)}": mean - RT_VIP - s for s in SLIP})


# ---------------------------------------------------------------- 1+3+4: clean
t = Table(title="Reversal long, NON-OVERLAPPING entries, net of vip fees + slippage",
          title_style="")
for col in ("drop", "hold", "n", "days", "gross", "lo95", "hi95", "% up",
            "net +0", "net +10", "net +25", "net +50"):
    t.add_column(col, justify="right" if col != "drop" else "left")
for drop in [-0.02, -0.03, -0.05]:
    for h in HORIZONS:
        r = run((d.ret_1h <= drop).values, h)
        if not r:
            continue
        t.add_row(f"{drop*100:.0f}%", f"{h*BAR_MIN}m", f"{r['n']:,}",
                  f"{r['days']:,}", f"{r['gross']:+.1f}", f"{r['lo']:+.1f}",
                  f"{r['hi']:+.1f}", f"{r['pos']:.0f}",
                  *[f"[{'green' if r[f'net{int(s)}']>0 else 'red'}]"
                    f"{r[f'net{int(s)}']:+.1f}[/]" for s in SLIP])
c.print(t)

# ------------------------------------------------------------------ 2: the eras
t2 = Table(title="Same trade, split by era -- is it just a bull-market dip buy?",
           title_style="")
for col in ("drop", "hold", "era", "n", "days", "gross", "lo95", "hi95",
            "% up", "net +25"):
    t2.add_column(col, justify="right" if col not in ("drop", "era") else "left")
for drop in [-0.02, -0.03, -0.05]:
    for h in HORIZONS:
        for era in ("pre-2024", "2024+"):
            r = run((d.ret_1h <= drop).values, h, sub=(d.era == era))
            if not r:
                continue
            t2.add_row(f"{drop*100:.0f}%", f"{h*BAR_MIN}m", era, f"{r['n']:,}",
                       f"{r['days']:,}", f"{r['gross']:+.1f}", f"{r['lo']:+.1f}",
                       f"{r['hi']:+.1f}", f"{r['pos']:.0f}",
                       f"[{'green' if r['net25']>0 else 'red'}]{r['net25']:+.1f}[/]")
c.print(t2)

# --------------------------------------------- does the SCORE add to the drop?
t3 = Table(title="Does the model add anything over the raw drop?", title_style="")
for col in ("rule", "hold", "n", "days", "gross", "lo95", "hi95", "% up", "net +25"):
    t3.add_column(col, justify="right" if col != "rule" else "left")
hi_p = d.p >= d.p.quantile(0.90)
for lab, mask in [("drop <= -2%", (d.ret_1h <= -0.02).values),
                  ("drop <= -2% AND score top 10%", ((d.ret_1h <= -0.02) & hi_p).values),
                  ("score top 10% only", hi_p.values),
                  ("score top 1% only", (d.p >= d.p.quantile(0.99)).values)]:
    for h in HORIZONS:
        r = run(mask, h)
        if not r:
            continue
        t3.add_row(lab, f"{h*BAR_MIN}m", f"{r['n']:,}", f"{r['days']:,}",
                   f"{r['gross']:+.1f}", f"{r['lo']:+.1f}", f"{r['hi']:+.1f}",
                   f"{r['pos']:.0f}",
                   f"[{'green' if r['net25']>0 else 'red'}]{r['net25']:+.1f}[/]")
c.print(t3)
c.file.close()
print(open(f"{S}/dir2.txt").read())
