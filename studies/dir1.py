"""Does the cascade signal pay DIRECTIONALLY, once you stop asking it to time a race?

The gate failed because it asked a cascade forecast to predict the cross-venue
arb payoff, and that payoff requires a market maker to be caught out -- which
the same signal causes them to stop being (CONTRACT 25, Spearman -0.310). A
directional short needs none of that. It needs price to fall, and withdrawn
liquidity makes a fall LARGER, so the signal may be self-reinforcing here
instead of self-defeating.

Two trades:
  A. SHORT into a predicted cascade: high score -> short the perp, hold H.
  B. LONG the reversal: a trailing drop of X% -> long the perp, hold H.

Things this script is built to not get wrong:

  * Entry uses the out-of-sample score `p` and trailing prices ONLY. The label
    `y` never touches an entry decision. CONTRACT 24 is the reason to be
    paranoid: `y` sits exactly one horizon BEFORE the move it describes, so
    anything anchored on it is reading the future.
  * The reversal enters when the drop is first OBSERVED, not at the trough. The
    trough is only knowable afterwards and buying it is not a strategy.
  * BTC drifts up over this sample, so a short loses the drift before it does
    anything else. Every number is reported against the UNCONDITIONAL forward
    return on the same bars, not against zero.
  * A short perp RECEIVES funding while funding is positive, which it was on
    86.2% of bars (CONTRACT 26 was a sign error in this exact place). At a
    1-hour horizon it is ~0.12bps and cannot change an answer, but it is signed
    correctly and reported rather than dropped.
  * Returns inside a day are correlated, so every CI is bootstrapped over DAYS.
  * This sweeps ~2 trades x 6 horizons x 4 thresholds. That is a lot of cells
    and some will look good by luck, so the cell count is printed with the
    results and the best cell is not treated as if it were the only test.
"""
import warnings; warnings.filterwarnings("ignore")
import sys, numpy as np, pandas as pd
from rich.console import Console
from rich.table import Table

S = "/private/tmp/claude-501/s/166282999828/scratchpad"
PANEL = ("store/panel_BTCUSDT_5min_2020-09-01_2026-12-04.parquet")
BAR_MIN = 5
HORIZONS = [3, 6, 12, 24, 48, 96]          # bars: 15m 30m 1h 2h 4h 8h
TAKER = {"retail": 5.0, "active": 4.0, "prop": 3.0, "vip": 1.7}   # binance_perp
RT = {k: 2 * v for k, v in TAKER.items()}  # round trip, bps
MIN_GAP = 12                               # decluster entries: 1 hour

c = Console(width=175, file=open(f"{S}/dir1.txt", "w"))

px = pd.read_parquet(PANEL, columns=["ts_ms", "dt", "day", "perp", "ret_1h",
                                     "funding_ann", "rv_1h"])
sc = pd.read_parquet(f"{S}/gate_oos.parquet", columns=["ts_ms", "p", "y"])
d = px.merge(sc, on="ts_ms", how="inner").sort_values("ts_ms").reset_index(drop=True)
print(f"merged {len(d):,} bars  {d.dt.min():%Y-%m-%d} -> {d.dt.max():%Y-%m-%d}", flush=True)

# ---------------------------------------------------------------------------
# Verify `ret_1h` is TRAILING, not forward. If this column looked ahead, every
# reversal number below would be spectacular and meaningless, so it is checked
# against a trailing return computed here rather than trusted.
# ---------------------------------------------------------------------------
back = d.perp / d.perp.shift(12) - 1.0
fwd = d.perp.shift(-12) / d.perp - 1.0
cb = d.ret_1h.corr(back)
cf = d.ret_1h.corr(fwd)
print(f"ret_1h vs TRAILING 12-bar return: {cb:+.4f}   vs FORWARD: {cf:+.4f}", flush=True)
if not (cb > 0.95 and abs(cf) < 0.2):
    sys.exit(f"ret_1h is not the trailing return it was assumed to be "
             f"(trailing {cb:+.3f}, forward {cf:+.3f}); stopping rather than "
             f"reporting a look-ahead as a finding")

# Forward log returns at each horizon, in bps, from the ENTRY bar.
for h in HORIZONS:
    d[f"f{h}"] = (np.log(d.perp.shift(-h) / d.perp) * 1e4)
# Funding accrued over the hold, signed for the position. funding_ann is an
# annualised rate; a short receives it when positive.
for h in HORIZONS:
    d[f"fund{h}"] = d.funding_ann / 365.0 / (24 * 60 / BAR_MIN) * h * 1e4


def decluster(idx: np.ndarray, gap: int) -> np.ndarray:
    """Keep the earliest entry in any run closer together than `gap` bars."""
    keep, last = [], -10**9
    for i in idx:
        if i - last >= gap:
            keep.append(i)
            last = i
    return np.array(keep, dtype=int)


def boot_days(vals: pd.Series, days: pd.Series, n: int = 4000, seed: int = 0):
    """Mean with a 95% CI resampled over whole DAYS, not over bars."""
    if len(vals) < 3:
        return np.nan, np.nan, np.nan
    g = pd.DataFrame({"v": vals.values, "d": days.values}).groupby("d")["v"]
    sums, cnts = g.sum().values, g.count().values
    rng = np.random.default_rng(seed)
    k = len(sums)
    pick = rng.integers(0, k, size=(n, k))
    m = sums[pick].sum(1) / cnts[pick].sum(1)
    return float(vals.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


cells = 0
rows_a, rows_b = [], []

# ---------------------------------------------------------------------------
# A. SHORT into a predicted cascade.
#    Short return = -forward return. Funding is ADDED (a short receives it).
# ---------------------------------------------------------------------------
for q in [0.90, 0.95, 0.99, 0.995]:
    thr = d.p.quantile(q)
    hit = decluster(np.flatnonzero((d.p >= thr).values), MIN_GAP)
    for h in HORIZONS:
        cells += 1
        g = d.iloc[hit]
        gross = -g[f"f{h}"] + g[f"fund{h}"]
        uncond = -d[f"f{h}"] + d[f"fund{h}"]
        m, lo, hi = boot_days(gross.dropna(), g.day[gross.notna()])
        rows_a.append(dict(q=q, thr=thr, n=len(hit), h=h,
                           gross=m, lo=lo, hi=hi,
                           base=float(uncond.mean()),
                           edge=m - float(uncond.mean()),
                           net_vip=m - RT["vip"], net_ret=m - RT["retail"],
                           pos=float((gross > 0).mean() * 100),
                           med=float(gross.median())))

# ---------------------------------------------------------------------------
# B. LONG the reversal, entered when the drop is first OBSERVED.
# ---------------------------------------------------------------------------
for drop in [-0.02, -0.03, -0.05, -0.07]:
    hit = decluster(np.flatnonzero((d.ret_1h <= drop).values), MIN_GAP)
    for h in HORIZONS:
        cells += 1
        g = d.iloc[hit]
        gross = g[f"f{h}"] - g[f"fund{h}"]        # long PAYS funding
        uncond = d[f"f{h}"] - d[f"fund{h}"]
        m, lo, hi = boot_days(gross.dropna(), g.day[gross.notna()])
        rows_b.append(dict(drop=drop, n=len(hit), h=h, gross=m, lo=lo, hi=hi,
                           base=float(uncond.mean()),
                           edge=m - float(uncond.mean()),
                           net_vip=m - RT["vip"], net_ret=m - RT["retail"],
                           pos=float((gross > 0).mean() * 100),
                           med=float(gross.median())))

A = pd.DataFrame(rows_a); B = pd.DataFrame(rows_b)
A.to_csv(f"{S}/dir1_short.csv", index=False)
B.to_csv(f"{S}/dir1_rev.csv", index=False)

c.print(f"\n[bold]Directional cascade trades[/bold]   {len(d):,} bars, "
        f"{d.dt.min():%Y-%m-%d} -> {d.dt.max():%Y-%m-%d}, "
        f"{d.day.nunique():,} days")
c.print(f"ret_1h verified trailing (corr {cb:+.4f}) not forward ({cf:+.4f}). "
        f"Entries declustered to {MIN_GAP} bars. Round trip: "
        f"vip {RT['vip']:.1f}bps, retail {RT['retail']:.1f}bps. "
        f"[yellow]{cells} cells swept[/yellow] -- read the CIs accordingly.\n")


def show(df, title, keycol, keyfmt):
    t = Table(title=title, title_style="")
    for col in (keycol, "n", "hold", "gross bps", "lo95", "hi95",
                "uncond", "EDGE", "net vip", "net retail", "% up", "median"):
        t.add_column(col, justify="right" if col != keycol else "left")
    for _, r in df.iterrows():
        edge_ok = r.lo > 0
        t.add_row(keyfmt(r), f"{int(r.n):,}", f"{int(r.h)*BAR_MIN}m",
                  f"{r.gross:+.1f}", f"{r.lo:+.1f}", f"{r.hi:+.1f}",
                  f"{r.base:+.1f}",
                  f"[{'green' if r.edge>0 else 'red'}]{r.edge:+.1f}[/]",
                  f"[{'green' if r.net_vip>0 and edge_ok else 'red'}]{r.net_vip:+.1f}[/]",
                  f"{r.net_ret:+.1f}", f"{r.pos:.0f}", f"{r.med:+.1f}")
    c.print(t)


show(A, "A. SHORT into a predicted cascade (score >= quantile)",
     "score q", lambda r: f"p{r.q:.3f}")
show(B, "B. LONG the reversal (entered when a trailing drop is first observed)",
     "drop", lambda r: f"{r['drop']*100:.0f}%")
c.file.close()
print(open(f"{S}/dir1.txt").read())
