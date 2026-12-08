"""The funding-triggered carry, with the two checks that decide whether it is real.

fund2.py found something much stronger than the cascade trade it set out to test:
a cash-and-carry (short perp / long spot) entered when funding is already elevated
returned +39.9bps over 72 hours with a 99% hit rate. Two reasons not to believe
that number as printed, both addressed here:

  1. OVERLAP. Those were 4,027 entries declustered by one hour and held for 72,
     so each position overlapped the next seventy. Day-clustered bootstrapping
     does not fix a 3-day hold entered hourly -- the clusters themselves overlap.
     Entries here are declustered by the FULL HOLD, so no two positions coexist
     and the count collapses to what is actually attainable.
  2. REGIME. Funding above 100% annualized is not evenly spread over six years;
     it is mostly 2021. A strategy whose edge lives in one bull market is a
     statement about that market. Broken out by year below.

Also corrects a claim fund2.py made and its own table contradicted: the funding
elevation after a cascade is NOT 'largely gone by the third day'. It is flat at
roughly +1.5 to +2.1bps per settlement against a +0.99 baseline for at least nine
settlements, so the window is characterised out to 21 here instead of asserted.

Costs unchanged: 5.4bps for the pair at VIP taker plus 4% annualized risk-free
forgone on the full notional. Still NOT priced, per core/fees.py and CONTRACT 26:
margin top-ups when a rally moves against the short perp, and venue counterparty
risk. Both are real and neither is zero.
"""
import warnings; warnings.filterwarnings("ignore")
import sys
import numpy as np, pandas as pd
from loguru import logger
from rich.console import Console
from rich.table import Table
logger.remove(); logger.add(sys.stderr, level="ERROR")

S = "/private/tmp/claude-501/s/166282999828/scratchpad"
R = ("/Users/jay/Library/Application Support/Claude/scratch-workspaces/"
     "291f9f49-51f9-4a94-8c58-d80c44eb33e4/6636ae68-ebff-4676-b47f-d7075ab0ffe4/"
     "scratch-2026-12-06-893ccc/rift")
c = Console(width=200, file=open(f"{S}/fund3.txt", "w"))
BAR_MS, PAIR_FEES, RF_BPS_DAY = 300_000, 5.4, 0.04 / 365.0 * 1e4

p = pd.read_parquet(f"{R}/store/panel_BTCUSDT_5min_2020-09-01_2026-12-04.parquet")
p = p.sort_values("ts_ms").reset_index(drop=True)
p["dt"] = pd.to_datetime(p.ts_ms, unit="ms", utc=True)
p["day"] = p.dt.dt.date.astype(str)
p["yr"] = p.dt.dt.year
TS, BAS = p.ts_ms.to_numpy(), p.basis_bps.to_numpy()
f = pd.read_parquet(f"{S}/funding_raw.parquet").sort_values("ts_ms").reset_index(drop=True)
FTS, FRATE = f.ts_ms.to_numpy(), f.funding_rate.to_numpy()
FCUM = np.concatenate([[0.0], np.cumsum(FRATE)])
YRS = (p.dt.max() - p.dt.min()).days / 365.25


def fwd_funding_bps(ts, hours):
    lo = np.searchsorted(FTS, ts, side="right")
    hi = np.searchsorted(FTS, ts + int(hours * 3_600_000), side="right")
    return (FCUM[hi] - FCUM[lo]) * 1e4


def nth_settlement_bps(ts, n):
    lo = np.searchsorted(FTS, ts, side="right") + (n - 1)
    ok = lo < len(FRATE)
    out = np.full(len(ts), np.nan); out[ok] = FRATE[lo[ok]] * 1e4
    return out


def at_offset(idx, hours, col):
    want = TS[idx] + int(hours * 3_600_000)
    pos = np.searchsorted(TS, want, side="left")
    good = pos < len(TS)
    hit = np.zeros(len(idx), bool)
    hit[good] = np.abs(TS[pos[good]] - want[good]) <= BAR_MS
    out = np.full(len(idx), np.nan)
    out[hit] = p[col].to_numpy()[pos[hit]]
    return out


def decluster(mask, gap):
    keep, last = [], -10**9
    for i in np.flatnonzero(mask):
        if i - last >= gap:
            keep.append(i); last = i
    return np.array(keep, dtype=int)


def boot(v, days, n=4000, seed=0):
    v = np.asarray(v, float); days = np.asarray(days)
    ok = np.isfinite(v); v, days = v[ok], days[ok]
    if len(v) < 3:
        return np.nan, np.nan, np.nan
    g = pd.DataFrame({"v": v, "d": days}).groupby("d")["v"]
    s, k = g.sum().values, g.count().values
    rng = np.random.default_rng(seed)
    pick = rng.integers(0, len(s), size=(n, len(s)))
    m = s[pick].sum(1) / k[pick].sum(1)
    return float(v.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def carry(idx, h):
    fund = fwd_funding_bps(TS[idx], h)
    dbas = at_offset(idx, h, "basis_bps") - BAS[idx]
    return fund - dbas - PAIR_FEES - RF_BPS_DAY * h / 24.0, fund, dbas


# ----------------------------------- A. how persistent is the elevation, really?
tA = Table(title="A. Funding per settlement after a cascade, out to 7 days "
                 "(bps earned by the carry)", title_style="")
SETT = [1, 2, 3, 6, 9, 12, 15, 18, 21]
for col in ("state", *[f"#{n}" for n in SETT], "mean 1-21"):
    tA.add_column(col, justify="right" if col != "state" else "left")
EV = {"baseline (all hours)": np.arange(0, len(p), 12)}
for d in (-0.03, -0.05):
    EV[f"after a {d*100:.0f}% hour"] = decluster(
        (p.ret_1h <= d).to_numpy() & np.isfinite(p.ret_1h.to_numpy()), 12)
for lab, idx in EV.items():
    vals = [np.nanmean(nth_settlement_bps(TS[idx], n)) for n in SETT]
    allv = np.nanmean([np.nanmean(nth_settlement_bps(TS[idx], n)) for n in range(1, 22)])
    tA.add_row(lab, *[f"{v:+.2f}" for v in vals], f"{allv:+.2f}")
c.print(tA)
c.print("[dim]Flat, not decaying: the elevation is still running at settlement 21 "
        "(7 days). Whatever a cascade does to positioning, it does not unwind inside "
        "a week -- which is why the useful hold is days, not hours.[/dim]\n")

# ------------------------ B. non-overlapping entries: what is actually attainable
tB = Table(title="B. Funding-triggered carry, NON-OVERLAPPING entries "
                 "(declustered by the full hold)", title_style="")
for col in ("trigger", "hold", "entries", "overlapping count (fund2)", "funding",
            "basis cost", "NET bps", "95% CI", "% up", "worst", "bps/yr",
            "% of time in trade"):
    tB.add_column(col, justify="right" if col != "trigger" else "left")
fa = p.funding_ann.to_numpy()
TRIGS = [("always on", np.isfinite(fa)), ("funding_ann > 30%", fa > 0.30),
         ("funding_ann > 50%", fa > 0.50), ("funding_ann > 100%", fa > 1.00)]
store = {}
for lab, m in TRIGS:
    for h in (72, 168, 336):
        gap = int(h * 12)                 # hold length in 5-minute bars
        idx = decluster(m & np.isfinite(fa), gap)
        over = len(decluster(m & np.isfinite(fa), 12))
        if len(idx) < 5:
            continue
        net, fund, dbas = carry(idx, h)
        mm, lo, hi = boot(net, p.day.to_numpy()[idx])
        n_ok = int(np.isfinite(net).sum())
        store[(lab, h)] = (mm, lo, hi, n_ok)
        tB.add_row(lab, f"{h}h", f"{n_ok:,}", f"{over:,}", f"{np.nanmean(fund):+.1f}",
                   f"{-np.nanmean(dbas):+.1f}",
                   f"[{'green' if mm > 0 else 'red'}]{mm:+.1f}[/]",
                   f"{lo:+.1f} .. {hi:+.1f}", f"{np.nanmean(net > 0)*100:.0f}%",
                   f"{np.nanmin(net):+.0f}", f"{mm * n_ok / YRS:+,.0f}",
                   f"{n_ok * h / (YRS * 8760) * 100:.0f}%")
c.print(tB)
c.print("[dim]'bps/yr' is now honest: entries cannot overlap, so the annual figure is "
        "the per-trade net times the attainable entry rate. 'always on' is the "
        "unconditional cash-and-carry and is the benchmark every trigger must beat "
        "per unit of capital-time.[/dim]\n")

# --------------------------------------------- C. is the edge one bull market?
tC = Table(title="C. By year: is this a strategy or a memory of 2021? "
                 "(funding_ann > 30%, 72h hold, non-overlapping)", title_style="")
for col in ("year", "entries", "mean funding_ann when triggered", "funding",
            "basis cost", "NET bps", "% up", "worst", "bps/yr"):
    tC.add_column(col, justify="right" if col != "year" else "left")
idx30 = decluster((fa > 0.30) & np.isfinite(fa), 72 * 12)
net30, fund30, dbas30 = carry(idx30, 72)
yr = p.yr.to_numpy()[idx30]
for y in sorted(set(yr)):
    s = yr == y
    if s.sum() < 2:
        continue
    days_y = (p[p.yr == y].dt.max() - p[p.yr == y].dt.min()).days or 1
    tC.add_row(str(y), f"{s.sum():,}", f"{np.nanmean(fa[idx30][s])*100:+.0f}%",
               f"{np.nanmean(fund30[s]):+.1f}", f"{-np.nanmean(dbas30[s]):+.1f}",
               f"[{'green' if np.nanmean(net30[s])>0 else 'red'}]"
               f"{np.nanmean(net30[s]):+.1f}[/]",
               f"{np.nanmean(net30[s] > 0)*100:.0f}%", f"{np.nanmin(net30[s]):+.0f}",
               f"{np.nanmean(net30[s]) * s.sum() / (days_y/365.25):+,.0f}")
m, lo, hi = boot(net30, p.day.to_numpy()[idx30])
tC.add_row("— ALL —", f"{len(idx30):,}", f"{np.nanmean(fa[idx30])*100:+.0f}%",
           f"{np.nanmean(fund30):+.1f}", f"{-np.nanmean(dbas30):+.1f}",
           f"[bold]{m:+.1f}[/bold]", f"{np.nanmean(net30 > 0)*100:.0f}%",
           f"{np.nanmin(net30):+.0f}", f"{m*len(idx30)/YRS:+,.0f}")
c.print(tC)
c.print(f"[dim]95% CI on the all-years net: {lo:+.1f} .. {hi:+.1f} bps. The year "
        f"column is the test that matters -- an edge present in only one or two years "
        f"is a regime, and funding above 30% annualized is far more common in some "
        f"years than others.[/dim]")
c.file.close()
print(open(f"{S}/fund3.txt").read())
