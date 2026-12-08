"""Funding after a cascade, in the direction the data actually points.

fund1.py tested the wrong trade. The hypothesis was that a long-liquidation
cascade leaves funding NEGATIVE -- forced longs flushed out, shorts crowded -- so
that long perp against short spot would collect it. The measurement says the
opposite, and unambiguously: funding roughly DOUBLES positive after a cascade
(annualized +10.9% baseline, +25.7% after a -3% hour, +27.1% after -5%, +40.1%
after -7%). The longs who survive a cascade pay MORE to stay long, not less. The
crowded side does not flip; it gets more expensive.

So the carry direction is SHORT perp / LONG spot. That is also the cheap side:
long spot needs no borrow, only capital.

Which raises the real question, and the one this script exists to answer. Funding
and basis are not two independent quantities -- the funding rate is built from the
perp's premium to the index, so a position collecting elevated funding is by
construction holding a premium that is mean-reverting against it. Measured here:

  1. how long the funding elevation lasts, settlement by settlement
  2. the cash-and-carry conditional on a cascade against the unconditional
     version, over holds from 8 hours to 14 days, net of fees AND the risk-free
     return forgone on tied-up capital
  3. how much of the funding the basis move takes back -- the identity, quantified
  4. whether triggering on the funding/basis signal itself, rather than on the
     cascade, does any better

Costs, stated once: 3.4bps perp round trip + 2.0bps spot round trip = 5.4bps for
the pair at VIP taker, plus 4% annualized risk-free forgone on the full notional
(1.096bps/day), which core/fees.py:net_carry_bps_per_day treats as the genuine
cost of parking a hedged book. No borrow: the short leg is the perp.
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
c = Console(width=200, file=open(f"{S}/fund2.txt", "w"))
BAR_MS = 300_000
PAIR_FEES, RF_BPS_DAY = 5.4, 0.04 / 365.0 * 1e4

p = pd.read_parquet(f"{R}/store/panel_BTCUSDT_5min_2020-09-01_2026-12-04.parquet")
p = p.sort_values("ts_ms").reset_index(drop=True)
p["dt"] = pd.to_datetime(p.ts_ms, unit="ms", utc=True)
p["day"] = p.dt.dt.date.astype(str)
TS = p.ts_ms.to_numpy()
f = pd.read_parquet(f"{S}/funding_raw.parquet").sort_values("ts_ms").reset_index(drop=True)
FTS, FRATE = f.ts_ms.to_numpy(), f.funding_rate.to_numpy()
FCUM = np.concatenate([[0.0], np.cumsum(FRATE)])
YRS = (p.dt.max() - p.dt.min()).days / 365.25


def fwd_funding_bps(ts, hours):
    lo = np.searchsorted(FTS, ts, side="right")
    hi = np.searchsorted(FTS, ts + int(hours * 3_600_000), side="right")
    return (FCUM[hi] - FCUM[lo]) * 1e4


def nth_settlement_bps(ts, n):
    """Rate of the n-th settlement strictly after t (1-indexed), in bps."""
    lo = np.searchsorted(FTS, ts, side="right") + (n - 1)
    ok = lo < len(FRATE)
    out = np.full(len(ts), np.nan)
    out[ok] = FRATE[lo[ok]] * 1e4
    return out


def at_offset(idx, hours, col):
    want = TS[idx] + int(hours * 3_600_000)
    pos = np.searchsorted(TS, want, side="left")
    good = pos < len(TS)
    out = np.full(len(idx), np.nan)
    hit = np.zeros(len(idx), bool)
    hit[good] = np.abs(TS[pos[good]] - want[good]) <= BAR_MS
    out[hit] = p[col].to_numpy()[pos[hit]]
    return out


def decluster(mask, gap=12):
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


base = np.arange(0, len(p), 12)
EV = {"baseline (all hours)": base}
for d in (-0.03, -0.05):
    EV[f"after a {d*100:.0f}% hour"] = decluster(
        (p.ret_1h <= d).to_numpy() & np.isfinite(p.ret_1h.to_numpy()))

# ------------------------------------------- 1. how long does the elevation last?
t1 = Table(title="1. Funding elevation decays over about three days "
                 "(bps PAID by a long, i.e. earned by the carry)", title_style="")
for col in ("state", *[f"#{n}" for n in range(1, 10)], "sum 1-9 (3 days)"):
    t1.add_column(col, justify="right" if col != "state" else "left")
for lab, idx in EV.items():
    vals = [np.nanmean(nth_settlement_bps(TS[idx], n)) for n in range(1, 10)]
    t1.add_row(lab, *[f"{v:+.2f}" for v in vals], f"{np.nansum(vals):+.2f}")
c.print(t1)
c.print("[dim]Each column is one 8-hour settlement after the trigger. The elevation is "
        "front-loaded and largely gone by the third day, which is what bounds the "
        "useful hold.[/dim]\n")

# ------------------------- 2. cash-and-carry: conditional vs always-on, fully costed
HOLDS = (8, 24, 72, 168, 336)
t2 = Table(title="2. Cash-and-carry (SHORT perp / LONG spot): does the cascade "
                 "trigger beat holding it always?", title_style="")
for col in ("state", "hold", "events", "funding earned", "basis move cost",
            "fees", "risk-free forgone", "NET bps", "95% CI", "% up",
            "worst", "NET bps/yr if always re-entered"):
    t2.add_column(col, justify="right" if col != "state" else "left")
keep = {}
for lab, idx in EV.items():
    for h in HOLDS:
        fund = fwd_funding_bps(TS[idx], h)                 # short perp EARNS this
        dbas = at_offset(idx, h, "basis_bps") - p.basis_bps.to_numpy()[idx]
        rf = RF_BPS_DAY * h / 24.0
        net = fund - dbas - PAIR_FEES - rf                 # short perp loses if basis rises
        m, lo, hi = boot(net, p.day.to_numpy()[idx])
        n_ok = int(np.isfinite(net).sum())
        keep[(lab, h)] = (m, lo, hi, n_ok)
        cyc = 365 * 24 / h                                  # back-to-back holds a year
        t2.add_row(lab, f"{h}h", f"{n_ok:,}", f"{np.nanmean(fund):+.2f}",
                   f"{-np.nanmean(dbas):+.2f}", f"-{PAIR_FEES:.1f}", f"-{rf:.2f}",
                   f"[{'green' if m > 0 else 'red'}]{m:+.2f}[/]",
                   f"{lo:+.2f} .. {hi:+.2f}", f"{np.nanmean(net > 0)*100:.0f}%",
                   f"{np.nanmin(net):+.0f}", f"{m*cyc:+,.0f}")
c.print(t2)
c.print("[dim]The last column annualises ONE position held back-to-back all year, "
        "which only the baseline row can actually do -- a cascade row cannot be "
        "re-entered more often than cascades happen, so for those it is an upper "
        "bound on nothing and is shown only to compare like with like.[/dim]\n")

# -------------------------------------------- 3. the identity, quantified
t3 = Table(title="3. How much of the elevated funding does the basis take back?",
           title_style="")
for col in ("state", "hold", "funding earned", "basis gives back", "share given back",
            "corr(funding, basis move)", "gross after basis", "covers the 5.4bps fee?"):
    t3.add_column(col, justify="right" if col != "state" else "left")
for lab, idx in EV.items():
    for h in (24, 72, 168):
        fund = fwd_funding_bps(TS[idx], h)
        dbas = at_offset(idx, h, "basis_bps") - p.basis_bps.to_numpy()[idx]
        ok = np.isfinite(fund) & np.isfinite(dbas)
        gross = np.nanmean(fund[ok]) - np.nanmean(dbas[ok])
        share = np.nanmean(dbas[ok]) / np.nanmean(fund[ok]) if np.nanmean(fund[ok]) else np.nan
        rho = float(np.corrcoef(fund[ok], dbas[ok])[0, 1]) if ok.sum() > 8 else np.nan
        t3.add_row(lab, f"{h}h", f"{np.nanmean(fund[ok]):+.2f}",
                   f"{-np.nanmean(dbas[ok]):+.2f}", f"{share*100:.0f}%",
                   f"{rho:+.3f}", f"{gross:+.2f}",
                   "[green]yes[/green]" if gross > PAIR_FEES else "[red]no[/red]")
c.print(t3)

# ------------------------- 4. trigger on the signal itself rather than the cascade
t4 = Table(title="4. Trigger on the funding/basis signal instead of the cascade",
           title_style="")
for col in ("trigger", "hold", "events", "funding earned", "basis move cost",
            "NET bps", "95% CI", "% up", "bps/yr"):
    t4.add_column(col, justify="right" if col != "trigger" else "left")
fa = p.funding_ann.to_numpy()
bz = p.basis_z.to_numpy()
TRIGS = [("funding_ann > 30%", fa > 0.30), ("funding_ann > 50%", fa > 0.50),
         ("funding_ann > 100%", fa > 1.00), ("basis_z < -2", bz < -2.0),
         ("basis_z < -3", bz < -3.0)]
for lab, m in TRIGS:
    idx = decluster(m & np.isfinite(fa) & np.isfinite(bz))
    if len(idx) < 10:
        continue
    for h in (24, 72):
        fund = fwd_funding_bps(TS[idx], h)
        dbas = at_offset(idx, h, "basis_bps") - p.basis_bps.to_numpy()[idx]
        rf = RF_BPS_DAY * h / 24.0
        net = fund - dbas - PAIR_FEES - rf
        mm, lo, hi = boot(net, p.day.to_numpy()[idx])
        n_ok = int(np.isfinite(net).sum())
        t4.add_row(lab, f"{h}h", f"{n_ok:,}", f"{np.nanmean(fund):+.2f}",
                   f"{-np.nanmean(dbas):+.2f}",
                   f"[{'green' if mm > 0 else 'red'}]{mm:+.2f}[/]",
                   f"{lo:+.2f} .. {hi:+.2f}", f"{np.nanmean(net > 0)*100:.0f}%",
                   f"{mm * n_ok / YRS:+,.0f}")
c.print(t4)
c.print("[dim]These triggers fire on the carry's own signal, so they are not limited "
        "to cascade days and can be re-entered as often as the condition occurs. "
        "bps/yr uses the measured event rate over 6.3 years.[/dim]")
c.file.close()
print(open(f"{S}/fund2.txt").read())
