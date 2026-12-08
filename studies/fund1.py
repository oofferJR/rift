"""Funding after a cascade: is the forced-flow thesis available delta-neutral?

Every survivor in this repo gets paid for absorbing forced flow, and the cleanest
of them -- buy the crash -- pays +71bps an occasion but carries a -495bps
directional tail because it is an outright long. A perp has a second, separate
channel onto the same flow: when longs are liquidated, the forced selling lands on
the PERP, so the perp trades at a discount to spot and funding turns negative.
Long perp against short spot collects both without taking a side.

What is measured, in order:

  1. the funding path after a cascade, against the unconditional baseline. Funding
     on BTC is positive 86.2% of settlements averaging +2.98bps/day (core/fees.py),
     so "negative funding" is genuinely abnormal rather than a coin flip.
  2. the BASIS path and its half-life. This decides whether the trade is a slow
     edge or the millisecond race that killed the cross-venue version.
  3. the delta-neutral P&L: funding received + basis convergence, less four fills
     and the cost of borrowing spot to short it.
  4. whether it is INDEPENDENT of the reversal trade, since both fire on the same
     trigger. If the two are the same edge in different wrappers, running both is
     leverage rather than diversification -- the mistake CONTRACT 35 already
     caught once.

Conventions read out of the code rather than assumed:
  * `basis_bps = (perp/spot - 1) * 1e4`, so POSITIVE means perp above spot
    (data/panel.py:90). Long perp / short spot therefore gains when basis RISES.
  * `funding_rate` in the panel is merge_asof BACKWARD onto realized settlements,
    i.e. the rate already paid at the last settlement. It is point-in-time and
    useless for forward funding, so forward funding is summed from the settlement
    series itself over (t, t+H].
  * the interval is a constant 8h across all 6,846 settlements with no gaps, so
    three settlements a day is exact, not an approximation.
  * a LONG perp PAYS funding when the rate is positive, hence the minus sign.
"""
import warnings; warnings.filterwarnings("ignore")
import sys
import numpy as np, pandas as pd
from loguru import logger
from rich.console import Console
from rich.table import Table
logger.remove(); logger.add(sys.stderr, level="ERROR")

S = "/private/tmp/claude-501/s/166282999828/scratchpad"
R = "/Users/jay/Library/Application Support/Claude/scratch-workspaces/291f9f49-51f9-4a94-8c58-d80c44eb33e4/6636ae68-ebff-4676-b47f-d7075ab0ffe4/scratch-2026-12-06-893ccc/rift"
c = Console(width=200, file=open(f"{S}/fund1.txt", "w"))
BAR_MS = 300_000

p = pd.read_parquet(f"{R}/store/panel_BTCUSDT_5min_2020-09-01_2026-12-04.parquet")
p = p.sort_values("ts_ms").reset_index(drop=True)
p["dt"] = pd.to_datetime(p.ts_ms, unit="ms", utc=True)
p["day"] = p.dt.dt.date.astype(str)
f = pd.read_parquet(f"{S}/funding_raw.parquet").sort_values("ts_ms").reset_index(drop=True)
FTS, FRATE = f.ts_ms.to_numpy(), f.funding_rate.to_numpy()
FCUM = np.concatenate([[0.0], np.cumsum(FRATE)])
YRS = (p.dt.max() - p.dt.min()).days / 365.25
print(f"{len(p):,} bars {p.dt.min():%Y-%m}->{p.dt.max():%Y-%m} ({YRS:.1f}y), "
      f"{len(f):,} settlements", flush=True)


def fwd_funding_bps(ts_ms, hours):
    """Sum of rates SETTLING in (t, t+H], in bps. Strictly forward of t."""
    lo = np.searchsorted(FTS, ts_ms, side="right")
    hi = np.searchsorted(FTS, ts_ms + int(hours * 3_600_000), side="right")
    return (FCUM[hi] - FCUM[lo]) * 1e4


def at_offset(idx, hours, col):
    """Value of `col` exactly `hours` later, NaN if that bar is missing.

    Row arithmetic would silently cross an outage and invent a convergence, so
    the exit is located by TIMESTAMP and verified to land on the bar expected.
    """
    want = p.ts_ms.to_numpy()[idx] + int(hours * 3_600_000)
    pos = np.searchsorted(p.ts_ms.to_numpy(), want, side="left")
    ok = (pos < len(p)) & (np.abs(p.ts_ms.to_numpy()[np.minimum(pos, len(p)-1)] - want) <= BAR_MS)
    out = np.full(len(idx), np.nan)
    out[ok] = p[col].to_numpy()[pos[ok]]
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


HOURS = (8, 24, 72)
ts_all = p.ts_ms.to_numpy()

# ------------------------------------------------- 1. the funding path, conditional
t1 = Table(title="1. Funding after a cascade, against the unconditional baseline "
                 "(bps RECEIVED by a long perp)", title_style="")
for col in ("state", "events", *[f"{h}h funding" for h in HOURS],
            "95% CI (24h)", "% of events paid", "entry funding (ann)",
            "entry basis bps"):
    t1.add_column(col, justify="right" if col != "state" else "left")

base_idx = np.arange(0, len(p), 12)          # every hour, to decorrelate
states = [("all bars (baseline)", base_idx)]
for drop in (-0.03, -0.05, -0.07):
    m = (p.ret_1h <= drop).to_numpy() & np.isfinite(p.ret_1h.to_numpy())
    states.append((f"after a {drop*100:.0f}% hour", decluster(m)))

rows = {}
for lab, idx in states:
    recv = {h: -fwd_funding_bps(ts_all[idx], h) for h in HOURS}
    m24, lo24, hi24 = boot(recv[24], p.day.to_numpy()[idx])
    rows[lab] = dict(idx=idx, recv=recv)
    t1.add_row(lab, f"{len(idx):,}",
               *[f"{np.nanmean(recv[h]):+.2f}" for h in HOURS],
               f"{lo24:+.2f} .. {hi24:+.2f}",
               f"{(recv[24] > 0).mean()*100:.0f}%",
               f"{np.nanmean(p.funding_ann.to_numpy()[idx])*100:+.1f}%",
               f"{np.nanmean(p.basis_bps.to_numpy()[idx]):+.1f}")
c.print(t1)
c.print("[dim]A long perp RECEIVES when funding is negative. Baseline funding is "
        "positive 86.2% of settlements (+2.98bps/day), so a long perp normally PAYS "
        "-- a positive number in this table is the abnormality being hunted.[/dim]\n")

# --------------------------------------------- 2. the basis path and its half-life
t2 = Table(title="2. Basis path after a cascade: how long does the dislocation last?",
           title_style="")
OFFS = (0.0, 0.0833, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 24.0)
for col in ("state", *[("entry" if o == 0 else f"+{o*60:.0f}m" if o < 1 else f"+{o:.0f}h")
                       for o in OFFS]):
    t2.add_column(col, justify="right" if col != "state" else "left")
paths = {}
for lab, idx in states:
    vals = [np.nanmean(p.basis_bps.to_numpy()[idx] if o == 0 else at_offset(idx, o, "basis_bps"))
            for o in OFFS]
    paths[lab] = vals
    t2.add_row(lab, *[f"{v:+.1f}" for v in vals])
c.print(t2)
for lab in [s[0] for s in states[1:]]:
    v = np.array(paths[lab]); b = np.array(paths["all bars (baseline)"])
    dev = v - b                                # deviation from the normal basis level
    if dev[0] == 0:
        continue
    half = next((f"{OFFS[i]*60:.0f} min" for i in range(len(OFFS))
                 if abs(dev[i]) <= abs(dev[0]) / 2), ">24h")
    c.print(f"[dim]{lab}: basis starts {dev[0]:+.1f}bps away from normal; "
            f"half of that is gone within [bold]{half}[/bold].[/dim]")

# ------------------------------------- 3. the delta-neutral trade, costed honestly
PERP_RT, SPOT_RT = 3.4, 2.0            # bps per round trip, VIP taker
t3 = Table(title="3. Long perp / short spot, entered on the drop: funding + basis, "
                 "net of four fills and spot borrow", title_style="")
for col in ("trigger", "hold", "events", "funding bps", "basis move bps",
            "gross bps", "fees bps", "borrow bps", "NET bps", "95% CI", "% up",
            "worst", "bps/yr"):
    t3.add_column(col, justify="right" if col != "trigger" else "left")
res = []
for drop in (-0.03, -0.05, -0.07):
    lab = f"after a {drop*100:.0f}% hour"
    idx = rows[lab]["idx"]
    for h in HOURS:
        fund = -fwd_funding_bps(ts_all[idx], h)
        dbas = at_offset(idx, h, "basis_bps") - p.basis_bps.to_numpy()[idx]
        fees = PERP_RT + SPOT_RT
        borrow = 0.10 / 365.0 / 24.0 * h * 1e4      # 10% annualized on the short leg
        net = fund + dbas - fees - borrow
        m, lo, hi = boot(net, p.day.to_numpy()[idx])
        n_ok = int(np.isfinite(net).sum())
        res.append(dict(drop=drop, h=h, n=n_ok, net=m, lo=lo, hi=hi))
        t3.add_row(f"{drop*100:.0f}%", f"{h}h", f"{n_ok:,}",
                   f"{np.nanmean(fund):+.2f}", f"{np.nanmean(dbas):+.2f}",
                   f"{np.nanmean(fund + dbas):+.2f}", f"-{fees:.1f}",
                   f"-{borrow:.2f}",
                   f"[{'green' if m > 0 else 'red'}]{m:+.2f}[/]",
                   f"{lo:+.2f} .. {hi:+.2f}",
                   f"{np.nanmean(net > 0)*100:.0f}%", f"{np.nanmin(net):+.0f}",
                   f"{m * n_ok / YRS:+,.0f}")
c.print(t3)
c.print(f"[dim]Fees: {PERP_RT}bps perp round trip + {SPOT_RT}bps spot round trip = "
        f"{PERP_RT+SPOT_RT}bps for the pair, VIP taker. Borrow: 10% annualized on the "
        f"short spot leg only. Delta-neutral, so the -495bps directional tail of the "
        f"outright reversal trade is absent BY CONSTRUCTION -- what remains is basis "
        f"risk, which is what the 'worst' column shows.[/dim]\n")
pd.DataFrame(res).to_csv(f"{S}/fund_net.csv", index=False)

# --------------------------------- 4. is this the reversal trade in another wrapper?
t4 = Table(title="4. Independence from the outright reversal trade (same trigger, "
                 "same events)", title_style="")
for col in ("trigger", "hold", "events", "funding trade bps", "reversal trade bps",
            "correlation", "n_eff of the pair", "verdict"):
    t4.add_column(col, justify="right" if col not in ("trigger", "verdict") else "left")
for drop in (-0.03, -0.05, -0.07):
    idx = rows[f"after a {drop*100:.0f}% hour"]["idx"]
    for h in (8, 24):
        fund = -fwd_funding_bps(ts_all[idx], h)
        dbas = at_offset(idx, h, "basis_bps") - p.basis_bps.to_numpy()[idx]
        fn = fund + dbas - (PERP_RT + SPOT_RT) - 0.10/365/24*h*1e4
        # the outright trade on the same clock, for a like-for-like comparison
        rv = (np.log(at_offset(idx, h, "perp") / p.perp.to_numpy()[idx]) * 1e4) - PERP_RT
        ok = np.isfinite(fn) & np.isfinite(rv)
        if ok.sum() < 8:
            continue
        rho = float(np.corrcoef(fn[ok], rv[ok])[0, 1])
        n_eff = 2.0 / (1.0 + rho)
        t4.add_row(f"{drop*100:.0f}%", f"{h}h", f"{ok.sum():,}",
                   f"{fn[ok].mean():+.1f}", f"{rv[ok].mean():+.1f}",
                   f"[bold]{rho:+.3f}[/bold]", f"{n_eff:.2f}",
                   "[green]largely independent[/green]" if abs(rho) < 0.3
                   else ("[yellow]partly the same flow[/yellow]" if abs(rho) < 0.6
                         else "[red]the same edge twice[/red]"))
c.print(t4)
c.print("[dim]n_eff = 2/(1+rho) is the number of independent bets the pair is worth. "
        "At rho=0 the two trades are genuinely additive; at rho=1 running both is "
        "double size on one idea. The reversal column is the outright perp held to the "
        "SAME horizon as the funding trade, not the 1h hold of CONTRACT 33, so these "
        "two numbers are comparable to each other rather than to that invariant.[/dim]")
c.file.close()
print(open(f"{S}/fund1.txt").read())
