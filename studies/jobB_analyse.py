"""Job B read-out: does it clear in the current regime, at a fixed threshold?

Everything here is at the 1% move threshold in BOTH eras, so the era comparison
is a regime comparison and not an artifact of the threshold I chose. Capture is
per episode over [move_bar, move_bar+60min], vip fees, 3-sigma deviation filter,
bps of parked notional.

The number that decides it is bps per ARMED day: capture summed over an era's
episodes divided by every day in that era, because a permanently-armed book pays
carry on all of them. Then net against measured carry via
`core.fees.net_carry_bps_per_day`.
"""
import sys, pathlib
RIFT = ("/Users/jay/Library/Application Support/Claude/scratch-workspaces/"
        "291f9f49-51f9-4a94-8c58-d80c44eb33e4/6636ae68-ebff-4676-b47f-d7075ab0ffe4/"
        "scratch-2026-12-06-893ccc/rift")
sys.path.insert(0, RIFT)
import numpy as np, pandas as pd
from rich.console import Console
from rich.table import Table
from core.fees import net_carry_bps_per_day

SCRATCH = pathlib.Path("/private/tmp/claude-501/s/166282999828/scratchpad")
c = Console(width=122)

r = pd.read_csv(SCRATCH / "jobB_episodes.csv")
panel = pd.read_parquet(f"{RIFT}/store/panel_BTCUSDT_5min_2020-09-01_2026-12-04.parquet",
                        columns=["dt"])
panel["day"] = panel["dt"].dt.normalize()
panel["era"] = np.where(panel["dt"].dt.year >= 2024, "2024+", "pre-2024")
ERA_DAYS = panel.groupby("era")["day"].nunique().to_dict()
c.print(f"era lengths: " + ", ".join(f"{k} = {v:,} days" for k, v in ERA_DAYS.items()))

# carry: hedged, full-history funding, 4% risk-free -- the central case
CARRY = net_carry_bps_per_day(0.10874, risk_free_ann=0.04)
CARRY_WORST = net_carry_bps_per_day(0.10874, risk_free_ann=0.04, hedged=False)
c.print(f"carry used: central [bold]{CARRY:+.2f}[/bold]bps/day (hedged, full-history "
        f"funding, rf 4%), worst [bold]{CARRY_WORST:+.2f}[/bold] (unhedged)\n")

for era in ("pre-2024", "2024+"):
    g = r[r["era"] == era]
    if g.empty:
        continue
    nd = ERA_DAYS[era]
    t = Table(title=f"{era}  ({nd:,} armed days)   1% threshold, vip, 3-sigma filter")
    for col in ("round trip", "episodes", "total bps", "mean", "median", "% neg",
                "bps/armed day", "+carry", "net worst", "fill %"):
        t.add_column(col, justify="right" if col != "round trip" else "left")
    for tot, h in g.groupby("total_ms"):
        tot_bps = h["bps"].sum()
        per_day = tot_bps / nd
        att = h["attempts"].sum()
        net = per_day + CARRY
        netw = per_day + CARRY_WORST
        t.add_row(f"{tot:,.0f} ms", f"{len(h)}", f"{tot_bps:,.0f}",
                  f"{h['bps'].mean():,.2f}", f"{h['bps'].median():,.2f}",
                  f"{(h['bps'] < 0).mean():.0%}", f"[bold]{per_day:,.2f}[/bold]",
                  f"[{'green' if net>0 else 'red'}]{net:+.2f}[/]",
                  f"[{'green' if netw>0 else 'red'}]{netw:+.2f}[/]",
                  f"{100*h['filled'].sum()/att:.0f}%" if att else "-")
    c.print(t)

# ---- the era comparison, threshold held fixed -------------------------------
c.print()
c.rule("[bold]regime decay, at a fixed 1% threshold[/bold]")
t2 = Table(title="bps per armed day by era -- same label, same fees, same filter")
for col in ("round trip", "pre-2024", "2024+", "ratio", "2024+ net (central)",
            "2024+ net (unhedged)"):
    t2.add_column(col, justify="right" if col != "round trip" else "left")
for tot in sorted(r["total_ms"].unique()):
    a = r[(r.era == "pre-2024") & (r.total_ms == tot)]["bps"].sum() / ERA_DAYS["pre-2024"]
    b = r[(r.era == "2024+") & (r.total_ms == tot)]["bps"].sum() / ERA_DAYS["2024+"]
    net, netw = b + CARRY, b + CARRY_WORST
    t2.add_row(f"{tot:,.0f} ms", f"{a:,.2f}", f"{b:,.2f}",
               f"{b/a:.2f}x" if a else "-",
               f"[{'green' if net>0 else 'red'}]{net:+.2f}[/]",
               f"[{'green' if netw>0 else 'red'}]{netw:+.2f}[/]")
c.print(t2)

# ---- concentration and a CI, per era, at the 50ms rung ----------------------
c.print()
for era in ("pre-2024", "2024+"):
    h = r[(r.era == era) & (r.total_ms == 50.0)]
    if h.empty:
        continue
    s = h["bps"].sort_values(ascending=False)
    nd = ERA_DAYS[era]
    boot = np.array([np.random.default_rng(i).choice(s.to_numpy(), len(s), replace=True).sum() / nd
                     for i in range(4000)])
    lo, hi = np.percentile(boot, [2.5, 97.5])
    c.print(f"[bold]{era} @ 50ms[/bold]: {len(s)} episodes, top1 "
            f"{100*s.head(1).sum()/s.sum():.0f}%, top3 {100*s.head(3).sum()/s.sum():.0f}%, "
            f"top10 {100*s.head(10).sum()/s.sum():.0f}%; {(s<0).sum()} lose; "
            f"bps/day CI [bold]{lo:+.2f} to {hi:+.2f}[/bold]  "
            f"-> net CI [bold]{lo+CARRY:+.2f} to {hi+CARRY:+.2f}[/bold]")

# ---- per-year, to see the shape rather than two buckets ---------------------
c.print()
y = (r[r.total_ms == 50.0].groupby("year")
     .agg(episodes=("bps", "size"), total=("bps", "sum"), mean=("bps", "mean"),
          median=("bps", "median"), neg=("bps", lambda s: (s < 0).mean())))
yd = panel.assign(year=panel["dt"].dt.year).groupby("year")["day"].nunique()
y["days"] = yd
y["bps_per_day"] = y["total"] / y["days"]
c.print("[bold]per year at 50ms, 1% threshold[/bold]")
c.print(y.to_string(float_format=lambda v: f"{v:,.2f}"))
print("\nDONE")
