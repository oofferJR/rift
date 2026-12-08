"""The latency sweep, priced: capture per day against carry per day.

Reads the fills dumped by lat_sweep.py and, for each (fee tier, round-trip
latency), computes the capture the permanently-armed book would have taken on
the 78 cascade episodes -- summed over [move_bar, move_bar+60min], the anchor
CONTRACT 24 forces -- then divides by the 2,286 days you had to stay armed to
get them, and compares that against measured net carry.

Breakeven is the latency at which capture/day exceeds the carry/day cost. The
carry band comes from carry.py: a hedged book runs between +1.58bps/day (credit,
full-history funding, no opportunity cost) and -0.78bps/day (cost, 2026 funding,
5% risk-free). The unhedged book runs to -1.37.
"""
import sys, pathlib
RIFT = ("/Users/jay/Library/Application Support/Claude/scratch-workspaces/"
        "291f9f49-51f9-4a94-8c58-d80c44eb33e4/6636ae68-ebff-4676-b47f-d7075ab0ffe4/"
        "scratch-2026-12-06-893ccc/rift")
sys.path.insert(0, RIFT)
import numpy as np, pandas as pd
from rich.console import Console
from rich.table import Table

SCRATCH = pathlib.Path("/private/tmp/claude-501/s/166282999828/scratchpad")
MIN, HOUR = 60_000, 3_600_000
N_DAYS = 2_286
c = Console(width=122)

f = pd.read_parquet(SCRATCH / "lat_fills.parquet")
cap = pd.read_csv(SCRATCH / "capture_z3.csv").set_index("ts_ms")["parked_usd"]
# CONTRACT 24: the move sits exactly one hour after the declustered label bar
f["move_ts"] = f["ep_ts"] + HOUR
win = f[(f["ts_ms"] >= f["move_ts"]) & (f["ts_ms"] <= f["move_ts"] + HOUR)].copy()
win["parked"] = win["ep_ts"].map(cap)
win = win.dropna(subset=["parked"])
win["bps"] = 1e4 * win["realized_usd"] / win["parked"]

per_ep = (win.groupby(["tier", "total_ms", "ep_ts"])
             .agg(bps=("bps", "sum"), attempts=("realized_usd", "size"),
                  filled=("both_filled", "sum"), legged=("legged", "sum"),
                  nofill=("no_fill", "sum")).reset_index())

c.rule("[bold]capture vs latency: does being faster actually pay[/bold]")
c.print(f"{f['ep_ts'].nunique()} episodes x {f['total_ms'].nunique()} latencies x "
        f"{f['tier'].nunique()} tiers, grid_ms=50, 3-sigma deviation filter, "
        f"cooldown = 2x round trip")
c.print("[dim]rungs at 10 and 25ms sit inside one 50ms alignment cell, so they are not "
        "separable from\n50ms -- reported to show the curve flattening, not as distinct "
        "measurements.[/dim]\n")

for tier in ("vip", "prop"):
    g = per_ep[per_ep["tier"] == tier]
    if g.empty:
        continue
    t = Table(title=f"fee tier = {tier}   (capture summed over the move hour, "
                    f"bps of parked notional)")
    for col in ("round trip", "episodes", "total bps", "mean", "median", "% neg",
                "bps / armed day", "fill %", "legged %"):
        t.add_column(col, justify="right" if col != "round trip" else "left")
    for tot, h in g.groupby("total_ms"):
        att = h["attempts"].sum()
        per_day = h["bps"].sum() / N_DAYS
        t.add_row(f"{tot:,.0f} ms", f"{len(h)}", f"{h['bps'].sum():,.0f}",
                  f"{h['bps'].mean():,.2f}", f"{h['bps'].median():,.2f}",
                  f"{(h['bps'] < 0).mean():.0%}",
                  f"[bold]{per_day:,.2f}[/bold]",
                  f"{100*h['filled'].sum()/att:.0f}%" if att else "-",
                  f"{100*h['legged'].sum()/att:.0f}%" if att else "-")
    c.print(t)

# ---- the breakeven table ----------------------------------------------------
CARRY = [("hedged, full-history funding, rf 4%", +0.49),
         ("hedged, full-history median, rf 4%", +0.16),
         ("hedged, 2026 funding, rf 4%", -0.50),
         ("hedged, 2026 funding, rf 5%", -0.78),
         ("UNHEDGED, rf 4%", -1.10)]
c.print()
c.rule("[bold]does it clear[/bold]")
t2 = Table(title="capture per armed day minus carry per armed day, bps of parked notional")
t2.add_column("carry regime", justify="left")
for tier in ("vip", "prop"):
    for tot in (50.0, 200.0, 800.0):
        t2.add_column(f"{tier} {tot:,.0f}ms", justify="right")
for name, carry in CARRY:
    cells = []
    for tier in ("vip", "prop"):
        for tot in (50.0, 200.0, 800.0):
            h = per_ep[(per_ep["tier"] == tier) & (per_ep["total_ms"] == tot)]
            if h.empty:
                cells.append("-"); continue
            net = h["bps"].sum() / N_DAYS + carry
            cells.append(f"[{'green' if net > 0 else 'red'}]{net:+.2f}[/]")
    t2.add_row(name, *cells)
c.print(t2)
c.print("\n[dim]carry is signed: +0.49 means the hedged book EARNS 0.49bps/day, so it adds "
        "to capture.\nA cell is the net bps per armed day on the whole parked book.[/dim]")

# ---- concentration, again, because it decides whether any of this is bankable
best = per_ep[(per_ep["tier"] == "vip") & (per_ep["total_ms"] == 50.0)]
if not best.empty:
    s = best["bps"].sort_values(ascending=False)
    c.print(f"\n[bold]concentration at vip/50ms[/bold]: top 1 = "
            f"{100*s.head(1).sum()/s.sum():.0f}%, top 3 = {100*s.head(3).sum()/s.sum():.0f}%, "
            f"top 10 = {100*s.head(10).sum()/s.sum():.0f}% of the total; "
            f"{(s < 0).sum()} of {len(s)} episodes lose")
    boot = np.array([np.random.default_rng(i).choice(s.to_numpy(), len(s), replace=True).sum()
                     / N_DAYS for i in range(4000)])
    c.print(f"  bps/armed day 95% CI, resampled over episodes: "
            f"[bold]{np.percentile(boot,2.5):+.2f} to {np.percentile(boot,97.5):+.2f}[/bold]")
per_ep.to_csv(SCRATCH / "lat_per_episode.csv", index=False)
print("\nDONE")
