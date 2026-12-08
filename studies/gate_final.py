"""The gate, priced honestly: rare events, no fold-boundary artifact, real dwell.

Churn turned out to dominate the cost, so the two things that drive churn get
swept rather than assumed: how long an arm is held, and how rare the event you
are arming for is.
"""
import sys, time
sys.path.insert(0, "/Users/jay/Library/Application Support/Claude/scratch-workspaces/291f9f49-51f9-4a94-8c58-d80c44eb33e4/6636ae68-ebff-4676-b47f-d7075ab0ffe4/scratch-2026-12-06-893ccc/rift")
import numpy as np, pandas as pd
from rich.console import Console
from signal.cascade import label_cascade
from signal.gate import (ArmPolicy, GateEconomics, HandVeto, apply_veto,
                         print_gate, walk_forward_gate)
from signal.levels import HandLevels

SCRATCH = "/private/tmp/claude-501/s/166282999828/scratchpad"
PANEL = ("/Users/jay/Library/Application Support/Claude/scratch-workspaces/"
         "291f9f49-51f9-4a94-8c58-d80c44eb33e4/6636ae68-ebff-4676-b47f-d7075ab0ffe4/"
         "scratch-2026-12-06-893ccc/rift/store/"
         "panel_BTCUSDT_5min_2020-09-01_2026-12-04.parquet")
c, t0 = Console(width=160), time.time()
p = pd.read_parquet(PANEL)
oos = pd.read_parquet(f"{SCRATCH}/gate_oos.parquet")
ECON = GateEconomics(carry_bps_per_day=3.00, arm_cost_bps=6.47)
HURDLE = 71.6


def relabel(thr, hz):
    y = label_cascade(p, horizon_min=hz, threshold=thr, kind="abs")
    al = pd.Series(y.to_numpy(dtype=float), index=p["ts_ms"].to_numpy()).reindex(
        oos["ts_ms"].to_numpy()).to_numpy()
    o = oos.copy()
    o["y"] = np.nan_to_num(al, nan=0.0)
    o.attrs["label"] = f"episodes at {thr*100:g}% / {hz}min"
    return o


DWELLS = [(12, "1 hour"), (72, "6 hours"), (288, "1 day"), (864, "3 days"),
          (2016, "1 week")]
rows = []
for thr, hz in [(0.005, 60), (0.02, 60), (0.03, 60)]:
    o = relabel(thr, hz)
    for dwell, lbl in DWELLS:
        pol = ArmPolicy(arm_q=0.99, min_dwell_bars=dwell, warmup_bars=2)
        st = walk_forward_gate(o, ECON, pol, min_gap_bars=12, select_days=120)
        rows.append({"event": f"{thr*100:g}%/{hz}m", "dwell": lbl,
                     "episodes": st.chosen.n_episodes, "duty": st.chosen.duty,
                     "arms": st.chosen.n_arms, "caught": st.chosen.n_caught,
                     "coverage": st.chosen.coverage,
                     "carry": st.chosen.carry_bps, "churn": st.chosen.cycle_bps,
                     "gated_be": st.chosen.breakeven_bps,
                     "always_be": st.baseline.breakeven_bps,
                     "oracle_be": st.oracle.breakeven_bps,
                     "relief": st.relief})
    print(f"  ...{thr*100:g}% done [{time.time()-t0:,.0f}s]", flush=True)

t = pd.DataFrame(rows)
c.print("\n[bold]does holding the arm longer rescue it? carry 3bps/day, arm 6.47bps/cycle[/bold]")
c.print("[dim]gated_be = what one caught episode must net. always_be = same, standing armed "
        "365 days. oracle_be = best fixed threshold with hindsight.[/dim]")
show = t.copy()
for col in ("duty", "coverage"):
    show[col] = (show[col] * 100).map(lambda v: f"{v:.2f}%")
for col in ("carry", "churn", "gated_be", "always_be", "oracle_be"):
    show[col] = show[col].map(lambda v: "inf" if not np.isfinite(v) else f"{v:,.0f}")
show["relief"] = show["relief"].map(lambda v: "-" if not np.isfinite(v) else f"{v:.2f}x")
c.print(show.to_string(index=False))

best = t[np.isfinite(t["gated_be"])].sort_values("gated_be").head(1)
c.print(f"\n[bold]cheapest deployable schedule found[/bold]")
c.print(best.to_string(index=False, float_format=lambda v: f"{v:,.2f}"))

c.print(f"\n{'='*120}\n[bold]full report for the best dwell at the 2% event[/bold]\n{'='*120}")
o = relabel(0.02, 60)
pol = ArmPolicy(arm_q=0.99, min_dwell_bars=int(
    t[(t["event"] == "2%/60m") & np.isfinite(t["gated_be"])]
    .sort_values("gated_be").iloc[0]["dwell"] == "x") or 288, warmup_bars=2)
best_dwell = dict(DWELLS)
pick = (t[(t["event"] == "2%/60m") & np.isfinite(t["gated_be"])]
        .sort_values("gated_be").iloc[0]["dwell"])
dwell_bars = [b for b, l in DWELLS if l == pick][0]
pol = ArmPolicy(arm_q=0.99, min_dwell_bars=dwell_bars, warmup_bars=2)
st = walk_forward_gate(o, ECON, pol, min_gap_bars=12, select_days=120)
st = apply_veto(st, p, HandVeto(HandLevels([]), max_dist_sig=1.0))
print_gate(st, hurdle_bps=HURDLE)
need, base = st.chosen.breakeven_bps, st.baseline.breakeven_bps
for pnl in (7_160.0, 12_237.0):
    c.print(f"  an episode worth ${pnl:,.0f} supports ${pnl/(need*1e-4):,.0f} parked gated "
            f"vs ${pnl/(base*1e-4):,.0f} always armed")
c.print(f"\nelapsed {time.time()-t0:,.0f}s")
