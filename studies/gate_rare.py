"""Does the gate pay once the event is actually rare?

The score was fit on a 0.5%/60min label, which fires on 2,483 distinct episodes
in 2,220 days -- more than once a day. Nothing that common is worth a funding
decision. The score is still a RANKING of bars by cascade risk, so it can be
priced against a rarer episode set without refitting: what changes is which
events are worth money, not the model.
"""
import sys, time
sys.path.insert(0, "/Users/jay/Library/Application Support/Claude/scratch-workspaces/291f9f49-51f9-4a94-8c58-d80c44eb33e4/6636ae68-ebff-4676-b47f-d7075ab0ffe4/scratch-2026-12-06-893ccc/rift")
import numpy as np, pandas as pd
from rich.console import Console
from core.logit import auc, lift_at
from signal.cascade import label_cascade
from signal.gate import (ArmPolicy, GateEconomics, HandVeto, apply_veto,
                         episode_starts, print_gate, walk_forward_gate)
from signal.levels import HandLevels

SCRATCH = "/private/tmp/claude-501/s/166282999828/scratchpad"
PANEL = ("/Users/jay/Library/Application Support/Claude/scratch-workspaces/"
         "291f9f49-51f9-4a94-8c58-d80c44eb33e4/6636ae68-ebff-4676-b47f-d7075ab0ffe4/"
         "scratch-2026-12-06-893ccc/rift/store/"
         "panel_BTCUSDT_5min_2020-09-01_2026-12-04.parquet")
c, t0 = Console(width=150), time.time()
p = pd.read_parquet(PANEL)
oos = pd.read_parquet(f"{SCRATCH}/gate_oos.parquet")
POLICY = ArmPolicy(arm_q=0.99, min_dwell_bars=12, warmup_bars=2)
ECON = GateEconomics(carry_bps_per_day=3.00, arm_cost_bps=6.47)
HURDLE = 71.6

c.print("[bold]how rare is the event, and does the 0.5%-trained score still rank it?[/bold]")
rows = []
for thr, hz in [(0.005, 60), (0.02, 60), (0.03, 60), (0.05, 60), (0.05, 240)]:
    y = label_cascade(p, horizon_min=hz, threshold=thr, kind="abs")
    al = pd.Series(y.to_numpy(dtype=float), index=p["ts_ms"].to_numpy()).reindex(
        oos["ts_ms"].to_numpy()).to_numpy()
    ok = np.isfinite(al)
    eps = episode_starts(np.nan_to_num(al), 12)
    rows.append({"threshold": f"{thr*100:g}%", "horizon": f"{hz}min",
                 "pos_bars": int(np.nansum(al)), "episodes": len(eps),
                 "days_per_episode": 2219.9 / max(1, len(eps)),
                 "auc": auc(al[ok], oos["p"].to_numpy()[ok]),
                 "lift1": lift_at(al[ok], oos["p"].to_numpy()[ok], 0.01)})
t = pd.DataFrame(rows)
c.print(t.to_string(index=False, float_format=lambda v: f"{v:,.3f}"))

for thr, hz in [(0.02, 60), (0.05, 60), (0.05, 240)]:
    y = label_cascade(p, horizon_min=hz, threshold=thr, kind="abs")
    al = pd.Series(y.to_numpy(dtype=float), index=p["ts_ms"].to_numpy()).reindex(
        oos["ts_ms"].to_numpy()).to_numpy()
    o = oos.copy()
    o["y"] = np.nan_to_num(al, nan=0.0)
    o.attrs["label"] = f"episodes at {thr*100:g}% / {hz}min (score fit on 0.5%/60min)"
    c.print(f"\n{'='*112}")
    st = walk_forward_gate(o, ECON, POLICY, min_gap_bars=12, select_days=120)
    st = apply_veto(st, p, HandVeto(HandLevels([]), max_dist_sig=1.0))
    print_gate(st, hurdle_bps=HURDLE)
    need, base = st.chosen.breakeven_bps, st.baseline.breakeven_bps
    for pnl in (7_160.0, 12_237.0):
        c.print(f"  an episode worth ${pnl:,.0f} supports ${pnl/(need*1e-4):,.0f} parked "
                f"gated vs ${pnl/(base*1e-4):,.0f} always armed")
    print(f"[elapsed {time.time()-t0:,.0f}s]", flush=True)
c.print(f"\nelapsed {time.time()-t0:,.0f}s")
