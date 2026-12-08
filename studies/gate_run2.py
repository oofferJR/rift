"""Price the deployment gate on the cached out-of-sample predictions."""
import sys, time
sys.path.insert(0, "/Users/jay/Library/Application Support/Claude/scratch-workspaces/291f9f49-51f9-4a94-8c58-d80c44eb33e4/6636ae68-ebff-4676-b47f-d7075ab0ffe4/scratch-2026-12-06-893ccc/rift")
import numpy as np, pandas as pd
from rich.console import Console
from signal.gate import (ArmPolicy, GateEconomics, HandVeto, apply_veto,
                         print_gate, walk_forward_gate)
from signal.levels import HandLevels

SCRATCH = "/private/tmp/claude-501/s/166282999828/scratchpad"
PANEL = ("/Users/jay/Library/Application Support/Claude/scratch-workspaces/"
         "291f9f49-51f9-4a94-8c58-d80c44eb33e4/6636ae68-ebff-4676-b47f-d7075ab0ffe4/"
         "scratch-2026-12-06-893ccc/rift/store/"
         "panel_BTCUSDT_5min_2020-09-01_2026-12-04.parquet")
c, t0 = Console(width=150), time.time()

p = pd.read_parquet(PANEL)
oos = pd.read_parquet(f"{SCRATCH}/gate_oos.parquet")
oos.attrs["label"] = "cascade_abs_60m_0.005"
print(f"panel {len(p):,} bars / {p['day'].nunique()} days | oos {len(oos):,} rows, "
      f"{oos['fold'].nunique()} folds, {int(oos['y'].sum()):,} positive bars", flush=True)

POLICY = ArmPolicy(arm_q=0.99, min_dwell_bars=12, warmup_bars=2)
# hurdle: the CRISIS-regime row in the README made +$7,160 on a cascade day;
# against $1M of parked notional that is 71.6bps per caught episode.
HURDLE = 71.6
CASES = [("perp-hedge rail, average funding", 3.00, 6.47),
         ("perp-hedge rail, 5%/yr opportunity cost only", 1.37, 6.47),
         ("perp-hedge rail, stressed funding", 8.00, 6.47),
         ("on-chain BTC rail, average funding", 3.00, 55.29)]

central = None
for name, carry, arm in CASES:
    c.print(f"\n{'='*112}\n[bold]{name}[/bold]  carry {carry}bps/day, arm {arm}bps/cycle\n{'='*112}")
    econ = GateEconomics(carry_bps_per_day=carry, arm_cost_bps=arm)
    st = walk_forward_gate(oos, econ, POLICY, min_gap_bars=12, select_days=120)
    st = apply_veto(st, p, HandVeto(HandLevels([]), max_dist_sig=1.0))
    print_gate(st, hurdle_bps=HURDLE)
    if central is None:
        central = st
    print(f"[elapsed {time.time()-t0:,.0f}s]", flush=True)

need, base = central.chosen.breakeven_bps, central.baseline.breakeven_bps
c.print("\n[bold]dollar translation (central case)[/bold]")
c.print(f"  gated breakeven {need:,.0f}bps/episode, always-armed {base:,.0f}bps/episode")
for pnl, lbl in ((7_160.0, "CRISIS regime, 697 attempts @ +9.96bps"),
                 (12_237.0, "5ms latency best case, 704 attempts @ +15.46bps")):
    c.print(f"  an episode worth ${pnl:,.0f} ({lbl}) supports parked notional up to")
    c.print(f"      ${pnl/(need*1e-4):>14,.0f} gated   vs   ${pnl/(base*1e-4):>12,.0f} always armed")
c.print(f"\nelapsed {time.time()-t0:,.0f}s")
