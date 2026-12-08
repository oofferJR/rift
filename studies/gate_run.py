"""Price the deployment gate on the cached panel, at several cost assumptions.

The walk-forward is the expensive part (~150 folds x 13 features), so the
out-of-sample predictions are cached and every economics variant re-uses them.
"""
import sys, time, pathlib
sys.path.insert(0, "/Users/jay/Library/Application Support/Claude/scratch-workspaces/291f9f49-51f9-4a94-8c58-d80c44eb33e4/6636ae68-ebff-4676-b47f-d7075ab0ffe4/scratch-2026-12-06-893ccc/rift")
import numpy as np, pandas as pd
from rich.console import Console
from data.panel import feature_columns
from signal.cascade import label_cascade, purged_walkforward
from signal.gate import (ArmPolicy, GateEconomics, HandVeto, apply_veto,
                         print_gate, walk_forward_gate)
from signal.levels import HandLevels

SCRATCH = pathlib.Path("/private/tmp/claude-501/s/166282999828/scratchpad")
PANEL = ("/Users/jay/Library/Application Support/Claude/scratch-workspaces/"
         "291f9f49-51f9-4a94-8c58-d80c44eb33e4/6636ae68-ebff-4676-b47f-d7075ab0ffe4/"
         "scratch-2026-12-06-893ccc/rift/store/"
         "panel_BTCUSDT_5min_2020-09-01_2026-12-04.parquet")
c = Console(width=150)
t0 = time.time()

p = pd.read_parquet(PANEL)
print(f"panel {len(p):,} bars / {p['day'].nunique()} days", flush=True)
FEATS = feature_columns("vol", "liquidation", "ews")

cache = SCRATCH / "gate_oos.parquet"
if cache.exists():
    oos = pd.read_parquet(cache)
    print(f"reusing cached oos: {len(oos):,} rows", flush=True)
else:
    y = label_cascade(p, horizon_min=60, threshold=0.005, kind="abs")
    wf = purged_walkforward(p, y, FEATS, train_days=60, test_days=15, l2=1.0)
    oos = wf.oos
    oos.attrs["label"] = wf.label
    oos.to_parquet(cache)
    print(f"walk-forward done in {time.time()-t0:,.0f}s: {len(oos):,} oos rows, "
          f"{oos['fold'].nunique()} folds, {int(oos['y'].sum()):,} positive bars",
          flush=True)
oos.attrs["label"] = "cascade_abs_60m_0.005"

POLICY = ArmPolicy(arm_q=0.99, disarm_q=0.99 * 0.98, min_dwell_bars=12, warmup_bars=2)
# hurdle: the CRISIS-regime row in the README made +$7,160 on a cascade day;
# against $1M of parked notional that is 71.6bps per caught episode.
HURDLE = 71.6

CASES = [("perp-hedge rail, average funding", 3.00, 6.47),
         ("perp-hedge rail, 5%/yr opportunity cost only", 1.37, 6.47),
         ("perp-hedge rail, stressed funding", 8.00, 6.47),
         ("on-chain BTC rail, average funding", 3.00, 55.29)]

for name, carry, arm in CASES:
    c.print(f"\n{'='*110}\n[bold]{name}[/bold]  carry {carry}bps/day, arm {arm}bps/cycle\n{'='*110}")
    econ = GateEconomics(carry_bps_per_day=carry, arm_cost_bps=arm)
    st = walk_forward_gate(oos, econ, POLICY, min_gap_bars=12, select_days=120)
    st = apply_veto(st, oos, p, HandVeto(HandLevels([]), max_dist_sig=1.0))
    print_gate(st, hurdle_bps=HURDLE)
    print(f"[elapsed {time.time()-t0:,.0f}s]", flush=True)

# What parked notional would the central case need, given the measured dollars?
econ = GateEconomics(carry_bps_per_day=3.00, arm_cost_bps=6.47)
st = walk_forward_gate(oos, econ, POLICY, min_gap_bars=12, select_days=120)
need = st.chosen.breakeven_bps
c.print(f"\n[bold]dollar translation[/bold]")
for pnl in (7_160.0, 12_237.0):
    c.print(f"  an episode worth ${pnl:,.0f} covers the gated schedule at a parked "
            f"notional up to ${pnl / (need * 1e-4):,.0f}")
    c.print(f"  ... and covers the always-armed schedule only up to "
            f"${pnl / (st.baseline.breakeven_bps * 1e-4):,.0f}")
c.print(f"\nelapsed {time.time()-t0:,.0f}s")
