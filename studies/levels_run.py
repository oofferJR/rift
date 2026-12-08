import sys, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, "/Users/jay/Library/Application Support/Claude/scratch-workspaces/291f9f49-51f9-4a94-8c58-d80c44eb33e4/6636ae68-ebff-4676-b47f-d7075ab0ffe4/scratch-2026-12-06-893ccc/rift")
from loguru import logger
logger.remove()
import numpy as np, pandas as pd
from datetime import date
from data.panel import build_panel, day_range
from signal.levels import (MAJOR_TARGET, MINOR_TARGET, derive_level_features,
                           level_break_study, break_events)

p = build_panel(day_range(date(2020, 9, 1), date(2026, 12, 4)))
print(f"panel {len(p):,} bars / {p.day.nunique()} days", flush=True)
p = derive_level_features(p)
p.to_parquet("/private/tmp/claude-501/s/166282999828/scratchpad/panel_lvl.parquet")

def show(st, name):
    t = st.table.copy()
    print(f"\n--- {name}: {len(st.real)} real breaks vs {len(st.placebo)} placebo breaks ---")
    for _, r in t.iterrows():
        print(f"  {r['measure']:<34s} real {r['real']:>10.4f}   placebo {r['placebo']:>10.4f}"
              f"   MW_auc {r['mw_auc']:>6.3f}   p {r['p_value']:>7.4f}")
    print(f"  verdict: {st.verdict}")

print("\n" + "="*104)
print("ROUND-LEVEL BREAKS vs HALF-STEP PLACEBO BREAKS")
print("="*104, flush=True)
for tgt, nm in [(MAJOR_TARGET, "major grid (5,000s at BTC 50k)"),
                (MINOR_TARGET, "minor grid (1,000s at BTC 50k)")]:
    for H in (60, 240):
        st = level_break_study(p, tgt, horizon_min=H, min_gap_bars=12)
        show(st, f"{nm}, {H}min forward")
        sys.stdout.flush()
