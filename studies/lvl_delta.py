import sys, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, "/Users/jay/Library/Application Support/Claude/scratch-workspaces/291f9f49-51f9-4a94-8c58-d80c44eb33e4/6636ae68-ebff-4676-b47f-d7075ab0ffe4/scratch-2026-12-06-893ccc/rift")
from loguru import logger
logger.remove()
import pandas as pd
from signal.cascade import run_ladder, print_ladder

# Two rungs only. The question is whether `levels` adds on top of everything that
# already survived in this repo's earlier ladders -- vol, forced de-levering and
# the early-warning block -- and that is one delta, not four. The intermediate
# rungs are already reported; refitting them here would cost 27 minutes to
# reproduce numbers that are in the README.
LADDER_DELTA = [
    ("vol + liquidation + ews", ("vol", "liquidation", "ews")),
    ("+ levels",                ("vol", "liquidation", "ews", "levels")),
]

p = pd.read_parquet("/private/tmp/claude-501/s/166282999828/scratchpad/panel_lvl.parquet")
print(f"panel {len(p):,} bars / {p.day.nunique()} days", flush=True)
for H, thr, kind in [(60, 0.005, "abs"), (60, 0.005, "down")]:
    print("\n" + "="*104)
    print(f"DOES `+ levels` ADD?  {kind} {H}min {thr:.1%}")
    print("="*104, flush=True)
    r = run_ladder(p, horizon_min=H, threshold=thr, kind=kind,
                   ladder=LADDER_DELTA, n_boot=800)
    print_ladder(r)
    sys.stdout.flush()
