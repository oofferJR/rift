import sys, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, "/Users/jay/Library/Application Support/Claude/scratch-workspaces/291f9f49-51f9-4a94-8c58-d80c44eb33e4/6636ae68-ebff-4676-b47f-d7075ab0ffe4/scratch-2026-12-06-893ccc/rift")
from loguru import logger
logger.remove()
from datetime import date
from data.panel import build_panel, day_range
from signal.cascade import LADDER, LADDER_NO_DEPTH, run_ladder, print_ladder

p = build_panel(day_range(date(2020, 9, 1), date(2026, 12, 4)))
print(f"panel {len(p):,} bars / {p.day.nunique()} days", flush=True)

for tag, ladder, kw in [
    ("A. with depth (2023+), 60min / 0.5% move", LADDER, {}),
    ("B. no depth (2020+), 60min / 0.5% move", LADDER_NO_DEPTH, {}),
    ("C. no depth (2020+), DOWN moves only", LADDER_NO_DEPTH, {"kind": "down"}),
    ("D. no depth (2020+), 30min / 0.75% move", LADDER_NO_DEPTH,
     {"horizon_min": 30, "threshold": 0.0075}),
]:
    print(f"\n{'='*100}\n{tag}\n{'='*100}", flush=True)
    try:
        r = run_ladder(p, horizon_min=kw.get("horizon_min", 60),
                       threshold=kw.get("threshold", 0.005),
                       kind=kw.get("kind", "abs"), train_days=180, test_days=30,
                       n_boot=400, ladder=ladder)
        print_ladder(r)
    except Exception as e:
        print(f"FAILED: {type(e).__name__}: {e}", flush=True)
