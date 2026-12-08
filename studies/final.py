import sys, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, "/Users/jay/Library/Application Support/Claude/scratch-workspaces/291f9f49-51f9-4a94-8c58-d80c44eb33e4/6636ae68-ebff-4676-b47f-d7075ab0ffe4/scratch-2026-12-06-893ccc/rift")
from loguru import logger
logger.remove()
import numpy as np, pandas as pd
from datetime import date
from data.panel import build_panel, day_range, feature_columns
from signal.cascade import (LADDER, LADDER_NO_DEPTH, run_ladder, print_ladder,
                            placebo_test, cascade_onsets)

p = build_panel(day_range(date(2020, 9, 1), date(2026, 12, 4)))
print(f"panel {len(p):,} bars / {p.day.nunique()} days / {len(p.columns)} cols", flush=True)

# ---- 1. liquidation proxy validation ---------------------------------------
print("\n" + "="*104)
print("1. LIQUIDATION PROXY vs KNOWN CASCADES")
print("="*104, flush=True)
d = p.groupby("day").agg(
    oi_start=("open_interest_usd", "first"),
    destroyed=("oi_destroyed_usd", "sum"),
    ret=("perp", lambda s: s.iloc[-1] / s.iloc[0] - 1),
    worst_min=("min_min_ret", "min"), rv=("rv_1h", "max")).reset_index()
d["turnover"] = d.destroyed / d.oi_start
d["t_pct"] = d.turnover.rank(pct=True) * 100
d["m_pct"] = (-d.worst_min).rank(pct=True) * 100
known = ["2021-05-19","2021-12-04","2022-05-12","2022-06-13","2022-11-09",
         "2024-08-05","2025-02-03","2025-04-07","2025-10-10","2026-12-03"]
k = d[d.day.isin(known)]
print("\nknown cascade dates (percentiles among all 2,286 days):")
print(k[["day","ret","worst_min","turnover","t_pct","m_pct"]].to_string(index=False,
    formatters={"ret":"{:+.2%}".format,"worst_min":"{:+.2%}".format,
                "turnover":"{:.1%}".format,"t_pct":"{:5.1f}".format,"m_pct":"{:5.1f}".format}))
print("\ntop 10 days by OI turnover (the proxy's own ranking):")
print(d.nlargest(10,"turnover")[["day","turnover","ret","worst_min","rv"]].to_string(index=False,
    formatters={"turnover":"{:.1%}".format,"ret":"{:+.2%}".format,
                "worst_min":"{:+.2%}".format,"rv":"{:.0%}".format}))

# ---- 2. placebo / EWS replication ------------------------------------------
print("\n" + "="*104)
print("2. PRE-CASCADE INDICATOR TRENDS vs MATCHED ORDINARY WINDOWS (replicates arXiv:2607.27070 s4.6)")
print("="*104, flush=True)
INDS = ["taker_var_2h","taker_ac1_2h","price_var_2h","price_ac1_2h",
        "rv_1h","oi_chg_4h","liq_rate_1h","taker_imb_1h","depth_chg_1h"]
for thr in (0.005, 0.01, 0.015, 0.02):
    on = cascade_onsets(p, thr)
    print(f"\n1-min move > {thr*100:.1f}%  ->  {len(on)} de-clustered events")
    print(f'  {"indicator":15s} {"n_ev":>5s} {"event_tau":>10s} {"placebo_tau":>12s} {"sign_p":>8s} {"MW_p":>10s}')
    for ind in INDS:
        r = placebo_test(p, ind, threshold=thr, pre_hours=24.0, n_placebo=600)
        star = " *" if min(r.sign_p, r.mannwhitney_p) < 0.05 else ""
        print(f"  {ind:15s} {r.n_events:5d} {r.event_median_tau:+10.4f} "
              f"{r.placebo_median_tau:+12.4f} {r.sign_p:8.4f} {r.mannwhitney_p:10.2e}{star}", flush=True)

# ---- 3. the ladder ---------------------------------------------------------
for tag, ladder, kw in [
    ("3A. WITH DEPTH (2023+), 60min horizon, 0.5% move", LADDER, {}),
    ("3B. NO DEPTH (2020+), 60min horizon, 0.5% move", LADDER_NO_DEPTH, {}),
    ("3C. NO DEPTH (2020+), DOWN moves only", LADDER_NO_DEPTH, {"kind": "down"}),
    ("3D. NO DEPTH (2020+), 30min horizon, 1.0% move", LADDER_NO_DEPTH,
     {"horizon_min": 30, "threshold": 0.01}),
]:
    print("\n" + "="*104); print(tag); print("="*104, flush=True)
    try:
        r = run_ladder(p, horizon_min=kw.get("horizon_min", 60),
                       threshold=kw.get("threshold", 0.005), kind=kw.get("kind", "abs"),
                       train_days=180, test_days=30, n_boot=400, ladder=ladder)
        print_ladder(r)
    except Exception as e:
        print(f"FAILED: {type(e).__name__}: {e}", flush=True)
print("\nALL DONE", flush=True)
