"""Dump the raw fills around each 2% episode, so the capture window is a choice.

The first pass summed P&L over fixed windows from the episode's LABEL bar and
got 1.30bps at 60 minutes against 28.53bps at 120. Episode spacing rules out
double counting (2 of 79 episodes are within 120min of the next), so the money
genuinely arrives after the first hour -- which is what you would expect, since
the label fires at bar t because a 2% move happens somewhere in (t, t+60min],
and the move can be at the end of that hour. A fixed window from the label bar
therefore truncates the dislocation by however late in the hour it happened.

So dump the fills once over a wide bracket and let the window be computed
afterwards, centred on the bar where the move actually was.
"""
import sys, time, pathlib, traceback
sys.path.insert(0, "/Users/jay/Library/Application Support/Claude/scratch-workspaces/291f9f49-51f9-4a94-8c58-d80c44eb33e4/6636ae68-ebff-4676-b47f-d7075ab0ffe4/scratch-2026-12-06-893ccc/rift")
import numpy as np, pandas as pd
from datetime import date
from core.config import Config
from backtest.study import run_multiday_study

SCRATCH = pathlib.Path("/private/tmp/claude-501/s/166282999828/scratchpad")
RIFT = pathlib.Path("/Users/jay/Library/Application Support/Claude/scratch-workspaces/"
                    "291f9f49-51f9-4a94-8c58-d80c44eb33e4/6636ae68-ebff-4676-b47f-d7075ab0ffe4/"
                    "scratch-2026-12-06-893ccc/rift")
VENUES = ["binance", "bybit"]
PRE_MIN, POST_MIN = 30, 240
KEEP = ["ts_ms", "realized_bps", "realized_usd", "notional_usd", "signal_bps",
        "both_filled", "legged", "no_fill", "buy_venue", "sell_venue", "latency_ms"]

ep = pd.read_parquet(SCRATCH / "episodes_2pct.parquet")
ep["dt"] = pd.to_datetime(ep["dt"], utc=True)
vp = pd.read_parquet(RIFT / "store/baseline_volpath.parquet")
days = sorted(ep["day"].unique())
t0 = time.time()

for arm, MIN_Z in [("z3", 3.0), ("raw", None)]:
    out = SCRATCH / f"fills_{arm}.parquet"
    if out.exists():
        print(f"{arm}: exists, skipping", flush=True)
        continue
    cfg = Config(venues=VENUES, fee_tier="vip")
    parts = []
    for i, d in enumerate(days, 1):
        y, m, dd = (int(x) for x in d.split("-"))
        try:
            res = run_multiday_study([date(y, m, dd)], cfg, vp, venues=VENUES,
                                     gate="all", min_z=MIN_Z)
            f = res.fills
            if f.empty:
                continue
            for _, e in ep[ep["day"] == d].iterrows():
                t = int(e["ts_ms"])
                w = f[(f["ts_ms"] >= t - PRE_MIN * 60_000)
                      & (f["ts_ms"] < t + POST_MIN * 60_000)]
                if len(w):
                    parts.append(w[KEEP].assign(ep_ts=t))
        except Exception as ex:
            print(f"  [{arm} {d}] FAILED {type(ex).__name__}: {ex}", flush=True)
            traceback.print_exc()
        if i % 15 == 0:
            print(f"  [{arm} {i}/{len(days)}] {time.time()-t0:,.0f}s", flush=True)
    df = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=KEEP)
    df.to_parquet(out)
    print(f"{arm}: {len(df):,} fills around {df['ep_ts'].nunique() if len(df) else 0} "
          f"episodes -> {out}  [{time.time()-t0:,.0f}s]", flush=True)

print(f"\nDONE in {time.time()-t0:,.0f}s", flush=True)
