"""Measure what one caught 2% episode actually pays, per episode, at trades fidelity.

Replaces the gate's assumed 71.6bps hurdle -- one day's event study divided by an
assumed parked notional -- with a distribution measured over every 2%/60min
episode in the panel that has two venues of real trade tape.

PROTOCOL, and the choices that matter:

  VENUES: binance + bybit only, on every day. OKX's archive starts in 2022 while
  34 of the 79 episodes are in 2021, so including it where available would
  confound capture with venue count -- more venues is more pairs is more
  opportunity. The two-venue set is available for all of them, so it is the
  headline. OKX is added as a separate sensitivity on the days it exists.

  WINDOW: an episode is labelled at bar t because a 2% move happens in
  (t, t+60min]. Capture is summed over fills in [t, t+60min], and again over
  [t, t+120min] to see whether the money is in the move or in the aftermath.

  PARKED NOTIONAL: the gate's bps are bps of the capital you have parked, so the
  denominator is the inventory the fills were actually constrained by --
  n_venues x (start_usd_per_venue + start_btc_per_venue x spot at the episode).
  Using a fixed dollar denominator across 2020-2026 would price a BTC leg at
  2021 size with 2026 money.

  FEE TIER: vip headline (the tier the repo's latency study used, and the only
  one where the breakeven is reachable at all), retail as a sensitivity.

Resumable: each day's rows are appended to the output as soon as they exist, and
a day already present is skipped.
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
TIER = "vip"
# Two arms. min_z=None is the repo's old default: it fires on any gap above
# min_net_bps, which on this pair means firing permanently on a structural
# basis. min_z=3 requires the gap to be three sigma from that pair's own
# trailing normal, i.e. an actual dislocation. The difference between the two
# arms IS the contamination, measured rather than argued about.
ARMS = [("z3", 3.0), ("raw", None)]

ep = pd.read_parquet(SCRATCH / "episodes_2pct.parquet")
ep["dt"] = pd.to_datetime(ep["dt"], utc=True)
panel = pd.read_parquet(RIFT / "store/panel_BTCUSDT_5min_2020-09-01_2026-12-04.parquet",
                        columns=["ts_ms", "perp", "rv_1h", "rv_1h_pct30d"])
pmap = panel.set_index("ts_ms")
vp = pd.read_parquet(RIFT / "store/baseline_volpath.parquet")
cfg = Config(venues=VENUES, fee_tier=TIER)
PARK_PER_VENUE_USD = cfg.start_usd_per_venue
PARK_PER_VENUE_BTC = cfg.start_btc_per_venue

days = sorted(ep["day"].unique())
t0 = time.time()

for arm_name, MIN_Z in ARMS:
  OUT = SCRATCH / f"capture_{arm_name}.csv"
  done = set(pd.read_csv(OUT)["day"].astype(str)) if OUT.exists() else set()
  todo = [d for d in days if d not in done]
  print(f"\n=== arm {arm_name} (min_z={MIN_Z}): {len(ep)} episodes on {len(days)} days; "
        f"{len(todo)} to go", flush=True)
  for i, d in enumerate(todo, 1):
      y, m, dd = (int(x) for x in d.split("-"))
      rows = []
      try:
          res = run_multiday_study([date(y, m, dd)], cfg, vp, venues=VENUES,
                                     gate="all", min_z=MIN_Z)
          f = res.fills
          if res.skipped:
              print(f"  [{d}] skipped venues: {res.skipped}", flush=True)
          if res.notes:
              print(f"  [{d}] notes: {res.notes}", flush=True)
          n_ven = 0 if f.empty else len(set(f["buy_venue"]) | set(f["sell_venue"]))
          for _, e in ep[ep["day"] == d].iterrows():
              t = int(e["ts_ms"])
              spot = float(pmap["perp"].get(t, np.nan))
              parked = len(VENUES) * (PARK_PER_VENUE_USD + PARK_PER_VENUE_BTC * spot)
              row = {"day": d, "ts_ms": t, "dt": e["dt"].isoformat(),
                     "spot": spot, "parked_usd": parked, "n_venues": n_ven,
                     "rv_1h": float(pmap["rv_1h"].get(t, np.nan)),
                     "rv_pct30d": float(pmap["rv_1h_pct30d"].get(t, np.nan)),
                     "day_attempts": 0 if f.empty else int(len(f)),
                     "day_usd": 0.0 if f.empty else float(f["realized_usd"].sum())}
              for win_min in (60, 120):
                  w = f[(f["ts_ms"] >= t) & (f["ts_ms"] < t + win_min * 60_000)] if not f.empty \
                      else f
                  pnl = float(w["realized_usd"].sum()) if len(w) else 0.0
                  row[f"n_{win_min}"] = int(len(w))
                  row[f"filled_{win_min}"] = int(w["both_filled"].sum()) if len(w) else 0
                  row[f"usd_{win_min}"] = pnl
                  row[f"bps_{win_min}"] = 1e4 * pnl / parked if parked > 0 else np.nan
                  row[f"mean_realized_bps_{win_min}"] = (
                      float(w["realized_bps"].mean()) if len(w) else 0.0)
              rows.append(row)
      except Exception as e:
          print(f"  [{d}] FAILED {type(e).__name__}: {e}", flush=True)
          traceback.print_exc()
          for _, e2 in ep[ep["day"] == d].iterrows():
              rows.append({"day": d, "ts_ms": int(e2["ts_ms"]), "dt": e2["dt"].isoformat(),
                           "failed": type(e).__name__})
      df = pd.DataFrame(rows)
      df.to_csv(OUT, mode="a", header=not OUT.exists(), index=False)
      el = time.time() - t0
      print(f"[{i}/{len(todo)}] {d}  {len(rows)} ep  "
            f"{df['usd_60'].sum() if 'usd_60' in df else float('nan'):>10,.0f} USD/60m  "
            f"| {el:,.0f}s elapsed, ~{el/i*(len(todo)-i)/60:,.0f}min left", flush=True)

print(f"\nDONE in {time.time()-t0:,.0f}s", flush=True)
