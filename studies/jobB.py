"""Job B: does the cross-venue dislocation arb still work in TODAY's market?

The 2% label gives only 16 episodes in 2024-2026, which is too few to say
anything about the current regime -- and the current regime is the only one you
can actually deploy into. Dropping the move threshold to 1% gives 102 recent
episodes instead of 16.

Design note that matters more than anything else here: the earlier-era days are
pulled too, at THE SAME 1% threshold. Comparing a 1% recent number against the
2% full-history number would mix the threshold change into the regime change and
produce a decay figure that is partly an artifact of my own choice. Holding the
threshold fixed across eras is the only way the comparison means anything.

Phase 1 pulls the 263 missing venue-day tapes (static CDN zips; a missing day
404s and is skipped and logged, never fatal -- venue outages and listing gaps
are normal and aborting the run on one would waste the rest).

Phase 2 measures capture per episode over [move_bar, move_bar+60min] at three
latency rungs, vip fees, 3-sigma deviation filter. The move bar is found rather
than assumed: at the 2% threshold declustering put it exactly 60min after the
label bar every time (CONTRACT 24), but at 1% the positive runs overlap and
merge, so the offset is no longer guaranteed and is computed per episode.
"""
import sys, time, json, pathlib, traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
RIFT = ("/Users/jay/Library/Application Support/Claude/scratch-workspaces/"
        "291f9f49-51f9-4a94-8c58-d80c44eb33e4/6636ae68-ebff-4676-b47f-d7075ab0ffe4/"
        "scratch-2026-12-06-893ccc/rift")
sys.path.insert(0, RIFT)
import numpy as np, pandas as pd
from datetime import date
from core.config import Config
from core.schemas import LatencyProfile
from data.align import align_venues
from data.sources import load_binance_trades, load_bybit_trades
from backtest.study import _load_day
from backtest.engine import (add_trailing_volume, scan_pairs, select_candidates,
                             simulate_fills, apply_inventory)
from signal.dislocation import add_zscore
from execution.latency import round_trip_ms

SCRATCH = pathlib.Path("/private/tmp/claude-501/s/166282999828/scratchpad")
VENUES = ["binance", "bybit"]
GRID_MS, MIN_Z, SEED = 50, 3.0, 7
TOTALS = [50.0, 100.0, 200.0]
HOUR, MIN = 3_600_000, 60_000

def profile(t):
    return LatencyProfile(feed_ms=.30*t, decide_ms=.05*t, order_ms=.65*t,
                          jitter_ms=max(.5, .25*t), cancel_ms=.65*t)

todl = json.load(open(SCRATCH / "todl.json"))
want = todl["recent"] + todl["pre"]
t0 = time.time()

# ---- phase 1: pull -------------------------------------------------------
def pull(day_str):
    y, m, d = (int(x) for x in day_str.split("-"))
    got = []
    for name, fn in (("binance", load_binance_trades), ("bybit", load_bybit_trades)):
        try:
            fn("BTCUSDT", date(y, m, d))
            got.append(name)
        except Exception as e:
            return day_str, got, f"{name}: {type(e).__name__}"
    return day_str, got, None

print(f"phase 1: pulling {len(want)} days x 2 venues", flush=True)
ok, bad = [], []
with ThreadPoolExecutor(max_workers=4) as ex:
    futs = {ex.submit(pull, d): d for d in want}
    for i, f in enumerate(as_completed(futs), 1):
        day, got, err = f.result()
        (bad if err else ok).append((day, err))
        if i % 25 == 0:
            print(f"  [{i}/{len(want)}] {time.time()-t0:,.0f}s  ok={len(ok)} skipped={len(bad)}",
                  flush=True)
print(f"phase 1 done: {len(ok)} days pulled, {len(bad)} skipped  [{time.time()-t0:,.0f}s]",
      flush=True)
for d, e in bad[:12]:
    print(f"    skipped {d}: {e}", flush=True)

# ---- phase 2: measure ----------------------------------------------------
ep = pd.read_parquet(SCRATCH / "episodes_1pct.parquet")
panel = pd.read_parquet(f"{RIFT}/store/panel_BTCUSDT_5min_2020-09-01_2026-12-04.parquet",
                        columns=["ts_ms", "max_abs_min_ret", "spot"]).sort_values("ts_ms")
pts, pmv = panel["ts_ms"].to_numpy(), panel["max_abs_min_ret"].to_numpy()
spot_by_ts = panel.set_index("ts_ms")["spot"]
vp = pd.read_parquet(f"{RIFT}/store/baseline_volpath.parquet")

def move_bar(t):
    lo = np.searchsorted(pts, t, side="right")
    hi = np.searchsorted(pts, t + HOUR, side="right")
    if hi <= lo or not np.isfinite(pmv[lo:hi]).any():
        return t, 0
    k = lo + int(np.nanargmax(pmv[lo:hi]))
    return int(pts[k]), int((pts[k] - t) // MIN)

ep[["move_ts", "lag_min"]] = ep["ts_ms"].apply(lambda t: pd.Series(move_bar(int(t))))
days = sorted(ep["day"].unique())
print(f"\nphase 2: {len(ep)} episodes over {len(days)} days x {len(TOTALS)} rungs",
      flush=True)
print(f"  move-bar lag: median {ep['lag_min'].median():.0f}min  "
      f"p25 {ep['lag_min'].quantile(.25):.0f}  p75 {ep['lag_min'].quantile(.75):.0f}  "
      f"(at 2% it was 60 for every episode)", flush=True)

rows, miss = [], 0
for i, d in enumerate(days, 1):
    y, m, dd = (int(x) for x in d.split("-"))
    try:
        vd, _ = _load_day(VENUES, date(y, m, dd))
        if len(vd) < 2:
            miss += 1; continue
        aligned = add_trailing_volume(align_venues(vd, grid_ms=GRID_MS), vd, window_ms=1_000)
        cfg0 = Config(venues=VENUES, fee_tier="vip")
        sc = add_zscore(scan_pairs(aligned, fee_tier="vip", max_age_ms=500,
                                   notional_usd=cfg0.notional_usd,
                                   cycles_per_rebalance=cfg0.cycles_per_rebalance,
                                   rail=cfg0.rebalance_rail),
                        lookback=cfg0.dislocation_lookback)
        sc.attrs["venues"] = aligned.attrs.get("venues", list(vd))
        for tot in TOTALS:
            cfg = Config(venues=VENUES, fee_tier="vip", latency=profile(tot))
            cands = select_candidates(sc, cfg, gate="all",
                                      cooldown_ms=int(2 * tot), min_z=MIN_Z)
            if cands.empty:
                continue
            rng = np.random.default_rng(SEED)
            lat = round_trip_ms(cfg.latency, len(cands), rng)
            land = cands["ts_ms"].to_numpy("int64") + lat.astype("int64")
            f = simulate_fills(aligned, cands, land, fee_tier="vip",
                               participation=cfg.max_participation,
                               notional_usd=cfg.notional_usd,
                               unwind_extra_ms=cfg.latency.cancel_ms,
                               fill_model="trade_through", venues=vd)
            f, _ = apply_inventory(f, cfg.start_usd_per_venue, cfg.start_btc_per_venue,
                                   venues=list(sc.attrs["venues"]), rail=cfg.rebalance_rail)
            if f.empty:
                continue
            for _, e in ep[ep["day"] == d].iterrows():
                mts = int(e["move_ts"])
                w = f[(f["ts_ms"] >= mts) & (f["ts_ms"] <= mts + HOUR)]
                sp = float(spot_by_ts.get(int(e["ts_ms"]), np.nan))
                parked = 2 * (cfg.start_usd_per_venue + cfg.start_btc_per_venue * sp)
                rows.append({"ep_ts": int(e["ts_ms"]), "day": d, "era": e["era"],
                             "year": int(e["year"]), "total_ms": tot,
                             "attempts": len(w), "filled": int(w["both_filled"].sum()),
                             "usd": float(w["realized_usd"].sum()),
                             "bps": 1e4 * float(w["realized_usd"].sum()) / parked
                                    if parked > 0 else np.nan})
        del aligned, vd
    except Exception as ex:
        print(f"  [{d}] FAILED {type(ex).__name__}: {ex}", flush=True)
    if i % 25 == 0:
        print(f"  [{i}/{len(days)}] {time.time()-t0:,.0f}s  rows={len(rows):,}", flush=True)

r = pd.DataFrame(rows)
r.to_csv(SCRATCH / "jobB_episodes.csv", index=False)
print(f"\n{len(r):,} episode-rungs, {r['ep_ts'].nunique()} episodes, "
      f"{miss} days unusable -> {SCRATCH/'jobB_episodes.csv'}")
print(f"DONE in {time.time()-t0:,.0f}s", flush=True)
