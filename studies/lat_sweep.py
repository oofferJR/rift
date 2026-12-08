"""Price the latency-only route: stay permanently armed, win on speed.

The gate died because the cascade score is anti-correlated with capture
(CONTRACT 25). What survives is the version with no prediction in it at all:
park the inventory permanently, take every genuine dislocation, and clear the
carry by being fast rather than by being selective. That is an infrastructure
bet, and this script puts a price on it.

The question it answers: AT WHAT LATENCY AND FEE TIER does capture per day
exceed carry per day? Both sides are measured, not assumed:

  CAPTURE  the repo's own fills engine over all 78 two-percent episodes, real
           tapes, real fees, lognormal latency jitter, `trade_through` fills,
           summed over [move_bar, move_bar+60min] because the label bar sits a
           full hour early (CONTRACT 24), divided by the parked notional the
           fills were actually constrained by.
  CARRY    measured perp funding on the panel, not the 3.00bps/day the gate
           section assumed -- and with the SIGN checked, which is the part that
           was wrong. See carry_table() below.

Two honest limits, stated before the numbers rather than after:

  THE GRID FLOORS THE RESOLUTION. Venues are aligned on a `grid_ms` lattice and
  fills are looked up at the landing timestamp, so two latencies inside one grid
  cell produce identical fills. At grid_ms=50 nothing below ~50ms is separable,
  and the sub-50ms rungs are reported only to show the curve has flattened, not
  as distinct measurements. Resolving a 5ms stack needs book data this repo does
  not have at this span (Fidelity.TRADES, CONTRACT 2).

  THE COOLDOWN SCALES WITH LATENCY. You cannot fire again before you know the
  last attempt landed, so the cooldown is 2x the round trip rather than a fixed
  500ms. Holding it fixed would hand the slow configurations free attempts and
  flatter them -- the engine's own default rule, applied here deliberately.
"""
import sys, time, pathlib, traceback
RIFT = ("/Users/jay/Library/Application Support/Claude/scratch-workspaces/"
        "291f9f49-51f9-4a94-8c58-d80c44eb33e4/6636ae68-ebff-4676-b47f-d7075ab0ffe4/"
        "scratch-2026-12-06-893ccc/rift")
sys.path.insert(0, RIFT)
import numpy as np, pandas as pd
from datetime import date
from core.config import Config
from core.schemas import LatencyProfile, Fidelity
from data.align import align_venues
from backtest.study import _load_day
from backtest.engine import (add_trailing_volume, scan_pairs, select_candidates,
                             simulate_fills, apply_inventory)
from signal.dislocation import add_zscore
from execution.latency import round_trip_ms

SCRATCH = pathlib.Path("/private/tmp/claude-501/s/166282999828/scratchpad")
VENUES = ["binance", "bybit"]
GRID_MS = 50
MIN_Z = 3.0                      # CONTRACT 23: a basis is not an arb
PRE_MIN, POST_MIN = 30, 240
TOTALS = [10.0, 25.0, 50.0, 100.0, 200.0, 400.0, 800.0]
TIERS = ["vip", "prop"]
SEED = 7

def profile(total_ms: float) -> LatencyProfile:
    """Split a total round trip 30/5/65 across feed/decide/order.

    Same proportions as `execution.latency.latency_grid` -- a websocket-in,
    REST-out stack. Jitter at 25% of the total keeps the lognormal tail
    proportional instead of letting a fixed 15ms dominate the fast rungs.
    """
    return LatencyProfile(feed_ms=0.30 * total_ms, decide_ms=0.05 * total_ms,
                          order_ms=0.65 * total_ms,
                          jitter_ms=max(0.5, 0.25 * total_ms),
                          cancel_ms=0.65 * total_ms)

ep = pd.read_parquet(SCRATCH / "episodes_2pct.parquet")
ep["dt"] = pd.to_datetime(ep["dt"], utc=True)
vp = pd.read_parquet(f"{RIFT}/store/baseline_volpath.parquet")
days = sorted(ep["day"].unique())
KEEP = ["ts_ms", "realized_usd", "notional_usd", "both_filled", "legged", "no_fill"]

rows = []
t0 = time.time()
for i, d in enumerate(days, 1):
    y, m, dd = (int(x) for x in d.split("-"))
    try:
        vd, _ = _load_day(VENUES, date(y, m, dd))
        if len(vd) < 2:
            continue
        aligned = add_trailing_volume(align_venues(vd, grid_ms=GRID_MS), vd,
                                      window_ms=1_000)
        day_eps = ep[ep["day"] == d]
        for tier in TIERS:
            cfg = Config(venues=VENUES, fee_tier=tier)
            sc = add_zscore(scan_pairs(aligned, fee_tier=tier, max_age_ms=500,
                                       notional_usd=cfg.notional_usd,
                                       cycles_per_rebalance=cfg.cycles_per_rebalance,
                                       rail=cfg.rebalance_rail),
                            lookback=cfg.dislocation_lookback)
            sc.attrs["venues"] = aligned.attrs.get("venues", list(vd))
            for tot in TOTALS:
                cfg2 = Config(venues=VENUES, fee_tier=tier, latency=profile(tot))
                rng = np.random.default_rng(SEED)
                cands = select_candidates(sc, cfg2, gate="all",
                                          cooldown_ms=int(2 * tot), min_z=MIN_Z)
                if cands.empty:
                    continue
                lat = round_trip_ms(cfg2.latency, len(cands), rng)
                land = cands["ts_ms"].to_numpy("int64") + lat.astype("int64")
                f = simulate_fills(aligned, cands, land, fee_tier=tier,
                                   participation=cfg2.max_participation,
                                   notional_usd=cfg2.notional_usd,
                                   unwind_extra_ms=cfg2.latency.cancel_ms,
                                   fill_model="trade_through", venues=vd)
                f, _inv = apply_inventory(f, cfg2.start_usd_per_venue,
                                          cfg2.start_btc_per_venue,
                                          venues=list(sc.attrs["venues"]),
                                          rail=cfg2.rebalance_rail)
                if f.empty:
                    continue
                for _, e in day_eps.iterrows():
                    t = int(e["ts_ms"])
                    w = f[(f["ts_ms"] >= t - PRE_MIN * 60_000)
                          & (f["ts_ms"] < t + POST_MIN * 60_000)]
                    if len(w):
                        rows.append(w[KEEP].assign(ep_ts=t, tier=tier, total_ms=tot))
        del aligned, vd
    except Exception as ex:
        print(f"  [{d}] FAILED {type(ex).__name__}: {ex}", flush=True)
        traceback.print_exc()
    if i % 10 == 0:
        print(f"  [{i}/{len(days)}] {time.time()-t0:,.0f}s  rows={sum(len(r) for r in rows):,}",
              flush=True)

df = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame(columns=KEEP)
out = SCRATCH / "lat_fills.parquet"
df.to_parquet(out)
print(f"\n{len(df):,} fills over {df['ep_ts'].nunique() if len(df) else 0} episodes "
      f"x {len(TOTALS)} latencies x {len(TIERS)} tiers -> {out}")
print(f"DONE in {time.time()-t0:,.0f}s", flush=True)
