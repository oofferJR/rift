import sys, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, "/Users/jay/Library/Application Support/Claude/scratch-workspaces/291f9f49-51f9-4a94-8c58-d80c44eb33e4/6636ae68-ebff-4676-b47f-d7075ab0ffe4/scratch-2026-12-06-893ccc/rift")
from loguru import logger
logger.remove()
import numpy as np, pandas as pd
from signal.levels import MAJOR_TARGET, MINOR_TARGET, break_events

p = pd.read_parquet("/private/tmp/claude-501/s/166282999828/scratchpad/panel_lvl.parquet")

# The claim is about days, not hours: lose 50,000 and you see 45,000 -- not
# necessarily this afternoon. At these horizons the forward windows of
# neighbouring events overlap by days, so events are nowhere near independent
# and a Mann-Whitney p-value computed over events would be fiction. What is
# reported here is therefore DESCRIPTIVE -- the continuation rate itself -- plus
# a day-block bootstrap on the real-minus-placebo difference, which resamples
# the unit that actually repeats.
def block_boot(real, plac, col, n_boot=2000, seed=5):
    d = {}
    for nm, ev in (("real", real), ("plac", plac)):
        g = ev.groupby("day")[col].agg(["sum", "count"])
        d[nm] = g
    days = sorted(set(d["real"].index) | set(d["plac"].index))
    R = d["real"].reindex(days).fillna(0.0).to_numpy()
    P = d["plac"].reindex(days).fillna(0.0).to_numpy()
    rng = np.random.default_rng(seed)
    base = (R[:, 0].sum() / max(R[:, 1].sum(), 1)) - (P[:, 0].sum() / max(P[:, 1].sum(), 1))
    out = np.empty(n_boot)
    nd = len(days)
    for b in range(n_boot):
        k = rng.integers(0, nd, nd)
        r, q = R[k], P[k]
        out[b] = (r[:, 0].sum() / max(r[:, 1].sum(), 1)) - (q[:, 0].sum() / max(q[:, 1].sum(), 1))
    return base, np.quantile(out, 0.025), np.quantile(out, 0.975)

print("="*112)
print("THE CLAIM AT ITS OWN HORIZON: after a level breaks, how often is the next one reached?")
print("="*112)
for tgt, nm in [(MAJOR_TARGET, "major grid: 50,000 lost -> 45,000 reached"),
                (MINOR_TARGET, "minor grid: 45,000 lost -> 44,000 reached")]:
    print(f"\n{nm}")
    print(f'  {"horizon":>9} {"n_real":>7} {"reached (real)":>15} {"reached (placebo)":>18} '
          f'{"diff":>8} {"lo95":>8} {"hi95":>8} {"recovered":>10}')
    for H, hl in [(60, "1h"), (240, "4h"), (1440, "1d"), (4320, "3d"), (10080, "7d")]:
        r = break_events(p, tgt, 0.0, horizon_min=H, min_gap_bars=12)
        q = break_events(p, tgt, 0.5, horizon_min=H, min_gap_bars=12)
        if r.empty or q.empty:
            continue
        b, lo, hi = block_boot(r, q, "reached_next")
        print(f'  {hl:>9} {len(r):>7,} {r["reached_next"].mean():>15.4f} '
              f'{q["reached_next"].mean():>18.4f} {b:>+8.4f} {lo:>+8.4f} {hi:>+8.4f} '
              f'{r["recovered"].mean():>10.4f}')
        sys.stdout.flush()

print("\n" + "="*112)
print("AND THE UNCONDITIONAL COMPARISON: is a break even needed to get there?")
print("="*112)
# Base rate: from ANY bar, how often is the major level below reached within H?
from signal.levels import grid_bounds, anchor_price
px = pd.to_numeric(p["perp"], errors="coerce")
anc = anchor_price(px).to_numpy()
lo_m, _, st_m = grid_bounds(px.to_numpy(), MAJOR_TARGET, 0.0, anc)
for H, hl in [(240, "4h"), (1440, "1d"), (4320, "3d")]:
    nb = H // 5
    fwd_min = px.shift(-1).rolling(nb, min_periods=nb).min().shift(-(nb - 1))
    hit = (fwd_min <= lo_m).astype(float).where(fwd_min.notna())
    dist = np.log(px.to_numpy() / lo_m)
    near = dist < np.nanquantile(dist, 0.25)     # already close to the level
    print(f"  {hl}: any bar reaches the major level below "
          f"{hit.mean():.4f}; bars in the nearest quartile to it {hit[near].mean():.4f}")
