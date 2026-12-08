import sys, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, "/Users/jay/Library/Application Support/Claude/scratch-workspaces/291f9f49-51f9-4a94-8c58-d80c44eb33e4/6636ae68-ebff-4676-b47f-d7075ab0ffe4/scratch-2026-12-06-893ccc/rift")
from loguru import logger
logger.remove()
import numpy as np, pandas as pd
from signal.levels import MAJOR_TARGET, MINOR_TARGET, break_events

p = pd.read_parquet("/private/tmp/claude-501/s/166282999828/scratchpad/panel_lvl.parquet")

# Osler (2003) found stop-loss SELL orders bunch just BELOW round numbers while
# take-profit orders bunch AT them. Take-profits are LIMIT orders -- liquidity
# supply. So the round number itself should ABSORB and the acceleration, if any,
# should sit a little under it. The offset sweep tests that shape directly.
# Offset is in units of the grid step: -0.1 with a 1,000 step means levels at
# 44,900 / 45,900, i.e. "a hundred dollars under each round thousand".
print("="*112)
print("OFFSET SWEEP: where in the lattice does the acceleration sit, if anywhere?")
print("="*112)
for tgt, nm in [(MINOR_TARGET, "minor grid"), (MAJOR_TARGET, "major grid")]:
    for H in (60, 240):
        print(f"\n{nm}, {H}min forward")
        print(f'  {"offset":>7} {"n_breaks":>9} {"rv_1h_pre":>10} {"fwd_rv/trail":>13} '
              f'{"dd_sig":>9} {"reached_next":>13}')
        rows = []
        for off in (-0.4, -0.3, -0.2, -0.1, -0.05, 0.0, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5):
            ev = break_events(p, tgt, off, horizon_min=H, min_gap_bars=12)
            rows.append((off, len(ev), ev["rv_1h_pre"].mean(), ev["rv_ratio"].mean(),
                         ev["dd_sig"].mean(), ev["reached_next"].mean()))
        for off, n, rv, rr, dd, rn in rows:
            star = "  <- round number" if off == 0.0 else ""
            print(f'  {off:>+7.2f} {n:>9,} {rv:>10.4f} {rr:>13.4f} {dd:>9.4f} '
                  f'{rn:>13.4f}{star}')
        r = np.array([x[3] for x in rows]); o = np.array([x[0] for x in rows])
        print(f"  fwd_rv/trail at offset 0 = {r[o==0][0]:.4f}; "
              f"mean over all other offsets = {r[o!=0].mean():.4f}; "
              f"rank of offset 0 = {int((r < r[o==0][0]).sum())+1} of {len(r)} (1 = lowest)")
        sys.stdout.flush()

# Does the PREMISE replicate? Urquhart (2017): BTC prices cluster at round
# numbers. If so the real grid sees more crossings than any shifted grid.
print("\n" + "="*112)
print("PREMISE CHECK: does price cluster at round numbers in this panel?")
print("="*112)
px = pd.to_numeric(p["perp"], errors="coerce").dropna()
for tgt, nm in [(MINOR_TARGET, "minor"), (MAJOR_TARGET, "major")]:
    ns = []
    for off in (-0.4,-0.3,-0.2,-0.1,0.0,0.1,0.2,0.3,0.4,0.5):
        ns.append((off, len(break_events(p, tgt, off, horizon_min=60, min_gap_bars=12))))
    base = dict(ns)[0.0]
    others = np.array([n for o, n in ns if o != 0.0], dtype=float)
    print(f"  {nm} grid: {base:,} crossings of the round lattice vs "
          f"{others.mean():,.0f} mean over 9 shifted lattices "
          f"(+{100*(base/others.mean()-1):.1f}%), range {others.min():,.0f}-{others.max():,.0f}")
