import sys, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, "/Users/jay/Library/Application Support/Claude/scratch-workspaces/291f9f49-51f9-4a94-8c58-d80c44eb33e4/6636ae68-ebff-4676-b47f-d7075ab0ffe4/scratch-2026-12-06-893ccc/rift")
from loguru import logger
logger.remove()
import numpy as np, pandas as pd
from signal.levels import MAJOR_TARGET, MINOR_TARGET, break_events

p = pd.read_parquet("/private/tmp/claude-501/s/166282999828/scratchpad/panel_lvl.parquet")

# A $5 poke under 45,000 is not what "we lose 45,000" means. Decisiveness is
# measured at the BREAK BAR ONLY -- how far under the lost level price already
# sits -- so the filter uses no information from after the event. Filtering on
# the forward drawdown instead would select the outcome and guarantee the answer.
def enrich(ev):
    ev = ev.copy()
    ev["below_sig"] = np.log(ev["lost"] / ev["px"]) / ev["sig"]
    return ev

def boot(real, plac, col, n_boot=2000, seed=3):
    days = sorted(set(real["day"]) | set(plac["day"]))
    R = real.groupby("day")[col].agg(["sum", "count"]).reindex(days).fillna(0.0).to_numpy()
    P = plac.groupby("day")[col].agg(["sum", "count"]).reindex(days).fillna(0.0).to_numpy()
    f = lambda A: A[:, 0].sum() / max(A[:, 1].sum(), 1)
    rng = np.random.default_rng(seed); nd = len(days)
    out = np.array([f(R[k]) - f(P[k]) for k in (rng.integers(0, nd, nd) for _ in range(n_boot))])
    return f(R) - f(P), np.quantile(out, 0.025), np.quantile(out, 0.975)

print("="*118)
print("DECISIVE BREAKS ONLY. Decisiveness measured at the break bar, never from the outcome.")
print("="*118)
for tgt, nm in [(MAJOR_TARGET, "major grid"), (MINOR_TARGET, "minor grid")]:
    for H, hl in [(240, "4h"), (1440, "1d")]:
        r = enrich(break_events(p, tgt, 0.0, horizon_min=H, min_gap_bars=12))
        q = enrich(break_events(p, tgt, 0.5, horizon_min=H, min_gap_bars=12))
        print(f"\n{nm}, {hl} forward")
        print(f'  {"min below_sig":>14} {"n_real":>7} {"n_plac":>7} {"reached real":>13} '
              f'{"reached plac":>13} {"diff":>8} {"lo95":>8} {"hi95":>8} {"recov real":>11}')
        for thr in (0.0, 0.25, 0.5, 1.0, 2.0):
            rr = r[r["below_sig"] >= thr]; qq = q[q["below_sig"] >= thr]
            if len(rr) < 40 or len(qq) < 40:
                print(f'  {thr:>14.2f} {len(rr):>7,} {len(qq):>7,}   too few events')
                continue
            b, lo, hi = boot(rr, qq, "reached_next")
            print(f'  {thr:>14.2f} {len(rr):>7,} {len(qq):>7,} {rr["reached_next"].mean():>13.4f} '
                  f'{qq["reached_next"].mean():>13.4f} {b:>+8.4f} {lo:>+8.4f} {hi:>+8.4f} '
                  f'{rr["recovered"].mean():>11.4f}')
        sys.stdout.flush()

print("\n" + "="*118)
print("WHAT A LEVEL BREAK ACTUALLY LOOKS LIKE (major grid)")
print("="*118)
r = enrich(break_events(p, MAJOR_TARGET, 0.0, horizon_min=1440, min_gap_bars=12))
print(f"  {len(r):,} breaks. Distance already below the lost level at the break bar, in sigma:")
print("   " + "  ".join(f"p{q}={np.nanquantile(r['below_sig'], q/100):.3f}"
                        for q in (10, 25, 50, 75, 90, 99)))
print(f"  recovered the lost level within a day: {r['recovered'].mean():.1%}")
print(f"  reached the next level down within a day: {r['reached_next'].mean():.1%}")
print(f"  did neither: {((r['recovered']==0)&(r['reached_next']==0)).mean():.1%}")
