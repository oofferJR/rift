import sys, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, "/Users/jay/Library/Application Support/Claude/scratch-workspaces/291f9f49-51f9-4a94-8c58-d80c44eb33e4/6636ae68-ebff-4676-b47f-d7075ab0ffe4/scratch-2026-12-06-893ccc/rift")
from loguru import logger
logger.remove()
import numpy as np, pandas as pd
from signal.levels import MAJOR_TARGET, MINOR_TARGET, break_events

p = pd.read_parquet("/private/tmp/claude-501/s/166282999828/scratchpad/panel_lvl.parquet")

# The Mann-Whitney p-values in `level_break_study` treat every break as an
# independent trial. At a 240-minute forward horizon with breaks allowed 60
# minutes apart, neighbouring events share most of their forward window, so
# those p-values are too small by an unknown factor. The unit that actually
# repeats is the DAY. Re-inferring the one measure that looked significant.
def day_boot(real, plac, col, n_boot=4000, seed=17):
    days = sorted(set(real["day"]) | set(plac["day"]))
    def agg(ev):
        g = ev.groupby("day")[col].agg(["sum", "count"]).reindex(days).fillna(0.0)
        return g.to_numpy()
    R, P = agg(real), agg(plac)
    f = lambda A: A[:, 0].sum() / max(A[:, 1].sum(), 1.0)
    rng = np.random.default_rng(seed); nd = len(days)
    out = np.empty(n_boot)
    for b in range(n_boot):
        k = rng.integers(0, nd, nd)
        out[b] = f(R[k]) - f(P[k])
    base = f(R) - f(P)
    # two-sided bootstrap p: how often does the resampled difference change sign
    pv = 2.0 * min((out >= 0).mean(), (out <= 0).mean())
    return base, np.quantile(out, 0.025), np.quantile(out, 0.975), pv

print("="*112)
print("THE ONE SIGNIFICANT MEASURE, RE-INFERRED BY DAY-BLOCK BOOTSTRAP")
print("="*112)
print(f'  {"grid":>6} {"horizon":>8} {"measure":>22} {"real":>9} {"placebo":>9} '
      f'{"diff":>9} {"lo95":>9} {"hi95":>9} {"boot p":>8}')
for tgt, nm in [(MAJOR_TARGET, "major"), (MINOR_TARGET, "minor")]:
    for H, hl in [(60, "60min"), (240, "240min")]:
        r = break_events(p, tgt, 0.0, horizon_min=H, min_gap_bars=12)
        q = break_events(p, tgt, 0.5, horizon_min=H, min_gap_bars=12)
        for col, lbl in [("rv_ratio", "fwd rv / trailing rv"), ("dd_sig", "fwd drawdown, sigma")]:
            b, lo, hi, pv = day_boot(r, q, col)
            print(f'  {nm:>6} {hl:>8} {lbl:>22} {r[col].mean():>9.4f} {q[col].mean():>9.4f} '
                  f'{b:>+9.4f} {lo:>+9.4f} {hi:>+9.4f} {pv:>8.4f}')
            sys.stdout.flush()
