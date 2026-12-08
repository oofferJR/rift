import sys
sys.path.insert(0, "/Users/jay/Library/Application Support/Claude/scratch-workspaces/291f9f49-51f9-4a94-8c58-d80c44eb33e4/6636ae68-ebff-4676-b47f-d7075ab0ffe4/scratch-2026-12-06-893ccc/rift")
import time, numpy as np, pandas as pd
sys.modules.pop("signal", None)

N_OOS, N_FOLDS, SEL = 639_000, 148, 34_560
GRID = (0.90, 0.95, 0.98, 0.99, 0.995, 0.999)
rng = np.random.default_rng(0)
scores = rng.random(N_OOS); scores[rng.random(N_OOS) < 0.001] = np.nan
y = (rng.random(N_OOS) < 0.015).astype(float)

from signal.gate import arm_schedule, ArmPolicy, episode_starts, bar_hours, price_schedule, GateEconomics, _levels_from
pol = ArmPolicy(0.99, 0.9702, 12, 2)
econ = GateEconomics(5.0, 3.0)
win_s = scores[:SEL]

def t(f, n=1):
    a = time.perf_counter()
    for _ in range(n): r = f()
    return (time.perf_counter()-a)/n, r

# 1) arm_schedule python loop, selection-window size
dt1, _ = t(lambda: arm_schedule(win_s, 0.99, 0.9702, pol), 3)
print(f"arm_schedule  {SEL:,} bars        : {dt1*1e3:8.1f} ms  -> x{N_FOLDS*len(GRID)} = {dt1*N_FOLDS*len(GRID):7.2f} s (selection loop)")
dt1b, _ = t(lambda: arm_schedule(scores, 0.99, 0.9702, pol), 1)
print(f"arm_schedule  {N_OOS:,} bars       : {dt1b*1e3:8.1f} ms  -> x{len(GRID)} = {dt1b*len(GRID):7.2f} s (hindsight grid)")

# vectorised equivalent
def arm_vec(s, arm_level, disarm_level, dwell):
    s = np.asarray(s, float); n = len(s)
    ok = np.isfinite(s)
    up = np.flatnonzero(ok & (s >= arm_level))
    dn = np.flatnonzero(ok & (s < disarm_level))
    dec = np.zeros(n, bool); t0 = 0
    while t0 < n:
        i = np.searchsorted(up, t0)
        if i >= len(up): break
        a = up[i]
        j = np.searchsorted(dn, a + dwell)
        e = dn[j] if j < len(dn) else n
        dec[a:e] = True
        t0 = e + 1
    return dec
dt2, _ = t(lambda: arm_vec(win_s, 0.99, 0.9702, 12), 20)
print(f"arm_vec       {SEL:,} bars        : {dt2*1e3:8.3f} ms -> x{N_FOLDS*len(GRID)} = {dt2*N_FOLDS*len(GRID):7.2f} s   ({dt1/dt2:.0f}x)")

# equivalence check on several level pairs
bad = 0
for al, hy in [(0.99,0.98),(0.95,0.98),(0.90,0.98),(0.999,0.98)]:
    dl = al*hy
    for dw in (1, 2, 12, 50):
        p = ArmPolicy(al, dl, dw, 2)
        d_ref, _ = arm_schedule(scores[:120_000], al, dl, p)
        d_vec = arm_vec(scores[:120_000], al, dl, dw)
        if not np.array_equal(d_ref, d_vec): bad += 1; print("  MISMATCH", al, dw)
print(f"equivalence: {'all 16 configs identical' if not bad else f'{bad} mismatches'}")

# 2) _levels_from on expanding history, called 6x (+1) per fold
hist = scores[:320_000]
dt3, _ = t(lambda: _levels_from(hist, 0.99, 0.9702), 5)
print(f"_levels_from  320,000 (avg hist)  : {dt3*1e3:8.1f} ms  -> x{N_FOLDS*(len(GRID)+1)} = {dt3*N_FOLDS*7:7.2f} s")
def sorted_once(h):
    s = np.sort(h[np.isfinite(h)]); return [(s[min(len(s)-1,int(q*(len(s)-1)))]) for q in GRID]
dt4, _ = t(lambda: sorted_once(hist), 5)
print(f"  one sort + 12 lookups           : {dt4*1e3:8.1f} ms  -> x{N_FOLDS} = {dt4*N_FOLDS:7.2f} s   ({dt3*7/dt4:.0f}x)")

# 3) flatnonzero(folds<f) + scores[hist] fancy index vs slice view
folds = np.repeat(np.arange(N_FOLDS), N_OOS//N_FOLDS)[:N_OOS]
def masks():
    for f in range(N_FOLDS):
        idx = np.flatnonzero(folds == f); h = np.flatnonzero(folds < f)
        for _ in GRID: _ = scores[h]
dt5, _ = t(masks, 1)
print(f"flatnonzero(==f)+( <f)+6x fancy   : {dt5:8.2f} s  total for all {N_FOLDS} folds")
def slices():
    b = np.searchsorted(folds, np.arange(N_FOLDS+1))
    for f in range(N_FOLDS):
        _ = scores[b[f]:b[f+1]]; h = scores[:b[f]]
        for _ in GRID: _ = h
dt6, _ = t(slices, 1)
print(f"searchsorted bounds + slice views : {dt6:8.4f} s  ({dt5/max(dt6,1e-9):.0f}x)")

# 4) price_schedule per (fold,q)
dec, arm = arm_schedule(win_s, 0.99, 0.9702, pol)
h_hours = bar_hours(np.arange(SEL)*300_000.0); h_eps = episode_starts(y[:SEL])
dt7, _ = t(lambda: price_schedule(dec, arm, h_hours, h_eps, econ, "x"), 20)
print(f"price_schedule {SEL:,} bars       : {dt7*1e3:8.2f} ms -> x{N_FOLDS*len(GRID)} = {dt7*N_FOLDS*len(GRID):7.2f} s")

# 5) bar_hours + episode_starts per fold on 87%-overlapping windows
dt8, _ = t(lambda: bar_hours(np.arange(SEL)*300_000.0), 20)
dt9, _ = t(lambda: episode_starts(y[:SEL]), 20)
print(f"bar_hours+episode_starts window   : {(dt8+dt9)*1e3:8.2f} ms -> x{N_FOLDS} = {(dt8+dt9)*N_FOLDS:7.2f} s")
print(f"   (episode_starts python loop runs over {len(h_eps)} kept starts only)")

# 6) apply_veto reindex vs searchsorted
key = np.arange(658_081)*300_000.0
at = key[rng.choice(658_081, 639_000, replace=False)]; at.sort()
vals = rng.random(658_081)
dt10, _ = t(lambda: pd.Series(vals, index=key).reindex(at).to_numpy(), 3)
print(f"pd.Series(...).reindex(at) x2     : {dt10*2*1e3:8.1f} ms (px + sigma)")
def ss():
    pos = np.searchsorted(key, at); pos_c = np.minimum(pos, len(key)-1)
    hit = key[pos_c] == at
    return np.where(hit, vals[pos_c], np.nan), np.where(hit, vals[pos_c], np.nan)
dt11, _ = t(ss, 3)
print(f"searchsorted once, reused x2      : {dt11*1e3:8.1f} ms  ({dt10*2/dt11:.1f}x)")

# 7) duplicate sort_values
df = pd.DataFrame({"ts_ms": np.sort(rng.random(N_OOS))*1e12, "dt": pd.Timestamp("2024-01-01"),
                   "day": 1, "fold": folds, "y": y, "p": scores})
dt12, _ = t(lambda: df.sort_values("ts_ms").reset_index(drop=True), 3)
print(f"sort_values+reset_index {N_OOS:,}  : {dt12*1e3:8.1f} ms (done twice: wf_gate + apply_veto)")
