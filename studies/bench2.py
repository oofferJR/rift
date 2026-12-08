import sys
sys.path.insert(0, "/Users/jay/Library/Application Support/Claude/scratch-workspaces/291f9f49-51f9-4a94-8c58-d80c44eb33e4/6636ae68-ebff-4676-b47f-d7075ab0ffe4/scratch-2026-12-06-893ccc/rift")
import time, numpy as np, pandas as pd
sys.modules.pop("signal", None)
from signal.gate import arm_schedule, ArmPolicy, _after_warmup, _levels_from

def arm_vec(s, arm_level, disarm_level, policy):
    s = np.asarray(s, float); n = len(s)
    ok = np.isfinite(s)
    up = np.flatnonzero(ok & (s >= arm_level))
    dn = np.flatnonzero(ok & (s < disarm_level))
    dec = np.zeros(n, bool); t0 = 0
    while t0 < n:
        i = np.searchsorted(up, t0)
        if i >= len(up): break
        a = up[i]
        j = np.searchsorted(dn, a + policy.min_dwell_bars)
        e = dn[j] if j < len(dn) else n
        dec[a:e] = True
        t0 = e + 1
    return dec, _after_warmup(dec, policy.warmup_bars)

rng = np.random.default_rng(7)
bad = tot = 0
cases = []
# random uniform, clustered/bursty, heavy NaN, all-NaN, constant, tiny
cases.append(rng.random(5000))
b = np.clip(np.cumsum(rng.normal(0,0.1,5000)),-3,3); cases.append(1/(1+np.exp(-b)))
c = rng.random(5000); c[rng.random(5000)<0.3] = np.nan; cases.append(c)
cases.append(np.full(50, np.nan)); cases.append(np.full(50, 0.5))
cases.append(np.array([])); cases.append(np.array([0.99])); cases.append(np.array([0.99,0.99]))
cases.append(np.array([np.nan,0.99,np.nan,np.nan,0.1,np.nan,0.99]))
for s in cases:
    for al, dl in [(0.99,0.9702),(0.5,0.49),(0.9,0.882),(np.inf,np.inf),(0.0,0.0),(1.0,0.5)]:
        for dw in (1,2,3,12,500):
            for wu in (0,1,2,13):
                pol = ArmPolicy.__new__(ArmPolicy)
                object.__setattr__(pol,'arm_q',0.99); object.__setattr__(pol,'disarm_q',0.97)
                object.__setattr__(pol,'min_dwell_bars',dw); object.__setattr__(pol,'warmup_bars',wu)
                r1 = arm_schedule(s, al, dl, pol); r2 = arm_vec(s, al, dl, pol)
                tot += 1
                if not (np.array_equal(r1[0],r2[0]) and np.array_equal(r1[1],r2[1])):
                    bad += 1
                    if bad < 4: print("MISMATCH", len(s), al, dl, dw, wu)
print(f"equivalence: {tot-bad}/{tot} configs identical  (dec AND armed)")

# --- incremental sorted history vs per-fold re-sort vs current _levels_from
GRID=(0.90,0.95,0.98,0.99,0.995,0.999); N=639_000; F=148
scores = rng.random(N); scores[rng.random(N)<0.001]=np.nan
def q_from_sorted(srt, q):
    n=len(srt); pos=q*(n-1); lo=int(np.floor(pos)); hi=min(lo+1,n-1)
    return float(srt[lo] + (pos-lo)*(srt[hi]-srt[lo]))
# exactness vs np.quantile
h = scores[:320_000]; fin = np.sort(h[np.isfinite(h)])
err = max(abs(q_from_sorted(fin,q) - float(np.quantile(h[np.isfinite(h)],q))) for q in GRID+tuple(q*0.98 for q in GRID))
print(f"quantile-from-sorted max abs error vs np.quantile: {err:.3g}")

bounds = np.linspace(0,N,F+1).astype(int)
t=time.perf_counter()
for f in range(F):
    h = scores[:bounds[f]]
    for q in GRID: _levels_from(h, q, q*0.98)
    _levels_from(h, 0.99, 0.9702)
print(f"current: 7x _levels_from per fold, all {F} folds        : {time.perf_counter()-t:6.2f} s")

t=time.perf_counter()
for f in range(F):
    h = scores[:bounds[f]]
    fin = np.sort(h[np.isfinite(h)])
    if len(fin)>=100:
        [q_from_sorted(fin,q) for q in GRID]+[q_from_sorted(fin,q*0.98) for q in GRID]
print(f"sort history once per fold, 12 O(1) lookups            : {time.perf_counter()-t:6.2f} s")

t=time.perf_counter()
srt = np.empty(0)
for f in range(F):
    new = scores[bounds[f-1] if f else 0:bounds[f]] if f else scores[:bounds[0]]
    new = np.sort(new[np.isfinite(new)])
    srt = np.sort(np.concatenate([srt,new]), kind="stable")   # timsort merges runs
    if len(srt)>=100:
        [q_from_sorted(srt,q) for q in GRID]+[q_from_sorted(srt,q*0.98) for q in GRID]
print(f"incremental merge of sorted history, 12 O(1) lookups   : {time.perf_counter()-t:6.2f} s")

# duplicate sort_values cost
folds = np.repeat(np.arange(F), N//F + 1)[:N]
df = pd.DataFrame({"ts_ms": np.sort(rng.random(N))*1e12,
                   "dt": pd.date_range("2024-01-01", periods=N, freq="5min"),
                   "day": np.arange(N)//288, "fold": folds, "y": (rng.random(N)<0.015).astype(float),
                   "p": scores})
t=time.perf_counter()
for _ in range(3): df.sort_values("ts_ms").reset_index(drop=True)
print(f"sort_values+reset_index on {N:,}x6 (done 2x in a run)  : {(time.perf_counter()-t)/3*1e3:6.1f} ms each")
