import sys
sys.path.insert(0, "/Users/jay/Library/Application Support/Claude/scratch-workspaces/291f9f49-51f9-4a94-8c58-d80c44eb33e4/6636ae68-ebff-4676-b47f-d7075ab0ffe4/scratch-2026-12-06-893ccc/rift")
import time, numpy as np, pandas as pd
sys.modules.pop("signal", None)
from signal.gate import arm_schedule, ArmPolicy
SEL=34_560; F=148; G=6
rng=np.random.default_rng(3); s=rng.random(SEL); s[rng.random(SEL)<0.001]=np.nan
pol=ArmPolicy(0.99,0.9702,12,2)
def t(f,n):
    a=time.perf_counter()
    for _ in range(n): f()
    return (time.perf_counter()-a)/n

# cheap fallback: hoist isfinite + iterate a python list
def arm_cheap(score, arm_level, disarm_level, policy):
    arr=np.asarray(score,dtype=float); n=len(arr)
    ok=np.isfinite(arr); xs=arr.tolist(); oks=ok.tolist()
    dwell=policy.min_dwell_bars
    dec=bytearray(n); on=False; held=0
    for i in range(n):
        if on:
            if oks[i] and held>=dwell and xs[i]<disarm_level: on=False
        elif oks[i] and xs[i]>=arm_level:
            on=True; held=0
        if on: dec[i]=1; held+=1
        else: held=0
    return np.frombuffer(bytes(dec),dtype=bool)
d_ref,_=arm_schedule(s,0.99,0.9702,pol); d_c=arm_cheap(s,0.99,0.9702,pol)
print("cheap-fallback matches:", np.array_equal(d_ref,d_c))
t0=t(lambda: arm_schedule(s,0.99,0.9702,pol),3); t1=t(lambda: arm_cheap(s,0.99,0.9702,pol),3)
print(f"arm_schedule as written {t0*1e3:6.1f} ms -> {t0*F*G:6.2f} s for 888 calls")
print(f"isfinite hoisted+list   {t1*1e3:6.1f} ms -> {t1*F*G:6.2f} s  ({t0/t1:.1f}x, 6-line change)")

# per-fold forward run cost (639k rows total across folds)
N=639_000; full=rng.random(N); full[rng.random(N)<0.001]=np.nan
t2=t(lambda: arm_schedule(full,0.99,0.9702,pol),1)
print(f"arm_schedule over all {N:,} fold rows once: {t2:5.2f} s (the per-fold forward pass, line 505)")

# in-loop .to_numpy()
df=pd.DataFrame({"y":(rng.random(N)<0.015).astype(float),"ts_ms":np.arange(N)*300_000.0})
win=np.arange(300_000,334_560)
t3=t(lambda: (df["y"].to_numpy()[win], df["ts_ms"].to_numpy()[win]),20)
yv=df["y"].to_numpy(); tv=df["ts_ms"].to_numpy()
t4=t(lambda: (yv[win], tv[win]),20)
print(f".to_numpy() inside loop {t3*1e6:6.1f} us/fold -> {t3*F*1e3:5.1f} ms total; hoisted {t4*1e6:5.1f} us -> {t4*F*1e3:4.1f} ms")
