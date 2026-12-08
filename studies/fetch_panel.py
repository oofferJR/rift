"""Download the continuous futures panel. Small files only; bookDepth is the big one."""
import sys, time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, timedelta
sys.path.insert(0, "/Users/jay/Library/Application Support/Claude/scratch-workspaces/291f9f49-51f9-4a94-8c58-d80c44eb33e4/6636ae68-ebff-4676-b47f-d7075ab0ffe4/scratch-2026-12-06-893ccc/rift")
from data.futures import (load_premium_index, load_mark_price, load_futures_klines,
                          load_metrics, load_book_depth, load_funding)

end = date(2026, 12, 4)
start = end - timedelta(days=180)
days = [start + timedelta(days=i) for i in range((end - start).days + 1)]

def one(d):
    got, miss = [], []
    for name, fn in [("prem", load_premium_index), ("mark", load_mark_price),
                     ("fkl", load_futures_klines), ("met", load_metrics),
                     ("dep", load_book_depth)]:
        try:
            fn("BTCUSDT", d); got.append(name)
        except Exception as e:
            miss.append(f"{name}:{type(e).__name__}")
    return d, got, miss

t0 = time.time()
ok = 0; fails = {}
with ThreadPoolExecutor(max_workers=10) as ex:
    futs = {ex.submit(one, d): d for d in days}
    for i, f in enumerate(as_completed(futs), 1):
        d, got, miss = f.result()
        if len(got) == 5: ok += 1
        for m in miss: fails.setdefault(m.split(":")[0], []).append(d.isoformat())
        if i % 20 == 0:
            print(f"  {i}/{len(days)} complete={ok} elapsed={time.time()-t0:.0f}s", flush=True)

print(f"\ndays={len(days)} fully_complete={ok} elapsed={time.time()-t0:.0f}s")
for k, v in fails.items():
    print(f"  missing {k}: {len(v)} days  e.g. {v[:3]}")

for m in sorted({d.strftime("%Y-%m") for d in days}):
    try:
        f = load_funding("BTCUSDT", m); print(f"  funding {m}: {len(f)} rows")
    except Exception as e: print(f"  funding {m}: FAIL {e}")
