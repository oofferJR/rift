"""Full history: metrics starts 2020-09-01, which is the binding constraint."""
import sys, time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, timedelta
sys.path.insert(0, "/Users/jay/Library/Application Support/Claude/scratch-workspaces/291f9f49-51f9-4a94-8c58-d80c44eb33e4/6636ae68-ebff-4676-b47f-d7075ab0ffe4/scratch-2026-12-06-893ccc/rift")
from data.futures import (load_premium_index, load_mark_price, load_futures_klines,
                          load_metrics, load_book_depth, load_funding)
from data.sources import load_binance_klines

end, start = date(2026, 12, 4), date(2020, 9, 1)
days = [start + timedelta(days=i) for i in range((end - start).days + 1)]
DEPTH_FROM = date(2023, 1, 1)

def one(d):
    miss = []
    for name, fn in [("prem", load_premium_index), ("mark", load_mark_price),
                     ("fkl", load_futures_klines), ("met", load_metrics)]:
        try: fn("BTCUSDT", d)
        except Exception as e: miss.append(name)
    try: load_binance_klines("BTCUSDT", d, "1m")
    except Exception: miss.append("spot")
    if d >= DEPTH_FROM:
        try: load_book_depth("BTCUSDT", d)
        except Exception: miss.append("dep")
    return d, miss

t0 = time.time(); fails = {}
with ThreadPoolExecutor(max_workers=12) as ex:
    futs = [ex.submit(one, d) for d in days]
    for i, f in enumerate(as_completed(futs), 1):
        d, miss = f.result()
        for m in miss: fails.setdefault(m, []).append(d.isoformat())
        if i % 200 == 0:
            print(f"  {i}/{len(days)} elapsed={time.time()-t0:.0f}s", flush=True)
print(f"DONE days={len(days)} elapsed={time.time()-t0:.0f}s")
for k, v in sorted(fails.items()):
    print(f"  missing {k}: {len(v)} days  e.g. {v[:4]}")

ms = sorted({d.strftime('%Y-%m') for d in days}); bad=[]
for m in ms:
    try: load_funding("BTCUSDT", m)
    except Exception: bad.append(m)
print(f"  funding: {len(ms)-len(bad)}/{len(ms)} months  missing={bad}")
