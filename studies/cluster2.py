"""Re-price the matched cascade/control windows. Day list reused from cluster.parquet.

The first pass reported $0 of debt everywhere: `price_liquidations` derives the
pricing day from `dt`, and `dt` only exists after block timestamps are attached.
No timestamps were fetched, so every row priced to NaN and every sum to zero.
Each window is exactly one UTC day by construction, so the day is assigned
directly -- exact for daily pricing, and zero RPC calls.
"""
import warnings; warnings.filterwarnings("ignore")
import sys, math, numpy as np, pandas as pd
from itertools import product
import data.aave as A
from loguru import logger
logger.remove(); logger.add(sys.stderr, level="ERROR")
S = "/private/tmp/claude-501/s/166282999828/scratchpad"

prev = pd.read_parquet(f"{S}/cluster.parquet")
rpc = A.Rpc(A.ARCHIVE_RPCS)
tip = int(rpc.call("eth_blockNumber", []), 16)
anchors = np.linspace(A.V3_FIRST_BLOCK, tip, 24).round().astype(int).tolist()
res = A.map_calls([("eth_getBlockByNumber", [hex(b), False]) for b in anchors],
                  validate=lambda p, r: isinstance(r, dict)
                  and int(r.get("number", "0x0"), 16) == int(p[0], 16), label="anchors")
bs = [b for b, r in zip(anchors, res) if isinstance(r, dict) and r.get("timestamp")]
ts = [int(r["timestamp"], 16) for r in res if isinstance(r, dict) and r.get("timestamp")]
block_at = lambda d: int(np.interp(pd.Timestamp(d).timestamp(), ts, bs))

rows = []
for _, r in prev.iterrows():
    day = pd.Timestamp(r["day"])
    lo, hi = block_at(day), block_at(day + pd.Timedelta(days=1)) - 1
    g = A.fetch_liquidations(lo, hi, rpc=rpc, progress_every=10_000)
    rec = {"kind": r["kind"], "day": day.date(), "btc_ret_pct": r["btc_ret_pct"],
           "oi_turnover": r["oi_turnover"], "n": len(g)}
    if g.empty:
        rec |= {"debt_usd": 0.0, "revenue_usd": 0.0, "liquidators": 0}
    else:
        # one UTC day per window, so the pricing day is known without any
        # per-block timestamp lookup
        g = g.copy()
        g["ts_ms"] = int(day.timestamp() * 1000)
        g["dt"] = pd.to_datetime(g["ts_ms"], unit="ms", utc=True)
        g = A.price_liquidations(A.enrich(g, rpc=rpc, block=int(g["block"].median())))
        rec |= {"debt_usd": float(g["debt_usd"].sum(skipna=True)),
                "revenue_usd": float(g["revenue_usd"].sum(skipna=True)),
                "liquidators": int(g["liquidator"].nunique()),
                "priced_share": float(g["debt_usd"].notna().mean())}
    rows.append(rec)
    print(f"  {r['kind']:7s} {day:%Y-%m-%d}  btc {r['btc_ret_pct']:+6.2f}%  "
          f"n={rec['n']:<5d} debt ${rec['debt_usd']:>14,.0f}  "
          f"rev ${rec['revenue_usd']:>11,.0f}  liqs={rec['liquidators']}", flush=True)

out = pd.DataFrame(rows)
out.to_parquet(f"{S}/cluster2.parquet")
c, k = out[out.kind == "cascade"], out[out.kind == "control"]
print("\n" + "=" * 86, flush=True)
for col in ("n", "debt_usd", "revenue_usd", "liquidators"):
    cm, km = c[col].median(), k[col].median()
    u = sum((a > b) + 0.5 * (a == b) for a, b in product(c[col], k[col]))
    n1, n2 = len(c), len(k)
    z = (u - n1 * n2 / 2) / math.sqrt(n1 * n2 * (n1 + n2 + 1) / 12)
    p = 2 * (1 - 0.5 * (1 + math.erf(abs(z) / math.sqrt(2))))
    print(f"{col:12s} cascade {cm:>14,.0f}  control {km:>12,.0f}  "
          f"ratio {cm/max(km,1e-9):>8.1f}x   MW AUC {u/(n1*n2):.3f}  z {z:+.2f}  p {p:.4f}",
          flush=True)
print(f"\ncascade total debt ${c.debt_usd.sum():,.0f}   revenue ${c.revenue_usd.sum():,.0f}", flush=True)
print(f"control total debt ${k.debt_usd.sum():,.0f}   revenue ${k.revenue_usd.sum():,.0f}", flush=True)
print("CLUSTER2 DONE", flush=True)
