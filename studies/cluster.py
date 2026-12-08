"""Do Aave liquidations fire on the same days as BTC perp cascades?

Matched design: the N worst BTC cascade days by OI turnover, against N control
days drawn from the same period and the same weekday distribution. Fetching
four years of Aave history to answer this would be 2,000 sequential log pages;
20 one-day windows is 40.
"""
import warnings; warnings.filterwarnings("ignore")
import sys, numpy as np, pandas as pd
import data.aave as A
from data.panel import build_panel, day_range
from loguru import logger
logger.remove(); logger.add(sys.stderr, level="ERROR")

N = 10
rpc = A.Rpc(A.ARCHIVE_RPCS)

# --- date <-> block, from measured anchors (no 12s/block assumption needed) ---
tip = int(rpc.call("eth_blockNumber", []), 16)
anchors = np.linspace(A.V3_FIRST_BLOCK, tip, 24).round().astype(int).tolist()
res = A.map_calls([("eth_getBlockByNumber", [hex(b), False]) for b in anchors],
                  validate=lambda p, r: isinstance(r, dict)
                  and int(r.get("number", "0x0"), 16) == int(p[0], 16),
                  label="anchors")
bs = [b for b, r in zip(anchors, res) if isinstance(r, dict) and r.get("timestamp")]
ts = [int(r["timestamp"], 16) for r in res if isinstance(r, dict) and r.get("timestamp")]
print(f"{len(bs)} anchors, blocks {bs[0]:,}-{bs[-1]:,}", flush=True)

def block_at(day: pd.Timestamp) -> int:
    return int(np.interp(day.timestamp(), ts, bs))

# --- pick cascade days and matched controls --------------------------------
end = pd.Timestamp("2026-12-04")
p = build_panel(day_range(pd.Timestamp("2023-02-01").date(), end.date()))
d = (p.groupby("day")
      .agg(liq_turnover=("liq_turnover_1d", "max"),
           ret=("perp", lambda s: s.iloc[-1] / s.iloc[0] - 1.0)))
d.index = pd.to_datetime(d.index)
d = d.dropna(subset=["liq_turnover"])
casc = d.nlargest(N, "liq_turnover")

rng = np.random.default_rng(7)
pool = d.drop(index=casc.index)
# match on weekday so a weekend effect cannot explain the result
ctrl_idx = []
for day in casc.index:
    same = pool[(pool.index.dayofweek == day.dayofweek)
                & ~pool.index.isin(ctrl_idx)]
    ctrl_idx.append(same.index[rng.integers(len(same))])
ctrl = d.loc[ctrl_idx]

def aave_day(day: pd.Timestamp) -> dict:
    lo, hi = block_at(day), block_at(day + pd.Timedelta(days=1)) - 1
    g = A.fetch_liquidations(lo, hi, rpc=rpc, progress_every=10_000)
    if g.empty:
        return {"n": 0, "debt_usd": 0.0, "revenue_usd": 0.0, "liquidators": 0}
    g = A.price_liquidations(A.enrich(g, rpc=rpc, block=int(g["block"].median())))
    return {"n": len(g), "debt_usd": float(g["debt_usd"].sum()),
            "revenue_usd": float(g["revenue_usd"].sum()),
            "liquidators": int(g["liquidator"].nunique())}

rows = []
for label, frame in (("cascade", casc), ("control", ctrl)):
    for day, r in frame.iterrows():
        try:
            a = aave_day(day)
        except Exception as e:
            print(f"  {day:%Y-%m-%d} FAILED {type(e).__name__} {str(e)[:70]}", flush=True)
            continue
        rows.append({"kind": label, "day": day.date(), "btc_ret_pct": r["ret"] * 100,
                     "oi_turnover": r["liq_turnover"], **a})
        print(f"  {label:7s} {day:%Y-%m-%d}  btc {r['ret']*100:+6.2f}%  "
              f"aave n={a['n']:<4d} debt ${a['debt_usd']:>12,.0f}  "
              f"liqs={a['liquidators']}", flush=True)

out = pd.DataFrame(rows)
out.to_parquet("/private/tmp/claude-501/s/166282999828/scratchpad/cluster.parquet")
print("\n" + "=" * 78, flush=True)
c, k = out[out.kind == "cascade"], out[out.kind == "control"]
for col in ("n", "debt_usd", "revenue_usd", "liquidators"):
    print(f"{col:13s} cascade median {c[col].median():>14,.0f}   "
          f"control median {k[col].median():>12,.0f}   "
          f"ratio {(c[col].median() / max(k[col].median(), 1e-9)):>7.1f}x", flush=True)

# Mann-Whitney U on debt repaid, exact enough at n=10 vs 10
from itertools import product
u = sum((a > b) + 0.5 * (a == b) for a, b in product(c.debt_usd, k.debt_usd))
n1, n2 = len(c), len(k)
mu, sd = n1 * n2 / 2, np.sqrt(n1 * n2 * (n1 + n2 + 1) / 12)
z = (u - mu) / sd
print(f"\nMann-Whitney U={u:.1f}  z={z:+.2f}  "
      f"AUC={u/(n1*n2):.3f}  two-sided p={2*(1-0.5*(1+__import__("math").erf(abs(z)/np.sqrt(2)))):.4f}",
      flush=True)
print("CLUSTER DONE", flush=True)
