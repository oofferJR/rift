import warnings; warnings.filterwarnings("ignore")
import sys, os, pandas as pd, numpy as np, data.aave as A
from loguru import logger
logger.remove(); logger.add(sys.stderr, level="WARNING")
S = "/private/tmp/claude-501/s/166282999828/scratchpad"
CH = f"{S}/chunks"; os.makedirs(CH, exist_ok=True)
STEP = 250_000   # ~5 weeks of blocks per checkpoint

rpc = A.Rpc(A.ARCHIVE_RPCS)
tip = int(rpc.call("eth_blockNumber", []), 16)
print(f"tip {tip:,}  from {A.V3_FIRST_BLOCK:,}  "
      f"{(tip-A.V3_FIRST_BLOCK)//STEP+1} chunks", flush=True)

for lo in range(A.V3_FIRST_BLOCK, tip + 1, STEP):
    hi = min(lo + STEP - 1, tip)
    f = f"{CH}/{lo}_{hi}.parquet"
    if os.path.exists(f):
        continue
    for attempt in range(4):
        try:
            g = A.fetch_liquidations(lo, hi, rpc=rpc, progress_every=10_000)
            # An empty range is a real answer; record it so we never refetch it.
            A._write_parquet(g if not g.empty else pd.DataFrame(columns=["block"]), f)
            print(f"  {lo:,}-{hi:,}: {len(g):,}", flush=True)
            break
        except Exception as e:
            print(f"  {lo:,}-{hi:,} attempt {attempt+1} failed: {type(e).__name__} "
                  f"{str(e)[:90]}", flush=True)
    else:
        print(f"  {lo:,}-{hi:,} GAVE UP", flush=True)

parts = [A._read_parquet(f"{CH}/{n}") for n in sorted(os.listdir(CH))
         if n.endswith(".parquet")]
raw = pd.concat([p for p in parts if len(p)], ignore_index=True)
raw = raw.sort_values(["block", "log_index"]).reset_index(drop=True)
print(f"\nRAW EVENTS {len(raw):,}", flush=True)
A._write_parquet(raw, f"{S}/aave_raw.parquet")

raw = A.attach_block_times_sparse(raw)
raw["year"] = raw["dt"].dt.year
print("per year:\n" + raw.year.value_counts().sort_index().to_string(), flush=True)

# Reserve config is governance-mutable: enrich each year at ITS OWN median block
# rather than applying today's parameters to 2023 events.
out = []
for y, g in raw.groupby("year"):
    blk = int(g["block"].median())
    print(f"enrich {y} @ block {blk:,} ({len(g):,})", flush=True)
    try:
        out.append(A.price_liquidations(A.enrich(g, block=blk)))
    except Exception as e:
        print(f"  {y} FAILED {type(e).__name__} {str(e)[:90]}", flush=True)
df = pd.concat(out, ignore_index=True)
A._write_parquet(df, f"{S}/aave_hist.parquet")
print(f"\nSAVED {len(df):,}  priced {df.revenue_usd.notna().sum():,}", flush=True)
print(f"debt ${df.debt_usd.sum():,.0f}  revenue ${df.revenue_usd.sum():,.0f}", flush=True)
print("HIST DONE", flush=True)
