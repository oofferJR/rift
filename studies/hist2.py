"""Resume the Aave V3 four-year liquidation pull, gap-explicit.

The first attempt stopped after 6 of 41 chunks. This picks up from the chunks
already on disk and finishes the rest.

One change from hist.py that matters: that script printed "GAVE UP" on a chunk
and then concatenated whatever it had, so a 250k-block hole in the middle of
2024 would show up as nothing worse than a slightly smaller event count. A
missing chunk is not a smaller history, it is a WRONG one -- every per-day and
per-year figure computed off it would be quietly biased low with no way to see
it from the output. So give-ups are recorded to a manifest, and the analysis
phase refuses to write the enriched file at all while any chunk is missing.
"""
import warnings; warnings.filterwarnings("ignore")
import sys, os, json, time, pandas as pd, numpy as np, data.aave as A
from loguru import logger
logger.remove(); logger.add(sys.stderr, level="WARNING")

S = "/private/tmp/claude-501/s/166282999828/scratchpad"
CH = f"{S}/chunks"; os.makedirs(CH, exist_ok=True)
STEP = 250_000
MANIFEST = f"{S}/hist_manifest.json"

rpc = A.Rpc(A.ARCHIVE_RPCS)
tip = int(rpc.call("eth_blockNumber", []), 16)
ranges = [(lo, min(lo + STEP - 1, tip))
          for lo in range(A.V3_FIRST_BLOCK, tip + 1, STEP)]
have = [r for r in ranges if os.path.exists(f"{CH}/{r[0]}_{r[1]}.parquet")]
print(f"tip {tip:,}  from {A.V3_FIRST_BLOCK:,}  {len(ranges)} chunks, "
      f"{len(have)} already on disk, {len(ranges)-len(have)} to fetch", flush=True)

t0 = time.time()
gave_up: list[tuple[int, int]] = []
for n, (lo, hi) in enumerate(ranges, 1):
    f = f"{CH}/{lo}_{hi}.parquet"
    if os.path.exists(f):
        continue
    for attempt in range(5):
        try:
            g = A.fetch_liquidations(lo, hi, rpc=rpc, progress_every=10_000)
            # An empty range is a real answer; record it so we never refetch it.
            A._write_parquet(g if not g.empty else pd.DataFrame(columns=["block"]), f)
            el = time.time() - t0
            print(f"  [{n}/{len(ranges)}] {lo:,}-{hi:,}: {len(g):,}  "
                  f"({el/60:.1f}m elapsed)", flush=True)
            break
        except Exception as e:
            print(f"  [{n}/{len(ranges)}] {lo:,}-{hi:,} attempt {attempt+1} failed: "
                  f"{type(e).__name__} {str(e)[:90]}", flush=True)
            time.sleep(5 * (attempt + 1))   # these are free endpoints; back off
    else:
        print(f"  [{n}/{len(ranges)}] {lo:,}-{hi:,} GAVE UP", flush=True)
        gave_up.append((lo, hi))

missing = [r for r in ranges
           if not os.path.exists(f"{CH}/{r[0]}_{r[1]}.parquet")]
json.dump({"tip": tip, "step": STEP, "chunks": len(ranges),
           "missing": missing, "gave_up": gave_up},
          open(MANIFEST, "w"), indent=1)
print(f"\nFETCH DONE in {(time.time()-t0)/60:.1f}m  "
      f"rpc calls {rpc.calls:,}  dropped {rpc.dropped}", flush=True)
if missing:
    print(f"!! {len(missing)} CHUNKS MISSING -- history is NOT complete:", flush=True)
    for lo, hi in missing:
        print(f"   {lo:,}-{hi:,}", flush=True)
    print("Not writing aave_hist.parquet. Re-run to retry the holes.", flush=True)
    sys.exit(1)

parts = [A._read_parquet(f"{CH}/{lo}_{hi}.parquet") for lo, hi in ranges]
raw = pd.concat([p for p in parts if len(p)], ignore_index=True)
raw = raw.sort_values(["block", "log_index"]).reset_index(drop=True)
print(f"\nRAW EVENTS {len(raw):,}  blocks {raw.block.min():,}-{raw.block.max():,}",
      flush=True)
A._write_parquet(raw, f"{S}/aave_raw.parquet")

raw = A.attach_block_times_sparse(raw)
raw["year"] = raw["dt"].dt.year
print("per year:\n" + raw.year.value_counts().sort_index().to_string(), flush=True)

# Reserve config is governance-mutable: enrich each year at ITS OWN median block
# rather than applying today's liquidation bonus to 2023 events.
out, failed = [], []
for y, g in raw.groupby("year"):
    blk = int(g["block"].median())
    print(f"enrich {y} @ block {blk:,} ({len(g):,})", flush=True)
    try:
        out.append(A.price_liquidations(A.enrich(g, block=blk)))
    except Exception as e:
        print(f"  {y} FAILED {type(e).__name__} {str(e)[:120]}", flush=True)
        failed.append(y)
df = pd.concat(out, ignore_index=True)
A._write_parquet(df, f"{S}/aave_hist.parquet")
print(f"\nSAVED {len(df):,} of {len(raw):,} raw  "
      f"priced {df.revenue_usd.notna().sum():,}", flush=True)
if failed:
    print(f"!! enrichment failed for years {failed} -- those events are NOT in "
          f"the saved file", flush=True)
print(f"debt ${df.debt_usd.sum():,.0f}  revenue ${df.revenue_usd.sum():,.0f}",
      flush=True)
print("HIST DONE", flush=True)
