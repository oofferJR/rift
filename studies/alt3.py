"""Spot 1h closes for the alt complex, to build the basis the carry is priced on.

The perp side is already on disk (br_panel.parquet, 5m closes, 20 symbols). What
is missing is spot, because `basis_bps` in the repo's panel is perp vs BINANCE
SPOT -- the basis you can actually lift -- not perp vs the composite index.
data/panel.py:89 draws that distinction and this follows it.

1h, not 5m. Entries are at funding settlements (8h, or 4h on TIAUSDT) and holds
run 1 to 14 days, so an hourly grid resolves every entry and exit exactly while
costing a twelfth of the bytes. Settlements are hour-aligned, so no entry falls
between bars.

A spot pair can list later than its perp, or not exist at all; that is a real
gap in the tradeable basis rather than a fetch failure, so it is reported per
symbol and the join is inner.
"""
import warnings; warnings.filterwarnings("ignore")
import io, os, sys, zipfile, concurrent.futures as cf
import httpx, numpy as np, pandas as pd

S = "/private/tmp/claude-501/s/166282999828/scratchpad"
OUT = f"{S}/alts"; os.makedirs(OUT, exist_ok=True)
BASE = "https://data.binance.vision/data/spot/monthly/klines"
SYMS = ["BTCUSDT", "ETHUSDT", "BNBUSDT", "SOLUSDT", "XRPUSDT", "ADAUSDT",
        "DOGEUSDT", "AVAXUSDT", "LINKUSDT", "DOTUSDT", "LTCUSDT", "ATOMUSDT",
        "NEARUSDT", "APTUSDT", "ARBUSDT", "OPUSDT", "SUIUSDT", "INJUSDT",
        "TIAUSDT", "FILUSDT"]
MONTHS = [str(m) for m in pd.period_range("2020-01", "2026-11", freq="M")]
COLS = ["open_time", "open", "high", "low", "close", "volume", "close_time",
        "qv", "n", "tbb", "tbq", "ignore"]


def one(args):
    sym, m = args
    f = f"{OUT}/{sym}_{m}.parquet"
    if os.path.exists(f):
        return (sym, m, "cached")
    url = f"{BASE}/{sym}/1h/{sym}-1h-{m}.zip"
    try:
        r = httpx.get(url, timeout=120.0, follow_redirects=True)
        if r.status_code != 200:
            return (sym, m, f"http{r.status_code}")
        with zipfile.ZipFile(io.BytesIO(r.content)) as z:
            n = next(x for x in z.namelist() if x.endswith(".csv"))
            with z.open(n) as fh:
                head = fh.read(64).decode("utf-8", "replace").lstrip()
            with z.open(n) as fh:
                d = (pd.read_csv(fh, header=None, names=COLS)
                     if head[:1].isdigit() else pd.read_csv(fh))
        ot = pd.to_numeric(d["open_time"], errors="coerce")
        # Per-file unit sniff, converted ARITHMETICALLY. The spot klines switched
        # ms -> us mid-history, and routing through to_datetime().astype("int64")
        # does not yield nanoseconds on pandas 3 -- it yields the inferred unit,
        # which silently relabels whole years as 1970. data/align.py says the
        # same; the repo carries two regression guards for this exact trap.
        unit = "us" if ot.dropna().median() > 1e14 else "ms"
        out = pd.DataFrame({
            "ts_ms": (ot if unit == "ms" else ot // 1000).astype("int64"),
            "spot": pd.to_numeric(d["close"], errors="coerce"),
        }).dropna()
        out.to_parquet(f, index=False)
        return (sym, m, f"{len(out)}")
    except Exception as e:
        return (sym, m, f"ERR {type(e).__name__}")


jobs = [(s, m) for s in SYMS for m in MONTHS]
print(f"{len(jobs)} symbol-months over {len(SYMS)} symbols", flush=True)
done, bad = 0, []
for attempt in (1, 2):
    bad = []
    with cf.ThreadPoolExecutor(12) as ex:
        for sym, m, st in ex.map(one, jobs):
            done += 1
            if st.startswith("ERR"):
                bad.append((sym, m, st))
            if done % 400 == 0:
                print(f"  {done}", flush=True)
    if not bad:
        break
    print(f"  attempt {attempt}: {len(bad)} transient errors, retrying those",
          flush=True)
    jobs = [(s, m) for s, m, _ in bad]
if bad:
    print(f"  STILL FAILING after retry: {bad}", flush=True)

print("\nspot coverage per symbol:", flush=True)
keep = {}
for s in SYMS:
    fs = sorted(f for f in os.listdir(OUT) if f.startswith(s + "_"))
    if not fs:
        print(f"  {s:10} NO SPOT PAIR"); continue
    d = (pd.concat([pd.read_parquet(f"{OUT}/{f}") for f in fs], ignore_index=True)
         .drop_duplicates("ts_ms").sort_values("ts_ms").reset_index(drop=True))
    keep[s] = d
    dt = pd.to_datetime(d.ts_ms, unit="ms", utc=True)
    print(f"  {s:10} {len(d):>7,} hourly bars  {dt.min():%Y-%m} -> {dt.max():%Y-%m}",
          flush=True)

sp = pd.concat([v.assign(sym=k) for k, v in keep.items()], ignore_index=True)

# Perp hourly closes out of the 5m panel already on disk. The bar label is an
# OPEN time in both files, but the two `close` fields are 55 minutes apart: a 5m
# bar labelled :00 closes at :05, while a 1h bar labelled :00 closes at :60. So
# the perp bar to take is the one labelled :55, whose close lands exactly on the
# spot bar's close. Matching the labels instead compares a perp price at :05
# against a spot price an hour later, which is not a basis at all -- it is an
# hourly return, and it inflated BTC's basis sd to 63bps against the 1-8bps the
# repo's own minute-aligned panel reports. That check is what caught it.
pp = pd.read_parquet(f"{S}/br_panel.parquet")
pp = pp[pp.ts_ms % 3_600_000 == 3_300_000][["ts_ms", "sym", "close"]].rename(
    columns={"close": "perp"})
pp["ts_ms"] = pp.ts_ms - 3_300_000      # re-label to the hour the spot bar uses

b = sp.merge(pp, on=["ts_ms", "sym"], how="inner")
b["basis_bps"] = (b.perp / b.spot - 1.0) * 1e4
b = b.sort_values(["sym", "ts_ms"]).reset_index(drop=True)
b.to_parquet(f"{S}/alt_basis.parquet", index=False)

print("\njoined basis per symbol (perp vs spot, bps):", flush=True)
for s in SYMS:
    d = b[b.sym == s]
    if not len(d):
        print(f"  {s:10} NO OVERLAP"); continue
    dt = pd.to_datetime(d.ts_ms, unit="ms", utc=True)
    print(f"  {s:10} {len(d):>7,} hours  {dt.min():%Y-%m} -> {dt.max():%Y-%m}  "
          f"mean {d.basis_bps.mean():+6.2f}  sd {d.basis_bps.std():6.2f}  "
          f"p1 {d.basis_bps.quantile(.01):+7.1f}  p99 {d.basis_bps.quantile(.99):+6.1f}",
          flush=True)
print(f"\nSAVED {len(b):,} symbol-hours", flush=True)
print("ALT BASIS DONE", flush=True)
