"""Pull 5m perp closes for the liquid complex, for the breadth test.

Only ts and close are kept. The reversal rule needs a trailing hourly return and
a forward return, and nothing else, so carrying 12 columns per symbol for 20
symbols would cost gigabytes to compute two differences.

Missing months are expected, not an error: most of these listed well after BTC,
so a 404 before a symbol's listing date is the correct answer and is recorded as
such. What is NOT acceptable is silently returning a short series -- the whole
breadth claim is a count of opportunities, so a symbol that quietly covers half
the window would understate its own firing rate. Coverage per symbol is printed.
"""
import warnings; warnings.filterwarnings("ignore")
import io, os, sys, zipfile, concurrent.futures as cf
import httpx, pandas as pd, numpy as np

S = "/private/tmp/claude-501/s/166282999828/scratchpad"
OUT = f"{S}/br"; os.makedirs(OUT, exist_ok=True)
BASE = "https://data.binance.vision/data/futures/um/monthly/klines"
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
    url = f"{BASE}/{sym}/5m/{sym}-5m-{m}.zip"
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
        # Per-file unit sniff. Same trap as the spot klines: these files switched
        # ms -> us mid-history and one shared sniff throws whole years to 1970.
        unit = "us" if ot.dropna().median() > 1e14 else "ms"
        # Convert ARITHMETICALLY, never via datetime. `to_datetime(...).astype(
        # "int64")` does not return nanoseconds on pandas 3 -- it returns
        # whatever unit the dtype inferred, microseconds here, so the usual
        # `// 10**6` silently produced SECONDS labelled as milliseconds and put
        # every bar in 1970. data/align.py already says not to do this and the
        # repo carries two regression guards for it; this is that same trap.
        out = pd.DataFrame({
            "ts_ms": (ot if unit == "ms" else ot // 1000).astype("int64"),
            "close": pd.to_numeric(d["close"], errors="coerce"),
        }).dropna()
        out.to_parquet(f, index=False)
        return (sym, m, f"{len(out)}")
    except Exception as e:
        return (sym, m, f"ERR {type(e).__name__}")


jobs = [(s, m) for s in SYMS for m in MONTHS]
print(f"{len(jobs)} symbol-months over {len(SYMS)} symbols", flush=True)
done = 0
with cf.ThreadPoolExecutor(12) as ex:
    for sym, m, st in ex.map(one, jobs):
        done += 1
        if done % 200 == 0:
            print(f"  {done}/{len(jobs)}", flush=True)

print("\ncoverage per symbol:", flush=True)
keep = {}
for s in SYMS:
    fs = sorted(f for f in os.listdir(OUT) if f.startswith(s + "_"))
    if not fs:
        print(f"  {s:10} NOTHING"); continue
    d = pd.concat([pd.read_parquet(f"{OUT}/{f}") for f in fs],
                  ignore_index=True).drop_duplicates("ts_ms").sort_values("ts_ms")
    keep[s] = d
    dt = pd.to_datetime(d.ts_ms, unit="ms", utc=True)
    print(f"  {s:10} {len(d):>8,} bars  {dt.min():%Y-%m} -> {dt.max():%Y-%m}  "
          f"{len(fs)} months", flush=True)

panel = pd.concat([v.assign(sym=k) for k, v in keep.items()], ignore_index=True)
panel.to_parquet(f"{S}/br_panel.parquet", index=False)
print(f"\nSAVED {len(panel):,} rows, {panel.sym.nunique()} symbols", flush=True)
print("BREADTH FETCH DONE", flush=True)
