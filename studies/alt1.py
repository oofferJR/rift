"""Has the perp funding crowding moved to alts, or drained everywhere?

CONTRACT 42 found the BTC funding-triggered carry works and is dormant: the
`funding_ann > 30%` trigger has not fired since 2024, mean funding has fallen
from 30.6% (2021) to 3.4% (2026), and the unconditional carry is now negative.
The obvious next question is whether that is a BTC story or a market story. If
leverage crowding simply migrated to alts, the same trigger should still be
firing there.

This script answers the AVAILABILITY half, which needs funding data only and is
decisive on its own: if the trigger never fires anywhere, no amount of basis
work makes a trade. Profitability comes after, and only if there is something to
price.

Two traps handled rather than assumed:

  1. FUNDING INTERVAL IS NOT 8 HOURS EVERYWHERE. Binance moved several alts to
     4-hourly funding, and some high-volatility listings to 2h or 1h. The
     monthly files carry `funding_interval_hours` per settlement, so each row is
     annualized by its OWN interval: rate * (24/h) * 365. Annualizing every
     symbol at 3*365 the way BTC is done would overstate a 4h alt by 2x and a
     1h alt by 8x -- it would manufacture exactly the result this script is
     looking for.
  2. A MISSING MONTH IS A LISTING DATE, NOT A GAP. Most of these listed well
     after BTC, so a 404 before listing is the correct answer. What is not
     acceptable is a quietly short series, because every number here is a RATE
     over a window -- a symbol covering half the window would have its firing
     frequency computed against the wrong denominator. Coverage is printed per
     symbol and each year's rate uses that year's own settlement count.
"""
import warnings; warnings.filterwarnings("ignore")
import io, os, sys, zipfile, concurrent.futures as cf
import httpx, numpy as np, pandas as pd

S = "/private/tmp/claude-501/s/166282999828/scratchpad"
OUT = f"{S}/altf"; os.makedirs(OUT, exist_ok=True)
BASE = "https://data.binance.vision/data/futures/um/monthly/fundingRate"
SYMS = ["BTCUSDT", "ETHUSDT", "BNBUSDT", "SOLUSDT", "XRPUSDT", "ADAUSDT",
        "DOGEUSDT", "AVAXUSDT", "LINKUSDT", "DOTUSDT", "LTCUSDT", "ATOMUSDT",
        "NEARUSDT", "APTUSDT", "ARBUSDT", "OPUSDT", "SUIUSDT", "INJUSDT",
        "TIAUSDT", "FILUSDT"]
MONTHS = [str(m) for m in pd.period_range("2020-01", "2026-11", freq="M")]
COLS = ["calc_time", "funding_interval_hours", "last_funding_rate"]


def one(args):
    sym, m = args
    f = f"{OUT}/{sym}_{m}.parquet"
    if os.path.exists(f):
        return (sym, m, "cached")
    url = f"{BASE}/{sym}/{sym}-fundingRate-{m}.zip"
    try:
        r = httpx.get(url, timeout=90.0, follow_redirects=True)
        if r.status_code != 200:
            return (sym, m, f"http{r.status_code}")
        with zipfile.ZipFile(io.BytesIO(r.content)) as z:
            n = next(x for x in z.namelist() if x.endswith(".csv"))
            with z.open(n) as fh:
                head = fh.read(64).decode("utf-8", "replace").lstrip()
            with z.open(n) as fh:
                d = (pd.read_csv(fh, header=None, names=COLS)
                     if head[:1].isdigit() else pd.read_csv(fh))
        d.columns = [str(c).strip() for c in d.columns]
        ct = pd.to_numeric(d["calc_time"], errors="coerce")
        # Same per-file unit sniff as the kline fetch: these files switched
        # ms -> us mid-history, and one shared sniff throws whole years to 1970.
        unit = "us" if ct.dropna().median() > 1e14 else "ms"
        out = pd.DataFrame({
            "ts_ms": (ct if unit == "ms" else ct // 1000).astype("int64"),
            "ivl_h": pd.to_numeric(d["funding_interval_hours"], errors="coerce"),
            "rate": pd.to_numeric(d["last_funding_rate"], errors="coerce"),
        }).dropna()
        out.to_parquet(f, index=False)
        return (sym, m, f"{len(out)}")
    except Exception as e:
        return (sym, m, f"ERR {type(e).__name__}")


jobs = [(s, m) for s in SYMS for m in MONTHS]
print(f"{len(jobs)} symbol-months over {len(SYMS)} symbols", flush=True)
done, bad = 0, []
with cf.ThreadPoolExecutor(12) as ex:
    for sym, m, st in ex.map(one, jobs):
        done += 1
        if st.startswith("ERR"):
            bad.append((sym, m, st))
        if done % 300 == 0:
            print(f"  {done}/{len(jobs)}", flush=True)
if bad:
    print(f"  {len(bad)} hard errors, first few: {bad[:5]}", flush=True)

keep = {}
for s in SYMS:
    fs = sorted(f for f in os.listdir(OUT) if f.startswith(s + "_"))
    if not fs:
        print(f"  {s:10} NOTHING"); continue
    d = (pd.concat([pd.read_parquet(f"{OUT}/{f}") for f in fs], ignore_index=True)
         .drop_duplicates("ts_ms").sort_values("ts_ms").reset_index(drop=True))
    keep[s] = d

panel = pd.concat([v.assign(sym=k) for k, v in keep.items()], ignore_index=True)
panel["dt"] = pd.to_datetime(panel.ts_ms, unit="ms", utc=True)
panel["yr"] = panel.dt.dt.year
# Annualize by each settlement's OWN interval, not a global 8h assumption.
panel["ann"] = panel.rate * (24.0 / panel.ivl_h) * 365.0
panel.to_parquet(f"{S}/alt_funding.parquet", index=False)

print("\ncoverage and funding-interval history per symbol:", flush=True)
for s, d in keep.items():
    dt = pd.to_datetime(d.ts_ms, unit="ms", utc=True)
    iv = d.ivl_h.value_counts().sort_index()
    ivs = " ".join(f"{int(k)}h:{v:,}" for k, v in iv.items())
    print(f"  {s:10} {len(d):>7,} settlements  {dt.min():%Y-%m} -> {dt.max():%Y-%m}"
          f"   intervals {ivs}", flush=True)
print(f"\nSAVED {len(panel):,} settlements, {panel.sym.nunique()} symbols", flush=True)
print("ALT FUNDING FETCH DONE", flush=True)
