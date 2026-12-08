"""Score the options idea with a measurement, not an opinion.

The question "is there an options edge in crypto" has one number at its centre:
the variance risk premium. Implied vol is what you are paid to sell; realized
vol over the life of the option is what it costs you. The premium is the gap.
Deribit publishes DVOL, its 30-day implied vol index, free and back to 2021, so
this is measurable today without buying an options tape.

Measured three ways, in the order that matters:

  1. Unconditional VRP. Is selling crypto vol paid at all?
  2. VRP conditional on a cascade having just happened. This is the direct
     translation of the reversal finding into vol space -- buying a 5% crash
     pays +71bps, and a 5% crash also spikes implied vol, so the question is
     whether SELLING vol after the spike is the same edge in a cleaner wrapper.
  3. The BTC-ETH vol spread, which is the "arb the volatility rather than the
     price" idea. Two assets whose vol is driven by the same flows should have
     a mean-reverting vol SPREAD even when neither vol level mean-reverts
     usefully.

Honest about what this is NOT: DVOL is an index, not a tradeable instrument.
Harvesting the premium means selling actual straddles or variance, which carries
transaction costs, margin, gamma risk and path dependency that an index cannot
show. A positive VRP here is a necessary condition for the trade, not a P&L.
And the sample is short -- crypto options liquidity is only a few years deep.
"""
import warnings; warnings.filterwarnings("ignore")
import time, httpx, numpy as np, pandas as pd
from rich.console import Console
from rich.table import Table

S = "/private/tmp/claude-501/s/166282999828/scratchpad"
URL = "https://www.deribit.com/api/v2/public/get_volatility_index_data"
c = Console(width=175, file=open(f"{S}/vol1.txt", "w"))


def dvol(cur: str) -> pd.DataFrame:
    """Page DVOL back to the start of the series, 90 days a request."""
    out, end = [], int(time.time() * 1000)
    with httpx.Client(timeout=45.0) as cl:
        for _ in range(40):
            start = end - 90 * 86400 * 1000
            r = cl.get(URL, params={"currency": cur, "start_timestamp": start,
                                    "end_timestamp": end, "resolution": "1D"})
            d = r.json().get("result", {}).get("data", [])
            if not d:
                break
            out.append(pd.DataFrame(d, columns=["ts", "o", "h", "l", "iv"]))
            end = start
            time.sleep(0.12)
    df = (pd.concat(out, ignore_index=True).drop_duplicates("ts")
            .sort_values("ts").reset_index(drop=True))
    df["day"] = pd.to_datetime(df.ts, unit="ms", utc=True).dt.date.astype(str)
    return df[["day", "iv"]]


iv = {cur: dvol(cur) for cur in ("BTC", "ETH")}
for k, v in iv.items():
    print(f"DVOL {k}: {len(v):,} days  {v.day.min()} -> {v.day.max()}", flush=True)

# Daily closes from the breadth panel, for forward realized vol.
p = pd.read_parquet(f"{S}/br_panel.parquet")
p["day"] = pd.to_datetime(p.ts_ms, unit="ms", utc=True).dt.date.astype(str)
px = (p[p.sym.isin(["BTCUSDT", "ETHUSDT"])]
      .sort_values("ts_ms").groupby(["sym", "day"]).close.last().reset_index())

rows = {}
for cur, sym in (("BTC", "BTCUSDT"), ("ETH", "ETHUSDT")):
    d = px[px.sym == sym][["day", "close"]].merge(iv[cur], on="day", how="inner")
    d = d.sort_values("day").reset_index(drop=True)
    r = np.log(d.close / d.close.shift(1))
    # Forward 30-day realized vol, annualised, in the same % units as DVOL.
    fwd = r.shift(-1).rolling(30).std().shift(-29) * np.sqrt(365) * 100
    d["rv_fwd"] = fwd
    d["vrp"] = d.iv - d.rv_fwd
    # A cascade flag from the same price series: a 5% drop in any single day.
    d["crash"] = (d.close / d.close.shift(1) - 1) <= -0.05
    d["iv_chg"] = d.iv - d.iv.shift(1)
    rows[cur] = d.dropna(subset=["rv_fwd"])

t = Table(title="1. Is selling crypto vol paid at all? (DVOL vs the realized vol "
                "that followed)", title_style="")
for col in ("asset", "days", "mean implied", "mean realized", "VRP",
            "median VRP", "% of days VRP>0", "worst VRP"):
    t.add_column(col, justify="right" if col != "asset" else "left")
for cur, d in rows.items():
    t.add_row(cur, f"{len(d):,}", f"{d.iv.mean():.1f}", f"{d.rv_fwd.mean():.1f}",
              f"[{'green' if d.vrp.mean()>0 else 'red'}]{d.vrp.mean():+.1f}[/]",
              f"{d.vrp.median():+.1f}", f"{(d.vrp>0).mean()*100:.0f}%",
              f"{d.vrp.min():+.1f}")
c.print(t)
c.print("[dim]Units are annualised vol points. +10 means implied averaged ten "
        "points above the vol that actually arrived.[/dim]\n")

t2 = Table(title="2. VRP after a cascade -- the reversal finding, in vol space",
           title_style="")
for col in ("asset", "state", "days", "mean implied", "mean realized", "VRP",
            "% VRP>0"):
    t2.add_column(col, justify="right" if col not in ("asset", "state") else "left")
for cur, d in rows.items():
    for lab, m in (("all days", d.crash | ~d.crash),
                   ("day after a -5% day", d.crash.shift(1).fillna(False)),
                   ("3 days after a -5% day",
                    d.crash.shift(1).fillna(False) | d.crash.shift(2).fillna(False)
                    | d.crash.shift(3).fillna(False)),
                   ("quiet (no -5% in 10d)",
                    ~d.crash.rolling(10).max().fillna(0).astype(bool))):
        g = d[m]
        if len(g) < 5:
            continue
        t2.add_row(cur, lab, f"{len(g):,}", f"{g.iv.mean():.1f}",
                   f"{g.rv_fwd.mean():.1f}",
                   f"[{'green' if g.vrp.mean()>0 else 'red'}]{g.vrp.mean():+.1f}[/]",
                   f"{(g.vrp>0).mean()*100:.0f}%")
c.print(t2)

# 3. The BTC-ETH vol spread.
j = (rows["BTC"][["day", "iv", "rv_fwd"]].rename(columns={"iv": "iv_b", "rv_fwd": "rv_b"})
     .merge(rows["ETH"][["day", "iv", "rv_fwd"]].rename(columns={"iv": "iv_e", "rv_fwd": "rv_e"}),
            on="day"))
j["sp"] = j.iv_e - j.iv_b
j["sp_z"] = (j.sp - j.sp.rolling(60).mean()) / j.sp.rolling(60).std()
j["sp_fwd5"] = j.sp.shift(-5) - j.sp
k = j.dropna(subset=["sp_z", "sp_fwd5"])
t3 = Table(title="3. BTC-ETH implied vol spread: does it mean-revert?",
           title_style="")
for col in ("spread z-score", "days", "mean spread", "mean 5d change in spread",
            "% that narrowed"):
    t3.add_column(col, justify="right" if col != "spread z-score" else "left")
for lab, m in (("z <= -1.5", k.sp_z <= -1.5), ("-1.5 < z < -0.5", k.sp_z.between(-1.5, -0.5)),
               ("|z| <= 0.5", k.sp_z.abs() <= 0.5),
               ("0.5 < z < 1.5", k.sp_z.between(0.5, 1.5)), ("z >= 1.5", k.sp_z >= 1.5)):
    g = k[m]
    if len(g) < 5:
        continue
    narrowed = ((g.sp_z > 0) & (g.sp_fwd5 < 0)) | ((g.sp_z < 0) & (g.sp_fwd5 > 0))
    t3.add_row(lab, f"{len(g):,}", f"{g.sp.mean():+.1f}", f"{g.sp_fwd5.mean():+.2f}",
               f"{narrowed.mean()*100:.0f}%")
c.print(t3)
c.print(f"[dim]ETH implied minus BTC implied, vol points. Mean reversion would "
        f"show as a negative 5-day change when z is high and positive when low. "
        f"Spread autocorrelation(1d) = {j.sp.autocorr(1):+.3f}, "
        f"half-life of the z-score = "
        f"{-np.log(2)/np.log(abs(k.sp_z.autocorr(1))):.1f} days.[/dim]")
c.file.close()
print(open(f"{S}/vol1.txt").read())
