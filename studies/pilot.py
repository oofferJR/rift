"""Pilot: what does a NON-cascade day actually contribute?

Scoping the full 2,286-day pull ran into a power problem -- per-day capture has
an sd of 44bps on cascade days, so even the complete history gives a 95% CI of
+/-1.83bps/day against a decision threshold of 1.95. Estimating the MEAN is
close to hopeless by design.

But the mean may be the wrong question. On a quiet day a 3-sigma deviation
filter should barely fire at all, in which case capture is near zero with near
zero variance and the whole worry dissolves. That is checkable on the 12 days
already pulled while benchmarking the fetch, so check it before scoping a
40GB download around an assumption.

These 12 days were chosen for the fetch benchmark -- spread across years and
vol levels, none of them cascade days. That makes them a convenience sample,
not a stratified one, and the numbers below size the real pull rather than
answer the question.
"""
import sys, time, pathlib
RIFT = ("/Users/jay/Library/Application Support/Claude/scratch-workspaces/"
        "291f9f49-51f9-4a94-8c58-d80c44eb33e4/6636ae68-ebff-4676-b47f-d7075ab0ffe4/"
        "scratch-2026-12-06-893ccc/rift")
sys.path.insert(0, RIFT)
import numpy as np, pandas as pd
from datetime import date
from rich.console import Console
from rich.table import Table
from core.config import Config
from backtest.study import run_multiday_study

SCRATCH = pathlib.Path("/private/tmp/claude-501/s/166282999828/scratchpad")
VENUES = ["binance", "bybit"]
c = Console(width=118)

# only days cached for BOTH venues, excluding the cascade days
bn = {f.stem for f in (pathlib.Path(RIFT) / "store/lake/binance/BTCUSDT/trades").glob("*.parquet")}
bb = {f.stem for f in (pathlib.Path(RIFT) / "store/lake/bybit/BTCUSDT/trades").glob("*.parquet")}
casc = set(pd.read_parquet(SCRATCH / "episodes_2pct.parquet")["day"].astype(str))
days = sorted((bn & bb) - casc)

panel = pd.read_parquet(f"{RIFT}/store/panel_BTCUSDT_5min_2020-09-01_2026-12-04.parquet",
                        columns=["dt", "rv_1h", "spot"])
panel["day"] = panel["dt"].dt.date.astype(str)
dayvol = panel.groupby("day")["rv_1h"].mean()
dayspot = panel.groupby("day")["spot"].mean()
allvol = dayvol.dropna()

vp = pd.read_parquet(f"{RIFT}/store/baseline_volpath.parquet")
cfg = Config(venues=VENUES, fee_tier="vip")

rows, t0 = [], time.time()
for d in days:
    y, m, dd = (int(x) for x in d.split("-"))
    try:
        res = run_multiday_study([date(y, m, dd)], cfg, vp, venues=VENUES,
                                 gate="all", min_z=3.0)
        f = res.fills
        parked = 2 * (cfg.start_usd_per_venue
                      + cfg.start_btc_per_venue * float(dayspot.get(d, np.nan)))
        usd = float(f["realized_usd"].sum()) if not f.empty else 0.0
        rows.append({"day": d, "rv": float(dayvol.get(d, np.nan)),
                     "vol_pctile": float((allvol < dayvol.get(d, np.nan)).mean()),
                     "attempts": 0 if f.empty else len(f),
                     "usd": usd, "bps": 1e4 * usd / parked if parked > 0 else np.nan})
        print(f"  {d}  rv {rows[-1]['rv']:.3f}  attempts {rows[-1]['attempts']:>5}  "
              f"{rows[-1]['bps']:+8.2f}bps   [{time.time()-t0:,.0f}s]", flush=True)
    except Exception as e:
        print(f"  {d} FAILED {type(e).__name__}: {e}", flush=True)

r = pd.DataFrame(rows)
r.to_csv(SCRATCH / "pilot_quiet.csv", index=False)
c.print()
c.rule("[bold]non-cascade days, measured[/bold]")
t = Table(title="12 non-cascade days, vip tier, 3-sigma filter, repo default latency")
for col in ("day", "rv_1h", "vol pctile", "attempts", "USD", "bps of parked"):
    t.add_column(col, justify="right" if col != "day" else "left")
for _, x in r.iterrows():
    t.add_row(x["day"], f"{x['rv']:.3f}", f"{x['vol_pctile']:.0%}",
              f"{x['attempts']:,.0f}", f"{x['usd']:,.0f}",
              f"[{'green' if x['bps'] > 0 else 'red'}]{x['bps']:+.2f}[/]")
c.print(t)
c.print(f"mean [bold]{r['bps'].mean():+.2f}[/bold]bps/day   "
        f"median [bold]{r['bps'].median():+.2f}[/bold]   sd {r['bps'].std():.2f}   "
        f"negative on {(r['bps'] < 0).sum()} of {len(r)}")
c.print(f"mean attempts/day [bold]{r['attempts'].mean():,.0f}[/bold] vs "
        f"[bold]218[/bold] on cascade days")
sd = r["bps"].std()
c.print(f"\nsd here is [bold]{sd:.1f}[/bold]bps/day against [bold]44.0[/bold] on cascade days.")
for n in (100, 200, 400, 2215):
    c.print(f"  n={n:>5}  95% CI +/- {1.96*sd/np.sqrt(n):.2f}bps/day")
print("\nDONE")
