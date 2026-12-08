"""Turn measured per-episode capture into the gate's verdict, with no hurdle.

The hurdle was always the weakest number in the chain: one day's P&L over an
assumed parked notional. With capture measured per episode the comparison gets
sharper than a hurdle. The gate's schedule says exactly WHICH episodes it caught,
so the realized net is a subtraction, not an inequality:

    net = sum(capture of episodes the gate caught) - (carry + churn)

Two arms are read side by side. `z3` requires a dislocation to be three sigma
from its pair's own trailing normal; `raw` is the repo's old default, which on
this venue pair fires permanently on a 4.85bps structural basis. The gap between
them is the contamination, measured (CONTRACT 23).
"""
import sys, pathlib
sys.path.insert(0, "/Users/jay/Library/Application Support/Claude/scratch-workspaces/291f9f49-51f9-4a94-8c58-d80c44eb33e4/6636ae68-ebff-4676-b47f-d7075ab0ffe4/scratch-2026-12-06-893ccc/rift")
import numpy as np, pandas as pd
from rich.console import Console
from signal.cascade import label_cascade
from signal.gate import ArmPolicy, GateEconomics, walk_forward_gate

SCRATCH = pathlib.Path("/private/tmp/claude-501/s/166282999828/scratchpad")
RIFT = pathlib.Path("/Users/jay/Library/Application Support/Claude/scratch-workspaces/"
                    "291f9f49-51f9-4a94-8c58-d80c44eb33e4/6636ae68-ebff-4676-b47f-d7075ab0ffe4/"
                    "scratch-2026-12-06-893ccc/rift")
c = Console(width=165)
panel = pd.read_parquet(RIFT / "store/panel_BTCUSDT_5min_2020-09-01_2026-12-04.parquet")
oos = pd.read_parquet(SCRATCH / "gate_oos.parquet")

arms = {}
for name in ("z3", "raw"):
    f = SCRATCH / f"capture_{name}.csv"
    if not f.exists():
        continue
    d = pd.read_csv(f)
    arms[name] = d[d["failed"].isna()] if "failed" in d.columns else d

for name, ok in arms.items():
    c.print(f"\n[bold]arm {name}[/bold]: {len(ok)} episodes measured at trades fidelity "
            f"on {ok['day'].nunique()} days, binance+bybit, vip tier")
    if "n_60" in ok:
        c.print(f"[dim]attempts in window: total {int(ok['n_60'].sum()):,}, "
                f"median per episode {ok['n_60'].median():,.0f}; "
                f"parked ${ok['parked_usd'].min():,.0f}..${ok['parked_usd'].max():,.0f}[/dim]")
    rows = []
    for w in (60, 120):
        s, u = ok[f"bps_{w}"].dropna(), ok[f"usd_{w}"].dropna()
        rows.append({"window": f"{w}min", "n": len(s), "mean_bps": s.mean(),
                     "median_bps": s.median(), "p10": s.quantile(.10),
                     "p25": s.quantile(.25), "p75": s.quantile(.75),
                     "p90": s.quantile(.90), "min": s.min(), "max": s.max(),
                     "share_neg": (s < 0).mean(), "mean_usd": u.mean(),
                     "total_usd": u.sum()})
    c.print(pd.DataFrame(rows).to_string(index=False, float_format=lambda v: f"{v:,.2f}"))

if "z3" in arms and "raw" in arms:
    j = arms["z3"].merge(arms["raw"], on="ts_ms", suffixes=("_z3", "_raw"))
    c.print(f"\n[bold]what the basis filter removed[/bold] ({len(j)} episodes in both arms)")
    c.print(f"  attempts   raw {int(j['n_60_raw'].sum()):>8,}  ->  z3 "
            f"{int(j['n_60_z3'].sum()):>8,}")
    c.print(f"  total USD  raw {j['usd_60_raw'].sum():>8,.0f}  ->  z3 "
            f"{j['usd_60_z3'].sum():>8,.0f}")
    c.print(f"  mean bps   raw {j['bps_60_raw'].mean():>8,.2f}  ->  z3 "
            f"{j['bps_60_z3'].mean():>8,.2f}")

ok = arms.get("z3", arms.get("raw"))
by_yr = ok.assign(yr=pd.to_datetime(ok["dt"]).dt.year).groupby("yr").agg(
    n=("bps_60", "size"), mean_bps=("bps_60", "mean"), median_bps=("bps_60", "median"),
    mean_usd=("usd_60", "mean"), attempts=("n_60", "mean"))
c.print("\n[bold]by year (z3 arm, venue set held at binance+bybit throughout)[/bold]")
c.print(by_yr.to_string(float_format=lambda v: f"{v:,.2f}"))

y = label_cascade(panel, horizon_min=60, threshold=0.02, kind="abs")
al = pd.Series(y.to_numpy(dtype=float), index=panel["ts_ms"].to_numpy()).reindex(
    oos["ts_ms"].to_numpy()).to_numpy()
o = oos.copy()
o["y"] = np.nan_to_num(al, nan=0.0)
o.attrs["label"] = "episodes at 2% / 60min"
ECON = GateEconomics(carry_bps_per_day=3.00, arm_cost_bps=6.47)

c.print("\n[bold]realized net of the gated schedule, using MEASURED capture (z3 arm)[/bold]")
c.print("[dim]caught = measured capture of the episodes the schedule was armed for. "
        "net = caught - carry - churn. No hurdle and no assumed capture anywhere.[/dim]")
meas = ok.set_index("ts_ms")["bps_60"]
out = []
for dwell, lbl in [(12, "1 hour"), (72, "6 hours"), (288, "1 day"),
                   (864, "3 days"), (2016, "1 week")]:
    st = walk_forward_gate(o, ECON, ArmPolicy(arm_q=0.99, min_dwell_bars=dwell,
                                              warmup_bars=2),
                           min_gap_bars=12, select_days=120)
    eps_idx = st.clock.episodes
    eps_ts = st.clock.ts_ms[eps_idx]
    caught = st.chosen.schedule.armed[eps_idx]
    cb = meas.reindex(eps_ts).to_numpy()
    have = np.isfinite(cb)
    nc, nm = int((caught & have).sum()), int((~caught & have).sum())
    row = {"dwell": lbl, "eps": len(eps_idx), "measured": int(have.sum()),
           "caught": int(caught.sum()), "caught_meas": nc,
           "caught_bps": float(np.nansum(cb[caught & have])),
           "missed_bps": float(np.nansum(cb[~caught & have])),
           "carry": st.chosen.carry_bps, "churn": st.chosen.cycle_bps}
    row["cost"] = row["carry"] + row["churn"]
    row["net_bps"] = row["caught_bps"] - row["cost"]
    row["mean_caught"] = row["caught_bps"] / nc if nc else np.nan
    row["mean_missed"] = row["missed_bps"] / nm if nm else np.nan
    out.append(row)
g = pd.DataFrame(out)
c.print(g.to_string(index=False, float_format=lambda v: f"{v:,.1f}"))

st = walk_forward_gate(o, ECON, ArmPolicy(arm_q=0.99, min_dwell_bars=288, warmup_bars=2),
                       min_gap_bars=12, select_days=120)
allb = float(np.nansum(meas.reindex(st.clock.ts_ms[st.clock.episodes]).to_numpy()))
c.print(f"\n[bold]always armed[/bold]: captures every measured episode "
        f"{allb:,.1f}bps, pays {st.baseline.carry_bps:,.0f} carry + "
        f"{st.baseline.cycle_bps:,.0f} churn = [bold]net {allb - st.baseline.cost_bps:,.1f}bps[/bold]")
g.to_csv(SCRATCH / "gate_realized.csv", index=False)
