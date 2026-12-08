"""The gate's realized net, with capture anchored on the bar the move was on.

Why the anchor moved: declustering keeps the EARLIEST bar that can see the move,
and the label at bar t fires when a 2% move happens in (t, t+60min].  The
earliest such bar is therefore exactly 60min before the move, every time -- the
lag is 60 for all 78 episodes, p25 to max.  A 60-minute window measured from the
label bar ends where the money starts, which is the entire 1.30 vs 28.53bps gap.

Two things change from the first pass:
  CAPTURE is summed over [move_bar, move_bar + 60min].
  CAUGHT means the gate was armed AT THE MOVE BAR, not at the label bar -- the
  episode only pays you if you were armed when the dislocation happened.

Also: a mean of 27.58 against a median of 1.66 is a distribution where a few
episodes could be the whole result, so the concentration is reported before the
verdict rather than after it.
"""
import sys, pathlib
RIFT = ("/Users/jay/Library/Application Support/Claude/scratch-workspaces/"
        "291f9f49-51f9-4a94-8c58-d80c44eb33e4/6636ae68-ebff-4676-b47f-d7075ab0ffe4/"
        "scratch-2026-12-06-893ccc/rift")
sys.path.insert(0, RIFT)
import numpy as np, pandas as pd
from rich.console import Console
from rich.table import Table
from signal.gate import ArmPolicy, GateEconomics, walk_forward_gate
from signal.cascade import label_cascade

SCRATCH = pathlib.Path("/private/tmp/claude-501/s/166282999828/scratchpad")
MIN = 60_000
HOUR = 60 * MIN
c = Console(width=118)

d = pd.read_csv(SCRATCH / "centred_z3.csv")
d["move_ts"] = d["ep_ts"] + d["lag_min"] * MIN
cap = d.set_index("move_ts")["move_60"]          # bps of parked notional

# ---- how concentrated is it -------------------------------------------------
s = d["move_60"].sort_values(ascending=False)
tot = s.sum()
c.rule("[bold]is this a distribution or is it three days[/bold]")
c.print(f"78 episodes, total [bold]{tot:,.0f}bps[/bold], mean {s.mean():,.2f}, "
        f"median {s.median():,.2f}")
for k in (1, 3, 5, 10):
    c.print(f"  top {k:>2} episodes = {s.head(k).sum():>8,.0f}bps = "
            f"[bold]{100*s.head(k).sum()/tot:>5.1f}%[/bold] of the total")
c.print(f"  mean with the top 3 dropped: [bold]{s.iloc[3:].mean():,.2f}bps[/bold]  "
        f"(median {s.iloc[3:].median():,.2f})")
c.print(f"  episodes that lose money: {(s < 0).sum()} of {len(s)} ({(s<0).mean():.0%})")
boot = np.array([np.random.default_rng(i).choice(s.to_numpy(), len(s), replace=True).mean()
                 for i in range(4000)])
c.print(f"  mean 95% CI, resampled over episodes: [bold]{np.percentile(boot,2.5):,.1f} "
        f"to {np.percentile(boot,97.5):,.1f}bps[/bold]")
c.print()

# ---- the gate, scored at the move bar ---------------------------------------
oos = pd.read_parquet(SCRATCH / "gate_oos.parquet")
# gate_oos carries the 0.5% label the model was FIT on; the episodes measured are
# the 2% ones, so the label has to be swapped before the gate declusters it --
# the score generalises, the label does not come along for free.
panel = pd.read_parquet(f"{RIFT}/store/panel_BTCUSDT_5min_2020-09-01_2026-12-04.parquet")
_y = label_cascade(panel, horizon_min=60, threshold=0.02, kind="abs")
_al = pd.Series(_y.to_numpy(dtype=float), index=panel["ts_ms"].to_numpy()).reindex(
    oos["ts_ms"].to_numpy()).to_numpy()
oos = oos.copy()
oos["y"] = np.nan_to_num(_al, nan=0.0)
oos.attrs["label"] = "episodes at 2% / 60min"
ECON = GateEconomics(carry_bps_per_day=3.00, arm_cost_bps=6.47)
DWELLS = [("1 hour", 12), ("6 hours", 72), ("1 day", 288), ("1 week", 2016)]

rows = []
# the gate declusters its own episodes from the label, so its episode timestamps
# ARE the label bars -- and the move sits exactly one hour later on every one.
cap_by_label = d.set_index("ep_ts")["move_60"]
for name, dw in DWELLS:
    st = walk_forward_gate(oos, ECON, ArmPolicy(arm_q=0.99, min_dwell_bars=dw,
                                                warmup_bars=2),
                           min_gap_bars=12, select_days=120)
    ep_ts = st.clock.ts_ms[st.clock.episodes]
    cb = cap_by_label.reindex(ep_ts).to_numpy()
    have = np.isfinite(cb)
    armed_ts = st.chosen.schedule.clock.ts_ms[st.chosen.schedule.armed]
    # an episode pays only if you were armed when the move happened, an hour on
    caught = np.isin(ep_ts + HOUR, armed_ts) & have
    missed = (~np.isin(ep_ts + HOUR, armed_ts)) & have
    rows.append({"dwell": name, "duty": st.chosen.duty, "arms": st.chosen.n_arms,
                 "caught": int(caught.sum()), "n": int(have.sum()),
                 "caught_bps": float(np.nansum(cb[caught])),
                 "missed_bps": float(np.nansum(cb[missed])),
                 "carry": st.chosen.carry_bps, "churn": st.chosen.cycle_bps})
r = pd.DataFrame(rows)
r["cost"] = r["carry"] + r["churn"]
r["net"] = r["caught_bps"] - r["cost"]

t = Table(title="realized net: money actually captured minus what it cost to stay armed")
for col in ("dwell", "duty", "arms", "caught", "caught bps", "missed bps",
            "carry", "churn", "NET"):
    t.add_column(col, justify="right" if col != "dwell" else "left")
for _, x in r.iterrows():
    net = x["net"]
    t.add_row(x["dwell"], f"{x['duty']:.1%}", f"{x['arms']:,.0f}",
              f"{x['caught']}/{x['n']}", f"{x['caught_bps']:,.0f}",
              f"{x['missed_bps']:,.0f}", f"{x['carry']:,.0f}", f"{x['churn']:,.0f}",
              f"[{'green' if net > 0 else 'red'}]{net:,.0f}[/]")
# always armed: catches everything, pays carry every day
base_carry = 2286 * ECON.carry_bps_per_day
t.add_row("always armed", "100.0%", "1", f"{len(d)}/{len(d)}", f"{tot:,.0f}", "0",
          f"{base_carry:,.0f}", "6",
          f"[{'green' if tot-base_carry-6 > 0 else 'red'}]{tot-base_carry-6:,.0f}[/]")
c.print(t)
r.to_csv(SCRATCH / "net_centred.csv", index=False)
print("DONE")
