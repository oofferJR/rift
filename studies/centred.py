"""Where is the money, measured from the bar the move actually happened on.

The first pass anchored every capture window on the episode's LABEL bar and got
1.30bps at 60 minutes against 28.53bps at 120.  Episode spacing rules out double
counting, so the money really does arrive after the first hour.  The reason is
mechanical: the label fires at bar t because a 2% move happens somewhere in
(t, t+60min], so the move itself can land at the END of that hour and a window
measured from t truncates it.

So: find the bar where the move actually was -- the largest one-minute absolute
return inside (t, t+60min], which is the panel's `max_abs_min_ret` -- and re-sum
the fills from there.  The fills were dumped once over [t-30min, t+240min], wide
enough that any anchor inside the hour still has a full hour of tape after it.

The denominator is the same parked notional the first pass used, read back from
capture_z3.csv, so the bps are comparable row for row.
"""
import sys, pathlib
RIFT = ("/Users/jay/Library/Application Support/Claude/scratch-workspaces/"
        "291f9f49-51f9-4a94-8c58-d80c44eb33e4/6636ae68-ebff-4676-b47f-d7075ab0ffe4/"
        "scratch-2026-12-06-893ccc/rift")
sys.path.insert(0, RIFT)
import numpy as np, pandas as pd
from rich.console import Console
from rich.table import Table

SCRATCH = pathlib.Path("/private/tmp/claude-501/s/166282999828/scratchpad")
MIN = 60_000
HOUR = 60 * MIN

c = Console(width=118)

panel = pd.read_parquet(f"{RIFT}/store/panel_BTCUSDT_5min_2020-09-01_2026-12-04.parquet",
                        columns=["ts_ms", "max_abs_min_ret"])
panel = panel.sort_values("ts_ms").reset_index(drop=True)
pts = panel["ts_ms"].to_numpy()
pmv = panel["max_abs_min_ret"].to_numpy()

cap = pd.read_csv(SCRATCH / "capture_z3.csv")
parked = cap.set_index("ts_ms")["parked_usd"]

def move_bar(ep_ts: int) -> tuple[int, float, int]:
    """The bar in (t, t+60min] carrying the biggest one-minute move.

    Returns its timestamp, that move, and how many minutes after the label it
    sits -- the lag is the whole point, so it gets reported.
    """
    lo = np.searchsorted(pts, ep_ts, side="right")
    hi = np.searchsorted(pts, ep_ts + HOUR, side="right")
    if hi <= lo:
        return ep_ts, np.nan, 0
    seg = pmv[lo:hi]
    if not np.isfinite(seg).any():
        return ep_ts, np.nan, 0
    k = lo + int(np.nanargmax(seg))
    return int(pts[k]), float(pmv[k]), int((pts[k] - ep_ts) // MIN)

def summarise(s: pd.Series) -> dict:
    s = s.dropna()
    return {"n": len(s), "mean": s.mean(), "median": s.median(),
            "p10": s.quantile(.10), "p25": s.quantile(.25),
            "p75": s.quantile(.75), "p90": s.quantile(.90),
            "min": s.min(), "max": s.max(), "neg": float((s < 0).mean())}

for arm, path in (("z3  (3-sigma deviation filter)", "fills_z3.parquet"),
                  ("raw (no filter)", "fills_raw.parquet")):
    f = pd.read_parquet(SCRATCH / path)
    eps = sorted(f["ep_ts"].unique())
    rows = []
    for ep in eps:
        w = f[f["ep_ts"] == ep]
        pk = float(parked.get(ep, np.nan))
        if not np.isfinite(pk) or pk <= 0:
            continue
        mts, mv, lag = move_bar(int(ep))
        r = {"ep_ts": int(ep), "lag_min": lag, "move": mv, "parked": pk}
        # anchored on the label bar (what the first pass did)
        for win in (60, 120):
            seg = w[(w["ts_ms"] >= ep) & (w["ts_ms"] <= ep + win * MIN)]
            r[f"label_{win}"] = 1e4 * seg["realized_usd"].sum() / pk
        # anchored on the bar the move was actually on
        for win in (60, 120):
            seg = w[(w["ts_ms"] >= mts) & (w["ts_ms"] <= mts + win * MIN)]
            r[f"move_{win}"] = 1e4 * seg["realized_usd"].sum() / pk
        # the whole dumped bracket, as an upper bound on what any window can find
        r["bracket"] = 1e4 * w["realized_usd"].sum() / pk
        rows.append(r)
    d = pd.DataFrame(rows)
    d.to_csv(SCRATCH / f"centred_{'z3' if 'z3' in path else 'raw'}.csv", index=False)

    c.rule(f"[bold]{arm}[/bold]   {len(d)} episodes")
    c.print(f"move lands a median of [bold]{d['lag_min'].median():,.0f} min[/bold] after the "
            f"label bar (p25 {d['lag_min'].quantile(.25):,.0f}, p75 "
            f"{d['lag_min'].quantile(.75):,.0f}, max {d['lag_min'].max():,.0f}); "
            f"{(d['lag_min'] > 30).mean():.0%} land in the second half of the hour")
    t = Table(title="capture per episode, bps of parked notional")
    for col in ("anchor", "n", "mean", "median", "p10", "p25", "p75", "p90",
                "min", "max", "% neg"):
        t.add_column(col, justify="right" if col != "anchor" else "left")
    for name, col in (("label bar + 60min", "label_60"), ("label bar + 120min", "label_120"),
                      ("MOVE bar + 60min", "move_60"), ("MOVE bar + 120min", "move_120"),
                      ("whole bracket (-30,+240)", "bracket")):
        s = summarise(d[col])
        t.add_row(name, f"{s['n']:,}", f"{s['mean']:,.2f}", f"{s['median']:,.2f}",
                  f"{s['p10']:,.2f}", f"{s['p25']:,.2f}", f"{s['p75']:,.2f}",
                  f"{s['p90']:,.2f}", f"{s['min']:,.2f}", f"{s['max']:,.2f}",
                  f"{s['neg']:.0%}")
    c.print(t)
    c.print()

print("DONE")
