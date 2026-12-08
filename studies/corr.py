"""Does the cascade score know which episodes are worth money?

The gate catches 43 of 78 episodes at a one-week dwell and collects 183 of the
2,151bps on the table -- 8.5%.  Catching over half the episodes and under a
tenth of the money only happens if the score is picking the wrong ones, so
measure that directly rather than inferring it from the net.
"""
import sys, pathlib
RIFT = ("/Users/jay/Library/Application Support/Claude/scratch-workspaces/"
        "291f9f49-51f9-4a94-8c58-d80c44eb33e4/6636ae68-ebff-4676-b47f-d7075ab0ffe4/"
        "scratch-2026-12-06-893ccc/rift")
sys.path.insert(0, RIFT)
import numpy as np, pandas as pd
from scipy import stats
from rich.console import Console
from rich.table import Table

SCRATCH = pathlib.Path("/private/tmp/claude-501/s/166282999828/scratchpad")
c = Console(width=118)

d = pd.read_csv(SCRATCH / "centred_z3.csv")
oos = pd.read_parquet(SCRATCH / "gate_oos.parquet")[["ts_ms", "p"]]
d = d.merge(oos, left_on="ep_ts", right_on="ts_ms", how="left")
d["dt"] = pd.to_datetime(d["ep_ts"], unit="ms", utc=True)
ok = d.dropna(subset=["p", "move_60"])

rho, pv = stats.spearmanr(ok["p"], ok["move_60"])
r, pv2 = stats.pearsonr(ok["p"], ok["move_60"])
c.rule("[bold]does the score know where the money is[/bold]")
c.print(f"n = {len(ok)} episodes with both a score and a measured capture")
c.print(f"  Spearman rank correlation  score vs capture: [bold]{rho:+.3f}[/bold]  (p = {pv:.3f})")
c.print(f"  Pearson                    score vs capture: [bold]{r:+.3f}[/bold]  (p = {pv2:.3f})")
c.print("  a gate can only help if this is positive and material; at zero, arming on "
        "the score is\n  the same as arming at random, and you still pay the carry.")

q = pd.qcut(ok["p"], 4, labels=["lowest score", "2nd", "3rd", "highest score"])
t = Table(title="capture by score quartile -- if the score worked, this column would climb")
for col in ("score quartile", "n", "mean bps", "median bps", "total bps", "% negative"):
    t.add_column(col, justify="right" if col != "score quartile" else "left")
for name, g in ok.groupby(q, observed=True):
    t.add_row(str(name), f"{len(g)}", f"{g['move_60'].mean():,.2f}",
              f"{g['move_60'].median():,.2f}", f"{g['move_60'].sum():,.0f}",
              f"{(g['move_60'] < 0).mean():.0%}")
c.print(t)

t2 = Table(title="the five episodes that are 63% of all the money")
for col in ("date (UTC)", "capture bps", "model score", "score pctile"):
    t2.add_column(col, justify="right" if col != "date (UTC)" else "left")
pct = ok["p"].rank(pct=True)
for i in ok["move_60"].nlargest(5).index:
    t2.add_row(str(ok.loc[i, "dt"])[:16], f"{ok.loc[i,'move_60']:,.0f}",
               f"{ok.loc[i,'p']:.4f}", f"{pct.loc[i]:.0%}")
c.print(t2)
print("DONE")
