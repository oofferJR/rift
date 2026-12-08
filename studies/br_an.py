"""Breadth, or leverage in disguise? The reversal rule across the perp complex.

The objection this script exists to answer: everything follows BTC. If the rule
fires on twenty assets at once because one move knocked them all down together,
then "150 trades a year" is 15 events held at ten times the size. That is more
dangerous than the BTC-only version while looking better on every per-trade
statistic, so counting trades is not an answer.

What is an answer is the EFFECTIVE number of independent bets. For n positions
with average pairwise correlation rho, the variance of the equal-weight basket
matches that of

    n_eff = n / (1 + (n - 1) * rho)

independent positions. At rho = 1 twenty simultaneous trades are worth one. That
ratio, measured on same-hour returns, is the whole result.

Two biases are stated rather than corrected, because neither can be fixed with
this data and both flatter the strategy:

  * SURVIVORSHIP. These twenty symbols are liquid TODAY. Buying every 5% hourly
    crash in assets that went on to survive is a different strategy from buying
    them in assets chosen in advance -- the ones that did not survive had the
    deepest crashes and never bounced. This is the most serious weakness in the
    numbers below and it points one way: they are too good.
  * SLIPPAGE ON ALTS. Measured BTC depth justified the 25bps rung. A small alt
    in a crash is thinner than BTC in a crash, and no depth data was pulled for
    these, so the same ladder is applied and is optimistic for the alts.

Funding is omitted: at a one-hour hold it is ~0.1bps on BTC, and while alt
funding runs higher it cannot reach the scale of the effects here.
"""
import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from rich.console import Console
from rich.table import Table

S = "/private/tmp/claude-501/s/166282999828/scratchpad"
RT_VIP, HOLD, LOOKBACK = 3.4, 12, 12       # bps, bars (1h), bars (1h)
SLIP = [0.0, 25.0, 50.0]
c = Console(width=185, file=open(f"{S}/br_an.txt", "w"))

p = pd.read_parquet(f"{S}/br_panel.parquet").sort_values(["sym", "ts_ms"])
print(f"{len(p):,} rows, {p.sym.nunique()} symbols", flush=True)

frames = []
for sym, g in p.groupby("sym", sort=False):
    g = g.reset_index(drop=True)
    # Guard against gaps: only use a bar whose lookback/forward partners are
    # actually LOOKBACK/HOLD bars away in time, not merely rows away. A listing
    # gap or an outage would otherwise manufacture a fake "crash".
    step = 300_000
    ok_b = (g.ts_ms - g.ts_ms.shift(LOOKBACK)) == step * LOOKBACK
    ok_f = (g.ts_ms.shift(-HOLD) - g.ts_ms) == step * HOLD
    g["ret_1h"] = g.close / g.close.shift(LOOKBACK) - 1.0
    g["fwd"] = np.log(g.close.shift(-HOLD) / g.close) * 1e4
    g.loc[~ok_b, "ret_1h"] = np.nan
    g.loc[~ok_f, "fwd"] = np.nan
    g["sym"] = sym
    frames.append(g)
d = pd.concat(frames, ignore_index=True)
d["dt"] = pd.to_datetime(d.ts_ms, unit="ms", utc=True)
d["day"] = d.dt.dt.date.astype(str)
d["hour"] = d.dt.dt.floor("h")


def decluster_per_sym(mask: pd.Series, gap: int) -> pd.Index:
    keep = []
    for sym, g in d[mask].groupby("sym", sort=False):
        last, idx = -10**9, g.index.to_numpy()
        pos = d.index.get_indexer(idx)
        for i, ix in zip(pos, idx):
            if i - last >= gap:
                keep.append(ix); last = i
    return pd.Index(keep)


def boot_days(v, days, n=4000, seed=0):
    if len(v) < 3:
        return np.nan, np.nan, np.nan
    gg = pd.DataFrame({"v": np.asarray(v), "d": np.asarray(days)}).groupby("d")["v"]
    s, k = gg.sum().values, gg.count().values
    rng = np.random.default_rng(seed)
    pick = rng.integers(0, len(s), size=(n, len(s)))
    m = s[pick].sum(1) / k[pick].sum(1)
    return float(np.mean(v)), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


for DROP in (-0.05, -0.03):
    sel = decluster_per_sym((d.ret_1h <= DROP) & d.fwd.notna(), max(12, HOLD))
    tr = d.loc[sel, ["sym", "dt", "day", "hour", "ret_1h", "fwd"]].copy()
    tr["net"] = tr.fwd - RT_VIP
    yrs = (d.dt.max() - d.dt.min()).days / 365.25

    c.print(f"\n[bold]Reversal rule at {DROP*100:.0f}%, 1h hold, "
            f"{d.sym.nunique()} perps[/bold]  "
            f"{d.dt.min():%Y-%m} -> {d.dt.max():%Y-%m} ({yrs:.1f}y)")

    t = Table(title=f"per asset ({DROP*100:.0f}% rule)", title_style="")
    for col in ("symbol", "bars", "trades", "per yr", "mean net", "median",
                "% up", "worst"):
        t.add_column(col, justify="right" if col != "symbol" else "left")
    for sym, g in tr.groupby("sym"):
        live = (d[d.sym == sym].dt.max() - d[d.sym == sym].dt.min()).days / 365.25
        t.add_row(sym, f"{(d.sym==sym).sum():,}", f"{len(g):,}",
                  f"{len(g)/max(live,0.1):.1f}", f"{g.net.mean():+.0f}",
                  f"{g.net.median():+.0f}", f"{(g.net>0).mean()*100:.0f}",
                  f"{g.net.min():+.0f}")
    btc = tr[tr.sym == "BTCUSDT"]
    t.add_row("— ALL —", f"{len(d):,}", f"{len(tr):,}", f"{len(tr)/yrs:.1f}",
              f"{tr.net.mean():+.0f}", f"{tr.net.median():+.0f}",
              f"{(tr.net>0).mean()*100:.0f}", f"{tr.net.min():+.0f}")
    c.print(t)

    # ---------------------------------------------------- is it real breadth?
    per_hour = tr.groupby("hour").size()
    cl = Table(title="how clustered are the entries?", title_style="")
    for col in ("metric", "value"):
        cl.add_column(col, justify="left" if col == "metric" else "right")
    cl.add_row("trades", f"{len(tr):,}")
    cl.add_row("distinct hours with a trade", f"{tr.hour.nunique():,}")
    cl.add_row("distinct days with a trade", f"{tr.day.nunique():,}")
    cl.add_row("trades per firing hour (mean)", f"{per_hour.mean():.2f}")
    cl.add_row("trades per firing hour (max)", f"{per_hour.max():,}")
    cl.add_row("share of trades in multi-asset hours",
               f"{(per_hour[per_hour>1].sum()/len(tr)*100):.0f}%")
    # Average pairwise correlation of same-hour returns across assets.
    wide = tr.pivot_table(index="hour", columns="sym", values="net")
    cm = wide.corr(min_periods=8)
    iu = np.triu_indices_from(cm.values, k=1)
    rho = np.nanmean(cm.values[iu])
    n_bar = per_hour[per_hour > 1].mean() if (per_hour > 1).any() else 1.0
    n_eff_in_hour = n_bar / (1 + (n_bar - 1) * rho) if rho == rho else np.nan
    cl.add_row("mean pairwise corr, same-hour returns", f"{rho:+.3f}")
    cl.add_row("avg simultaneous trades when >1 fires", f"{n_bar:.2f}")
    cl.add_row("-> effective independent bets per such hour",
               f"[bold]{n_eff_in_hour:.2f}[/bold]")
    # NOT a correlation-adjusted count -- it is the number of distinct firing
    # HOURS per year. That is the honest unit of opportunity: within one firing
    # hour you get ~1.4 independent bets however many assets fire, so the gain
    # from breadth comes from having more OCCASIONS, not from stacking more
    # positions into one.
    cl.add_row("distinct firing OCCASIONS per year",
               f"[bold]{tr.hour.nunique()/yrs:.1f}[/bold]")
    cl.add_row("BTC-only trades per year", f"{len(btc)/yrs:.1f}")
    c.print(cl)

    # ------------------------------------- the basket, one position per hour
    hourly = tr.groupby("hour").net.mean()
    hday = tr.groupby("hour").day.first()
    m, lo, hi = boot_days(hourly.values, hday.values)
    bt = Table(title="equal-weight basket: one combined position per firing hour",
               title_style="")
    for col in ("measure", "value"):
        bt.add_column(col, justify="left" if col == "measure" else "right")
    bt.add_row("firing hours", f"{len(hourly):,}")
    bt.add_row("mean basket return, net of vip fee", f"{m:+.1f} bps")
    bt.add_row("95% CI (day-clustered)", f"{lo:+.1f} .. {hi:+.1f}")
    bt.add_row("median", f"{hourly.median():+.1f} bps")
    bt.add_row("% up", f"{(hourly>0).mean()*100:.0f}%")
    bt.add_row("worst hour", f"{hourly.min():+.1f} bps")
    bt.add_row("5th pct", f"{np.percentile(hourly,5):+.1f} bps")
    for s in SLIP:
        bt.add_row(f"bps per year at +{int(s)}bps slippage",
                   f"{(m - s) * len(hourly) / yrs:+,.0f}")
    c.print(bt)

c.file.close()
print(open(f"{S}/br_an.txt").read())
