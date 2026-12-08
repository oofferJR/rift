"""What the carry on a permanently-armed book actually is, with the sign checked.

The gate section charged 3.00bps/day of carry, sourced as "perp funding at its
long-run average, 0.01%/8h". The magnitude is right -- measured mean funding on
this panel is 2.98bps/day, which is a good guess. The SIGN is wrong, and it is
wrong in the direction that made the strategy look worse.

Here is the book you actually hold. To take a dislocation you must be able to
sell instantly on the rich venue and buy instantly on the cheap one, so you park
USD on both venues AND BTC on both venues. The parked BTC is long delta you did
not ask for. Hedging it means SHORTING a perp against it -- and a short perp
RECEIVES funding whenever funding is positive, which on this panel is 86.2% of
bars. The hedge is a credit, not a charge.

So the carry on the book is:

    carry/day  =  risk-free opportunity cost on the whole parked notional
                  MINUS funding earned on the BTC share, hedged short

Both terms are per-day bps of total parked notional. Nothing else here is a real
per-day cost: the perp hedge costs fees to establish once, which amortises to
noise over a multi-year hold.

What is NOT priced, and is not zero:
  - margin on the short perp. Most venues accept the spot BTC as collateral, but
    a sustained rally forces top-ups, and that top-up capital is idle too.
  - counterparty risk on both venues. FTX is the reason this is not a bps
    number, and it cannot be hedged away by anything in this file.
  - the risk-free rate is an ASSUMPTION, shown as a band rather than a point,
    because this repo has no rates series in it.
"""
import sys, pathlib
RIFT = ("/Users/jay/Library/Application Support/Claude/scratch-workspaces/"
        "291f9f49-51f9-4a94-8c58-d80c44eb33e4/6636ae68-ebff-4676-b47f-d7075ab0ffe4/"
        "scratch-2026-12-06-893ccc/rift")
sys.path.insert(0, RIFT)
import numpy as np, pandas as pd
from rich.console import Console
from rich.table import Table
from core.config import Config

c = Console(width=118)
cfg = Config()
p = pd.read_parquet(f"{RIFT}/store/panel_BTCUSDT_5min_2020-09-01_2026-12-04.parquet",
                    columns=["ts_ms", "dt", "funding_ann", "spot"])
p = p.dropna(subset=["funding_ann"])
p["year"] = p["dt"].dt.year
n_days = p["dt"].dt.normalize().nunique()

# BTC share of the parked book, at each bar's own spot -- a fixed share would
# price the 2021 book with 2026 money, the same error the capture study avoided.
btc_val = 2 * cfg.start_btc_per_venue * p["spot"]
usd_val = 2 * cfg.start_usd_per_venue
share = btc_val / (btc_val + usd_val)
p["fund_bps_day"] = p["funding_ann"] / 365.0 * 1e4
p["fund_on_book"] = p["fund_bps_day"] * share

c.rule("[bold]funding, measured, and the BTC share it applies to[/bold]")
c.print(f"panel {len(p):,} bars / {n_days:,} days   "
        f"parked book = 2 x (${cfg.start_usd_per_venue:,.0f} + "
        f"{cfg.start_btc_per_venue:g} BTC) per venue")
c.print(f"funding positive on [bold]{(p['funding_ann'] > 0).mean():.1%}[/bold] of bars  "
        f"-> a short-perp hedge is paid, not charged")
t = Table(title="funding earned on the hedged BTC leg, bps/day of TOTAL parked notional")
for col in ("year", "days", "BTC share", "funding bps/day", "on the book"):
    t.add_column(col, justify="right" if col != "year" else "left")
for yr, g in p.groupby("year"):
    t.add_row(str(yr), f"{g['dt'].dt.normalize().nunique():,}",
              f"{(2*cfg.start_btc_per_venue*g['spot']/(2*cfg.start_btc_per_venue*g['spot']+usd_val)).mean():.1%}",
              f"{g['fund_bps_day'].mean():+.2f}", f"{g['fund_on_book'].mean():+.2f}")
t.add_row("[bold]all[/bold]", f"[bold]{n_days:,}[/bold]", f"[bold]{share.mean():.1%}[/bold]",
          f"[bold]{p['fund_bps_day'].mean():+.2f}[/bold]",
          f"[bold]{p['fund_on_book'].mean():+.2f}[/bold]")
c.print(t)

FUND = float(p["fund_on_book"].mean())
FUND_MED = float((p["fund_bps_day"].median() * share.mean()))
FUND_2026 = float(p.loc[p["year"] == 2026, "fund_on_book"].mean())

# capture that has to be cleared: the 78 episodes, move-anchored
d = pd.read_csv(pathlib.Path("/private/tmp/claude-501/s/166282999828/scratchpad")
                / "centred_z3.csv")
CAP = float(d["move_60"].sum())
c.print()
c.rule("[bold]net carry, and what it has to beat[/bold]")
c.print(f"measured capture on the 78 cascade episodes: [bold]{CAP:,.0f}bps[/bold]")
c.print(f"spread over {n_days:,} armed days that is [bold]{CAP/n_days:.2f}bps/day[/bold] "
        "-- the number net carry must come in under")
c.print("[dim]it counts only the 2% cascade days; the other 2,215 have no cached tape. "
        "That is NOT a floor:\non the cascade days themselves, the hours OUTSIDE the "
        "episode window are median -1.10bps and lose\non 67% of days, adding +379bps in "
        "total on the strength of a few winners. Quiet days most\nlikely sit near zero "
        "and could subtract.[/dim]\n")

t2 = Table(title="net carry per armed day, bps of parked notional  "
                 "(negative = a cost, positive = a credit)")
t2.add_column("funding regime", justify="left")
for rf in (0.0, 2.0, 4.0, 5.0):
    t2.add_column(f"rf {rf:.0f}%", justify="right")
t2.add_column("verdict vs 0.94", justify="left")
for name, f in (("full-history mean (+2.98 raw)", FUND),
                ("full-history median (+2.37 raw)", FUND_MED),
                ("2026 so far (+0.93 raw)", FUND_2026),
                ("no hedge at all (0.00)", 0.0)):
    cells, worst = [], None
    for rf in (0.0, 2.0, 4.0, 5.0):
        net = f - rf / 365.0 * 1e4 / 100.0 * 100.0 / 100.0 * 1.0
        net = f - (rf / 100.0) / 365.0 * 1e4
        cells.append(f"{net:+.2f}")
        if rf == 4.0:
            worst = net
    ok = "clears" if -worst < CAP / n_days else "FAILS"
    t2.add_row(name, *cells,
               f"[{'green' if ok=='clears' else 'red'}]{ok}[/] at rf 4%")
c.print(t2)
c.print(f"\n[dim]cost to clear = {CAP/n_days:.2f}bps/day. A cell of -0.50 means carry "
        f"costs 0.50bps/day, which\nis inside the {CAP/n_days:.2f} the cascade days alone "
        "already pay for.[/dim]")
c.print(f"\n[bold]the gate section charged -3.00bps/day.[/bold] Over {n_days:,} days that is "
        f"{3.0*n_days:,.0f}bps of\ncost against a {CAP:,.0f}bps opportunity -- it buried the "
        "strategy on an assumption with\nthe wrong sign, and the always-armed row was the "
        "row it buried hardest.")
print("\nDONE")
