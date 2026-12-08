"""How much edge does the account actually need? The breakeven, per term sheet.

Tables 1-3 of ko2.py answer "what is this option worth" for three particular
traders. The number a person deciding whether to buy one actually needs is the
threshold: how many basis points of net edge per trade, after every cost, makes
the expected payout cover the fee. Below it the fee is a donation however
cleverly it is sized.

Found by bisection on a drift offset added to the DEMEANED book, so the shape and
the left tail stay exactly as measured and only the mean moves. Reported in bps
of notional per trade, and then restated as the annual figure CONTRACT 35 uses so
it can be compared with what the reversal rule actually delivers at various
slippage assumptions.
"""
import sys
sys.path.insert(0, "/private/tmp/claude-501/s/166282999828/scratchpad")
import numpy as np
from rich.console import Console
from rich.table import Table
import ko_lib as K

S = K.S
c = Console(width=190, file=open(f"{S}/ko3.txt", "w"))
BK, GP = K.book_and_gaps("rev5_basket")
Z = BK - BK.mean()                      # zero-edge shape, real tail
N_YR = len(BK) / ((K.RAW["rev5_basket"]["dt"].max()
                   - K.RAW["rev5_basket"]["dt"].min())
                  .astype("timedelta64[s]").astype(float) / 86400 / 365.25)


def ev_at(T, bump, levs, n=12_000):
    """Best EV over size, for a book shifted to have mean `bump` bps."""
    r, L = K.sweep(T, Z + bump, GP, levs=levs, n=n)
    return r[L]["ev"], L


def breakeven(T, levs, lo=-40.0, hi=80.0):
    """Bisect on the per-trade edge that drives best-case EV through zero."""
    f_lo, _ = ev_at(T, lo, levs)
    f_hi, _ = ev_at(T, hi, levs)
    if f_lo > 0:
        return float("-inf"), f_lo, f_hi
    if f_hi < 0:
        return float("inf"), f_lo, f_hi
    for _ in range(11):
        mid = (lo + hi) / 2
        if ev_at(T, mid, levs)[0] < 0:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2, f_lo, f_hi


LEVS = (0.1, 0.2, 0.3, 0.5)
t = Table(title="Breakeven net edge per trade, by term sheet "
                f"({N_YR:.0f} trades/yr, $100k account, 3-year horizon)",
          title_style="")
for col in ("term sheet", "fee $", "DD", "daily", "split", "breakeven bps/trade",
            "= bps/yr of notional", "size at breakeven", "EV at zero edge $",
            "verdict"):
    t.add_column(col, justify="right" if col not in ("term sheet", "verdict") else "left")
for T in K.FIRMS:
    be, f_lo, _ = breakeven(T, LEVS)
    ev0, L0 = ev_at(T, 0.0, LEVS)
    if be == float("-inf"):
        cell, verdict, lev = "negative", "[green]free option: pays with NO edge[/green]", "-"
    elif be == float("inf"):
        cell, verdict, lev = ">80", "[red]unreachable on this book[/red]", "-"
    else:
        _, lev_i = ev_at(T, be, LEVS)
        cell, lev = f"{be:+.1f}", f"{lev_i:g}x"
        verdict = ("[green]reversal book clears it[/green]" if be < BK.mean()
                   else "[red]above what the book delivers[/red]")
    t.add_row(T.name, f"{T.fee:,.0f}", f"{T.max_dd*100:.0f}%",
              f"{T.daily_loss*100:.0f}%" if T.daily_loss else "-",
              f"{T.split*100:.0f}%", f"[bold]{cell}[/bold]",
              f"{be*N_YR:+,.0f}" if np.isfinite(be) else "-", lev,
              f"[{'green' if ev0>0 else 'red'}]{ev0:+,.0f}[/]", verdict)
c.print(t)
c.print(f"[dim]The measured -5% reversal basket runs at {BK.mean():+.1f}bps per trade "
        f"before slippage, {BK.mean()-25:+.1f} at 25bps and {BK.mean()-50:+.1f} at 50bps "
        f"(CONTRACT 35). A NEGATIVE breakeven means the option pays a coin-flipper, so "
        f"the fee is mispriced on that sheet and no edge is needed to justify buying it "
        f"-- which is a statement about the firm, not about trading skill. Counterparty "
        f"risk is not priced anywhere in this table and is the dominant real risk.[/dim]")
c.file.close()
print(open(f"{S}/ko3.txt").read())
