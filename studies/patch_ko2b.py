src = open("ko2.py").read()

# CONTRACT 35 prices this book at +15,894 bps/yr at 25bps slippage and +7,269 at
# 50bps, so the zero-slippage book is the optimistic end of a known range, not a
# fact. Carrying both loaded versions keeps the headline honest. (The -16,919
# figure that kills a basket at 50bps belongs to the -3% rule, not this -5% one.)
old = '''EDGES = {
    "measured edge": BK,
    "zero edge (demeaned)": BK - BK.mean(),
    "retail (demeaned - 40bps rt)": BK - BK.mean() - RETAIL_EXTRA,
}'''
new = '''EDGES = {
    "measured, 0bps slip": BK,
    "measured, -25bps slip": BK - 25.0,
    "measured, -50bps slip": BK - 50.0,
    "zero edge (demeaned)": BK - BK.mean(),
    "retail (demeaned - 40bps rt)": BK - BK.mean() - RETAIL_EXTRA,
}'''
assert src.count(old) == 1
src = src.replace(old, new)
src = src.replace('EDGES["zero edge (demeaned)"]', 'EDGES["zero edge (demeaned)"]')

# A Gaussian fit to this book would miss the single most important fact about it
# for a prop account: ONE trade in the left tail breaches a daily loss limit
# outright, and no amount of good sizing survives that.
old = '''t = Table(title="1. Is the option worth its premium?'''
new = '''t0 = Table(title="0. One trade is enough: how often a single trade breaches a 5% "
                 "daily loss limit", title_style="")
for col in ("notional/account", "per-trade vol (% of acct)", "worst trade (% of acct)",
            "P(one trade breaches) empirical", "same, if returns were Gaussian",
            "P(at least one in 3 years)"):
    t0.add_column(col, justify="right" if col != "notional/account" else "left")
from math import erf, sqrt
N_TR_3Y = 1095 / GP.mean()
for L in (0.1, 0.15, 0.2, 0.3, 0.5, 1.0):
    lim = -500.0 / L            # bps of notional equal to -5% of the account
    pe = float((BK <= lim).mean())
    zsc = (lim - BK.mean()) / BK.std()
    pg = 0.5 * (1 + erf(zsc / sqrt(2)))
    t0.add_row(f"{L:g}x", f"{BK.std()*L/100:.1f}%", f"{BK.min()*L/100:.1f}%",
               f"[bold]{pe*100:.2f}%[/bold]", f"{pg*100:.2f}%",
               f"{(1-(1-pe)**N_TR_3Y)*100:.1f}%")
c.print(t0)
c.print(f"[dim]{N_TR_3Y:.0f} trades in a 3-year horizon at this arrival rate. The "
        f"empirical column runs well above the Gaussian one at every size: fitting a "
        f"normal to this book would have understated the chance of instant death and "
        f"recommended a bigger position. This is the whole reason the sweep below "
        f"bootstraps the real trades.[/dim]\\n")

t = Table(title="1. Is the option worth its premium?'''
assert src.count(old) == 1
src = src.replace(old, new)

# and a cross-check of the simulator against the closed form, where they overlap
old = '''t2 = Table(title="2. The same trader against five term sheets'''
new = '''A0 = FIRMS[0]
p1 = A0.max_dd / (A0.max_dd + A0.targets[0])
p2 = A0.max_dd / (A0.max_dd + A0.targets[1])
pred = p1 * p2 * A0.split * A0.max_dd * A0.account - A0.fee
sim = keep["zero edge (demeaned) @0.2x"]["ev"]
c.print(f"[bold]Cross-check against the closed form[/bold] (firm A, zero edge). A "
        f"driftless account passes a static-DD phase with probability dd/(dd+target), "
        f"so P(funded) = {p1:.3f} x {p2:.3f} = {p1*p2:.3f}; once funded the ladder bound "
        f"of ko1.py gives gross = dd = ${A0.max_dd*A0.account:,.0f}. Predicted EV = "
        f"${pred:,.0f}; simulated = ${sim:,.0f} ({sim/pred-1:+.0%}). The simulation sits "
        f"BELOW the bound, and table 0 says why: the left tail trips the daily loss "
        f"limit before the ladder can be climbed. Two independent routes to the same "
        f"order of magnitude is the check that the rulebook code is not inventing "
        f"money.\\n")

t2 = Table(title="2. The same trader against five term sheets'''
assert src.count(old) == 1
src = src.replace(old, new)
open("ko2.py", "w").write(src)
print("patched")
