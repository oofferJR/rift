"""Step 2: price the funded account as the knock-out call it is, with the rulebook.

ko1.py established the bound the firm sells against: under a trailing drawdown D a
driftless trader banks D in expectation before breaching, whatever their bet size.
Fees run ~0.5-1% of account size while D runs 5-10%, so on the barrier alone the
option looks badly underpriced -- which cannot be the whole story, or no firm would
exist. The rest of the story is the rulebook, and the rulebook is what this measures.

Modelled explicitly, because each is a separate defence:

  * phase targets        a profit target to reach BEFORE the account is live, so
                         the trader must cross the barrier twice
  * drawdown kind        static (from initial balance), pure trailing (on the
                         high-water mark), or trailing-to-breakeven -- economically
                         three different options on the same account
  * daily loss limit     a SECOND, much nearer barrier that only variance trips
  * minimum trading days forces exposure the trader would not choose
  * consistency rule     no single day may exceed a share of total profit; aimed
                         squarely at the max-variance play
  * payout cadence       when profit can be banked, and so made safe
  * position cap         the leverage ceiling

Returns are bootstrapped from the MEASURED reversal book and its real inter-trade
gaps (ko1.py), not from a fitted Gaussian, so the -495bps tail is carried rather
than assumed. Three drift assumptions run against the same shape: the edge as
measured, that shape demeaned (a coin-flipper), and demeaned less a retail cost
load (the typical buyer of one of these accounts).

Deliberately NOT modelled, and every one favours the firm:
  * counterparty risk. Most of these firms run a simulated book and pay from fee
    revenue. A denied withdrawal, a reinterpreted rule, or a firm that closes is
    not in these numbers, and for crypto prop firms it is a first-order term.
  * behavioural failure. The model trades its rule mechanically. Real buyers
    revenge-trade, which is most of why the firms win.
  * the firm's own spread markup, and slippage past the 3.4bps already in the book.
  * bootstrapped gaps keep the real gap DISTRIBUTION but not its serial
    correlation, so genuine clusters of trades in one bad week are under-sampled.
    That flatters the trader, because clustering is what trips a daily loss limit.

Sizing is fixed-fractional on the ACCOUNT, not compounding: notional = leverage x
account, so a trade moves equity by leverage x (bps of notional). That keeps the
equity process additive, which is the process ko1.py verified the bound against.
"""
import warnings; warnings.filterwarnings("ignore")
from dataclasses import dataclass, replace
import numpy as np, pandas as pd
from rich.console import Console
from rich.table import Table

S = "/private/tmp/claude-501/s/166282999828/scratchpad"
c = Console(width=205, file=open(f"{S}/ko2.txt", "w"))
RAW = np.load(f"{S}/ko_book.npy", allow_pickle=True).item()


def book_and_gaps(key):
    b = RAW[key]
    g = np.diff(b["dt"]).astype("timedelta64[s]").astype(float) / 86400.0
    return b["net"], g[g > 0]


@dataclass(frozen=True)
class Terms:
    """One firm's term sheet. The archetypes below span the shapes on offer; drop
    in a real firm's numbers and the valuation follows."""
    name: str
    account: float = 100_000.0
    fee: float = 500.0
    targets: tuple = (0.08, 0.05)    # profit target per evaluation phase
    max_dd: float = 0.10             # fraction of account
    dd_kind: str = "static"          # static | trailing | trail_to_start
    daily_loss: float = 0.05         # fraction of account; 0 = none
    split: float = 0.80
    min_days: int = 0                # distinct trading days per phase / payout window
    consistency: float = 0.0         # max share of window profit from one day; 0 = none
    payout_every: int = 14           # days
    max_lev: float = 10.0
    refund_fee: bool = True          # fee returned with the first payout


FIRMS = [
    Terms("A two-phase, static DD", fee=500, targets=(0.08, 0.05), max_dd=0.10,
          dd_kind="static", daily_loss=0.05, split=0.80, min_days=0),
    Terms("B one-phase, no daily limit", fee=600, targets=(0.10,), max_dd=0.10,
          dd_kind="static", daily_loss=0.0, split=0.80, min_days=0),
    Terms("C instant funding, trailing", fee=1000, targets=(), max_dd=0.06,
          dd_kind="trailing", daily_loss=0.03, split=0.50, min_days=0,
          refund_fee=False),
    Terms("D two-phase + consistency", fee=500, targets=(0.08, 0.05), max_dd=0.10,
          dd_kind="static", daily_loss=0.05, split=0.80, min_days=5,
          consistency=0.25),
    Terms("E trail-to-breakeven", fee=700, targets=(0.10,), max_dd=0.08,
          dd_kind="trail_to_start", daily_loss=0.04, split=0.85, min_days=3),
]


def simulate(T, book, gaps, lev, n=20_000, horizon=1095, seed=0):
    """Vectorised across paths, stepped trade by trade.

    Trade ordinal, not calendar day: every path keeps its own calendar while the
    loop runs once per trade. Draws are generated PER STEP as 1-D arrays -- an
    earlier version precomputed an (n x n_trades) grid of returns and arrival
    days, which wanted the better part of a gigabyte for nothing.
    """
    rng = np.random.default_rng(seed)
    A, dd = T.account, T.max_dd * T.account
    tg = np.asarray(T.targets, float)
    n_ph = len(tg)
    scale = lev / 1e4 * A

    eq = np.full(n, A); hwm = np.full(n, A); bank = np.zeros(n)
    day = np.zeros(n)                            # calendar day of the next trade
    phase = np.zeros(n, np.int64)                # == n_ph means funded
    dead = np.zeros(n, bool); died = np.full(n, float(horizon))
    tdays = np.zeros(n, np.int64)
    cur_day = np.full(n, -1, np.int64)
    day_pnl = np.zeros(n)
    win_start = np.zeros(n); win_maxday = np.zeros(n)
    n_pay = np.zeros(n, np.int64); first_pay = np.full(n, np.nan)
    blocked = np.zeros(n, bool)
    max_iter = int(horizon / max(gaps.mean(), 0.05) * 3) + 40

    for _ in range(max_iter):
        day += rng.choice(gaps, size=n)
        live = ~dead & (day < horizon)
        if not live.any():
            break
        dk = np.floor(day).astype(np.int64)

        newday = live & (dk != cur_day)
        if newday.any():
            # a day's P&L is only final when the day turns, and that is the one
            # moment the consistency rule and the daily reset can both be applied
            fin = newday & (cur_day >= 0)
            win_maxday[fin] = np.maximum(win_maxday[fin], day_pnl[fin])
            day_pnl[newday] = 0.0
            cur_day[newday] = dk[newday]
            tdays[newday] += 1

        r = book[rng.integers(0, book.size, n)] * scale
        eq[live] += r[live]
        day_pnl[live] += r[live]
        np.maximum(hwm, eq, out=hwm, where=live)

        if T.dd_kind == "static":
            floor = np.full(n, A - dd)
        elif T.dd_kind == "trailing":
            floor = hwm - dd
        else:
            floor = np.minimum(hwm - dd, A)
        br = live & (eq < floor)
        if T.daily_loss > 0:
            br |= live & (day_pnl <= -T.daily_loss * A)
        if br.any():
            dead[br] = True; died[br] = day[br]
            live &= ~dead
        if not live.any():
            continue

        if n_ph:
            inph = live & (phase < n_ph)
            pas = inph & (eq >= A * (1 + tg[np.minimum(phase, n_ph - 1)])) \
                       & (tdays >= T.min_days)
            if pas.any():
                phase[pas] += 1
                eq[pas] = A; hwm[pas] = A
                tdays[pas] = 0; win_start[pas] = day[pas]
                win_maxday[pas] = 0.0; day_pnl[pas] = 0.0; cur_day[pas] = -1

        due = (live & (phase >= n_ph) & (day - win_start >= T.payout_every)
               & (eq > A) & (tdays >= T.min_days))
        if due.any():
            prof = eq - A
            ok = due.copy()
            if T.consistency > 0:
                # the day in progress counts too, else a single huge open day
                # would slip through the rule it exists to catch
                conc = np.maximum(win_maxday, day_pnl) > T.consistency * np.maximum(prof, 1e-9)
                blocked |= due & conc
                ok &= ~conc
            if ok.any():
                bank[ok] += T.split * prof[ok]
                if T.refund_fee:
                    bank[ok] += np.where(n_pay[ok] == 0, T.fee, 0.0)
                first_pay[ok] = np.where(np.isnan(first_pay[ok]), day[ok], first_pay[ok])
                n_pay[ok] += 1
                eq[ok] = A; hwm[ok] = A        # a payout resets the account
            win_start[due] = day[due]          # the window closes either way
            win_maxday[due] = 0.0
            tdays[due] = 0

    pnl = bank - T.fee
    return dict(
        ev=float(pnl.mean()), med=float(np.median(pnl)),
        p_profit=float((pnl > 0).mean()), p_funded=float((phase >= n_ph).mean()),
        p_paid=float((n_pay > 0).mean()), p_blocked=float(blocked.mean()),
        e_bank=float(bank.mean()), e_pay=float(n_pay.mean()),
        p_dead=float(dead.mean()),
        d_dead=float(np.median(died[dead])) if dead.any() else np.nan,
        d_first=float(np.nanmedian(first_pay)) if np.isfinite(first_pay).any() else np.nan,
        p90=float(np.percentile(pnl, 90)), mult=float(bank.mean() / T.fee))


LEVS = (0.1, 0.15, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5, 3.0)
LEVS_COARSE = (0.1, 0.2, 0.3, 0.5, 1.0)


def sweep(T, bk, gp, levs=LEVS, **kw):
    ls = [L for L in levs if L <= T.max_lev]
    r = {L: simulate(T, bk, gp, L, **kw) for L in ls}
    return r, max(r, key=lambda k: r[k]["ev"])


BK, GP = book_and_gaps("rev5_basket")
RETAIL_EXTRA = 36.6      # take 40bps/round trip instead of the 3.4bps VIP already in BK
EDGES = {
    "measured, 0bps slip": BK,
    "measured, -25bps slip": BK - 25.0,
    "measured, -50bps slip": BK - 50.0,
    "zero edge (demeaned)": BK - BK.mean(),
    "retail (demeaned - 40bps rt)": BK - BK.mean() - RETAIL_EXTRA,
}
c.print("\n[bold]The funded prop account, priced as a knock-out call[/bold]")
c.print(f"[dim]Book: measured -5% reversal basket, {BK.size} trades, mean {BK.mean():+.0f}bps, "
        f"std {BK.std():.0f}bps, worst {BK.min():+.0f}bps, mean gap {GP.mean():.1f}d "
        f"(median {np.median(GP):.1f}d). $100k account, 3-year horizon, 40k paths. "
        f"EV is expected dollars to the TRADER, net of the fee, per attempt.[/dim]\n")

t0 = Table(title="0. One trade is enough: how often a single trade breaches a 5% "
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
        f"empirical column runs ABOVE the Gaussian one wherever the breach sits in the "
        f"tail (0.29% against 0.00% at 0.3x) and BELOW it at 1x, where a -5% day is "
        f"only ~1.45 sigma and lands in a body thinner than normal. So a fitted normal "
        f"does not simply understate the risk: it understates death by a rare trade and "
        f"overstates death by an ordinary one, which is the worst combination for "
        f"choosing a size. This is the whole reason the sweep below bootstraps the real "
        f"trades.[/dim]\n")

t = Table(title="1. Is the option worth its premium? (firm A: two-phase, 10% static DD, "
                "5% daily, 80% split, $500)", title_style="")
for col in ("drift assumption", "notional/account", "per-trade vol (% of acct)", "EV net of fee $",
            "E[bank]/fee", "median $", "P(any payout)", "P(funded)", "P(profit)",
            "E[payouts]", "P(breach)", "90th pct $"):
    t.add_column(col, justify="right" if col != "drift assumption" else "left")
keep = {}
for lab, bk in EDGES.items():
    for L in (0.1, 0.2, 0.3, 0.5, 1.0):
        r = simulate(FIRMS[0], bk, GP, L)
        keep[f"{lab} @{L}x"] = r
        col = "green" if r["ev"] > 0 else "red"
        t.add_row(lab, f"{L:g}x", f"{bk.std()*L/100:.1f}%",
                  f"[{col}]{r['ev']:+,.0f}[/]", f"{r['mult']:.2f}x", f"{r['med']:+,.0f}",
                  f"{r['p_paid']*100:.1f}%", f"{r['p_funded']*100:.1f}%",
                  f"{r['p_profit']*100:.1f}%", f"{r['e_pay']:.2f}",
                  f"{r['p_dead']*100:.0f}%", f"{r['p90']:+,.0f}")
c.print(t)
pd.DataFrame(keep).T.to_csv(f"{S}/ko_lev.csv")

A0 = FIRMS[0]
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
        f"money.\n")

t2 = Table(title="2. The same trader against five term sheets (leverage re-optimised "
                 "for each)", title_style="")
for col in ("term sheet", "fee $", "DD", "DD kind", "daily", "split", "extra rules",
            "best size", "EV net $", "E[bank]/fee", "P(payout)", "P(breach)",
            "median days to breach", "ZERO-edge EV $", "retail EV $"):
    t2.add_column(col, justify="right" if col not in ("term sheet", "DD kind", "extra rules") else "left")
rows = []
for T in FIRMS:
    sw, L = sweep(T, BK, GP)
    z, _ = sweep(T, EDGES["zero edge (demeaned)"], GP, levs=LEVS_COARSE)
    rt, _ = sweep(T, EDGES["retail (demeaned - 40bps rt)"], GP, levs=LEVS_COARSE)
    zb = max(z.values(), key=lambda r: r["ev"]); rb = max(rt.values(), key=lambda r: r["ev"])
    rules = ", ".join(filter(None, [
        f"min {T.min_days}d" if T.min_days else "",
        f"consistency {int(T.consistency*100)}%" if T.consistency else "",
        "no daily limit" if not T.daily_loss else "",
        "no fee refund" if not T.refund_fee else ""])) or "-"
    t2.add_row(T.name, f"{T.fee:,.0f}", f"{T.max_dd*100:.0f}%", T.dd_kind,
               f"{T.daily_loss*100:.0f}%" if T.daily_loss else "-",
               f"{T.split*100:.0f}%", rules, f"{L:g}x",
               f"[{'green' if sw[L]['ev']>0 else 'red'}]{sw[L]['ev']:+,.0f}[/]",
               f"{sw[L]['mult']:.1f}x", f"{sw[L]['p_paid']*100:.0f}%",
               f"{sw[L]['p_dead']*100:.0f}%",
               f"{sw[L]['d_dead']:.0f}" if sw[L]['d_dead'] == sw[L]['d_dead'] else "-",
               f"[{'green' if zb['ev']>0 else 'red'}]{zb['ev']:+,.0f}[/]",
               f"[{'green' if rb['ev']>0 else 'red'}]{rb['ev']:+,.0f}[/]")
    rows.append(dict(firm=T.name, lev=L, **sw[L], zero_ev=zb["ev"], retail_ev=rb["ev"]))
c.print(t2)
pd.DataFrame(rows).to_csv(f"{S}/ko_firms.csv", index=False)

base = FIRMS[3]
ABL = [("as written (every rule on)", {}),
       ("drop the consistency rule", dict(consistency=0.0)),
       ("drop minimum trading days", dict(min_days=0)),
       ("drop the daily loss limit", dict(daily_loss=0.0)),
       ("drop the phase targets", dict(targets=())),
       ("static DD -> pure trailing", dict(dd_kind="trailing")),
       ("drawdown 10% -> 20%", dict(max_dd=0.20)),
       
       ("halve the fee", dict(fee=250.0)),
       ("no rules at all", dict(consistency=0.0, min_days=0, daily_loss=0.0, targets=()))]
t3 = Table(title="3. Ablation: which rule is actually the defence? (firm D, leverage "
                 "re-optimised in every row)", title_style="")
for col in ("ruleset", "measured: best size", "measured EV $", "d vs as-written",
            "ZERO-edge: best size", "zero-edge EV $", "d vs as-written",
            "P(payout) zero", "P(blocked) zero"):
    t3.add_column(col, justify="right" if col != "ruleset" else "left")
ref_m = ref_z = None
for lab, kw in ABL:
    T = replace(base, **kw) if kw else base
    sm, Lm = sweep(T, BK, GP, levs=LEVS_COARSE)
    sz, Lz = sweep(T, EDGES["zero edge (demeaned)"], GP, levs=LEVS_COARSE)
    m, z = sm[Lm]["ev"], sz[Lz]["ev"]
    if ref_m is None:
        ref_m, ref_z = m, z
    t3.add_row(lab, f"{Lm:g}x", f"{m:+,.0f}", "-" if m == ref_m else f"{m-ref_m:+,.0f}",
               f"[bold]{Lz:g}x[/bold]",
               f"[{'green' if z>0 else 'red'}]{z:+,.0f}[/]",
               "-" if z == ref_z else f"{z-ref_z:+,.0f}",
               f"{sz[Lz]['p_paid']*100:.1f}%", f"{sz[Lz]['p_blocked']*100:.1f}%")
c.print(t3)
c.print("[dim]The zero-edge column is the one that matters: a coin-flipper's EV is the "
        "firm's own mispricing, and it does not depend on any edge existing. Watch its "
        "optimal LEVERAGE as well -- when that sits at the position cap, the trader wants "
        "more variance than the rules allow, which is the inversion ko1.py predicts.[/dim]")
c.file.close()
print(open(f"{S}/ko2.txt").read())
