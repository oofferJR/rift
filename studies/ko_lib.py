"""Shared machinery for the knock-out study -- extracted from ko2.py verbatim.

Pulled out so a follow-up question costs one short script instead of re-running
the whole five-minute sweep. ko2.py keeps its own copy of the reporting; this
holds only the term sheet, the simulator and the sweep helper.
"""
import warnings; warnings.filterwarnings("ignore")
from dataclasses import dataclass, replace
import numpy as np, pandas as pd

S = "/private/tmp/claude-501/s/166282999828/scratchpad"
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


