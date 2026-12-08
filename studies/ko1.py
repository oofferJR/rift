"""A funded prop account is a knock-out call. Step 1: the barrier math, checked.

The user's framing is right and it inverts everything measured so far. With your
own money you maximise log wealth, so you want a high win rate and small bets.
Inside a funded account you have bought an option: premium = the evaluation fee,
strike ~ starting equity (you are paid only on profits above it), and -- the part
that makes it interesting -- the max-drawdown limit is a KNOCK-OUT BARRIER. Owning
convexity means you want variance, not expectancy.

Before simulating any rulebook, the barrier itself has an exact answer worth
knowing, because it bounds everything else.

  Claim: a DRIFTLESS equity curve under a trailing drawdown limit D earns, in
  expectation, total gross profit exactly D before it breaches.

  Ladder argument: from any high-water mark, the chance of advancing the HWM by
  eps before drawing down D is the gambler's-ruin ratio D/(D+eps). So the number
  of eps-advances is geometric with mean D/eps, and the total advance is
  eps * D/eps = D.

  With per-unit-time drift mu and variance sigma^2 the same argument integrates to

      E[total gain] = (sigma^2 / 2mu) * (exp(2 mu D / sigma^2) - 1)

  which tends to D as mu -> 0, blows up exponentially for mu > 0, and is bounded
  BELOW D for mu < 0.

Why that one formula decides the whole question: bet size s scales mu linearly and
sigma^2 quadratically, so the exponent 2 mu D / sigma^2 scales as 1/s. A trader
with an edge should therefore bet SMALL (the exponent is their friend), and a
trader with NEGATIVE edge -- after costs, which is most people -- maximises
expected payout by betting as LARGE as possible, converging up to the driftless
bound D from below. That is Kelly turned inside out, and it is the firm's problem,
not the trader's.

This script (a) pulls the real per-trade distribution and real arrival spacing of
the measured reversal rule, since a simulation on invented returns would only
restate its own assumptions, and (b) checks both analytic claims by Monte Carlo
so that the rulebook simulation in ko2.py is standing on something verified.
"""
import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from rich.console import Console
from rich.table import Table

S = "/private/tmp/claude-501/s/166282999828/scratchpad"
RT_VIP, HOLD, LOOKBACK = 3.4, 12, 12          # bps round trip, bars (5min), bars
c = Console(width=175, file=open(f"{S}/ko1.txt", "w"))

# ----------------------------------------------------------------- A. real trades
import os
CACHE = f"{S}/ko_book.npy"
if os.path.exists(CACHE):
    books = {k: pd.Series(v["net"], index=pd.to_datetime(v["dt"], utc=True))
             for k, v in np.load(CACHE, allow_pickle=True).item().items()}
    YRS = float(open(f"{S}/ko_yrs.txt").read())
    d = None
else:
    p = pd.read_parquet(f"{S}/br_panel.parquet").sort_values(["sym", "ts_ms"])
    frames = []
    for sym, g in p.groupby("sym", sort=False):
        g = g.reset_index(drop=True)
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
    d["hour"] = d.dt.dt.floor("h")
    YRS = (d.dt.max() - d.dt.min()).days / 365.25


    def decluster(mask, gap):
        keep = []
        for sym, g in d[mask].groupby("sym", sort=False):
            last, idx = -10**9, g.index.to_numpy()
            for i, ix in zip(d.index.get_indexer(idx), idx):
                if i - last >= gap:
                    keep.append(ix); last = i
        return pd.Index(keep)


    books = {}
    for lab, drop in (("rev5", -0.05), ("rev3", -0.03)):
        sel = decluster((d.ret_1h <= drop) & d.fwd.notna(), max(12, HOLD))
        tr = d.loc[sel, ["sym", "dt", "hour", "fwd"]].copy()
        tr["net"] = tr.fwd - RT_VIP
        # BTC alone, and the equal-weight basket as ONE position per firing hour --
        # the honest unit, since same-hour alt entries are 0.628 correlated.
        books[f"{lab}_btc"] = tr[tr.sym == "BTCUSDT"].set_index("dt").net.sort_index()
        bk = tr.groupby("hour").net.mean().sort_index()
        bk.index.name = "dt"
        books[f"{lab}_basket"] = bk

t = Table(title="A. The measured reversal book: per-trade distribution and arrival rate",
          title_style="")
for col in ("book", "trades", "per yr", "mean bps", "std bps", "skew", "worst",
            "best", "% up", "median gap (days)"):
    t.add_column(col, justify="right" if col != "book" else "left")
for k, v in books.items():
    gap = pd.Series(v.index).diff().dt.total_seconds().div(86400).median()
    t.add_row(k, f"{len(v):,}", f"{len(v)/YRS:.1f}", f"{v.mean():+.1f}",
              f"{v.std():.1f}", f"{v.skew():+.2f}", f"{v.min():+.0f}",
              f"{v.max():+.0f}", f"{(v>0).mean()*100:.0f}%",
              f"{gap:.1f}" if gap == gap else "-")
c.print(t)
c.print(f"[dim]{YRS:.1f} years of 5-minute bars, 20 perps. "
        f"bps of NOTIONAL, net of the 3.4bps VIP round trip. At leverage L a trade "
        f"moves equity by L x these bps. Survivorship and alt slippage both flatter "
        f"these numbers (CONTRACT 35); that bias carries into everything below.[/dim]\n")

if d is not None:
    np.save(CACHE, {k: {"net": v.values, "dt": v.index.values}
                    for k, v in books.items()}, allow_pickle=True)
    open(f"{S}/ko_yrs.txt", "w").write(str(YRS))
    pd.Series({k: float(pd.Series(v.index).diff().dt.total_seconds().median()/86400)
               for k, v in books.items()}).to_csv(f"{S}/ko_gaps.csv")

# ------------------------------------------------- B. does the ladder bound hold?
def trail_mc(mu, sg, D, n=20_000, max_steps=150_000, seed=0):
    """Total gain before a trailing drawdown of D, Gaussian steps per unit time.

    One step at a time over a COMPACTED array of survivors. The chunked version
    of this held a (steps x paths) grid and wanted gigabytes; here the array
    shrinks as paths breach, so the cost tracks sum_t n_alive(t) rather than
    n x max_steps.
    """
    rng = np.random.default_rng(seed)
    eq = np.zeros(n); hwm = np.zeros(n)
    idx = np.arange(n)                  # which original path each slot is
    out_hwm = np.zeros(n); out_day = np.full(n, max_steps, np.int64)
    for s in range(max_steps):
        if idx.size == 0:
            break
        eq += rng.normal(mu, sg, size=idx.size)
        np.maximum(hwm, eq, out=hwm)
        br = (hwm - eq) >= D
        if br.any():
            out_hwm[idx[br]] = hwm[br]
            out_day[idx[br]] = s + 1
            keep = ~br
            idx, eq, hwm = idx[keep], eq[keep], hwm[keep]
    if idx.size:                        # censored: bank what they had reached
        out_hwm[idx] = hwm
    return out_hwm, out_day, np.isin(np.arange(n), idx)


def analytic(mu, sg, D):
    if abs(mu) < 1e-15:
        return D
    x = 2 * mu * D / sg ** 2
    return (sg ** 2 / (2 * mu)) * np.expm1(x)


t2 = Table(title="B. Trailing-barrier bound, Monte Carlo vs closed form "
                 "(D = 10,000 units of equity)", title_style="")
for col in ("per-step drift", "per-step vol", "2*mu*D/sigma^2", "MC E[gain]",
            "closed form", "err", "MC median", "mean steps", "censored"):
    t2.add_column(col, justify="right" if col != "per-step drift" else "left")
D = 10_000.0
for mu, sg in ((0.0, 1000.0), (0.0, 300.0), (0.0, 100.0),
               (+5.0, 300.0), (+15.0, 300.0),
               (-5.0, 300.0), (-15.0, 300.0), (-5.0, 100.0)):
    hwm, da, alive = trail_mc(mu, sg, D)
    a = analytic(mu, sg, D)
    t2.add_row(f"{mu:+.1f}", f"{sg:.0f}", f"{2*mu*D/sg**2:+.2f}",
               f"{hwm.mean():,.0f}", f"{a:,.0f}",
               f"{(hwm.mean()/a - 1)*100:+.1f}%", f"{np.median(hwm):,.0f}",
               f"{da.mean():,.0f}", f"{alive.mean()*100:.1f}%")
c.print(t2)
c.print("[dim]'censored' = paths still alive at 200k steps; their banked HWM is counted "
        "as-is, so a large censored share biases MC DOWN. The driftless rows are the "
        "bound itself: E = D exactly, whatever the step size -- a coin-flipper under a "
        "$10k trailing limit earns $10k gross before breaching, and bet size does not "
        "change it. Positive drift is exponential in 2*mu*D/sigma^2; negative drift is "
        "capped below D.[/dim]\n")

# ------------------------------------------- C. Kelly, inverted: gain vs bet size
t3 = Table(title="C. The inversion: expected gross profit before breach vs BET SIZE",
           title_style="")
for col in ("edge per trade", "bet size (vol/trade)", "2*mu*D/sigma^2",
            "E[gross before breach]", "vs driftless bound", "own-money verdict"):
    t3.add_column(col, justify="right" if col not in ("edge per trade", "own-money verdict") else "left")
for lab, m_unit in (("+ edge (+10/unit)", +10.0), ("zero edge", 0.0),
                    ("- edge (-10/unit)", -10.0)):
    for s in (0.5, 1.0, 2.0, 4.0, 8.0):
        mu, sg = m_unit * s, 100.0 * s      # drift linear in size, vol linear in size
        a = analytic(mu, sg, D)
        t3.add_row(lab, f"{s:.1f}x", f"{2*mu*D/sg**2:+.2f}", f"{a:,.0f}",
                   f"{a/D:.2f}x",
                   "bet small" if m_unit > 0 else ("irrelevant" if m_unit == 0 else "bet LARGE"))
c.print(t3)
c.print("[dim]Same per-unit edge throughout; only size changes. The exponent carries a "
        "1/s, so an edge is worth exponentially more at small size, while a NEGATIVE "
        "edge is diluted toward the driftless bound by betting bigger. Hence the "
        "inversion: inside the barrier, a losing trader's best play is maximum "
        "variance. What stops it is not the math -- it is the rulebook, measured next.[/dim]")
c.file.close()
print(open(f"{S}/ko1.txt").read())
