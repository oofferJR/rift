"""Per-attempt and portfolio metrics, with bps attribution.

The attribution is the point. A single "net bps" hides whether you are losing to
fees, to latency decay, or to legging, and those have completely different
remedies: fees need volume, decay needs colocation, legging needs a different
order type. `attribution` splits them.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def attempt_metrics(fills: pd.DataFrame) -> dict[str, float]:
    """Per-attempt statistics over EVERY attempt, not just the ones that worked.

    This distinction is the whole ballgame. A legged attempt — one leg filled,
    the other missed — is a real position taken and flattened at a real loss,
    and in these tests legging runs 25-45% of attempts. Scoring only the
    both-filled subset therefore drops the entire loss distribution and reports
    a 100% win rate with a strictly positive worst case, which is arithmetically
    guaranteed once you enter only on positive net signal and fill only at
    prices no worse than observed. That number is not a result, it is a
    tautology dressed as one.

    So the P&L series spans all attempts: both-filled contribute their captured
    spread, legged contribute their negative unwind, no-fills contribute zero
    (no capital moved, only opportunity lost). That series is the expected value
    of actually running the thing.

    `*_conditional` fields keep the both-filled-only view, clearly labelled,
    because it is still the right number for "how good is a completed arb" — it
    is just not the right number for "should I run this".
    """
    if fills.empty:
        return {"n_attempts": 0}
    f = fills
    funded = f.get("funded", pd.Series(True, index=f.index)).astype(bool)
    both = f["both_filled"].astype(bool)

    # Every funded attempt counts. No-fills are genuine zeros, not absences.
    attempted = f[funded]
    r_all = attempted["realized_bps"].to_numpy(float) if len(attempted) else np.array([])
    done = f[funded & both]
    r_cond = done["realized_bps"].to_numpy(float) if len(done) else np.array([])

    out = {
        "n_attempts": int(len(f)),
        "n_funded": int(funded.sum()),
        "n_filled": int(len(done)),
        "fill_rate_pct": float(100.0 * len(done) / max(1, len(f))),
        "legged_pct": float(100.0 * f["legged"].mean()),
        "no_fill_pct": float(100.0 * f["no_fill"].mean()),
        "mean_signal_bps": float(f["signal_bps"].mean()),
        "mean_realized_bps": float(r_all.mean()) if r_all.size else 0.0,
        "median_realized_bps": float(np.median(r_all)) if r_all.size else 0.0,
        "mean_decay_bps": float(f["decay_bps"].mean()),
        "total_usd": float(attempted["realized_usd"].sum()) if len(attempted) else 0.0,
        "win_rate_pct": float(100.0 * np.mean(r_all > 0)) if r_all.size else 0.0,
        "mean_realized_bps_conditional": float(r_cond.mean()) if r_cond.size else 0.0,
        "win_rate_pct_conditional": float(100.0 * np.mean(r_cond > 0)) if r_cond.size else 0.0,
    }
    if r_all.size > 1 and r_all.std(ddof=1) > 0:
        out["t_stat"] = float(r_all.mean() / (r_all.std(ddof=1) / np.sqrt(r_all.size)))
        # Per-attempt Sharpe. NOT annualized: annualizing needs an assumption
        # about how many independent attempts a year you can actually fund, and
        # that is an inventory question, not a statistics one.
        out["sharpe_per_trade"] = float(r_all.mean() / r_all.std(ddof=1))
    else:
        out["t_stat"] = 0.0
        out["sharpe_per_trade"] = 0.0
    # --- size asymmetry: why bps and dollars can disagree in SIGN ----------
    # Completed arbs are capped by liquidity on BOTH legs (the min of two
    # constraints); a legged position only needed liquidity on ONE. So wins are
    # systematically smaller than losses, and a strategy with positive mean bps
    # can still bleed cash. This is a real economic effect, not an accounting
    # artifact, and it is invisible in any bps-only report — which is why
    # `total_usd` is the headline and bps is the diagnostic, never the reverse.
    nc = float(done["notional_usd"].mean()) if len(done) else 0.0
    lg = f[funded & f["legged"].astype(bool)]
    nl = float(lg["notional_usd"].mean()) if len(lg) else 0.0
    out["mean_notional_completed"] = nc
    out["mean_notional_legged"] = nl
    out["size_asymmetry"] = float(nc / nl) if nl > 0 else float("inf")
    out["sign_divergence"] = bool(
        r_all.size and out["mean_realized_bps"] > 0 and out["total_usd"] < 0)

    if r_all.size:
        out["worst_bps"] = float(r_all.min())
        out["p05_bps"] = float(np.percentile(r_all, 5))
        out["best_bps"] = float(r_all.max())
    return out


def attribution(fills: pd.DataFrame) -> pd.DataFrame:
    """Where the on-screen signal went, in bps per attempt.

    Signed so the components sum to the realized result: start from the gross
    spread you saw, subtract each leak, arrive at what you kept.
    """
    if fills.empty:
        return pd.DataFrame()
    f = fills
    n = len(f)
    gross_seen = float(f["signal_bps"].sum()) / n
    slip = float((f["slip_buy_bps"] + f["slip_sell_bps"]).sum()) / n
    unwind = float(f["unwind_bps"].sum()) / n
    missed = float(f.loc[f["no_fill"], "signal_bps"].sum()) / n
    blocked = (float(f.loc[~f.get("funded", pd.Series(True, index=f.index)).astype(bool),
                           "signal_bps"].sum()) / n
               if "funded" in f.columns else 0.0)
    kept = float(f.loc[f["both_filled"], "realized_bps"].sum()) / n
    rows = [
        {"component": "signal on screen", "bps_per_attempt": gross_seen},
        {"component": "lost: no fill (gap gone)", "bps_per_attempt": -missed},
        {"component": "lost: adverse slippage", "bps_per_attempt": -slip},
        {"component": "lost: legging unwind", "bps_per_attempt": -unwind},
        {"component": "lost: inventory blocked", "bps_per_attempt": -blocked},
        {"component": "KEPT (realized)", "bps_per_attempt": kept},
    ]
    return pd.DataFrame(rows)


def equity_curve(fills: pd.DataFrame) -> pd.DataFrame:
    if fills.empty:
        return pd.DataFrame(columns=["ts_ms", "cum_usd"])
    f = fills.sort_values("ts_ms")
    # Funded attempts, whether they completed or legged. A legged unwind is a
    # realized cash loss and belongs on the equity curve; excluding it produces
    # a monotonically rising curve with zero drawdown, which is a tell.
    ok = f.get("funded", pd.Series(True, index=f.index)).astype(bool)
    return pd.DataFrame({
        "ts_ms": f["ts_ms"].to_numpy("int64"),
        "cum_usd": np.cumsum(np.where(ok, f["realized_usd"].to_numpy(float), 0.0)),
    })


def max_drawdown_usd(eq: pd.DataFrame) -> float:
    if eq.empty:
        return 0.0
    c = eq["cum_usd"].to_numpy(float)
    return float(np.min(c - np.maximum.accumulate(c)))
