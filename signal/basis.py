"""The perp-spot basis: the same thesis with the limits to arbitrage removed.

Why this study exists. The cross-venue spot result in this repo is structurally
negative, and the reason is never the signal -- it is settlement. Moving BTC
between Binance and Coinbase to rebalance takes tens of minutes, so a venue
pair is capital-constrained in exactly the regime where the edge appears. The
perp-spot basis removes that constraint completely:

  both legs on ONE venue    no withdrawal, no on-chain rail, no bridge
  cross-margined            one collateral pool, no two-sided inventory
  same matching engine      no relative clock drift, no cross-venue latency
  no transfer at all        rebalancing is a position change, not a payment

So if the cross-venue thesis failed because of limits to arbitrage, the basis
trade is where it should work. This module asks whether it does, and the answer
is the most useful thing in the repo, because it is a clean negative.

Two distinct trades live in the basis and they must not be conflated:

  CONVERGENCE   open both legs when the basis deviates from its own norm, close
                both when it reverts. Pays four taker fees. Needs the DEVIATION
                to exceed the round trip, and the deviation is not the level.
  CARRY         hold long spot / short perp and collect funding. Pays four taker
                fees once, then earns funding for as long as you hold. Needs
                funding to cover the entry cost over the holding period, which
                makes it a term trade, not a latency trade.

The persistent -4.4bps mean basis is NOT tradeable edge: it is the market's
price for the funding stream, and shorting it means paying that stream. Only the
deviation is tradeable, which is why everything here is measured against a
trailing norm rather than against zero.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from core.fees import MAKER_BPS, TAKER_BPS


def roundtrip_cost_bps(tier: str = "retail",
                       legs: tuple[str, str] = ("binance", "binance_perp"),
                       maker_entry: bool = False, maker_exit: bool = False) -> float:
    """Cost of a full open-and-close of BOTH legs, in bps of notional.

    Four fills: open spot, open perp, close spot, close perp. Entry and exit are
    controlled SEPARATELY and deliberately, because they are not symmetric and a
    single `maker_legs` count hides the asymmetry that decides the trade:

      entry   you are trying to get on while a dislocation exists. A resting
              order fills only if the market comes to you, and in a convergence
              trade the market coming to you means the deviation got WORSE. So
              a maker entry is adversely selected: you are filled preferentially
              on the trades you did not want.
      exit    you have the position and you have time. Resting here is cheap and
              realistic, and failing to fill just extends the hold.

    So `maker_entry=False, maker_exit=True` is the honest middle case, all-taker
    is the pessimistic bound, and all-maker is an upper bound that assumes away
    the one thing that makes market making hard. Quote all three or none.
    """
    spot, perp = legs

    def rate(venue: str, maker: bool) -> float:
        tbl = (MAKER_BPS if maker else TAKER_BPS).get(venue)
        if tbl is None:
            tbl = (MAKER_BPS if maker else TAKER_BPS)["binance"]
        return float(tbl.get(tier, tbl["retail"]))

    return float(rate(spot, maker_entry) + rate(perp, maker_entry)
                 + rate(spot, maker_exit) + rate(perp, maker_exit))


@dataclass
class BasisStats:
    """What the basis actually does, and whether any of it clears costs."""
    n_bars: int
    n_days: int
    level_bps: dict[str, float]
    dev_bps: dict[str, float]
    half_life_min: float
    hl_r2: float
    ar1: float
    cost_by_tier: dict[str, float]
    clear_rate: dict[str, float]
    by_regime: pd.DataFrame = field(default_factory=pd.DataFrame)
    extremes: pd.DataFrame = field(default_factory=pd.DataFrame)

    @property
    def verdict(self) -> str:
        best = min(self.cost_by_tier.values())
        if self.dev_bps["p99.9"] < best:
            return (f"DEAD: the 99.9th-percentile deviation ({self.dev_bps['p99.9']:.1f}bps) "
                    f"is below the cheapest round trip ({best:.1f}bps). No fee tier, "
                    f"no latency, no sizing changes this.")
        rate = max(self.clear_rate.values())
        if rate < 0.001:
            return (f"MARGINAL: deviations clear the cheapest round trip in "
                    f"{rate*100:.3f}% of bars. Tradeable only as a rare event.")
        return f"LIVE: deviations clear costs in {rate*100:.2f}% of bars."


def _pctiles(s: pd.Series) -> dict[str, float]:
    s = s.dropna()
    q = s.quantile([0.001, 0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99, 0.999])
    return {"mean": float(s.mean()), "std": float(s.std()),
            "min": float(s.min()), "p0.1": float(q[0.001]), "p1": float(q[0.01]),
            "p5": float(q[0.05]), "p50": float(q[0.5]), "p95": float(q[0.95]),
            "p99": float(q[0.99]), "p99.9": float(q[0.999]), "max": float(s.max())}


def deviation(p: pd.DataFrame, lookback_bars: int = 288) -> pd.Series:
    """Basis minus its own trailing mean, in bps. The tradeable component.

    `lookback_bars` defaults to one day on a 5-minute grid. The trailing mean is
    shifted by one bar so the norm never contains the observation being judged
    against it -- without the shift a deviation is partly measured against
    itself and mean-reversion is overstated.
    """
    m = p["basis_bps"].rolling(lookback_bars, min_periods=lookback_bars // 4).mean().shift(1)
    return p["basis_bps"] - m


def half_life(dev: pd.Series, bar_min: float = 5.0,
              max_lag: int = 24) -> tuple[float, float, float]:
    """Mean-reversion half-life from the AR(1) decay of the deviation.

    Fitted on the autocorrelation profile rather than a single lag-1 estimate,
    because a single lag is dominated by microstructure noise and reports a
    half-life far shorter than the one a trade would actually experience.
    Returns (half_life_minutes, r2, ar1).
    """
    d = dev.dropna().to_numpy()
    if len(d) < 100:
        return float("nan"), float("nan"), float("nan")
    d = d - d.mean()
    lags = np.arange(1, max_lag + 1)
    ac = np.array([np.corrcoef(d[:-l], d[l:])[0, 1] for l in lags])
    ok = ac > 1e-3
    if ok.sum() < 3:
        return float("nan"), float("nan"), float(ac[0])
    x, y = lags[ok].astype(float), np.log(ac[ok])
    slope, icpt = np.polyfit(x, y, 1)
    pred = slope * x + icpt
    ss = 1.0 - np.sum((y - pred) ** 2) / max(np.sum((y - y.mean()) ** 2), 1e-12)
    hl = float("nan") if slope >= 0 else float(-np.log(2.0) / slope * bar_min)
    return hl, float(ss), float(ac[0])


def analyze(p: pd.DataFrame, bar_min: float = 5.0,
            lookback_bars: int = 288,
            tiers: tuple[str, ...] = ("retail", "active", "prop", "vip")) -> BasisStats:
    """The whole basis picture: level, deviation, reversion speed, and costs."""
    p = p.copy()
    p["dev_bps"] = deviation(p, lookback_bars)
    hl, r2, ar1 = half_life(p["dev_bps"], bar_min=bar_min)

    cost = {t: roundtrip_cost_bps(t) for t in tiers}
    absdev = p["dev_bps"].abs()
    n = int(absdev.notna().sum())
    clear = {t: float((absdev > c).sum()) / max(n, 1) for t, c in cost.items()}

    by_reg = pd.DataFrame()
    if "rv_1h_pct30d" in p.columns:
        q = pd.cut(p["rv_1h_pct30d"], [0, .2, .4, .6, .8, 1.0],
                   labels=["Q1 calm", "Q2", "Q3", "Q4", "Q5 stress"])
        by_reg = (p.assign(_q=q, _abs=absdev)
                  .groupby("_q", observed=True)
                  .agg(n=("basis_bps", "size"),
                       level_mean=("basis_bps", "mean"),
                       level_std=("basis_bps", "std"),
                       abs_dev_mean=("_abs", "mean"),
                       abs_dev_p99=("_abs", lambda s: s.quantile(0.99)),
                       abs_dev_max=("_abs", "max"),
                       rv=("rv_1h", "mean"))
                  .reset_index())

    cols = [c for c in ["dt", "day", "basis_bps", "dev_bps", "rv_1h",
                        "funding_ann", "open_interest_usd", "depth_0p2pct_usd"]
            if c in p.columns]
    ext = (p.loc[absdev.nlargest(12).index, cols]
           .sort_values("dev_bps", key=abs, ascending=False).reset_index(drop=True))

    return BasisStats(
        n_bars=len(p), n_days=int(p["day"].nunique()) if "day" in p else 0,
        level_bps=_pctiles(p["basis_bps"]), dev_bps=_pctiles(absdev),
        half_life_min=hl, hl_r2=r2, ar1=ar1,
        cost_by_tier=cost, clear_rate=clear, by_regime=by_reg, extremes=ext,
    )


# ---------------------------------------------------------------------------
# Carry: the trade the basis actually supports
# ---------------------------------------------------------------------------
@dataclass
class CarryResult:
    tier: str
    hold_hours: float
    n_trades: int
    entry_cost_bps: float
    gross_funding_bps: float
    basis_drift_bps: float
    net_bps: float
    net_ann_pct: float
    win_rate: float
    worst_bps: float
    best_bps: float
    breakeven_hours: float


def carry_study(p: pd.DataFrame, tier: str = "retail", hold_hours: float = 24.0,
                bar_min: float = 5.0, maker_entry: bool = False,
                maker_exit: bool = False) -> CarryResult:
    """Long spot / short perp, held for `hold_hours`, collecting funding.

    Three P&L components, kept separate because they have different signs and
    different reliability:

      entry cost     four fills, paid with certainty, known in advance
      funding        earned per 8h settlement while short the perp
      basis drift    the basis at exit minus at entry; mean-zero in theory and
                     the reason this is not a free lunch

    Entries are spaced by the holding period so no two overlap. Overlapping
    entries would multiply the apparent trade count without adding independent
    observations, and every confidence interval built on them would be wrong.
    """
    per_hold = max(1, int(round(hold_hours * 60.0 / bar_min)))
    cost = roundtrip_cost_bps(tier, maker_entry=maker_entry, maker_exit=maker_exit)

    q = p.dropna(subset=["basis_bps", "funding_ann"]).reset_index(drop=True)
    idx = np.arange(0, len(q) - per_hold, per_hold)
    if len(idx) == 0:
        raise ValueError("span shorter than one holding period")

    entry_basis = q["basis_bps"].to_numpy()[idx]
    exit_basis = q["basis_bps"].to_numpy()[idx + per_hold]
    # Funding earned: average annualized rate over the hold, scaled to the hold.
    fund = np.array([q["funding_ann"].to_numpy()[i:i + per_hold].mean() for i in idx])
    gross = fund * (hold_hours / (365 * 24)) * 1e4      # ann decimal -> bps of hold
    # Sign discipline, because it is easy to get backwards. With basis defined
    # as (perp/spot - 1), a long-spot/short-perp book earns -(d basis): if the
    # perp gains on spot the short leg loses more than the long leg makes. A
    # perp never expires, so this term has no convergence to harvest -- over
    # long holds it is mean-zero noise, and the expected P&L is funding minus
    # cost. Anyone quoting a basis trade's "convergence profit" on a perp is
    # describing an instrument that does not exist.
    drift = -(exit_basis - entry_basis)
    net = gross + drift - cost

    ann = net / 1e4 * (365 * 24 / hold_hours) * 100.0
    be = float("inf")
    mf = float(np.mean(fund))
    if mf > 0:
        be = float(cost / 1e4 / mf * 365 * 24)

    return CarryResult(
        tier=tier, hold_hours=hold_hours, n_trades=len(idx), entry_cost_bps=cost,
        gross_funding_bps=float(np.mean(gross)), basis_drift_bps=float(np.mean(drift)),
        net_bps=float(np.mean(net)), net_ann_pct=float(np.mean(ann)),
        win_rate=float(np.mean(net > 0)), worst_bps=float(np.min(net)),
        best_bps=float(np.max(net)), breakeven_hours=be,
    )


def carry_grid(p: pd.DataFrame, tiers=("retail", "active", "prop", "vip"),
               holds=(8.0, 24.0, 72.0, 168.0, 720.0), bar_min: float = 5.0,
               maker_entry: bool = False, maker_exit: bool = False) -> pd.DataFrame:
    rows = []
    for t in tiers:
        for h in holds:
            try:
                r = carry_study(p, t, h, bar_min, maker_entry, maker_exit)
            except ValueError:
                continue
            rows.append({"tier": t, "hold_h": h, "n": r.n_trades,
                         "cost_bps": r.entry_cost_bps, "funding_bps": r.gross_funding_bps,
                         "drift_bps": r.basis_drift_bps, "net_bps": r.net_bps,
                         "net_ann_%": r.net_ann_pct, "win": r.win_rate,
                         "worst_bps": r.worst_bps, "breakeven_h": r.breakeven_hours})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Convergence: trade the deviation
# ---------------------------------------------------------------------------
def convergence_study(p: pd.DataFrame, tier: str = "vip", entry_bps: float | None = None,
                      max_hold_bars: int = 72, bar_min: float = 5.0,
                      lookback_bars: int = 288, maker_entry: bool = False,
                      maker_exit: bool = False) -> pd.DataFrame:
    """Enter when |deviation| exceeds a threshold, exit on reversion or timeout.

    `entry_bps` defaults to the round-trip cost, which is the only threshold
    that can possibly be profitable. Exits are at full reversion to the trailing
    norm or at `max_hold_bars`, whichever comes first. Entries are non-overlapping.
    """
    cost = roundtrip_cost_bps(tier, maker_entry=maker_entry, maker_exit=maker_exit)
    thr = cost if entry_bps is None else float(entry_bps)
    q = p.copy()
    q["dev_bps"] = deviation(q, lookback_bars)
    q = q.dropna(subset=["dev_bps"]).reset_index(drop=True)
    dev = q["dev_bps"].to_numpy()

    rows, i = [], 0
    while i < len(dev) - 1:
        if abs(dev[i]) <= thr:
            i += 1
            continue
        # Be explicit about the position rather than chaining sign flips.
        # position = -1 means SHORT the basis (short perp, long spot), which is
        # what you put on when the basis sits ABOVE its norm. A short-basis book
        # earns -(d basis), so P&L = position * (dev_exit - dev_entry) in both
        # directions. Writing it as a product of two signs invites exactly the
        # double-negation that made this read as a loss before fees.
        position = -1.0 if dev[i] > 0 else 1.0
        j_end = min(i + max_hold_bars, len(dev) - 1)
        j = i + 1
        while j < j_end and np.sign(dev[j]) == np.sign(dev[i]) and abs(dev[j]) > 0:
            j += 1
        gross = float(position * (dev[j] - dev[i]))
        rows.append({"dt": q["dt"].iloc[i] if "dt" in q else i,
                     "position": position,
                     "entry_dev": float(dev[i]), "exit_dev": float(dev[j]),
                     "bars_held": j - i, "gross_bps": gross,
                     "cost_bps": cost, "net_bps": gross - cost,
                     "timeout": j >= j_end})
        i = j + 1
    out = pd.DataFrame(rows)
    out.attrs["threshold_bps"] = thr
    out.attrs["tier"] = tier
    out.attrs["maker_entry"] = maker_entry
    out.attrs["maker_exit"] = maker_exit
    # Hold-until-reversion on a stationary series wins almost always BY
    # CONSTRUCTION: the only losers are the timeouts. A high win rate here is
    # not evidence of edge, it is evidence of the exit rule, and the number that
    # matters is net total against the timeout tail. Flagged rather than
    # buried, because a 98% win rate in a tearsheet reads as a discovery.
    if len(out):
        out.attrs["win_rate_is_structural"] = True
        out.attrs["timeout_share"] = float(out["timeout"].mean())
    return out


def elevated_run_depth(flag) -> np.ndarray:
    """How many consecutive True values end at each position. 0 where False.

    `depth[i]` counts the run of `flag` ending AT `i`, inclusive, so it is a
    function of positions <= i only. That is the whole reason this lives in the
    codebase: the natural alternative -- counting how long the run containing `i`
    eventually lasts -- looks almost identical, reads more naturally, and is
    forward-looking. Using it as an entry condition produces a backtest that
    cannot be traded and that looks better than anything real, which is exactly
    the mistake CONTRACT 44 had to guard against to measure the persistence gate.

    >>> elevated_run_depth([False, True, True, True, False, True]).tolist()
    [0, 1, 2, 3, 0, 1]
    """
    f = np.asarray(flag, dtype=bool)
    out = np.zeros(f.shape[0], dtype=np.int64)
    n = 0
    for i in range(f.shape[0]):
        n = n + 1 if f[i] else 0
        out[i] = n
    return out


def persistence_gate(funding_ann, trigger: float = 0.30, k: int = 3) -> np.ndarray:
    """Entries for the funding carry gated on the elevation PERSISTING.

    True where `funding_ann` has been above `trigger` for at least `k`
    consecutive settlements, ending here. `k = 1` is the plain level rule.

    Pass one symbol's settlements in time order, NOT a multi-symbol frame: runs
    are per symbol and a stacked panel would let one name's elevation continue
    another's. Non-finite values break a run rather than extending it, so a gap
    in the funding history cannot be bridged into a false run.

    CONTRACT 44 measures what this buys. Pooled over twenty perps at a 336h hold
    it raises net P&L per trade from +125.5bps at k=1 to +188.2 at k=6 and return
    per unit of capital held by 50%, at the cost of half the entries -- the gate
    trades capacity for edge. It also declines to trade at all in 2025-26, where
    92% of elevated runs are a single settlement, which is the behaviour wanted
    from a dormant-trigger monitor and falls out of the same rule rather than
    being a separate switch.

    Callers still have to decluster the result by their holding period; this
    returns every eligible settlement, not a non-overlapping schedule.
    """
    if k < 1:
        raise ValueError(f"k is a number of settlements, got {k}")
    a = np.asarray(funding_ann, dtype=float)
    return elevated_run_depth(np.isfinite(a) & (a > trigger)) >= k
