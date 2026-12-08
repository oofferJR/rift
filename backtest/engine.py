"""The replay engine: data -> regime -> signal -> fills -> inventory -> verdict.

Ordering here is load-bearing. Every stage is strictly causal, and the two places
lookahead normally sneaks into cross-venue research are both closed:
  * the vol forecast gating entry is walk-forward and joined backward-only
    (`signal.regime`), so the gate never knows the crisis was coming;
  * fills are resolved at t_land from the aligned tape, so latency decay is
    measured from data rather than assumed (`execution.fills`).

The headline output is NOT a P&L number. It is the latency sweep: realized bps
as a function of round-trip latency, at a given fee tier. That reframes the
question from "does this work?" (unanswerable in the abstract) to "what would I
have to buy for this to work?" — which has a price tag and can be decided.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from core.config import Config
from core.schemas import Fidelity, InventoryState, LatencyProfile
from data.align import add_trailing_volume, align_venues, staleness_report
from data.sources import VenueData
from execution.fills import simulate_fills
from execution.inventory import apply_inventory
from execution.latency import round_trip_ms
from backtest.metrics import (attempt_metrics, attribution, equity_curve,
                              max_drawdown_usd)
from signal.dislocation import (add_zscore, decay_curve, episodes, half_life_ms,
                                scan_pairs)
from signal.regime import attach_regime, vol_path

GATE_STATES = {"calm": {"CALM"}, "elevated": {"ELEVATED"}, "stress": {"STRESS"},
               "crisis": {"CRISIS"}, "stress+": {"STRESS", "CRISIS"},
               "elevated+": {"ELEVATED", "STRESS", "CRISIS"}, "all": None}


@dataclass
class BacktestResult:
    config: dict
    fidelity: Fidelity
    metrics: dict = field(default_factory=dict)
    attribution: pd.DataFrame = field(default_factory=pd.DataFrame)
    fills: pd.DataFrame = field(default_factory=pd.DataFrame)
    episodes: pd.DataFrame = field(default_factory=pd.DataFrame)
    decay: pd.DataFrame = field(default_factory=pd.DataFrame)
    staleness: pd.DataFrame = field(default_factory=pd.DataFrame)
    inventory: InventoryState = field(default_factory=InventoryState)
    notes: list[str] = field(default_factory=list)

    @property
    def headline(self) -> str:
        m = self.metrics
        return (f"{m.get('n_filled', 0)}/{m.get('n_attempts', 0)} filled, "
                f"mean {m.get('mean_realized_bps', 0.0):+.2f}bps, "
                f"${m.get('total_usd', 0.0):,.0f} "
                f"[{self.fidelity.value}]")


def select_candidates(scan: pd.DataFrame, cfg: Config, gate: str = "all",
                      cooldown_ms: int | None = None,
                      min_z: float | None = None) -> pd.DataFrame:
    """Thin the scan down to attempts a real system could actually have made.

    Three filters that matter more than the threshold itself:

    MIN_Z — require the gap to be a DEVIATION from the pair's own normal, not
    just a large level. This matters more than it looks. Bybit's tape runs
    4.85bps below Binance's at the median (measured, 2026-12-03, 1,440 matched
    minutes, sd 3.78bps), so a `net_bps >= 2` filter alone fires permanently on
    that pair and calls a structural basis an arbitrage. It is not one: the gap
    never closes, and a backtest of it measures the funding you would have paid
    to hold a perp leg rather than a dislocation you captured.
    `signal.dislocation.add_zscore` exists precisely to separate the two and its
    docstring says so; this is the filter that uses it. None keeps the old
    behaviour, which is correct only for pairs with no structural premium.

    GATE — restrict to vol regimes. `stress+` tests the thesis directly.

    COOLDOWN — a 3-second episode produces 60 rows on a 50ms grid, and counting
    each as a trade inflates trade count ~60x and makes any t-stat meaningless
    through pure pseudo-replication. You can only have so much capital in flight,
    so after firing we stand down for one full round trip plus a margin. Default
    is 2x total latency, which is the earliest you could honestly know the first
    attempt's outcome.
    """
    if scan.empty:
        return scan
    hot = scan[scan["net_bps"] >= cfg.min_net_bps]
    if min_z is not None:
        if "dislocation_z" not in hot.columns:
            raise ValueError("min_z needs `dislocation_z`; run signal.dislocation."
                             "add_zscore on the scan first")
        hot = hot[hot["dislocation_z"] >= min_z]
    states = GATE_STATES.get(gate, None)
    if states is not None and "vol_state" in hot.columns:
        hot = hot[hot["vol_state"].isin(states)]
    if hot.empty:
        return hot

    cd = int(cooldown_ms if cooldown_ms is not None else 2 * cfg.latency.total_ms)
    hot = hot.sort_values(["ts_ms", "net_bps"], ascending=[True, False])
    ts = hot["ts_ms"].to_numpy("int64")
    keep = np.zeros(ts.size, bool)
    last = -(10 ** 15)
    for i, t in enumerate(ts):
        if t - last >= cd:
            keep[i] = True
            last = t
    out = hot[keep].reset_index(drop=True)
    out.attrs.update(scan.attrs)
    return out


def run_backtest(venues: dict[str, VenueData], cfg: Config | None = None,
                 gate: str = "all", grid_ms: int = 50,
                 compute_vol: bool = True, seed: int | None = None,
                 fill_model: str = "trade_through",
                 cooldown_ms: int | None = None) -> BacktestResult:
    cfg = cfg or Config()
    rng = np.random.default_rng(cfg.seed if seed is None else seed)
    notes: list[str] = []

    aligned = align_venues(venues, grid_ms=grid_ms)
    aligned = add_trailing_volume(aligned, venues, window_ms=1_000)
    fid = aligned.attrs.get("fidelity", Fidelity.SYNTHETIC)
    if fid in (Fidelity.CANDLE_1M, Fidelity.CANDLE_1S):
        notes.append(
            f"fidelity={fid.value}: candle data cannot establish that a gap was "
            "simultaneously executable. Treat realized bps as an UPPER BOUND.")

    vp = pd.DataFrame()
    if compute_vol:
        ref = max(venues.values(), key=lambda v: len(v.frame))
        f = ref.frame
        px = pd.DataFrame({"ts_ms": f["ts_ms"],
                           "price": f["price"] if "price" in f.columns else f["close"]})
        span_h = (px["ts_ms"].iloc[-1] - px["ts_ms"].iloc[0]) / 3.6e6
        try:
            # Need enough bars to walk-forward; fall back to finer bars on short
            # samples rather than silently producing an empty regime.
            # Pick the coarsest bar the sample can actually support: a
            # walk-forward fit needs min_train bars BEFORE it predicts anything.
            if span_h > 400:
                bar, lags, mt = "1h", (1, 8, 24), 200
            elif span_h > 60:
                bar, lags, mt = "15min", (1, 8, 24), 120
            else:
                bar, lags, mt = "5min", (1, 12, 36), 100
            vp = vol_path(px, bar=bar, interval_min=cfg.rv_sample_min,
                          model=cfg.vol_model, lags=lags, min_train=mt,
                          refit_every=24, pct_lookback=720)
            if vp.empty:
                notes.append("vol path empty: sample too short for walk-forward "
                             "forecasting; regime gate inactive")
        except Exception as e:
            notes.append(f"vol path failed ({e}); regime gate inactive")

    scan = scan_pairs(aligned, fee_tier=cfg.fee_tier, max_age_ms=500,
                      notional_usd=cfg.notional_usd,
                      cycles_per_rebalance=cfg.cycles_per_rebalance,
                      rail=cfg.rebalance_rail)
    scan = add_zscore(scan, lookback=cfg.dislocation_lookback)
    scan = attach_regime(scan, vp)
    scan.attrs["fidelity"] = fid
    scan.attrs["venues"] = aligned.attrs.get("venues", list(venues))

    eps = episodes(scan, min_net_bps=cfg.min_net_bps)
    dc = decay_curve(scan, eps, anchor="peak")
    hl = half_life_ms(dc)

    cands = select_candidates(scan, cfg, gate=gate, cooldown_ms=cooldown_ms)
    if cands.empty:
        notes.append(f"no candidates above {cfg.min_net_bps}bps net at "
                     f"tier={cfg.fee_tier}, gate={gate}")
        return BacktestResult(cfg.to_dict(), fid, {"n_attempts": 0},
                             pd.DataFrame(), pd.DataFrame(), eps, dc,
                             staleness_report(aligned), InventoryState(), notes)

    lat = round_trip_ms(cfg.latency, len(cands), rng)
    land = cands["ts_ms"].to_numpy("int64") + lat.astype("int64")
    fills = simulate_fills(aligned, cands, land, fee_tier=cfg.fee_tier,
                           participation=cfg.max_participation,
                           notional_usd=cfg.notional_usd,
                           unwind_extra_ms=cfg.latency.cancel_ms,
                           fill_model=fill_model, venues=venues)
    fills, inv = apply_inventory(fills, cfg.start_usd_per_venue,
                                 cfg.start_btc_per_venue,
                                 venues=list(aligned.attrs.get("venues", [])),
                                 rail=cfg.rebalance_rail)

    m = attempt_metrics(fills)
    eq = equity_curve(fills)
    m["max_drawdown_usd"] = max_drawdown_usd(eq)
    m["rebalances"] = inv.rebalances
    m["rebalance_cost_usd"] = inv.rebalance_cost_usd
    m["inventory_blocked"] = inv.blocked_count
    m["gross_half_life_ms"] = hl["half_life_ms"]
    m["gross_half_life_r2"] = hl["r2"]
    m["latency_ms_mean"] = float(lat.mean())
    m["n_episodes"] = int(len(eps))
    m["fill_model"] = fill_model
    m["median_episode_ms"] = float(eps["duration_ms"].median()) if len(eps) else 0.0

    return BacktestResult(cfg.to_dict(), fid, m, attribution(fills), fills,
                          eps, dc, staleness_report(aligned), inv, notes)


def latency_sweep(venues: dict[str, VenueData], cfg: Config | None = None,
                  profiles: list[LatencyProfile] | None = None,
                  gate: str = "all", grid_ms: int = 50,
                  fill_model: str = "trade_through",
                  fixed_cooldown_ms: int | None = 500) -> pd.DataFrame:
    """Realized edge as a function of round-trip latency. The main deliverable.

    `fixed_cooldown_ms` holds the OPPORTUNITY SET constant across rows, and
    defaults on for a reason. Cooldown normally scales with latency (you cannot
    fire again until you know the last attempt's outcome), which is realistic
    but confounds the sweep: a slow row has both worse fills AND a different,
    much smaller set of attempts, so "edge vs latency" is contaminated by
    "edge vs which episodes you sampled". Pinning the cooldown isolates the
    latency effect. Pass None to get the realistic-but-confounded version, where
    the shrinking opportunity set is itself part of the cost of being slow.
    """
    from execution.latency import latency_grid
    cfg = cfg or Config()
    profiles = profiles or latency_grid()
    rows = []
    for p in profiles:
        c = cfg.with_(latency=p)
        r = run_backtest(venues, c, gate=gate, grid_ms=grid_ms, compute_vol=False,
                         fill_model=fill_model, cooldown_ms=fixed_cooldown_ms)
        m = r.metrics
        rows.append({
            "total_latency_ms": round(p.total_ms, 1),
            "n_attempts": m.get("n_attempts", 0),
            "fill_rate_pct": m.get("fill_rate_pct", 0.0),
            "legged_pct": m.get("legged_pct", 0.0),
            "mean_signal_bps": m.get("mean_signal_bps", 0.0),
            "mean_realized_bps": m.get("mean_realized_bps", 0.0),
            "median_realized_bps": m.get("median_realized_bps", 0.0),
            "t_stat": m.get("t_stat", 0.0),
            "total_usd": m.get("total_usd", 0.0),
        })
    out = pd.DataFrame(rows)
    out.attrs["fee_tier"] = cfg.fee_tier
    return out


def fee_tier_sweep(venues: dict[str, VenueData], cfg: Config | None = None,
                   tiers: tuple[str, ...] = ("retail", "active", "prop", "vip"),
                   gate: str = "all", grid_ms: int = 50) -> pd.DataFrame:
    """Same data, every fee tier. Usually the widest-swinging axis in the whole
    study — far wider than any signal improvement."""
    cfg = cfg or Config()
    rows = []
    for t in tiers:
        r = run_backtest(venues, cfg.with_(fee_tier=t), gate=gate,
                         grid_ms=grid_ms, compute_vol=False)
        m = r.metrics
        rows.append({"fee_tier": t, "n_attempts": m.get("n_attempts", 0),
                     "n_filled": m.get("n_filled", 0),
                     "mean_realized_bps": m.get("mean_realized_bps", 0.0),
                     "t_stat": m.get("t_stat", 0.0),
                     "total_usd": m.get("total_usd", 0.0)})
    return pd.DataFrame(rows)


def regime_sweep(venues: dict[str, VenueData], cfg: Config | None = None,
                 gates: tuple[str, ...] = ("all", "calm", "elevated", "stress", "crisis"),
                 grid_ms: int = 50) -> pd.DataFrame:
    """Tests the thesis directly: is edge actually concentrated in high vol?

    Computes the vol path ONCE and reuses it, so the regime labels are identical
    across rows and the comparison is clean.
    """
    cfg = cfg or Config()
    rows = []
    for g in gates:
        r = run_backtest(venues, cfg, gate=g, grid_ms=grid_ms, compute_vol=True)
        m = r.metrics
        rows.append({"gate": g, "n_attempts": m.get("n_attempts", 0),
                     "n_filled": m.get("n_filled", 0),
                     "fill_rate_pct": m.get("fill_rate_pct", 0.0),
                     "mean_signal_bps": m.get("mean_signal_bps", 0.0),
                     "mean_realized_bps": m.get("mean_realized_bps", 0.0),
                     "legged_pct": m.get("legged_pct", 0.0),
                     "t_stat": m.get("t_stat", 0.0),
                     "total_usd": m.get("total_usd", 0.0)})
    return pd.DataFrame(rows)
