"""Multi-day study: stream one day at a time, keep only the fills.

WHY STREAMING RATHER THAN A BIG CONCATENATION.
Three venues' trade tapes run 15-25M rows on a quiet day and ~100M on a crash
day. Thirty-one days is ~1 billion rows. There is no need to hold any of it:
each day's tapes produce a fills frame of a few thousand rows, which is all the
analysis ever reads. So each day is loaded, aligned, scanned, filled, reduced to
fills, and dropped. Peak memory stays at one day instead of the whole study.

REGIME LABELS COME FROM THE LONG BASELINE, NOT FROM THE DAY.
This is the fix for the degenerate-label problem. The vol path is computed once
over the full six months (`data.history.baseline_vol_path`, 90-day trailing
percentile window) and joined backward onto each day's scan. A day inside a
crash week is then labelled CRISIS *relative to six months*, which is what the
word is supposed to mean, instead of relative to the crash week itself.

INVENTORY RESETS PER DAY, deliberately. The sampled days are non-contiguous, so
carrying a balance from one sampled day to another days or weeks later would be
fiction. Rebalance counts and costs accumulate across the study so the capacity
picture is still visible.
"""
from __future__ import annotations

import gc
from dataclasses import dataclass, field
from datetime import date

import numpy as np
import pandas as pd

from core.config import Config
from core.schemas import Fidelity
from data.align import add_trailing_volume, align_venues, staleness_report
from data.sources import (VenueData, load_binance_trades, load_bybit_trades,
                          load_coinbase_candles, load_okx_trades)
from execution.fills import simulate_fills
from execution.inventory import apply_inventory
from execution.latency import round_trip_ms
from backtest.metrics import attempt_metrics, attribution, equity_curve, max_drawdown_usd
from signal.dislocation import add_zscore, episodes, scan_pairs
from signal.regime import attach_regime
from backtest.engine import select_candidates

VENUE_SPECS = {
    "binance": (load_binance_trades, "BTCUSDT"),
    "bybit": (load_bybit_trades, "BTCUSDT"),
    "okx": (load_okx_trades, "BTC-USDT"),
    "coinbase": (load_coinbase_candles, "BTC-USD"),
}


@dataclass
class StudyResult:
    config: dict
    fills: pd.DataFrame = field(default_factory=pd.DataFrame)
    per_day: pd.DataFrame = field(default_factory=pd.DataFrame)
    episodes: pd.DataFrame = field(default_factory=pd.DataFrame)
    staleness: pd.DataFrame = field(default_factory=pd.DataFrame)
    metrics: dict = field(default_factory=dict)
    fidelity: Fidelity = Fidelity.TRADES
    notes: list[str] = field(default_factory=list)
    skipped: list[str] = field(default_factory=list)

    def by(self, col: str) -> pd.DataFrame:
        """Metrics grouped by a column (quintile, vol_state, day)."""
        if self.fills.empty or col not in self.fills.columns:
            return pd.DataFrame()
        rows = []
        for key, g in self.fills.groupby(col, sort=True):
            m = attempt_metrics(g)
            rows.append({col: key, "n_attempts": m.get("n_attempts", 0),
                         "fill_rate_pct": m.get("fill_rate_pct", 0.0),
                         "legged_pct": m.get("legged_pct", 0.0),
                         "mean_signal_bps": m.get("mean_signal_bps", 0.0),
                         "mean_realized_bps": m.get("mean_realized_bps", 0.0),
                         "median_realized_bps": m.get("median_realized_bps", 0.0),
                         "win_rate_pct": m.get("win_rate_pct", 0.0),
                         "t_stat": m.get("t_stat", 0.0),
                         "total_usd": m.get("total_usd", 0.0)})
        return pd.DataFrame(rows)

    def day_concentration(self) -> dict[str, float]:
        """How much of the P&L comes from the single best day.

        The headline diagnostic for this whole strategy. A one-day study cannot
        distinguish an edge from an event; across 31 days it can, and this is
        the number that tells you which one you have.
        """
        if self.per_day.empty:
            return {}
        p = self.per_day["total_usd"]
        pos = p[p > 0].sum()
        return {
            "best_day_usd": float(p.max()),
            "total_usd": float(p.sum()),
            "best_day_share_of_gross_profit": float(p.max() / pos) if pos > 0 else 0.0,
            "profitable_days": int((p > 0).sum()),
            "losing_days": int((p < 0).sum()),
            "n_days": int(len(p)),
        }


def _load_day(venues: list[str], d: date) -> tuple[dict, list[str]]:
    out, skipped = {}, []
    for v in venues:
        fn, sym = VENUE_SPECS[v]
        try:
            out[v] = fn(sym, d)
        except Exception as e:
            skipped.append(f"{v} {d} ({type(e).__name__})")
    return out, skipped


def run_multiday_study(days: list[date], cfg: Config, vol_path: pd.DataFrame,
                       venues: list[str] | None = None,
                       fill_model: str = "trade_through", grid_ms: int = 100,
                       gate: str = "all", cooldown_ms: int | None = 500,
                       quintile: dict[date, int] | None = None,
                       max_age_ms: int = 500, min_z: float | None = None,
                       progress=None) -> StudyResult:
    venues = venues or ["binance", "bybit", "okx"]
    rng = np.random.default_rng(cfg.seed)
    all_fills, all_eps, all_stale, day_rows = [], [], [], []
    skipped, notes = [], []
    worst_fid = Fidelity.BOOK_L2

    for d in days:
        vd, sk = _load_day(venues, d)
        skipped.extend(sk)
        if len(vd) < 2:
            notes.append(f"{d}: fewer than 2 venues, skipped")
            continue
        try:
            aligned = add_trailing_volume(align_venues(vd, grid_ms=grid_ms), vd,
                                          window_ms=1_000)
            fid = aligned.attrs.get("fidelity", Fidelity.TRADES)
            order = [Fidelity.BOOK_L2, Fidelity.TRADES, Fidelity.CANDLE_1S,
                     Fidelity.CANDLE_1M, Fidelity.SYNTHETIC]
            if order.index(fid) > order.index(worst_fid):
                worst_fid = fid

            sc = scan_pairs(aligned, fee_tier=cfg.fee_tier, max_age_ms=max_age_ms,
                            notional_usd=cfg.notional_usd,
                            cycles_per_rebalance=cfg.cycles_per_rebalance,
                            rail=cfg.rebalance_rail)
            sc = add_zscore(sc, lookback=cfg.dislocation_lookback)
            sc = attach_regime(sc, vol_path)      # long-baseline labels
            sc.attrs["venues"] = aligned.attrs.get("venues", list(vd))
            sc.attrs["fidelity"] = fid

            ep = episodes(sc, min_net_bps=cfg.min_net_bps)
            if not ep.empty:
                ep = ep.assign(day=d)
                all_eps.append(ep)
            st = staleness_report(aligned)
            if not st.empty:
                all_stale.append(st.assign(day=d))

            cands = select_candidates(sc, cfg, gate=gate, cooldown_ms=cooldown_ms,
                                      min_z=min_z)
            if cands.empty:
                day_rows.append({"day": d, "n_attempts": 0, "total_usd": 0.0,
                                 "mean_realized_bps": 0.0,
                                 "quintile": (quintile or {}).get(d, 0)})
                continue

            lat = round_trip_ms(cfg.latency, len(cands), rng)
            land = cands["ts_ms"].to_numpy("int64") + lat.astype("int64")
            f = simulate_fills(aligned, cands, land, fee_tier=cfg.fee_tier,
                               participation=cfg.max_participation,
                               notional_usd=cfg.notional_usd,
                               unwind_extra_ms=cfg.latency.cancel_ms,
                               fill_model=fill_model, venues=vd)
            f, inv = apply_inventory(f, cfg.start_usd_per_venue,
                                     cfg.start_btc_per_venue,
                                     venues=list(sc.attrs["venues"]),
                                     rail=cfg.rebalance_rail)
            f["day"] = d
            f["quintile"] = (quintile or {}).get(d, 0)
            f["vol_state"] = cands["vol_state"].to_numpy() if "vol_state" in cands else "UNKNOWN"
            f["vol_pct"] = cands["vol_pct"].to_numpy() if "vol_pct" in cands else 50.0
            all_fills.append(f)

            m = attempt_metrics(f)
            day_rows.append({"day": d, "n_attempts": m["n_attempts"],
                             "fill_rate_pct": m["fill_rate_pct"],
                             "legged_pct": m["legged_pct"],
                             "mean_realized_bps": m["mean_realized_bps"],
                             "total_usd": m["total_usd"],
                             "rebalances": inv.rebalances,
                             "quintile": (quintile or {}).get(d, 0),
                             "dominant_state": (f["vol_state"].mode().iloc[0]
                                                if len(f) else "UNKNOWN")})
            if progress:
                progress(d, m)
        except Exception as e:
            notes.append(f"{d}: failed ({type(e).__name__}: {e})")
        finally:
            # Drop the day's tapes and let the aligned frame go. This is the only
            # reason a billion-row study fits in memory, so it is not optional.
            vd.clear()
            aligned = sc = cands = f = None
            gc.collect()

    fills = (pd.concat(all_fills, ignore_index=True) if all_fills else pd.DataFrame())
    res = StudyResult(
        config=cfg.to_dict(), fills=fills,
        per_day=pd.DataFrame(day_rows),
        episodes=pd.concat(all_eps, ignore_index=True) if all_eps else pd.DataFrame(),
        staleness=pd.concat(all_stale, ignore_index=True) if all_stale else pd.DataFrame(),
        fidelity=worst_fid, notes=notes, skipped=skipped)

    if not fills.empty:
        m = attempt_metrics(fills)
        eq = equity_curve(fills)
        m["max_drawdown_usd"] = max_drawdown_usd(eq)
        m["fill_model"] = fill_model
        m["n_days"] = int(fills["day"].nunique())
        m.update({f"conc_{k}": v for k, v in res.day_concentration().items()})
        res.metrics = m
        res.attribution_tbl = attribution(fills)
    return res
