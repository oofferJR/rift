"""Config, paths, and the knobs that change conclusions.

`Config` is deliberately flat and dataclass-y so a backtest sweep can just
`replace()` one field. Anything that changes a headline number lives here and
gets stamped onto the result, so no figure travels without its assumptions.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field, asdict, replace
from pathlib import Path

from core.schemas import LatencyProfile

ROOT = Path(__file__).resolve().parent.parent
STORE = ROOT / "store"
LAKE = STORE / "lake"
LOGS = ROOT / "logs"
REPORTS = ROOT / "reports"


def ensure_dirs() -> None:
    for d in (STORE, LAKE, LOGS, REPORTS):
        d.mkdir(parents=True, exist_ok=True)


@dataclass
class Config:
    base: str = "BTC"
    venues: list[str] = field(default_factory=lambda: ["binance", "coinbase", "kraken"])

    # --- the knob that decides everything -----------------------------------
    fee_tier: str = "retail"

    # --- execution assumptions ----------------------------------------------
    latency: LatencyProfile = field(default_factory=LatencyProfile)
    notional_usd: float = 25_000.0        # per round trip
    max_participation: float = 0.25       # of visible top-of-book size
    rebalance_rail: str = "perp_hedge"
    cycles_per_rebalance: float = 20.0

    # --- signal ---------------------------------------------------------------
    min_net_bps: float = 2.0              # don't bother below this after costs
    dislocation_lookback: int = 2_000     # obs for the z-score baseline
    hold_ms: int = 0                      # 0 = immediate two-sided take

    # --- inventory ------------------------------------------------------------
    start_usd_per_venue: float = 250_000.0
    start_btc_per_venue: float = 6.0

    # --- volatility model -----------------------------------------------------
    # har_rs by default, chosen on evidence not taste: on 30 days of real BTC
    # hourly bars it was the ONLY model to significantly beat the EWMA baseline
    # on QLIKE (Diebold-Mariano p=0.014) and the only one whose Mincer-Zarnowitz
    # slope was statistically indistinguishable from 1. The jump term in
    # har_rv_j came out insignificant and negatively signed on the same sample,
    # so HAR-J earned nothing. Re-run `python -m cli vol` on your own window
    # before trusting this default.
    vol_model: str = "har_rs"             # har_rv | har_rv_j | har_rs | garch | gjr | ewma
    rv_sample_min: float = 5.0            # 5-min sampling is the literature default
    vol_horizon_min: float = 60.0
    vol_train_days: int = 180

    # --- walk-forward gate ----------------------------------------------------
    n_windows: int = 4
    min_trades: int = 30
    t_stat_min: float = 2.0
    bootstrap: int = 5_000
    seed: int = 7

    def with_(self, **kw) -> "Config":
        return replace(self, **kw)

    def to_dict(self) -> dict:
        return asdict(self)

    def save(self, path: Path | None = None) -> Path:
        ensure_dirs()
        p = path or (STORE / "config.json")
        p.write_text(json.dumps(self.to_dict(), indent=2))
        return p

    @classmethod
    def load(cls, path: Path | None = None) -> "Config":
        p = path or (STORE / "config.json")
        if not p.exists():
            return cls()
        d = json.loads(p.read_text())
        lat = d.pop("latency", {}) or {}
        cfg = cls(**d)
        cfg.latency = LatencyProfile(**lat)
        return cfg
