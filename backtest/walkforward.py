"""Walk-forward validation and a PASS/FAIL gate with named failure reasons.

A single pooled backtest can look good by luck or by one fat window, and a
latency-arb study is unusually prone to the second failure: a handful of cascade
minutes can carry an entire month. The bar here is deliberately stricter than a
positive mean:

  1. t-stat on net per-attempt bps clears `t_stat_min`
  2. bootstrap 95% CI for mean per-attempt bps stays entirely above zero
  3. the result is positive in EVERY sequential out-of-sample window
  4. the sample clears `min_trades`
  5. DOLLAR total is positive, not just bps (see metrics.size_asymmetry —
     positive bps with negative dollars is a real outcome here, and a gate that
     only read bps would pass a cash-losing strategy)

Condition 3 is the one that usually fails and the one that matters most. It is
also why windows are cut on CALENDAR time rather than into equal counts of
attempts: equal-count windows would hide a regime where the strategy simply
never fired, which is itself information.

Honest note baked in: passing here means "passes on the data and fidelity we
have". At TRADES fidelity the fill side is a bracket, not a measurement, so a
PASS at `trade_through` is meaningfully stronger than a PASS at `optimistic`,
and the verdict records which one produced it.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd


@dataclass
class Verdict:
    passed: bool
    reasons: list[str] = field(default_factory=list)
    n: int = 0
    mean_bps: float = 0.0
    t_stat: float = 0.0
    ci_low: float = 0.0
    ci_high: float = 0.0
    total_usd: float = 0.0
    window_means: list[float] = field(default_factory=list)
    window_usd: list[float] = field(default_factory=list)
    fidelity: str = ""
    fill_model: str = ""

    def summary(self) -> str:
        tag = "PASS" if self.passed else "FAIL"
        base = (f"[{tag}] n={self.n} mean={self.mean_bps:+.2f}bps "
                f"t={self.t_stat:.2f} CI=[{self.ci_low:+.2f},{self.ci_high:+.2f}] "
                f"${self.total_usd:+,.0f} "
                f"({self.fidelity}/{self.fill_model})")
        return base if self.passed else base + "  reasons: " + "; ".join(self.reasons)


def _bootstrap_ci(x: np.ndarray, n: int, seed: int) -> tuple[float, float]:
    if x.size < 2:
        return (0.0, 0.0)
    rng = np.random.default_rng(seed)
    means = x[rng.integers(0, x.size, size=(n, x.size))].mean(axis=1)
    return (float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5)))


def evaluate(fills: pd.DataFrame, n_windows: int = 4, min_trades: int = 30,
             t_stat_min: float = 2.0, bootstrap: int = 5_000, seed: int = 7,
             fidelity: str = "", fill_model: str = "") -> Verdict:
    v = Verdict(passed=False, fidelity=fidelity, fill_model=fill_model)
    if fills is None or fills.empty:
        v.reasons.append("no attempts")
        return v

    funded = fills.get("funded", pd.Series(True, index=fills.index)).astype(bool)
    f = fills[funded].sort_values("ts_ms")
    x = f["realized_bps"].to_numpy(float)
    v.n = int(x.size)
    v.total_usd = float(f["realized_usd"].sum())
    if x.size < 2:
        v.reasons.append("fewer than 2 funded attempts")
        return v

    v.mean_bps = float(x.mean())
    sd = float(x.std(ddof=1))
    v.t_stat = 0.0 if sd == 0 else float(x.mean() / (sd / np.sqrt(x.size)))
    v.ci_low, v.ci_high = _bootstrap_ci(x, bootstrap, seed)

    # Calendar windows, not equal-count: a quiet regime must be able to fail.
    ts = f["ts_ms"].to_numpy("int64")
    lo, hi = int(ts[0]), int(ts[-1])
    span = max(1, hi - lo)
    for i in range(n_windows):
        a = lo + span * i // n_windows
        b = lo + span * (i + 1) // n_windows
        m = (ts >= a) & (ts < b if i < n_windows - 1 else ts <= b)
        if m.sum() == 0:
            v.window_means.append(float("nan"))
            v.window_usd.append(0.0)
            continue
        v.window_means.append(float(x[m].mean()))
        v.window_usd.append(float(f["realized_usd"].to_numpy(float)[m].sum()))

    if v.n < min_trades:
        v.reasons.append(f"n={v.n} below min_trades={min_trades}")
    if v.t_stat < t_stat_min:
        v.reasons.append(f"t={v.t_stat:.2f} below {t_stat_min}")
    if v.ci_low <= 0:
        v.reasons.append(f"bootstrap CI includes zero (low={v.ci_low:+.2f})")
    if v.total_usd <= 0:
        v.reasons.append(f"dollar total not positive (${v.total_usd:+,.0f})")
    neg = [i for i, m in enumerate(v.window_means) if not (m > 0)]
    if neg:
        v.reasons.append(f"window(s) {neg} not positive "
                         f"({', '.join(f'{v.window_means[i]:+.1f}' for i in neg)})")
    v.passed = not v.reasons
    return v
