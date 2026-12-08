"""Synthetic multi-venue stress paths with KNOWN ground truth.

Real data tells you what happened; it cannot tell you whether your engine
measured it correctly. This generator exists so the engine can be validated
against a path whose dislocation decay half-life we chose ourselves. If the
backtest cannot recover a half-life we planted, no result it produces on real
data means anything.

Generative structure, in layers:
  1. One efficient log-price shared by all venues: AR(1) log-volatility (so HAR
     has real multi-scale memory to find) plus compound-Poisson jumps.
  2. Per-venue transient deviation from that efficient price: an OU process whose
     mean-reversion half-life is `dev_half_life_s` and whose innovation scale
     rises with current volatility. This is the "dislocation widens in stress"
     stylized fact, planted deliberately.
  3. Cascade events: at Poisson times, one venue gets a large one-sided shock
     that decays with `cascade_half_life_s`. This is the $43k-vs-$41k event the
     thesis is about, and its half-life is the number the latency sweep must
     recover.
  4. A trade tape per venue: Poisson arrivals at a rate that rises with vol,
     with aggressor signs drawn around a half-spread that also widens with vol.

The returned GroundTruth records every planted parameter so tests can assert on
them instead of eyeballing a chart.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from core.schemas import Fidelity
from data.sources import VenueData

SEC_PER_YEAR = 365.0 * 24.0 * 3600.0


@dataclass
class GroundTruth:
    dev_half_life_s: float
    cascade_half_life_s: float
    cascade_times_ms: list[int] = field(default_factory=list)
    cascade_venues: list[str] = field(default_factory=list)
    cascade_peak_bps: list[float] = field(default_factory=list)
    base_vol: float = 0.80
    half_spread_bps: float = 1.0


def generate_stress_path(
    venues: tuple[str, ...] = ("binance", "coinbase", "kraken"),
    seconds: int = 6 * 3600,
    start_ms: int = 1_764_720_000_000,
    px0: float = 42_000.0,
    base_vol: float = 0.80,
    vol_persistence: float = 0.999,
    vol_of_vol: float = 0.05,
    jump_per_hour: float = 0.5,
    jump_bps: float = 150.0,
    dev_half_life_s: float = 2.5,
    dev_scale_bps: float = 4.0,
    cascade_per_hour: float = 3.0,
    cascade_peak_bps: float = 180.0,
    cascade_half_life_s: float = 4.0,
    half_spread_bps: float = 1.0,
    trades_per_sec_base: float = 8.0,
    seed: int = 42,
) -> tuple[dict[str, VenueData], GroundTruth, pd.DataFrame]:
    """Build one trade tape per venue plus the hidden efficient price.

    Returns (venue_data, ground_truth, truth_frame). `truth_frame` carries the
    efficient price and each venue's true deviation in bps at 1s resolution —
    never give this to the backtest, only to the tests.
    """
    rng = np.random.default_rng(seed)
    n = int(seconds)

    # --- layer 1: efficient price with clustering vol and jumps -------------
    log_vol = np.empty(n)
    log_vol[0] = np.log(base_vol)
    lv_mean = np.log(base_vol)
    for t in range(1, n):
        log_vol[t] = (vol_persistence * log_vol[t - 1]
                      + (1 - vol_persistence) * lv_mean
                      + rng.normal(0, vol_of_vol))
    vol = np.exp(log_vol)
    sig_s = vol / np.sqrt(SEC_PER_YEAR)

    r = rng.normal(0, sig_s)
    n_jumps = rng.poisson(jump_per_hour * seconds / 3600.0)
    jump_idx = rng.integers(0, n, n_jumps)
    r[jump_idx] += rng.normal(0, jump_bps / 1e4, n_jumps)
    eff_log = np.log(px0) + np.cumsum(r)

    # --- layer 2+3: per-venue deviation, OU plus cascades -------------------
    phi = 0.5 ** (1.0 / max(dev_half_life_s, 1e-6))        # 1s decay factor
    casc_phi = 0.5 ** (1.0 / max(cascade_half_life_s, 1e-6))
    gt = GroundTruth(dev_half_life_s=dev_half_life_s,
                     cascade_half_life_s=cascade_half_life_s,
                     base_vol=base_vol, half_spread_bps=half_spread_bps)

    vol_mult = vol / base_vol        # dislocations widen with vol, by design
    dev = {}
    for v in venues:
        d = np.zeros(n)
        innov = rng.normal(0, 1, n) * dev_scale_bps * vol_mult
        for t in range(1, n):
            d[t] = phi * d[t - 1] + innov[t] * np.sqrt(1 - phi ** 2)
        dev[v] = d

    n_casc = rng.poisson(cascade_per_hour * seconds / 3600.0)
    for _ in range(n_casc):
        t0 = int(rng.integers(0, max(1, n - 60)))
        v = venues[int(rng.integers(0, len(venues)))]
        peak = float(rng.normal(0, cascade_peak_bps))
        # Amplify cascades that land in already-stressed moments.
        peak *= float(1.0 + 2.0 * max(0.0, vol_mult[t0] - 1.0))
        life = min(n - t0, int(10 * cascade_half_life_s) + 1)
        dev[v][t0:t0 + life] += peak * casc_phi ** np.arange(life)
        gt.cascade_times_ms.append(start_ms + t0 * 1000)
        gt.cascade_venues.append(v)
        gt.cascade_peak_bps.append(peak)

    # --- layer 4: trade tapes ------------------------------------------------
    out: dict[str, VenueData] = {}
    for v in venues:
        vpx_s = np.exp(eff_log) * (1.0 + dev[v] / 1e4)
        rate = trades_per_sec_base * np.maximum(0.2, vol_mult)
        counts = rng.poisson(rate)
        total = int(counts.sum())
        if total == 0:
            continue
        sec_of = np.repeat(np.arange(n), counts)
        frac = rng.random(total)
        ts_ms = (start_ms + sec_of * 1000 + (frac * 1000).astype("int64")).astype("int64")

        # interpolate venue price to the sub-second trade time
        nxt = np.minimum(sec_of + 1, n - 1)
        mid = vpx_s[sec_of] + (vpx_s[nxt] - vpx_s[sec_of]) * frac

        hs = half_spread_bps * np.maximum(0.5, vol_mult[sec_of])   # widens in stress
        aggressor_sell = rng.random(total) < 0.5
        price = mid * (1.0 + np.where(aggressor_sell, -hs, hs) / 1e4)
        qty = np.abs(rng.lognormal(-3.0, 1.2, total))

        order = np.argsort(ts_ms, kind="stable")
        frame = pd.DataFrame({
            "ts_ms": ts_ms[order], "price": price[order],
            "qty": qty[order], "aggressor_sell": aggressor_sell[order],
        }).reset_index(drop=True)
        out[v] = VenueData(v, "BTC", Fidelity.SYNTHETIC, frame,
                           f"{len(frame):,} synthetic trades")

    truth = pd.DataFrame({"ts_ms": start_ms + np.arange(n) * 1000,
                          "eff_px": np.exp(eff_log), "ann_vol": vol,
                          **{f"{v}_dev_bps": dev[v] for v in venues}})
    return out, gt, truth
