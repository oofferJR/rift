"""Cross-venue dislocation detection, costed and episode-aware.

Three outputs, in increasing order of usefulness:

  `scan_pairs`     every grid row x every ordered venue pair, with gross/net bps
                   after staleness and crossed-quote filtering. The raw material.
  `episodes`       contiguous runs where net edge stayed above threshold, with
                   duration, peak and time-integral. Duration is the number that
                   decides whether a latency budget is survivable: a 180bps gap
                   that lives for 40ms is unreachable at 70ms round trip, and no
                   amount of fee-tier improvement changes that.
  `decay_curve`    THE answer to "how much latency edge do I need". For each
                   episode onset, what net edge was still on the screen 10ms,
                   50ms, 250ms, 1s later. Read as a budget: find your actual
                   round-trip latency on the x-axis and the remaining edge is
                   your realistic gross, before fill risk.

A note on direction. We only ever buy the cheap venue's ASK and sell the rich
venue's BID. Both are touchable prices; the mid is not, and differencing mids is
how a strategy that loses 2bps a trade backtests at +6.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from core.fees import rebalance_bps, roundtrip_taker_bps

DECAY_OFFSETS_MS = (0, 10, 25, 50, 100, 250, 500, 1_000, 2_000, 5_000)


def scan_pairs(aligned: pd.DataFrame, fee_tier: str = "retail",
               max_age_ms: int = 500, notional_usd: float = 25_000.0,
               cycles_per_rebalance: float = 20.0, rail: str = "perp_hedge",
               ann_vol_col: str | None = None) -> pd.DataFrame:
    """Every (row, buy_venue, sell_venue) with costs applied.

    `max_age_ms=500` is deliberately strict. Loosen it and the edge rises
    monotonically — because you are progressively admitting staleness as signal.
    Running the same scan at several max_age values is the cheapest sanity check
    in this repo: real edge should be roughly flat in max_age, artifact should
    scale with it.
    """
    venues = list(aligned.attrs.get("venues", []))
    if len(venues) < 2:
        raise ValueError("need >=2 venues to scan")

    ts = aligned["ts_ms"].to_numpy("int64")
    av = (aligned[ann_vol_col].to_numpy(float)
          if ann_vol_col and ann_vol_col in aligned.columns
          else np.full(ts.size, 0.80))

    frames = []
    for b in venues:
        for s in venues:
            if b == s:
                continue
            ask = aligned[f"{b}_ask"].to_numpy(float)
            bid = aligned[f"{s}_bid"].to_numpy(float)
            ok = ((aligned[f"{b}_ask_age"].to_numpy(float) <= max_age_ms)
                  & (aligned[f"{s}_bid_age"].to_numpy(float) <= max_age_ms)
                  & ~aligned[f"{b}_crossed"].to_numpy(bool)
                  & ~aligned[f"{s}_crossed"].to_numpy(bool)
                  & np.isfinite(ask) & np.isfinite(bid) & (ask > 0))
            if not ok.any():
                continue
            gross = np.where(ok, 1e4 * (bid - ask) / np.where(ask > 0, ask, np.nan), np.nan)
            fee = roundtrip_taker_bps(b, s, fee_tier)
            reb = np.array([rebalance_bps(notional_usd, cycles_per_rebalance, rail, float(x))
                            for x in np.where(ok, av, 0.8)])
            frames.append(pd.DataFrame({
                "ts_ms": ts[ok], "buy_venue": b, "sell_venue": s,
                "buy_ask": ask[ok], "sell_bid": bid[ok],
                "gross_bps": gross[ok], "fee_bps": fee, "rebalance_bps": reb[ok],
                "net_bps": gross[ok] - fee - reb[ok],
                "ann_vol": av[ok],
            }))

    if not frames:
        return pd.DataFrame(columns=["ts_ms", "buy_venue", "sell_venue", "gross_bps",
                                     "fee_bps", "rebalance_bps", "net_bps", "ann_vol"])
    out = pd.concat(frames, ignore_index=True).sort_values("ts_ms").reset_index(drop=True)
    out.attrs["fidelity"] = aligned.attrs.get("fidelity")
    out.attrs["max_age_ms"] = max_age_ms
    out.attrs["fee_tier"] = fee_tier
    return out


def add_zscore(scan: pd.DataFrame, lookback: int = 2_000) -> pd.DataFrame:
    """Per-pair rolling z-score of gross_bps.

    Point-in-time: the window is strictly trailing and shifted by one so the
    current observation never contributes to its own baseline. A pair with a
    persistent structural premium (Coinbase vs an offshore USDT venue has one)
    will show near-zero z even at a large absolute gap, which is correct — the
    tradeable event is the deviation from that pair's own normal, not the level.
    """
    out = []
    for (b, s), g in scan.groupby(["buy_venue", "sell_venue"], sort=False):
        g = g.sort_values("ts_ms").copy()
        base = g["gross_bps"].shift(1).rolling(lookback, min_periods=50)
        mu, sd = base.mean(), base.std(ddof=1)
        g["dislocation_z"] = ((g["gross_bps"] - mu) / sd.replace(0.0, np.nan)).fillna(0.0)
        out.append(g)
    res = pd.concat(out, ignore_index=True).sort_values("ts_ms").reset_index(drop=True)
    res.attrs.update(scan.attrs)
    return res


def episodes(scan: pd.DataFrame, min_net_bps: float = 2.0,
             max_gap_ms: int = 500) -> pd.DataFrame:
    """Contiguous runs where net edge stayed above `min_net_bps`, per pair.

    `max_gap_ms` bridges single missing grid rows so one stale tick does not
    shatter a real 3-second episode into six fragments and make the duration
    distribution look far worse than it is.
    """
    rows = []
    for (b, s), g in scan.groupby(["buy_venue", "sell_venue"], sort=False):
        g = g.sort_values("ts_ms")
        hot = g[g["net_bps"] >= min_net_bps]
        if hot.empty:
            continue
        ts = hot["ts_ms"].to_numpy("int64")
        net = hot["net_bps"].to_numpy(float)
        brk = np.flatnonzero(np.diff(ts) > max_gap_ms) + 1
        for seg_ts, seg_net in zip(np.split(ts, brk), np.split(net, brk)):
            if seg_ts.size == 0:
                continue
            dur = int(seg_ts[-1] - seg_ts[0])
            kpk = int(np.argmax(seg_net))
            rows.append({
                "buy_venue": b, "sell_venue": s,
                "start_ms": int(seg_ts[0]), "end_ms": int(seg_ts[-1]),
                # Anchor for decay work. Onset is a threshold CROSSING, so the
                # process is typically still rising there; the peak is the only
                # unbiased anchor for measuring decay.
                "peak_ms": int(seg_ts[kpk]),
                "time_to_peak_ms": int(seg_ts[kpk] - seg_ts[0]),
                "duration_ms": dur, "n_rows": int(seg_ts.size),
                "peak_net_bps": float(seg_net.max()),
                "mean_net_bps": float(seg_net.mean()),
                "onset_net_bps": float(seg_net[0]),
                # bps*seconds — the size of the prize if you could hold it all
                "bps_seconds": float(seg_net.mean() * dur / 1000.0),
            })
    if not rows:
        return pd.DataFrame(columns=["buy_venue", "sell_venue", "start_ms", "end_ms",
                                     "peak_ms", "time_to_peak_ms", "duration_ms",
                                     "peak_net_bps", "mean_net_bps"])
    out = pd.DataFrame(rows).sort_values("start_ms").reset_index(drop=True)
    out.attrs.update(scan.attrs)
    return out


def decay_curve(scan: pd.DataFrame, eps: pd.DataFrame,
                offsets_ms: tuple[int, ...] = DECAY_OFFSETS_MS,
                anchor: str = "peak", min_peak_bps: float | None = None,
                max_peak_bps: float | None = None) -> pd.DataFrame:
    """Surviving net edge at fixed delays after each episode's anchor.

    This is the latency budget. For each episode, look up the same pair's
    net_bps at anchor+offset (last observation at or before that instant, as a
    real system would see it) and summarize across episodes.

    `anchor` — "peak" (default) or "onset". Use "peak" for anything decay-
    related. Episode onset is defined by crossing a threshold, so conditioning
    on it selects moments when the gap is still WIDENING; measured from onset
    the mean edge rises for the first few hundred ms and any exponential fit is
    meaningless. The peak is the unbiased anchor. "onset" is still offered
    because it is what a live system actually reacts to, so it answers a
    different and also useful question: what do I get if I fire on first sight.

    `min_peak_bps` / `max_peak_bps` — stratify by episode size. This matters more
    than it looks: a venue's dislocations are a MIXTURE of small mean-reverting
    microstructure wiggle and rare large cascades, and those two have different
    half-lives. Pooling them produces a curve that describes neither. Strategy
    capacity lives in the large stratum, so filter to it before drawing
    conclusions about the thesis.

    `pct_still_positive` matters as much as the mean: a mean of +4bps built from
    20% of episodes at +40bps and 80% at -5bps is a different business from a
    steady +4, and only the former needs the fast infrastructure.
    """
    if eps.empty or scan.empty:
        return pd.DataFrame(columns=["offset_ms", "mean_net_bps", "median_net_bps",
                                     "pct_still_positive", "n"])
    e_sel = eps
    if min_peak_bps is not None:
        e_sel = e_sel[e_sel["peak_net_bps"] >= min_peak_bps]
    if max_peak_bps is not None:
        e_sel = e_sel[e_sel["peak_net_bps"] < max_peak_bps]
    if e_sel.empty:
        return pd.DataFrame(columns=["offset_ms", "mean_net_bps", "median_net_bps",
                                     "pct_still_positive", "n"])

    acol = "peak_ms" if anchor == "peak" and "peak_ms" in e_sel.columns else "start_ms"
    by_pair = {k: g.sort_values("ts_ms") for k, g in
               scan.groupby(["buy_venue", "sell_venue"], sort=False)}

    rows = []
    for off in offsets_ms:
        vals = []
        for e in e_sel.itertuples(index=False):
            g = by_pair.get((e.buy_venue, e.sell_venue))
            if g is None:
                continue
            tgt = int(getattr(e, acol)) + off
            arr = g["ts_ms"].to_numpy("int64")
            i = int(np.searchsorted(arr, tgt, side="right")) - 1
            if i < 0:
                continue
            # Do not reach across a data hole: if the nearest observation is far
            # older than the offset we are probing, we simply do not know.
            if tgt - int(arr[i]) > max(200, off):
                continue
            vals.append((float(g["net_bps"].to_numpy(float)[i]),
                         float(g["gross_bps"].to_numpy(float)[i])))
        if not vals:
            continue
        a = np.asarray([v[0] for v in vals])
        gr = np.asarray([v[1] for v in vals])
        rows.append({"offset_ms": off,
                     "mean_net_bps": float(a.mean()),
                     "median_net_bps": float(np.median(a)),
                     "p25_net_bps": float(np.percentile(a, 25)),
                     "p75_net_bps": float(np.percentile(a, 75)),
                     "pct_still_positive": float(100.0 * np.mean(a > 0)),
                     # Gross is the physical dislocation process. Decay dynamics
                     # must be fitted here, never on net — see half_life_ms.
                     "mean_gross_bps": float(gr.mean()),
                     "median_gross_bps": float(np.median(gr)),
                     "n": int(a.size)})
    out = pd.DataFrame(rows)
    out.attrs.update(scan.attrs)
    out.attrs["anchor"] = anchor
    out.attrs["min_peak_bps"] = min_peak_bps
    return out


def half_life_ms(dc: pd.DataFrame, stat: str = "median_gross_bps") -> dict[str, float]:
    """Exponential half-life of the decay curve, fitted on the DECAYING segment.

    FIT ON GROSS, NOT NET. This is not a preference, it is the difference
    between a right and a wrong answer. Net edge is gross minus a roughly
    constant cost floor C (round-trip taker + rebalance, ~14bps at vip tier,
    ~76bps at retail). The dislocation that physically decays is the gross
    spread; net is that exponential shifted down by C. Fitting log(A*exp(-kt) - C)
    with a straight line reads as much faster decay than the truth, because
    subtracting a constant sends the curve to zero in finite time instead of
    letting it asymptote — and the distortion is worst at short half-lives,
    exactly where a latency decision is most sensitive. Measured against planted
    synthetic half-lives, fitting net understated them by 12-25%; fitting gross
    recovers them.

    Returns {"half_life_ms", "r2", "n_points"} rather than a bare float, because
    a half-life from a badly-fitting exponential is worse than no number at all
    and the caller has to be able to see that. Check r2 before quoting it.

    Two deliberate choices:
      * Fit from the curve's maximum onwards. Even anchored at the peak, the
        first offsets can be flat; including a non-decaying head biases the
        half-life down hard (it reads a flat-then-cliff shape as fast decay).
      * Default to the MEDIAN, not the mean. Episode magnitude is heavy-tailed,
        so the mean curve is a few cascades wearing a trenchcoat and its shape
        is the shape of those cascades, not of a typical episode.

    Validation hook: on synthetic data, filtered to the cascade stratum, this
    must come back close to the planted `cascade_half_life_s`.
    """
    nan = {"half_life_ms": float("nan"), "r2": float("nan"), "n_points": 0}
    if dc is None or dc.empty or stat not in dc.columns:
        return nan
    d = dc[dc[stat] > 0].sort_values("offset_ms")
    if len(d) < 3:
        return nan
    k = int(np.argmax(d[stat].to_numpy(float)))
    d = d.iloc[k:]
    if len(d) < 3:
        return nan

    x = d["offset_ms"].to_numpy(float)
    y = np.log(d[stat].to_numpy(float))
    slope, intercept = np.polyfit(x, y, 1)
    resid = y - (slope * x + intercept)
    ss_tot = float(((y - y.mean()) ** 2).sum())
    r2 = 0.0 if ss_tot <= 0 else 1.0 - float(resid @ resid) / ss_tot
    hl = float("inf") if slope >= 0 else float(np.log(0.5) / slope)
    return {"half_life_ms": hl, "r2": float(r2), "n_points": int(len(d))}
