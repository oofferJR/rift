"""IOC fill simulation at the moment our orders actually land.

The model, deliberately simple so it cannot flatter us:

  We see a dislocation and send one IOC limit per leg, each priced at the quote
  we saw. At t_land we look up that venue's touch and fill only if the market is
  still at or better than our limit.

      buy leg  at venue b: limit = observed_ask. Fill at ask(t_land) if
                            ask(t_land) <= observed_ask, else nothing.
      sell leg at venue s: limit = observed_bid. Fill at bid(t_land) if
                            bid(t_land) >= observed_bid, else nothing.

Priced-at-what-we-saw (rather than crossing aggressively) is the right default:
sending a market order into a cascade is how you discover the book was 40 levels
of air. The cost of the conservative choice is no-fills, which is exactly the
risk we are trying to measure.

FILL PROBABILITY IS NOT OBSERVABLE AT TRADES FIDELITY, and pretending
otherwise is the single biggest way this engine could lie. A trade tape tells
you the PRICE at which business happened; it does not tell you how much size was
resting at the touch. So "the ask had not moved when my order landed" is
evidence that the price was still available, not that my 0.6 BTC would have been
filled there. Worse, in a quiet 65ms window no new trade arrives at all, the L1
estimate is therefore unchanged, and a naive model fills at exactly the observed
price every time — producing a 100% win rate and realized edge ABOVE the
on-screen signal, which is the signature of a free option rather than a strategy.

Rather than guess, `fill_model` BRACKETS the truth:

  "optimistic"     fill whenever the price permits. Assumes unlimited size at
                   the touch. A genuine UPPER BOUND.
  "trade_through"  fill only where the tape independently shows a trade at or
                   through our limit within `trade_window_ms` of t_land, and cap
                   size at `participation` of that printed volume. Requires
                   positive evidence of executable liquidity, so it is closer to
                   a LOWER BOUND (it misses fills that were available but
                   untraded in the window).

The honest answer lies between the two, and only BOOK_L2 data collapses the
bracket to a measurement. Report both or report neither.

LEGGING is the real danger and it is asymmetric in a way worth stating. If both
legs miss, you lose nothing but the opportunity. If both fill, you capture the
spread. If exactly ONE fills you are now outright long or short BTC in the
middle of a volatility cascade, and you must flatten at the next available
price. That unwind is not a fee, it is a directional loss with the same
distribution as the move that created the dislocation — which is to say, large.
A strategy that captures 8bps 90% of the time and eats a 150bps unwind 3% of the
time is a losing strategy, and only a simulation that models legging separately
can see that. Hence `legged` and `unwind_bps` on every RoundTrip.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from core.fees import taker_bps
from core.schemas import Leg, RoundTrip


def _lookup(arr_ts: np.ndarray, targets: np.ndarray) -> np.ndarray:
    """Index of the last observation at or before each target. -1 if none."""
    return np.searchsorted(arr_ts, targets, side="right") - 1


def _tape_support(frame: pd.DataFrame, t0: np.ndarray, limit: np.ndarray,
                  side: str, window_ms: int) -> np.ndarray:
    """Printed volume at or through `limit` within [t0, t0+window] per candidate.

    Positive evidence that our limit was executable. `side="buy"` looks for
    prints at price <= limit (someone bought no worse than we asked to);
    `side="sell"` for prints at price >= limit.
    """
    if frame is None or "price" not in frame.columns or len(frame) == 0:
        return np.zeros(t0.size)
    ts = frame["ts_ms"].to_numpy("int64")
    px = frame["price"].to_numpy(float)
    qty = frame["qty"].to_numpy(float) if "qty" in frame.columns else np.ones(px.size)
    lo = np.searchsorted(ts, t0, side="left")
    hi = np.searchsorted(ts, t0 + window_ms, side="right")
    out = np.zeros(t0.size)
    for i in range(t0.size):
        a, b = lo[i], hi[i]
        if b <= a:
            continue
        seg_px, seg_q = px[a:b], qty[a:b]
        m = seg_px <= limit[i] if side == "buy" else seg_px >= limit[i]
        if m.any():
            out[i] = float(seg_q[m].sum())
    return out


def simulate_fills(aligned: pd.DataFrame, cands: pd.DataFrame,
                   land_ms: np.ndarray, fee_tier: str = "retail",
                   max_stale_ms: int = 1_000, participation: float = 0.25,
                   notional_usd: float = 25_000.0,
                   unwind_extra_ms: float = 40.0,
                   fill_model: str = "trade_through",
                   venues: dict | None = None,
                   trade_window_ms: int = 250) -> pd.DataFrame:
    """Vectorized fill simulation for a batch of candidate entries.

    `cands` needs ts_ms, buy_venue, sell_venue, buy_ask, sell_bid, net_bps.
    `land_ms` is the absolute arrival time per candidate (ts_ms + latency draw).
    `fill_model` is "optimistic" or "trade_through" — see the module docstring;
    "trade_through" needs `venues` so it can consult each venue's raw tape.

    Returns one row per candidate with both legs' outcomes and realized bps.
    """
    gts = aligned["ts_ms"].to_numpy("int64")
    n = len(cands)
    if n == 0:
        return pd.DataFrame()

    res = {k: np.zeros(n) for k in
           ("buy_fill_px", "sell_fill_px", "buy_sz", "sell_sz",
            "realized_bps", "unwind_bps", "slip_buy_bps", "slip_sell_bps")}
    buy_hit = np.zeros(n, bool)
    sell_hit = np.zeros(n, bool)
    reasons = np.array(["" for _ in range(n)], dtype=object)

    li = _lookup(gts, land_ms.astype("int64"))
    valid_land = li >= 0
    li = np.clip(li, 0, len(aligned) - 1)

    obs_ask = cands["buy_ask"].to_numpy(float)
    obs_bid = cands["sell_bid"].to_numpy(float)
    bv = cands["buy_venue"].to_numpy(object)
    sv = cands["sell_venue"].to_numpy(object)

    # Target size in BASE units from the notional and the observed buy price.
    want_sz = np.where(obs_ask > 0, notional_usd / np.maximum(obs_ask, 1e-9), 0.0)

    for venue in set(bv.tolist()) | set(sv.tolist()):
        ask_l = aligned[f"{venue}_ask"].to_numpy(float)[li]
        bid_l = aligned[f"{venue}_bid"].to_numpy(float)[li]
        aage = aligned[f"{venue}_ask_age"].to_numpy(float)[li]
        bage = aligned[f"{venue}_bid_age"].to_numpy(float)[li]
        volc = (aligned[f"{venue}_vol"].to_numpy(float)[li]
                if f"{venue}_vol" in aligned.columns else np.full(len(li), np.inf))

        is_b = (bv == venue) & valid_land
        if is_b.any():
            ok = is_b & (aage <= max_stale_ms) & np.isfinite(ask_l)
            fill = ok & (ask_l <= obs_ask)
            cap = np.where(np.isfinite(volc), participation * volc, np.inf)
            if fill_model == "trade_through":
                vf = (venues or {}).get(venue)
                sup = _tape_support(getattr(vf, "frame", None), land_ms.astype("int64"),
                                    obs_ask, "buy", trade_window_ms)
                fill = fill & (sup > 0)
                cap = np.minimum(cap, participation * np.where(sup > 0, sup, 0.0))
            sz = np.where(fill, np.minimum(want_sz, cap), 0.0)
            fill = fill & (sz > 0)
            buy_hit |= fill & (sz > 0)
            res["buy_fill_px"] = np.where(fill, ask_l, res["buy_fill_px"])
            res["buy_sz"] = np.where(fill, sz, res["buy_sz"])
            reasons[is_b & ~fill] = "buy leg missed: ask moved up"

        is_s = (sv == venue) & valid_land
        if is_s.any():
            ok = is_s & (bage <= max_stale_ms) & np.isfinite(bid_l)
            fill = ok & (bid_l >= obs_bid)
            cap = np.where(np.isfinite(volc), participation * volc, np.inf)
            if fill_model == "trade_through":
                vf = (venues or {}).get(venue)
                sup = _tape_support(getattr(vf, "frame", None), land_ms.astype("int64"),
                                    obs_bid, "sell", trade_window_ms)
                fill = fill & (sup > 0)
                cap = np.minimum(cap, participation * np.where(sup > 0, sup, 0.0))
            sz = np.where(fill, np.minimum(want_sz, cap), 0.0)
            fill = fill & (sz > 0)
            sell_hit |= fill & (sz > 0)
            res["sell_fill_px"] = np.where(fill, bid_l, res["sell_fill_px"])
            res["sell_sz"] = np.where(fill, sz, res["sell_sz"])
            prev = reasons[is_s & ~fill]
            reasons[is_s & ~fill] = np.where(prev == "", "sell leg missed: bid moved down",
                                             "both legs missed")

    both = buy_hit & sell_hit
    legged = (buy_hit ^ sell_hit)

    fee_b = np.array([taker_bps(v, fee_tier) for v in bv])
    fee_s = np.array([taker_bps(v, fee_tier) for v in sv])

    # Matched size is what actually arbs; the excess on one side is residual.
    matched = np.minimum(res["buy_sz"], res["sell_sz"])
    with np.errstate(divide="ignore", invalid="ignore"):
        gross = np.where(both & (res["buy_fill_px"] > 0),
                         1e4 * (res["sell_fill_px"] - res["buy_fill_px"]) / res["buy_fill_px"], 0.0)
        res["slip_buy_bps"] = np.where(buy_hit & (obs_ask > 0),
                                       1e4 * (res["buy_fill_px"] - obs_ask) / obs_ask, 0.0)
        res["slip_sell_bps"] = np.where(sell_hit & (obs_bid > 0),
                                        1e4 * (obs_bid - res["sell_fill_px"]) / obs_bid, 0.0)
    res["realized_bps"] = np.where(both, gross - fee_b - fee_s, 0.0)

    # --- the unwind: flatten a one-legged position at the next available touch -
    ui = _lookup(gts, (land_ms + unwind_extra_ms).astype("int64"))
    ui = np.clip(ui, 0, len(aligned) - 1)
    unwind = np.zeros(n)
    for venue in set(bv.tolist()) | set(sv.tolist()):
        ask_u = aligned[f"{venue}_ask"].to_numpy(float)[ui]
        bid_u = aligned[f"{venue}_bid"].to_numpy(float)[ui]
        # Long and unhedged: we bought at buy_fill_px, must sell back on the bid.
        m = legged & buy_hit & (bv == venue) & (res["buy_fill_px"] > 0)
        denom = np.where(res["buy_fill_px"] > 0, res["buy_fill_px"], 1.0)
        unwind = np.where(m, 1e4 * (res["buy_fill_px"] - bid_u) / denom
                          + 2 * taker_bps(venue, fee_tier), unwind)
        # Short and unhedged: we sold at sell_fill_px, must buy back on the ask.
        m = legged & sell_hit & (sv == venue) & (res["sell_fill_px"] > 0)
        denom = np.where(res["sell_fill_px"] > 0, res["sell_fill_px"], 1.0)
        unwind = np.where(m, 1e4 * (ask_u - res["sell_fill_px"]) / denom
                          + 2 * taker_bps(venue, fee_tier), unwind)
    res["unwind_bps"] = np.where(legged, unwind, 0.0)
    res["realized_bps"] = res["realized_bps"] - res["unwind_bps"]

    out = pd.DataFrame({
        "ts_ms": cands["ts_ms"].to_numpy("int64"),
        "land_ms": land_ms.astype("int64"),
        "latency_ms": land_ms - cands["ts_ms"].to_numpy("int64"),
        "buy_venue": bv, "sell_venue": sv,
        "signal_bps": cands["net_bps"].to_numpy(float),
        "obs_ask": obs_ask, "obs_bid": obs_bid,
        **res,
        "matched_sz": matched,
        "both_filled": both, "legged": legged,
        "no_fill": ~(buy_hit | sell_hit),
        "reason": reasons,
    })
    # Notional must be the capital ACTUALLY at risk, per outcome:
    #   both filled -> the matched size (the part that genuinely arbed)
    #   legged      -> the one leg that filled, at its own fill price
    #   no fill     -> zero
    # Getting this wrong is quietly fatal. An earlier version fell back to the
    # configured notional whenever matched size was zero, which scaled every
    # legged LOSS to the full clip while scaling each capped WIN to its much
    # smaller fill — producing a negative dollar total alongside a positive mean
    # bps. There is no fallback now: no size means no money.
    one_leg_sz = np.maximum(res["buy_sz"], res["sell_sz"])
    one_leg_px = np.where(res["buy_fill_px"] > 0, res["buy_fill_px"],
                          np.where(res["sell_fill_px"] > 0, res["sell_fill_px"], 0.0))
    out["notional_usd"] = np.where(
        both, matched * np.where(res["buy_fill_px"] > 0, res["buy_fill_px"], obs_ask),
        np.where(legged, one_leg_sz * one_leg_px, 0.0))
    out["realized_usd"] = out["realized_bps"] / 1e4 * out["notional_usd"]
    out["decay_bps"] = out["signal_bps"] - out["realized_bps"]
    return out


def to_roundtrips(fills: pd.DataFrame, fee_tier: str = "retail") -> list[RoundTrip]:
    """Convert the vectorized frame into schema objects for logging/attribution."""
    rts = []
    for r in fills.itertuples(index=False):
        rts.append(RoundTrip(
            ts_ms=int(r.ts_ms), base="BTC", signal_bps=float(r.signal_bps),
            buy=Leg(r.buy_venue, "BUY", float(r.obs_ask), float(r.buy_fill_px),
                    float(r.matched_sz), float(r.buy_sz),
                    taker_bps(r.buy_venue, fee_tier), float(r.slip_buy_bps),
                    float(r.latency_ms)),
            sell=Leg(r.sell_venue, "SELL", float(r.obs_bid), float(r.sell_fill_px),
                     float(r.matched_sz), float(r.sell_sz),
                     taker_bps(r.sell_venue, fee_tier), float(r.slip_sell_bps),
                     float(r.latency_ms)),
            notional_usd=float(r.notional_usd), realized_bps=float(r.realized_bps),
            realized_usd=float(r.realized_usd), legged=bool(r.legged),
            unwind_bps=float(r.unwind_bps), reason=str(r.reason),
        ))
    return rts
