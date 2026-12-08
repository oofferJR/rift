"""Two-sided inventory, and why it is the real capacity limit.

You cannot move coins in the hot path. A BTC transfer is minutes; the gap is
seconds. So the strategy is not "buy cheap, send coin, sell dear" — it is "hold
USD and BTC on BOTH venues, and let each arb shift the balance". Every round
trip spends USD on the cheap venue and BTC on the rich venue. Do it enough times
in the same direction and you are out of USD on one side and out of BTC on the
other, and you must stop and reload.

That makes capacity a function of balance-sheet, not of signal count, and it is
the reason a backtest that reports "4,000 opportunities a day" is meaningless
without it. If you can only fund 40 round trips before rebalancing, the other
3,960 are not revenue.

Directional persistence makes this worse than it sounds. Dislocations are not
sign-symmetric over short windows — when Coinbase is at a discount it tends to
STAY at a discount for hours (the premium index runs in multi-week regimes). So
the arb fires in the same direction repeatedly, drains one side monotonically,
and the "it'll balance out" intuition fails exactly when the signal is strongest.
`perp_hedge` is in `core.fees.REBALANCE_RAILS` for this reason: holding the delta
on a perp instead of moving spot decouples arb rate from transfer speed, which
is what desks actually do.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from core.fees import REBALANCE_RAILS
from core.schemas import InventoryState


def apply_inventory(fills: pd.DataFrame, start_usd: float = 250_000.0,
                    start_btc: float = 6.0, venues: list[str] | None = None,
                    rail: str = "perp_hedge",
                    rebalance_threshold: float = 0.20) -> tuple[pd.DataFrame, InventoryState]:
    """Walk fills in time order, blocking any the balance sheet cannot fund.

    `rebalance_threshold` is the fraction of starting inventory at which we
    reload. Reloading costs the rail's fee and, for the slow rails, exposes the
    moved value to price risk for the rail's duration — both charged here rather
    than hidden in a bps fudge upstream.

    `funded` means INVENTORY PERMITTED THIS ATTEMPT. It does not mean the
    attempt completed. The distinction caused a real bug worth naming: when
    `funded` was set False for every non-completed attempt, downstream metrics
    filtering on it silently dropped all legged attempts — which are precisely
    the losses — and reported a 100% win rate with zero drawdown. A legged
    attempt moved capital on one leg and realized an unwind loss, so it is
    funded-and-unprofitable, not unfunded. Only an attempt the balance sheet
    actually refused gets funded=False.

    Returns (fills with `funded`/`blocked_reason` columns, final InventoryState).
    """
    if fills.empty:
        return fills, InventoryState()

    vs = venues or sorted(set(fills["buy_venue"]) | set(fills["sell_venue"]))
    inv = InventoryState(usd={v: start_usd for v in vs},
                         base={v: start_btc for v in vs})
    r = REBALANCE_RAILS.get(rail, REBALANCE_RAILS["btc_onchain"])

    f = fills.sort_values("ts_ms").reset_index(drop=True)
    # Default True: an attempt is "unfunded" only if we explicitly refuse it.
    funded = np.ones(len(f), bool)
    reason = np.array(["" for _ in range(len(f))], dtype=object)

    for i, row in enumerate(f.itertuples(index=False)):
        if not row.both_filled or row.matched_sz <= 0:
            # Legged / no-fill. One-sided or no capital moved and the P&L is
            # already carried in realized_bps via the unwind, so there is no
            # two-sided inventory to check — but the attempt still happened and
            # must stay funded=True so its loss reaches the metrics.
            continue
        b, s = row.buy_venue, row.sell_venue
        need_usd = float(row.matched_sz) * float(row.buy_fill_px)
        need_btc = float(row.matched_sz)

        if inv.usd.get(b, 0.0) < need_usd:
            if inv.usd.get(b, 0.0) < rebalance_threshold * start_usd:
                inv.rebalances += 1
                cost = r.fixed_usd + r.bps / 1e4 * start_usd
                inv.rebalance_cost_usd += cost
                inv.usd[b] = inv.usd.get(b, 0.0) + start_usd
            else:
                inv.blocked_count += 1
                reason[i] = f"no USD on {b}"
                continue
        if inv.base.get(s, 0.0) < need_btc:
            if inv.base.get(s, 0.0) < rebalance_threshold * start_btc:
                inv.rebalances += 1
                cost = r.fixed_usd + r.bps / 1e4 * start_btc * float(row.buy_fill_px)
                inv.rebalance_cost_usd += cost
                inv.base[s] = inv.base.get(s, 0.0) + start_btc
            else:
                inv.blocked_count += 1
                reason[i] = f"no BTC on {s}"
                continue

        inv.usd[b] -= need_usd
        inv.base[b] = inv.base.get(b, 0.0) + need_btc
        inv.base[s] -= need_btc
        inv.usd[s] = inv.usd.get(s, 0.0) + need_btc * float(row.sell_fill_px)
        funded[i] = True

    out = f.copy()
    out["funded"] = funded
    out["blocked_reason"] = reason
    return out, inv
