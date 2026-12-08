"""Taker fees, withdrawal fees, and rebalance drag.

Read this module before believing any backtest in this repo, because fee tier —
not signal quality — is what decides whether cross-venue BTC arb is a business.

The arithmetic that kills most people:
  Coinbase retail taker is 60bps. Binance retail taker is 10bps. A round trip is
  therefore 70bps of cost. The Coinbase Premium Index spends almost all of its
  life inside +/-20bps. So at retail fee tiers the strategy is not "thin" — it is
  structurally impossible, and no amount of latency fixes it.
  At top tiers (Binance VIP9 ~2.3bps, Coinbase >$400M/mo ~5bps) the round trip is
  ~7-8bps and the same signal is suddenly tradeable. Same data, same latency,
  opposite conclusion. So `FeeTier` is a first-class backtest parameter and every
  result in this repo is reported against the tier that produced it.

Fee schedules below are public retail/VIP spot numbers as of 2026-12. They move;
re-check before sizing anything real.
"""
from __future__ import annotations

from dataclasses import dataclass

# ---------------------------------------------------------------------------
# Taker fees in bps by venue and tier. Tier names are ours, mapped to roughly
# equivalent rungs on each venue's published ladder.
#   retail  — no volume, no token discount. What a new account pays.
#   active  — ~$1-5M/30d. A serious individual.
#   prop    — ~$50-100M/30d. A small prop desk.
#   vip     — top published tier. Market-maker adjacent.
# ---------------------------------------------------------------------------
TAKER_BPS: dict[str, dict[str, float]] = {
    "binance":  {"retail": 10.0, "active": 9.0,  "prop": 6.0,  "vip": 2.3},
    "coinbase": {"retail": 60.0, "active": 18.0, "prop": 10.0, "vip": 5.0},
    "kraken":   {"retail": 26.0, "active": 16.0, "prop": 10.0, "vip": 8.0},
    "bybit":    {"retail": 10.0, "active": 6.0,  "prop": 4.0,  "vip": 2.0},
    "okx":      {"retail":  8.0, "active": 8.0,  "prop": 5.0,  "vip": 2.0},
    "bitstamp": {"retail": 30.0, "active": 16.0, "prop": 10.0, "vip": 3.0},
    "gemini":   {"retail": 35.0, "active": 20.0, "prop": 10.0, "vip": 3.0},
    # DEX: no tier ladder. ~30bps pool fee on WBTC/USDC 0.3% pools (5bps on the
    # 0.05% pool when it has depth) + gas. Gas is handled in data/dex.py because
    # it is a fixed USD cost, not a bps one, and so scales with notional.
    "dex_wbtc": {"retail": 30.0, "active": 30.0, "prop": 30.0, "vip": 30.0},
    # USD-M perpetual futures. Roughly HALF the spot ladder at every rung,
    # which is not a detail: a perp-spot round trip is four fills, and
    # charging the perp leg at spot rates overstates the cost by ~40% and
    # can turn a live basis trade into a dead one on paper.
    "binance_perp": {"retail": 5.0, "active": 4.0, "prop": 3.0, "vip": 1.7},
    "bybit_perp":   {"retail": 5.5, "active": 4.0, "prop": 3.0, "vip": 2.0},
    "okx_perp":     {"retail": 5.0, "active": 4.0, "prop": 3.0, "vip": 2.0},
}

MAKER_BPS: dict[str, dict[str, float]] = {
    "binance":  {"retail": 10.0, "active": 8.0,  "prop": 3.0,  "vip": 0.9},
    "coinbase": {"retail": 40.0, "active": 8.0,  "prop": 4.0,  "vip": 0.0},
    "kraken":   {"retail": 16.0, "active": 10.0, "prop": 4.0,  "vip": 0.0},
    "bybit":    {"retail": 10.0, "active": 4.0,  "prop": 2.0,  "vip": 0.5},
    "okx":      {"retail":  8.0, "active": 6.0,  "prop": 3.0,  "vip": 0.6},
    "bitstamp": {"retail": 30.0, "active": 10.0, "prop": 5.0,  "vip": 0.0},
    "gemini":   {"retail": 25.0, "active": 10.0, "prop": 5.0,  "vip": 0.0},
    "dex_wbtc": {"retail": 30.0, "active": 30.0, "prop": 30.0, "vip": 30.0},
    # Perp maker at the top tier is genuinely zero on Binance USD-M, which is
    # why a maker-side basis trade is a different business from a taker one.
    "binance_perp": {"retail": 2.0, "active": 1.6, "prop": 1.0, "vip": 0.0},
    "bybit_perp":   {"retail": 2.0, "active": 1.5, "prop": 1.0, "vip": 0.0},
    "okx_perp":     {"retail": 2.0, "active": 1.5, "prop": 1.0, "vip": 0.0},
}

DEFAULT_TAKER_BPS = 25.0   # unknown venue: assume bad, not good

# Native-unit withdrawal fees, for the rebalance leg. BTC on-chain only; see
# REBALANCE_RAILS for the faster/cheaper routes a real operator would use.
WITHDRAW_BTC: dict[str, float] = {
    "binance": 0.00002,    # Binance is unusually cheap on BTC withdrawals
    "coinbase": 0.0001,    # network-fee passthrough, varies with mempool
    "kraken": 0.00001,
    "bybit": 0.0001,
    "okx": 0.00005,
    "bitstamp": 0.0001,
    "gemini": 0.0,         # 10 free withdrawals/month, then network fee
}

WITHDRAW_USD_WIRE = 25.0   # outbound domestic wire, same-day-ish
WITHDRAW_USD_ACH = 0.0     # free but 3-5 business days — useless for rebalancing


@dataclass
class RebalanceRail:
    """A route for moving value back to the venue that ran dry.

    `minutes` is the wall-clock you are exposed to price risk on the moved value.
    That exposure usually dominates the explicit fee, which is why the fast rails
    win even when they look more expensive per transfer.
    """
    name: str
    fixed_usd: float
    bps: float
    minutes: float
    note: str


REBALANCE_RAILS: dict[str, RebalanceRail] = {
    "btc_onchain": RebalanceRail(
        "btc_onchain", fixed_usd=12.0, bps=0.0, minutes=25.0,
        note="2-3 confirmations. The textbook route and the slowest."),
    "usdt_tron": RebalanceRail(
        "usdt_tron", fixed_usd=1.5, bps=0.0, minutes=3.0,
        note="Fast and cheap, but needs a USDT-quoted book on both ends, "
             "and carries USDT peg risk exactly when you least want it."),
    "lightning": RebalanceRail(
        "lightning", fixed_usd=0.5, bps=1.0, minutes=0.5,
        note="Near-instant. Channel capacity caps per-transfer size, so it "
             "rebalances small-and-often rather than large-and-rarely."),
    "perp_hedge": RebalanceRail(
        "perp_hedge", fixed_usd=0.0, bps=4.0, minutes=0.05,
        note="Do not move coins at all: hold the delta on a perp and let "
             "inventory drift. Cost is funding + perp taker fee. This is what "
             "desks actually do, and it decouples arb rate from transfer speed."),
}


def taker_bps(venue: str, tier: str = "retail") -> float:
    return TAKER_BPS.get(venue, {}).get(tier, DEFAULT_TAKER_BPS)


def maker_bps(venue: str, tier: str = "retail") -> float:
    return MAKER_BPS.get(venue, {}).get(tier, DEFAULT_TAKER_BPS)


def roundtrip_taker_bps(buy_venue: str, sell_venue: str, tier: str = "retail") -> float:
    """Cost of taking on both legs. The number the gross spread must beat."""
    return taker_bps(buy_venue, tier) + taker_bps(sell_venue, tier)


def breakeven_gross_bps(buy_venue: str, sell_venue: str, tier: str = "retail",
                        rebalance_bps: float = 0.0) -> float:
    """Minimum visible gross spread that leaves anything after costs."""
    return roundtrip_taker_bps(buy_venue, sell_venue, tier) + rebalance_bps


def rebalance_bps(notional_usd: float, cycles_per_rebalance: float = 1.0,
                  rail: str = "perp_hedge", ann_vol: float = 0.80) -> float:
    """Amortized cost of keeping both venues funded, in bps per round trip.

    Three components:
      1. The rail's explicit fee, spread over however many round trips you get
         out of one reload.
      2. The rail's bps charge (funding, pool fee) which does not amortize.
      3. Price risk on the in-flight value: with the transfer exposed for
         `minutes`, a sigma-sized adverse move costs you. Scaled by `ann_vol`
         because this is worst precisely during the vol spikes we are hunting.
    """
    r = REBALANCE_RAILS.get(rail, REBALANCE_RAILS["btc_onchain"])
    cycles = max(1.0, cycles_per_rebalance)
    fixed = 0.0 if notional_usd <= 0 else 1e4 * r.fixed_usd / (notional_usd * cycles)
    # sqrt-of-time scaling of annualized vol down to the transfer window.
    minutes_per_year = 365.0 * 24.0 * 60.0
    transit_sigma_bps = 1e4 * ann_vol * (r.minutes / minutes_per_year) ** 0.5
    return fixed + r.bps + transit_sigma_bps


def dex_gas_bps(notional_usd: float, gas_usd: float = 8.0) -> float:
    """Gas is a fixed USD cost, so it is punitive on small clips and trivial on
    large ones. At $8 of gas a $1k swap pays 80bps and a $500k swap pays 0.16bps.
    This asymmetry is why DEX legs only make sense at size."""
    return 0.0 if notional_usd <= 0 else 1e4 * gas_usd / notional_usd


def net_carry_bps_per_day(funding_ann: float, risk_free_ann: float = 0.04,
                          btc_share: float = 0.529, hedged: bool = True) -> float:
    """What it costs per day to keep a two-venue arb book parked. SIGNED.

    POSITIVE MEANS THE BOOK EARNS. This is the opposite of the intuition that
    made the deployment gate charge funding as a cost, and the sign is the whole
    reason this function exists rather than a literal.

    To take a cross-venue dislocation you must sell instantly on the rich venue
    and buy instantly on the cheap one, so the book holds USD *and* BTC on both.
    The parked BTC is long delta nobody asked for. Hedging it means SHORTING a
    perp, and a short perp RECEIVES funding whenever funding is positive --
    which on BTC over 2020-2026 is 86.2% of bars, averaging +2.98bps/day. So the
    hedge is a credit. What you genuinely give up is the risk-free return on the
    entire parked notional, because all of it is committed.

        carry = funding earned on the BTC share  -  risk-free on the whole book

    `hedged=False` drops the funding term: an unhedged book takes BTC delta
    instead, which is not a carry cost at all but an unmanaged directional
    position, and pricing it as carry would be a category error. The flag exists
    so the comparison can be made, not because running unhedged is a choice this
    function endorses.

    Both rates are annualized decimals (0.04 = 4%). `btc_share` defaults to the
    2020-2026 mean for a 2 x ($250k + 6 BTC) book, but it drifts with spot --
    26% in 2020, 71% in 2025 -- so pass the measured value when it matters.

    NOT priced here, and not zero: margin top-ups when a rally moves against the
    short perp, and venue counterparty risk. CONTRACT 26.
    """
    if not 0.0 <= btc_share <= 1.0:
        raise ValueError(f"btc_share is a fraction of the book, got {btc_share}")
    earned = (funding_ann / 365.0 * 1e4) * btc_share if hedged else 0.0
    forgone = risk_free_ann / 365.0 * 1e4
    return earned - forgone
