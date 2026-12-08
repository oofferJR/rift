"""Shared data structures for rift. Every module speaks in these types.

Unit conventions — these hold everywhere, do NOT re-derive them locally:
  * Timestamps are integer milliseconds since epoch, UTC. Named `ts_ms`.
  * Prices are USD per unit of base (BTC). Quote-currency normalization to USD
    happens in `data/align.py`, never downstream.
  * Sizes are in BASE units (BTC), not notional. Notional = size * price.
  * Every edge/cost/slippage number is in BASIS POINTS of the buy-side price
    (1bp = 0.01%). Signed: positive = money in our pocket.
  * Volatility is annualized decimal (0.80 = 80%/yr) unless the field says `rv_`,
    in which case it is a realized VARIANCE over the stated horizon.

Why bps-of-buy-price and not of mid: in a dislocation the two venues' mids
disagree, so "the mid" is ambiguous exactly when it matters most. The buy leg is
unambiguous and is what the capital is actually committed at.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field, asdict
from enum import Enum


class Venue(str, Enum):
    BINANCE = "binance"
    COINBASE = "coinbase"
    KRAKEN = "kraken"
    BYBIT = "bybit"
    OKX = "okx"
    BITSTAMP = "bitstamp"
    GEMINI = "gemini"
    # DEX aggregator route (WBTC/USDC). Not a BTC book — see data/dex.py for why
    # the MetaMask-style quote is a different animal and priced differently.
    DEX_WBTC = "dex_wbtc"


class Fidelity(str, Enum):
    """How much the backtest's fill prices can actually be trusted.

    Stamped onto every BacktestResult so a headline number can never be quoted
    without the data quality that produced it. This is the single most abused
    axis in cross-venue arb research — a 1-minute-candle backtest will happily
    report edge that does not exist at any achievable latency.
    """
    SYNTHETIC = "synthetic"    # generated stress path; for engine validation only
    CANDLE_1M = "candle_1m"    # mid-price dislocation only; NOT executable
    CANDLE_1S = "candle_1s"    # 1s OHLC; marginal, upper bound on edge
    TRADES = "trades"          # real prints, ms stamps; transactable, no depth
    BOOK_L2 = "book_l2"        # full depth both sides; the only honest fidelity


class VolState(str, Enum):
    CALM = "CALM"            # forecast vol below ~40th pct of trailing year
    ELEVATED = "ELEVATED"    # 40-75th
    STRESS = "STRESS"        # 75-95th
    CRISIS = "CRISIS"        # >95th — where the thesis lives, and where fills die
    UNKNOWN = "UNKNOWN"


class Side(str, Enum):
    BUY = "BUY"
    SELL = "SELL"


@dataclass
class Quote:
    """Top-of-book at one venue at one instant."""
    ts_ms: int
    venue: str
    bid: float
    ask: float
    bid_sz: float = 0.0
    ask_sz: float = 0.0

    @property
    def mid(self) -> float:
        return 0.5 * (self.bid + self.ask)

    @property
    def spread_bps(self) -> float:
        m = self.mid
        return 0.0 if m <= 0 else 1e4 * (self.ask - self.bid) / m


@dataclass
class BookSnapshot:
    """L2 depth. `bids` descending by price, `asks` ascending. (price, size) pairs."""
    ts_ms: int
    venue: str
    bids: list[tuple[float, float]] = field(default_factory=list)
    asks: list[tuple[float, float]] = field(default_factory=list)

    @property
    def best_bid(self) -> float:
        return self.bids[0][0] if self.bids else 0.0

    @property
    def best_ask(self) -> float:
        return self.asks[0][0] if self.asks else 0.0

    @property
    def mid(self) -> float:
        return 0.5 * (self.best_bid + self.best_ask)

    def to_quote(self) -> Quote:
        return Quote(
            ts_ms=self.ts_ms, venue=self.venue,
            bid=self.best_bid, ask=self.best_ask,
            bid_sz=self.bids[0][1] if self.bids else 0.0,
            ask_sz=self.asks[0][1] if self.asks else 0.0,
        )


@dataclass
class Dislocation:
    """A detected cross-venue price gap, costed out.

    `gross_bps` is the raw gap you can see on screen. `net_bps` is what is left
    after round-trip taker fees and amortized rebalance drag. Only `net_bps`
    means anything; `gross_bps` is kept because it is what people screenshot.
    """
    ts_ms: int
    base: str
    cheap_venue: str
    rich_venue: str
    cheap_ask: float          # we BUY here
    rich_bid: float           # we SELL here
    gross_bps: float
    fee_bps: float
    rebalance_bps: float
    net_bps: float
    cheap_ask_sz: float = 0.0
    rich_bid_sz: float = 0.0
    # Regime context at detection time, point-in-time (no lookahead).
    ann_vol_forecast: float = 0.0
    vol_state: str = VolState.UNKNOWN.value
    dislocation_z: float = 0.0   # z-score of gross_bps vs trailing same-pair dist


@dataclass
class LatencyProfile:
    """Every delay between the gap existing and our orders resting on both books.

    Defaults are a realistic retail-colo setup: co-located VPS in the same region
    as the venue, websocket feeds, REST order entry. A serious HFT setup cuts
    `order_ms` to single digits; a laptop on home wifi is 5-10x worse than these.
    """
    feed_ms: float = 25.0        # venue event -> our process sees it
    decide_ms: float = 2.0       # our compute
    order_ms: float = 40.0       # our send -> venue matching engine accepts
    jitter_ms: float = 15.0      # stddev of lognormal jitter added per hop
    cancel_ms: float = 40.0      # for unwinding a one-legged position

    @property
    def total_ms(self) -> float:
        return self.feed_ms + self.decide_ms + self.order_ms


@dataclass
class Leg:
    """One side of an arb round trip, after simulation."""
    venue: str
    side: str
    requested_px: float      # price we saw when we decided
    filled_px: float         # price we actually got
    requested_sz: float
    filled_sz: float
    fee_bps: float
    slip_bps: float          # (filled vs requested), signed against us
    latency_ms: float

    @property
    def fill_ratio(self) -> float:
        return 0.0 if self.requested_sz <= 0 else self.filled_sz / self.requested_sz


@dataclass
class RoundTrip:
    """A complete arb attempt. This is the atom the backtest reports on.

    `realized_bps` is net of everything: both taker fees, both legs' slippage,
    the cost of unwinding any unmatched residual, and amortized rebalance. It is
    the only number that should ever be annualized or compounded.
    """
    ts_ms: int
    base: str
    signal_bps: float            # net_bps we thought we were getting
    buy: Leg
    sell: Leg
    notional_usd: float
    realized_bps: float
    realized_usd: float
    legged: bool = False         # True if one side filled and the other didn't
    unwind_bps: float = 0.0      # cost of flattening the residual
    reason: str = ""             # why rejected/partial, for attribution

    @property
    def decay_bps(self) -> float:
        """How much of the on-screen signal evaporated. The core latency metric."""
        return self.signal_bps - self.realized_bps


@dataclass
class VolForecast:
    asof_ms: int
    horizon_min: float
    rv_forecast: float           # forecast realized VARIANCE over horizon
    ann_vol: float               # same thing, annualized vol decimal
    model: str
    percentile: float = 0.0      # vs trailing distribution, 0..100


@dataclass
class RegimeSnapshot:
    """Point-in-time regime. Must never crash: degrades to UNKNOWN with a note."""
    ts_ms: int
    ann_vol_forecast: float = 0.0
    vol_percentile: float = 0.0
    vol_state: str = VolState.UNKNOWN.value
    realized_vol_trailing: float = 0.0
    model: str = ""
    notes: list[str] = field(default_factory=list)


@dataclass
class InventoryState:
    """Capital parked on both venues. The hard cap on how much arb you can do.

    You cannot move coins in the hot path — a BTC transfer is 10-30 minutes and
    the gap is gone in seconds. So every round trip spends USD on the cheap venue
    and BTC on the rich venue, and you run out. `rebalances` counts how often you
    had to pay the transfer to reload.
    """
    usd: dict[str, float] = field(default_factory=dict)
    base: dict[str, float] = field(default_factory=dict)
    rebalances: int = 0
    rebalance_cost_usd: float = 0.0
    blocked_count: int = 0       # round trips we had to skip for lack of inventory

    def total_usd(self, mark: float) -> float:
        return sum(self.usd.values()) + mark * sum(self.base.values())


def serialize(obj) -> str:
    """JSON for any schema object, enum-safe. Used by the JSONL loggers."""
    def _d(o):
        if isinstance(o, Enum):
            return o.value
        if hasattr(o, "__dataclass_fields__"):
            return asdict(o)
        raise TypeError(type(o))
    return json.dumps(obj, default=_d, separators=(",", ":"))
