"""Economics of being an Aave V3 liquidator.

The revenue side of this trade is the easiest number in the whole repo: it is a
protocol constant times a stablecoin amount, both read from the chain. That is
why the module is short. Everything that decides whether the edge exists is on
the cost side, and almost none of it is in the event log:

  - the bonus is paid to WHOEVER gets the transaction in first, so the bonus is
    the prize in a blockspace auction rather than income;
  - the collateral arrives as the asset that just crashed, so revenue is only
    realized after an inventory round trip at that moment's liquidity;
  - gas is paid win or lose, and the losing bids are not in the log at all.

So the functions here deliberately take the competitive terms as ARGUMENTS
rather than estimating them from the data. An event log of winners cannot tell
you what the losers paid, and pretending otherwise is how this kind of study
produces a number that is far too good.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

# Stablecoins, for deciding which debt legs are priced with no error.
STABLE = {"USDC", "USDT", "DAI", "GHO", "USDe", "EURC", "sUSDe",
          "PYUSD", "FRAX", "LUSD", "USDS", "RLUSD", "crvUSD"}


@dataclass
class Competition:
    """Who actually captured the bonuses, measured from the winning events."""

    n_events: int
    n_liquidators: int
    hhi: float                      # 0-10000, Herfindahl on revenue share
    top1_share: float
    top3_share: float
    top10_share: float
    revenue_usd: float
    gas_usd: float
    losers: pd.DataFrame = field(repr=False, default_factory=pd.DataFrame)
    table: pd.DataFrame = field(repr=False, default_factory=pd.DataFrame)

    @property
    def verdict(self) -> str:
        if self.hhi > 2500:
            return "concentrated: a few integrated players take most of it"
        if self.hhi > 1500:
            return "moderately concentrated"
        return "dispersed"


def competition(df: pd.DataFrame) -> Competition:
    """Concentration of captured revenue, and who paid more gas than they earned.

    `losers` is the interesting column. A liquidator with many SUCCESSFUL
    liquidations and negative net is direct evidence of bid-away: they won the
    auction and still lost, which is what a competitive priority-fee market
    does to the marginal participant. It cannot be explained by bad luck on
    reverts, because reverted attempts are not in this frame at all.
    """
    d = df[df["revenue_usd"].notna()].copy()
    if d.empty:
        return Competition(0, 0, float("nan"), *([float("nan")] * 5))
    gas = d["gas_usd"] if "gas_usd" in d.columns else pd.Series(0.0, index=d.index)
    d["gas_usd"] = gas.fillna(0.0)
    g = (d.groupby("liquidator")
           .agg(n=("revenue_usd", "size"), revenue=("revenue_usd", "sum"),
                gas=("gas_usd", "sum"))
           .sort_values("revenue", ascending=False))
    g["net"] = g["revenue"] - g["gas"]
    tot = g["revenue"].sum()
    g["share_pct"] = g["revenue"] / tot * 100.0 if tot else np.nan
    return Competition(
        n_events=len(d), n_liquidators=len(g),
        hhi=float((g["share_pct"] ** 2).sum()),
        top1_share=float(g["share_pct"].iloc[0]),
        top3_share=float(g["share_pct"].head(3).sum()),
        top10_share=float(g["share_pct"].head(10).sum()),
        revenue_usd=float(tot), gas_usd=float(g["gas"].sum()),
        losers=g[g["net"] < 0].copy(), table=g)


@dataclass
class Economics:
    """Net P&L for one set of competitive assumptions. Read `assumptions`."""

    n_events: int
    won: int
    gross_usd: float
    gas_usd: float
    priority_usd: float
    inventory_usd: float
    capital_usd: float
    net_usd: float
    assumptions: dict

    @property
    def margin_pct(self) -> float:
        return self.net_usd / self.gross_usd * 100.0 if self.gross_usd else float("nan")

    def table(self) -> pd.DataFrame:
        rows = [("gross bonus captured", self.gross_usd),
                ("base gas", -self.gas_usd),
                ("priority fee bid away", -self.priority_usd),
                ("inventory slippage on exit", -self.inventory_usd),
                ("flash-loan / funding cost", -self.capital_usd),
                ("NET", self.net_usd)]
        return pd.DataFrame(rows, columns=["line", "usd"])


def economics(df: pd.DataFrame, *, win_share: float = 1.0,
              priority_share_of_bonus: float = 0.0,
              exit_slippage_bps: float = 0.0,
              flash_loan_bps: float = 9.0,
              min_event_usd: float = 0.0,
              seed: int = 0) -> Economics:
    """What a liquidator nets under stated competitive assumptions.

    None of these four costs can be read off the event log, so each is a dial:

    win_share                 fraction of events you win. The log shows only
                              winners, so a backtest that assumes 1.0 is
                              assuming you beat every bot on every block.
    priority_share_of_bonus   fraction of the bonus handed to the builder as
                              priority fee. In a competitive auction for a
                              known prize this tends toward 1, and `competition()`
                              shows participants already past it.
    exit_slippage_bps         cost of selling the seized collateral. Charged on
                              the COLLATERAL value, not the bonus, because the
                              whole position has to be unwound. On a cascade day
                              this is the dominant term and the one that is
                              least knowable in advance.
    flash_loan_bps            cost of borrowing the debt asset for one block.
                              Aave V3 charges 5bps; 9 is a realistic all-in.

    `min_event_usd` drops events too small to be worth bidding on, which is how
    a real operator behaves and which raises average quality.
    """
    d = df[df["revenue_usd"].notna()].copy()
    if min_event_usd > 0:
        d = d[d["debt_usd"] >= min_event_usd]
    if d.empty:
        return Economics(0, 0, *([0.0] * 6), assumptions={})

    rng = np.random.default_rng(seed)
    if win_share >= 1.0:
        won = np.ones(len(d), dtype=bool)
    else:
        # Random, not top-k. Picking the biggest events as "the ones you win"
        # would smuggle in foresight: size is not known before the bid resolves.
        won = rng.random(len(d)) < win_share
    w = d[won]

    gross = float(w["revenue_usd"].sum())
    gas = float(w["gas_usd"].fillna(0.0).sum()) if "gas_usd" in w.columns else 0.0
    priority = gross * priority_share_of_bonus
    coll = (w["collateral_usd"] if "collateral_usd" in w.columns
            else w["debt_usd"] * (1.0 + w.get("bonus_rate", 0.05)))
    inventory = float(coll.sum()) * exit_slippage_bps / 10_000.0
    capital = float(w["debt_usd"].sum()) * flash_loan_bps / 10_000.0
    return Economics(
        n_events=len(d), won=int(won.sum()), gross_usd=gross, gas_usd=gas,
        priority_usd=priority, inventory_usd=inventory, capital_usd=capital,
        net_usd=gross - gas - priority - inventory - capital,
        assumptions=dict(win_share=win_share,
                         priority_share_of_bonus=priority_share_of_bonus,
                         exit_slippage_bps=exit_slippage_bps,
                         flash_loan_bps=flash_loan_bps,
                         min_event_usd=min_event_usd))


def gas_breakeven(df: pd.DataFrame, gwei: float | None = None,
                  gas_units: float = 450_000.0,
                  eth_usd: float | None = None) -> pd.DataFrame:
    """Smallest debt position worth liquidating, per asset, at a given gas price.

    This is the floor that keeps small positions unliquidated: below it the
    bonus does not pay for the transaction, so the protocol carries the bad
    debt rather than anyone clearing it. Rising gas raises the floor.
    """
    d = df[df["revenue_usd"].notna()].copy()
    if d.empty:
        return pd.DataFrame()
    if eth_usd is None:
        eth_usd = float(d["eth_px"].median()) if "eth_px" in d.columns else 3000.0
    if gwei is None:
        gwei = (float(d["gas_gwei"].median())
                if "gas_gwei" in d.columns else 20.0)
    tx_cost = gas_units * gwei * 1e-9 * eth_usd
    rows = []
    for sym, g in d.groupby("collateral_sym"):
        rate = float(g["liquidator_rate"].median())
        if not np.isfinite(rate) or rate <= 0:
            continue
        rows.append({"collateral_sym": sym, "n": len(g),
                     "liquidator_rate_pct": rate * 100.0,
                     "breakeven_debt_usd": tx_cost / rate,
                     "share_below_breakeven":
                         float((g["debt_usd"] < tx_cost / rate).mean())})
    out = pd.DataFrame(rows).sort_values("n", ascending=False)
    out.attrs["tx_cost_usd"] = tx_cost
    out.attrs["gwei"] = gwei
    out.attrs["eth_usd"] = eth_usd
    return out
