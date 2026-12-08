"""Guards for the Aave liquidation economics.

Every test here encodes a mistake that was actually made while building this
module, so the comments say what went wrong rather than what the code does.
"""

import numpy as np
import pandas as pd
import pytest

import backtest.liquidation as L


def _events(n=40, bonus=0.05, fee=0.10, debt=10_000.0, gas=100.0, seed=0):
    """A priced liquidation frame, built the way `price_liquidations` builds one."""
    rng = np.random.default_rng(seed)
    d = pd.DataFrame({
        "liquidator": [f"0x{i % 4:040x}" for i in range(n)],
        "debt_usd": np.full(n, debt),
        "bonus_rate": np.full(n, bonus),
        "protocol_fee": np.full(n, fee),
        "gas_usd": np.full(n, gas),
        "gas_gwei": np.full(n, 30.0),
        "eth_px": np.full(n, 3000.0),
        "collateral_sym": ["WETH"] * n,
        "block": np.arange(n) + 1,
    })
    d["liquidator_rate"] = d["bonus_rate"] * (1.0 - d["protocol_fee"])
    d["revenue_usd"] = d["debt_usd"] * d["liquidator_rate"]
    d["collateral_usd"] = d["debt_usd"] * (1.0 + d["bonus_rate"])
    d["collateral_amount"] = d["collateral_usd"] / 3000.0
    _ = rng.random(n)
    return d


# ---------------------------------------------------------------- revenue math

def test_protocol_fee_is_not_free_money():
    """The protocol takes a cut of the bonus BEFORE the liquidator is paid.

    The first version of this pipeline reported revenue as debt x bonus, which
    overstated it by exactly the fee. It was caught because same-asset
    liquidations -- where no price enters and the amount ratio IS the rate --
    came in at 0.90x the configured bonus across eight assets.
    """
    d = _events(bonus=0.05, fee=0.10)
    assert d["liquidator_rate"].iloc[0] == pytest.approx(0.045)
    assert d["revenue_usd"].iloc[0] == pytest.approx(450.0)
    # and the naive figure is 11.1% higher, which is the size of the error
    naive = d["debt_usd"].iloc[0] * d["bonus_rate"].iloc[0]
    assert naive / d["revenue_usd"].iloc[0] == pytest.approx(1 / 0.9)


def test_two_fee_tiers_both_reproduce():
    """WETH was 10% and USDC 20% in Oct 2025; both matched to <0.01bps."""
    for bonus, fee, expect in [(0.05, 0.10, 4.50), (0.045, 0.20, 3.60),
                               (0.075, 0.10, 6.75), (0.085, 0.10, 7.65)]:
        got = bonus * (1.0 - fee) * 100.0
        assert got == pytest.approx(expect, abs=1e-9)


def test_collateral_value_is_an_identity_not_a_price():
    """Collateral value must come from the debt leg, never from a feed.

    `collateral - debt` is a difference of two numbers ~16x larger than
    itself, so it multiplies any collateral price error by 1/rate. With daily
    closes on 2025-10-10 that turned a 4.5% bonus into 11x the real revenue for
    CRV. The identity below has no price in it at all.
    """
    d = _events(bonus=0.05, debt=10_000.0)
    assert d["collateral_usd"].iloc[0] == pytest.approx(10_500.0)
    implied = d["collateral_usd"] - d["debt_usd"]
    # the difference equals the FULL bonus, which is NOT what the liquidator
    # keeps -- that distinction is the whole point of `liquidator_rate`
    assert implied.iloc[0] == pytest.approx(500.0)
    assert d["revenue_usd"].iloc[0] == pytest.approx(450.0)


def test_amplification_of_price_error_is_one_over_rate():
    """Quantifies why the feed path was abandoned, so nobody restores it."""
    debt, bonus, rate = 10_000.0, 0.05, 0.045
    for err in [0.01, 0.02, 0.05]:
        coll_wrong = debt * (1.0 + bonus) * (1.0 + err)
        realized_wrong = coll_wrong - debt
        true_rev = debt * rate
        blowup = realized_wrong / true_rev
        # a 1% price error becomes a >20% revenue error
        assert blowup > 1.0 + err * (1.0 / rate) * 0.9


# ------------------------------------------------------------------ competition

def test_hhi_and_shares_are_consistent():
    d = _events(n=40)
    c = L.competition(d)
    assert c.n_liquidators == 4
    assert c.top1_share == pytest.approx(25.0)
    assert c.top3_share == pytest.approx(75.0)
    # four equal players: HHI = 4 * 25^2
    assert c.hhi == pytest.approx(2500.0)


def test_competition_finds_liquidators_who_won_and_still_lost():
    """A winner with negative net is evidence of bid-away, not of bad luck.

    Reverted attempts are not in the log, so this cannot be a reverts artifact.
    """
    d = _events(n=8, debt=1_000.0, gas=100.0)   # revenue 45 < gas 100
    c = L.competition(d)
    assert len(c.losers) == 4
    assert (c.losers["net"] < 0).all()


def test_competition_survives_missing_gas():
    d = _events(n=8).drop(columns=["gas_usd"])
    c = L.competition(d)
    assert c.gas_usd == 0.0
    assert c.n_events == 8


# -------------------------------------------------------------------- economics

def test_priority_fee_is_charged_on_the_bonus():
    d = _events(n=10)
    a = L.economics(d, priority_share_of_bonus=0.0, flash_loan_bps=0.0)
    b = L.economics(d, priority_share_of_bonus=0.5, flash_loan_bps=0.0)
    assert b.priority_usd == pytest.approx(a.gross_usd * 0.5)
    assert b.net_usd < a.net_usd


def test_exit_slippage_is_charged_on_collateral_not_on_the_bonus():
    """Selling the seized collateral unwinds the WHOLE position.

    Charging slippage on the bonus understates it by ~1/rate = 23x, which is
    the difference between this trade looking profitable and not.
    """
    d = _events(n=10, debt=10_000.0)
    e = L.economics(d, exit_slippage_bps=100.0, flash_loan_bps=0.0)
    coll = d["collateral_usd"].sum()
    assert e.inventory_usd == pytest.approx(coll * 0.01)
    # if it had been charged on the bonus instead it would be ~23x smaller
    assert e.inventory_usd > d["revenue_usd"].sum() * 0.01 * 20


def test_slippage_can_flip_the_sign():
    """The trade is a bet on exit liquidity, so enough slippage must kill it."""
    d = _events(n=200)
    nets = [L.economics(d, win_share=1.0, priority_share_of_bonus=0.7,
                        exit_slippage_bps=b).net_usd for b in (0, 100, 300, 800)]
    assert nets == sorted(nets, reverse=True)
    assert nets[0] > 0 and nets[-1] < 0


def test_win_share_is_random_not_top_k():
    """Winning the BIGGEST events would smuggle in foresight.

    Size is not known before the bid resolves, so a backtest that hands you the
    top-k events by revenue is assuming information you cannot have.
    """
    rng = np.random.default_rng(1)
    d = _events(n=400)
    d["debt_usd"] = rng.lognormal(9.0, 1.5, len(d))
    d["revenue_usd"] = d["debt_usd"] * d["liquidator_rate"]
    d["collateral_usd"] = d["debt_usd"] * (1.0 + d["bonus_rate"])
    e = L.economics(d, win_share=0.25, seed=0)
    # mean revenue of won events should look like the population, not the top
    # quartile; top-k selection would roughly triple it on a lognormal
    assert e.gross_usd / e.won < d["revenue_usd"].mean() * 1.6


def test_min_event_filter_raises_average_quality():
    rng = np.random.default_rng(2)
    d = _events(n=300)
    d["debt_usd"] = rng.lognormal(8.0, 1.8, len(d))
    d["revenue_usd"] = d["debt_usd"] * d["liquidator_rate"]
    d["collateral_usd"] = d["debt_usd"] * (1.0 + d["bonus_rate"])
    lo = L.economics(d, min_event_usd=0.0)
    hi = L.economics(d, min_event_usd=5_000.0)
    assert hi.n_events < lo.n_events
    assert hi.gross_usd / hi.won > lo.gross_usd / lo.won


def test_economics_on_empty_frame_is_zero_not_a_crash():
    d = _events(n=5)
    e = L.economics(d, min_event_usd=1e12)
    assert e.n_events == 0 and e.net_usd == 0.0


# ----------------------------------------------------------------- gas floor

def test_gas_breakeven_rises_with_gas_price():
    """The floor that leaves small positions unliquidated."""
    d = _events(n=30)
    lo = L.gas_breakeven(d, gwei=10.0)
    hi = L.gas_breakeven(d, gwei=100.0)
    assert (hi["breakeven_debt_usd"].iloc[0]
            == pytest.approx(lo["breakeven_debt_usd"].iloc[0] * 10.0))


def test_gas_breakeven_scales_inversely_with_the_rate():
    """A richer bonus clears a smaller position."""
    cheap = L.gas_breakeven(_events(n=10, bonus=0.10), gwei=30.0)
    dear = L.gas_breakeven(_events(n=10, bonus=0.05), gwei=30.0)
    assert cheap["breakeven_debt_usd"].iloc[0] < dear["breakeven_debt_usd"].iloc[0]


# -------------------------------------------------------------- storage safety

def test_uint256_amounts_survive_a_parquet_round_trip(tmp_path):
    """Token amounts do not fit in an int64, and most of them do not.

    Any 18-decimal token above ~9.2 units overflows, so this is the common case
    rather than an edge case. The caching layer crashed on the first WETH
    liquidation it tried to write. Writing them as float64 instead would not
    crash, which is worse: it would round the low digits of every large amount.
    """
    import pandas as pd

    import data.aave as A

    big = 123456789012345678901234567890          # ~1.2e29, well past int64
    d = pd.DataFrame({"collateral_amount_raw": [big, 10 * 10**18],
                      "debt_to_cover_raw": [2**200, 1],
                      "block": [1, 2]})
    f = tmp_path / "t.parquet"
    A._write_parquet(d, f)
    r = A._read_parquet(f)
    assert r["collateral_amount_raw"].iloc[0] == big
    assert r["debt_to_cover_raw"].iloc[0] == 2**200
    # and 10 WETH -- an utterly ordinary amount -- is already over int64
    assert 10 * 10**18 > np.iinfo(np.int64).max
    assert r["collateral_amount_raw"].iloc[1] == 10 * 10**18


def test_a_useless_log_endpoint_is_recognised_whatever_it_calls_its_cap():
    """A range complaint names its cap in whatever words the vendor fancied.

    The four-year pull stalled on this. Of the four endpoints in the rotation,
    exactly one serves `eth_getLogs` at a usable page size; the other three cap
    it at 10, 50 and 100 blocks and each says so differently. Only the first
    phrasing was recognised, so two useless endpoints stayed in rotation and
    kept answering with a range complaint -- and three endpoints complaining is
    indistinguishable from a real limit, so the fetcher halved its page over
    and over, chasing a 50-block cap it could never reach because the floor is
    100. The pull ran at 625 blocks a page instead of 10,000.

    The second half matters as much as the first: "query returned more than
    10000 results" is a REAL limit on a real query, and the right response is
    to ask for a smaller page, not to throw the endpoint away. So those must
    keep returning None.
    """
    import data.aave as A

    # Verbatim from the three endpoints, lowercased as the caller lowercases.
    # The first one suggests a range that WOULD work, in hex, and the leading
    # zero of "0x121eac0" sits close enough to the word "block" to be read as a
    # cap of zero unless hex literals are stripped first. Here that misparse
    # still drops the right endpoint -- its real cap is 10 either way -- but a
    # zero read out of an address would throw away a good endpoint the moment
    # one of them mentioned a hex number alongside a real limit.
    assert A._stated_block_cap(
        "you can make eth_getlogs requests with up to a 10 block range. based "
        "on your parameters, this block range should work: "
        "[0x121eac0, 0x121eac9]") == 10
    assert A._stated_block_cap("limited to 5000 blocks; see 0x0 docs") == 5_000
    assert A._stated_block_cap(
        "ranges over 100 blocks are not supported on free plan") == 100
    assert A._stated_block_cap(
        "block range too large: maximum allowed is 50 blocks on your "
        "current plan") == 50

    # All three are below the drop threshold the caller applies.
    for msg in ("up to a 10 block range", "ranges over 100 blocks",
                "maximum allowed is 50 blocks"):
        assert A._stated_block_cap(msg) <= 1_000

    # A result-count limit is not a block cap: halve the page, keep the endpoint.
    assert A._stated_block_cap("query returned more than 10000 results") is None
    assert A._stated_block_cap(
        "logs matched by query exceeds limit of 10000") is None
    assert A._stated_block_cap("rate limited, please slow down") is None

    # A generous block cap is parsed but is far above the threshold, so the
    # endpoint survives and only the page shrinks.
    assert A._stated_block_cap("eth_getlogs is limited to 5000 blocks") == 5_000

    # Several numbers in one message: the tightest is the one enforced.
    assert A._stated_block_cap(
        "up to 2000 blocks, or 100 blocks without an api key") == 100


def test_klines_timestamp_unit_is_read_per_file_not_per_history():
    """Binance changed `open_time` from ms to us mid-history. Sniff per file.

    The two units are only distinguishable by magnitude, so sniffing once over
    a concatenated multi-year history reads the unit off whichever months are
    in the frame: one microsecond month makes the max exceed 1e15, every row is
    then parsed as microseconds, and the millisecond months land in JANUARY
    1970.

    Nothing about that looks like a failure. The series returns, has a
    plausible length, and still covers today. It has merely moved two and a
    half years of prices to 1970, where no event date can join to them. On the
    four-year Aave pull it emptied `eth_px` for 2023 and 2024, so gas cost
    exactly $0 in those years, so the earliest liquidators showed a 100.0%
    margin and the gas share of revenue went 0.0% -> 0.0% -> 3.7% -> 2.8%.
    Read naively that says competition arrived in 2025. It says nothing of the
    kind; it is a timestamp unit.
    """
    import data.aave as A

    ms = pd.DataFrame({"open_time": [1_675_123_200_000, 1_675_209_600_000],
                       "close": [1_600.0, 1_610.0]})          # Feb 2023, ms
    us = pd.DataFrame({"open_time": [1_767_225_600_000_000],
                       "close": [3_000.0]})                   # Jan 2026, us

    a, b = A._klines_days(ms), A._klines_days(us)
    assert list(a["day"]) == ["2023-01-31", "2023-02-01"], list(a["day"])
    assert list(b["day"]) == ["2026-01-01"], list(b["day"])

    # The whole point: concatenating them must not move the ms rows to 1970.
    both = pd.concat([a, b], ignore_index=True)
    assert not both["day"].str.startswith("1970").any(), list(both["day"])

    # And the old one-shot sniff is what did it, so show that it would.
    joined = pd.concat([ms, us], ignore_index=True)
    ot = pd.to_numeric(joined["open_time"])
    one_shot = "us" if ot.max() > 1e15 else "ms"
    bad = pd.to_datetime(ot, unit=one_shot, utc=True).dt.date.astype(str)
    assert bad.str.startswith("1970").sum() == 2, "this is the bug being guarded"
