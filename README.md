# rift

Backtest harness for cross-venue BTC dislocation arbitrage, gated on a realized-volatility
forecast. Answers one question with a number: **how much latency would I have to buy before
this is a business, and at what fee tier?**

## Reality check

Read this before running anything.

- **"Depeg" is the wrong frame.** BTC has no peg. What happens in a cascade is *venue
  dislocation* — the same asset printing different prices on different books because arbitrage
  capital cannot move fast enough to enforce one price. Stablecoins depeg; BTC dislocates.
- **MetaMask has no BTC order book.** It is a wallet that routes through DEX aggregators, and
  native BTC does not trade on Ethereum DEXes — WBTC does, which is a *different instrument*
  with its own custody and depeg risk. A MetaMask-vs-Coinbase BTC quote comparison is really
  WBTC/USDC-pool-vs-BTC/USD-book, priced separately in `core/fees.py::dex_gas_bps`.
- **The headline spread in the thesis was ~476bps** ($43k vs $41k). The Coinbase Premium Index
  spends almost all of its life inside ±20bps; a 2026 *low* was −6bps. Makarov & Schoar (2020),
  on tick data from 34 exchanges, find within-country venue gaps rarely exceed 1%, with the wide
  gaps appearing across *borders* and tied to capital controls. 476bps between two
  US-accessible venues is a once-in-years event, not a regime.
- **The real prize is 5–50bps**, with brief excursions to 100–300bps in the worst seconds of a
  cascade, and it is inventory-bounded rather than signal-bounded.
- **You cannot transfer in the hot path.** A BTC transfer is minutes; a gap is seconds. The
  strategy is pre-positioned inventory on both venues, and "Building Trust Takes Time"
  (arXiv:1812.00595) is the reason the gap exists at all: dislocations coincide with high
  settlement latency, and it is *not* incentive-compatible for risk-averse arbitrageurs to
  chase them during high volatility. You are being paid for a risk, not finding a free lunch.
- **Fee tier decides this, not signal quality.** Coinbase retail taker is 60bps; Binance retail
  is 10bps; a round trip is 70bps of cost against a ±20bps signal. At retail the strategy is
  not thin, it is arithmetically impossible, and no latency fixes it.

## The six-month verdict

31 days stratified-random-sampled by volatility quintile across 2026-06-01..2026-12-04,
binance/bybit/okx, VIP fees, 70ms latency, `trade_through` fills. Regime labels come from a
six-month walk-forward baseline with a 90-day trailing percentile window, so CALM and CRISIS are
actually distinguishable (37.9% / 35.5% / 19.7% / 6.9% of bars).

**22 of 31 days produced zero attempts.** Seven more produced 1-5 attempts each, all losing.
Two days made money.

| | attempts | mean realized | P&L |
|---|---|---|---|
| pooled, 31 days | 757 | +9.42bps (t=15.22) | +$7,394 |
| 2026-12-03 alone | 667 | +10.26bps | +$7,153 |
| **everything except 2026-12-03** | **90** | **+3.21bps** | **+$242** |

One day is **94.7% of all gross profit**. Six months of infrastructure for $242 plus one crash.
The walk-forward gate fails both the full run and the ex-best-day run: three of four calendar
windows are negative either way.

By point-in-time regime, the thesis is directionally **right** — edge rises monotonically with
volatility:

| regime | attempts | mean realized | P&L |
|---|---|---|---|
| CALM | 3 | −5.39bps | −$40 |
| ELEVATED | 2 | −4.79bps | −$24 |
| STRESS | 54 | +4.01bps | +$310 |
| CRISIS | 697 | +9.96bps | +$7,160 |

### Why most days are empty, in one table

`python -m cli viability` compares the gross spread distribution against the cost floor. At VIP
the breakeven is ~10.8bps. The *99th percentile* of gross spread:

| day | ann vol | p50 | p99 | p99.9 | max | % over breakeven |
|---|---|---|---|---|---|---|
| 2026-09-12 | 11.9% | −0.08 | 6.41 | 7.32 | 9.25 | 0.000% |
| 2026-10-19 | 32.4% | −0.57 | 5.95 | 6.54 | 7.11 | 0.000% |
| 2026-08-21 | **78.4%** | −0.36 | 5.73 | 6.70 | 10.41 | **0.000%** |
| 2026-11-21 | 91.1% | −0.49 | 7.52 | 10.26 | 27.88 | 0.013% |
| 2026-12-03 | 162.9% | −0.78 | 9.16 | 25.91 | 101.18 | 0.299% |

The median gross spread is **negative** — on a typical tick the best pair offers no arbitrage at
all once you price bid and ask rather than mids. And a day at 78% annualized volatility, in the
top quintile, never once cleared breakeven.

**High volatility is not sufficient. It takes a genuine cascade.** That is a much narrower claim
than "dislocations widen in stress", and it is the one the data supports.

Latency budget on the four highest-vol sampled days (opportunity set fixed at 751 attempts):
+14.34bps at 10ms, +11.35 at 50ms, +6.03 at 100ms, **−1.60 at 250ms**. So ~150-200ms breakeven
on cascade days, versus ~130ms on 2026-12-03 alone.

### The structural gate nobody mentions

All of the above is at the **VIP** fee tier. This study traded 757 × $25k = ~$19M of notional in
six months. Published VIP tiers need $400M+ of 30-day volume. **The fee tier this strategy
requires cannot be earned by this strategy.** You have to already be a high-volume desk for whom
this is a side activity — which is exactly who runs it, and why the edge is still there.

## Latency: the floor is geography, and colocating is the wrong move

`execution/colo.py` puts a physical floor under the latency sweep. Light in fibre travels at
`204,190 km/s`, and real routes are not great circles, so the model is
`great_circle_km x 1.40 / c_fibre`. That detour factor is the only fitted constant, and the
result calibrates within 5-10% of AWS's own published inter-region round trips.

Two things fell out of it that are worth knowing before renting a rack.

**The endpoints lie.** Pinging the public REST hostnames reports ~8ms. That is a CDN edge
answering from a nearby city, not the matching engine. Resolving the infrastructure (verified
against AWS `ip-ranges.json`) puts Binance's USD-M engine in AWS Tokyo — a true ~171ms from a
North American host. Any latency budget built from `ping api.binance.com` is wrong by an order
of magnitude, and wrong in the flattering direction. Only `binance` is marked
`confidence="measured"` in `VENUE_INFRA`; the rest are `"documented"` and labelled as such.

**Hosting at an exchange roughly doubles your floor.** A two-venue arb needs both legs, so the
binding quantity is the round trip to the FURTHER venue:

```
total ~= 2 * max(oneway(host, A), oneway(host, B)) + decide
```

Sitting inside venue A sets its term to zero and leaves you paying the full round trip to B.
Sitting between them pays `max` of two halves. For the Asian venue pair the midpoint wins
outright:

| host | floor RTT | six-month P&L (VIP, trade_through) |
|---|---|---|
| Hong Kong | 42.2 ms | **+$9,997** |
| Seoul | 66.8 ms | +$8,261 |
| Tokyo (at Binance) | 75.6 ms | +$7,273 |
| Singapore | 75.6 ms | +$7,273 |
| Frankfurt | 171 ms | -$695 |
| Oregon | 185 ms | -$1,264 |
| N. Virginia | 213 ms | -$2,028 |

Breakeven sits near 130ms round trip, so the geography decides viability on its own: the same
strategy, the same fees and the same signal is profitable from Hong Kong and loses money from
Virginia. Nothing in software recovers 170ms.

The honest caveat is that this is a floor, not a forecast. It models propagation only — not
queueing, not matching-engine time, not the exchange's own internal hops — so a real system
lands above every number in that table, never below.

## The perp-spot basis: the same thesis with the frictions removed

The cross-venue result is structurally negative, and the reason is always settlement rather
than signal: moving BTC between venues to rebalance takes tens of minutes, so the book is
capital-constrained in exactly the regime where the edge shows up. The perp-spot basis deletes
that constraint — both legs on one venue, one margin pool, one matching engine, no transfer at
all. If limits to arbitrage were the whole story, this is where the trade should work.

It does not, and the numbers are unusually clean about why.

| | value |
|---|---|
| basis level (perp vs Binance spot) | **-4.45 bps** mean, 1.00 bps std |
| full six-month range | -12.0 to +6.0 bps |
| deviation from 1-day trailing mean, 99.9th pct | **4.6 bps** |
| largest deviation in 52,128 bars | 10.9 bps |
| mean-reversion half-life | **118 minutes** (r2 0.989) |
| cheapest realistic round trip (VIP, all taker) | 8.0 bps |

The 99.9th-percentile deviation is below the cheapest all-taker round trip. That is a verdict,
not a tuning problem: no fee tier, no latency and no sizing changes it.

Convergence trades, on $25k clips over six months, bracketed by fill assumption:

| assumption | cost | trades | net/trade | six-month total |
|---|---|---|---|---|
| all taker | 8.0 bps | 2 | +2.16 bps | **+$10.80** |
| taker in / maker out | 4.9 bps | 10 | +1.54 bps | **+$38.47** |
| all maker (upper bound) | 1.8 bps | 560 | +0.64 bps | **+$900.59** |

The all-maker row is doing all the work, and it assumes away adverse selection — a resting
order fills when the market comes to you, which in a convergence trade means the deviation got
worse. Its 98% win rate is structural, not edge: the exit rule holds until the deviation
reverts, so only the 2.9% timeouts can lose. `convergence_study` sets
`win_rate_is_structural` in the result attrs so this cannot be read as a discovery.

**The half-life is the real headline.** 118 minutes. The basis is not a latency trade at all,
and every millisecond of the colocation work above is irrelevant to it.

What the basis does support is carry: long spot, short perp, collect funding. Measured drift is
+-0.2bps at every horizon, confirming that a perp never converges and the drift term is noise —
so the expected P&L is funding minus cost, nothing else. At VIP with both legs resting that is
about **5.2% annualized** on a delta-neutral book, breaking even after 29 hours. At retail
all-taker it takes 479 hours — 20 days — just to cover the entry. That is a real business and a
boring one: it is the funding rate, not alpha, and it has nothing to do with cascades or speed.

The uncomfortable conclusion is that the friction WAS the edge. Cross-venue dislocations reach
20bps+ precisely because a 70bps retail cost and a 30-minute settlement keep arbitrageurs out.
Remove the barrier and the spread compresses to fees. You cannot have both.

## What the measurements actually said

Real BTC data, 2026-12-03 (the −15.4% flash-crash day), venues binance/bybit/okx, trades
fidelity, `trade_through` fill model, 704 attempts and 12.40bps mean signal held constant
across rows so only latency varies:

| round-trip latency | fill rate | legged | mean realized | P&L |
|---|---|---|---|---|
| 5ms | 83.9% | 15.9% | **+15.46bps** | +$12,237 |
| 25.6ms | 72.4% | 27.1% | +12.94bps | +$10,307 |
| 44.2ms | 59.2% | 37.9% | +9.87bps | +$7,372 |
| 76.2ms | 28.1% | 60.9% | +2.98bps | +$1,972 |
| **131.3ms** | 16.5% | 69.5% | **−0.13bps** | −$769 |
| 2,000ms | 4.7% | 86.5% | −3.14bps | −$4,182 |

**Breakeven is ~130ms round trip.** Legging — one leg fills, the other misses, leaving you
outright in a cascade — rises from 16% to 87% across that range and is the mechanism of death.

Fee tier, same day, 70ms latency:

| tier | mean realized | P&L |
|---|---|---|
| retail | −2.09bps | −$3,583 |
| active | −2.80bps | −$6,978 |
| prop | +1.32bps | −$140 |
| vip | +4.07bps | +$8,619 |

**Only the top fee tier works.** And the walk-forward gate still **FAILS** that VIP run: window
P&L was −$1, −$44, −$19, **+$8,683** — the entire result is one window out of four. A t-stat of
11.79 on a result like that is a warning, not a finding.

Regime stratification, 5 days to 2026-12-04, VIP fees, `har_rs` gate:

| gate | attempts | mean realized | P&L |
|---|---|---|---|
| all | 1,522 | +11.21bps | +$18,548 |
| calm | 0 | — | — |
| elevated | 1 | −3.99bps | −$1 |
| stress | 17 | +2.48bps | +$57 |
| crisis | 1,503 | +11.33bps | +$18,519 |

98.8% of attempts and 99.8% of P&L land in the top-5%-vol bucket, which is the thesis. **But do
not quote that as confirmation**, and the harness now warns rather than letting you: over five
days containing a −15.4% crash, the trailing percentile baseline is itself all crisis, so almost
every bar labels CRISIS by construction. A regime label only means something when the baseline
contains contrasting regimes. Testing this hypothesis properly needs months of data, not days —
`vol_path` emits a degenerate-label warning whenever one state covers >90% of bars.

Volatility forecasting, 30 days of hourly bars (mean ann vol 55.3%, max 654%):

- `har_rs` wins. Downside semivariance carries the signal: coefficient 0.410 (t=10.8) against
  0.076 (t=2.2) for upside — the leverage effect, 5.4x. It is the only model that significantly
  beat the EWMA baseline on QLIKE (Diebold-Mariano p=0.014) and the only one whose
  Mincer-Zarnowitz slope was indistinguishable from 1.
- The jump term in `har_rv_j` came out insignificant and negatively signed. HAR-J earned nothing
  on this sample.
- GARCH/GJR top the raw QLIKE table but on n=219 bars vs HAR's n=519, because they need a
  longer burn-in. `score_table` flags unequal samples; `pairwise_dm` restricts to the overlap
  and is the comparison that settles it.

## The three ways this harness refuses to flatter you

1. **Staleness is tracked per venue, per side.** Forward-fill two venues onto a grid and
   difference them, and a venue that simply has not printed for 20 seconds looks violently
   dislocated. On real data 20–34% of grid rows sit on quotes over a second old, and in a
   cascade the thin venue is the one that goes quiet — so the artifact peaks exactly when you
   want to trade. Every row carries `age_ms` and the detector filters on it.
2. **Fill probability is bracketed, not assumed.** A trade tape shows the price at which
   business happened, not whether your size would have filled. `fill_model="optimistic"` is an
   upper bound (fills whenever price permits); `"trade_through"` is near a lower bound (requires
   an independent print at or through your limit). The truth is between them and only L2 data
   collapses the bracket. Report both or neither.
3. **Every attempt is scored, including the ones that legged.** Enter only on positive net
   signal and fill only at prices no worse than observed, and the completed subset has a 100%
   win rate by arithmetic. That is a tautology, not a result. Legged attempts are real positions
   flattened at real losses and they are 16–87% of attempts.

`python -m cli validate` proves the engine recovers dislocation half-lives planted in synthetic
data (within 2% for half-lives ≥2s) before you believe anything it says about real data.

## Data fidelity, and one awkward constraint

The venue pair in the original thesis is the one pair free data cannot settle.

| venue | free history | fidelity |
|---|---|---|
| binance | `data.binance.vision` aggTrades + 1s klines, full history | `TRADES` |
| bybit | `public.bybit.com` daily trade CSVs | `TRADES` |
| okx | CDN daily trade dumps | `TRADES` |
| coinbase | public REST, **1-minute candles only** | `CANDLE_1M` |
| kraken | REST returns ~720 bars; full history is a manual dump | `CANDLE_1M` |

A Binance-vs-Coinbase study on free data is a mid-price study at 1-minute resolution, which
hides every sub-minute dislocation — i.e. all of them. So the defaults are binance/bybit/okx,
where all three sides have real prints and millisecond stamps. To study Coinbase properly, buy
tick data and load it through `data/sources.py::load_l2_parquet`. Results are stamped with the
fidelity that produced them and `Fidelity.CANDLE_*` prints an upper-bound warning.

### The futures panel, and what Binance has quietly stopped publishing

`data/futures.py` covers six USD-M feeds. Coverage was established by listing the S3 bucket,
not by guessing filenames — every guess returned a 404 that was indistinguishable from
"this data does not exist".

| feed | cadence | coverage | what it gives |
|---|---|---|---|
| `metrics` | 5 min | **2020-09-01 ->** | open interest + three long/short ratios |
| `premiumIndexKlines` | 1 min | 2019-12-24 -> | the perp premium, already computed |
| `klines` (futures + spot) | 1 min | 2019-12-31 -> | OHLCV, taker buy share |
| `fundingRate` | 8 h | monthly files | realized funding |
| `bookDepth` | 30 s | 2023-01-01 -> | cumulative resting notional by band |
| `bookTicker` | tick | 2023-05-16 **-> 2024-03-30** | true L1 quotes — **discontinued** |
| `liquidationSnapshot` | per event | COIN-M only, **-> 2024-10-14** | real liquidations — **discontinued** |

The two most informative feeds are the two that were withdrawn, which matters for two claims
this repo would otherwise like to make:

- **`bookTicker` is gone after 2024-03-30.** An earlier note here claimed it gives true L1 and
  would let the fill-probability bracket in `execution/fills.py` collapse to a single number.
  That is true only for dates before April 2024; the file for 2026-12-03 is published but
  contains **zero rows**. The optimistic/`trade_through` bracket stays.
- **There is no free intraday liquidation feed covering any recent date.** USD-M
  `liquidationSnapshot` was never published; COIN-M ran 2023-06-25 to 2024-10-14 only.
  arXiv:2607.27070 reaches the same conclusion independently.

Two schema traps are worth naming because both fail silently rather than loudly:

- **Headers appeared partway through history.** Files from the earlier years are headerless, so
  reading them with the default `header=0` consumes the first data row as column names and the
  caller's `df["open_time"]` raises `KeyError` — which reads exactly like a missing file. This
  cost 679 days of futures klines that were on the server the whole time. `_get_zip_csv` now
  sniffs the first byte.
- **`metrics` stamps the interval END; klines stamp the START.** Measured, not assumed: the
  metrics taker ratio at T correlates **0.9999** with the kline-derived ratio of the bar
  starting at T-5min, and near zero at every other lag. `tests/test_cascade.py` asserts this so
  a convention change fails loudly. The panel deliberately leaves metrics one bar stale, which
  is the safe direction — arXiv:2608.03616 Appendix A reports a spurious "dark causality" from
  getting this backwards.
- **The `+-0.2%` depth band only exists from 2026-01-20.** Before that `bookDepth` publishes
  `+-1,2,3,4,5` only. Keying depth features to the touch band silently cut the usable history
  from 1,435 days to 323, so the features use the 1% band.

## Quickstart

```bash
uv venv --python 3.12 .venv && uv pip install --python .venv/bin/python -r requirements.txt
```

```bash
.venv/bin/python -m cli validate
```

```bash
.venv/bin/python -m cli latency --day 2026-12-03 --tier vip --both
```

```bash
.venv/bin/python -m cli study --day 2026-12-03 --tier vip --latency 70
```

```bash
.venv/bin/python -m cli vol --days 30
```

```bash
.venv/bin/python -m cli fees --day 2026-12-03
```

The perp-spot basis over six months, with the carry grid and the three fill assumptions:

```bash
.venv/bin/python -m cli basis --days 180 --tier vip
```

The cascade ladder. The first run downloads and builds the panel, which takes a few minutes and
about 2.3GB; after that it is cached:

```bash
.venv/bin/python -m cli cascade --days 2280 --horizon 60 --threshold 0.5
```

Reaching back before 2023 means dropping the depth features, which buys back LUNA and FTX:

```bash
.venv/bin/python -m cli cascade --days 2280 --no-depth --kind down
```

## Layout

```
core/
  schemas.py        every shared type; unit conventions live in its docstring
  config.py         Config — anything that changes a headline number
  fees.py           taker/maker by venue AND TIER (incl. perps), rebalance rails
  logit.py          Newton-IRLS logistic + DAY-CLUSTERED errors; AUC/AP/lift
data/
  sources.py        per-venue free loaders + the fidelity each honestly gives
  align.py          common ms grid, per-venue staleness, L1 from aggressor flags
  synthetic.py      stress paths with KNOWN ground truth, for engine validation
  history.py        day sampling stratified inside volatility quintiles
  futures.py        six USD-M feeds; header sniffing, band labels, zero-OI guard
  panel.py          658k-bar / 2,286-day feature panel on one 5-minute grid
vol/
  realized.py       RV, bipower variation, semivariance, jumps, signature plot
  har.py            HAR-RV / HAR-RV-J / HAR-RS, log-space, Newey-West, direct-h
  garch.py          GARCH(1,1), GJR, EWMA baselines — hand-rolled on scipy
  evaluate.py       QLIKE, Mincer-Zarnowitz, Diebold-Mariano, model ranking
signal/
  dislocation.py    costed pair scan, episodes, decay curve, half-life fit
  regime.py         walk-forward vol path, backward-only join onto the scan
  basis.py          perp-spot level/deviation/half-life, carry, convergence
  cascade.py        forward labels, purged walk-forward, nested ladder, placebo
execution/
  latency.py        lognormal per-hop latency; the sweep ladder
  colo.py           speed-of-light floor by host; the midpoint result
  fills.py          IOC simulation at t_land; legging and unwind
  inventory.py      two-sided inventory, rebalance accounting, capacity
backtest/
  engine.py         the replay; latency/fee/regime sweeps
  study.py          multi-day streaming study, day-concentration diagnostics
  metrics.py        per-attempt stats, bps attribution, size-asymmetry diagnostic
  walkforward.py    PASS/FAIL gate with named failure reasons
  tearsheet.py      rich console output that keeps caveats next to numbers
```

## Research this is built on

- Makarov & Schoar (2020), *Trading and Arbitrage in Cryptocurrency Markets*, JFE — cross-venue
  deviations, within- vs cross-country, capital controls.
- *Building Trust Takes Time: Limits to Arbitrage for Blockchain-Based Assets*, arXiv:1812.00595
  — settlement latency as the binding constraint; why risk-averse arbs stay out in high vol.
- Corsi (2009), HAR-RV. Andersen/Bollerslev/Diebold on bipower variation and jumps; Barndorff-
  Nielsen & Shephard on realized semivariance.
- Patton (2011) on QLIKE and robust loss functions under a noisy volatility proxy.
- The Bitcoin HAR literature converges on 5-minute sampling; `signature_plot` re-derives that on
  your own data rather than taking it on faith.

On cascades specifically, two 2026 papers shaped the design of `signal/cascade.py`, and both
reach a negative conclusion this repo takes seriously rather than routes around:

- *Where does the criticality live? Early-warning signals are event-heterogeneous across seven
  crypto-perpetual liquidation cascades*, arXiv:2607.27070 — tests rolling variance and lag-1
  autocorrelation of detrended price and positioning series across seven events and finds **no
  event-invariant single variable**; its one population-level result is taker-ratio variance
  *compression* before cascades (sign test p~0.014). It builds no classifier and reports no AUC.
  It also independently confirms the liquidation-feed discontinuation above.
- *Measuring the engine of a liquidation cascade: subcritical branching inside a first-order
  transition*, arXiv:2608.03616 — estimates a Galton-Watson offspring mean of **0.1-0.2**
  throughout the October 2025 record cascade, i.e. deeply subcritical, so forced flow amplified
  the initial shock by only ~14% rather than self-sustaining. Concludes that cascades are
  discontinuous shock-driven transitions, not critical points, and that "leverage is the fuel,
  not the fire alarm, and the fire is in the book". It reports no out-of-sample or forecast test.
- Makarov & Schoar's limits-to-arbitrage framing is what the perp-spot basis study above is
  designed to test directly, by removing the frictions and seeing whether the edge survives.

**Osler, C. (2003), "Currency Orders and Exchange Rate Dynamics", *Journal of
Finance* 58(5):1791–1819** (also FRBNY Staff Report 150). The order book of a
large FX dealer. Stop-loss *sell* orders cluster just **below** round numbers,
take-profit orders cluster **at** them, and trends run unusually fast once price
reaches levels where stops are known to cluster. This is the strongest empirical
case for the stop-cascade mechanism anywhere, because the orders are observed
rather than inferred. Her own caveats are worth carrying: one dealer's book, no
causal identification, and stop-losses are explicitly not claimed to be the
primary cause of large moves. Her take-profit finding — limit orders, i.e.
liquidity *supply*, sitting on the round number — predicts the sign this repo
measures, which is absorption at the level rather than acceleration through it.

**Urquhart, A. (2017), "Price clustering in Bitcoin", *Economics Letters*
159:145–148.** Over 10% of BTC prices end in `00`, far above what the other
endings get, supporting Harris's (1991) negotiation hypothesis. Crucially he
finds **no significant return pattern after a round number is reached**. The
clustering premise replicates here (+3.0% excess crossings of the round lattice
over nine shifted lattices); the trading conclusion does not.

## Known limits

- **Size capping in the spot engine still uses trailing traded volume**, which is conservative
  in the wrong direction: cascade volume spikes while resting depth collapses, so the proxy
  reports plentiful liquidity exactly when it has evaporated. `bookDepth` now measures the
  resting side directly and fixes this in principle — median **$44M within 20bps** and $228M
  within 1% on the perp, three orders of magnitude above the $25k clips traded here, so sizing
  was never the binding constraint at this scale. Wiring `bookDepth` into
  `execution/fills.py` is not done; spot capacity numbers remain upper bounds.
- There is **no free intraday liquidation feed** for any recent date, so every liquidation
  number here is inferred from open-interest destruction. The proxy cannot separate a
  liquidation from a voluntary stop-out, and it misses any position replaced inside the same
  5-minute bar. It estimates notional de-levered; it does not count liquidations.
- The cascade label is a **fast-move** label: "any 1-minute bar beyond X% in the next H
  minutes". That is deliberate — a fast move is what outruns a venue's book and creates the
  dislocation this repo trades — but it means slow grinding crashes are not labelled cascades.
  FTX (2022-11-09) fell 13.7% on the day with a worst 1-minute bar of only -1.77% and is
  correctly not a cascade by this definition. Do not read these labels as "crash days".
- The perp-spot basis study uses 1-minute closes on both legs, so sub-minute basis excursions
  are invisible. Given a 118-minute half-life this is unlikely to hide a tradeable deviation,
  but it is not proven.
- The regime gate needs more than one day of bars to walk-forward; single-day studies report
  `vol path empty` and run ungated. Regime *stratification* needs far more — months, so the
  trailing percentile baseline contains calm periods to contrast against.
- The sampling interval is forced to <=bar/12 so each bar has enough intraday returns. Asking
  for 5-minute sampling on a 5-minute bar yields one return per bar, which silently emptied the
  vol path and zeroed every regime-gated result before this was caught.
- Fee schedules are public retail/VIP spot numbers as of 2026-12 and move.
- Nothing here routes orders. There is no exchange client, by design.

## Predicting cascades: what actually adds over volatility

The cascade model is a nested feature ladder under purged, embargoed
walk-forward, with every rung scored on a **common sample** so the AUC steps are
comparable, 95% CIs bootstrapped over **days** (not bars, because a 60-minute
forward label overlaps), and day-clustered standard errors.

The honest headline is that **volatility alone gets most of it**. On 1,966 days
(2020-09 → 2026-12, 562,324 bars, 6.10% base rate, 957 event days):

| model | k | AUC | avg prec | lift@10% | step ΔAUC | 95% CI | verdict |
|---|---|---|---|---|---|---|---|
| vol only | 5 | 0.8306 | 0.3217 | 4.98 | — | — | — |
| + flow | 9 | 0.8286 | 0.3261 | 4.97 | −0.0020 | [−0.0034, −0.0004] | hurts |
| + positioning | 17 | 0.8310 | 0.3344 | 5.01 | +0.0024 | [+0.0007, +0.0041] | **adds** |
| + liquidation | 21 | 0.8330 | 0.3476 | 5.09 | +0.0020 | [+0.0003, +0.0038] | **adds** |
| + basis | 25 | 0.8329 | 0.3464 | 5.08 | −0.0001 | [−0.0011, +0.0010] | no |
| + ews | 29 | 0.8374 | 0.3483 | 5.06 | +0.0045 | [+0.0025, +0.0064] | **adds** |

Three rungs survive: positioning, forced de-levering, and the early-warning
features. Everything else is noise or worse. And the whole ladder buys
**+0.0068 AUC** over realized volatility by itself — statistically real,
economically small. Restricting to **down moves only** reproduces it (0.8259 →
0.8339, liquidation +0.0025 and EWS +0.0053 both significant), which matters
because a two-sided label can be won by predicting upside volatility.

Across four label specifications — two-sided and down-only at 60min/0.5%, the
2023+ sample with depth, and a severe 30min/1.0% label (base rate 0.517%, only
276 event days) — exactly two rungs survive repeatedly:

| rung | 3A (2023+, depth) | 3B (60m, 0.5%) | 3C (down only) | 3D (30m, 1.0%) |
|---|---|---|---|---|
| + flow | no | hurts | no | no |
| + positioning | hurts | **adds** | no | no |
| + liquidation | **adds** | **adds** | **adds** | no (CI crosses 0) |
| + basis | no | no | no | no |
| + ews | no | **adds** | **adds** | **adds** |

Forced de-levering and the early-warning features each survive in three of four;
flow, basis and depth never do. On the severe label the top 1% of predicted bars
carry **28.3×** the base rate — a 14.6% hit rate against 0.517% unconditional.
That is the one place the modelling buys something an operator could act on.

The single most interesting coefficient is `liq_turnover_1d` — one-day
open-interest destruction, the liquidation proxy built in `data/panel.py`:

| term | coef | day-clustered SE | z |
|---|---|---|---|
| `liq_turnover_1d` | +0.3570 | 0.0277 | **+12.90** |
| `taker_var_2h` | −0.5242 | 0.0459 | −11.42 |
| `rv_1h` | +0.5314 | 0.0510 | +10.42 |
| `oi_chg_4h` | +0.1356 | 0.0225 | +6.03 |

Forced de-levering is a **stronger** predictor of the next cascade than realized
volatility is. That is the one result here that points at a tradeable
positioning signal rather than a latency race — it has hours of lead time.

Note the sign on `taker_var_2h`: taker-flow variance *compresses* before a
cascade. That replicates the early-warning result in the literature
(arXiv:2607.27070) on 957 de-clustered events rather than their 6, and the
placebo test holds at every severity threshold (Mann-Whitney p = 0.0965 /
0.0039 / 0.0071 / 0.0291 at 0.5 / 1.0 / 1.5 / 2.0%).

The shorter 2023+ sample that includes book depth shows **nothing** adding
except liquidation (+0.0007), with depth and basis actively hurting. Depth is
only published from 2023-01, and buying it costs 862 days of history — a bad
trade.

## Aave V3 liquidations: the on-chain version of the same trade

The CEX dislocation thesis died on frictions (see above): the spread that
looked capturable was smaller than the cost of capturing it. Aave liquidations
are the natural next question, because here the compensation is not a spread
you have to find — it is **written into the contract**. Liquidate an unhealthy
position and the protocol hands you the collateral at a discount it publishes
in advance.

So this is the cleanest possible test of the underlying idea: what happens to a
mechanical, guaranteed, publicly-advertised edge once everyone can see it?

### Revenue is a protocol constant, not a measurement

```
revenue = debt_repaid × liquidation_bonus × (1 − liquidation_protocol_fee)
```

Both parameters are read from `AaveProtocolDataProvider` **at the event's own
block**. Nothing else is needed, and in particular no collateral price is
needed, which turns out to matter enormously.

That formula was not assumed. It was validated against the 51 **same-asset**
liquidations in the 2025-10-10 window — where collateral and debt are the same
token, so no price enters anywhere and the ratio of the two amounts *is* the
rate:

| asset | n | observed | configured bonus | protocol fee | predicted | error |
|---|---|---|---|---|---|---|
| WETH | 8 | 4.500% | 5.0% | 10% | 4.500% | 0.000 bps |
| WBTC | 1 | 4.500% | 5.0% | 10% | 4.500% | 0.000 bps |
| USDC | 14 | 3.600% | 4.5% | **20%** | 3.600% | 0.000 bps |
| USDT | 21 | 4.050% | 4.5% | 10% | 4.050% | 0.000 bps |
| USDe | 2 | 7.650% | 8.5% | 10% | 7.650% | 0.000 bps |
| cbBTC | 1 | 6.750% | 7.5% | 10% | 6.750% | −0.002 bps |
| LINK | 1 | 6.300% | 7.0% | 10% | 6.300% | 0.000 bps |
| EURC | 3 | 4.500% | 5.0% | 10% | 4.500% | 0.000 bps |

Max error **0.0018 bps** across two distinct fee tiers. The `(1 − fee)` term is
not cosmetic: dropping it overstates liquidator revenue by 10–20%, and the
first version of this pipeline did exactly that.

### Why the collateral is never priced from a feed

The obvious cross-check is `collateral_seized − debt_repaid`. It disagreed with
the formula by **3.23×**, and chasing that disagreement produced the most useful
result in this section.

That estimator is a difference of two numbers about **16× larger than itself**
(1 / liquidator_rate), so it multiplies any collateral price error by ~16. With
daily closes, the implied collateral price error on 2025-10-10 had a median of
5.1% — which turned a 4.5% bonus into "11× the expected revenue" for CRV and
1INCH.

The decisive test was whether those implied prices were *impossible*. They were
not. Every one of them fell inside that day's true Binance high/low:

| | implied | daily close | day low | day high |
|---|---|---|---|---|
| UNI | $3.73 | $5.79 | **$2.00** | $8.60 |
| AAVE | $217.29 | $224.45 | **$79.51** | $280.00 |
| LINK | $16.90 | $17.31 | **$7.90** | $22.78 |
| CRV | $0.2944 | $0.4994 | **$0.1805** | $0.7578 |
| WETH | $3,765 | $3,830 | $3,435 | $4,393 |

UNI had a **4.3× intraday range**; AAVE 3.5×. No daily series can price that day,
and it does not need to: Aave *defines* the seized collateral as
`debt × (1 + bonus)` at the oracle price of that block, so the identity is exact
and the volatile leg drops out. The feed-priced version is kept only as
`realized_usd_feed`, a diagnostic.

This also hands back something useful for free: `px_exec`, the oracle print the
liquidator actually transacted at, recovered exactly from the event's own two
amounts. It is a better record of what happened on a cascade day than any
candle.

### What the record cascade actually paid

Blocks 23,520,000–23,560,000 (2025-10-06 → 2025-10-12), 942 liquidations, 942
timestamps, 942 gas receipts, 903 priced:

- debt repaid **$137,182,053** (92.7% stablecoin, so revenue is near-exact)
- liquidator revenue **$7,491,380**
- gas paid **$370,306** (median $118/tx at 39.9 gwei)
- net **$7,121,075**, gas 4.94% of revenue

And it is not evenly spread. The top 1% of events are 31.8% of revenue; the top
10% are 75.5%. 23.4% of events did not cover their own gas — though those are
only 0.92% of revenue, so the tail is where the money is and the median event is
nearly pointless.

### Why the edge will not work for a newcomer

The event log contains **only winners**. That is the single most important fact
about this dataset, and it is why `backtest/liquidation.py` takes the
competitive terms as arguments instead of estimating them.

**1. It is an auction, not a yield.** The bonus is a known prize awarded to
whoever lands the transaction first, so it is bid into priority fees. Direct
evidence from the winners alone: **9 of 28 liquidators paid more gas than they
earned.** The worst won **122 liquidations and lost $46,912**. Reverted attempts
are not in the frame at all, so that is pure bid-away by participants who *won*.

**2. It is already concentrated.** 28 liquidators, HHI 2059; the top 3 take
69.8%, the top 10 take 98.1%. These are integrated operators with their own
builder relationships, not a market with room at the margin.

**3. Revenue is certain; the exit is not.** The bonus is denominated in the
asset that just crashed. You receive UNI on a day UNI traded $2.00–$8.60. The
4.5% bonus is real, and so is the fact that selling the position costs
*unknown* basis points precisely when everyone else is selling too.

Putting numbers on it, on the same 942 events:

| scenario | gross | priority | exit | **net** |
|---|---|---|---|---|
| win everything, no rivals, instant exit | $7,491,380 | $0 | $0 | **$7,008,282** |
| win everything, bid half the bonus | $7,491,380 | $3,745,690 | $0 | **$3,262,592** |
| win 10%, bid half, 50bps exit | $416,773 | $208,387 | $40,127 | **$130,126** |
| win 25%, bid 70%, 100bps exit | $1,674,219 | $1,171,953 | $327,517 | **$62,442** |
| win 25%, bid 70%, 300bps exit | $1,674,219 | $1,171,953 | $982,551 | **−$592,593** |

Only the first row is what an event log can tell you on its own, and it is the
one row that is certainly wrong. Breakeven exit slippage at win-25%/bid-70% is
about **120bps** — on a day when the assets you are handed moved 3–4×.

### What is actually worth doing here

The honest read is that the *liquidation* is not the edge, for the same reason
the CEX dislocation was not: the compensation is advertised, so it is competed
to the cost of capture. Two things do survive:

- **`px_exec` as data.** Exact oracle prints at cascade timestamps, free of
  candle aggregation. This is a measurement instrument, not a trade.
- **Predicting the cascade, not racing it.** `liq_turnover_1d` is the single
  strongest predictor in the cascade ladder (z = +12.90, 1,966 days) — stronger
  than realized volatility. Forced de-levering is genuinely informative about
  what happens next. That is a positioning signal with hours of lead time,
  which is the opposite of a latency race and the one place the latency work
  does *not* bind.

### Do Aave liquidations fire on the same days as BTC cascades?

Yes, overwhelmingly — which is what makes the cascade model above relevant to
this trade rather than a separate curiosity.

Matched design: the 10 worst BTC perp cascade days by OI turnover against 10
**weekday-matched** control days from the same period, one UTC day of Aave V3
events each. Fetching four years of history to answer this would be ~2,000
sequential log pages; 20 one-day windows is 40.

Four of the ten "cascade" days turned out to be rolling-window neighbours — a
1-day OI-turnover window tags the day *after* a crash as well as the crash — so
they are excluded on an independent criterion (the BTC move, not the Aave
outcome):

| measure | cascade median | control median | Mann-Whitney AUC | p |
|---|---|---|---|---|
| liquidations | 1,308 | 2 | **1.000** | 0.0011 |
| debt repaid | $123,964,629 | $969 | 0.983 | 0.0017 |
| liquidator revenue | $6,457,167 | $55 | **1.000** | 0.0011 |
| distinct liquidators | 28 | 1 | 0.983 | 0.0017 |

AUC 1.000 is perfect separation: **every** cascade day paid more than **every**
control day. Six cascade days produced **$35.9M** of liquidator revenue against
**$33,357** on ten control days — a ratio of **1,076×**.

(On all ten days including the neighbours, counts and liquidator numbers stay
significant at p = 0.0073 / 0.0082, while the dollar measures fall to p ≈ 0.06.
With n = 10 and three near-empty entries, Mann-Whitney has no power left. The
contamination is a flaw in how the days were picked, not in the result.)

So the opportunity is **entirely** concentrated on a handful of days a year.
That cuts both ways: the cascade predictor is directly useful for knowing when
to be ready, and capital earns nothing the rest of the time.

### The number that actually settles it

Same prize, two years apart:

| day | BTC | debt repaid | revenue | **liquidators** |
|---|---|---|---|---|
| 2024-08-05 | −7% | $205,740,486 | $9,973,832 | **17** |
| 2025-10-10 | −7% | $120,491,504 | $6,609,290 | 27 |
| 2026-02-05 | −14% | $127,437,755 | $6,305,045 | 41 |
| 2026-12-04 | −14% | $205,324,801 | $9,313,178 | **94** |

2024-08-05 and 2026-12-04 are the same size of opportunity — $205.7M and
$205.3M of debt repaid. The number of liquidators competing for it went from
**17 to 94**, a 5.5× increase, and total revenue *fell* slightly. The prize did
not grow; the queue did.

That is the whole thesis of this repo in one table, and it is the same shape as
the CEX result: a visible, mechanical, advertised edge attracts capital until
the return on capture equals the cost of capture. The frictions were the edge.

### Data traps found here (all of them silent)

1. **`liquidationProtocolFee` ignored** — overstates revenue 10–20%. Caught only
   because same-asset events need no prices and came in at a suspiciously exact
   0.90× and 0.80× of the configured bonus.
2. **Reserve config read at chain tip** — governance had since raised the
   WETH/WBTC protocol fee from 10% to 20%, mispricing October 2025 events by
   50bps of debt. Config is now read at the event's block, and a multi-year pull
   is enriched per era.
3. **Unbounded stale-price fallback** — `s.loc[:day].iloc[-1]` reaches to the end
   of a series that stopped months earlier, pricing a 2025 liquidation off a 2023
   close. Now capped at 3 days.
4. **uint256 does not fit in an int64** — any 18-decimal token above ~9.2 units
   overflows, so *most* liquidations do. Parquet raised `OverflowError`; float64
   would have silently rounded instead. Stored as exact strings.
5. **`json.JSONDecodeError` subclasses `ValueError`** — a rate-limited endpoint
   returning HTML was indistinguishable from "page too large", so the pager
   halved its range seven times and died 3,000 pages into a four-year pull.
6. **An endpoint that caps `eth_getLogs` at 10 blocks** was reporting its own
   uselessness, not a limit on the query. Such endpoints are now dropped from
   the rotation rather than obeyed.

## Psychological levels: the discretionary overlay, tested against a shifted copy of itself

The claim is specific enough to test: lose 50,000 and you probably see 45,000;
lose 45,000 and you probably see 42,000. Levels are where stops sit, so breaking
one releases a wave of market orders that carries price to the next one.

The mechanism is real and it is documented in a place most crypto writing never
looks. Osler (2003) obtained the actual order book of a large FX dealer and found
that stop-loss **sell** orders bunch just **below** round numbers, that
take-profit orders bunch **at** them, and that trends run unusually fast once
price reaches levels where stops are known to cluster. That is this claim,
measured, with the order book visible rather than assumed. Urquhart (2017)
confirms the clustering premise in BTC specifically: over 10% of prices end in
`00`. He also reports no significant return pattern after a round number is
reached — and the gap between those two papers is the whole design of the test
below.

### The grid is generated from price, never typed in

50,000 is round today; 500 was round in 2016. A lattice pinned to this decade
fits the last two years and says nothing about the history that contains the
cascades worth studying. So the grid is derived: levels are multiples of 1 or 5
times a power of ten (never 2,500 — people say "forty-five thousand"), and which
tier is in play is the coarsest one still inside ~3% of a seven-day trailing
median price, with the major grid one tier above it.

| anchor | spot | minor grid | nearest below | major grid | nearest below / above |
|---|---|---|---|---|---|
| 48,000 | 42,400 | 1,000 | 42,000 | 5,000 | 40,000 / 45,000 |
| 105,000 | 104,200 | 1,000 | 104,000 | 5,000 | 100,000 / 105,000 |
| 12,000 | 11,800 | 100 | 11,800 | 500 | 11,500 / 12,000 |
| 500 | 497 | 10 | 490 | 50 | 450 / 500 |

At BTC 48,000 the grid returns exactly the levels in the claim — the 1,000s and
the 5,000s — without being told the decade, and the same code returns the 10s and
50s at BTC 500.

Two details that look like fussiness and are not. The tier is chosen from a
trailing median, **not from spot**: pinned to spot, the lattice re-scales the
instant price crosses a tier boundary, the nearest level below jumps by thousands
of dollars with nothing happening in the market, and that jump registers as a
downward break at a round number — a confound manufactured by the feature code.
And the major grid is **one tier up** from the minor one rather than a second
percentage target: with a 12% target, every price between 33,333 and 41,667
selects the 1,000 tier for both grids, the two grids become the same grid, and
the air-gap feature is identically zero across the range the 2022 bottom traded
in for months. Both are pinned by tests.

### The test: the same lattice, shifted half a step

"Price crossed a round number from above" is also "price went down". A model fed
the first learns the second. So every result here is measured against a **placebo
grid**: the identical lattice offset by half a step, so 41,500 / 42,500 / 43,500
replace 41,000 / 42,000 / 43,000. Same spacing, same crossing geometry, same
interaction with trend — no roundness. Both arms go through the same function
with one argument changed, so a difference in result cannot be a difference in
code.

The design works. Across 3,658 real and 3,640 placebo breaks of the major grid,
the two arms are indistinguishable on everything measured *before* the break:

| measure | real | placebo | difference | 95% CI | p |
|---|---|---|---|---|---|
| pre-break `rv_1h` | 0.7299 | 0.7175 | +0.0124 | [−0.0189, +0.0460] | 0.44 |
| pre-break 1h return | −0.0032 | −0.0032 | −0.00003 | [−0.0005, +0.0004] | 0.98 |

Volatility, trend and regime are matched by construction rather than by a model.
The only thing that differs between the arms is whether the number crossed was
round.

Every interval in this section is bootstrapped over **days**, not events. The
obvious test — Mann-Whitney over breaks — is computed too and reported beside it
in `BreakStudy.table`, but it is not the one to read: at a 240-minute horizon
with breaks allowed 60 minutes apart, neighbouring events share most of their
forward window, so an event-level p-value is too small by an unknown factor.
It is kept visible rather than dropped so the gap between the two is legible.
On the headline measure it is the difference between p = 0.0035 and p < 0.0001 —
in this case the day bootstrap is *stronger*, because pooling by day removes
noise as well as dependence.

### Result 1: the premise replicates, weakly

The round lattice is crossed 13,865 times on the minor grid against a mean of
13,466 across nine shifted lattices — **+3.0%**, and at the very top of their
range (12,966–13,863). Price does spend disproportionate time at round numbers
and does cross them disproportionately often, which is Urquhart's finding
reproduced on perpetual futures. On the major grid there is no excess (−2.4%).

### Result 2: the conclusion reverses

| grid, horizon | measure | real | placebo | difference | 95% CI | p |
|---|---|---|---|---|---|---|
| minor, 60min | forward drawdown, σ | −0.5935 | −0.6362 | **+0.0427** | [+0.0254, +0.0597] | **<0.0001** |
| minor, 60min | forward rv / trailing rv | 1.0875 | 1.1067 | **−0.0193** | [−0.0300, −0.0085] | **0.0005** |
| minor, 240min | forward drawdown, σ | −1.4235 | −1.4972 | **+0.0738** | [+0.0341, +0.1143] | **0.0005** |
| minor, 240min | forward rv / trailing rv | 1.0990 | 1.1234 | **−0.0245** | [−0.0364, −0.0124] | **<0.0001** |
| major, 240min | forward rv / trailing rv | 1.0695 | 1.0982 | **−0.0288** | [−0.0554, −0.0018] | **0.0365** |
| major, 240min | forward drawdown, σ | −1.3541 | −1.4406 | +0.0865 | [−0.0046, +0.1796] | 0.0625 |
| major, 60min | forward rv / trailing rv | 1.0802 | 1.0943 | −0.0141 | [−0.0355, +0.0081] | 0.1895 |

On the minor grid — 13,865 breaks, where the power is — volatility after a
round-number break is **lower** than after a placebo break and the drawdown is
**shallower**, at both horizons, with day-clustered intervals excluding zero in
all four cases. The major grid has a quarter of the events and reaches
significance on one measure of two. Every separating measure in the study points
the same way: the round level is **calmer** than the number next to it.

Sweeping the offset from −0.4 to +0.5 of a step gives a clean V whose minimum
sits on the round number: offset 0 has the **lowest** forward volatility expansion of twelve
offsets in three of four specifications, and the second-lowest in the fourth.

```
minor grid, 60min forward          fwd_rv / trailing_rv
  offset  -0.40   1.0988
          -0.20   1.0949
          -0.10   1.0880
          +0.00   1.0875   <- the round number, lowest of twelve
          +0.10   1.0941
          +0.30   1.1005
          +0.50   1.1067
```

Twelve offsets across four specifications is twelve comparisons, so no single
cell should be read as significant on its own. What carries the result is the
*shape* — monotone away from zero in both directions, replicated in four
specifications — together with the one comparison fixed in advance (offset 0.5)
landing in the same direction with day-clustered intervals that exclude zero.

### Result 3: at the claim's own horizon, nothing at all

Four hours is not what "we lose 45,000 and see 42,000" means. At horizons out to
a week, with the difference bootstrapped over **days** rather than events — the
forward windows of neighbouring events overlap by days, so events are nowhere
near independent:

| grid | horizon | reached next level (real) | (placebo) | difference | 95% CI |
|---|---|---|---|---|---|
| major (50,000 → 45,000) | 4h | 2.38% | 2.47% | −0.09pp | [−0.82, +0.61] |
| major | 1d | 10.61% | 11.53% | −0.92pp | [−2.92, +1.01] |
| major | 3d | 23.74% | 23.09% | +0.66pp | [−2.75, +3.95] |
| major | 7d | 39.81% | 36.47% | +3.34pp | [−0.78, +7.44] |
| minor (45,000 → 44,000) | 1d | 52.76% | 52.51% | +0.24pp | [−1.32, +1.79] |
| minor | 3d | 70.11% | 69.81% | +0.29pp | [−1.19, +1.77] |

Ten intervals, two grids, five horizons. Every one contains zero.

Nor does it help to object that a five-dollar poke under 45,000 is not what the
claim means. Restricting to **decisive** breaks — measured at the break bar only,
by how far under the lost level price already sits, so the filter uses nothing
from after the event — moves no interval off zero:

| grid, horizon | min depth below level | n real | reached (real) | (placebo) | difference | 95% CI |
|---|---|---|---|---|---|---|
| major, 1d | 0.25σ | 1,082 | 13.03% | 12.67% | +0.36pp | [−2.68, +3.52] |
| major, 1d | 0.50σ | 298 | 15.10% | 14.13% | +0.97pp | [−4.94, +6.54] |
| minor, 1d | 0.50σ | 986 | 56.69% | 58.01% | −1.32pp | [−5.68, +3.39] |
| minor, 4h | 1.00σ | 56 | 39.29% | 53.45% | −14.16pp | [−32.38, +3.33] |

The two largest point estimates in the whole study are the last row and its
sibling — and both are negative, both have fewer than sixty events, and both
have intervals wide enough to drive a bus through.

### What a level break actually is

Of 3,657 major-grid breaks, the median sits **0.146σ** below the level it broke —
a rounding error, not a breakdown. Within a day:

- **92.7%** recover the level they lost
- **10.6%** reach the next level down
- **4.9%** do neither

Losing 50,000 is overwhelmingly a round trip. That is true of placebo levels too,
which is the point: it is a fact about how BTC moves relative to any lattice of
that spacing, not a fact about the number 50,000.

### Why the sign comes out backwards

Osler's own result predicts it, and this is the part of her paper that gets
dropped in retelling. Stop-loss sells cluster just **below** round numbers;
take-profit orders cluster **at** them. Take-profits are *limit* orders —
liquidity **supply**. So the round number is where resting depth is thickest, and
in BTC perpetuals that absorption beats whatever stop cluster sits beneath it. The
round number is a small shock absorber, not a trapdoor. The offset sweep shows
exactly this shape: forward volatility is at its minimum on the level and rises
as you step away in either direction.

### Result 4: significant coefficients, no out-of-sample value

Roundness is one question; the level *geometry* — distance to the nearest floor,
the air gap beneath it, the speed of approach — is another, and it could have
carried information even with roundness dead. It does not. Added on top of
everything that already survived in this repo's earlier ladders:

| model | k | n_oos | oos_pos | auc | avg_prec | brier | lift@10% | lift@1% |
|---|---|---|---|---|---|---|---|---|
| vol + liquidation + ews | 13 | 639,334 | 40,902 | 0.8394 | 0.3994 | 0.04774 | 5.12 | 11.92 |
| + levels | 21 | 639,334 | 40,902 | 0.8389 | 0.4009 | 0.04766 | 5.12 | 11.99 |

| step | ΔAUC | lo95 | hi95 | verdict |
|---|---|---|---|---|
| vol + liquidation + ews → + levels | −0.0006 | −0.0016 | +0.0004 | **no** |

(Purged walk-forward, 1,784 training bars purged at the fold boundaries, CI
bootstrapped over days. The common sample here is 656,608 bars against the
406,866 of the `3B` table earlier in this README, because this ladder requires no
`depth` or `basis` column — so the AUC *levels* are not comparable across the two
tables, only the steps within each.)

The coefficient table is the interesting part, and it is a worked example of why
a ladder exists at all. Four level features are individually significant with
day-clustered standard errors on 2,285 days:

| term | coef | se | z |
|---|---|---|---|
| `rv_1h` | +0.6753 | 0.0427 | +15.81 |
| `liq_turnover_1d` | +0.3347 | 0.0238 | +14.06 |
| `taker_var_2h` | −0.5065 | 0.0408 | −12.41 |
| **`lvl_closing_dn`** | **+0.1117** | 0.0143 | **+7.80** |
| **`lvl_mj_up_sig`** | **−0.1414** | 0.0454 | **−3.12** |
| **`lvl_dn_sig`** | **+0.0986** | 0.0336 | **+2.93** |
| **`lvl_air_sig`** | **−0.0709** | 0.0272 | **−2.61** |

`lvl_closing_dn` is the fourth strongest term in a 21-feature model at z = +7.80,
and the block it belongs to still subtracts out-of-sample AUC. Read on its own
that coefficient table would look like a discovery. It is the ordinary signature
of in-sample significance without out-of-sample value: `lvl_closing_dn` is
essentially trailing return divided by distance-to-floor, so it is a momentum
term, and `rv_1h` and `liq_turnover_1d` already carry everything it knows.

And the signs of the three that are not momentum run *against* the thesis:

- `lvl_dn_sig` **positive** — the **farther above** the nearest floor, the higher
  the cascade hazard. Sitting on a level is the safer state, not the dangerous one.
- `lvl_air_sig` **negative** — a **larger** air gap under the nearest small floor
  predicts a **lower** hazard, not the trapdoor the claim describes.
- `lvl_mj_up_sig` **negative** — further below the major level overhead, lower hazard.

Three independent signs, each the opposite of what "levels are where it breaks"
predicts, in a block whose net contribution is −0.0006 AUC.

### The honest limit: the discretionary half cannot be backtested here

None of the above tests your judgement. It tests whether *roundness* carries
cascade information, and finds it does not. Whether **you**, looking at macro and
positioning, can call the next shelf is a different question, and it cannot be
answered with this data for a reason that is structural rather than technical: a
level typed in today and applied to 2021 is a memory, not a forecast, and it will
backtest beautifully.

So `config/levels.yaml` requires an `as_of` on every entry, and a level is
invisible to every bar before it. An entry without one raises rather than
defaulting, because both available defaults are wrong in opposite directions —
"start of history" backtests hindsight, and "now" makes the level invisible in
research and live in production. The consequence is stated rather than hidden: a
ledger begun today has no track record, and acquires one only forward. That is
what the facility is for.

## Why the cascade dislocation is real, and why a series of them still is not a business

The two halves of this question have different answers, and keeping them apart is
most of the clarity available here. The dislocation is genuinely an inefficiency,
it is large, and there are good structural reasons it is not competed away. The
business built on it is still hard, for reasons that have nothing to do with
whether the inefficiency is real.

### The premium is paid for risk-bearing, not for information

Everyone can see open interest building. The data is free, the venues publish it
every five minutes, and this repo reads it with an API key nobody needed to pay
for. If the edge were informational it would already be gone, because the
marginal cost of acting on a public fact is zero and that is exactly the kind of
inefficiency that competition erases.

What the counterparty to a forced seller actually earns is a **liquidity**
premium: payment for holding inventory at the one moment nobody wants it. That
class of inefficiency is far more durable, because erasing it requires committing
capital that can be destroyed rather than merely learning something. The clearing
price of immediacy during a cascade is set by how much risk capital is standing
there in that second — and that quantity is small, privately owned, and already
fully allocated.

### The supply of immediacy contracts exactly when it is demanded

This is the part that makes the inefficiency structural rather than incidental,
and it falls out of the cascade model rather than being asserted. In the
full-sample fit, book depth enters with a **negative** coefficient:

```
depth_pct30d    -0.1911   se 0.0438   z = -4.36
```

Thin books predict cascades. Market makers widen and pull *before* the move, not
during it — which means the quantity that would arbitrage the dislocation is at
its smallest precisely when the dislocation is at its largest. The supply curve
for immediacy bends backward in stress. A spread of two thousand dollars between
venues is not evidence that nobody noticed; it is the honest price of immediacy
when almost no one is willing to supply it.

### And capturing it requires capital stranded in advance

Margin cannot be moved inside the trade. A BTC transfer between venues is
minutes and the dislocation is seconds, which is measured elsewhere in this repo
and is the reason the rails here are perp-hedged rather than inventory-moved. So
the trade is only available to capital that was *already* sitting on both legs
before the event started. That means funding inventory on every venue, every day
of the year, to harvest the handful of days it pays. The carry on that stranded
capital is the fee the market charges for the edge, and it is why the edge
survives: standing there is not free.

### Why the series does not compound

Everything above says the gross inefficiency is real. None of it says the net is.
Four measured reasons, in rising order of how much they matter:

**It is one event, repeatedly.** The six-month cross-venue result in this repo
took **94.7% of gross profit from a single day**. The severe cascade label fires
on 0.517% of bars — 276 event days in 1,966 — and the ones large enough to matter
run about five a year. The P&L is a long-gamma position with a continuous carry
cost, so the Sharpe is decided by how cheaply you can wait, not by how well you
trade the event.

**The competitor count is rising, and here it can actually be counted.** On-chain
liquidations are the one version of this trade with a public participant list, and
the trend is unambiguous:

| day | debt liquidated | liquidator revenue | distinct liquidators |
|---|---|---|---|
| 2024-08-05 | $205,740,486 | $9,973,832 | **17** |
| 2026-12-04 | $205,324,801 | $9,313,178 | **94** |

The same prize, 5.5× the bidders, revenue slightly *lower*. That is competitive
decay measured rather than feared, and there is no reason the cross-venue version
is exempt — it just has no public participant list to prove it with.

**Winning is not the same as earning.** In the October 2025 cascade, the largest
liquidation event on record, **9 of 28 liquidators paid more in gas than they
earned in bonus**. The worst won 122 events for −$46,912. Every one of them won
their auctions. That is the winner's curse operating on a public prize, and it is
what a crowded version of this trade looks like from the inside.

**The exit and the entry are the same random variable.** This is the one that
actually settles it. The bonus is paid in collateral that has to be sold, and it
has to be sold into the cascade that created the opportunity:

| scenario | net | margin |
|---|---|---|
| textbook, no competition, no slippage | $7,008,282 | 93.6% |
| win all, bid half the bonus away | $3,262,592 | 43.6% |
| win 25%, bid 70% away, 100bps exit slippage | $62,442 | 3.7% |
| win 25%, bid 70% away, 300bps exit slippage | **−$592,593** | negative |

Breakeven exit slippage is about **120bps**. Three hundred basis points of
slippage on a forced sale during the worst hour in the asset's history is not a
pessimistic assumption, it is a normal one. The thing that makes the prize large
is the thing that makes the exit expensive, and no amount of prediction separates
them, because they are the same event. A strategy whose edge and whose cost are
driven by one variable does not diversify across repetitions — running it a
hundred times does not make it safer, it makes it the same bet a hundred times.

So: gross inefficiency, real and large. Net edge, decided by latency (~130ms
breakeven in this repo's own measurement) and fee tier — neither of which is
about cascade prediction at all.

### What the prediction model is actually for

Given the above, the model's contribution is not alpha. It is a **deployment
gate**, and its value is in the denominator rather than the numerator. On the
severe label the top 1% of predicted bars carry **28.3×** the base rate — a 14.6%
hit rate against 0.517% unconditional. That does not let you trade the cascade
better. It lets you fund the apparatus for roughly four days instead of 365,
which is the entire difference between a negative-carry lottery ticket and
something worth running.

The same logic says where discretion belongs, and it is not where the claim put
it. A hand-entered level has to beat trailing volatility on AUC to earn a place in
the hazard model, and the test above says roundness does not. But the deployment
decision is a handful of calls a year, made on macro state, with no need to beat
anything on AUC — and a human read of "this is the one that matters" is plausibly
additive there in a way that cannot be measured retroactively and therefore has
to be logged forward. That is what the `as_of` ledger is for, and it is the only
form in which this particular intuition can ever earn a track record.

## The deployment gate: what the model is actually worth, in bps

> **Superseded by measurement — read this first.** Everything in this section prices the gate
> against an *assumed* 71.6bps capture per episode, carried over from a one-day event study. That
> number was then measured properly over all 79 episodes, and it is wrong by roughly 2.6×: real
> capture is 27.58bps mean, 1.66bps median. The "FUND, 23bps of margin" verdict below does not
> survive. Worse, the gate's own premise does not survive either — capture is *negatively*
> correlated with the model's score. See **[The measurement, and why the gate
> dies](#the-measurement-and-why-the-gate-dies)** at the end. The section is kept as written
> because the way it failed is the useful part.


The cascade model's only honest output is not a trade, it is a funding decision. The arb needs
capital parked on two venues with the latency apparatus live, and that costs money every day it
waits whether or not a dislocation arrives. `python -m cli gate` turns the score into an
arm/stand-down schedule and asks one question:

> **How wide does one captured dislocation have to be to pay for the days you sat armed waiting
> for it?**

That is a breakeven, not a forecast. There is no `capture_bps` input anywhere in `signal/gate.py` —
the width you actually capture net of exit slippage is the number this repo has repeatedly found to
be both decisive and unknowable in advance, so the gate reports the hurdle and you compare it to
what you are willing to defend. The two costs that *are* knowable are arguments with no defaults
(CONTRACT 16): carry per armed day, and the cost of one arm-and-disarm cycle.

### The numbers used, and where each comes from

| parameter | value | source |
|---|---|---|
| arm/disarm cycle | **6.47 bps** | `core.fees.rebalance_bps($1M, rail="perp_hedge")` |
| carry per armed day | **3.0 bps** | perp funding at its long-run average, 0.01%/8h |
| hurdle: what a caught episode nets | **71.6 bps** | the CRISIS row above — 697 attempts at +9.96bps = $7,160 — against $1M parked |

The hurdle is the weakest link in the chain: it is one day's event study divided by an assumed
parked notional. It is stated as an argument for exactly that reason.

### The first answer was that the gate makes things worse, and the reason mattered

Priced against the label the model was trained on — a 0.5% move in any minute of the next hour —
gating is **5× worse** than standing armed all year: 15bps per caught episode against 3bps.

The reason is in the episode count. That label fires on **2,483 de-clustered episodes in 2,220
days — more than one per day.** Nothing that common is worth a funding decision; there is no
calendar to be selective about. `lift@1% = 28.3` is a statement about ranking *bars*, not about
episodes being scarce, and conflating the two is the mistake the gate exists to catch.

And 95% of the gated cost was not carry at all (221bps) but **churn** — 631 arm/disarm cycles at
6.47bps each. The binding constraint was never the carry I built the module around.

### The score does generalise to the rare events, which is the good news

The score was fit on the 0.5% label, but it ranks rarer events at least as well — so the economics
can be re-priced against the events that are actually worth money without refitting anything:

| event | episodes | days per episode | AUC | lift@1% |
|---|---|---|---|---|
| 0.5% / 60min | 2,483 | 0.9 | 0.839 | 11.9 |
| **2% / 60min** | **79** | **28.1** | **0.851** | **23.2** |
| 3% / 60min | 29 | 76.5 | 0.812 | 27.8 |
| 5% / 60min | 5 | 444.0 | 0.852 | 25.0 |

### Holding the arm longer is what rescues it

Churn dominates, so the fix is to stop churning. Minimum dwell is the lever, and it is also the
realistic one — nobody unwinds a two-venue book every three hours. Carry 3bps/day, arm 6.47bps:

| event | min dwell | duty | arms | coverage | carry bps | churn bps | **gated breakeven** | always armed | oracle | relief |
|---|---|---|---|---|---|---|---|---|---|---|
| 2% / 60min | 1 hour | 1.40% | 254 | 13.9% | 93 | 1,643 | **158** | 84 | 34 | 0.53× |
| 2% / 60min | 6 hours | 2.98% | 185 | 20.3% | 199 | 1,197 | **87** | 84 | 26 | 0.97× |
| 2% / 60min | 1 day | 7.12% | 149 | 34.2% | 474 | 964 | **53** | 84 | 26 | 1.58× |
| 2% / 60min | 3 days | 15.70% | 115 | 44.3% | 1,045 | 744 | **51** | 84 | 25 | 1.65× |
| **2% / 60min** | **1 week** | **23.52%** | **75** | **53.2%** | **1,566** | **485** | **49** | **84** | **27** | **1.73×** |
| 3% / 60min | 1 day | 5.71% | 118 | 34.5% | 380 | 763 | 114 | 230 | 72 | 2.01× |
| 3% / 60min | 1 week | 17.48% | 56 | 37.9% | 1,164 | 362 | 139 | 230 | 112 | 1.66× |

**The only configuration that clears the hurdle is the 2% event held for a day or more.** At a
one-week dwell the gate is funded 522 of 2,220 days, arms 75 times, catches 42 of 79 episodes, and
needs **49bps per caught episode against a 71.6bps hurdle** — 23bps of margin. In dollars, an
episode worth $7,160 supports **$1.47M of parked notional gated against $0.85M always armed**.

### What the 28× lift is actually worth: 1.73×

This is the sentence worth keeping. A lift@1% of 23 at the 2% event becomes a **1.73× reduction in
the capture one episode must deliver.** The other order of magnitude is eaten by the four frictions,
each measured above rather than assumed: capital cannot arm instantly (warmup), cannot disarm
instantly (dwell), is billed on elapsed time rather than rows, and above all the threshold is not
known in advance.

### Three things that keep this honest, and one that nearly did not

**The threshold is chosen forward, and mostly fails to choose.** Each fold is armed at a quantile
picked by pricing candidates on the trailing 120 days of already-seen predictions. At the 2% event
that window usually holds fewer than three episodes, so **77 of 149 folds fall back to the default
q=0.99.** The adaptive threshold therefore adds almost nothing: a fixed q=0.99 scores 43bps with
hindsight against the walk-forward's 49bps. The hindsight gap of +22bps is small here only because
the selection barely operates — at the 1-hour dwell, where it does operate, the gap is +124bps,
larger than the entire hurdle.

**42 caught episodes is the whole sample.** Every number in the fundable row rests on 42 events
across six years. The confidence intervals this repo insists on elsewhere are not computable on
that, and no amount of bootstrap would fix it — it is a sample-size problem, not an inference one.

**Coverage is 53%.** The fundable schedule misses half the episodes. It is not a sniper that sits
dark and wakes for the one day; it is "be funded about a quarter of the time, in the right quarter."

**The fold-boundary artifact nearly produced the wrong conclusion.** The first version restarted the
arm/stand-down machine at each fold, charging a false arm/disarm cycle at all 149 boundaries. With
churn turning out to be 95% of the cost, that artifact was large enough to dominate the quantity it
was being compared against — my own conservatism manufacturing the negative result. The state
machine now runs once over the whole history with a per-bar threshold, because there are no fold
boundaries in live trading. CONTRACT 19.

### Where the hand ledger sits

The level features lost four independent tests as model inputs, so they are not model inputs. They
survive as a **veto on arming**, which is the one position where a failed belief cannot do damage:
a veto never touches the score, so it cannot manufacture a signal. All it can do is cut carry (good)
and lose episodes (bad), and the gate counts both. CONTRACT 22.

`config/levels.yaml` is empty, so the veto is currently the identity function and the gate says so
in its own output (`hand veto INERT`). That is not a limitation to be worked around — it is the
whole design. A level carries the `as_of` at which you decided it, is invisible to every bar before
that, and so a ledger begun today scores nothing on history and accrues a record only forward. The
alternative is a backtest of hindsight, and there is no safe default (CONTRACT 17).

So the honest closing position on the discretionary overlay: as a predictor it is measurably wrong,
in the direction opposite the thesis. As a veto on a funding decision that already clears its hurdle
by only 23bps, it has somewhere real to be useful — a judgment that this particular setup is not
worth the week of carry needs to be right only occasionally to pay, and it can be tested, forward,
from the day the first line goes into that file.


## The measurement, and why the gate dies

Plain version first. The gate was a switch: stand down most of the time, arm when the model says a
cascade is coming, and only pay for parked capital on the days you are armed. To decide whether that
switch is worth building, you need one number — **how much money does one cascade actually hand
you?** The section above used 71.6bps for that, from a single day's event study. So I measured it
instead: every one of the 79 two-percent episodes, run through the repo's own fills engine, real
tapes, real fees, real latency.

Three things came back, and the third one kills the idea.

### One: the money is a tenth of what was assumed

| | assumed | measured |
|---|---|---|
| capture per episode | 71.6 bps | **27.58 bps mean, 1.66 bps median** |
| episodes that lose money | — | **40%** (31 of 78) |
| 95% CI on the mean | — | 13.2 to 45.0 bps |

The mean survives only because of a very fat tail: **the top 3 episodes are 47% of all the money,
the top 10 are 82%.** Drop the top three and the mean falls to 15.32bps. The median episode pays
1.66bps, which is less than one day of carry. This is not a strategy with a hundred small wins; it
is three days in six years, and you cannot know in advance which three.

### Two: the first measurement was off by 22×, and the anchor was why

Measured from the episode's label bar, capture over the next hour was 1.32bps. Over two hours it was
28.90bps. That 22× gap looked like a bug and was instead a property of the label.

The label at bar `t` fires because a 2% move happens somewhere in the *next* 60 minutes. For a move
at bar `m`, every bar from `m-12` to `m-1` is therefore positive — and declustering keeps the
earliest one. So the episode timestamp lands **exactly 60 minutes before the move, on all 78
episodes**, 25th percentile through maximum. A one-hour window from the label bar stops precisely
where the money starts.

| capture window anchored on | mean | median | % negative |
|---|---|---|---|
| label bar + 60 min | 1.32 | 0.00 | 49% |
| label bar + 120 min | 28.90 | 2.40 | 40% |
| **move bar + 60 min** | **27.58** | **1.66** | **40%** |
| move bar + 120 min | 32.02 | 1.78 | 40% |
| whole dumped bracket (−30, +240) | 33.84 | 3.22 | 40% |

Both anchors agree once you line them up: `label+120` covers `move+60`. CONTRACT 24. This also means
an episode only pays if you were armed **at the move bar** — an hour of carry after the label bar —
which is how the net table below scores it.

### Three: the score is anti-correlated with the payoff

This is the one that ends it. The model predicts cascades well — AUC 0.851, lift@1% 23.2 at the 2%
event. But cascade probability and arb capture point in *opposite* directions:

**Spearman rank correlation, score vs capture: −0.310 (n=78, p=0.006).**

| score quartile | n | mean bps | median bps | total bps | % negative |
|---|---|---|---|---|---|
| lowest score | 20 | 39.84 | 10.13 | 797 | 30% |
| 2nd | 19 | 43.55 | 3.91 | 827 | 26% |
| 3rd | 19 | 4.99 | 0.49 | 95 | 42% |
| **highest score** | 20 | 21.61 | **−0.40** | 432 | **60%** |

The column is supposed to climb. It falls. Four of the five most valuable episodes sit in the bottom
half of the score; two are below the 8th percentile.

| the 5 episodes that are 63% of the money | capture bps | score pctile |
|---|---|---|
| 2021-05-19 11:45 | 389 | 100% |
| 2023-10-23 21:40 | 335 | 38% |
| 2021-12-04 03:55 | 278 | 49% |
| 2023-08-17 20:40 | 205 | 8% |
| 2023-10-16 12:25 | 140 | 5% |

The mechanism is not mysterious, and in hindsight it is obvious. The score is built from realised
vol, liquidation turnover and taker imbalance — **exactly the conditions under which market makers
have already widened and venues are being watched.** A dislocation needs someone to be caught out.
The score fires hardest when nobody is. The money is in the moves that were not priced, and a
predictor of priced moves is close to a contra-indicator for them. CONTRACT 25.

### The net, with nothing assumed

Caught capture minus carry minus churn, measured capture, armed-at-the-move-bar scoring, no hurdle
anywhere:

| dwell | duty | arms | caught | caught bps | missed bps | carry | churn | **net** |
|---|---|---|---|---|---|---|---|---|
| 1 hour | 1.4% | 254 | 17/78 | 119 | 2,033 | 93 | 1,643 | **−1,618** |
| 6 hours | 3.0% | 185 | 19/78 | 120 | 2,031 | 199 | 1,197 | **−1,275** |
| 1 day | 7.1% | 149 | 29/78 | 183 | 1,968 | 474 | 964 | **−1,255** |
| 1 week | 23.5% | 75 | 43/78 | 183 | 1,968 | 1,566 | 485 | **−1,869** |
| always armed | 100% | 1 | 78/78 | 2,151 | 0 | 6,858 | 6 | **−4,713** |

Read the 1-week row. It catches **43 of 78 episodes and collects 183 of 2,151bps** — over half the
events, under a tenth of the money, which is the anti-correlation showing up as cash. Every
configuration loses. Standing permanently armed loses most, because carry on 2,286 days is 6,858bps
and the whole opportunity is 2,151bps. **There is no dwell, threshold or fee tier that fixes a
negative correlation**, and that is a stronger conclusion than a near miss would have been: a near
miss invites tuning, this does not.

### What the basis filter cost, which is its own lesson

Without requiring a genuine 3σ deviation, the scan found **46,578 attempts** and $24,033 of apparent
P&L. Requiring it leaves **1,570 attempts** and $12,541. Mean capture per episode barely moves
(0.96 → 1.30bps on the label anchor), so 97% of the "opportunities" were the permanent 4.85bps
Bybit–Binance perp basis being harvested over and over, at full taker fees, on a gap that never
closes. That is `min_z` in `select_candidates` now, with a test. CONTRACT 23.

### What is actually left

The dislocation is real and was never in doubt — the repo measures it directly. What died is the
*prediction* route to it: the claim that a cascade-probability model lets you fund the strategy only
on the days it pays. It does not, because the days it flags are not the days that pay.

Two routes remain untested and are not ruled out by anything above:

- **Latency without prediction.** Stay armed permanently, and get the per-episode capture above the
  carry by being faster rather than by being arm selective. The repo's own latency work puts the
  breakeven at ~130ms and the fee tier decides it. That is an infrastructure bet, and the numbers
  above say it is the only version of this that can work.
- **A score built on the payoff, not the event.** Fit on measured capture per bar rather than on a
  move-size label. That is a different model with a different target, and the 78-episode sample is
  far too small to fit it — which is itself the finding, not a to-do.

The hand-level ledger stays exactly where it was put: a veto on arming, inert until a line is
entered with an `as_of`. Nothing above changes that, because nothing above gave it a reason to move.

## Pricing the latency-only route

Plain version. The gate is dead, so take the prediction out entirely: park the money on both
venues permanently, take every genuine dislocation, and clear the cost of parking by being **fast**
rather than by being clever about when to show up. That turns the whole thing into one question with
a price attached — **how fast do you have to be before this pays?**

Answer: **somewhere between 100 and 200 ms of round trip, and which side of that line you land on is
decided by the funding regime, not by the signal.** Below ~50ms it clears comfortably in every
assumption I tried. At 800ms you are not running an arbitrage at all.

### First, a correction to my own number

The gate section above charged carry at **3.00 bps/day**, sourced as "perp funding at its long-run
average". The magnitude was a good guess — measured mean funding on this panel is **+2.98 bps/day**.
**The sign was wrong.**

To take a dislocation you must be able to sell instantly on the rich venue and buy instantly on the
cheap one, so you park USD *and* BTC on both. That parked BTC is long delta you did not ask for, and
hedging it means **shorting a perp** — which *receives* funding on the **86.2%** of bars where
funding is positive. The hedge is a credit, not a charge.

| year | BTC share of book | funding bps/day | earned on the book |
|---|---|---|---|
| 2020 | 26.3% | +4.30 | +1.31 |
| 2021 | 52.6% | +8.39 | +4.53 |
| 2022 | 39.2% | +1.14 | +0.47 |
| 2023 | 40.5% | +2.15 | +0.91 |
| 2024 | 60.6% | +3.27 | +2.01 |
| 2025 | 70.7% | +1.40 | +1.00 |
| 2026 | 63.5% | +0.93 | +0.59 |
| **all 2,286 days** | **52.9%** | **+2.98** | **+1.58** |

Net carry is `risk-free opportunity cost on the whole book − funding earned on the BTC share`:

| funding regime | rf 0% | rf 2% | rf 4% | rf 5% |
|---|---|---|---|---|
| full-history mean | +1.58 | +1.03 | **+0.49** | +0.21 |
| full-history median | +1.26 | +0.71 | +0.16 | −0.11 |
| 2026 so far | +0.59 | +0.05 | −0.50 | −0.78 |
| **unhedged** | 0.00 | −0.55 | −1.10 | −1.37 |

Positive means the book *earns*. So carry runs from a 1.58bps/day credit to a 1.37bps/day cost, and
only the unhedged book reaches the bottom of that range. Charging a flat −3.00 put **6,858 bps of
phantom cost against a 2,151 bps opportunity** — it buried the always-armed row hardest, which is
precisely the row that matters here. CONTRACT 26.

### The sweep: capture against round-trip latency

All 78 episodes, VIP fees, 3σ deviation filter, `grid_ms=50`, cooldown scaled at 2× the round trip
because you cannot fire again before you know the last attempt landed:

| round trip | total bps | mean | median | % neg | **bps / armed day** | fill % | legged % |
|---|---|---|---|---|---|---|---|
| 10 ms | 16,762 | 217.69 | 7.08 | 36% | **7.33** | 67% | 32% |
| 25 ms | 15,898 | 206.47 | 4.89 | 39% | **6.95** | 63% | 34% |
| 50 ms | 6,842 | 88.86 | 1.02 | 42% | **2.99** | 48% | 42% |
| 100 ms | 2,149 | 27.91 | −0.14 | 53% | **0.94** | 25% | 51% |
| 200 ms | 768 | 9.98 | −0.31 | 58% | **0.34** | 15% | 51% |
| 400 ms | 263 | 3.42 | −0.37 | 68% | **0.12** | 9% | 50% |
| 800 ms | 30 | 0.39 | −0.75 | 71% | **0.01** | 5% | 53% |

**It is a fill-rate trade, not a better-price trade.** Decomposed against the 800ms rung:

| round trip | attempts | bps per attempt | **bps per completed round trip** | total |
|---|---|---|---|---|
| 10 ms | ×8.8 | ×63.2 | **1.10** | ×557 |
| 50 ms | ×5.1 | ×44.5 | **1.08** | ×228 |
| 100 ms | ×3.1 | ×23.1 | **1.10** | ×71 |
| 400 ms | ×1.4 | ×6.4 | **0.84** | ×8.8 |
| 800 ms | ×1.0 | ×1.0 | **0.21** | ×1.0 |

A completed round trip is worth ~1.10bps of parked notional whether you took 10ms or 100ms to get
there. What latency buys is **whether the fill happens at all** — 67% down to 5.5%, with the
shortfall turning into legged trades you have to unwind. Speed does not make the edge richer; it
decides whether you are in it. CONTRACT 27.

### Does it clear

Capture per armed day plus signed carry, bps of the whole parked book:

| carry regime | vip 50ms | vip 200ms | vip 800ms | prop 50ms | prop 200ms | prop 800ms |
|---|---|---|---|---|---|---|
| hedged, full-history funding, rf 4% | **+3.48** | +0.83 | +0.50 | **+2.99** | +0.71 | +0.47 |
| hedged, full-history median, rf 4% | **+3.15** | +0.50 | +0.17 | **+2.66** | +0.38 | +0.14 |
| hedged, 2026 funding, rf 4% | **+2.49** | −0.16 | −0.49 | **+2.00** | −0.28 | −0.52 |
| hedged, 2026 funding, rf 5% | **+2.21** | −0.44 | −0.77 | **+1.72** | −0.56 | −0.80 |
| unhedged, rf 4% | **+1.89** | −0.76 | −1.09 | **+1.40** | −0.88 | −1.12 |

At **50ms it clears in every regime**, worst case +1.40bps/day — about **5.1%/yr** on parked
notional, best case +3.48bps/day or **12.7%/yr**. At **200ms it is a coin toss on the funding
regime.** At 800ms the arb contributes 0.01bps/day and every positive cell is just the funding
credit: that configuration is a cash-and-carry basis trade wearing an arbitrage costume, and
`signal/basis.py` already prices that at 5.2% annualized without any of this machinery.

**The breakeven is ~100–200ms, which independently reproduces the ~130ms the colocation study got
from a single day's tape.** Two measurements, different data, same answer — that is the one piece of
corroboration in this whole file.

### What would still stop it

**Concentration, unchanged and unfixed.** At vip/50ms the top episode is 20% of the total, the top
3 are 47%, the top 10 are 82%, and **32 of 77 episodes lose money**. Bootstrapped over episodes the
95% CI on bps/armed day is **+1.39 to +4.92** — positive throughout, which is more than the gate
ever managed, but it is 78 events in six years and a bad draw of the big three is most of a year's
return.

**The quiet days are not measured, and are not free.** Every per-day number above divides capture
from 71 cached cascade days by all 2,286 days you must stay armed, i.e. assumes the other 2,215
contribute exactly zero. That is not a conservative floor: on the cascade days themselves, the hours
*outside* the episode window run **median −1.10bps and lose on 67% of days**, adding +379bps in
total only on the strength of a few winners. Quiet days plausibly sit near zero and can subtract.
Closing this needs 2,286 days of trade tape, and until it is closed the verdict above is conditional
on it. CONTRACT 28.

**The fast rungs are an upper bound.** `grid_ms=50` floors landing resolution, so 10ms and 25ms are
not separable from each other (identical attempt counts, flat capture) and the sub-50ms numbers
should be read as "the curve has flattened here", not as measurements. The earlier 2,151bps headline
was itself taken at `grid_ms=100` and is therefore a 100ms number — which is exactly where this
sweep reproduces it, at 2,149bps. That coincidence is the sweep's internal consistency check.

**And the thing the repo has said from the start.** The friction *was* the edge: dislocations reach
20bps+ because retail fees and slow settlement keep arbitrageurs out. This result does not
contradict that — it quantifies it. You need VIP or prop fees *and* a sub-100ms stack to be on the
inside of that barrier, which is a capital and infrastructure commitment, not a signal. There is no
model in this version of the strategy at all, which is the honest shape of the finding: six years of
cascade-prediction work, and what survives is "be fast, stay hedged, and collect funding while you
wait."

## Job B: does it still work in today's market?

Plain version. Everything above is a six-year average, and six-year averages hide the question you
actually care about: **does this work now?** The 2% label leaves only 16 episodes in 2024–2026, far
too few to say. So I dropped the move threshold to 1%, which gives 102 recent episodes — and, so the
comparison means anything, **re-pulled and re-measured the earlier era at the same 1% threshold.**
Comparing a 1% recent number against a 2% historical one would have smuggled my own choice of
threshold into the answer. 263 extra venue-day tapes, 0 skipped, 471 of 483 episodes measured.

**The answer: the edge has decayed by about 4×, and what's left is roughly the risk-free rate.**

### Capture per armed day, same label in both eras

| round trip | pre-2024 (1,217 days) | 2024+ (1,069 days) | ratio |
|---|---|---|---|
| 50 ms | 6.05 | **1.48** | **0.24×** |
| 100 ms | 1.75 | **0.30** | 0.17× |
| 200 ms | 0.56 | **0.06** | 0.10× |

Per year at 50ms, which shows the shape better than two buckets:

| year | episodes | total bps | median | % negative | bps/armed day |
|---|---|---|---|---|---|
| 2020 | 31 | 234 | 0.08 | 42% | 1.92 |
| 2021 | 191 | 4,326 | −0.03 | 53% | **11.85** |
| 2022 | 109 | −685 | −3.39 | **96%** | **−1.88** |
| 2023 | 50 | 3,489 | 7.89 | 18% | **9.56** |
| 2024 | 43 | 1,074 | 3.57 | 19% | 2.94 |
| 2025 | 23 | 181 | 0.46 | 22% | **0.49** |
| 2026 | 24 | 324 | 0.00 | 4% | **0.96** |

2021 and 2023 are the business. 2022 lost money on **96% of its 109 episodes**. And the decay
continues *inside* the recent era — 2024 is 2.94, then 0.49 and 0.96.

### The recent regime is better, and smaller

This is the one genuinely encouraging thing in here, so it is worth stating precisely. At 50ms:

| | pre-2024 | 2024+ |
|---|---|---|
| episodes that lose | **60%** | **16%** |
| median episode | −0.20 bps | **+0.83 bps** |
| fill rate | 36% | **58%** |

Deeper books mean that when a genuine 3σ dislocation does show up, you can now actually get both
legs. The opportunities are **fewer, better and more reliable** — just not numerous enough to pay
for the capital. Bootstrapped over episodes, 2024+ at 50ms gives a capture CI of **+0.80 to +2.29
bps/day**, positive throughout, which the full-history figure never managed this cleanly.

### 2025–2026 alone, which is the number to decide on

47 episodes over 703 days, 50ms round trip, capture **0.72 bps/day** (CI +0.20 to +1.37):

| carry regime | net bps/day | annualized | |
|---|---|---|---|
| hedged, full-history funding, rf 4% | +1.20 | **+4.4%/yr** | clears |
| hedged, 2026 funding, rf 4% | +0.11 | **+0.4%/yr** | clears, barely |
| unhedged, rf 4% | −0.38 | **−1.4%/yr** | loses |

At 100ms the same cut is +2.3%, −1.7%, −3.5% — only the most generous carry assumption survives.

**So the verdict is: it clears, and it clears by approximately nothing.** The best honest case is
+4.4%/yr on parked notional, and that leans on crediting a funding average well above what 2026
actually paid. A 4% risk-free rate is available with no exchange counterparty risk, no colocation
spend and no operational burden. Pre-2024 this was a real business (6.05 bps/day at 50ms, ~22%/yr);
today it is a sub-100ms infrastructure commitment to earn roughly T-bills, with FTX-shaped tail risk
attached. CONTRACT 29.

This is the same conclusion the repo reached on page one by a different route — **the friction was
the edge.** Spreads compressed as the barrier came down. We can now put a date and a number on it:
the barrier came down somewhere around 2024, and it cost about 4× the capture.

---

## Four years of Aave liquidations: the edge that didn't decay

The cross-venue arb above decayed because the spread compressed — the gross
opportunity itself got smaller. The obvious next question was whether the Aave
liquidation edge went the same way, so the V3 Ethereum history got pulled in
full: **35,134 liquidations, 2023-01-30 to 2026-12-07**, 41 of 41 block chunks
with no holes, $2.78B of debt repaid and $136.5M of gross bonus.

**An Aave bonus cannot decay the way a spread does**, and that reframes the
whole measurement. The bonus is a governance parameter, not a market price. Read
at each year's own median block — 2023's config for 2023's events, not today's —
it is identical throughout: bonus 0.05, liquidator 0.045, protocol fee 0.10. So
revenue over debt is flat by construction (473, 487, 505, 483 bps) and carries no
information about competition. The only place competition can show up is the
**priority fee**: the winner of a liquidation is whoever pays most to go first,
and that payment goes to a validator. Hence gas receipts for all 23,884 distinct
transactions, not just the event log.

### Two bugs that each gave a confident wrong answer

Worth recording because both were invisible in the output.

Binance switched `open_time` in its bulk klines files from milliseconds to
microseconds partway through 2025, and the two are distinguishable only by
magnitude. The loader sniffed the unit **once over the concatenated history**, so
a single microsecond month pushed the maximum over 1e15, every row was parsed as
microseconds, and all the millisecond months landed in **January 1970**. The
series still returned, still had a plausible length, still covered today. It had
simply moved 2023 and 2024 somewhere no event date could join to — so `eth_px`
was empty for those years, gas cost exactly **$0**, the earliest liquidators
showed **100.0%** margins, and the gas share of gross read:

    0.0%  ->  0.0%  ->  3.7%  ->  2.8%

which reads cleanly as "competition arrived in 2025". It is a timestamp unit.
Sniffing per file turned 671 garbage days into 1,461 real ones.

Second: the monthly archive only publishes a month once it is over, so it lags by
up to five weeks. That tail was **43% of all 2026 events** — the single year the
question turns on — all unpriced. Now backfilled from the daily files, with the
completeness check measured against *today* rather than the series' own last day,
because a series that just stops short looks perfectly continuous when you only
look for holes between its first and last entry.

A missing price in this module does not read as missing. It reads as free.

### On correct prices, the cost share falls

| year | events | debt $ | gross $ | gross bps | gas $ | gas/gross | net bps |
|---|---|---|---|---|---|---|---|
| 2023 | 468 | 15.2M | 0.72M | 473 | 30k | **4.2%** | 453 |
| 2024 | 5,029 | 449.1M | 21.9M | 487 | 1.11M | **5.1%** | 462 |
| 2025 | 12,261 | 923.0M | 46.6M | 505 | 1.71M | **3.7%** | 486 |
| 2026 | 16,655 | 1,394.4M | 67.3M | 483 | 1.68M | **2.5%** | 471 |

Every measure of pressure rose at the same time: liquidators **39 → 57 → 152 →
537**, events up 36×, gross up 94×, HHI **2,708 → 844** (concentrated to
dispersed). More money, 14× more competitors, and a *lower* cost share. That is
not the shape of an edge being competed away.

### But competition did intensify — about 7×

The dollar share hides it. Taking each year's 10th-percentile liquidation gas
price as the ambient level, the median multiple of ambient that a liquidator
actually pays:

| year | ambient gwei | median priority multiple | on above-median-value events |
|---|---|---|---|
| 2023 | 10.28 | 3.10× | 4.4× |
| 2024 | 4.45 | 6.52× | 13.4× |
| 2025 | 0.42 | 12.80× | 21.4× |
| 2026 | **0.18** | **23.04×** | **36.6×** |

Liquidators bid roughly **7× harder** than in 2023, and about 8× harder on the
events worth having. The ambient level just fell faster — **57×**, from 10.28 to
0.18 gwei, as the L2 migration drained demand for mainnet blockspace.

### So the edge is levered, not durable

Hold each event's own priority multiple and put it back on 2023 blockspace:

| year | gas/gross actual | gas/gross at 2023 ambient | events losing money (actual → counterfactual) |
|---|---|---|---|
| 2024 | 5.1% | 11.8% | 21.0% → 48.9% |
| 2025 | 3.7% | **90.7%** | 20.8% → 63.4% |
| 2026 | 2.5% | **139.5%** | 13.9% → 62.2% |

At 2023 gas prices, 2026's bidding costs **more than the entire gross bonus**.
This business is long cheap Ethereum blockspace. A base-fee reversion ends it at
current bidding intensity without the bonus, the volume, or the entrant count
changing at all. Quote these margins with the ambient gas assumption attached or
they mean nothing.

### Scale is what fixes the economics, and it is rationed

| lifetime wins | liquidators | revenue $ | median margin | net-negative |
|---|---|---|---|---|
| 1 | 196 | 0.32M | 51.7% | **42%** (82/196) |
| 2–9 | 262 | 3.57M | 93.4% | 26% (67/262) |
| 10–49 | 159 | 12.3M | 97.7% | 11% (18/159) |
| 50+ | 104 | 120.2M | 98.5% | **5%** (5/104) |

Bidding harder is not a substitute. Across the 104 liquidators with 50+ wins the
priority multiple correlates **−0.281** with margin and only **+0.165** with
revenue per event — the aggressive bidders are the marginal players. And
persistence is brutal: of 721 liquidators, **one** was active in all four years,
seven in three, while 666 appear in a single year with a median of four wins
each. The 9-of-28 loser count from the October 2025 cascade window turns out not
to have been a cascade-day artifact; it is the ordinary state of the tail.

`0x1f2f10d1..f387` is what bid-away looks like with a face: **2,345 wins, $2.48M
gross, $2.18M of gas, a 12.1% margin.**

### What this measurement cannot see

None of these limits flatter the conclusion.

The log holds **winners only**. Every losing bidder's priority fee and every
reverted attempt is absent, so the measured cost share is a floor on the cost of
competing, not the cost of entry — the thing a new entrant would actually pay is
the thing that is missing.

A liquidator who pays a validator through an MEV bundle rather than a priority fee
does not show that payment in `effectiveGasPrice` at all. The largest earner here
took **$25.6M of gross on $9,395 of lifetime gas** across 984 wins, at 9× ambient
while peers paid 50–145×. Skill at position selection does not fully explain that,
and this measurement cannot resolve what does.

The ambient level is a proxy — the 10th percentile of liquidation gas prices, not
block base fees. And BALUSDT was delisted from Binance in April 2025, so
collateral in it is unpriced; 34,413 of 35,134 events carry a revenue figure.

---

## The directional trade: the signal works, pointed the other way

Everything above was an attempt to get paid for *predicting* a cascade. This is
what happens when you stop asking the signal to time a race and just ask which
way to lean.

### Shorting into a predicted cascade loses money

Not "doesn't work" — actively loses, and loses *more* the more confident the
model is:

| score percentile | 60m hold | 240m hold |
|---|---|---|
| 90th | −1.3 bps | −3.6 |
| 99th | −7.8 | −13.0 |
| 99.5th | **−28.8** (CI −53.4 to −7.4) | **−61.6** (CI −102.9 to −24.4) |

The reason is mechanical. The features are trailing — realized vol, liquidation
turnover, taker imbalance. A high score doesn't mean a cascade is *coming*, it
means one is *underway*. Short it and you're selling the bottom.

### So take the other side

Enter long when a trailing hourly drop is **first observed** — never at the
trough, which is only knowable afterwards and is not a strategy. Non-overlapping
entries, net of the 3.4 bps vip perp round trip:

| trigger | trades | days | capture | 95% CI | % up |
|---|---|---|---|---|---|
| drop ≤ −2% | 1,102 | 581 | +10.7 bps | +3.1 … +18.3 | 55% |
| drop ≤ −3% | 364 | 235 | +35.0 bps | +18.2 … +52.1 | 60% |
| drop ≤ −5% | 76 | 60 | **+155.4 bps** | +93.7 … +220.7 | 73% |

Monotone in the depth of the drop, which is what you'd expect if you're being
paid for supplying liquidity nobody else will.

### Why it works — and this closes the loop

The gate died because market makers aren't forecasting the cascade, they're
**withdrawing** from it (see invariant 25: the score *anti*-correlates with arb
payoff at −0.310). Measured depth confirms exactly that at the entry bar:

| trigger | depth inside 0.2% | vs normal | 1-hour realized vol |
|---|---|---|---|
| all bars | $75.8M | 1.00× | 32% |
| drop ≤ −2% | $50.5M | 0.67× | 134% (4.1×) |
| drop ≤ −3% | $43.3M | 0.57× | 162% (5.0×) |
| drop ≤ −5% | **$22.9M** | **0.30×** | 386% (11.9×) |

**The reversal premium is the liquidity they stopped providing.** You cannot beat
a market maker to a dislocation — that was the arb, and it's gone. You can take
the other side of their absence an hour later. Same signal, opposite use, and the
only use that doesn't require you to be faster than anyone.

It also means the slippage ladder isn't optimistic: even in a 5% hourly crash
there's $22.9M inside 0.2% of mid and $116M inside 1%, so a modest clip pays far
less than the 25 bps rung used below.

### The model is not what makes this work

This is the uncomfortable part. Score *alone*, every threshold and horizon:

| rule | 60m | 120m | 240m |
|---|---|---|---|
| score top 10% | +1.3 | +2.2 | +4.6 |
| score top 1% | +7.8 | +4.8 | +3.4 |

**Every one of those CIs straddles zero.** Adding the score as a filter on top of
the price drop moves 60-minute capture from +10.7 to +14.4 bps, with heavily
overlapping intervals.

So the tradeable object is a one-line rule — `ret_1h <= -0.05` — and the
21-feature, purged-walk-forward, AUC-0.84 apparatus is at best a marginal filter
on it. Worth saying plainly: the modelling was not the edge. Any future claim
that it is has to beat the raw price rule head to head, which it does not.

### What kills it: frequency, not the drawdown

Robustness, all passed: survives 50 bps slippage (+102 bps where the −2% rule
dies at 25 bps), not one lucky day (best day 7% of total, top three 21%, median
day +148.7 bps over 61 days), and positive **every year** — 2020 through 2026:
+148, +145, +50, +188, +215, +461, +232 bps, with the recent years the best.

The loss tail is real but survivable at this threshold:

| | −3% / 60m | −5% / 60m |
|---|---|---|
| mean | +34 | +155 |
| median | +42 | +117 |
| 5th pct | −265 | −225 |
| **worst** | **−684** | **−495** |
| % up | 60% | 73% |
| win/loss | 1.11 | **1.76** |

A 1.76 win/loss at a 73% hit rate is the healthiest pair of numbers in this repo.

**And it fires about 13 times a year.** 78 trades in six years on BTC, only 14 of
them since 2024, with n=3 in 2025 and n=3 in 2026 — so the recent strength rests
on six trades, and no annualised return should be quoted from this until that
changes. Thirteen shots a year cannot compound a 1.76, however good it is.

The constraint is breadth, not accuracy. The liquidity withdrawal being
monetised here is not BTC-specific, so the same rule across the liquid perp
complex should multiply the shot count without touching the mechanism. That is
the next measurement, and it is a far better use of effort than another feature.

---

## Can you escape the crowding by changing chain? No.

Aave V3 emits the same `LiquidationCall` on every deployment, so the Ethereum
measurement runs anywhere. Six chains, each annualised by its own window:

| chain | window | events | liquidators | revenue $ | **ann. rev/liquidator** | median event |
|---|---|---|---|---|---|---|
| ethereum | 180d | 8,286 | 341 | 33,931,175 | **$201,774** | **$134** |
| base | 30d | 4,417 | 157 | 990,314 | $76,744 | $28 |
| polygon | 30d | 6,317 | 104 | 559,137 | $65,412 | $14 |
| avalanche | 30d | 1,991 | 68 | 227,947 | $40,785 | $8 |
| arbitrum | 180d | 6,931 | 201 | 1,086,145 | $10,958 | $25 |
| optimism | 180d | 6,087 | 113 | 80,846 | $1,451 | $0 |

**Ethereum pays 2.6× the next best chain per liquidator.** Optimism has three
times *fewer* competitors and 139× worse revenue per liquidator — 6,087
liquidations and $80,846 of total bonus across six months.

The median event is the number that matters: **$134 on Ethereum, $0–28
everywhere else.** An L2 liquidation with an eight-dollar gross bonus cannot pay
for a transaction on any chain. Most of the L2 "opportunity" is dust that exists
only because clearing it is nearly free.

Two corrections both *widen* Ethereum's lead: the 30-day windows are annualised
off Nov–Dec 2026, when ETH fell from $2,255 to $1,330, so base/polygon/avalanche
are measured over an unusually violent month; and gas is charged nowhere here,
which on an L2 is mostly the L1 data fee and would fall hardest on the dust.

**So crowding is a symptom, not the problem.** Those 341 liquidators aren't an
inefficiency to route around — they're a correct signal about where the money is.
Venue selection is not the lever; scale and access are. The avenue worth
exploring is a protocol whose liquidation is *not* a public gas auction — a Dutch
auction, or a non-EVM ordering model like Solana's — because that changes the
competitive structure rather than just the postcode.

## Options: the variance premium, scored

Deribit's DVOL index against the 30-day realized vol that followed, 2,048 days
from 2021-03, in annualised vol points.

**Selling crypto vol is paid:**

| | implied | realized | premium | % days positive | worst |
|---|---|---|---|---|---|
| BTC | 59.5 | 51.3 | **+8.2** | 71% | −45.3 |
| ETH | 73.5 | 69.1 | **+4.3** | 64% | −111.3 |

**And it roughly doubles after a cascade** — same −5% trigger as the reversal work:

| | all days | day after −5% | quiet |
|---|---|---|---|
| BTC | +8.2 | **+13.8** (79% positive) | +6.9 |
| ETH | +4.3 | +7.4 | +3.1 |

This is the reversal finding in a different instrument. Buying the crash pays
because *price* overshoots; selling the vol spike pays because *implied*
overshoots. Two markets, one mechanism, same trigger.

**The BTC–ETH vol spread is the best shape in this repo.** ETH implied minus BTC
implied, bucketed by its own 60-day z-score, 5-day forward change:

| spread z | days | spread | 5d change | % narrowed |
|---|---|---|---|---|
| ≤ −1.5 | 249 | +10.4 | **+0.93** | 58% |
| −1.5…−0.5 | 500 | +10.2 | +0.62 | 56% |
| \|z\| ≤ 0.5 | 571 | +13.1 | −0.03 | 55% |
| 0.5…1.5 | 438 | +17.5 | −0.62 | 58% |
| ≥ +1.5 | 226 | +21.3 | **−1.69** | **69%** |

Monotone across all five buckets, autocorrelation +0.971, z half-life 4.5 days.
It is the best *risk-adjusted* idea here for a structural reason, not a
statistical one: it is market-neutral in vol. A cascade reprices both legs, so
the −111-point tail that makes outright short vol lethal largely cancels — which
is the one thing the outright trade cannot do.

**What none of this establishes.** DVOL is an index, not an instrument.
Harvesting any of it means selling real straddles, with bid-ask on the wings,
margin, gamma and path dependency an index cannot show. A 1.7-point convergence
is not large next to crypto option spreads, so execution is the whole question. A
positive premium is a necessary condition, not a P&L — and nothing here justifies
a naked short, only defined-risk structures.

## The funded account: the one place where buying variance is correct

Everything else in this repo is a high-win-rate trade sized small. A funded prop
account inverts that, and the inversion is not a figure of speech — it falls out
of one formula.

The structure is a **knock-out call**. The evaluation fee is the premium. The
starting equity is the strike, because you are paid only on profits above it. And
the max-drawdown limit is a knock-out barrier. Once that is the description, the
question "how hard should I bet?" has an exact answer.

### The bound the firm is selling against

For an additive equity curve with per-trade drift `mu` and vol `sigma` under a
trailing drawdown limit `dd`, the expected total gross profit banked before the
barrier is hit is

    E = (sigma^2 / 2mu) * (exp(2*mu*dd / sigma^2) - 1)

which comes from a ladder argument: from any high-water mark, climbing `eps`
higher before drawing down `dd` is gambler's ruin, so the number of successive
advances is geometric. It is now in [`core/barrier.py`](core/barrier.py) with
tests, because it is the kind of result that gets re-derived wrong.

Three consequences, checked by Monte Carlo against the closed form:

| per-step drift | vol | `2·mu·dd/sigma²` | simulated E | closed form | err |
|---|---|---|---|---|---|
| 0 | 1000 | 0.00 | 10,624 | 10,000 | +6.2% |
| 0 | 300 | 0.00 | 10,217 | 10,000 | +2.2% |
| 0 | 100 | 0.00 | 10,074 | 10,000 | +0.7% |
| +5 | 300 | +1.11 | 19,308 | 18,340 | +5.3% |
| −5 | 300 | −1.11 | 5,986 | 6,037 | −0.9% |
| −5 | 100 | −10.00 | 942 | 1,000 | −5.8% |

**A driftless trader banks exactly `dd` before breaching — whatever their bet
size.** A coin-flipper under a $10k trailing limit earns $10k gross, and the
barrier rather than the trader sets that number. The simulated values sit
*above* the closed form by an amount that scales with step size, which is the
signature of discrete monitoring: checking at trade granularity lets a path
survive an excursion that continuous monitoring would have killed.

### Why Kelly inverts

Bet size `s` scales `mu` linearly and `sigma²` quadratically, so the exponent
carries a `1/s`. Same per-unit edge in every row below; only size changes:

| edge per unit | size | exponent | E | vs the `dd` bound |
|---|---|---|---|---|
| +10 | 1× | +20.0 | 2.4×10¹¹ | 24,000,000× |
| +10 | 4× | +5.0 | 294,826 | 29.5× |
| +10 | 8× | +2.5 | 44,730 | 4.5× |
| 0 | any | 0.00 | 10,000 | 1.00× |
| −10 | 1× | −20.0 | 500 | 0.05× |
| −10 | 4× | −5.0 | 1,987 | 0.20× |
| −10 | 8× | −2.5 | 3,672 | 0.37× |

An edge is worth exponentially more at small size. A **negative** edge is
diluted toward the `dd` bound by betting bigger — rising to `dd` but never past
it. So inside somebody else's barrier, a losing trader's best play is maximum
variance. Nothing in the mathematics stops it.

What stops it is the rulebook.

### What the rulebook is for

Priced on 40,000 paths over three years, a $100k account, bootstrapping the
measured −5% reversal basket (347 trades/yr, +71.1bps, std 344bps, worst
−2,910bps) with its real inter-trade gaps rather than a fitted Gaussian.

The column that matters is **zero edge** — a coin-flipper's expected value
measures the firm's own mispricing and doesn't depend on any edge existing.

| term sheet | fee | zero-edge EV | retail EV | best size |
|---|---|---|---|---|
| A two-phase, 10% static DD | $500 | **+$1,966** | −$290 | 0.15× |
| B one-phase, **no** daily limit | $600 | **+$5,104** | +$654 | 0.3× |
| C instant funding, trailing DD | $1,000 | **+$1,781** | −$209 | 0.1× |
| D two-phase + consistency rule | $500 | **+$1,583** | −$460 | 0.15× |
| E trail-to-breakeven | $700 | **+$1,163** | −$453 | 0.15× |

The option is worth **2–10× its premium to someone with no edge at all**. Put
as a threshold rather than a valuation, the breakeven net edge is *negative* on
every sheet: you can be a losing trader — down to −12.2bps per trade on sheet D,
−36.6 on sheet B — and still buy the option profitably.

Those two tables were computed independently and agree: retail's −36.6bps/trade
sits below A, C, D and E's breakevens (negative EV) and right at B's (positive).
The simulator also reproduces the closed form where they overlap — sheet A's
driftless EV is $2,463 predicted against $1,966 simulated, −20%.

**Which rule is the defence?** Ablating sheet D, zero-edge EV, size re-optimised
in every row:

| ruleset | zero-edge EV | Δ |
|---|---|---|
| as written | +$1,583 | — |
| drop minimum trading days | +$1,618 | +$35 |
| drop the consistency rule | +$1,955 | +$373 |
| drawdown 10% → 20% | +$2,317 | +$734 |
| drop the daily loss limit | +$2,836 | +$1,254 |
| **drop the phase targets** | **+$6,602** | **+$5,019** |
| no rules at all | +$10,515 | +$8,932 |

The **evaluation gate is the firm's main asset**, worth more than every other
rule combined — it makes you cross the barrier twice before any money is real.
Removing everything is worth more than the parts sum to, so the rules are
complementary. And with all rules off, the zero-edge optimal size jumps to the
top of the grid: the inversion, made visible.

One result that looks like a detail and isn't: switching a static drawdown to a
pure trailing one **costs the trader $585**, more than the consistency rule. The
`dd_kind` matters as much as the headline percentage, because a static limit
grows more generous as you profit while a trailing one never does.

### What actually kills these accounts

Not bad sizing — the left tail.

| size | per-trade vol | worst trade | P(one trade breaches 5% daily) | if Gaussian | P(≥1 in 3 years) |
|---|---|---|---|---|---|
| 0.15× | 0.5% | −4.4% | 0.00% | 0.00% | 0.0% |
| 0.2× | 0.7% | −5.8% | 0.04% | 0.00% | **35.4%** |
| 0.3× | 1.0% | −8.7% | 0.29% | 0.00% | **95.3%** |
| 0.5× | 1.7% | −14.5% | 0.96% | 0.09% | 100% |
| 1× | 3.4% | −29.1% | 3.86% | 4.84% | 100% |

At 0.2× notional a single trade in the book is −5.8% of the account and breaches
a 5% daily limit on its own. A fitted normal gets this wrong in **both directions
at once** — it understates death by a rare trade (0.29% vs 0.00% at 0.3×) and
overstates death by an ordinary one (3.86% vs 4.84% at 1×, where −5% is only
1.45σ and lands in a body thinner than normal). That combination is the worst
possible input to a sizing decision, and it is why the book is bootstrapped.

### So: buy one?

The honest summary is that **the inversion is real and the fee is mispriced, and
neither fact is the binding constraint.**

- Yes, it is a knock-out call, and yes, the economics flip. Inside the barrier,
  variance is an asset. That is the one place in this repo where the lottery-shot
  instinct is correct rather than a way of paying the 8.2-point variance premium.
- You do not need an edge for positive EV. You need to not be worse than
  −12 to −37bps a trade, which the measured book clears easily and a 40bps-cost
  taker does not.
- Choose on **ruleset, not on split or fee size**. Halving the fee is worth $204;
  removing the daily loss limit is worth $1,254 and removing the phase target
  $5,019. A sheet with no daily limit and a static drawdown dominates a cheaper
  one without those properties.
- Size on the tail, not the variance. 0.15–0.2× notional on this book, because
  one trade in 2,385 ends the account outright at 0.2×.
- The maximum-variance play is only correct with a *negative* edge, and the
  consistency rule exists precisely to block it — when on, it blocks 27% of
  otherwise-valid payouts.

And the term that is not in any table above: **counterparty risk**. Most of these
firms run a simulated book and pay out of fee revenue, so a denied withdrawal, a
reinterpreted rule or a firm that closes is the dominant real risk, and it is
unmeasurable from outside. Every number here prices the option assuming the
writer honours it. The measured conclusion is that the *option* is cheap; whether
the *counterparty* is good is a different question, and not one this repo can
answer with data.

## Funding after a cascade: right mechanism, wrong direction, and it's dormant

This was meant to be the cheap extension of the forced-flow thesis: a cascade
liquidates longs, so funding should go *negative*, and long perp against short
spot would be paid to absorb it. The measurement says the opposite, and the
opposite is more interesting.

**Funding roughly doubles positive after a cascade.**

| state | entry funding (annualized) | 24h funding to a **long** perp |
|---|---|---|
| baseline | +10.9% | −2.98 bps |
| after a −3% hour | +25.7% | −4.32 bps |
| after a −5% hour | +27.1% | −5.20 bps |
| after a −7% hour | +40.1% | −3.77 bps |

The crowded side doesn't flip. The longs who *survive* a cascade pay more to stay
long. So the trade is **short perp / long spot** — which is also the cheap side,
since long spot needs capital but no borrow. And the elevation is strangely
durable: per 8-hour settlement after a −5% hour it runs +2.03, +1.49, +1.73, …
+2.23 at #12, +1.33 at #21, against a flat +0.99 baseline. Still elevated a week
later.

### Why the hold has to be days

Funding and basis are not two edges, they're one quantity seen twice — the
funding rate is built from the perp's premium, so collecting elevated funding
means holding a premium that mean-reverts against you. Share of the funding the
basis move hands back, after a −5% hour:

| hold | funding earned | basis gives back | share | covers 5.4bps fees? |
|---|---|---|---|---|
| 24h | +5.27 | −4.39 | **83%** | no |
| 72h | +15.56 | −4.81 | 31% | yes |
| 168h | +37.33 | −4.18 | 11% | yes |

Funding accrues linearly; the basis move is a one-off. So the identity bites at
short holds and washes out at long ones. At 24 hours the trade is a coin flip
after fees.

### The cascade is the wrong trigger — funding itself is the right one

Entries declustered by the **full hold**, so no two positions coexist. This
matters: the overlapping version reported 4,027 entries for a 72-hour hold, and
its confidence intervals were meaningless.

| trigger | hold | trades | NET bps | 95% CI | % up | worst | capital-time |
|---|---|---|---|---|---|---|---|
| always on | 336h | 163 | +20.9 | +12.5..+30.6 | 60% | −62 | 100% |
| funding > 30% | 72h | 92 | +31.4 | +26.4..+37.0 | **100%** | +3 | 12% |
| funding > 30% | 336h | 29 | **+120.9** | +87.8..+158.3 | **100%** | +17 | 18% |
| funding > 100% | 336h | 9 | +217.8 | +148.3..+292.4 | **100%** | +94 | 6% |

The conditional trigger earns the *same per year* as always-on (+560 vs +545
bps/yr) while holding a position only **18% of the time** — about 5.6× better per
unit of committed capital.

**The 100% hit rate is mechanical, not luck**, and that's the reason to trust it
rather than distrust it. A 30%-annualized rate that merely persists pays 24.7bps
over 72h against 8.7bps of cost, so the basis has to move 16bps — roughly 3σ —
against you to lose. A near-perfect hit rate is the *predicted* outcome.

### It hasn't been available since 2024

| year | bars with funding >30% | mean funding ann | basis σ | always-on carry |
|---|---|---|---|---|
| 2020 | 15.3% | +15.7% | 6.00 | +13.4% |
| 2021 | 31.0% | +30.6% | 7.91 | **+24.1%** |
| 2022 | 0.0% | +4.2% | 1.90 | −1.3% |
| 2023 | 2.3% | +7.9% | 4.11 | +2.6% |
| 2024 | 7.5% | +11.9% | 5.28 | +6.5% |
| 2025 | **0.0%** | +5.1% | 1.24 | −0.4% |
| 2026 | **0.0%** | +3.4% | 0.99 | **−2.0%** |

The trigger hasn't fired in 2022, 2025 or 2026. And the *unconditional* carry is
now negative, because mean funding (3.4%) sits below the risk-free rate — the
+5.4%/yr all-sample figure is carried entirely by 2020–21 and 2024. Basis
volatility has compressed 8×, from 7.91 to 0.99bps.

Which is the Aave story again: the mechanism never broke, the opportunity drained
as the market matured. Perpetual leverage on BTC is simply less crowded and more
tightly arbitraged than it was, and this edge is a direct read on how crowded it
is. It's a dormant strategy with a known trigger, not a dead one — worth a
monitor on `funding_ann`, not a build.

One negative result worth keeping: triggering on a perp *discount* instead
(`basis_z < −2`) loses −7.04bps at 24h across 7,724 entries. Perp discounts do
not mean-revert profitably, which agrees with what the cross-venue work already
found about dislocation levels.

Not priced, and not zero: margin top-ups when a rally moves against the short
perp, and venue counterparty risk (CONTRACT 26). The measured P&L assumes the
perp leg is never force-liquidated, which needs margin beyond the spot notional.
Delta-neutrality is also why this carries none of the −495bps directional tail of
the outright reversal trade — construction, not measurement.

## Did the crowding move to alts? No — and twenty names buy capacity, not edge

The funding carry works and is dormant on BTC, which invites the obvious
objection: perp leverage didn't disappear, it moved to alts. So the same
measurement, run across twenty USDT perps — 130,091 funding settlements back to
January 2020 and 997,320 hourly perp-vs-spot basis observations.

It didn't move. It drained everywhere.

| year | symbols | share of settlements with funding > 30% | mean funding | share negative |
|---|---|---|---|---|
| 2020 | 14 | 20.9% | +14.3% | 10.6% |
| 2021 | 14 | **34.0%** | **+37.5%** | 6.8% |
| 2022 | 17 | 0.01% | −9.6% | 39.0% |
| 2023 | 20 | 4.9% | +5.6% | 20.1% |
| 2024 | 20 | 11.1% | +10.4% | 14.2% |
| 2025 | 20 | **0.05%** | +0.9% | 30.2% |
| 2026 | 20 | **0.00%** | +0.4% | 35.7% |

No name is an exception. The most available of the twenty in 2025–26 is XRP at
0.19% of settlements. Counted as firings rather than shares: **19 of the 20 names
fired zero times in 2026**, the exception being one BNBUSDT settlement, and 14 of
20 fired not once across 2025–26 together.

A note on a trap that would have manufactured the opposite answer: TIAUSDT
settles funding **4-hourly** for its entire history, and SOLUSDT has a 2-hourly
stretch. Annualising the whole complex at BTC's `rate × 3 × 365` overstates TIA
by exactly 2×. Every settlement here is annualised by its own interval.

### The complex pays the same per trade, so what it buys is occupancy

Short perp / long spot, `funding_ann > 30%`, 14-day hold, entries declustered by
the full hold per name, net of the 5.4bps pair round trip and 1.096bps/day of
forgone risk-free:

| book | names | entries | net bps/trade | bps/yr collected | mean concurrent positions | **bps/yr per unit held** |
|---|---|---|---|---|---|---|
| BTC only | 1 | 36 | +122.1 | +651 | 0.20 | **+3,186** |
| BTC + ETH | 2 | 77 | +131.9 | +1,505 | 0.44 | **+3,441** |
| the 5 majors | 5 | 198 | +116.9 | +3,430 | 1.12 | **+3,051** |
| complex (20) | 20 | 606 | +125.5 | +11,263 | 3.44 | **+3,273** |

The 17× in the "collected" column is 16.8× the capital deployed. Per unit of
capital actually tied up, every book pays about the same +3,200bps/yr. What
twenty names buy is **occupancy** — at least one position open 41% of calendar
time against BTC's 20%. That is a real argument for a twenty-name monitor, but it
is a capacity argument, and calling it an edge argument would be wrong.

Twenty names were never twenty bets either. Mean pairwise correlation of
annualised funding is +0.48 full-sample and +0.75 in 2024, so n_eff = 1.99 and
1.32 respectively. Only 38% of firings land on a settlement where BTC is quiet.

### Why it died: the firings that remain don't persist

Frequency is the obvious half. Persistence is the half that explains the P&L.
Annualised funding at the *n*th settlement after a firing:

| era | firings | #1 | #9 | #21 | #42 | 14d funding earned |
|---|---|---|---|---|---|---|
| 2020–2021 | 358 | +60.7 | +53.9 | +39.5 | +39.8 | **+173.8 bps** |
| 2022–2023 | 103 | +25.2 | +20.5 | +20.9 | +13.8 | +70.1 bps |
| 2024 | 138 | +38.7 | +31.9 | +25.8 | +32.2 | +112.8 bps |
| 2025–2026 | 10 | +2.7 | −1.3 | −0.9 | +5.8 | **+9.2 bps** |

In 2021 a firing meant a book that stayed crowded for six weeks. In 2025–26 it
means funding is back to zero by the *next* settlement. A firing is now a spike
crossing a threshold, not a crowded book — so the ten that remain collect
+9.2bps against 20.7bps of fees and forgone carry, and the pooled 2025–26 book is
**−10.7bps, 95% CI −21.4..+9.2**, against +160.5bps in 2020–21.

That isn't a cost problem. The edge survives alt slippage in the era it existed
(+125.5 / +115.5 / +100.5 / +75.5bps at 0/10/25/50bps of extra round trip), which
is what makes the 2025–26 row a statement about the regime.

### Gating on persistence instead of level: the biggest single improvement here

The dead era suggested a rule. If a 2025–26 firing is a spike that's gone by the
next settlement, then wait for the elevation to *survive* before committing. Let
`r[i]` be the number of consecutive settlements above 30% ending at `i`, and
enter at `r ≥ k`. `k = 1` is the rule above, so this is a strict generalisation.

It uses no forward information — `r[i]` is built from settlements already
published at `i` — and it costs real money for exactly that reason: it gives up
the first `k−1` settlements, which are the richest part of the episode.

| gate | entries | funding | net bps/trade | 95% CI | % up | worst | **bps/yr per unit held** |
|---|---|---|---|---|---|---|---|
| k = 1 | 606 | +140.4 | +125.5 | +109.6..+142.8 | 92% | −319 | **+3,273** |
| k = 2 | 484 | +164.2 | +149.3 | +131.9..+167.3 | 96% | −235 | **+3,894** (+19%) |
| k = 3 | 420 | +177.6 | +163.9 | +145.0..+184.7 | 96% | −269 | **+4,275** (+31%) |
| k = 4 | 372 | +187.5 | +173.5 | +152.3..+197.0 | 97% | −287 | **+4,526** (+38%) |
| k = 6 | 306 | +201.7 | +188.2 | +162.7..+216.6 | 98% | −287 | **+4,910** (+50%) |
| k = 9 | 232 | +218.2 | +204.8 | +174.8..+238.5 | 99% | −92 | **+5,343** (+63%) |

Monotone in `k`, and it holds *within* every era, so it isn't era composition:
2020–21 +161 → +218, 2022–23 +57 → +93, 2024 +96 → +135.

**It selects bigger episodes, not just later entries.** Waiting forgoes +5.8bps
of funding at k=2 and +36.0 at k=6, while funding collected after entry rises
+140.4 → +201.7 — so *total* episode funding rises from +140.4 to +237.7.
Persistence is informative about magnitude, which is why the gate gains more than
it gives up.

**The honest test is a disjoint split,** because the ladder is nested — the k=6
entries are a subset of the k=1 entries, so comparing their CIs proves nothing.
Split the *same* k=1 entries by whether the run went on to reach depth k:

| split | reached it | net bps | died first | net bps | difference | 95% CI |
|---|---|---|---|---|---|---|
| k = 2 | 349 | +165.1 | 257 | +71.6 | +93.5 | +67.5..+121.1 |
| k = 4 | 204 | +209.5 | 402 | +82.8 | +126.6 | +94.7..+161.8 |
| k = 6 | 157 | +239.1 | 449 | +85.7 | **+153.4** | +115.5..+193.2 |

Every split clears zero. That partition is forward-looking and so is *not* a
strategy — it's the ceiling the live gate is chasing, and the live gate reaches
+188.2 of the +239.1. Together with monotonicity across six values of `k`, that's
the defence against having simply searched for a good `k`.

The obvious objection — entering later means entering at a richer basis, so the
give-back should be worse — doesn't bite. Entry basis rises from +13.1 to
+18.1bps, but the 14-day give-back stays *negative* at every depth (−5.8 to
−7.3): the basis keeps narrowing past entry. All of the improvement is funding.

**Why it works is run length, and it's also why the gate refuses to trade today:**

| era | runs | median length | % a single settlement | % lasting ≥ 6 | longest |
|---|---|---|---|---|---|
| 2020–21 | 1,503 | 2 | 40% | 22% | 71 |
| 2024 | 553 | 2 | 44% | 19% | 66 |
| 2025–26 | **12** | **1** | **92%** | **0%** | **2** |

So at k=1 the gate takes the ten 2025–26 entries that lose −10.7bps; at k=2 it
keeps exactly one (XRP, +32.2 — one trade, a count not a result); at **k ≥ 3 it
takes nothing at all.** Refusal is what you want from a dormant-trigger monitor,
and here it falls out of the same rule that raises returns in the live era rather
than being a separate switch.

On **BTC alone** it points the same way but the sample can't resolve it: +122.1
(36 entries) → +150.0 at k=4 (23 entries), +23% per unit held, 100% up through
k=4 with the worst trade improving from +19 to +4 — but the CIs overlap
throughout. The evidence for this rule is the pooled complex; one name doesn't
have the trades to show it.

**The two findings are orthogonal knobs.** Breadth buys capacity at constant
edge; persistence buys edge at reduced capacity. Twenty names at k=6 holds 1.74
concurrent positions at +4,910bps/yr per unit held, against BTC alone at k=1
holding 0.20 at +3,186 — 8.7× the capital deployed *and* 54% more per unit of it.
That is the whole design space this trade has, and neither knob is free.

### What replaced it: a two-sided perp, not an empty one

The sharpest read needs no threshold at all. Binance funding is a premium plus a
clamped interest term whose base is 0.01% per 8h — 10.95% annualised. A
settlement sitting *at* that value carried no premium. I expected that share to
rise as crowding drained. It falls: BTC 42% of settlements in 2024 to 9% in 2026,
while the negative share rises from 14.2% to 35.7%.

The premium didn't go to zero. It started going **negative**. Five names now run
persistently negative — APT −9.04%, ATOM −8.84%, INJ −4.63%, DOT −1.26%, TIA
−0.93% mean annualised over 2025–26, with APT negative for a 58-day unbroken run.
That is the same mechanism with shorts crowded instead of longs, and it is the
first time in this repo that the structural long bias of crypto perps is absent
rather than merely small.

The mirror trade (long perp / short spot) is **not priced here**, and I'm not
claiming it clears. It needs a spot borrow the cash-and-carry doesn't, there's no
borrow-rate history in this repo or on data.binance.vision, and Binance's
margin-rate endpoints are signed while this repo holds no keys by design. What
the data supports is the threshold it must beat: 8.98% on APT, 8.79% on ATOM,
4.57% on INJ. "Worth pricing", not "an edge" — the quantity it has to beat is the
one thing here nobody measured.

One more unpriced risk that BTC alone doesn't carry: twenty concurrent positions
on one venue is twenty times the exposure to that venue, not a diversified book.

## The monitor

`rift monitor` — the spec from the three sections above, with nothing left to
decide: twenty perps, `funding_ann > 30%`, armed only once the elevation has held
**3 consecutive settlements**, 14-day hold, declustered by the hold. No keys, no
orders.

The design problem turned out not to be the trigger. It was that the first
version printed **"Nothing armed"** when all twenty fetches had failed — a
dormant monitor that reports calm when it couldn't look is worse than no monitor.
So the headline has three states, and "nothing armed" is a claim about the market
that it may only make when every symbol was read fresh. Staleness is part of each
reading and blocks arming outright: a run read off week-old settlements may have
broken since.

Running it here, today, reports exactly that:

```
CANNOT CONFIRM — read fresh data for 0 of 20 names: 20 stale (oldest 182h).
This is NOT 'nothing is happening'; it is 'the monitor could not look'.
```

`fapi.binance.com` answers **HTTP 451** from this location, so all twenty names
fall back to the monthly archive, which trails by 7.6 days. The values agree with
everything above — nothing near the trigger, the hottest name at exactly the
+10.95% base rate, five names negative to −29.78% — but they're a week old, and
the monitor won't call that a state. It needs a host where the trading API is
reachable. Nothing about the trade changes.

The funding interval is measured from the gaps between settlements rather than
assumed, so TIAUSDT reads correctly as 4-hourly. On this trigger, assuming 8h
would double a 4-hourly symbol and invent firings — which is a bug this repo
already shipped once.

## The pattern across everything measured

| strategy | verdict | why |
|---|---|---|
| cross-venue speed arb | dead | a race, no forced flow |
| cascade model → time the arb | dead | predicted the event, not the flow |
| short into a predicted cascade | loses | the features are trailing |
| **buy the crash** | **works** (+71 bps/occasion) | you are the liquidity that left |
| **Aave liquidations** | **works** (but levered to cheap gas) | you clear forced positions |
| **sell vol after the spike** | **premium is real** (+13.8) | panic overpays for insurance |
| **funded prop account** | **option is mispriced** (2–10× the fee) | you own the convexity, the firm owns the tail |
| **funding carry, triggered** | **works, now dormant** (+120bps/14d) | crowded longs pay to stay long |
| same carry, 20 alt perps | **dormant on all 20** (capacity 17×, edge 1×) | the crowding drained, it didn't migrate |
| same carry, persistence-gated | **best fix found** (+125→+188bps/trade) | a run that survives predicts a bigger episode |

Every survivor here but the funded account is the same trade: **get paid for
absorbing forced flow.** That is
the structural reason crypto carries more edge than equities — perpetual leverage
with 24/7 liquidation and fragmented depth manufactures compelled sellers at a
scale no equity market does. Not less information efficiency; more *compelled*
participants. Which also says where not to look: anything requiring you to know
something first.

The funded account is the deliberate exception, and worth separating for that
reason. Its edge is not forced flow at all — it is a counterparty writing an
option too cheaply, which makes it the only item here whose profitability depends
on someone's willingness to pay rather than on a measurable market mechanism.
That is a different kind of risk, not a smaller one.

The alt sweep adds the other half of the same lesson. Three of these — the speed
arb, the funding carry, and Aave's queue — are now dormant rather than wrong, and
the alt measurement is what rules out the comfortable explanation that the flow
simply moved somewhere this repo wasn't looking. It didn't: across twenty perps
the trigger availability goes to 0.00% in 2026 and the premium starts going
negative. The mechanism is intact in all three cases and the compelled
participants are what left. Which makes the honest summary of this whole repo
less "here are the edges" than **"here is what forced flow was worth, and here is
the evidence it is being competed away faster than it is being replaced."**

With one qualification worth keeping, because it is the only place in this repo
where a rule was *improved* rather than just measured: the persistence gate found
+63bps per trade that the level-only rule left behind, and it found it by asking
why the dead era's firings failed. Measuring a drained edge carefully is how the
sharpening got found. That is an argument for examining the corpses.


## Paper

The full paper on the six-month study, with methods, results, limitations and references: [paper/cross-exchange-bitcoin-arbitrage.pdf](paper/cross-exchange-bitcoin-arbitrage.pdf)
