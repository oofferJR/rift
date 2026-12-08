# rift — build contract

Backtest-only. Nothing in this repo routes an order or holds a key; there is no exchange client
and adding one is out of scope. Free data by default. Python 3.12. Imports are absolute from the
package root (`from core.schemas import Dislocation`).

## Spine — import these, do NOT redefine

- `core/schemas.py` — `Venue`, `Fidelity`, `VolState`, `Side`, `Quote`, `BookSnapshot`,
  `Dislocation`, `LatencyProfile`, `Leg`, `RoundTrip`, `VolForecast`, `RegimeSnapshot`,
  `InventoryState`, `serialize()`. Unit conventions are in the module docstring and are binding:
  `ts_ms` integer ms UTC, prices USD per base, sizes in BASE units, every edge/cost in bps **of
  the buy-side price**, vols annualized decimals.
- `core/config.py` — `Config` (`.with_()`, `.save()`, `.load()`), `ROOT`/`STORE`/`LAKE`/`LOGS`/
  `REPORTS`, `ensure_dirs()`.
- `core/fees.py` — `taker_bps`, `maker_bps`, `roundtrip_taker_bps`, `breakeven_gross_bps`,
  `rebalance_bps`, `dex_gas_bps`, `REBALANCE_RAILS`. Fees are always `(venue, tier)`; a
  tier-free fee number is a bug.

## Invariants

1. **No lookahead, anywhere.** Regime forecasts come from `vol.har.rolling_forecast` (refit on
   data strictly before the bar) and are joined with `merge_asof(direction="backward")`.
   Percentiles use trailing windows, never full-sample ranks.
2. **Fills resolve at `t_land`**, looked up from the aligned tape. Latency decay is measured,
   never parameterized. There is no `quote_fade_prob` knob and there must not be one.
3. **Fidelity travels with data.** Every `VenueData` carries a `Fidelity`; `align_venues` takes
   the worst across venues; `BacktestResult` is stamped with it. A number may not be reported
   without the fidelity that produced it.
4. **Decay dynamics fit GROSS, costs are a constant floor.** `half_life_ms` defaults to
   `median_gross_bps`. Fitting net understated planted half-lives by 12–25%.
5. **Score every attempt.** `attempt_metrics` spans all funded attempts; `funded` means
   inventory permitted it, NOT that it completed. Conflating those two dropped every legged loss
   and produced a 100% win rate.
6. **Notional is capital actually at risk** — matched size when both legs fill, the single
   filled leg when legged, zero otherwise. No fallback to the configured clip.
7. **Fill models bracket, they do not estimate.** Report `optimistic` and `trade_through`
   together, or report neither.

## Module interfaces

### data/
- `sources.py` — `load_binance_trades`, `load_binance_klines_1s`, `load_bybit_trades`,
  `load_okx_trades`, `load_coinbase_candles`, `load_l2_parquet` → `VenueData`. All cache to
  `store/lake/<venue>/<sym>/<kind>/<day>.parquet`. `_normalize_ts` coerces s/ms/us/ns by
  magnitude (Binance spot went to microseconds on 2025-01-01).
- `align.py` — `to_l1` (bid/ask from aggressor flags), `align_venues` → grid with
  `{v}_bid/_ask/_bid_age/_ask_age/_crossed`, `add_trailing_volume`, `staleness_report`.
- `synthetic.py` — `generate_stress_path(...) -> (venues, GroundTruth, truth_frame)`. The truth
  frame goes to tests only, never to the engine.

### vol/
- `realized.py` — `realized_measures` → `rv, bv, jump, rs_pos, rs_neg, n_obs, ann_vol`;
  `parkinson_variance`, `garman_klass_variance`, `annualize`, `signature_plot`.
- `har.py` — `har_features`, `har_target`, `fit_har` → `HARFit`, `rolling_forecast`. Log-space
  with the `exp(sigma^2/2)` retransformation; Newey-West SEs; direct multi-horizon.
- `garch.py` — `fit_garch` (variance-normalized MLE, multi-start), `fit_ewma`,
  `rolling_forecast_garch`. Loglik is reported on the RAW return scale.
- `evaluate.py` — `qlike`, `mse_var`, `mse_log`, `mincer_zarnowitz`, `diebold_mariano`,
  `score_table`, `pairwise_dm`.

### signal/
- `dislocation.py` — `scan_pairs`, `add_zscore`, `episodes` (carries `peak_ms`), `decay_curve`
  (`anchor="peak"`, magnitude stratification), `half_life_ms` → dict with `r2`.
- `regime.py` — `vol_path`, `attach_regime`, `snapshot_at`, `label_state`.

### execution/
- `latency.py` — `sample_latency`, `round_trip_ms`, `latency_grid`.
- `fills.py` — `simulate_fills(..., fill_model, venues, trade_window_ms)`, `to_roundtrips`.
- `inventory.py` — `apply_inventory` → `(fills, InventoryState)`.

### backtest/
- `engine.py` — `run_backtest` → `BacktestResult`; `latency_sweep` (holds the opportunity set
  fixed via `fixed_cooldown_ms`), `fee_tier_sweep`, `regime_sweep`, `select_candidates`.
- `metrics.py` — `attempt_metrics`, `attribution`, `equity_curve`, `max_drawdown_usd`.
- `walkforward.py` — `evaluate` → `Verdict`. Five conditions; calendar windows, not equal-count.
- `tearsheet.py` — `print_result`, `print_sweep`.

## 8. Forward-looking columns live in one place

`data/panel.py` builds point-in-time features only: the value at `ts_ms` uses data timestamped
at or before `ts_ms`. Every forward-looking column — every label — is built in
`signal/cascade.py`, next to the code that is allowed to look forward. A label at bar `t` is
computed from bars `t+1 .. t+H` and never from bar `t` itself. If a feature ever needs the
future, it is not a feature.

## 9. Overlapping labels get day-clustered inference

A 60-minute-ahead label on a 5-minute grid shares its window with the next eleven observations.
Treating those as independent inflates every t-statistic by roughly sqrt(12). So:

- every standard error on a cascade model is clustered by day (`core/logit.py`),
- every confidence interval on a score difference is bootstrapped over **days**, not rows,
- the reported sample size is the number of de-clustered EVENTS, not the number of bars.

`cascade_onsets` collapses a multi-hour cascade with twelve qualifying bars into one event.

## 10. Nested models are compared on one sample

`bookDepth` starts 2023-01-01; `metrics` starts 2020-09-01. Scoring a depth model on its own
coverage and a vol model on all of history, then reporting the AUC difference, measures
coverage and not information. `run_ladder(common_sample=True)` restricts every rung to rows
where all ladder features are present, and says in its notes how many bars that left.

## 11. A structural win rate is labelled, not reported

Hold-until-reversion on a stationary series wins almost always by construction; only timeouts
lose. Any study whose exit rule guarantees its win rate sets `win_rate_is_structural` in the
result and the tearsheet says so. Four separate 100%-win-rate results in this repo were bugs;
the fifth was a tautology. None was an edge.

## 12. Data conventions are measured, not assumed

Timestamp units, header presence, column bands and interval-stamping conventions are all things
Binance has changed mid-history. Each one is verified against the data and pinned by a test that
fails loudly if it changes:

- `metrics` stamps the interval END, klines the START (corr 0.9999 at -5min).
- Bulk CSVs are headerless before roughly 2025.
- The `+-0.2%` depth band exists only from 2026-01-20.
- Open interest is never zero; a zero print is a bad row.

Assuming any of these cost real debugging time, and three of the four failed silently.

13. **On-chain parameters are read at the event's block, never at the tip.**
    Bonuses, protocol fees and thresholds are governance-mutable. Reading them
    at `latest` applies today's values to old events; this mispriced October
    2025 liquidations by 50bps of debt repaid because the WETH/WBTC protocol fee
    had been raised from 10% to 20% since. A multi-year pull is enriched per
    era, not once.

14. **A quantity is not estimated by differencing two much larger numbers when
    an identity is available.** `collateral_seized − debt_repaid` amplifies
    collateral price error by 1/rate ≈ 16×. `debt × bonus × (1 − fee)` uses the
    same information with no volatile price in it. Where both exist, the
    identity is the measurement and the difference is a diagnostic.

15. **Exact integers are stored exactly.** uint256 token amounts exceed int64
    for any 18-decimal token above ~9.2 units, which is most of them. They are
    written as strings. Casting to float64 to make a writer happy is forbidden:
    it does not fail, it just rounds the numbers the result depends on.

16. **A cost that cannot be read from the data is an argument, not a default.**
    The liquidation event log contains only winners, so win rate, priority fee
    and exit slippage are parameters of `economics()` with no estimated value.
    A backtest that silently sets them to zero reports a 93.6% margin on a trade
    whose realistic margin is 3.7% and whose cascade-day margin is negative.

17. **A discretionary input carries the time it was decided, and is invisible
    before it.** Hand-entered levels take an `as_of`; an entry without one is
    refused rather than defaulted to the start of history. The consequence is
    that a ledger begun today scores nothing on past data, which is correct: a
    level typed in after the move is a memory, not a forecast. No default can
    be safe here — "start of history" backtests hindsight, and "now" makes the
    level invisible in research and live in production.

18. **A geometric feature is tested against a shifted copy of its own
    geometry.** "Price crossed a round number from above" is also "price went
    down", so a round-number feature must be compared with the same lattice
    offset by half a step — same spacing, same crossing geometry, no roundness.
    Here the shifted arm matched the real one on pre-break volatility
    (p = 0.23) and pre-break return (p = 0.80), which is what makes the forward
    comparison readable at all.

19. **A decision rule is causal, pays for its own frictions, and does not know
    its threshold in advance.** The deployment gate turns a score into "park the
    capital or stand down", and all three are places the honest version is worse
    than the naive one. The arm at bar *t* reads bar *t* and nothing after it; an
    arm costs a warmup before it can catch anything and a minimum dwell before it
    can be undone; and the arming quantile is chosen on a trailing window of
    already-seen folds, with the gap to the hindsight-best threshold reported
    rather than quietly collected. A gate that skips any of these converts a
    28× lift into a schedule that arms exactly when it should.

20. **Carry is charged on elapsed time, not on rows.** `dropna` removes bars and
    a skipped fold removes days, so counting armed rows and multiplying by the
    bar length bills a different quantity than the one you pay. Each bar is
    charged for the gap to the next bar, clipped at the nominal bar, so a
    one-week hole in the data bills one bar instead of one week. The timestamps
    are checked for the right unit on the way in: `pd.date_range(...).astype(
    "int64") // 10**6` returns SECONDS on this pandas, which mispriced carry by
    1000× in the first draft of the gate's own tests without failing anything.

21. **The output of the deployment gate is a breakeven, never a P&L.** There is
    no `capture_bps` input anywhere in `signal/gate.py`. The width of a
    dislocation you actually capture, net of the slippage on the way out, is the
    one quantity this repo has consistently found to be the deciding one and the
    hardest to know in advance — so the gate reports what a caught episode must
    be worth, and the comparison against what you believe it is worth is made
    explicitly, by hand, with the number printed next to it.

22. **A discretionary input is given the weakest form it can have and still be
    useful.** The hand-level thesis lost four independent tests as a model
    feature, so it is not one. It survives only as a veto on arming, which can
    do exactly two things — cut carry and lose episodes — and both are counted.
    A veto cannot manufacture an edge because it never touches the score; the
    worst outcome it can produce is a schedule that misses events, which the
    gate reports as a smaller catch count. This is the general rule: when a
    belief fails as a predictor, the remaining honest place for it is somewhere
    its failure mode is bounded and visible.

23. **A persistent gap between two venues is a basis, not an arbitrage, and the
    selector has to know the difference.** Bybit's tape runs 4.85bps below
    Binance's at the median (measured on 2026-12-03, 1,440 matched minutes,
    sd 3.78bps, 1st–99th percentile −14.8 to +4.5), which is the perp basis this
    repo already measured at −4.45bps in `signal/basis.py`. A `net_bps >= 2`
    filter fires on that pair permanently and reports a structural premium as
    captured edge; the gap does not close, so what the backtest actually
    measures is the funding you would have paid to hold the leg.
    `signal.dislocation.add_zscore` exists to separate level from deviation and
    its docstring says so, but `select_candidates` ignored it until the
    per-episode capture study was built on top of it and came back negative for
    a reason that had nothing to do with the episodes. Selection now takes
    `min_z`, and any cross-venue number quoted without it is quoting a basis.

24. **A declustered forward-looking label puts its own timestamp an hour before
    the thing it labels, and a capture window measured from it finds nothing.**
    The label at bar `t` fires when a 2% move happens somewhere in
    `(t, t+60min]`, so every bar from `m-12` to `m-1` is positive for a move at
    bar `m`. Declustering keeps the earliest of those, which is `m-12` — exactly
    60 minutes early, for all 78 episodes, 25th percentile through maximum. A
    60-minute capture window anchored on the label bar therefore ends precisely
    where the money starts: it measured 1.32bps mean against 27.58bps for the
    same hour anchored on the move. The 22× gap was the anchor, not the tape.
    Any per-episode economics in this repo are measured from the bar carrying
    the largest one-minute move inside the label's horizon, and an episode counts
    as caught only if the schedule was armed at that bar — not at the label bar,
    which is an hour of carry earlier and pays nothing.

25. **A score that predicts the event is not a score that predicts the payoff,
    and only the second one can justify a gate.** The cascade model reaches
    AUC 0.851 and lift@1% 23.2 on the 2%/60min label, so it genuinely finds
    cascades. Capture per episode is *negatively* rank-correlated with that
    score: Spearman −0.310 (n=78, p=0.006). The top score quartile has the
    lowest median capture (−0.40bps) and the most losers (60%); four of the five
    most valuable episodes sit in the bottom half of the score, two below the
    8th percentile. The mechanism is not mysterious — the score is built from
    realised vol, liquidation turnover and taker imbalance, which are exactly
    the conditions under which market makers have already widened and venues
    stay in line. The money is in moves nobody had priced. So a gate armed on
    this score catches 43 of 78 episodes and collects 183 of 2,151bps: over half
    the events, under a tenth of the money. No dwell, threshold or fee tier
    fixes an anti-correlation. A gate must be priced against measured capture,
    never against the label it was fitted on, and `walk_forward_gate`'s
    `hurdle_bps` is an argument rather than a default for this reason.

26. **Funding on a hedged book is a credit, and charging it as a cost buries the
    strategy on an assumption with the wrong sign.** The deployment gate charged
    carry at 3.00bps/day, sourced as "perp funding at its long-run average".
    The magnitude was close — measured mean funding on the panel is
    +2.98bps/day — but the direction was backwards. To take a dislocation you
    must park USD *and* BTC on both venues; the parked BTC is unwanted long
    delta, and hedging it means shorting a perp, which *receives* funding on the
    86.2% of bars where funding is positive. Net carry is
    `risk-free opportunity cost on the whole book − funding earned on the BTC
    share`, which over 2020–2026 runs from +1.58bps/day (credit) to
    −1.37bps/day (cost, unhedged). Charging a flat −3.00 put 6,858bps of phantom
    cost against a 2,151bps opportunity, and the always-armed row was the one it
    buried hardest. Any carry number in this repo states whether the book is
    hedged and what risk-free rate it assumes, because the sign depends on both.

27. **Cross-venue dislocation capture is a fill-rate trade, and the alignment
    grid is a floor on what can be measured about it.** Sweeping round-trip
    latency at VIP fees over the 78 episodes: capture goes 7.33, 6.95, 2.99,
    0.94, 0.34, 0.12, 0.01 bps per armed day at 10/25/50/100/200/400/800ms. The
    decomposition says why — `bps per completed round trip` is flat at ~1.10
    from 10ms to 100ms, while the fill rate collapses from 67% to 5.5%. Speed
    does not make each fill richer; it decides whether there is a fill. Two
    measurement limits bound this: venues are aligned on a `grid_ms` lattice and
    fills are looked up at the landing timestamp, so rungs inside one cell are
    not separable (the 10ms and 25ms rungs draw identical attempt counts, and
    the curve is flat between them); and the earlier 2,151bps headline was taken
    at `grid_ms=100`, which floors landing resolution at 100ms no matter what
    the latency profile says — it was a 100ms number, which is exactly where the
    50ms sweep reproduces it (2,149bps). Resolving a sub-50ms stack needs book
    data this repo does not hold at this span (CONTRACT 2), so the fast rungs
    are an upper bound and are reported as one.

28. **A cost measured only on the days the opportunity exists is not a cost per
    day, and the quiet days were not measured.** Capture is summed over the 71
    cached cascade days but carry runs over all 2,286 days you must stay armed,
    so every per-day figure here assumes the other 2,215 days contribute zero.
    That assumption is not a conservative floor. On the cascade days themselves
    the hours *outside* the episode window are median −1.10bps and lose on 67%
    of days, totalling +379bps only on the strength of a few winners. Quiet days
    plausibly sit near zero and can subtract. Pulling 2,286 days of trade tape
    is the only way to close this, and until it is closed the latency verdict
    below is conditional on it.

29. **The edge decayed, and the only honest comparison holds the move threshold
    fixed across eras.** Measuring the recent regime needed more than the 16
    episodes the 2% label leaves in 2024-2026, so the threshold was dropped to
    1% (102 episodes). Comparing that against the 2% full-history number would
    have mixed the threshold change into the regime change, so BOTH eras were
    re-pulled and re-measured at 1% — 263 extra venue-day tapes, 0 skipped. At
    that fixed threshold and a 50ms round trip, capture per armed day runs
    6.05bps pre-2024 against **1.48bps in 2024+, a ratio of 0.24x**. On 2025-2026
    alone it is **0.72bps/day**. The decay is monotone in the obvious direction
    and is not an artifact of the label.

    The recent regime is *higher quality* and *smaller*: at 50ms only 16% of
    2024+ episodes lose against 60% pre-2024, the median flips from −0.20 to
    +0.83bps, and the fill rate rises from 36% to 58% — deeper books mean that
    when a genuine 3σ dislocation does appear you can actually get both legs.
    Fewer, better, and not enough of them.

    Netted against measured carry on 2025-2026 at 50ms: **+4.4%/yr** crediting
    the full-history funding average, **+0.4%/yr** on 2026's actual funding, and
    **−1.4%/yr unhedged**. A 4% risk-free rate is available with no exchange
    counterparty risk, no colocation spend and no operational burden, so the
    strategy as measured has decayed to approximately its own opportunity cost.
    Any future claim that this edge is live must re-run the fixed-threshold era
    split first, because the full-history figure is now known to be carried by
    2021 and 2023 and is not a forward estimate.

30. **The Aave liquidation edge did not decay, and two silent data bugs said it
    did.** The four-year V3 Ethereum pull is 35,134 `LiquidationCall` events,
    blocks 16,521,648-26,577,475 (2023-01-30 to 2026-12-07), 41 of 41 chunks
    with no holes, 34,413 of them priced. Unlike the cross-venue spread of
    CONTRACT 29, this bonus *cannot* compress: it is a governance parameter, and
    read at each year's own median block it is identical in all four years
    (bonus 0.05, liquidator 0.045, protocol fee 0.10). Revenue over debt is
    therefore flat by construction — 473, 487, 505, 483bps — and says nothing
    about competition. The only channel competition can act through is the
    priority fee, which is why this measurement needs gas receipts and not just
    the event log.

    Two bugs each produced a confident false answer before this one:

    - Binance switched `open_time` in the bulk klines files from milliseconds to
      microseconds partway through 2025, and the units differ only by magnitude.
      Sniffing the unit once over the concatenated history reads it off whatever
      months are present, so one microsecond month sent every millisecond month
      to **January 1970**, where no event date can join to it. Nothing looked
      wrong: the series returned, had a plausible length, covered today. It had
      merely emptied `eth_px` for 2023 and 2024, which made gas cost exactly $0
      in those years, which gave the earliest liquidators 100.0% margins and a
      gas share of gross reading **0.0% -> 0.0% -> 3.7% -> 2.8%** — i.e. "the
      competition arrived in 2025". Sniff the unit PER FILE: 671 garbage days
      became 1,461 real ones.
    - The monthly archive only publishes a completed month, so it lags by up to
      five weeks. That missing tail was **43% of all 2026 events**, the one year
      the question turns on, every one of them unpriced. Backfill from the daily
      files, and measure completeness against TODAY rather than the series' own
      last day — a series that simply stops short looks perfectly continuous
      when you only check for holes between its first and last entry.

    Any per-year claim off this module must first assert that the price series
    covers the event span. A missing price here does not read as missing, it
    reads as free.

31. **Competition intensified ~7x; blockspace got ~57x cheaper, and that is the
    whole reason this edge still pays.** On correct prices the gas share of
    gross *falls* — 4.2%, 5.1%, 3.7%, **2.5%** — while every measure of
    competitive pressure rises: entrants 39 -> 57 -> 152 -> **537**, events
    468 -> 16,655, gross $0.72M -> **$67.3M**, HHI 2,708 -> 844. Taking each
    year's 10th-percentile liquidation gas price as the ambient level, the
    median priority multiple a liquidator pays goes **3.10x -> 6.52x -> 12.80x
    -> 23.04x**, and on above-median-value events **4.4x -> 36.6x**. Liquidators
    are bidding roughly 7x harder than in 2023. The ambient level simply fell
    faster, from 10.28 to **0.18 gwei**.

    Hold each event's own priority multiple and put it back on 2023 blockspace
    and the business dies: gas would be **90.7% of gross in 2025 and 139.5% in
    2026**, with 62% of individual events losing money against 13.9% actually.
    So this is not a durable edge, it is a *levered* one — long cheap Ethereum
    blockspace. The L2 migration subsidises it, and a base-fee reversion to 2023
    levels ends it at current bidding intensity without the bonus, the volume or
    the entrant count changing at all. State the ambient gas assumption whenever
    quoting these margins.

    Three limits, none of which flatter the conclusion. The log holds **winners
    only**, so every loser's priority fee and every reverted attempt is absent
    and the measured cost share is a floor, not the cost of entry. A liquidator
    paying a validator through an MEV bundle rather than a priority fee does not
    show that payment in `effectiveGasPrice` at all — the largest earner here
    took $25.6M of gross on $9,395 of lifetime gas, which no amount of skill at
    position selection fully explains and which this measurement cannot resolve.
    And `0x1f2f10d1..f387` is the visible shape of the bid-away: 2,345 wins,
    $2.48M gross, **$2.18M of gas**, a 12.1% margin.

32. **Winning more is what fixes liquidator economics, and almost nobody gets
    the chance.** Bucketed by lifetime wins, the share of liquidators who are
    net-negative runs **42% at one win, 26% at 2-9, 11% at 10-49, 5% at 50+**,
    and the median margin runs 51.7% -> 93.4% -> 97.7% -> 98.5%. Bidding harder
    does *not* substitute for scale: across the 104 liquidators with 50+ wins,
    the priority multiple correlates **−0.281** with margin and only **+0.165**
    with revenue per event, so the aggressive bidders are the marginal players,
    not the winners. Of 721 liquidators, exactly **one** was active in all four
    years and seven in three; 666 appear in a single year with a median of four
    wins each. This is a steep-infrastructure business with heavy churn at the
    bottom, not a flat competitive market — which also means the 9-of-28 loser
    count from the 2025-10-10 cascade window was not a cascade-day artifact but
    the ordinary state of the tail.

33. **The cascade signal is tradeable in exactly one direction, and the model is
    not what makes it work.** Shorting into a predicted cascade LOSES, and loses
    more the more confident the score: at the 99.5th score percentile and a
    60-minute hold the short returns **−28.8bps** (day-clustered CI −53.4 to
    −7.4), falling to −61.6bps at four hours. The reason is mechanical — the
    features are trailing (vol, liquidations, flow), so a high score means the
    move is already underway, and what follows is the bounce. Table A and table
    B of this measurement are one phenomenon seen from two sides.

    The bounce pays, and it pays in proportion to the damage. Entering long when
    a trailing hourly drop is FIRST OBSERVED (never at the trough, which is only
    knowable afterwards), non-overlapping entries, net of the 3.4bps vip perp
    round trip:

        drop <= -2%   1,102 trades / 581 days   +10.7bps   CI  +3.1 .. +18.3
        drop <= -3%     364 trades / 235 days   +35.0bps   CI +18.2 .. +52.1
        drop <= -5%      76 trades /  60 days  +155.4bps   CI +93.7 .. +220.7

    **The model contributes nothing on its own.** Score alone, at the 90th and
    99th percentiles across 1h/2h/4h holds, returns +1.3, +2.2, +4.6, +7.8, +4.8
    and +3.4bps — every single CI straddles zero. Adding the score as a filter on
    top of the drop moves 60-minute capture from +10.7 to +14.4bps with heavily
    overlapping CIs. So the tradeable object is a one-line price rule, and the
    21-feature purged-walk-forward apparatus with AUC 0.84 is at best a marginal
    filter on it. Any future claim that the model is required must beat
    `ret_1h <= -x` head to head, which it does not currently do.

    This also explains why it works at all, and closes the loop with CONTRACT 25.
    Market makers are not forecasting the cascade, they are withdrawing from it,
    and measured depth confirms it: at the entry bar the book inside 0.2% of mid
    is **0.67x / 0.57x / 0.30x** normal at the 2/3/5% thresholds while 1-hour
    realized vol runs 4.1x / 5.0x / 11.9x. The reversal premium IS the liquidity
    they stopped providing. You cannot beat a market maker to the dislocation
    (that was the arb, and it is gone), but you can take the other side of their
    absence an hour later. Same signal, opposite use, and the one use that does
    not require anyone to be slower than you.

34. **The reversal's binding constraint is frequency, and its risk is the 27%.**
    The 5% rule is the only threshold with a real margin of safety: it survives
    50bps of slippage (+102bps) where the 2% rule dies at 25bps (−17.7bps), and
    it is not one lucky day — the best day is 7% of the total, the top three 21%,
    and the median day is +148.7bps across 61 days. Measured depth says the
    slippage ladder is not optimistic: even at a 5% drop there is **$22.9M inside
    0.2% of mid and $116M inside 1%**, so a modest size pays far less than the
    25bps rung. It is positive every single year (2020-2026: +148, +145, +50,
    +188, +215, +461, +232bps) and the recent years are the best.

    Two things stop this being a business as stated. It fires about **13 times a
    year** on BTC — 78 trades in six years, and only 14 of them since 2024, with
    n=3 in each of 2025 and 2026. So the recent strength rests on six trades, and
    the per-year figures above must be read with that in mind. And the losing
    27% is real: p5 is −225bps and the worst single trade is **−495bps** on a
    one-hour hold, which is survivable only with position sizing decided in
    advance. The win/loss ratio of 1.76 is the healthiest number in this repo,
    but 13 shots a year cannot compound it.

    The fix for frequency is breadth, not a better model: the same rule across
    the liquid perp complex would multiply the shot count without touching the
    mechanism, since the liquidity withdrawal it monetises is not BTC-specific.
    That is the next measurement, and until it is run, no annualised return
    should be quoted from the 5% rule at all — 13 trades a year on one asset is
    a result about per-trade edge, not about a P&L.

35. **Breadth on the reversal is real, but it is 27x not 73x, and the difference
    is the whole lesson.** The rule was run on 20 Binance perps, 12,145,004
    5-minute bars, 2020-01 to 2026-11. At the 5% threshold it fires **6,543
    times against BTC's 89** — 946/yr against 12.9/yr, and it is positive on
    **20 of 20 symbols** (mean +35 to +131bps net of the 3.4bps vip round trip,
    BTC the single best at +131).

    Counting trades is the wrong measure and would have overstated this by 2.7x.
    77% of trades land in hours where another asset also fires, the mean
    pairwise correlation of same-hour returns is **+0.628**, and at that
    correlation the 5.61 simultaneous positions an average multi-asset hour
    offers are worth **1.44** independent ones. Stacking twenty correlated
    longs into one hour is leverage wearing breadth's clothes: it improves every
    per-trade statistic while making the book strictly more dangerous.

    The honest unit of opportunity is therefore the distinct firing HOUR, and on
    that measure breadth is still a real and large gain: **2,385 firing hours,
    346/yr against BTC's 12.9**, on 910 distinct days. One equal-weight position
    per firing hour returns **+71.1bps** net of fees (day-clustered CI +57.3 to
    +84.4, 63% up, median +77.4), which is +15,894bps/yr of deployed notional at
    25bps slippage and still **+7,269bps/yr at 50bps**. The 3% threshold does
    not survive that: it is +15,155bps/yr at 25bps and **−16,919 at 50bps**, so
    the threshold choice, not the universe size, is what decides whether this
    is a strategy.

    Two biases both point the same way and neither is corrected. The 20 symbols
    are liquid TODAY, so this buys every 5% crash in assets that went on to
    survive, which is the single most serious weakness in the figure and is not
    fixable with this data. And measured depth justified the 25bps rung on BTC
    only; a small alt in a crash is thinner than BTC in a crash and no depth was
    pulled for them. The correlated tail is also worse than BTC's alone: the
    worst basket hour is **−2,910bps** and the 5th percentile −424bps, because
    the same correlation that makes breadth partly illusory makes the bad hours
    arrive everywhere at once.

36. **`to_datetime(...).astype("int64") // 10**6` does not return milliseconds,
    and this repo had already written that down before I did it again.** On
    pandas 3 a datetime64 column carries an inferred unit rather than always
    nanoseconds; these klines infer MICROSECONDS, so the idiom yields SECONDS
    labelled as milliseconds and silently dates 12.1M bars to 1970-01. The bar
    counts were right, the closes were right, and every symbol's coverage line
    read `1970-01 -> 1970-01`.

    `data/align.py` carries the comment "Do not replace this with
    `idx.astype("int64") // 1_000_000`. That hardcodes..." and `tests/
    test_engine.py` and `tests/test_gate.py` each hold a regression guard for
    exactly this, one of which states that the expression "returns SECONDS on
    this pandas". The conventions were in the codebase and the fresh script
    ignored them. Convert epoch units ARITHMETICALLY from the numeric column
    (`ot` if ms, `ot // 1000` if us), or force the unit with
    `.astype("datetime64[ms]")`; never infer it. A new script in the scratchpad
    is not exempt from the repo's own hard-won conventions, and the cost of
    re-learning one is an entire pull.

37. **Selling crypto vol is paid, and paid roughly twice as well right after a
    cascade.** Deribit's DVOL index against the 30-day realized vol that
    actually followed, 2,048 days from 2021-03 to 2026-12, in annualised vol
    points:

        BTC   implied 59.5   realized 51.3   VRP +8.2   median +9.8   71% of days positive
        ETH   implied 73.5   realized 69.1   VRP +4.3   median +7.3   64% of days positive

    Conditioning on the same cascade definition the reversal work uses, a single
    day of −5% or worse:

        BTC   all days +8.2    day after −5%: +13.8 (79% positive)    quiet: +6.9
        ETH   all days +4.3    day after −5%:  +7.4 (62% positive)    quiet: +3.1

    This is CONTRACT 33's finding in a different instrument. Buying the price
    crash pays because price overshoots; selling the vol spike pays because
    implied overshoots. Two independent measurements, two different markets, the
    same mechanism — panic overpays — and they agree on the trigger.

    What this does NOT establish: DVOL is an index, not an instrument. Harvesting
    the premium means selling real straddles or variance and inherits bid-ask on
    the wings, margin, gamma and path dependency that an index cannot show, so a
    positive VRP is a necessary condition and not a P&L. And the tail is the
    entire risk: the worst single observation is **−45.3 points on BTC and
    −111.3 on ETH**. Selling vol into a crash that keeps going is the classic
    way this trade kills the book, the 77 BTC post-cascade days are thin, and
    nothing here justifies a naked short — only a defined-risk structure.

38. **The BTC-ETH implied vol spread mean-reverts, monotonically, with a 4.5-day
    half-life.** ETH implied minus BTC implied, 5-day forward change in the
    spread bucketed by its own 60-day z-score:

        z <= -1.5     249 days   spread +10.4   5d change +0.93   58% narrowed
        -1.5 .. -0.5  500 days   spread +10.2   5d change +0.62   56% narrowed
        |z| <= 0.5    571 days   spread +13.1   5d change -0.03   55% narrowed
        0.5 .. 1.5    438 days   spread +17.5   5d change -0.62   58% narrowed
        z >= 1.5      226 days   spread +21.3   5d change -1.69   69% narrowed

    Monotone in the right direction across all five buckets, strongest at the
    extremes, spread autocorrelation +0.971 and a z-score half-life of 4.5 days.
    This is the best risk-adjusted shape found anywhere in this repo, and the
    reason is structural rather than statistical: it is market-neutral in vol.
    A short BTC-vol / long ETH-vol position has both legs repriced by the same
    cascade, so the −111 point tail that makes outright short vol dangerous
    largely cancels, which is exactly what the outright trade cannot do.

    Before any of this is tradeable it needs the thing DVOL cannot give: an
    actual Deribit options tape, to price the two straddles, the bid-ask on each
    leg, and the vega-matching between two different vol levels. A 1.7-point
    convergence is not large relative to crypto option spreads, so the whole
    question is whether execution eats it. That measurement, not another
    statistic on DVOL, is what would settle it.

39. **You cannot escape Aave crowding by changing chain: the queue is shorter
    elsewhere because the prize is smaller, and it shrinks faster than the
    queue.** Aave V3's LiquidationCall is identical on every deployment, so the
    same measurement runs anywhere. Six chains, each annualised by its own
    window:

        chain      window  events  liquidators    revenue $   ann. rev/liq $  median event $
        ethereum     180d   8,286          341   33,931,175          201,774             134
        base          30d   4,417          157      990,314           76,744              28
        polygon       30d   6,317          104      559,137           65,412              14
        avalanche     30d   1,991           68      227,947           40,785               8
        arbitrum     180d   6,931          201    1,086,145           10,958              25
        optimism     180d   6,087          113       80,846            1,451               0

    **Ethereum pays 2.6x the next best chain per liquidator.** Optimism has
    three times FEWER competitors and 139x worse revenue per liquidator; it has
    6,087 liquidations and $80,846 of total bonus across six months. The 341
    liquidators on Ethereum are not an inefficiency to route around, they are a
    correct signal about where the money is.

    The median event is the tell and it is the number to quote: **$134 on
    Ethereum against $0-28 everywhere else.** An L2 liquidation whose gross
    bonus is eight dollars cannot pay for a transaction on any chain, so most
    of the L2 "opportunity" is dust that exists only because clearing it is
    nearly free. Two further corrections both widen Ethereum's lead rather than
    narrowing it: the 30-day windows are annualised off November-December 2026,
    when ETH fell from $2,255 to $1,330, so base, polygon and avalanche are
    measured over an unusually violent month and their annualised figures are
    overstated; and no gas is charged anywhere here, which on an L2 is mostly
    the L1 data fee and would fall hardest on exactly those dust events.
    Avalanche additionally has 494 of 1,991 events unpriced.

    So crowding is a symptom, not the problem, and venue selection is not the
    lever. What CONTRACT 32 already said stands: scale fixes the economics
    (net-negative share 42% at one win, 5% at 50+) and access beats speed. The
    avenue worth exploring is not the same auction on a cheaper chain but a
    protocol whose liquidation is NOT a public gas auction -- a Dutch auction,
    or a non-EVM ordering model such as Solana's leader-based one -- because
    that changes the competitive structure rather than just the postcode.

40. **The BTC/ETH vol spread is real, loses to bid-ask at the threshold it was
    found at, and only survives at |z| > 2.5 -- roughly ten times a year.**
    Deribit quotes `bid_iv`/`ask_iv` in annualised vol points, the same unit as
    the edge, so the comparison needs no conversion. Live ATM straddles:

        ~17d   BTC half-spread 0.86   ETH 0.72   round trip 3.17pts
        ~52d   BTC half-spread 0.50   ETH 0.58   round trip 2.16pts

    Against the 1.69pt convergence CONTRACT 38 measured at z>1.5, that is 1.9x
    and 1.3x the edge. **As a taker at the z>1.5 trigger the trade is simply
    unprofitable**, and that verdict comes from quotes rather than an assumption.

    But the edge scales faster than the cost, so the correct trigger is further
    out. Convergence signed toward the mean, against the cheaper 2.16pt cost:

        |z| 1.5-2.0   298 days   5d +0.91   61% hit   0.42x cost
        |z| 2.0-2.5   120 days   5d +1.35   62% hit   0.62x cost
        |z| > 2.5      60 days   5d +3.10   77% hit   1.43x cost
        |z| > 3.0      20 days   5d +4.48   95% hit   2.07x cost

    So it is the same shape as every other survivor here: it works, and it is
    rare. |z|>2.5 is 2.9% of days, about 10 a year.

    Four things that make this thinner than it looks. Those are DAY counts, not
    episode counts, and extreme-z days cluster, so 60 days is perhaps 15
    independent episodes and the 20 days above z=3.0 fewer still. Deribit's
    option fee (0.03% of underlying, capped at 12.5% of premium) is NOT in the
    2.16, and across four legs adds roughly 0.2-0.4 points, cutting the z>2.5
    coverage to about 1.2x. The edge was measured on 30-day DVOL while the
    quotes priced are 17- and 52-day, a horizon mismatch. And a patient entry
    posting inside the spread rather than crossing it would change this verdict
    more than any other single factor -- which makes execution style, not
    signal research, the next thing worth measuring.

    Recorded for completeness: at the time of pricing BTC DVOL 77.3, ETH 82.3,
    spread +5.0pts, 60-day z −1.78 — a live signal, but on the weaker side
    (z<=-1.5 narrows 58% of the time against 69% on the high side).

41. **A funded prop account is a knock-out call, the option is underpriced on
    every term sheet measured, and the rulebook rather than the barrier is what
    the firm is actually selling.** The fee is the premium, the starting equity
    the strike, the max-drawdown limit a knock-out barrier. Written that way the
    sizing question has a closed form, now in `core/barrier.py` with six tests:

        E[gross banked before breach] = (sigma^2 / 2mu) * (exp(2*mu*dd / sigma^2) - 1)

    from a ladder argument on gambler's ruin between the high-water mark and the
    barrier. Three consequences, each checked by Monte Carlo:

      * **A driftless account banks exactly `dd`, at any bet size.** Verified to
        +0.7% at a per-step vol of 1% of `dd`, +2.2% at 3%, +6.2% at 10%. The
        error is positive and scales with step size because discrete monitoring
        lets a path survive an excursion continuous monitoring would kill, so
        real accounts sit slightly ABOVE this bound rather than below it.
      * Everything depends on the exponent `2*mu*dd/sigma^2`, which is
        exponential in a positive edge and caps a negative one below `dd`.
      * **Kelly inverts.** Size scales `mu` linearly and `sigma^2`
        quadratically, so the exponent carries a `1/s`: an edge is worth
        exponentially more at small size, while a NEGATIVE-edge trader maximises
        expected payout by betting as large as allowed, rising toward `dd` but
        never past it. Confirmed in the full rulebook simulation on the real
        return distribution -- a retail-cost trader's EV improves monotonically
        from −$500 to −$290 as size goes 0.1x to 1x. It is still negative; the
        direction is the point.

    Priced on 40k paths over three years, $100k account, bootstrapping the
    measured −5% reversal basket (347 trades/yr, +71.1bps, std 344bps, worst
    −2910bps) with its real inter-trade gaps. **The zero-edge column is the
    load-bearing one**, because a coin-flipper's EV measures the firm's own
    mispricing and does not depend on any edge existing:

        sheet                         fee    zero-edge EV   retail EV   best size
        A two-phase, 10% static DD    $500        +$1,966       −$290       0.15x
        B one-phase, NO daily limit   $600        +$5,104       +$654        0.3x
        C instant funding, trailing  $1,000       +$1,781       −$209        0.1x
        D two-phase + consistency     $500        +$1,583       −$460       0.15x
        E trail-to-breakeven          $700        +$1,163       −$453       0.15x

    So the option is worth 2–10x its premium to someone with no edge at all, and
    is still negative for someone paying 40bps a round trip on four of the five
    sheets. Cross-checked against the closed form: for sheet A a driftless
    account passes a static-DD phase with probability `dd/(dd+target)`, giving
    P(funded) = 0.556 x 0.667 = 0.370 and a predicted EV of $2,463 against
    $1,966 simulated (−20%). Two independent routes to the same number.

    **Ablation on sheet D, which rule is the defence** (zero-edge EV, size
    re-optimised per row): phase targets **+$5,019**, daily loss limit +$1,254,
    doubling the drawdown +$734, consistency rule +$373, minimum trading days
    +$35. Removing everything is +$8,932 -- more than the parts sum to, so the
    rules are complementary rather than independent. Two further results worth
    keeping: with all rules off the zero-edge optimum jumps to the top of the
    size grid, which is the inversion made visible; and switching a static
    drawdown to a pure trailing one COSTS the trader $585, so `dd_kind` matters
    as much as the headline percentage.

    **What actually kills these accounts is the left tail, not bad sizing.** At
    0.2x notional one trade in the book is −5.8% of the account and breaches a 5%
    daily limit by itself; the chance of meeting one inside three years is 35%,
    and 95% at 0.3x. A fitted normal gets this wrong in both directions at once
    (0.29% against 0.00% at 0.3x, but 3.86% against 4.84% at 1x), which is why
    the simulation bootstraps real trades instead.

    The measured edge clears the breakeven by a wide margin and survives the
    slippage range of CONTRACT 35: at 0.2x, EV is +$72,287 at 0bps slippage,
    +$39,621 at 25bps and +$13,152 at 50bps. That column inherits CONTRACT 35's
    survivorship bias, so the defensible claims here are the zero-edge and
    retail ones.

    NOT priced anywhere above, and every one favours the firm: counterparty risk
    (most of these firms run a simulated book and pay from fee revenue, making a
    denied withdrawal the dominant real risk), behavioural failure, the firm's
    own spread markup, and the serial correlation of trade arrivals, which
    bootstrapped gaps preserve in distribution but not in clustering.

42. **Funding after a cascade goes the opposite way to the obvious guess, the
    carry that collects it is mechanical rather than lucky, and it has not been
    available since 2024.** The hypothesis was that a long-liquidation cascade
    leaves funding NEGATIVE -- forced longs flushed, shorts crowded -- so a long
    perp against short spot would be paid to absorb it. Measured, funding roughly
    DOUBLES POSITIVE instead:

        state              entry funding (ann)    24h funding to a LONG perp
        baseline                       +10.9%                        -2.98bps
        after a -3% hour               +25.7%                        -4.32bps
        after a -5% hour               +27.1%                        -5.20bps
        after a -7% hour               +40.1%                        -3.77bps

    The crowded side does not flip. The longs who survive a cascade pay MORE to
    stay long, so the carry direction is SHORT perp / LONG spot -- which is also
    the cheap side, because long spot needs capital but no borrow.

    The elevation does not decay the way a shock should. Per 8-hour settlement
    after a -5% hour it runs +2.03, +1.49, +1.73 ... +2.23 at #12 and +1.33 at
    #21, against a flat +0.99 baseline: still elevated seven days later. Whatever
    a cascade does to positioning is not unwound inside a week.

    **Funding and basis are one quantity, which is why the hold must be long.**
    The funding rate is built from the perp's premium, so collecting elevated
    funding means holding a premium that mean-reverts against you. Share of the
    funding handed back by the basis move after a -5% hour: **83% at 24h**, 31% at
    72h, 11% at 168h, with corr(funding, basis move) = −0.356 at 24h. Funding
    accrues linearly while the basis move is a one-off, so the identity bites at
    short holds and washes out at long ones. At 24h the trade is a coin flip after
    fees; at 336h the cascade-triggered carry nets +47.1bps (−5%) and +54.4bps
    (−3%) against +20.9bps unconditional.

    **The cascade is the wrong trigger. Funding itself is the right one.** With
    entries declustered by the FULL HOLD so no two positions coexist (the
    overlapping version reported 4,027 entries for a 72h hold and CIs far too
    tight):

        trigger              hold   trades   NET bps        95% CI    % up   worst   capital-time
        always on            336h      163     +20.9   +12.5..+30.6     60%     -62           100%
        funding_ann > 30%     72h       92     +31.4   +26.4..+37.0    100%      +3            12%
        funding_ann > 30%    168h       50     +65.7   +50.8..+82.5    100%     +14            15%
        funding_ann > 30%    336h       29    +120.9  +87.8..+158.3    100%     +17            18%
        funding_ann > 100%   336h        9    +217.8  +148.3..+292.4   100%     +94             6%

    The conditional trigger earns the same per YEAR as always-on (+560 vs +545
    bps/yr) while holding a position only **18% of the time**, so per unit of
    committed capital it is about 5.6x better. **The 100% hit rate is mechanical,
    not a fluke**: a 30%-annualized rate that merely persists pays 24.7bps over
    72h against 8.7bps of cost, so the basis must move 16bps -- roughly 3 sigma --
    against you to lose. A near-perfect hit rate is the predicted outcome, and
    that is the reason to believe it rather than to distrust it.

    **And it is currently dormant.** Share of bars with funding above 30%
    annualized, and the always-on carry, by year:

        year   bars >30%   mean funding ann   basis sigma   always-on carry
        2020      15.25%             +15.7%          6.00            +13.4%
        2021      31.00%             +30.6%          7.91            +24.1%
        2022       0.00%              +4.2%          1.90             -1.3%
        2023       2.28%              +7.9%          4.11             +2.6%
        2024       7.47%             +11.9%          5.28             +6.5%
        2025       0.00%              +5.1%          1.24             -0.4%
        2026       0.00%              +3.4%          0.99             -2.0%

    The trigger has not fired at all in 2022, 2025 or 2026, and the unconditional
    carry is NEGATIVE in 2025 and 2026 because mean funding (3.4%) now sits below
    the risk-free rate. The +5.4%/yr all-sample figure is carried entirely by
    2020-21 and 2024. Basis volatility has compressed 8x, from 7.91 to 0.99bps.
    This is CONTRACT 31's shape again: the mechanism never broke, the opportunity
    drained as the market matured.

    One negative result worth keeping: triggering on a perp DISCOUNT instead
    (`basis_z < -2`) loses −7.04bps at 24h and −4.52 at 72h over 7,724 entries.
    Perp discounts do not mean-revert profitably, which agrees with what the
    cross-venue work already found about dislocation levels.

    NOT priced here, per core/fees.py and CONTRACT 26, and neither is zero: margin
    top-ups when a rally moves against the short perp, and venue counterparty
    risk. The measured P&L assumes the perp leg is never force-liquidated, which
    needs margin beyond the spot notional and so lowers return on total capital.
    Delta-neutrality is also why this carries none of the −495bps directional tail
    of the outright reversal trade: that is construction, not measurement.

43. **The funding carry is a capacity story across the alt complex, not a bigger
    edge, and the trigger is just as dormant on all twenty names.** CONTRACT 42
    measured the funding-triggered cash-and-carry on BTC and found it dormant.
    The natural objection is that perp leverage crowding migrated to alts rather
    than disappearing. Measured across twenty USDT perps (BTC, ETH, BNB, SOL,
    XRP, ADA, DOGE, AVAX, LINK, DOT, LTC, ATOM, NEAR, APT, ARB, OP, SUI, INJ,
    TIA, FIL), 130,091 funding settlements from 2020-01 and 997,320 hourly
    perp-vs-spot basis observations: it did not migrate, it drained everywhere.

    Each settlement is annualized by its OWN `funding_interval_hours`. TIAUSDT
    settles 4-hourly for its entire history (6,756 settlements) and SOLUSDT has a
    2-hourly stretch of 99. Annualizing the whole complex at BTC's 3*365 would
    have overstated TIA by exactly 2x and manufactured the migration this
    invariant reports is absent.

    This pipeline is an independent replication of CONTRACT 42, built from
    separately fetched funding files and an hourly spot-vs-perp basis rather than
    the 1-minute panel. Restricted to the panel's window it reproduces the BTC
    result to within 0.1bps: 29 entries, +121.0bps net, 100% up, +562bps/yr, 18%
    capital-time, against the stored 29 / +120.9 / 100% / +560 / 18%.

    AVAILABILITY. Share of settlements with `funding_ann > 30%`, complex-wide:
    20.9% (2020), 34.0% (2021), 0.01% (2022), 4.9% (2023), 11.1% (2024),
    **0.05% (2025), 0.00% (2026)**. No name is an exception. The highest 2025-26
    availability of any of the twenty is 0.19% (XRP). Counting firings rather
    than shares: **19 of the 20 names fired ZERO times in 2026** and the
    exception is a single BNBUSDT settlement; across 2025-26 together 14 of 20
    fired not once, and the entire complex managed 13 firing settlements in two
    years against thousands in 2021.

    PER-TRADE EDGE IS THE SAME EVERYWHERE, so the complex buys capacity and
    nothing else. At the `>30%` trigger and a 336h hold, non-overlapping per
    name, net of the 5.4bps pair round trip and 1.096bps/day risk-free forgone:

        book            names  entries  net bps  bps/yr   mean concurrent  bps/yr PER UNIT HELD
        BTC only            1       36   +122.1    +651              0.20                +3,186
        BTC + ETH           2       77   +131.9  +1,505              0.44                +3,441
        the 5 majors        5      198   +116.9  +3,430              1.12                +3,051
        complex (20)       20      606   +125.5 +11,263              3.44                +3,273

    The 17x in `bps/yr collected` is 16.8x the capital deployed, not a better
    trade: per unit of continuously committed capital every book pays about
    +3,200bps/yr. What twenty names buy is occupancy -- at least one position
    open 41% of calendar time against BTC's 20%. That is a capacity argument for
    a twenty-name monitor and not an edge argument, and it is the honest reason
    to prefer one.

    WHY IT DIED is loss of PERSISTENCE, not only of frequency. Annualized funding
    at the nth settlement after a firing, pooled across names by era:

        era         firings    #1     #9    #21    #42   mean 1-42   14d funding earned
        2020-2021       358  +60.7  +53.9  +39.5  +39.8       +45.6           +173.8bps
        2022-2023       103  +25.2  +20.5  +20.9  +13.8       +18.4            +70.1bps
        2024            138  +38.7  +31.9  +25.8  +32.2       +29.2           +112.8bps
        2025-2026        10   +2.7   -1.3   -0.9   +5.8        +1.7             +9.2bps

    CONTRACT 42 found the BTC elevation flat out to settlement 21. The ten
    firings left in 2025-26 do not do that: funding is back to roughly zero by
    the next settlement and oscillates about it, so a firing is now a spike
    crossing a threshold rather than a crowded book. Those ten earn +9.2bps of
    funding over fourteen days against 20.7bps of fees and forgone risk-free, so
    the pooled 2025-26 book is **−10.7bps with a 95% CI of −21.4..+9.2** against
    +160.5bps in 2020-21. The edge survives alt slippage in the era it existed
    (+125.5 / +115.5 / +100.5 / +75.5bps at 0/10/25/50bps of extra round trip)
    which is what makes the 2025-26 row a regime statement rather than a cost one.

    TWENTY NAMES WERE NEVER TWENTY BETS. Mean pairwise correlation of annualized
    funding across the complex is +0.48 over the full sample and +0.75 in 2024,
    so n_eff = n/(1+(n-1)rho) is **1.99 full-sample and 1.32 in 2024**. Only 38%
    of all firings land on a settlement where BTC is quiet. The capacity is real;
    the diversification mostly is not.

    WHAT REPLACED THE CROWDING is a two-sided perp, not an empty one. The share
    of settlements pinned AT the 10.95% base interest rate (zero premium) FALLS
    rather than rises -- BTC 42% in 2024 to 9% in 2026 -- while the negative share
    rises from 14.2% to 35.7%. The premium did not go to zero; it started going
    negative. Five names now run persistently negative over 2025-26 (APT −9.04%,
    ATOM −8.84%, INJ −4.63%, DOT −1.26%, TIA −0.93% mean annualized, APT negative
    for a 58-day unbroken run), which is the same mechanism with shorts crowded
    instead of longs.

    The mirror trade (long perp / short spot) is NOT priced here and no claim is
    made about whether it clears. It needs a spot borrow the cash-and-carry does
    not, there is no borrow-rate history in this repo or on data.binance.vision,
    and Binance's margin-rate endpoints are signed while this repo holds no keys
    by design. What the data does support is the threshold: it would have to beat
    8.98% on APT, 8.79% on ATOM and 4.57% on INJ. Treat a positive threshold as
    "worth pricing", never as an edge -- the quantity it must beat is the one
    thing here that has not been measured.

    Listing burn-in is 30 days per symbol. FIL's launch month alone holds 261
    hours beyond ±100bps of basis, down to −35%, because perp and spot were
    barely the same market yet. Genuine later dislocations are KEPT, FTX
    included: SOL's 50 extreme hours in November 2022 are exactly the kind of
    event this repo exists to measure, and only 0.06% of all symbol-hours sit
    beyond ±100bps.

    NOT priced, same as CONTRACT 42 and for the same reasons: margin top-ups when
    a rally moves against the short perp, and venue counterparty risk (CONTRACT
    26). Alt perps add one more that BTC does not have, and it is not small --
    twenty concurrent positions on one venue is twenty times the counterparty
    exposure to the same venue, not a diversified book.

    A defect this measurement found in the repo's own code, now fixed:
    `data/panel.py:attach_funding` annualized every symbol with a literal
    `rate * 3 * 365`. That is right only for an 8-hourly perp, so on TIAUSDT it
    overstated `funding_ann` by 2x and on SOLUSDT's 2-hourly stretch by 4x,
    silently and in the flattering direction. It now annualizes each settlement
    by its own `funding_interval_hours` and keeps that column, with seven
    regression tests in `tests/test_funding_interval.py`. Nothing in the stored
    BTC results changes -- BTC has been 8-hourly for all 7,578 of its
    settlements -- but any alt panel built before this fix is wrong.

44. **Gating the funding carry on PERSISTENCE rather than level converts capacity
    into edge, and it is the single largest improvement measured on this trade.**
    CONTRACT 43 found the dead era's firings are spikes -- funding crosses 30%
    annualized and is back to zero by the next settlement. The rule that follows
    is to wait for the elevation to survive. Let `r[i]` be the number of
    consecutive settlements up to and including `i` with `funding_ann > 30%` and
    enter at `r >= k`; `k = 1` is exactly CONTRACT 43's rule, so the ladder is a
    strict generalisation and the `k = 1` row reproduces it.

    No look-ahead: `r[i]` uses only settlements realized and published at or
    before `i`, forward funding still sums settlements strictly after entry, and
    the basis is read at entry. The gate costs real money precisely because it
    cannot see forward -- it forgoes the first k-1 settlements of the episode.

    Pooled across the twenty names, 336h hold, non-overlapping per name:

        gate   entries  funding  NET bps/trade   95% CI        % up  worst  concurrent  bps/yr PER UNIT HELD
        k = 1      606   +140.4         +125.5  +109.6..+142.8  92%   -319        3.44                +3,273
        k = 2      484   +164.2         +149.3  +131.9..+167.3  96%   -235        2.75         +3,894 (+19%)
        k = 3      420   +177.6         +163.9  +145.0..+184.7  96%   -269        2.38         +4,275 (+31%)
        k = 4      372   +187.5         +173.5  +152.3..+197.0  97%   -287        2.11         +4,526 (+38%)
        k = 6      306   +201.7         +188.2  +162.7..+216.6  98%   -287        1.74         +4,910 (+50%)
        k = 9      232   +218.2         +204.8  +174.8..+238.5  99%    -92        1.32         +5,343 (+63%)

    Monotone in k on every column that matters. It holds WITHIN each era, so the
    gain is not era composition: 2020-21 +161 to +218 (k=6), 2022-23 +57 to +93
    (k=4), 2024 +96 to +135 (k=6). The rule was invented from 2025-26 behaviour,
    which makes 2020-24 out-of-sample with respect to how it was found.

    THE GATE SELECTS BIGGER EPISODES, it does not merely enter later. Waiting
    costs +5.8bps of forgone funding at k=2 and +36.0 at k=6, while funding
    collected after entry rises +140.4 to +201.7 -- so TOTAL episode funding rises
    from +140.4 to +237.7. Persistence is informative about magnitude.

    THE CLEAN EVIDENCE IS A DISJOINT SPLIT, because the ladder above is nested
    (the k=6 entries are a subset of the k=1 entries, so comparing their CIs is
    not a test of difference). Splitting the SAME k=1 entries by whether the run
    went on to reach depth k, day-clustered bootstrap of the difference:

        split    reached it  net bps   died first  net bps   difference   95% CI
        k = 2           349   +165.1          257    +71.6       +93.5   +67.5..+121.1
        k = 3           253   +191.3          353    +78.3      +113.1   +84.0..+143.7
        k = 4           204   +209.5          402    +82.8      +126.6   +94.7..+161.8
        k = 6           157   +239.1          449    +85.7      +153.4  +115.5..+193.2

    Every split clears zero. That partition uses a forward-looking `ahead`
    counter and is NOT a strategy -- it is the bound the live gate is chasing, so
    the gate cannot beat +239.1 and in fact reaches +188.2 of it. Together with
    monotonicity across six values of k, this is the defence against having
    picked k by searching.

    THE OBVIOUS OBJECTION DOES NOT BITE. Entering later means entering at a
    richer basis (+13.12bps at k=1 rising to +18.12 at k=9), which should mean a
    larger give-back. The 336h give-back stays NEGATIVE at every depth (−5.77 to
    −7.33), i.e. the basis keeps narrowing past entry and that small tailwind
    grows slightly with k. All of the improvement is funding.

    WHY IT WORKS is run length, and it is why the gate also refuses to trade in
    the dead era. Elevated runs pooled by era: 2020-21 median 2, mean 4.7, 22%
    lasting at least 6 settlements, longest 71; 2024 median 2, mean 4.6, 19% at
    least 6; **2025-26 twelve runs, median 1, mean 1.1, 92% of them a single
    settlement, NONE reaching 3, longest 2.** So at k=1 the gate takes the ten
    2025-26 entries that lose −10.7bps, at k=2 it keeps exactly one (XRP, +32.2,
    which is one trade and is reported as a count rather than a result), and at
    k >= 3 it takes nothing at all. Refusal is the behaviour wanted from a
    dormant-trigger monitor, and here it is a consequence of the same rule that
    raises return in the live era rather than a separate switch.

    ON BTC ALONE the gate points the same way but the sample cannot resolve it:
    +122.1 (k=1, 36 entries) to +150.0 (k=4, 23 entries), +23% per unit held,
    100% up through k=4 with the worst trade improving from +19 to +4, but the
    confidence intervals overlap heavily throughout. The evidence for this rule
    is the pooled complex; one name does not have the trades to show it.

    TAKEN WITH CONTRACT 43 these are two independent knobs on the same book:
    breadth buys CAPACITY at constant edge, persistence buys EDGE at reduced
    capacity. Twenty names at k=6 holds 1.74 concurrent positions at +4,910bps/yr
    per unit held, against BTC alone at k=1 holding 0.20 at +3,186 -- 8.7x the
    capital deployed AND 54% more per unit of it. Neither knob is free and they
    pull in opposite directions on occupancy, which is the whole design space
    this trade has.

    Unchanged and still not priced: margin top-ups against the short perp, venue
    counterparty risk (CONTRACT 26), and the fact that twenty concurrent
    positions on one venue is twenty times that venue's exposure.

    The gate is in the codebase as `signal/basis.py:persistence_gate`, built on
    `elevated_run_depth`, with nine tests in `tests/test_persistence_gate.py`.
    It is there for one reason: the forward-looking twin of `elevated_run_depth`
    ("how long does the run containing this bar last") is a one-character change
    away, reads more naturally, and inflates the result past anything tradeable.
    The tests assert causality directly -- truncating the series must not change
    any value that survives truncation -- along with monotonicity in k and that
    a NaN gap breaks a run instead of bridging it.

45. **The monitor is built, and from this location it reports CANNOT CONFIRM
    rather than a state.** `signal/monitor.py` plus `rift monitor` implement
    CONTRACT 42-44's spec with nothing left to decide: the twenty perps,
    `funding_ann > 30%`, armed only at k >= 3 consecutive elevated settlements,
    336h hold, declustered by the hold. It routes no orders and holds no keys.

    Three things it does that are not cosmetic:

    SILENCE AND BLINDNESS ARE DIFFERENT ANSWERS. The first version printed
    "Nothing armed" when all twenty symbols had failed to fetch, which is the
    one failure that makes a dormant monitor worse than none -- it reports calm
    when it could not look. The headline now has three states and "nothing
    armed" is a claim about the market that may only be made when every symbol
    was read fresh. Four tests cover it, including the exact all-fail case.

    STALENESS IS PART OF THE READING, AND BLOCKS ARMING. Each row carries its
    source and the age of its newest settlement; past 2.5 intervals it is STALE
    and cannot arm however deep the run, because a run read off old settlements
    may have broken since.

    THE INTERVAL IS MEASURED FROM THE DATA. The median gap between returned
    settlements, not an assumed 8h, so TIAUSDT reads correctly as 4-hourly. On
    this trigger the assumption would double a 4-hourly symbol and invent
    firings; CONTRACT 43 records it as a live bug already.

    MEASURED STATE, 2026-12-08: the live endpoint `fapi.binance.com` answers
    HTTP 451 from this location, so all twenty names fall back to the
    data.binance.vision monthly archive, which trails by 182h (7.6 days). Every
    row is therefore STALE and the sweep reports CANNOT CONFIRM. The archive
    values are consistent with CONTRACT 43 -- nothing near the trigger, the
    hottest name NEARUSDT at +10.95% (the base rate exactly) and five names
    negative down to INJUSDT at −29.78% -- but they are a week old and the
    monitor declines to call that a state. To run it properly it needs a host
    where the trading API is reachable; nothing about the trade changes.
