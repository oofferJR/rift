# Scope: closing the quiet-day gap — and the bigger hole it uncovered

> **Status: Job B is DONE** (see "Job B: does it still work in today's market?" in the README).
> 263 tapes pulled, 0 skipped, 471 episodes measured. Answer: capture has decayed 0.24x into the
> 2024+ era at a fixed 1% threshold, and 2025-2026 nets roughly the risk-free rate. **Job A (quiet
> days) is now moot for the deployment decision** — it was sized to resolve +/-0.25bps/day, and
> Job B moved the headline by ~4.5bps/day, which is 18x larger. Do Job A only if the recent-era
> number is ever revisited.

Every per-day number in the latency section divides capture measured on 71 cached cascade days by
all 2,286 days you must stay armed. That assumes the other 2,215 days contribute exactly zero
(CONTRACT 28). This is the scope for closing that.

Short version: **the quiet-day pull is cheap and mostly already answered, and it is not the thing
that decides this.** Scoping it surfaced a regime-decay problem that is larger, and cheaper to
measure. Recommendation is at the bottom.

## The decision threshold

The verdict to protect is vip/50ms, which nets **+1.89 bps/armed day** in the worst carry regime
(unhedged, rf 4%). Quiet days would have to contribute worse than **−1.95 bps/day** across the
2,215 unmeasured days to flip it. That is the number any measurement here has to resolve against —
not zero, and not some arbitrary significance level.

## What the full pull actually costs (measured, not estimated)

Both tapes are static CDN objects, one file per venue-day — no auth, no pagination, no rate-limit
ladder. This is the easy case, unlike the Aave RPC pull.

- `data.binance.vision/data/spot/daily/aggTrades/BTCUSDT/BTCUSDT-aggTrades-<day>.zip`
- `public.bybit.com/trading/BTCUSDT/BTCUSDT<day>.csv.gz`

Benchmarked on 12 fresh uncached days spread across 2021–2026:

| | per venue-day | per calendar day (both venues) |
|---|---|---|
| wall time | 2.6 s | **5.2 s** |
| on disk | 8.9 MB | **17.7 MB** |

Extrapolated to the 2,171 uncached days:

| | serial | 8 workers |
|---|---|---|
| download | **3.3 h** | ~30–45 min |
| disk | **40.5 GB** (817 GB free, no constraint) | same |
| pipeline compute afterwards | **~1.6 h** at one config | — |

So the full pull is affordable. It is still the wrong design.

## Why the full pull is the wrong design

**It would barely resolve the question.** Per-day capture on cascade days has an sd of **44 bps/day**
— the distribution is all tail. At that sd, even the complete 2,215-day pull gives a 95% CI of
**±1.83 bps/day** against a decision threshold of 1.95. You would spend 40 GB and 5 hours to land
just inside the margin.

**And it is largely already answered.** 44 non-cascade days were already in the lake. Running them
through the pipeline (vip, 3σ filter, repo default latency):

| | non-cascade days (n=44) | cascade days |
|---|---|---|
| mean | **−0.04 bps/day** | — |
| median | **+0.00** | — |
| sd | **0.62** | 44.0 |
| attempts/day | **7** | 218 |
| days with *exactly* zero capture | **26 of 44 (59%)** | — |

The 3σ deviation filter simply does not fire when there is no dislocation. The real sd is 0.62, not
44 — and at sd 0.62, **n=200 resolves to ±0.09 bps/day**, twenty times inside the threshold. The
expensive version of this measurement was expensive because of a sd borrowed from the wrong
population.

## The pilot's bias, which sets the real sample

34 of those 44 days are 2026. Split by era:

| era | n | mean bps/day | sd | attempts/day |
|---|---|---|---|---|
| pre-2024 | 6 | **−0.72** | 1.41 | **34** |
| 2024+ | 38 | **+0.07** | 0.30 | **3** |

The current regime is quiet because spreads have compressed and the filter rarely fires. The early
regime was active, and the six pre-2024 days lean negative. n=6 is not an sd estimate, so size the
real sample on a floored 1.5:

### Job A — quiet days, era-stratified

| era | target CI | days needed | download | disk |
|---|---|---|---|---|
| pre-2024 (1,246 days) | ±0.25 | **139** | 12 min | 2.5 GB |
| 2024+ (1,040 days) | ±0.25 | **6** | <1 min | 0.1 GB |

Call it **160 days** with vol-decile stratification inside each era: **~14 min download, 2.9 GB,
~7 min compute.** Resolves each era to ±0.25 bps/day, 8× inside the threshold. That is 7% of the
cost of the full pull for strictly more usable precision.

## The hole this uncovered, which is bigger

Capture by year (move-anchored 60 min, vip, 3σ filter):

| year | episodes | total bps | mean | median | % negative | share of all capture |
|---|---|---|---|---|---|---|
| 2020 | 4 | 8.5 | 2.13 | 2.25 | 25% | 0.4% |
| 2021 | 34 | **1,140.1** | 33.53 | 3.35 | 32% | **53.0%** |
| 2022 | 17 | **−147.5** | −8.68 | −6.63 | **100%** | −6.9% |
| 2023 | 7 | **811.8** | 115.97 | 68.50 | 0% | **37.7%** |
| 2024 | 10 | 225.0 | 22.50 | 11.90 | 20% | 10.5% |
| 2025 | 2 | 50.5 | 25.25 | 25.25 | 0% | 2.4% |
| 2026 | 4 | 62.7 | 15.69 | 6.82 | 0% | 2.9% |

Three things here matter more than the quiet days:

1. **2021 and 2023 are 91% of all capture.** 2021 alone is 53%, off 44% of the episodes.
2. **2022 lost money on every single one of its 17 episodes.** There is a whole year in which this
   strategy, as measured, never worked once.
3. **The current regime runs at a third of the headline.** 2024–2026 is 338 bps over 1,040 days =
   **0.325 bps/armed day**, against the 0.94 full-history figure the verdict was built on.

If you are deciding whether to deploy *now*, the 2024–2026 column is the relevant one and it is
built on **16 episodes**. That is the binding uncertainty, not the quiet days.

### Job B — recent-era capture at a lower move threshold

The 2% label is too rare to say anything about the current regime. Dropping the threshold gives
more recent-era episodes, and almost all the days are already cached:

| threshold | episodes 2024+ | days 2024+ | **uncached** | download | disk |
|---|---|---|---|---|---|
| 2.00% | 17 | 16 | **0** | — | — |
| 1.50% | 36 | 30 | **12** | 1 min | 0.2 GB |
| **1.00%** | **102** | **85** | **65** | **6 min** | **1.2 GB** |
| 0.75% | 196 | 155 | 134 | 12 min | 2.4 GB |

**102 recent-era episodes for 6 minutes and 1.2 GB.** The capture measurement does not depend on
the cascade model at all — that is the whole point of having killed it — so changing the label
threshold costs nothing in validity here. It only changes which moves you call an episode.

## Recommendation

**Do Job B first, then Job A.** Together: **~20 min of download, 4.1 GB, ~15 min of compute** — under
10% of the full pull, and they answer the question that actually decides it in the right order.

Job A alone would confirm the quiet days are ~0 and leave the verdict resting on 2021.

## Risks and failure modes

- **Thin early-era bybit tape.** Bybit days are 0.8 MB in 2020 and 2.2 MB in 2021 against 30 MB in
  2025. Capture measured on a tape that thin may not have been realizable at size — the
  `max_participation` cap handles some of this, but a 2021 result should be quoted with the venue's
  depth alongside it.
- **Missing days 404.** Venue outages and listing gaps mean some days do not exist. `load_*_trades`
  raises `FileNotFoundError`; the puller must skip-and-log per day, never abort the run, and the
  final count must report how many days were actually obtained rather than how many were requested.
- **A 1% threshold is a different label.** None of the model's AUC/lift numbers carry over to it,
  and nothing in Job B should be compared against them.
- **Stratification must be on vol, inside era.** Sampling uniformly across dates would reproduce the
  pilot's bias in a subtler form, since vol clusters in time.
- **This does not revisit the concentration problem.** Top 3 episodes are 47% of capture and that is
  a property of the phenomenon, not of the sample. No pull fixes it.
