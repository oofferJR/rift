"""Deployment gate: turn a cascade score into "park the capital" or "stand down".

WHAT THIS IS, IN PLAIN TERMS
----------------------------
signal/cascade.py produces a score each bar. The score does not say buy or sell.
The decision this strategy actually faces is ARM or STAND DOWN -- is it worth
having money sitting on two venues with the latency apparatus live?

Arming is expensive in a boring way. Capital is parked, it earns nothing, and it
is exposed to the carry every day it waits. Nothing about that cost depends on
whether a cascade ever arrives. The reason this is the binding problem and not a
footnote is measured elsewhere in this repo: 94.7% of the six-month cross-venue
gross profit came from one day. The strategy is not "arbitrage BTC across
venues", it is "be funded on the handful of days a cascade happens", and the
model's lift@1% = 28.3 is a claim about exactly that -- the events bunch into a
thin slice of the calendar.

So this module converts a score into a schedule and then asks ONE question:

    HOW WIDE DOES ONE CAPTURED DISLOCATION HAVE TO BE TO PAY FOR THE DAYS YOU
    SAT ARMED WAITING FOR IT?

That is a breakeven, not a forecast. Note what is deliberately absent: there is
no `capture_bps` input anywhere in this file. The width of a dislocation you
will actually capture, net of the slippage you eat getting out, is the one number
nobody can honestly estimate in advance -- CONTRACT.md invariant 16. The gate
takes the two costs that ARE knowable, measures how much time the schedule is
funded and how many episodes it catches, and divides. The answer is a bps
hurdle you can compare against the dislocation widths measured in
signal/dislocation.py and the fee floor in core/fees.py.

FOUR FRICTIONS, BECAUSE THE NAIVE VERSION IS TOO KIND
-----------------------------------------------------
Reading lift@1% = 28.3 as "arm 1% of the time, catch 28% of the events, pay 1%
of the carry" is wrong four times over, and each correction makes the number
worse:

  ARMING IS NOT INSTANT. Getting capital onto a venue is minutes at best.
  `warmup_bars` delays the arm, so the gate pays for the warmup and can only
  catch episodes that begin after capital has landed.

  DISARMING IS NOT INSTANT EITHER, and a threshold crossed repeatedly would
  otherwise flap. `min_dwell_bars` holds an arm for a minimum stretch and
  `disarm_q` sits below `arm_q` so the schedule has hysteresis. Both push
  funded time well above the naive duty cycle.

  TIME IS NOT ROWS. `dropna` removes bars, so counting armed rows and
  multiplying by five minutes overstates nothing and understates the gaps.
  Carry is charged on elapsed time, each bar's contribution clipped to the
  nominal bar length so a data gap cannot bill you for a week.

  THE THRESHOLD IS NOT KNOWN IN ADVANCE. Choosing the quantile that would have
  worked best is the hindsight this repo refuses everywhere else.
  `walk_forward_gate` picks it from earlier folds only and reports the gap to
  the hindsight-best choice instead of hiding it.

WHERE THE HAND-ENTERED LEDGER GOES, AND WHY HERE AND NOT IN THE MODEL
---------------------------------------------------------------------
signal/levels.py tested the psychological-levels thesis four independent ways
and it lost all four: round levels break CALMER than placebo levels shifted half
a step, there is no continuation out to a week, the level block SUBTRACTS 0.0006
of out-of-sample AUC, and the non-momentum coefficients carry the wrong sign. So
the levels do not belong in the hazard model.

They can still belong here, for a structural reason rather than a statistical
one. A veto on arming can do exactly two things: cut carry (good) and lose
episodes (bad). It never touches the score, so it has no way to manufacture a
spurious edge -- the worst it can do is cost you events, which the gate counts.
`HandVeto` therefore requires a visible hand level near price before an arm is
allowed, and `GateRun` reports the trade as it is: carry saved against episodes
lost. With an empty ledger it is the identity function and says so out loud.

That is the only version of "input my discretion" this repo can offer without
backtesting a memory, and it is the honest one: a veto's record accrues forward
from the `as_of` stamps in config/levels.yaml and cannot be conjured from
history.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from loguru import logger

from signal.levels import HandLevels, _sigma_hour, decluster, hand_distance_sig

# Quantiles tried when the gate is allowed to choose its own arming threshold.
# Coarse on purpose: a fine grid searched on a short history is a worse estimate
# of the right threshold, not a better one.
ARM_GRID: tuple[float, ...] = (0.90, 0.95, 0.98, 0.99, 0.995, 0.999)

# Hysteresis is a fixed fraction of the arming quantile rather than a second
# free parameter. A gate with two independently tuned thresholds is two searches
# on one short history, and a `disarm_q` a caller could set but that no schedule
# would read is worse than no knob at all.
HYSTERESIS = 0.98

# A bar between one second and one day. Anything outside that is not a sampling
# grid, it is a unit mistake -- see `infer_bar_ms`.
MIN_BAR_MS, MAX_BAR_MS = 1_000.0, 86_400_000.0


# ---------------------------------------------------------------------------
# Small primitives, defined once
# ---------------------------------------------------------------------------
def _shift(mask: np.ndarray, k: int) -> np.ndarray:
    """`mask` moved k bars later, padded with False. k=0 is a copy."""
    if k == 0:
        return mask.copy()
    out = np.zeros(len(mask), dtype=bool)
    if k < len(mask):
        out[k:] = mask[:-k]
    return out


def _run_starts(mask: np.ndarray) -> np.ndarray:
    """Bar positions where a True run begins.

    Used for both "an episode starts here" and "an arm starts here". `n_arms`
    drives `cycle_bps`, so these two must not be able to drift apart.
    """
    return np.flatnonzero(mask & ~_shift(mask, 1))


def infer_bar_ms(ts_ms: np.ndarray | pd.Series) -> float:
    """The sampling interval, read FROM the timestamps rather than passed in.

    A `bar_min` argument is a second source of truth that can silently disagree
    with the data, and the disagreement is expensive: carry is rent on elapsed
    time, so a bar size that is wrong by 1000x bills a cost that is wrong by
    1000x without failing anything. The median positive gap IS the bar, so it is
    taken from there and only sanity-checked against what a sampling grid can
    plausibly be.

    That check is what catches the unit trap: `pd.date_range(...).astype("int64")
    // 10**6` returns SECONDS on this pandas, not milliseconds, which made a
    5-minute bar look like 300ms. Use `data.align.dt_to_ms` instead.
    """
    t = np.asarray(ts_ms, dtype="float64")
    if len(t) < 2:
        raise ValueError("need at least two timestamps to infer the bar size")
    gaps = np.diff(t)
    gaps = gaps[gaps > 0]
    if not len(gaps):
        raise ValueError("timestamps never advance; there is no bar size to infer")
    bar = float(np.median(gaps))
    if not MIN_BAR_MS <= bar <= MAX_BAR_MS:
        raise ValueError(
            f"a typical gap of {bar:,.0f} is not a plausible bar in MILLISECONDS "
            f"(expected {MIN_BAR_MS:,.0f}..{MAX_BAR_MS:,.0f}). Seconds or microseconds "
            "here would misprice carry by 1000x without failing, so this raises "
            "instead of guessing. Convert with data.align.dt_to_ms.")
    return bar


# ---------------------------------------------------------------------------
# The policy: how a score becomes a schedule
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class ArmPolicy:
    """The mechanical half of the decision -- no economics in here.

    `arm_q` is a quantile of the score distribution, not a probability, because
    a logit's absolute level drifts with the base rate while "the top 1% of
    bars" means the same thing in every regime. `disarm_q` is derived from it
    rather than set: see HYSTERESIS.

    Note that the state machine itself reads only `min_dwell_bars` and
    `warmup_bars`; the quantile is carried here so one object describes the
    whole policy, and is turned into score LEVELS by whatever history is
    allowed to see.
    """
    arm_q: float = 0.99
    min_dwell_bars: int = 12     # once armed, stay armed at least this many bars
    warmup_bars: int = 2         # an arm becomes real capital this many bars later

    def __post_init__(self) -> None:
        if not 0.0 < self.arm_q < 1.0:
            raise ValueError(f"arm_q is a quantile in (0, 1), got {self.arm_q}")
        if self.min_dwell_bars < 1 or self.warmup_bars < 0:
            raise ValueError("min_dwell_bars >= 1 and warmup_bars >= 0")

    @property
    def disarm_q(self) -> float:
        """The stand-down quantile. Derived, so it cannot disagree with the code."""
        return self.arm_q * HYSTERESIS

    def at_quantile(self, q: float) -> "ArmPolicy":
        """The same frictions at a different arming quantile."""
        return ArmPolicy(arm_q=q, min_dwell_bars=self.min_dwell_bars,
                         warmup_bars=self.warmup_bars)


@dataclass(frozen=True)
class GateEconomics:
    """The two costs of being funded. Neither has a default, on purpose.

    Neither is measurable from price history, so per CONTRACT.md invariant 16
    they are arguments the caller has to supply and defend, not numbers this
    module quietly invents.

      carry_bps_per_day: what parked capital costs you per day of being armed,
        in bps of the notional you park. Borrow rate, the yield you gave up, or
        the funding you pay to stay delta-flat -- whichever is binding for you.
      arm_cost_bps: one arm-and-disarm cycle. Moving the money, the spread paid
        getting in and back out of the parking position, the fixed rail fee.
        See core.fees.rebalance_bps for rail-by-rail numbers.
    """
    carry_bps_per_day: float
    arm_cost_bps: float

    def __post_init__(self) -> None:
        if self.carry_bps_per_day < 0 or self.arm_cost_bps < 0:
            raise ValueError("costs are non-negative")


# ---------------------------------------------------------------------------
# Step 1: the time axis, built once
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Clock:
    """What a schedule is priced against: elapsed time and distinct episodes.

    Built once from the predictions and carried, rather than re-derived by each
    consumer from a frame passed in again. Two reasons. The hours and the
    episode set must be identical for every schedule being compared, or the
    comparison is between different worlds; and a schedule that knows its own
    `ts_ms` can be joined on time instead of by position.
    """
    ts_ms: np.ndarray
    hours: np.ndarray
    episodes: np.ndarray
    bar_ms: float

    @classmethod
    def from_predictions(cls, ts_ms: np.ndarray, y: np.ndarray,
                         min_gap_bars: int = 12) -> "Clock":
        bar_ms = infer_bar_ms(ts_ms)
        return cls(ts_ms=np.asarray(ts_ms, dtype="int64"),
                   hours=bar_hours(ts_ms, bar_ms),
                   episodes=episode_starts(y, min_gap_bars), bar_ms=bar_ms)

    @property
    def span_days(self) -> float:
        return float(self.hours.sum()) / 24.0


def bar_hours(ts_ms: np.ndarray | pd.Series, bar_ms: float) -> np.ndarray:
    """Hours each bar is responsible for, clipped to the nominal bar length.

    Carry is rent on wall-clock time, so it cannot be counted in rows: dropna
    leaves holes and a fold skipped for want of events leaves bigger ones. Each
    bar is charged for the gap to the next bar, clipped at the nominal length so
    a one-week hole bills one bar rather than one week.
    """
    t = np.asarray(ts_ms, dtype="float64")
    nominal_h = bar_ms / 3_600_000.0
    if len(t) < 2:
        return np.full(len(t), nominal_h)
    gap_h = np.clip(np.diff(t) / 3_600_000.0, 0.0, nominal_h)
    return np.concatenate([gap_h, [nominal_h]])


def episode_starts(y: np.ndarray | pd.Series, min_gap_bars: int = 12) -> np.ndarray:
    """First bar of each distinct event episode.

    A 60-minute-ahead label at 5-minute sampling is 1 for twelve bars around one
    move. Counting those as twelve events would make any schedule look like it
    catches more than it does, so runs are collapsed to their first bar and
    starts closer together than `min_gap_bars` are merged by the same rule the
    level study uses.
    """
    hit = np.nan_to_num(np.asarray(y, dtype=float), nan=0.0) > 0.5
    starts = _run_starts(hit)
    return starts[decluster(starts, min_gap_bars)]


# ---------------------------------------------------------------------------
# Step 2: score -> schedule
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Schedule:
    """When the money is committed (`decided`) and when it has landed (`armed`)."""
    clock: Clock
    decided: np.ndarray
    armed: np.ndarray
    arm_level: float = float("nan")

    @property
    def funded(self) -> np.ndarray:
        """Bars you are paying for: committed money is costing you in transit."""
        return self.decided | self.armed


def arm_schedule(score: np.ndarray | pd.Series, arm_level: float | np.ndarray,
                 disarm_level: float | np.ndarray,
                 policy: ArmPolicy) -> tuple[np.ndarray, np.ndarray]:
    """Run the arm/stand-down state machine over a score series.

    Returns `(decided, armed)`:
      decided[t] -- the switch is ON as of bar t. This is the bar you commit the
        money, so carry starts here.
      armed[t] -- capital has actually landed, `warmup_bars` later. This is the
        only series allowed to catch an episode.

    The decision at bar t reads score[t] and nothing after it. A missing score
    starts no new arm and ends no running one: an outage is not a signal.

    The levels may be scalars or per-bar arrays. Arrays are what the walk-forward
    uses: each fold is armed at its own threshold, but the state machine runs in
    ONE pass over the whole history, so an arm that should stay on across a fold
    boundary does. Re-starting the machine per fold would charge an extra
    arm/disarm cycle at every boundary, and with 149 folds that artifact was
    large enough to dominate the cost it was being compared against.

    Written as event hops rather than a bar-by-bar loop, which is ~25x faster on
    a 640k-bar panel. The equivalence rests on one property: the dwell counter is
    NOT reset by the score re-crossing `arm_level` while already armed, so every
    armed run has exactly one anchor and is determined by two hops -- arm at the
    first qualifying bar, stand down at the first bar at or after
    `anchor + min_dwell_bars` whose score has fallen below `disarm_level`. If
    that semantics ever changes, this form stops being equivalent; there is a
    bar-by-bar reference implementation in the tests that pins it.
    """
    s = np.asarray(score, dtype=float)
    n = len(s)
    ok = np.isfinite(s)
    hi = np.broadcast_to(np.asarray(arm_level, dtype=float), (n,))
    lo = np.broadcast_to(np.asarray(disarm_level, dtype=float), (n,))
    up = np.flatnonzero(ok & (s >= hi))
    dn = np.flatnonzero(ok & (s < lo))
    decided = np.zeros(n, dtype=bool)
    t = 0
    while t < n:
        i = np.searchsorted(up, t)
        if i >= len(up):
            break
        anchor = int(up[i])
        j = np.searchsorted(dn, anchor + policy.min_dwell_bars)
        end = int(dn[j]) if j < len(dn) else n
        decided[anchor:end] = True
        # The bar that stands down does not re-arm, so resume after it.
        t = end + 1
    return decided, _shift(decided, policy.warmup_bars)


class _History:
    """Expanding-history score quantiles, maintained by merge not by re-sorting.

    `walk_forward_gate` asks for six quantiles of all past scores once per fold,
    about 150 times. Re-filtering and re-partitioning a growing 640k array each
    time costs ~7s; merging each fold's scores into one sorted array and reading
    quantiles by index costs ~0.2s and is bit-identical to `np.quantile`'s
    default linear interpolation.

    Fewer than 100 finite observations returns an unreachable level, so a fold
    with no usable past cannot arm at a threshold invented from nothing.
    """
    MIN_OBS = 100

    def __init__(self) -> None:
        self._sorted = np.zeros(0, dtype=float)

    def extend(self, scores: np.ndarray) -> None:
        fresh = np.sort(scores[np.isfinite(scores)])
        # Two sorted runs: timsort merges them in about linear time.
        self._sorted = np.sort(np.concatenate([self._sorted, fresh]), kind="stable")

    def level(self, q: float) -> float:
        s = self._sorted
        if len(s) < self.MIN_OBS:
            return float("inf")
        pos = q * (len(s) - 1)
        i = int(pos)
        nxt = s[min(i + 1, len(s) - 1)]
        return float(s[i] + (pos - i) * (nxt - s[i]))

    def levels(self, policy: ArmPolicy) -> tuple[float, float]:
        return self.level(policy.arm_q), self.level(policy.disarm_q)

    def __len__(self) -> int:
        return len(self._sorted)


def build_schedule(scores: np.ndarray, clock: Clock, policy: ArmPolicy,
                   arm_level: float, disarm_level: float) -> Schedule:
    dec, arm = arm_schedule(scores, arm_level, disarm_level, policy)
    return Schedule(clock=clock, decided=dec, armed=arm, arm_level=arm_level)


# ---------------------------------------------------------------------------
# Step 3: the discretionary veto
# ---------------------------------------------------------------------------
@dataclass
class HandVeto:
    """Allow an arm only when a hand-entered level sits near price.

    This is the discretionary overlay in the one position where it cannot cheat.
    It never adjusts the score, so it cannot invent a signal; all it can do is
    refuse to fund, which trades carry for coverage. The gate measures both
    sides of that trade.

    `max_dist_sig` is in trailing hourly sigma, not percent, so "near" means the
    same thing in a 20-vol and an 80-vol regime. The distance itself comes from
    `signal.levels.hand_distance_sig`, shared with the feature builder, because
    the two must not disagree about what a sigma is. An empty ledger vetoes
    nothing.
    """
    ledger: HandLevels
    max_dist_sig: float = 1.0

    def apply(self, decided: np.ndarray, px: np.ndarray | pd.Series,
              dt: pd.Series, sigma_hour: np.ndarray) -> tuple[np.ndarray, dict]:
        if len(self.ledger) == 0:
            return decided.copy(), {"inert": True, "bars_vetoed": 0,
                                    "reason": "ledger empty -- no level has been written "
                                              "down yet, so the veto is the identity"}
        dn, up = hand_distance_sig(pd.Series(np.asarray(px, dtype=float)), dt,
                                   self.ledger, sigma_hour)
        dist = np.fmin(np.abs(dn), np.abs(up))        # fmin ignores a NaN side
        near = np.isfinite(dist) & (dist <= self.max_dist_sig)
        return decided & near, {
            "inert": False, "bars_vetoed": int((decided & ~near).sum()),
            "reason": f"{len(self.ledger)} level(s), arm allowed within "
                      f"{self.max_dist_sig:g} sigma_hour of one"}


# ---------------------------------------------------------------------------
# Step 4: what the schedule costs and what it catches
# ---------------------------------------------------------------------------
@dataclass
class GateRun:
    """One schedule, priced. A summary -- the schedule itself is on `schedule`."""
    name: str
    schedule: Schedule = field(repr=False)
    funded_days: float = 0.0
    span_days: float = 0.0
    n_arms: int = 0
    n_episodes: int = 0
    n_caught: int = 0
    carry_bps: float = 0.0
    cycle_bps: float = 0.0
    veto: dict = field(default_factory=dict)

    @property
    def duty(self) -> float:
        return self.funded_days / self.span_days if self.span_days else float("nan")

    @property
    def coverage(self) -> float:
        return self.n_caught / self.n_episodes if self.n_episodes else float("nan")

    @property
    def cost_bps(self) -> float:
        return self.carry_bps + self.cycle_bps

    @property
    def breakeven_bps(self) -> float:
        """Net bps one caught episode must deliver for the schedule to pay."""
        return self.cost_bps / self.n_caught if self.n_caught else float("inf")


def price_schedule(sched: Schedule, econ: GateEconomics, name: str,
                   veto: dict | None = None) -> GateRun:
    """Charge a schedule for its time and credit it with the episodes it caught.

    Funded time is `decided | armed`: money committed at the decision bar is
    already costing you while it is in transit, even though it cannot catch
    anything until it lands. Only `armed` catches episodes.
    """
    clock, funded = sched.clock, sched.funded
    funded_h = float(clock.hours[funded].sum())
    eps = clock.episodes
    n_arms = int(len(_run_starts(funded)))
    return GateRun(
        name=name, schedule=sched,
        funded_days=funded_h / 24.0, span_days=clock.span_days, n_arms=n_arms,
        n_episodes=int(len(eps)),
        n_caught=int(sched.armed[eps].sum()) if len(eps) else 0,
        carry_bps=(funded_h / 24.0) * econ.carry_bps_per_day,
        cycle_bps=n_arms * econ.arm_cost_bps, veto=veto or {})


def always_on(clock: Clock, econ: GateEconomics) -> GateRun:
    """The counterfactual the gate has to beat: funded every day, catches everything.

    This is the honest baseline. "Run the strategy" means this, and the whole
    case for a predictive model is that this row's breakeven is unaffordable.
    """
    on = np.ones(len(clock.ts_ms), dtype=bool)
    return price_schedule(Schedule(clock=clock, decided=on, armed=on), econ,
                          name="always armed")


# ---------------------------------------------------------------------------
# Step 5: choosing the threshold without hindsight
# ---------------------------------------------------------------------------
@dataclass
class GateStudy:
    label: str
    econ: GateEconomics
    policy: ArmPolicy
    clock: Clock
    baseline: GateRun
    chosen: GateRun                 # threshold picked from earlier folds only
    oracle: GateRun                 # best fixed threshold with hindsight
    grid: pd.DataFrame              # every fixed threshold, priced on the full sample
    picks: pd.DataFrame             # which quantile each fold was handed, and why
    vetoed: GateRun | None = None
    notes: list[str] = field(default_factory=list)

    @property
    def relief(self) -> float:
        """How many times cheaper one caught episode has to be, versus always armed."""
        b = self.chosen.breakeven_bps
        return self.baseline.breakeven_bps / b if np.isfinite(b) and b > 0 else float("nan")

    @property
    def hindsight_gap(self) -> float:
        """bps per episode given up by not knowing the best threshold in advance."""
        return self.chosen.breakeven_bps - self.oracle.breakeven_bps

    def verdict(self, hurdle_bps: float) -> str:
        """Fund or do not fund, against a capture you are willing to defend.

        `hurdle_bps` is what you believe one caught dislocation nets AFTER the
        fee floor and exit slippage -- not the headline spread. The repo's own
        numbers put the fee floor at core.fees.roundtrip_taker_bps and show the
        exit alone turning the largest event on record negative at 300bps, so a
        defensible hurdle here is small.
        """
        need = self.chosen.breakeven_bps
        if not np.isfinite(need):
            return ("DO NOT FUND: the gated schedule catches nothing, so there is no "
                    "capture that pays for it.")
        if need > hurdle_bps:
            return (f"DO NOT FUND: a caught episode must net {need:,.0f}bps to cover "
                    f"{self.chosen.funded_days:,.1f} funded days and "
                    f"{self.chosen.n_arms} arms; you are willing to defend "
                    f"{hurdle_bps:,.0f}bps. Short by {need - hurdle_bps:,.0f}bps.")
        return (f"FUND: breakeven is {need:,.0f}bps per caught episode against a "
                f"{hurdle_bps:,.0f}bps hurdle, at {self.chosen.duty:.2%} duty "
                f"({self.chosen.funded_days:,.1f} of {self.chosen.span_days:,.0f} days) "
                f"catching {self.chosen.coverage:.1%} of episodes.")


def _fold_bounds(folds: np.ndarray) -> list[tuple[int, int]]:
    """Start and stop row of each fold, as slices.

    `purged_walkforward` numbers folds in time order and the frame is sorted by
    timestamp, so each fold is contiguous and can be sliced -- which gives views
    rather than the fancy-index copies a boolean mask would make of a 640k array
    once per fold. The ordering is asserted rather than assumed.
    """
    f = np.asarray(folds)
    if len(f) and (np.diff(f) < 0).any():
        raise ValueError("fold ids are not non-decreasing after sorting by ts_ms; "
                         "the gate relies on each fold being a contiguous block")
    edges = np.flatnonzero(np.concatenate([[True], f[1:] != f[:-1]])) if len(f) else []
    starts = list(edges) + [len(f)]
    return [(int(starts[i]), int(starts[i + 1])) for i in range(len(starts) - 1)]


def _choose_q(scores: np.ndarray, clock: Clock, hist: _History, win: slice,
              grid: tuple[float, ...], policy: ArmPolicy, econ: GateEconomics,
              min_catch: int, select_days: int) -> tuple[float, str]:
    """Pick an arming quantile by pricing each candidate on already-seen bars.

    The score LEVELS come from the whole expanding history (a stable estimate of
    "what counts as a high score"); the duty cycle is priced on the trailing
    window only (a current estimate of "does this pay"). A candidate that caught
    fewer than `min_catch` episodes there is not judged, it is skipped.
    """
    if len(hist) < _History.MIN_OBS or win.stop <= win.start:
        return policy.arm_q, "too little history to judge; default"
    sub = Clock(ts_ms=clock.ts_ms[win], hours=clock.hours[win],
                episodes=_episodes_within(clock.episodes, win), bar_ms=clock.bar_ms)
    priced: dict[float, float] = {}
    for q in grid:
        pol = policy.at_quantile(q)
        a, d = hist.levels(pol)
        run = price_schedule(build_schedule(scores[win], sub, pol, a, d), econ, "hist")
        if run.n_caught >= min_catch:
            priced[q] = run.breakeven_bps
    if not priced:
        return policy.arm_q, (f"no candidate caught {min_catch}+ on trailing "
                              f"{select_days}d; default")
    best = min(priced, key=priced.get)
    return best, f"cheapest on trailing {select_days}d ({priced[best]:,.0f}bps)"


def _episodes_within(episodes: np.ndarray, win: slice) -> np.ndarray:
    """Episode starts of a window, re-based to that window's first bar."""
    inside = episodes[(episodes >= win.start) & (episodes < win.stop)]
    return inside - win.start


def walk_forward_gate(oos: pd.DataFrame, econ: GateEconomics, policy: ArmPolicy = ArmPolicy(),
                      min_gap_bars: int = 12, grid: tuple[float, ...] = ARM_GRID,
                      select_days: int = 120, min_catch: int = 3) -> GateStudy:
    """Price the gate with its threshold chosen out of sample.

    Each fold is armed at a level drawn only from folds that precede it, so the
    schedule is one you could actually have run. The hindsight-best fixed
    threshold is also reported, and the difference between them is the cost of
    not knowing it in advance -- a number this repo prefers to print rather than
    quietly collect.

    The state machine runs once over the whole history with a per-bar threshold,
    so an arm carries across a fold boundary. An earlier version restarted it
    per fold, which charged an extra arm/disarm cycle at each of 149 boundaries
    -- an artifact of the fold layout, and a large one next to the cost it was
    being compared against. There are no fold boundaries in live trading.
    """
    df = oos.sort_values("ts_ms").reset_index(drop=True)
    missing = [c for c in ("ts_ms", "dt", "y", "p", "fold") if c not in df.columns]
    if missing:
        raise ValueError(f"oos is missing {missing}; it must come from purged_walkforward")
    scores = df["p"].to_numpy(dtype=float)
    ts = df["ts_ms"].to_numpy()
    clock = Clock.from_predictions(ts, df["y"].to_numpy(dtype=float), min_gap_bars)
    label = str(oos.attrs.get("label", "cascade"))

    baseline = always_on(clock, econ)

    # Every fixed threshold, priced on the whole sample. The hindsight table:
    # useful for reading the shape, not a deployable choice.
    whole = _History()
    whole.extend(scores)
    grid_rows, runs = [], {}
    for q in grid:
        pol = policy.at_quantile(q)
        a, d = whole.levels(pol)
        r = price_schedule(build_schedule(scores, clock, pol, a, d), econ, f"q={q:g}")
        runs[q] = r
        grid_rows.append({"arm_q": q, "duty": r.duty, "funded_days": r.funded_days,
                          "n_arms": r.n_arms, "caught": r.n_caught,
                          "coverage": r.coverage, "cost_bps": r.cost_bps,
                          "breakeven_bps": r.breakeven_bps})
    affordable = [q for q in grid if runs[q].n_caught >= min_catch]
    best_q = min(affordable or list(grid), key=lambda q: runs[q].breakeven_bps)
    oracle = runs[best_q]
    oracle.name = f"best fixed q={best_q:g} (hindsight)"

    # The deployable version: one threshold per fold, from earlier folds only.
    folds = df["fold"].to_numpy()
    arm_lv = np.full(len(df), np.inf)
    dis_lv = np.full(len(df), np.inf)
    seen = _History()
    window_ms = select_days * 86_400_000
    picks = []
    for start, stop in _fold_bounds(folds):
        win = slice(int(np.searchsorted(ts, ts[start] - window_ms)), start)
        q, why = _choose_q(scores, clock, seen, win, grid, policy, econ,
                           min_catch, select_days)
        a, d = seen.levels(policy.at_quantile(q))
        arm_lv[start:stop], dis_lv[start:stop] = a, d
        picks.append({"fold": int(folds[start]), "arm_q": q, "arm_level": a,
                      "n_bars": stop - start, "why": why})
        seen.extend(scores[start:stop])

    dec, arm = arm_schedule(scores, arm_lv, dis_lv, policy)
    chosen = price_schedule(Schedule(clock=clock, decided=dec, armed=arm), econ,
                            name="walk-forward threshold")
    notes = [f"{len(clock.episodes):,} de-clustered episodes from "
             f"{int(df['y'].sum()):,} positive bars (min gap {min_gap_bars} bars)",
             f"carry {econ.carry_bps_per_day:g}bps/day armed, {econ.arm_cost_bps:g}bps per "
             "arm cycle -- both arguments, neither measured from price history",
             f"warmup {policy.warmup_bars} bars, min dwell {policy.min_dwell_bars} bars, "
             f"hysteresis at {HYSTERESIS:g}x the arm quantile, bar inferred as "
             f"{clock.bar_ms / 60_000:g}min from the timestamps"]
    return GateStudy(label=label, econ=econ, policy=policy, clock=clock,
                     baseline=baseline, chosen=chosen, oracle=oracle,
                     grid=pd.DataFrame(grid_rows), picks=pd.DataFrame(picks), notes=notes)


def apply_veto(study: GateStudy, panel: pd.DataFrame, veto: HandVeto,
               px_col: str = "perp") -> GateStudy:
    """Re-price the chosen schedule with the hand ledger allowed to refuse arms.

    Subtracts from the schedule the gate actually built, on that schedule's own
    clock -- so the vetoed row and the row it is compared against count the same
    episodes and the same hours by construction, rather than because the caller
    remembered to pass matching arguments.
    """
    sched = study.chosen.schedule
    # Price and sigma are looked up BY TIMESTAMP: the predictions are a subset of
    # the panel's bars, so aligning positionally would shift the veto onto the
    # wrong bars.
    key = panel["ts_ms"].to_numpy()
    at = sched.clock.ts_ms
    px = pd.Series(panel[px_col].to_numpy(), index=key).reindex(at).to_numpy()
    sigma = pd.Series(_sigma_hour(panel), index=key).reindex(at).to_numpy()
    dt = pd.Series(pd.to_datetime(at, unit="ms", utc=True))

    dec, report = veto.apply(sched.decided, px, dt, sigma)
    study.vetoed = price_schedule(
        Schedule(clock=sched.clock, decided=dec,
                 armed=_shift(dec, study.policy.warmup_bars)),
        study.econ, name="walk-forward + hand veto", veto=report)
    if report.get("inert"):
        study.notes.append("hand veto INERT: " + report["reason"])
        logger.info("hand veto inert -- the ledger has no entries yet")
    return study


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------
def _bps(x: float) -> str:
    return "inf" if not np.isfinite(x) else f"{x:,.0f}"


def print_gate(st: GateStudy, hurdle_bps: float) -> None:
    from rich.console import Console
    from rich.table import Table
    c = Console(width=150)
    c.print(f"\n[bold]deployment gate[/bold]  {st.label}")
    for n in st.notes:
        c.print(f"[dim]note {n}[/dim]")

    t = Table(title="what each schedule costs, and what one caught episode has to pay")
    for col in ("schedule", "duty", "funded days", "arms", "caught", "coverage",
                "carry bps", "cycle bps", "breakeven bps/episode"):
        t.add_column(col, justify="left" if col == "schedule" else "right")
    rows = [st.baseline, st.oracle, st.chosen] + ([st.vetoed] if st.vetoed else [])
    for r in rows:
        t.add_row(r.name, f"{r.duty:.3%}", f"{r.funded_days:,.1f}", f"{r.n_arms:,}",
                  f"{r.n_caught:,}", f"{r.coverage:.1%}", f"{r.carry_bps:,.0f}",
                  f"{r.cycle_bps:,.0f}", _bps(r.breakeven_bps))
    c.print(t)

    g = Table(title="every fixed threshold, priced with hindsight (shape only, not deployable)")
    for col in ("arm q", "duty", "funded days", "arms", "caught", "coverage",
                "breakeven bps"):
        g.add_column(col, justify="right")
    for _, r in st.grid.iterrows():
        g.add_row(f"{r['arm_q']:g}", f"{r['duty']:.3%}", f"{r['funded_days']:,.1f}",
                  f"{int(r['n_arms']):,}", f"{int(r['caught']):,}",
                  f"{r['coverage']:.1%}", _bps(r["breakeven_bps"]))
    c.print(g)

    # What the folds were actually handed. The docstring promises that a fold
    # with too little history is flagged rather than given the best answer, so
    # the flag has to be visible somewhere.
    p = Table(title=f"what the {len(st.picks)} folds were armed at, and why")
    for col in ("arm q", "folds", "reason"):
        p.add_column(col, justify="right" if col != "reason" else "left")
    grouped = (st.picks.assign(kind=st.picks["why"].str.contains("default")
                               .map({True: "default (no usable history)",
                                     False: "chosen on trailing window"}))
               .groupby(["arm_q", "kind"]).size().reset_index(name="n"))
    for _, r in grouped.iterrows():
        p.add_row(f"{r['arm_q']:g}", f"{int(r['n']):,}", str(r["kind"]))
    c.print(p)

    r = st.relief
    if np.isfinite(r) and r >= 1.0:
        c.print(f"[bold]relief[/bold] gating makes one caught episode {r:,.2f}x CHEAPER "
                "to wait for than standing armed all year")
    else:
        c.print(f"[bold]no relief[/bold] gating makes one caught episode "
                f"{1.0 / r:,.2f}x MORE EXPENSIVE than standing armed all year -- "
                "the events are not rare enough, or the churn costs more than the carry")
    c.print(f"[bold]hindsight gap[/bold] {st.hindsight_gap:+,.0f}bps per episode, the cost "
            "of choosing the threshold forward instead of in hindsight")
    if st.vetoed is not None and not st.vetoed.veto.get("inert"):
        saved = st.chosen.cost_bps - st.vetoed.cost_bps
        lost = st.chosen.n_caught - st.vetoed.n_caught
        c.print(f"[bold]hand veto[/bold] saved {saved:,.0f}bps of cost, gave up {lost} "
                f"episode(s) ({st.vetoed.veto['reason']})")
    c.print(f"\n[bold]{st.verdict(hurdle_bps)}[/bold]\n")
