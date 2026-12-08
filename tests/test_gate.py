"""Tests for the deployment gate.

The gate is a cost model wearing a state machine, and both halves fail quietly.
A state machine that reads one bar ahead turns a 28x lift into a backtest that
arms exactly when it should; a cost model that counts rows instead of elapsed
time prices a data gap as free. So the first group pins causality, the second
pins the frictions -- warmup, dwell, hysteresis, clipped time -- each against a
case where getting it wrong would flatter the result.

Three of these exist because the first draft got it wrong and nothing failed:
  - `arm_schedule` is written as event hops for speed, so there is a bar-by-bar
    REFERENCE implementation here and a test that they agree over a few hundred
    configurations. The fast form is only valid while the dwell counter is not
    reset by a re-arm, and that is not visible from reading it.
  - the bar size is inferred from the timestamps, because the first draft took it
    as an argument and the test fixtures fed it microsecond-derived values, which
    mispriced carry by 1000x silently.
  - the hand veto's distance is a LOG distance over a log-return sigma. The first
    draft divided a dollar gap by a log sigma, wrong by a factor of the price,
    and both veto tests happened to use distances (zero, and enormous) that are
    degenerate under either formula. There is now one at a realistic distance.

The last group is about the hand ledger. A veto can only subtract, and these
tests say so in code: an empty ledger is the identity function, a level is
invisible before its `as_of`, and vetoing can never raise the episode count.
That is the whole reason the discretionary input was allowed to live here rather
than in the hazard model.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from data.align import dt_to_ms
from signal.gate import (HYSTERESIS, ArmPolicy, Clock, GateEconomics, HandVeto,
                         Schedule, _History, _shift, always_on, apply_veto,
                         arm_schedule, bar_hours, episode_starts,
                         infer_bar_ms, price_schedule, walk_forward_gate)
from signal.levels import HandLevels, hand_distance_sig

ECON = GateEconomics(carry_bps_per_day=2.0, arm_cost_bps=10.0)
FLAT = ArmPolicy(arm_q=0.99, min_dwell_bars=1, warmup_bars=0)
BAR5 = 300_000.0


def _oos(n: int = 6000, seed: int = 11, start: str = "2026-01-01") -> pd.DataFrame:
    """Predictions shaped like purged_walkforward's output: 15-day folds."""
    rng = np.random.default_rng(seed)
    dt = pd.date_range(start, periods=n, freq="5min", tz="UTC")
    score = rng.beta(1.5, 20.0, n)
    y = (rng.random(n) < 0.02 + 0.5 * score).astype(float)
    fold = pd.factorize(pd.Series(dt.date.astype(str)))[0] // 15
    return pd.DataFrame({"ts_ms": dt_to_ms(dt), "dt": dt, "fold": fold,
                         "y": y, "p": score})


def _panel_for(oos: pd.DataFrame, px: float = 45_000.0, rv: float = 0.60) -> pd.DataFrame:
    return pd.DataFrame({"ts_ms": oos["ts_ms"].to_numpy(),
                         "perp": np.full(len(oos), px),
                         "rv_1h": np.full(len(oos), rv)})


def _clock(oos: pd.DataFrame, min_gap_bars: int = 12) -> Clock:
    return Clock.from_predictions(oos["ts_ms"].to_numpy(),
                                  oos["y"].to_numpy(dtype=float), min_gap_bars)


def _reference_arm(s, arm_level, disarm_level, policy):
    """Bar-by-bar reference for `arm_schedule`. Deliberately slow and obvious."""
    s = np.asarray(s, dtype=float)
    decided = np.zeros(len(s), dtype=bool)
    on, held = False, 0
    for t in range(len(s)):
        x = s[t]
        ok = np.isfinite(x)
        if on:
            if ok and held >= policy.min_dwell_bars and x < disarm_level:
                on = False
        elif ok and x >= arm_level:
            on, held = True, 0
        decided[t] = on
        held = held + 1 if on else 0
    return decided, _shift(decided, policy.warmup_bars)


# ---------------------------------------------------------------------------
# causality: the switch cannot read the future
# ---------------------------------------------------------------------------
def test_the_arm_decision_at_t_ignores_every_bar_after_t():
    """Rewriting the tail must leave every earlier decision byte-identical."""
    rng = np.random.default_rng(3)
    s = rng.random(800)
    a, b = arm_schedule(s, 0.8, 0.6, FLAT)
    s2 = s.copy()
    s2[500:] = 0.999                       # a future the gate must not see
    a2, b2 = arm_schedule(s2, 0.8, 0.6, FLAT)
    assert np.array_equal(a[:500], a2[:500])
    assert np.array_equal(b[:500], b2[:500])


def test_the_fast_state_machine_matches_a_bar_by_bar_reference():
    """The event-hop form is an optimisation; this is what it has to equal."""
    rng = np.random.default_rng(101)
    cases = 0
    for seed in range(6):
        r = np.random.default_rng(seed)
        for s in (r.random(400),
                  np.cumsum(r.normal(size=400)) / 20.0,     # autocorrelated
                  np.where(r.random(400) < 0.3, np.nan, r.random(400)),
                  np.full(400, np.nan),
                  np.full(400, 0.5),
                  rng.random(3)):
            for dwell in (1, 2, 12, 500):
                for warm in (0, 1, 13):
                    for lvl in (0.0, 0.5, 0.9, 1.0, np.inf):
                        pol = ArmPolicy(0.99, min_dwell_bars=dwell, warmup_bars=warm)
                        got = arm_schedule(s, lvl, lvl * HYSTERESIS, pol)
                        want = _reference_arm(s, lvl, lvl * HYSTERESIS, pol)
                        assert np.array_equal(got[0], want[0]), (dwell, warm, lvl)
                        assert np.array_equal(got[1], want[1]), (dwell, warm, lvl)
                        cases += 1
    assert cases > 1000, f"only exercised {cases} configurations"


def test_an_episode_is_only_caught_if_capital_had_already_landed():
    """With a warmup, the bar that crosses the threshold is not a funded bar."""
    pol = ArmPolicy(arm_q=0.99, min_dwell_bars=1, warmup_bars=3)
    s = np.zeros(20)
    s[5:] = 1.0
    dec, arm = arm_schedule(s, 0.5, 0.4, pol)
    assert dec[5] and not arm[5], "the decision bar is not yet funded"
    assert not arm[6] and not arm[7]
    assert arm[8], "capital lands warmup_bars after the decision"


def test_warmup_time_is_paid_for_even_though_it_catches_nothing():
    """Money in transit is committed money; the gate charges from the decision."""
    pol = ArmPolicy(arm_q=0.99, min_dwell_bars=1, warmup_bars=6)
    s = np.concatenate([np.zeros(10), np.ones(1), np.zeros(10)])
    dec, arm = arm_schedule(s, 0.5, 0.4, pol)
    ts = np.arange(len(s), dtype="int64") * 300_000
    clock = Clock(ts_ms=ts, hours=bar_hours(ts, BAR5),
                  episodes=np.array([], dtype="int64"), bar_ms=BAR5)
    r = price_schedule(Schedule(clock, dec, arm), ECON, "t")
    assert round(r.funded_days * 24 * 12) == int(dec.sum() + arm.sum()), \
        "decision and landed time both billed"
    assert r.carry_bps > 0 and r.n_caught == 0


# ---------------------------------------------------------------------------
# the frictions have to bite
# ---------------------------------------------------------------------------
def test_an_arm_is_held_for_the_minimum_dwell_even_if_the_score_collapses():
    pol = ArmPolicy(arm_q=0.99, min_dwell_bars=10, warmup_bars=0)
    s = np.concatenate([[1.0], np.zeros(30)])
    dec, _ = arm_schedule(s, 0.5, 0.4, pol)
    assert dec[:10].all(), "dwell not honoured"
    assert not dec[10], "dwell over, score is cold, should have stood down"


def test_hysteresis_stops_the_schedule_flapping_around_one_threshold():
    """A score sitting between the two levels must not toggle every bar."""
    s = np.concatenate([[0.0], np.tile([0.55, 0.45], 50)])
    pol = ArmPolicy(arm_q=0.99, min_dwell_bars=1, warmup_bars=0)
    dec, _ = arm_schedule(s, 0.50, 0.40, pol)     # 0.45 is above the stand-down
    assert int(np.abs(np.diff(dec.astype(int))).sum()) == 1, "armed once, stayed armed"
    single, _ = arm_schedule(s, 0.50, 0.50, pol)  # no gap between the two levels
    assert int(np.abs(np.diff(single.astype(int))).sum()) > 50, \
        "without hysteresis the same score flaps, which is what we are avoiding"


def test_a_missing_score_neither_arms_nor_disarms():
    """An outage is not a signal in either direction."""
    pol = ArmPolicy(arm_q=0.99, min_dwell_bars=1, warmup_bars=0)
    s = np.array([0.0, 0.9, np.nan, np.nan, 0.0])
    dec, _ = arm_schedule(s, 0.5, 0.4, pol)
    assert list(dec) == [False, True, True, True, False]
    assert not arm_schedule(np.array([0.0, np.nan, 0.0]), 0.5, 0.4, pol)[0].any()


def test_carry_is_charged_on_elapsed_time_not_on_row_count():
    """A gap in the predictions must bill one bar, not the length of the gap."""
    ts = dt_to_ms(pd.DatetimeIndex(["2026-01-01T00:00Z", "2026-01-01T00:05Z",
                                    "2026-01-08T00:00Z", "2026-01-08T00:05Z"]))
    h = bar_hours(ts, BAR5)
    assert h.sum() == pytest.approx(4 * 5.0 / 60.0), "a one-week hole billed one bar"
    assert h.max() == pytest.approx(5.0 / 60.0)


def test_the_bar_size_is_read_from_the_data_and_a_bad_unit_is_refused():
    """The first draft took bar size as an argument and was fed microseconds.

    `pd.date_range(...).astype("int64") // 10**6` returns SECONDS on this pandas,
    so a 5-minute bar looked like 300ms and carry came out 1000x too small with
    nothing failing. Inferring the bar removes the second source of truth; the
    plausibility check is what catches the unit itself.
    """
    dt = pd.date_range("2026-01-01", periods=100, freq="5min", tz="UTC")
    assert infer_bar_ms(dt_to_ms(dt)) == pytest.approx(300_000.0)
    naive = dt.astype("int64") // 10**6                  # the expression that bites
    assert naive[1] - naive[0] == 300, "pandas handed back microseconds, as warned"
    with pytest.raises(ValueError, match="not a plausible bar"):
        infer_bar_ms(naive)
    assert infer_bar_ms(dt_to_ms(pd.date_range("2026-01-01", periods=50,
                                               freq="1h", tz="UTC"))) == 3_600_000.0


def test_always_armed_pays_for_the_whole_span_and_catches_everything():
    oos = _oos()
    clock = _clock(oos)
    r = always_on(clock, ECON)
    assert r.duty == pytest.approx(1.0)
    assert r.n_arms == 1 and r.n_caught == len(clock.episodes)
    assert r.coverage == pytest.approx(1.0)
    assert r.carry_bps == pytest.approx(r.span_days * ECON.carry_bps_per_day)


def test_a_run_of_positive_bars_is_one_episode_not_twelve():
    """Overlapping labels must not inflate the catch count."""
    y = np.zeros(200)
    y[50:62] = 1.0                          # one 60-minute event at 5-minute bars
    y[120:132] = 1.0
    assert list(episode_starts(y, min_gap_bars=12)) == [50, 120]
    y2 = np.zeros(200)
    y2[50] = y2[55] = 1.0                   # two starts inside one horizon
    assert list(episode_starts(y2, min_gap_bars=12)) == [50]


def test_a_schedule_that_catches_nothing_has_an_infinite_breakeven():
    oos = _oos()
    clock = _clock(oos)
    off = np.zeros(len(oos), dtype=bool)
    r = price_schedule(Schedule(clock, off, off), ECON, "never")
    assert r.n_caught == 0 and not np.isfinite(r.breakeven_bps)


def test_breakeven_is_cost_over_episodes_caught():
    r = always_on(_clock(_oos()), ECON)
    assert r.breakeven_bps == pytest.approx((r.carry_bps + r.cycle_bps) / r.n_caught)


# ---------------------------------------------------------------------------
# the economics are arguments, and the threshold is not chosen with hindsight
# ---------------------------------------------------------------------------
def test_the_two_costs_have_no_defaults():
    """CONTRACT 16: a cost that cannot be read from the data is an argument."""
    with pytest.raises(TypeError):
        GateEconomics()                                      # type: ignore[call-arg]
    with pytest.raises(TypeError):
        GateEconomics(carry_bps_per_day=2.0)                 # type: ignore[call-arg]


def test_the_stand_down_quantile_is_derived_and_cannot_be_set():
    """A knob a caller can set but no schedule reads is worse than no knob."""
    pol = ArmPolicy(arm_q=0.99)
    assert pol.disarm_q == pytest.approx(0.99 * HYSTERESIS)
    assert pol.disarm_q < pol.arm_q
    with pytest.raises(TypeError):
        ArmPolicy(arm_q=0.95, disarm_q=0.99)                 # type: ignore[call-arg]
    assert pol.at_quantile(0.90).min_dwell_bars == pol.min_dwell_bars


def test_expanding_quantiles_match_numpy_exactly():
    """The merge-based history is an optimisation, so it must be bit-exact."""
    rng = np.random.default_rng(77)
    hist = _History()
    seen = np.zeros(0)
    for _ in range(5):
        block = rng.random(2000)
        hist.extend(block)
        seen = np.concatenate([seen, block])
        for q in (0.90, 0.95, 0.99, 0.999):
            assert hist.level(q) == pytest.approx(float(np.quantile(seen, q)), abs=0, rel=0)


def test_each_fold_is_armed_at_a_level_drawn_only_from_earlier_folds():
    """The deployable threshold cannot have seen the fold it is applied to."""
    oos = _oos(n=9000, seed=5)
    st = walk_forward_gate(oos, ECON, ArmPolicy(min_dwell_bars=6, warmup_bars=2),
                           select_days=30, grid=(0.95, 0.99), min_catch=1)
    sc = oos.sort_values("ts_ms").reset_index(drop=True)
    for row in st.picks.itertuples():
        hist = sc.loc[sc["fold"] < row.fold, "p"].to_numpy()
        if len(hist) < _History.MIN_OBS:
            continue
        assert row.arm_level == pytest.approx(float(np.quantile(hist, row.arm_q))), \
            f"fold {row.fold} armed at a level that saw its own data"


def test_the_first_fold_has_no_history_and_is_never_armed():
    oos = _oos(n=9000, seed=5)
    st = walk_forward_gate(oos, ECON, select_days=30, grid=(0.99,), min_catch=1)
    assert not np.isfinite(st.picks.iloc[0]["arm_level"]), \
        "fold 0 has no past, so its arming level must be unreachable, not guessed"


def test_the_oracle_row_is_the_cheapest_in_the_hindsight_grid():
    """The hindsight-best threshold is reported so the gap to it can be read."""
    st = walk_forward_gate(_oos(n=9000, seed=7), ECON, select_days=30, min_catch=1)
    ok = st.grid[np.isfinite(st.grid["breakeven_bps"])]
    assert st.oracle.breakeven_bps == pytest.approx(ok["breakeven_bps"].min())
    assert np.isfinite(st.hindsight_gap)


def test_a_tighter_threshold_funds_less_time():
    """Monotone duty in the arming quantile -- otherwise the grid is meaningless."""
    st = walk_forward_gate(_oos(n=9000, seed=9), ECON, select_days=30, min_catch=1)
    g = st.grid.sort_values("arm_q")
    assert (g["duty"].diff().dropna() <= 1e-12).all(), g[["arm_q", "duty"]]


def test_the_verdict_refuses_to_fund_when_breakeven_exceeds_the_hurdle():
    st = walk_forward_gate(_oos(n=9000, seed=13), ECON, select_days=30, min_catch=1)
    assert st.verdict(hurdle_bps=0.0).startswith("DO NOT FUND")
    assert st.verdict(hurdle_bps=1e12).startswith("FUND")


# ---------------------------------------------------------------------------
# the hand ledger: it can only ever subtract
# ---------------------------------------------------------------------------
def test_the_veto_distance_is_in_log_sigma_not_dollars_over_sigma():
    """The bug this pins mispriced the distance by a factor of the PRICE.

    At BTC 45,000 with rv_1h = 0.60 the hourly sigma is ~0.0064 in LOG units. A
    level 200 dollars away is 0.70 sigma; dividing the dollar gap by the same
    sigma gives ~31,000, so `max_dist_sig=1.0` would have vetoed every bar.
    """
    px, lvl, rv = 45_000.0, 44_800.0, 0.60
    sig = np.array([rv / np.sqrt(365 * 24)])
    led = HandLevels.from_records([{"price": lvl, "as_of": "2020-01-01T00:00:00Z"}])
    dt = pd.Series(pd.to_datetime(["2026-06-01T00:00:00Z"]))
    dn, up = hand_distance_sig(pd.Series([px]), dt, led, sig)
    assert dn[0] == pytest.approx(np.log(px / lvl) / sig[0], rel=1e-9)
    assert 0.5 < dn[0] < 1.0, f"a $200 gap should be under one sigma, got {dn[0]}"
    assert abs(dn[0]) < 50, "a dollar-over-log-sigma bug shows up as a huge number"

    # and end to end: a level two hundred dollars away must not veto everything
    oos = _oos(n=9000, seed=31)
    st = walk_forward_gate(oos, ECON, select_days=30, min_catch=1)
    st = apply_veto(st, _panel_for(oos, px=px, rv=rv), HandVeto(led, max_dist_sig=1.0))
    assert st.vetoed.veto["bars_vetoed"] == 0, "within one sigma, nothing should be refused"


def test_an_empty_ledger_is_exactly_the_identity():
    oos = _oos(n=9000, seed=17)
    st = walk_forward_gate(oos, ECON, select_days=30, min_catch=1)
    st = apply_veto(st, _panel_for(oos), HandVeto(HandLevels([])))
    assert st.vetoed is not None and st.vetoed.veto["inert"]
    assert st.vetoed.veto["bars_vetoed"] == 0
    assert st.vetoed.n_caught == st.chosen.n_caught
    assert st.vetoed.cost_bps == pytest.approx(st.chosen.cost_bps)


def test_a_level_dated_in_the_future_vetoes_every_bar():
    """Invisible before its `as_of` -- the same rule as the level features."""
    oos = _oos(n=9000, seed=19)
    st = walk_forward_gate(oos, ECON, select_days=30, min_catch=1)
    future = HandLevels.from_records([{"price": 45_000, "as_of": "2030-01-01T00:00:00Z"}])
    st = apply_veto(st, _panel_for(oos), HandVeto(future, max_dist_sig=10.0))
    assert st.vetoed.n_caught == 0, "a level nobody had written down yet allowed an arm"
    assert st.vetoed.cost_bps < st.chosen.cost_bps


def test_vetoing_can_cut_carry_but_can_never_add_an_episode():
    oos = _oos(n=9000, seed=23)
    st = walk_forward_gate(oos, ECON, select_days=30, min_catch=1)
    far = HandLevels.from_records([{"price": 1_000.0, "as_of": "2020-01-01T00:00:00Z"}])
    st = apply_veto(st, _panel_for(oos, px=45_000.0), HandVeto(far, max_dist_sig=0.5))
    assert st.vetoed.n_caught <= st.chosen.n_caught
    assert st.vetoed.cost_bps <= st.chosen.cost_bps + 1e-9


def test_the_veto_is_priced_on_the_same_clock_as_the_row_it_is_compared_to():
    """The veto cannot be re-derived with a different episode definition.

    An earlier shape took `min_gap_bars` again at veto time, so a caller passing
    a non-default value priced the vetoed row against a different episode set
    than the row above it in the table.
    """
    oos = _oos(n=9000, seed=37)
    st = walk_forward_gate(oos, ECON, min_gap_bars=48, select_days=30, min_catch=1)
    st = apply_veto(st, _panel_for(oos), HandVeto(HandLevels([])))
    assert st.vetoed.n_episodes == st.chosen.n_episodes == len(st.clock.episodes)
    assert st.vetoed.span_days == pytest.approx(st.chosen.span_days)


def test_an_arm_carries_across_a_fold_boundary():
    """Restarting the state machine per fold charges a false arm at each one.

    With 149 folds that artifact was large enough to dominate the cost it was
    being compared against, so the machine runs once with per-bar thresholds.
    """
    n = 600
    s = np.full(n, 0.9)                       # permanently above any threshold
    lv = np.where(np.arange(n) < n // 2, 0.5, 0.5)      # two "folds", same level
    pol = ArmPolicy(arm_q=0.99, min_dwell_bars=1, warmup_bars=0)
    dec, _ = arm_schedule(s, lv, lv * HYSTERESIS, pol)
    assert dec.all(), "a continuously hot score must be one arm, not two"
    assert len(np.flatnonzero(dec & ~_shift(dec, 1))) == 1

    # and a per-bar threshold that rises mid-way does stand the schedule down
    rising = np.where(np.arange(n) < n // 2, 0.5, 0.95)
    dec2, _ = arm_schedule(s, rising, rising * HYSTERESIS, pol)
    assert dec2[: n // 2].all() and not dec2[-1], "per-bar levels must still bite"


def test_a_declustered_forward_label_starts_exactly_its_horizon_before_the_move():
    """The episode timestamp is one horizon EARLIER than the thing it labels.

    `label_cascade` at bar t is 1 when the move happens in (t, t+horizon], so a
    move at bar m lights up every bar from m-nb to m-1. `episode_starts` keeps
    the earliest of those, which is m-nb -- not m. Measuring an episode's
    economics over the horizon that follows its own timestamp therefore stops
    exactly where the money starts, which cost this repo a 22x discrepancy
    before it was understood. CONTRACT 24.
    """
    from signal.cascade import label_cascade

    nb, n, moves = 12, 400, (150, 300)
    p = pd.DataFrame({
        "ts_ms": dt_to_ms(pd.date_range("2024-01-01", periods=n, freq="5min", tz="UTC")),
        "max_abs_min_ret": np.full(n, 1e-4),
        "min_min_ret": np.full(n, -1e-4),
    })
    p.loc[list(moves), "max_abs_min_ret"] = 0.05        # the only real moves

    y = label_cascade(p, horizon_min=60, threshold=0.02, kind="abs")
    starts = episode_starts(y, min_gap_bars=nb)

    # one episode per move, each sitting a full horizon ahead of it
    assert list(starts) == [m - nb for m in moves]
    # and the move is the LAST bar of the window that follows the episode,
    # so a window of exactly `nb` bars from the episode would just reach it
    for s, m in zip(starts, moves):
        window = p["max_abs_min_ret"].to_numpy()[s + 1: s + 1 + nb]
        assert int(np.argmax(window)) == nb - 1
        assert s + 1 + int(np.argmax(window)) == m
