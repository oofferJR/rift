"""Guards on the persistence gate, mostly against look-ahead.

CONTRACT 44's result depends on the gate being causal. The forward-looking
version of the same idea -- "how long does the run containing this bar last" --
is a one-character change away, reads more naturally, and inflates the backtest
beyond anything tradeable. So causality is asserted directly: truncating the
series must not change any value that survives truncation.
"""
import numpy as np
import pytest

from signal.basis import elevated_run_depth, persistence_gate


def test_depth_counts_the_run_ending_here():
    got = elevated_run_depth([False, True, True, True, False, True])
    assert got.tolist() == [0, 1, 2, 3, 0, 1]


def test_depth_is_causal_so_truncation_cannot_change_the_past():
    """The whole point. A forward-looking variant fails this on every prefix."""
    rng = np.random.default_rng(0)
    flag = rng.random(400) < 0.4
    full = elevated_run_depth(flag)
    for cut in (1, 7, 50, 399, 400):
        assert elevated_run_depth(flag[:cut]).tolist() == full[:cut].tolist()


def test_a_run_that_is_still_open_at_the_end_is_not_truncated_away():
    assert elevated_run_depth([True] * 5).tolist() == [1, 2, 3, 4, 5]


def test_k_equals_one_is_exactly_the_level_rule():
    f = np.array([0.5, 0.1, 0.4, 0.4, -0.2])
    assert persistence_gate(f, 0.30, k=1).tolist() == (f > 0.30).tolist()


def test_the_gate_tightens_monotonically_in_k():
    """Every entry at depth k is also an entry at every smaller depth."""
    rng = np.random.default_rng(1)
    f = rng.normal(0.2, 0.4, 500)
    prev = persistence_gate(f, 0.30, k=1)
    for k in (2, 3, 5, 8):
        cur = persistence_gate(f, 0.30, k=k)
        assert np.all(cur <= prev), f"k={k} admitted an entry k={k-1} rejected"
        assert cur.sum() <= prev.sum()
        prev = cur


def test_the_gate_fires_only_from_the_kth_settlement_of_a_run():
    f = np.array([0.0, 0.5, 0.5, 0.5, 0.5, 0.0, 0.5])
    assert persistence_gate(f, 0.30, k=3).tolist() == [
        False, False, False, True, True, False, False]


def test_a_gap_in_the_funding_history_breaks_a_run_instead_of_bridging_it():
    """NaN is missing data, not a quiet continuation of the elevation."""
    f = np.array([0.5, 0.5, np.nan, 0.5, 0.5])
    assert persistence_gate(f, 0.30, k=3).tolist() == [False] * 5
    assert persistence_gate(f, 0.30, k=2).tolist() == [
        False, True, False, False, True]


def test_a_single_settlement_spike_is_refused_at_k_of_three():
    """The 2025-26 case: 92% of runs are length 1, so the gate takes nothing."""
    f = np.array([0.0, 0.9, 0.0, 0.0, 0.8, 0.0, 0.0, 1.2, 0.0])
    assert not persistence_gate(f, 0.30, k=3).any()
    assert persistence_gate(f, 0.30, k=1).sum() == 3


def test_k_below_one_is_rejected_rather_than_silently_meaning_k_equals_one():
    with pytest.raises(ValueError, match="number of settlements"):
        persistence_gate(np.array([0.5]), 0.30, k=0)
