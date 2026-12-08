"""Guards on the dormant-trigger monitor.

The monitor's job is to stay silent for years and then be right once, so the
failure that matters is a FALSE ARM. Two ways it could happen and both are
locked here: annualizing a 4-hourly symbol as if it were 8-hourly (which doubles
every reading and invents firings -- CONTRACT 43 records this as a live bug in
the archive path), and arming on a single spike instead of a confirmed run.

Every test stubs the fetch, so none of this touches the network.
"""
import numpy as np
import pandas as pd
import pytest

from signal.monitor import (SYMBOLS, Reading, annualize, check,
                            infer_interval_hours, read_symbol)

H = 3_600_000
T0 = pd.Timestamp("2026-12-01T00:00:00Z").value // 10**6


def stub(rates, interval_h=8.0):
    """A fetch returning `rates` on an `interval_h` grid, oldest first.

    Anchored so the NEWEST settlement is one interval old, i.e. fresh. These
    tests are about the gating logic; staleness has its own tests below, and
    pinning a fixed date here would quietly make every one of them stale as the
    calendar moved and stop them testing arming at all.
    """
    def _fetch(symbol, limit=12, client=None):
        n = len(rates)
        last = (pd.Timestamp.now(tz="UTC").value // 10**6) - int(interval_h * H)
        return pd.DataFrame({
            "ts_ms": [last - int((n - 1 - i) * interval_h * H) for i in range(n)],
            "rate": list(rates),
        })
    return _fetch


def test_the_stub_itself_is_fresh_so_these_tests_test_arming():
    """Guard on the harness: if the stub drifts stale, the suite goes green by
    refusing to arm and stops checking anything."""
    r = read_symbol("BTCUSDT", k=1, fetch=stub([4e-4] * 3))
    assert not r.stale, "stub produced stale data; arming tests would be vacuous"


def test_the_interval_is_read_off_the_settlement_gaps():
    for ivl in (1.0, 2.0, 4.0, 8.0):
        ts = [T0 + int(i * ivl * H) for i in range(6)]
        assert infer_interval_hours(ts) == pytest.approx(ivl)


def test_one_missed_settlement_does_not_move_the_inferred_interval():
    """Median, not mean: a gap must not reprice every reading."""
    ts = [T0, T0 + 8 * H, T0 + 24 * H, T0 + 32 * H, T0 + 40 * H]
    assert infer_interval_hours(ts) == pytest.approx(8.0)


def test_too_few_settlements_gives_nan_rather_than_assuming_eight_hours():
    assert np.isnan(infer_interval_hours([T0]))
    assert np.isnan(infer_interval_hours([]))


def test_a_four_hourly_symbol_is_not_read_as_double():
    """The regression that matters: TIAUSDT settles 4-hourly throughout.

    0.015% per 4h is 32.9% annualized and arms; read as 8-hourly it would print
    65.7% -- the same state, but every borderline name would arm falsely.
    """
    r = read_symbol("TIAUSDT", fetch=stub([1.5e-4] * 4, interval_h=4.0))
    assert r.interval_hours == pytest.approx(4.0)
    assert r.funding_ann == pytest.approx(1.5e-4 * 6 * 365)
    assert r.funding_ann != pytest.approx(1.5e-4 * 3 * 365)


def test_a_single_spike_does_not_arm():
    """2025-26's actual shape: 92% of elevated runs are one settlement."""
    r = read_symbol("XRPUSDT", fetch=stub([0.0, 0.0, 4e-4, 0.0]))
    assert r.funding_ann < 0.30          # the spike is not the latest settlement
    assert r.depth == 0 and not r.armed


def test_an_unconfirmed_run_reports_its_distance_to_arming():
    r = read_symbol("XRPUSDT", k=3, fetch=stub([0.0, 4e-4, 4e-4]))
    assert r.depth == 2 and not r.armed


def test_a_confirmed_run_arms():
    r = read_symbol("XRPUSDT", k=3, fetch=stub([0.0, 4e-4, 4e-4, 4e-4]))
    assert r.depth == 3 and r.armed
    assert r.funding_ann == pytest.approx(4e-4 * 3 * 365)


def test_a_run_that_has_just_broken_disarms_immediately():
    """Depth counts the run ending NOW, so one quiet settlement stands it down."""
    r = read_symbol("XRPUSDT", k=3, fetch=stub([4e-4, 4e-4, 4e-4, 1e-5]))
    assert r.depth == 0 and not r.armed


def test_negative_funding_never_arms_however_large():
    """The mirror trade is unpriced (CONTRACT 43); this trigger is one-sided."""
    r = read_symbol("APTUSDT", k=3, fetch=stub([-9e-4] * 6))
    assert r.funding_ann < -0.9 and r.depth == 0 and not r.armed


def test_a_fetch_failure_is_reported_not_raised():
    """One bad symbol must not blind the monitor to the other nineteen."""
    def boom(symbol, limit=12, client=None):
        raise RuntimeError("503 from the venue")
    r = read_symbol("BTCUSDT", fetch=boom)
    assert isinstance(r, Reading) and not r.armed
    assert "503 from the venue" in r.error


def test_a_limit_that_cannot_confirm_the_depth_is_rejected():
    with pytest.raises(ValueError, match="cannot confirm"):
        read_symbol("BTCUSDT", k=6, limit=3, fetch=stub([4e-4] * 3))


def test_the_sweep_puts_the_hottest_name_first_and_keeps_errors_last():
    def _fetch(symbol, limit=12, client=None):
        if symbol == "ETHUSDT":
            raise RuntimeError("nope")
        rate = {"BTCUSDT": 1e-5, "SOLUSDT": 5e-4}[symbol]
        return stub([rate] * 4)(symbol, limit, client)
    # allow_archive=False, or the failing name silently succeeds over the
    # network through the fallback and this stops being a test of error handling.
    df = check(("BTCUSDT", "ETHUSDT", "SOLUSDT"), fetch=_fetch, allow_archive=False)
    assert df.symbol.tolist() == ["SOLUSDT", "BTCUSDT", "ETHUSDT"]
    assert df.armed.tolist() == [True, False, False]


def test_the_default_universe_is_the_twenty_names_that_were_measured():
    assert len(SYMBOLS) == 20 and len(set(SYMBOLS)) == 20
    assert SYMBOLS[0] == "BTCUSDT" and "TIAUSDT" in SYMBOLS


def test_annualize_is_monotone_in_cadence():
    assert (annualize(1e-4, 4.0) > annualize(1e-4, 8.0) > annualize(1e-4, 24.0))


# --- the failure that matters most: blindness must not read as calm -----------

def test_a_stale_reading_never_arms_however_deep_the_run():
    """A run read off week-old settlements may have broken since."""
    old = pd.Timestamp("2026-11-01T00:00:00Z").value // 10**6

    def _fetch(symbol, limit=12, client=None):
        return pd.DataFrame({"ts_ms": [old + i * 8 * H for i in range(6)],
                             "rate": [4e-4] * 6})
    r = read_symbol("XRPUSDT", k=3, fetch=_fetch,
                    now=pd.Timestamp("2026-12-08T00:00:00Z"))
    assert r.depth == 6 and r.stale and not r.armed and not r.usable


def test_a_fresh_reading_is_usable_and_can_arm():
    now = pd.Timestamp("2026-12-08T00:00:00Z")
    base = now.value // 10**6 - 6 * 8 * H

    def _fetch(symbol, limit=12, client=None):
        return pd.DataFrame({"ts_ms": [base + i * 8 * H for i in range(6)],
                             "rate": [4e-4] * 6})
    r = read_symbol("XRPUSDT", k=3, fetch=_fetch, now=now)
    assert not r.stale and r.usable and r.armed


def test_the_summary_says_cannot_confirm_rather_than_nothing_armed(capsys):
    """The bug this guards: every symbol failing printed 'Nothing armed'."""
    from rich.console import Console

    from signal.monitor import print_monitor

    def boom(symbol, limit=12, client=None):
        raise RuntimeError("451 refused")
    df = check(("BTCUSDT", "ETHUSDT"), fetch=boom, allow_archive=False)
    print_monitor(df, console=Console(width=200, no_color=True))
    out = capsys.readouterr().out
    assert "CANNOT CONFIRM" in out
    assert "Nothing armed" not in out
    assert "could not look" in out


def test_the_summary_says_nothing_armed_only_when_every_name_was_fresh(capsys):
    from rich.console import Console

    from signal.monitor import print_monitor
    now = pd.Timestamp.now(tz="UTC")
    base = now.value // 10**6 - 4 * 8 * H

    def _fetch(symbol, limit=12, client=None):
        return pd.DataFrame({"ts_ms": [base + i * 8 * H for i in range(4)],
                             "rate": [1e-5] * 4})
    df = check(("BTCUSDT", "ETHUSDT"), fetch=_fetch, allow_archive=False)
    print_monitor(df, console=Console(width=200, no_color=True))
    out = capsys.readouterr().out
    assert "Nothing armed" in out and "CANNOT CONFIRM" not in out


def test_the_archive_fallback_is_used_and_labelled(capsys):
    """A geo-blocked live source must degrade to a DATED answer, not silence."""
    from rich.console import Console

    from signal.monitor import print_monitor
    old = pd.Timestamp("2026-11-20T00:00:00Z").value // 10**6

    def dead(symbol, limit=12, client=None):
        raise RuntimeError("451")

    def arch(symbol, limit=12, client=None):
        return pd.DataFrame({"ts_ms": [old + i * 8 * H for i in range(4)],
                             "rate": [1e-5] * 4})
    df = check(("BTCUSDT",), fetch=dead, archive=arch)
    assert df.source.tolist() == ["archive"]
    assert bool(df.stale.iloc[0]) and not bool(df.armed.iloc[0])
    print_monitor(df, console=Console(width=200, no_color=True))
    assert "CANNOT CONFIRM" in capsys.readouterr().out


def test_an_all_archive_sweep_names_the_geo_block_as_the_cause(capsys):
    """A geo-block produces no errors at all once the fallback works, so the
    hint has to key off the source rather than off failures."""
    from rich.console import Console

    from signal.monitor import print_monitor
    old = pd.Timestamp("2026-11-20T00:00:00Z").value // 10**6

    def dead(symbol, limit=12, client=None):
        raise RuntimeError("451")

    def arch(symbol, limit=12, client=None):
        return pd.DataFrame({"ts_ms": [old + i * 8 * H for i in range(4)],
                             "rate": [1e-5] * 4})
    df = check(("BTCUSDT", "ETHUSDT"), fetch=dead, archive=arch)
    assert not df.error.astype(bool).any()      # the fallback hid the failures
    print_monitor(df, console=Console(width=200, no_color=True))
    out = capsys.readouterr().out
    assert "451" in out and "archive" in out
