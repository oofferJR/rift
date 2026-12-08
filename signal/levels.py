"""Round-number levels: the discretionary overlay, made testable.

The claim this module exists to test is a trader's claim, stated plainly: if
BTC loses 50,000 it probably sees 45,000, and if it loses 45,000 it probably
sees 42,000. Levels are where stops sit, so breaking one releases a wave of
market orders that carries price to the next one.

The mechanism is real and documented. Osler (2003, J. Finance; FRBNY Staff
Report 150) obtained the actual order book of a large FX dealer and found
stop-loss SELL orders bunch just BELOW round numbers while take-profit orders
bunch AT them, and that trends run unusually fast once price reaches levels
where stops are known to cluster. That is this claim, measured, with the order
book visible rather than assumed. Urquhart (2017, Economics Letters) confirms
the clustering premise in BTC specifically -- over 10% of prices end in 00 --
but reports NO significant return pattern after a round number is reached.

Those two findings are not in conflict and the difference is the whole design
of this module. Urquhart tests an UNCONDITIONAL question: knowing price is at a
round number, what is the next return? Osler tests a CONDITIONAL one: given a
level is being broken, does the move accelerate? A stop cascade is a
conditional-variance event, not a conditional-mean one. Stops sitting below
50,000 do not tell you whether 50,000 breaks; they tell you what happens IF it
does. So nothing here predicts direction. Everything here is a feature for the
cascade hazard that the rest of signal/ already models.

THREE WAYS THIS GOES WRONG, AND WHAT IS DONE ABOUT EACH.

  THE LEVEL IS NOT SPECIAL, THE GEOMETRY IS. A model fed "price just crossed a
  level from above" learns momentum, because price crossing ANY price from above
  is a down move. The grid alone cannot separate roundness from momentum. So
  every test here is run against a PLACEBO GRID: the same lattice shifted by
  half a step, so 41,500 / 42,500 / 43,500 replace 41,000 / 42,000 / 43,000.
  Identical spacing, identical crossing geometry, identical interaction with
  trend -- no roundness. If the real grid does not beat the shifted one, the
  effect was never about round numbers and the feature is a momentum term
  wearing a costume.

  SCALE. 50,000 is round today; 500 was round in 2016 and 5 in 2011. A grid
  pinned to today's decade fits the last two years and is meaningless over the
  history that contains the cascades worth studying. The grid here is generated
  from price: the step is the largest {1, 2.5, 5} x 10^n at or below a target
  fraction of spot, so it is ~2.5% of price (the minor grid) or ~10% (the major
  grid) at every price BTC has ever had. At 50,000 that yields exactly the
  levels in the claim -- 1,000s for the minor grid, 5,000s for the major -- and
  at 500 it yields 10s and 50s.

  HINDSIGHT IN THE HAND-ENTERED LEVELS. The discretionary half is where a
  backtest dies quietly. A level typed in today and applied to 2021 is not a
  forecast, it is a memory, and it will score beautifully. So a hand level
  without an `as_of` timestamp is REJECTED rather than defaulted to the start of
  history, and `HandLevels.visible(ts)` returns only levels whose `as_of` is at
  or before the bar being featurized. The consequence is worth stating in the
  open: a ledger started today has no history, so the discretionary overlay
  CANNOT be backtested here. It can only accrue a track record forward from the
  day it is first written down. That is not a limitation of the code.

Distances are measured in units of trailing hourly volatility, never in percent.
Three percent from a level is nothing at 80% annualized vol and is the whole
day's range at 15%. A percentage distance makes the feature a disguised vol
feature, and vol is already in the baseline this has to beat.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from loguru import logger

MIN_PER_YEAR = 365 * 24 * 60
HOURS_PER_YEAR = 365 * 24

# The lattice is DECIMAL and ABSOLUTE: levels are multiples of 1 or 5 times a
# power of ten, forever, at every price BTC has ever had. 2,500 is not in the
# set -- people say "forty-five thousand" and "fifty thousand", not "forty-two
# thousand five hundred", and a grid that admits 2,500 generates levels nobody
# trades to and dilutes the ones they do.
_MANTISSA = np.array([1.0, 5.0])

# Which tier is SELECTED is a function of price: the minor grid is the coarsest
# decimal tier still inside ~3% of the anchor, which is the 1,000s at BTC
# 50,000. The tier is chosen from a slow trailing anchor, never from spot --
# see `anchor_price`.
MINOR_TARGET = 0.03

# The major grid is ONE TIER UP from the minor one, not an independent target.
# The obvious alternative -- a second percentage target, say 12% -- collapses:
# between BTC 33,333 and 41,667 both 3% and 12% select the 1,000 tier, the two
# grids become the same grid, and the air-gap feature is identically zero across
# a price range the 2022 bottom sat in for months. Stepping tiers cannot
# collapse by construction.
MAJOR_TARGET = "one tier up"


def nice_step(px: np.ndarray | pd.Series | float, target: float = MINOR_TARGET) -> np.ndarray:
    """Largest {1, 5} x 10^n at or below `target` * price.

    Returns an array even for scalar input, because every caller here is
    vectorized over a price column and a scalar would broadcast silently into
    the wrong shape exactly once, in production.
    """
    p = np.atleast_1d(np.asarray(px, dtype=float))
    t = p * float(target)
    bad = ~np.isfinite(t) | (t <= 0)
    t = np.where(bad, 1.0, t)
    dec = np.floor(np.log10(t))
    # Include the decade below as well: at t just under 5x10^n the qualifying
    # candidate is 1x10^n, and at t just under 1x10^n it is 5x10^(n-1).
    pw = np.stack([10.0 ** (dec - 1.0), 10.0 ** dec], axis=1)          # (n, 2)
    cand = (_MANTISSA[None, None, :] * pw[:, :, None]).reshape(len(p), -1)
    ok = cand <= t[:, None] * (1.0 + 1e-12)
    step = np.where(ok, cand, -np.inf).max(axis=1)
    return np.where(bad, np.nan, step)


def step_up(step: np.ndarray) -> np.ndarray:
    """The next decimal tier above `step`: 1 -> 5, 5 -> 10. So 1,000 -> 5,000."""
    st = np.asarray(step, dtype=float)
    with np.errstate(invalid="ignore", divide="ignore"):
        dec = np.floor(np.log10(st) + 1e-9)
        mant = st / (10.0 ** dec)
    return np.where(mant < 3.0, st * 5.0, st * 2.0)


def anchor_price(px: pd.Series, bar: str = "5min", days: int = 7) -> pd.Series:
    """Trailing median price, used only to CHOOSE which decimal tier is in play.

    The tier must not be a function of spot. If it were, the grid would re-scale
    the instant price crossed a tier boundary -- 50,000 -- and the nearest level
    below would jump by thousands of dollars for no reason in the world. That
    jump registers as a downward break, at a round number, in the real arm and
    not in the placebo, which is a confound manufactured by the feature code.
    A seven-day trailing median moves slowly enough that the tier changes
    between regimes and never inside an event, and it is point-in-time.
    """
    per_day = max(1, int(round(1440.0 / (pd.Timedelta(bar).total_seconds() / 60.0))))
    n = max(2, per_day * int(days))
    return pd.to_numeric(px, errors="coerce").rolling(n, min_periods=per_day).median()


def grid_bounds(px: np.ndarray | pd.Series, target: float | str = MINOR_TARGET,
                offset: float = 0.0, anchor: np.ndarray | pd.Series | None = None
                ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Nearest grid level below and above each price, plus the step used.

    `offset` shifts the lattice by that fraction of a step and is how the
    placebo is built: offset=0.5 puts levels at 41,500 / 42,500 instead of
    41,000 / 42,000, preserving spacing and destroying roundness.

    `target` is a fraction of the anchor, or the string `MAJOR_TARGET` for the
    tier one step above the minor grid.

    `anchor` selects the tier; it defaults to price itself, which is correct for
    a one-off query and wrong for a time series. Callers working on a panel pass
    `anchor_price(px)`.

    A price sitting exactly on a level is treated as being ON the level, not
    above it: `below` equals the price itself and the distance is zero. The
    alternative -- snapping to the level underneath -- would report a round
    price as being a full step clear of support.
    """
    p = np.asarray(px, dtype=float)
    a = p if anchor is None else np.asarray(anchor, dtype=float)
    ref = np.where(np.isfinite(a), a, p)
    if isinstance(target, str):
        if target != MAJOR_TARGET:
            raise ValueError(f"target must be a fraction or {MAJOR_TARGET!r}, got {target!r}")
        step = step_up(nice_step(ref, MINOR_TARGET))
    else:
        step = nice_step(ref, target)
    with np.errstate(invalid="ignore", divide="ignore"):
        k = np.floor(p / step - offset)
        below = (k + offset) * step
        above = (k + 1.0 + offset) * step
    return below, above, step


@dataclass
class HandLevel:
    """One discretionary level, with the time it became known.

    `as_of` is not metadata. It is the only thing standing between a
    discretionary overlay and a backtest of hindsight.
    """
    price: float
    as_of: pd.Timestamp
    note: str = ""

    def __post_init__(self) -> None:
        self.price = float(self.price)
        if not np.isfinite(self.price) or self.price <= 0:
            raise ValueError(f"hand level price must be positive and finite, got {self.price!r}")


class HandLevels:
    """A point-in-time ledger of hand-entered levels.

    Load from YAML:

        levels:
          - price: 45000
            as_of: 2026-12-06T00:00:00Z
            note: weekly support, held twice

    Every entry MUST carry `as_of`. An entry without one raises, because the
    only sane default -- the beginning of history -- is the bug this class
    exists to prevent, and the other default, "now", silently makes the level
    invisible to every backtest and visible in live trading, which is worse
    than an exception.
    """

    def __init__(self, levels: list[HandLevel] | None = None) -> None:
        self.levels = sorted(levels or [], key=lambda l: l.as_of)

    @classmethod
    def from_yaml(cls, path: str | Path) -> "HandLevels":
        path = Path(path)
        if not path.exists():
            logger.warning("no hand-level ledger at {}; discretionary features will be empty", path)
            return cls([])
        doc = yaml.safe_load(path.read_text()) or {}
        return cls.from_records(doc.get("levels") or [])

    @classmethod
    def from_records(cls, records: list[dict]) -> "HandLevels":
        out: list[HandLevel] = []
        for i, r in enumerate(records):
            if "as_of" not in r or r["as_of"] in (None, ""):
                raise ValueError(
                    f"hand level #{i} ({r.get('price')!r}) has no `as_of`. A level without "
                    "a timestamp cannot be told apart from hindsight; add the UTC time you "
                    "decided on it."
                )
            ts = pd.Timestamp(r["as_of"])
            ts = ts.tz_localize("UTC") if ts.tz is None else ts.tz_convert("UTC")
            out.append(HandLevel(price=r["price"], as_of=ts, note=str(r.get("note", ""))))
        return cls(out)

    def visible(self, ts: pd.Timestamp | datetime) -> np.ndarray:
        """Prices of levels known at or before `ts`. Sorted ascending."""
        t = pd.Timestamp(ts)
        t = t.tz_localize("UTC") if t.tz is None else t.tz_convert("UTC")
        return np.sort(np.array([l.price for l in self.levels if l.as_of <= t], dtype=float))

    def nearest(self, px: pd.Series, dt: pd.Series) -> tuple[np.ndarray, np.ndarray]:
        """Nearest visible hand level below and above each (price, time) pair.

        Implemented as one pass over the ledger in `as_of` order rather than a
        per-bar scan: the visible set only ever grows, so each level switches on
        at one timestamp and stays on. NaN where nothing is known yet -- which
        for a ledger begun today is every historical bar, by design.
        """
        p = np.asarray(px, dtype=float)
        t = pd.to_datetime(np.asarray(dt), utc=True)
        below = np.full(len(p), np.nan)
        above = np.full(len(p), np.nan)
        if not self.levels:
            return below, above
        for lv in self.levels:
            live = t >= lv.as_of
            if not live.any():
                continue
            lo = live & (lv.price <= p) & (np.isnan(below) | (lv.price > np.nan_to_num(below, nan=-np.inf)))
            below = np.where(lo, lv.price, below)
            hi = live & (lv.price > p) & (np.isnan(above) | (lv.price < np.nan_to_num(above, nan=np.inf)))
            above = np.where(hi, lv.price, above)
        return below, above

    def __len__(self) -> int:
        return len(self.levels)


def decluster(bars: np.ndarray, min_gap_bars: int) -> np.ndarray:
    """Keep an event only if the previous KEPT event is `min_gap_bars` back.

    `bars` are BAR POSITIONS, not index labels. De-clustering is a statement
    about how many bars apart two events are, so on a frame with rows dropped an
    index-derived gap would be read as elapsed bars and events that should merge
    would survive. Returns a boolean mask over `bars`.

    "One event" is load-bearing in this repo -- counting every bar of an
    overlapping run inflates event counts several-fold and every standard error
    built on them -- so the rule lives here once and is called from
    `break_events` and from `signal.gate.episode_starts`.
    """
    keep = np.zeros(len(bars), dtype=bool)
    last = -(10 ** 9)
    for j, b in enumerate(np.asarray(bars, dtype="int64")):
        if b - last >= min_gap_bars:
            keep[j] = True
            last = int(b)
    return keep


def hand_distance_sig(px: pd.Series, dt: pd.Series, ledger: "HandLevels",
                      sigma_hour: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Distance to the nearest visible hand level below and above, in hourly sigma.

    LOG distance over a log-return sigma. The units have to match: `_sigma_hour`
    is a log-return standard deviation, so dividing a raw dollar gap by it is
    wrong by a factor of the price -- about 45,000x at BTC 45,000, which turns a
    "within 1 sigma" filter into one that passes nothing. This function exists so
    the feature builder and the deployment gate cannot disagree about it.
    """
    p = np.asarray(px, dtype=float)
    lo, hi = ledger.nearest(pd.Series(p), dt)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.log(p / lo) / sigma_hour, np.log(hi / p) / sigma_hour


def _sigma_hour(p: pd.DataFrame) -> np.ndarray:
    """Trailing volatility as a log-return standard deviation per HOUR.

    `rv_1h` in the panel is annualized, so the conversion is by sqrt of hours
    per year. It takes no bar length: the result is per hour whatever the
    sampling grid is, and a `bar_min` argument here would imply otherwise.
    Floored at 5 bps/hour so a dead-calm stretch cannot divide a distance up to
    infinity and hand the model a feature made of noise.
    """
    rv = pd.to_numeric(p["rv_1h"], errors="coerce").to_numpy(dtype=float)
    return np.maximum(rv / np.sqrt(HOURS_PER_YEAR), 5e-4)


def derive_level_features(p: pd.DataFrame, bar: str = "5min", offset: float = 0.0,
                          hand: HandLevels | None = None,
                          px_col: str = "perp") -> pd.DataFrame:
    """Add level features. Nothing here looks forward.

    `offset` of 0.0 is the real grid; 0.5 is the half-step placebo. The function
    is identical in both cases on purpose -- the placebo must go through exactly
    the same code, or a difference in result could be a difference in code.
    """
    bar_min = pd.Timedelta(bar).total_seconds() / 60.0
    per_hour = max(1, int(round(60.0 / bar_min)))
    out = p.copy()
    px = pd.to_numeric(out[px_col], errors="coerce").to_numpy(dtype=float)
    sig = _sigma_hour(out)
    anc = anchor_price(out[px_col], bar).to_numpy(dtype=float)

    mn_lo, mn_hi, mn_step = grid_bounds(px, MINOR_TARGET, offset, anc)
    mj_lo, mj_hi, mj_step = grid_bounds(px, MAJOR_TARGET, offset, anc)

    with np.errstate(invalid="ignore", divide="ignore"):
        out["lvl_dn_sig"] = np.log(px / mn_lo) / sig
        out["lvl_up_sig"] = np.log(mn_hi / px) / sig
        out["lvl_mj_dn_sig"] = np.log(px / mj_lo) / sig
        out["lvl_mj_up_sig"] = np.log(mj_hi / px) / sig
    # The air gap: unsupported room between the nearest small floor and the next
    # big one. This is the quantity the claim is actually about -- 45,000 breaks
    # and there is nothing until 42,000.
    out["lvl_air_sig"] = out["lvl_mj_dn_sig"] - out["lvl_dn_sig"]

    # Levels crossed downward recently, counted in LEVELS not in percent. Two
    # levels gone in an hour is the cascade; a slow grind through one is not.
    lo_s = pd.Series(mn_lo, index=out.index)
    mj_s = pd.Series(mj_lo, index=out.index)
    dn_minor = (lo_s.diff() < 0).astype("float64")
    dn_major = (mj_s.diff() < 0).astype("float64")
    out["lvl_break_dn_1h"] = dn_minor.rolling(per_hour, min_periods=1).sum()
    out["lvl_mj_break_dn_4h"] = dn_major.rolling(4 * per_hour, min_periods=1).sum()

    # Approach speed relative to remaining distance: how fast the floor is
    # closing. Capped because the ratio diverges as the distance goes to zero,
    # and an unbounded feature decides a logistic fit by itself.
    ret_1h = pd.to_numeric(out.get("ret_1h"), errors="coerce").to_numpy(dtype=float)
    drop_sig = -ret_1h / sig
    out["lvl_closing_dn"] = np.clip(drop_sig / (out["lvl_dn_sig"].to_numpy() + 0.25), -20.0, 20.0)

    if hand is not None and len(hand):
        out["lvl_hand_dn_sig"], out["lvl_hand_up_sig"] = hand_distance_sig(
            out[px_col], out["dt"], hand, sig)
    else:
        out["lvl_hand_dn_sig"] = np.nan
        out["lvl_hand_up_sig"] = np.nan

    for c in ("lvl_dn_sig", "lvl_up_sig", "lvl_mj_dn_sig", "lvl_mj_up_sig",
              "lvl_air_sig", "lvl_closing_dn"):
        out[c] = out[c].replace([np.inf, -np.inf], np.nan)
    return out


LEVEL_FEATURES = ["lvl_dn_sig", "lvl_up_sig", "lvl_mj_dn_sig", "lvl_mj_up_sig",
                  "lvl_air_sig", "lvl_break_dn_1h", "lvl_mj_break_dn_4h",
                  "lvl_closing_dn"]
HAND_FEATURES = ["lvl_hand_dn_sig", "lvl_hand_up_sig"]


# ---------------------------------------------------------------------------
# The decisive test: does breaking a ROUND level differ from breaking any level?
# ---------------------------------------------------------------------------
@dataclass
class BreakStudy:
    """Forward outcomes after downward level breaks, real grid vs placebo.

    `table` carries two inferences per measure and they are not interchangeable.
    `mw_p` is a Mann-Whitney p-value over EVENTS and is reported only because it
    is the obvious thing to compute: at a 240-minute horizon with breaks allowed
    60 minutes apart, neighbouring events share most of their forward window, so
    it is too small by an unknown factor. `boot_p` and the interval around
    `diff` come from resampling DAYS, which is the unit that actually repeats.
    Read the bootstrap; the Mann-Whitney is there to be compared against it.
    """
    target: float
    horizon_min: int
    real: pd.DataFrame
    placebo: pd.DataFrame
    table: pd.DataFrame

    @property
    def verdict(self) -> str:
        r = self.table[~self.table["measure"].str.contains("should match")]
        sig = r[(r["lo95"] > 0) | (r["hi95"] < 0)]
        if sig.empty:
            return ("No forward measure separates a round-level break from a half-step "
                    "placebo break once inference is clustered by day. The grid is a "
                    "momentum feature, not a roundness feature.")
        worse = sig[sig["measure"].str.contains("drawdown|rv /")]
        note = ""
        if len(worse) and all((worse["real"] - worse["placebo"]).abs() > 0):
            calmer = ((worse["measure"].str.contains("rv /") & (worse["diff"] < 0)) |
                      (worse["measure"].str.contains("drawdown") & (worse["diff"] > 0)))
            if calmer.all():
                note = (" Every separating measure says the round level is CALMER than "
                        "the placebo -- absorption at the level, not acceleration "
                        "through it.")
        return (f"{len(sig)} of {len(r)} forward measures separate round breaks from "
                f"placebo breaks, day-clustered 95% interval excluding zero.{note}")


def _forward_window(s: pd.Series, nb: int, how: str) -> pd.Series:
    """Aggregate bars t+1 .. t+nb. Strictly forward, strictly exclusive of t."""
    sh = s.shift(-1)
    r = sh.rolling(nb, min_periods=nb)
    agg = {"min": r.min, "max": r.max, "sum": r.sum}[how]()
    return agg.shift(-(nb - 1))


def break_events(p: pd.DataFrame, target: float = MAJOR_TARGET, offset: float = 0.0,
                 horizon_min: int = 60, bar: str = "5min",
                 min_gap_bars: int = 12, px_col: str = "perp") -> pd.DataFrame:
    """Downward crossings of the grid, de-clustered, with forward outcomes.

    A break is a bar whose nearest-level-below is lower than the previous bar's:
    price has crossed a level from above. De-clustering keeps the first break in
    any `min_gap_bars` run, because a cascade through four levels in twenty
    minutes is one event and counting it four times is how a sample of 90 events
    reports the standard error of 360.
    """
    bar_min = pd.Timedelta(bar).total_seconds() / 60.0
    per_hour = max(1, int(round(60.0 / bar_min)))
    nb = max(1, int(round(horizon_min / bar_min)))
    px = pd.to_numeric(p[px_col], errors="coerce")
    anc = anchor_price(px, bar).to_numpy(dtype=float)
    lo, hi, step = grid_bounds(px.to_numpy(), target, offset, anc)
    lo_s = pd.Series(lo, index=p.index)

    crossed = lo_s.diff() < 0
    # The level that was lost, and the floor now beneath price. Once 45,000 is
    # gone the next level down IS the current `below` -- 40,000 -- not one step
    # under it. Subtracting a step here would silently make `reached_next` a
    # test of whether price fell TWO levels, which the claim does not make and
    # which almost never happens inside an hour.
    lost = lo_s.shift(1)
    next_dn = lo_s.copy()

    fwd_min = _forward_window(px, nb, "min")
    fwd_max = _forward_window(px, nb, "max")
    fwd_var = _forward_window(pd.to_numeric(p["rv_bar"], errors="coerce"), nb, "sum")

    ev = pd.DataFrame({
        "dt": p["dt"].to_numpy(), "day": p["day"].to_numpy(), "px": px.to_numpy(),
        "lost": lost.to_numpy(), "next_dn": next_dn.to_numpy(), "step": step,
        "sig": _sigma_hour(p),
        "rv_1h_pre": pd.to_numeric(p["rv_1h"], errors="coerce").to_numpy(),
        "ret_1h_pre": pd.to_numeric(p.get("ret_1h"), errors="coerce").to_numpy(),
        "fwd_min": fwd_min.to_numpy(), "fwd_max": fwd_max.to_numpy(),
        "fwd_var": fwd_var.to_numpy(),
        # BAR POSITION, not the caller's index. De-clustering is a statement about
        # how many bars apart two breaks are, so it must not be computed from an
        # index the caller may have filtered: on a panel with rows dropped, index
        # gaps would be read as elapsed bars and the de-clustering would silently
        # keep breaks it should have merged.
        "bar": np.arange(len(p), dtype="int64"),
    })[crossed.to_numpy()].dropna(subset=["fwd_min", "lost", "next_dn"])

    if ev.empty:
        return ev
    ev = ev[decluster(ev["bar"].to_numpy(), min_gap_bars)].copy()

    # Forward measures. Drawdown in sigma units so a 2021 break and a 2026 break
    # are the same unit; "reached next" in level units so it answers the claim.
    ev["dd_sig"] = np.log(ev["fwd_min"] / ev["px"]) / ev["sig"]
    ev["ru_sig"] = np.log(ev["fwd_max"] / ev["px"]) / ev["sig"]
    ev["reached_next"] = (ev["fwd_min"] <= ev["next_dn"]).astype(float)
    ev["recovered"] = (ev["fwd_max"] >= ev["lost"]).astype(float)
    ev["fwd_rv"] = np.sqrt(ev["fwd_var"].clip(lower=0.0) * (MIN_PER_YEAR / horizon_min))
    ev["rv_ratio"] = ev["fwd_rv"] / ev["rv_1h_pre"].replace(0.0, np.nan)
    return ev.reset_index(drop=True)


def _mw_u(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    """Mann-Whitney U as (AUC, two-sided normal-approximation p). Ties averaged."""
    a = a[np.isfinite(a)]
    b = b[np.isfinite(b)]
    n1, n2 = len(a), len(b)
    if n1 < 3 or n2 < 3:
        return float("nan"), float("nan")
    allv = np.concatenate([a, b])
    order = np.argsort(allv, kind="mergesort")
    ranks = np.empty(len(allv), dtype=float)
    sv = allv[order]
    i = 0
    while i < len(sv):
        j = i
        while j + 1 < len(sv) and sv[j + 1] == sv[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2.0 + 1.0
        i = j + 1
    r1 = ranks[:n1].sum()
    u1 = r1 - n1 * (n1 + 1) / 2.0
    auc_ = u1 / (n1 * n2)
    _, cnt = np.unique(allv, return_counts=True)
    n = n1 + n2
    tie = (cnt ** 3 - cnt).sum()
    var = n1 * n2 / 12.0 * ((n + 1) - tie / (n * (n - 1.0)))
    if var <= 0:
        return float(auc_), float("nan")
    z = (u1 - n1 * n2 / 2.0) / np.sqrt(var)
    from math import erfc, sqrt
    return float(auc_), float(erfc(abs(z) / sqrt(2.0)))


def day_block_diff(real: pd.DataFrame, plac: pd.DataFrame, col: str,
                   n_boot: int = 4000, seed: int = 17) -> tuple[float, float, float, float]:
    """Real-minus-placebo difference in `col`, bootstrapped over DAYS.

    Days are resampled with replacement and the measure recomputed as a pooled
    ratio over the resampled days, so a day carrying forty overlapping breaks
    contributes one draw rather than forty. Returns (diff, lo95, hi95, p), where
    p is the two-sided bootstrap p-value: twice the smaller tail mass.
    """
    days = sorted(set(real["day"]) | set(plac["day"]))
    if len(days) < 10:
        return float("nan"), float("nan"), float("nan"), float("nan")

    def agg(ev: pd.DataFrame) -> np.ndarray:
        g = ev.groupby("day")[col].agg(["sum", "count"]).reindex(days).fillna(0.0)
        return g.to_numpy(dtype=float)

    R, P = agg(real), agg(plac)
    pooled = lambda A: A[:, 0].sum() / max(A[:, 1].sum(), 1.0)
    rng = np.random.default_rng(seed)
    nd = len(days)
    out = np.empty(n_boot)
    for b in range(n_boot):
        k = rng.integers(0, nd, nd)
        out[b] = pooled(R[k]) - pooled(P[k])
    base = pooled(R) - pooled(P)
    pv = 2.0 * min(float((out >= 0).mean()), float((out <= 0).mean()))
    return float(base), float(np.quantile(out, 0.025)), float(np.quantile(out, 0.975)), pv


def level_break_study(p: pd.DataFrame, target: float = MAJOR_TARGET,
                      horizon_min: int = 60, bar: str = "5min",
                      offset: float = 0.5, min_gap_bars: int = 12,
                      n_boot: int = 4000) -> BreakStudy:
    """Compare forward outcomes after real-grid breaks and placebo-grid breaks.

    The placebo is the same lattice shifted half a step. Both sets of breaks are
    downward crossings of an evenly spaced grid in the same market at nearly the
    same times, so trend, volatility and regime are matched by construction
    rather than by a model. The only thing that differs is whether the number
    crossed was round.

    `rv_1h_pre` is reported for both arms precisely so the matching can be
    checked instead of asserted: if the two arms differ in pre-break volatility,
    the forward comparison is confounded and the table says so.
    """
    real = break_events(p, target, 0.0, horizon_min, bar, min_gap_bars)
    plac = break_events(p, target, offset, horizon_min, bar, min_gap_bars)
    rows = []
    for name, col in [("pre-break rv_1h (should match)", "rv_1h_pre"),
                      ("pre-break 1h return (should match)", "ret_1h_pre"),
                      ("forward drawdown, sigma", "dd_sig"),
                      ("forward rally, sigma", "ru_sig"),
                      ("reached next level down", "reached_next"),
                      ("recovered the lost level", "recovered"),
                      ("forward rv / trailing rv", "rv_ratio")]:
        a = real[col].to_numpy(dtype=float) if col in real else np.array([])
        b = plac[col].to_numpy(dtype=float) if col in plac else np.array([])
        auc_, mw = _mw_u(b, a)   # AUC > 0.5 means the REAL arm ranks higher
        if len(real) and len(plac):
            d, lo, hi, bp = day_block_diff(real, plac, col, n_boot=n_boot)
        else:
            d = lo = hi = bp = float("nan")
        rows.append({"measure": name, "real": np.nanmean(a) if len(a) else np.nan,
                     "placebo": np.nanmean(b) if len(b) else np.nan,
                     "diff": d, "lo95": lo, "hi95": hi, "boot_p": bp,
                     "mw_auc": auc_, "mw_p": mw})
    return BreakStudy(target=target, horizon_min=horizon_min, real=real,
                      placebo=plac, table=pd.DataFrame(rows))
