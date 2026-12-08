"""Cascade prediction: can positioning and depth see a liquidation cascade coming?

The question this answers is narrow on purpose. The six-month cross-venue result
in this repo is one-event concentrated -- 94.7% of gross profit came from a
single day -- which means the strategy is not "arbitrage BTC across venues", it
is "be positioned on the handful of days a cascade happens". That reframes the
whole problem. If cascades are forecastable even weakly, capital can be deployed
selectively and the other 160 days cost nothing. If they are not, the strategy
is a lottery ticket with a known negative carry.

The honest version of this question has three traps, and the module is built
around avoiding them.

  OVERLAPPING LABELS. A 60-minute-ahead label at 5-minute sampling shares its
  window with the next eleven observations. Treating 52,128 bars as 52,128
  independent trials inflates every t-statistic by roughly sqrt(12). The real
  sample size is the number of distinct CASCADE DAYS -- 57 at the threshold used
  here -- and every standard error in this module is clustered by day to say so.

  LEAKAGE AT THE SPLIT. A training bar whose forward window reaches into the
  test period has already seen the answer. Training bars within one horizon of
  the boundary are PURGED, not merely ordered. Without purging a walk-forward
  reports out-of-sample scores that are partly in-sample.

  THE VOL BASELINE. Trailing realized volatility predicts future volatility --
  that is the best-established fact in this repo, measured at t=10.79 for the
  downside semivariance term. So a cascade model loaded with open interest,
  funding and book depth will score well whether or not those features matter,
  because vol is in there too. The only interesting number is the INCREMENT over
  a vol-only model, so that is what gets tested, with a bootstrap over days.

What "cascade" means here is operational, not theoretical: within the next H
minutes, does any one-minute bar move more than X%. That is the event that
outruns a venue's book and creates the dislocation this repo trades, and it is
measurable without reference to liquidation data nobody publishes.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from loguru import logger

from core.logit import LogitFit, auc, fit_logit, score_all
from data.panel import FEATURE_SETS, feature_columns

# Nested feature ladder. Each rung must beat the one below it to justify itself.
LADDER: list[tuple[str, tuple[str, ...]]] = [
    ("vol only", ("vol",)),
    ("+ flow", ("vol", "flow")),
    ("+ positioning", ("vol", "flow", "positioning")),
    ("+ liquidation", ("vol", "flow", "positioning", "liquidation")),
    ("+ depth", ("vol", "flow", "positioning", "liquidation", "depth")),
    ("+ basis", ("vol", "flow", "positioning", "liquidation", "depth", "basis")),
    ("+ ews", ("vol", "flow", "positioning", "liquidation", "depth", "basis", "ews")),
]

# Same ladder with depth removed, for the longer history. bookDepth begins
# 2023-01-01; open interest begins 2020-09-01, and dropping depth buys back the
# LUNA and FTX cascades -- which is most of the tail risk worth studying.
LADDER_NO_DEPTH: list[tuple[str, tuple[str, ...]]] = [
    ("vol only", ("vol",)),
    ("+ flow", ("vol", "flow")),
    ("+ positioning", ("vol", "flow", "positioning")),
    ("+ liquidation", ("vol", "flow", "positioning", "liquidation")),
    ("+ basis", ("vol", "flow", "positioning", "liquidation", "basis")),
    ("+ ews", ("vol", "flow", "positioning", "liquidation", "basis", "ews")),
]

# The round-number rung goes LAST, on top of everything that already survived.
# Put anywhere else it would be credited with the de-levering and early-warning
# signal it is correlated with: levels get broken during cascades, so a level
# feature entering before `liquidation` and `ews` absorbs their increment and
# reports it as its own.
LADDER_LEVELS: list[tuple[str, tuple[str, ...]]] = [
    ("vol only", ("vol",)),
    ("+ liquidation", ("vol", "liquidation")),
    ("+ ews", ("vol", "liquidation", "ews")),
    ("+ levels", ("vol", "liquidation", "ews", "levels")),
]


def label_cascade(p: pd.DataFrame, horizon_min: int = 60, threshold: float = 0.005,
                  kind: str = "abs", bar_min: float = 5.0) -> pd.Series:
    """1 if any 1-minute bar in the NEXT `horizon_min` minutes moves past `threshold`.

    The window is strictly forward and strictly exclusive of the current bar:
    bar t is labelled from bars t+1 .. t+H. Including bar t would label the
    present with the present, and the model would learn to detect a move it is
    already inside -- which backtests beautifully and forecasts nothing.

    `kind`: "abs" any large move, "down" only falls, "up" only rises. Downside is
    the interesting case given the 5.4x leverage asymmetry measured in vol/.
    """
    nb = max(1, int(round(horizon_min / bar_min)))
    if kind == "abs":
        src = p["max_abs_min_ret"]
        fwd = src.shift(-1).rolling(nb, min_periods=nb).max().shift(-(nb - 1))
        y = fwd > threshold
    elif kind == "down":
        src = p["min_min_ret"]
        fwd = src.shift(-1).rolling(nb, min_periods=nb).min().shift(-(nb - 1))
        y = fwd < -threshold
    elif kind == "up":
        src = p["max_abs_min_ret"].where(p["min_min_ret"] > -1e-9, np.nan)
        fwd = src.shift(-1).rolling(nb, min_periods=nb).max().shift(-(nb - 1))
        y = fwd > threshold
    else:
        raise ValueError(f"kind must be abs/down/up, got {kind!r}")
    out = y.where(fwd.notna())
    out.name = f"cascade_{kind}_{horizon_min}m_{threshold:g}"
    out.attrs["horizon_bars"] = nb
    return out


@dataclass
class WalkForward:
    """Out-of-sample predictions from a purged, expanding walk-forward."""
    label: str
    features: list[str]
    oos: pd.DataFrame                      # ts_ms, dt, day, fold, y, p
    folds: pd.DataFrame
    horizon_bars: int
    n_purged: int

    @property
    def scores(self) -> dict[str, float]:
        return score_all(self.oos["y"].to_numpy(), self.oos["p"].to_numpy())

    def day_scores(self) -> pd.DataFrame:
        return (self.oos.groupby("day")
                .apply(lambda d: pd.Series({"n": len(d), "n_pos": d["y"].sum(),
                                            "mean_p": d["p"].mean()}),
                       include_groups=False).reset_index())


def purged_walkforward(p: pd.DataFrame, y: pd.Series, features: list[str],
                       train_days: int = 60, test_days: int = 15,
                       l2: float = 1.0, min_pos: int = 20) -> WalkForward:
    """Expanding-window walk-forward with the boundary purged by one horizon.

    Folds advance by calendar days, not by equal row counts, so a quiet stretch
    and a volatile stretch are not silently given the same weight. A fold whose
    training window contains fewer than `min_pos` positive labels is skipped
    rather than fitted: a logistic fit on three events reports coefficients, and
    they are noise with a standard error attached.
    """
    nb = int(y.attrs.get("horizon_bars", 12))
    df = p[["ts_ms", "dt", "day"] + features].copy()
    df["y"] = y.astype("float64")
    df = df.dropna(subset=features + ["y"]).reset_index(drop=True)
    if df.empty:
        raise ValueError("no rows with all features present")

    days = sorted(df["day"].unique())
    oos_parts, fold_rows, purged_total = [], [], 0
    i = train_days
    while i < len(days):
        tr_days = set(days[:i])
        te_days = set(days[i:i + test_days])
        if not te_days:
            break
        tr = df[df["day"].isin(tr_days)]
        te = df[df["day"].isin(te_days)]
        # PURGE: drop training bars whose forward label reaches the test window.
        if len(tr) and len(te):
            cutoff = te["ts_ms"].min()
            keep = tr["ts_ms"] < cutoff - nb * (tr["ts_ms"].diff().median() or 300_000)
            purged_total += int((~keep).sum())
            tr = tr[keep]

        if len(te) == 0 or tr["y"].sum() < min_pos:
            fold_rows.append({"test_start": days[i], "n_train": len(tr),
                              "n_test": len(te), "train_pos": int(tr["y"].sum()),
                              "test_pos": int(te["y"].sum()), "fitted": False,
                              "auc": np.nan})
            i += test_days
            continue

        f = fit_logit(tr[features].to_numpy(), tr["y"].to_numpy(), names=features,
                      l2=l2, clusters=tr["day"].to_numpy())
        pr = f.predict(te[features].to_numpy())
        # ts_ms and fold travel with the predictions: a gate built on these
        # scores has to count armed TIME (dropna removes bars, so row count is
        # not time) and has to be able to choose its threshold from earlier
        # folds only. Neither is recoverable after the fact.
        oos_parts.append(pd.DataFrame({"ts_ms": te["ts_ms"].to_numpy(),
                                       "dt": te["dt"].to_numpy(), "day": te["day"].to_numpy(),
                                       "fold": len(oos_parts), "y": te["y"].to_numpy(),
                                       "p": pr}))
        fold_rows.append({"test_start": days[i], "n_train": len(tr), "n_test": len(te),
                          "train_pos": int(tr["y"].sum()), "test_pos": int(te["y"].sum()),
                          "fitted": True,
                          "auc": auc(te["y"].to_numpy(), pr) if te["y"].sum() else np.nan})
        i += test_days

    if not oos_parts:
        raise ValueError("no fold had enough positive labels to fit")
    return WalkForward(label=str(y.name), features=list(features),
                       oos=pd.concat(oos_parts, ignore_index=True),
                       folds=pd.DataFrame(fold_rows), horizon_bars=nb,
                       n_purged=purged_total)


# ---------------------------------------------------------------------------
# Does anything beat trailing volatility?
# ---------------------------------------------------------------------------
@dataclass
class LadderResult:
    label: str
    rows: pd.DataFrame
    deltas: pd.DataFrame
    full_fit: LogitFit | None = None
    base_rate: float = float("nan")
    n_event_days: int = 0
    notes: list[str] = field(default_factory=list)


def _fast_auc(y: np.ndarray, s: np.ndarray) -> float:
    """AUC without the tie-averaging pass. For bootstrap inner loops only.

    Scores here are continuous logistic probabilities, so exact ties are
    measure-zero and the tie handling in core.logit.auc costs a second sort for
    nothing. The reported point estimates still come from the exact version.
    """
    npos = y.sum()
    nneg = len(y) - npos
    if npos == 0 or nneg == 0:
        return np.nan
    order = np.argsort(s, kind="quicksort")
    r = np.empty(len(s))
    r[order] = np.arange(1, len(s) + 1)
    return (r[y > 0].sum() - npos * (npos + 1) / 2.0) / (npos * nneg)


def _day_bootstrap_auc_delta(oos_a: pd.DataFrame, oos_b: pd.DataFrame,
                             n_boot: int = 2000, seed: int = 11) -> tuple[float, float, float]:
    """Bootstrap the AUC difference by RESAMPLING DAYS, not rows.

    Resampling rows would treat twelve overlapping observations of one cascade
    as twelve independent facts and return a confidence interval several times
    too narrow. Days are the unit that repeats; days are what gets resampled.

    Implemented over flat numpy arrays with precomputed per-day index slices.
    The obvious pandas version -- concatenating a list of per-day frames once
    per draw -- is correct and about fifty times slower, which at 1,400 days
    and 600 draws is the difference between twenty seconds and half an hour.
    Returns (delta, lo, hi) at 95%.
    """
    m = oos_a.merge(oos_b[["dt", "p"]], on="dt", suffixes=("_a", "_b"))
    if m.empty:
        return float("nan"), float("nan"), float("nan")
    m = m.sort_values("day", kind="mergesort").reset_index(drop=True)
    y = m["y"].to_numpy(dtype=float)
    pa = m["p_a"].to_numpy(dtype=float)
    pb = m["p_b"].to_numpy(dtype=float)
    base = auc(y, pb) - auc(y, pa)

    # Contiguous index blocks, one per day.
    codes, _ = pd.factorize(m["day"], sort=False)
    bounds = np.flatnonzero(np.diff(codes, prepend=-1, append=-1))
    blocks = [np.arange(bounds[i], bounds[i + 1]) for i in range(len(bounds) - 1)]
    nd = len(blocks)
    if nd < 5:
        return float(base), float("nan"), float("nan")

    rng = np.random.default_rng(seed)
    out = np.empty(n_boot)
    for b in range(n_boot):
        pick = rng.integers(0, nd, size=nd)
        idx = np.concatenate([blocks[i] for i in pick])
        yy = y[idx]
        if yy.sum() == 0 or yy.sum() == len(yy):
            out[b] = np.nan
            continue
        out[b] = _fast_auc(yy, pb[idx]) - _fast_auc(yy, pa[idx])
    out = out[np.isfinite(out)]
    if len(out) < 50:
        return float(base), float("nan"), float("nan")
    return float(base), float(np.quantile(out, 0.025)), float(np.quantile(out, 0.975))


def run_ladder(p: pd.DataFrame, horizon_min: int = 60, threshold: float = 0.005,
               kind: str = "abs", train_days: int = 60, test_days: int = 15,
               l2: float = 1.0, n_boot: int = 1000,
               ladder: list[tuple[str, tuple[str, ...]]] | None = None,
               common_sample: bool = True) -> LadderResult:
    """Fit the nested ladder and test each rung against the one below it.

    `common_sample` restricts every rung to the rows where ALL features in the
    ladder are present. Without it the rungs are scored on different samples:
    bookDepth begins 2023-01-01 while open interest begins 2020-09-01, so the
    depth rung would silently be evaluated on a two-years-shorter and more
    recent history and its AUC would not be comparable to the rung below it.
    Comparing nested models on different samples is the most common way a
    feature-ladder table gets read as evidence when it is an artifact of
    coverage. The cost is sample size, and it is stated rather than hidden.
    """
    ladder = ladder or LADDER
    notes: list[str] = []
    if common_sample:
        allcols = feature_columns(*[s for _, sets in ladder for s in sets])
        n_before = len(p)
        p = p.dropna(subset=allcols).reset_index(drop=True)
        if len(p) < n_before:
            notes.append(f"common sample: {len(p):,} of {n_before:,} bars have every "
                         f"ladder feature present ({p['day'].nunique()} days); "
                         f"all rungs scored on these rows so the AUC steps compare")
    y = label_cascade(p, horizon_min, threshold, kind)
    base = float(y.dropna().mean())
    event_days = int(p.loc[y.fillna(False).astype(bool), "day"].nunique())
    if event_days < 30:
        notes.append(f"only {event_days} days contain an event: day-clustered "
                     f"inference has ~{event_days} effective observations, "
                     f"not {int(y.sum())}")

    rows, wfs = [], {}
    for name, sets in ladder:
        cols = feature_columns(*sets)
        try:
            wf = purged_walkforward(p, y, cols, train_days, test_days, l2)
        except ValueError as e:
            rows.append({"model": name, "k": len(cols), "note": str(e)})
            continue
        sc = wf.scores
        wfs[name] = wf
        rows.append({"model": name, "k": len(cols), "n_oos": int(sc["n"]),
                     "oos_pos": int(sc["n_pos"]), "base": sc["base_rate"],
                     "auc": sc["auc"], "avg_prec": sc["avg_precision"],
                     "brier": sc["brier"], "lift10": sc["lift_top10"],
                     "lift1": sc["lift_top1"], "purged": wf.n_purged})

    deltas = []
    names = [n for n, _ in ladder if n in wfs]
    for a, b in zip(names, names[1:]):
        d, lo, hi = _day_bootstrap_auc_delta(wfs[a].oos, wfs[b].oos, n_boot=n_boot)
        deltas.append({"from": a, "to": b, "d_auc": d, "lo95": lo, "hi95": hi,
                       "significant": bool(np.isfinite(lo) and (lo > 0 or hi < 0))})

    full = None
    if names:
        cols = feature_columns(*dict(ladder)[names[-1]])
        d = p[["day"] + cols].copy()
        d["y"] = y.astype("float64")
        d = d.dropna()
        if d["y"].sum() >= 20:
            full = fit_logit(d[cols].to_numpy(), d["y"].to_numpy(), names=cols,
                             l2=l2, clusters=d["day"].to_numpy())

    return LadderResult(label=str(y.name), rows=pd.DataFrame(rows),
                        deltas=pd.DataFrame(deltas), full_fit=full,
                        base_rate=base, n_event_days=event_days, notes=notes)


def print_ladder(r: LadderResult) -> None:
    from rich.console import Console
    from rich.table import Table
    c = Console(width=150)
    c.print(f"\n[bold]cascade label[/bold] {r.label}   base rate "
            f"{r.base_rate*100:.3f}%   event days {r.n_event_days}")
    for n in r.notes:
        c.print(f"[yellow]note[/yellow] {n}")

    t = Table(title="nested ladder, purged walk-forward (out of sample)")
    for col in ["model", "k", "n_oos", "oos_pos", "auc", "avg_prec", "brier",
                "lift10", "lift1", "purged"]:
        t.add_column(col, justify="right" if col != "model" else "left")
    for _, row in r.rows.iterrows():
        if "note" in row and isinstance(row.get("note"), str):
            t.add_row(row["model"], str(row.get("k", "")), "-", "-", "-", "-",
                      "-", "-", "-", row["note"])
            continue
        t.add_row(row["model"], f"{row['k']:.0f}", f"{row['n_oos']:,}",
                  f"{row['oos_pos']:,}", f"{row['auc']:.4f}",
                  f"{row['avg_prec']:.4f}", f"{row['brier']:.5f}",
                  f"{row['lift10']:.2f}", f"{row['lift1']:.2f}",
                  f"{row['purged']:,}")
    c.print(t)

    if not r.deltas.empty:
        t2 = Table(title="incremental AUC, 95% CI bootstrapped over DAYS")
        for col in ["step", "d_auc", "lo95", "hi95", "verdict"]:
            t2.add_column(col, justify="right" if col != "step" else "left")
        for _, row in r.deltas.iterrows():
            v = "[green]adds[/green]" if row["significant"] and row["d_auc"] > 0 else (
                "[red]hurts[/red]" if row["significant"] else "[dim]no[/dim]")
            t2.add_row(f"{row['from']} -> {row['to']}", f"{row['d_auc']:+.4f}",
                       f"{row['lo95']:+.4f}", f"{row['hi95']:+.4f}", v)
        c.print(t2)

    if r.full_fit is not None:
        f = r.full_fit
        t3 = Table(title=f"full-sample coefficients, day-clustered SE "
                         f"({f.n_clusters} days, {f.n_pos:,} events)")
        for col in ["term", "coef", "se", "z"]:
            t3.add_column(col, justify="right" if col != "term" else "left")
        for nm, b, s, z in sorted(f.table(), key=lambda r_: -abs(r_[3])):
            style = "bold" if abs(z) > 2.58 else ("" if abs(z) > 1.96 else "dim")
            t3.add_row(f"[{style}]{nm}[/{style}]" if style else nm,
                       f"{b:+.4f}", f"{s:.4f}", f"{z:+.2f}")
        c.print(t3)


# ---------------------------------------------------------------------------
# Replication: the one population-level precursor the literature reports
# ---------------------------------------------------------------------------
@dataclass
class PlaceboResult:
    """A pre-cascade indicator trend tested against matched ordinary windows."""
    indicator: str
    n_events: int
    n_placebo: int
    event_median_tau: float
    placebo_median_tau: float
    placebo_p05: float
    placebo_p95: float
    share_below_p05: float
    sign_p: float
    mannwhitney_p: float
    event_taus: np.ndarray = field(default_factory=lambda: np.zeros(0))

    @property
    def verdict(self) -> str:
        if not np.isfinite(self.sign_p):
            return "inconclusive: too few events"
        direction = "compresses" if self.event_median_tau < self.placebo_median_tau else "expands"
        sig = "significant" if min(self.sign_p, self.mannwhitney_p) < 0.05 else "NOT significant"
        return (f"{self.indicator} {direction} before cascades relative to ordinary "
                f"windows; {sig} (sign p={self.sign_p:.4f}, MW p={self.mannwhitney_p:.2e})")


def cascade_onsets(p: pd.DataFrame, threshold: float = 0.005,
                   bar_min: float = 5.0, min_gap_hours: float = 48.0) -> np.ndarray:
    """Row indices of cascade onsets, one per event, de-clustered.

    Onset follows the convention in arXiv:2607.27070 and arXiv:2608.03616: the
    bar terminating the most negative 60-minute log return within an event. One
    onset per `min_gap_hours` window, so a single multi-hour cascade with twelve
    qualifying bars contributes ONE event and not twelve. Without the gap the
    "number of events" is really the number of bars inside a handful of days,
    and every test built on it is overpowered by an order of magnitude.
    """
    per_hour = max(1, int(round(60.0 / bar_min)))
    big = (p["max_abs_min_ret"] > threshold).to_numpy()
    if not big.any():
        return np.zeros(0, dtype=int)
    ret60 = np.log(p["perp"] / p["perp"].shift(per_hour)).to_numpy()
    cand = np.flatnonzero(big)
    gap = int(round(min_gap_hours * 60.0 / bar_min))

    onsets: list[int] = []
    i = 0
    while i < len(cand):
        # Take the whole contiguous-ish burst, then pick its most negative bar.
        j = i
        while j + 1 < len(cand) and cand[j + 1] - cand[j] <= per_hour:
            j += 1
        burst = cand[i:j + 1]
        seg = ret60[burst]
        pick = burst[int(np.nanargmin(seg))] if np.isfinite(seg).any() else burst[0]
        if not onsets or pick - onsets[-1] >= gap:
            onsets.append(int(pick))
        i = j + 1
    return np.asarray(onsets, dtype=int)


def _tau(y: np.ndarray) -> float:
    from scipy.stats import kendalltau
    ok = np.isfinite(y)
    if ok.sum() < 20:
        return np.nan
    t, _ = kendalltau(np.arange(ok.sum()), y[ok])
    return float(t)


def placebo_test(p: pd.DataFrame, indicator: str = "taker_var_2h",
                 threshold: float = 0.005, pre_hours: float = 24.0,
                 bar_min: float = 5.0, n_placebo: int = 600,
                 exclude_hours: float = 48.0, seed: int = 17) -> PlaceboResult:
    """Does `indicator` trend differently before a cascade than before nothing?

    This is the design from arXiv:2607.27070 section 4.6, which reports taker-ratio
    variance COMPRESSION as its one population-level precursor (sign test p~0.014,
    Fisher-combined p~5e-6) across six events. Six events is a thin base for a
    distributional claim, so the point of running it here is sample size: the
    panel in this repo spans 2020-09 onward and yields an order of magnitude more
    de-clustered events.

    Placebo onsets are drawn from bars at least `exclude_hours` from any real
    event, so the null is "an ordinary window", not "a window that happens to
    precede a smaller cascade". A Mann-Whitney test sits alongside the sign test
    because the sign test only asks which side of the placebo MEDIAN each event
    falls on and throws away the magnitudes.
    """
    from scipy.stats import mannwhitneyu
    if indicator not in p.columns:
        raise KeyError(f"{indicator!r} not in panel")
    pre = max(10, int(round(pre_hours * 60.0 / bar_min)))
    excl = int(round(exclude_hours * 60.0 / bar_min))
    x = p[indicator].to_numpy(dtype=float)

    onsets = cascade_onsets(p, threshold, bar_min, min_gap_hours=exclude_hours)
    onsets = onsets[onsets > pre]
    ev = np.array([_tau(x[o - pre:o]) for o in onsets])
    ev = ev[np.isfinite(ev)]

    banned = np.zeros(len(p), dtype=bool)
    for o in onsets:
        banned[max(0, o - excl):min(len(p), o + excl)] = True
    pool = np.flatnonzero(~banned)
    pool = pool[pool > pre]
    rng = np.random.default_rng(seed)
    if len(pool) == 0 or len(ev) == 0:
        return PlaceboResult(indicator, len(ev), 0, float("nan"), float("nan"),
                             float("nan"), float("nan"), float("nan"),
                             float("nan"), float("nan"), ev)
    picks = rng.choice(pool, size=min(n_placebo, len(pool)), replace=False)
    pl = np.array([_tau(x[o - pre:o]) for o in picks])
    pl = pl[np.isfinite(pl)]

    med_pl = float(np.median(pl))
    p05, p95 = float(np.quantile(pl, 0.05)), float(np.quantile(pl, 0.95))
    below = int((ev < med_pl).sum())
    # Exact two-sided binomial sign test against the placebo median.
    from scipy.stats import binomtest
    sign_p = float(binomtest(below, len(ev), 0.5).pvalue) if len(ev) else float("nan")
    mw_p = (float(mannwhitneyu(ev, pl, alternative="two-sided").pvalue)
            if len(ev) >= 3 else float("nan"))

    return PlaceboResult(indicator=indicator, n_events=len(ev), n_placebo=len(pl),
                         event_median_tau=float(np.median(ev)),
                         placebo_median_tau=med_pl, placebo_p05=p05, placebo_p95=p95,
                         share_below_p05=float((ev < p05).mean()),
                         sign_p=sign_p, mannwhitney_p=mw_p, event_taus=ev)
