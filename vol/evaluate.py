"""Forecast evaluation: loss functions, encompassing tests, model ranking.

Why not plain MSE on variance: realized variance is itself a noisy proxy for the
true latent variance, and MSE on variance is dominated by the few largest bars,
so it ranks models mostly by how they behave in crises. QLIKE is the standard
robust alternative — it is a proper loss under a noisy proxy and weights
proportional errors evenly across the vol range. We report both, and when they
disagree we say so rather than picking the flattering one.

  qlike   rv/rv_hat - log(rv/rv_hat) - 1. Minimized at rv_hat = rv. Scale-free.
  mse_var MSE in variance units. Crisis-dominated.
  mse_log MSE in log-variance units. Roughly what the HAR actually optimizes.
  mz      Mincer-Zarnowitz regression rv = a + b*rv_hat. An unbiased, efficient
          forecast has a=0, b=1. b<1 means the forecast over-reacts.
  dm      Diebold-Mariano test on the QLIKE loss differential, HAC-corrected.
          Positive stat with p<0.05 means model A is genuinely worse than B,
          not just unlucky.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

EPS = 1e-14


def _clean(actual, pred) -> tuple[np.ndarray, np.ndarray]:
    a = np.asarray(actual, float)
    p = np.asarray(pred, float)
    ok = np.isfinite(a) & np.isfinite(p) & (a > 0) & (p > 0)
    return a[ok], p[ok]


def qlike(actual, pred) -> float:
    a, p = _clean(actual, pred)
    if a.size == 0:
        return float("nan")
    ratio = a / np.maximum(p, EPS)
    return float(np.mean(ratio - np.log(np.maximum(ratio, EPS)) - 1.0))


def mse_var(actual, pred) -> float:
    a, p = _clean(actual, pred)
    return float("nan") if a.size == 0 else float(np.mean((a - p) ** 2))


def mse_log(actual, pred) -> float:
    a, p = _clean(actual, pred)
    return float("nan") if a.size == 0 else float(np.mean((np.log(a) - np.log(p)) ** 2))


def mincer_zarnowitz(actual, pred) -> dict[str, float]:
    """Regress actual on forecast in LOG space (where residuals behave)."""
    a, p = _clean(actual, pred)
    if a.size < 10:
        return {"a": np.nan, "b": np.nan, "r2": np.nan, "t_b_eq_1": np.nan}
    y, x = np.log(a), np.log(p)
    A = np.column_stack([np.ones(x.size), x])
    beta, *_ = np.linalg.lstsq(A, y, rcond=None)
    resid = y - A @ beta
    dof = max(1, y.size - 2)
    s2 = float(resid @ resid / dof)
    cov = s2 * np.linalg.pinv(A.T @ A)
    se_b = float(np.sqrt(max(cov[1, 1], 0.0)))
    ss_tot = float(((y - y.mean()) ** 2).sum())
    return {
        "a": float(beta[0]), "b": float(beta[1]),
        "r2": 0.0 if ss_tot <= 0 else 1.0 - float(resid @ resid) / ss_tot,
        "t_b_eq_1": 0.0 if se_b <= 0 else float((beta[1] - 1.0) / se_b),
    }


def diebold_mariano(actual, pred_a, pred_b, lags: int | None = None) -> dict[str, float]:
    """DM test on QLIKE loss differential. Positive stat => A has higher loss."""
    a = np.asarray(actual, float)
    pa = np.asarray(pred_a, float)
    pb = np.asarray(pred_b, float)
    ok = (np.isfinite(a) & np.isfinite(pa) & np.isfinite(pb)
          & (a > 0) & (pa > 0) & (pb > 0))
    a, pa, pb = a[ok], pa[ok], pb[ok]
    if a.size < 20:
        return {"stat": np.nan, "p_value": np.nan, "n": int(a.size)}

    def _l(p):
        r = a / np.maximum(p, EPS)
        return r - np.log(np.maximum(r, EPS)) - 1.0

    d = _l(pa) - _l(pb)
    n = d.size
    dbar = float(d.mean())
    if lags is None:
        lags = int(np.floor(4.0 * (n / 100.0) ** (2.0 / 9.0)))
    dc = d - dbar
    gamma0 = float(dc @ dc / n)
    var = gamma0
    for j in range(1, max(1, lags) + 1):
        if j >= n:
            break
        w = 1.0 - j / (lags + 1.0)
        var += 2.0 * w * float(dc[j:] @ dc[:-j] / n)
    var = max(var, EPS)
    stat = dbar / np.sqrt(var / n)
    return {"stat": float(stat),
            "p_value": float(2.0 * (1.0 - stats.norm.cdf(abs(stat)))),
            "n": int(n)}


def score_table(forecasts: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Rank walk-forward forecast frames. Each must have rv_hat and rv_actual.

    Sorted by QLIKE because that is the loss we trust; the MSE columns are shown
    so a disagreement between the two is visible rather than hidden.
    """
    rows = []
    for name, df in forecasts.items():
        if df is None or df.empty:
            continue
        a, p = df["rv_actual"], df["rv_hat"]
        mz = mincer_zarnowitz(a, p)
        rows.append({
            "model": name, "n": int(len(df)),
            "qlike": qlike(a, p), "mse_var": mse_var(a, p), "mse_log": mse_log(a, p),
            "mz_b": mz["b"], "mz_r2": mz["r2"], "mz_t_b_eq_1": mz["t_b_eq_1"],
            "mean_ann_vol_hat": float(df["ann_vol_hat"].mean()),
            "mean_ann_vol_actual": float(df["ann_vol_actual"].mean()),
        })
    if not rows:
        return pd.DataFrame()
    out = pd.DataFrame(rows).sort_values("qlike").reset_index(drop=True)

    # QLIKE is only comparable across models scored on the SAME bars. GARCH
    # variants need a longer burn-in than HAR, so they are routinely evaluated
    # on a shorter, later sub-sample and can top the table purely by having
    # missed a volatile stretch. Flag it rather than let the ranking be read as
    # a like-for-like result; `pairwise_dm` restricts to the overlap and is the
    # comparison that actually settles it.
    if out["n"].nunique() > 1:
        out["same_sample"] = out["n"] == out["n"].max()
        out.attrs["warning"] = (
            f"unequal samples (n from {out['n'].min()} to {out['n'].max()}): "
            "QLIKE not comparable across rows; use pairwise_dm")
    return out


def pairwise_dm(forecasts: dict[str, pd.DataFrame], benchmark: str) -> pd.DataFrame:
    """DM every model against one benchmark, on the overlapping index only."""
    if benchmark not in forecasts:
        return pd.DataFrame()
    bench = forecasts[benchmark]
    rows = []
    for name, df in forecasts.items():
        if name == benchmark or df is None or df.empty:
            continue
        j = df.join(bench[["rv_hat"]], how="inner", rsuffix="_bench")
        if j.empty:
            continue
        r = diebold_mariano(j["rv_actual"], j["rv_hat"], j["rv_hat_bench"])
        rows.append({"model": name, "vs": benchmark, "dm_stat": r["stat"],
                     "p_value": r["p_value"], "n": r["n"],
                     "verdict": ("worse than benchmark" if r["stat"] > 0 and r["p_value"] < 0.05
                                 else "better than benchmark" if r["stat"] < 0 and r["p_value"] < 0.05
                                 else "indistinguishable")})
    return pd.DataFrame(rows)
