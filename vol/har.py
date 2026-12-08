"""HAR family volatility forecasters.

The HAR (Heterogeneous AutoRegressive) model of Corsi (2009) is a cascade: it
regresses future realized variance on realized variance measured over a short, a
medium, and a long window. The economic story is that different participants
rebalance at different frequencies, so vol has a multi-scale memory that a single
AR term cannot represent. Empirically it is very hard to beat, and the Bitcoin
literature keeps confirming that — HAR on 5-minute data is the recommended
default when you need accurate BTC vol forecasts.

Variants implemented, cheapest to richest:
  har_rv    the original three-window cascade.
  har_rv_j  adds the jump component. Jumps mean-revert faster than continuous
            vol, so separating them stops a single jump bar from inflating the
            whole forecast path. This is the default.
  har_rs    splits the short window into downside/upside semivariance. In crypto
            RS- carries most of the signal (the leverage effect), and the split
            costs one extra parameter.

Three implementation details that matter more than the variant choice:
  * We model LOG variance. RV is strongly right-skewed; in levels the regression
    is driven by a handful of crisis bars and the residuals are hopeless. Going
    back to levels applies the exp(sigma^2/2) retransformation correction, which
    people routinely forget and which biases forecasts low by 5-15%.
  * Horizons use the DIRECT approach: regress the average RV over the next h bars
    on today's features, one model per horizon. Iterating a 1-step model
    compounds its own error and understates long-horizon uncertainty.
  * Standard errors are Newey-West. HAR residuals are serially correlated by
    construction when h > 1, so OLS standard errors are simply wrong and will
    tell you a dead feature is significant.

Bar units are whatever you built the measures at. For the intraday gating this
repo needs, bar="1h" with lags (1, 8, 24) is the natural analogue of the classic
daily (1, 5, 22): one hour, one shift, one day. Crypto trades 24/7, so the daily
analogue is (1, 7, 30), not (1, 5, 22).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

MODELS = ("har_rv", "har_rv_j", "har_rs")
EPS = 1e-12


def _roll_mean(s: pd.Series, w: int) -> pd.Series:
    return s.rolling(w, min_periods=max(1, w // 2)).mean()


def har_features(measures: pd.DataFrame, lags: tuple[int, int, int] = (1, 7, 30),
                 model: str = "har_rv_j") -> pd.DataFrame:
    """Build the HAR design matrix. Strictly backward-looking: row t uses only
    information available at the close of bar t."""
    if model not in MODELS:
        raise ValueError(f"model must be one of {MODELS}, got {model!r}")
    d, w, m = lags
    rv = measures["rv"].astype(float).clip(lower=EPS)

    X = pd.DataFrame(index=measures.index)
    X["log_rv_d"] = np.log(_roll_mean(rv, d))
    X["log_rv_w"] = np.log(_roll_mean(rv, w))
    X["log_rv_m"] = np.log(_roll_mean(rv, m))

    if model == "har_rv_j":
        jump = measures["jump"].astype(float).clip(lower=0.0)
        # log1p of a scaled jump: jumps are zero on most bars, so log() is out
        # and we need a transform that is defined at exactly zero.
        X["log1p_jump"] = np.log1p(jump / rv.median())
    elif model == "har_rs":
        rs_neg = measures["rs_neg"].astype(float).clip(lower=EPS)
        rs_pos = measures["rs_pos"].astype(float).clip(lower=EPS)
        X = X.drop(columns=["log_rv_d"])
        X["log_rs_neg_d"] = np.log(_roll_mean(rs_neg, d))
        X["log_rs_pos_d"] = np.log(_roll_mean(rs_pos, d))

    return X.replace([np.inf, -np.inf], np.nan)


def har_target(measures: pd.DataFrame, horizon: int = 1) -> pd.Series:
    """Average RV over the next `horizon` bars, logged. Direct multi-step target.

    Shift is -horizon so row t holds the FUTURE average. Rows at the tail become
    NaN and are dropped at fit time — that is the correct behaviour, not a bug to
    paper over with a ffill.
    """
    rv = measures["rv"].astype(float).clip(lower=EPS)
    fwd = rv.rolling(horizon, min_periods=horizon).mean().shift(-horizon)
    return np.log(fwd.clip(lower=EPS)).rename(f"log_rv_fwd_{horizon}")


def _newey_west_se(X: np.ndarray, resid: np.ndarray, lags: int | None = None) -> np.ndarray:
    n, k = X.shape
    if lags is None:
        lags = int(np.floor(4.0 * (n / 100.0) ** (2.0 / 9.0)))  # Newey-West rule
    XtX_inv = np.linalg.pinv(X.T @ X)
    u = resid[:, None] * X
    S = u.T @ u
    for j in range(1, lags + 1):
        w = 1.0 - j / (lags + 1.0)          # Bartlett kernel
        G = u[j:].T @ u[:-j]
        S += w * (G + G.T)
    V = XtX_inv @ S @ XtX_inv
    return np.sqrt(np.maximum(np.diag(V), 0.0))


@dataclass
class HARFit:
    model: str
    horizon: int
    lags: tuple[int, int, int]
    names: list[str]
    beta: np.ndarray
    se: np.ndarray
    sigma2: float                 # residual variance, for the retransformation
    r2: float
    n: int
    bar_minutes: float = 60.0

    @property
    def tstats(self) -> np.ndarray:
        return np.where(self.se > 0, self.beta / np.where(self.se > 0, self.se, 1.0), 0.0)

    def summary(self) -> pd.DataFrame:
        return pd.DataFrame({"coef": self.beta, "se": self.se, "t": self.tstats},
                            index=self.names).round(4)

    def predict_log(self, X: pd.DataFrame) -> pd.Series:
        A = np.column_stack([np.ones(len(X)), X.to_numpy(dtype=float)])
        return pd.Series(A @ self.beta, index=X.index)

    def predict_rv(self, X: pd.DataFrame) -> pd.Series:
        """Back to variance levels, with the lognormal retransformation correction."""
        return np.exp(self.predict_log(X) + 0.5 * self.sigma2)

    def predict_ann_vol(self, X: pd.DataFrame) -> pd.Series:
        from vol.realized import MINUTES_PER_YEAR
        rv = self.predict_rv(X)
        return np.sqrt(rv.clip(lower=0.0) * (MINUTES_PER_YEAR / self.bar_minutes))


def fit_har(measures: pd.DataFrame, horizon: int = 1, model: str = "har_rv_j",
            lags: tuple[int, int, int] = (1, 7, 30),
            bar_minutes: float = 60.0) -> HARFit:
    X = har_features(measures, lags=lags, model=model)
    y = har_target(measures, horizon=horizon)
    df = pd.concat([y, X], axis=1).dropna()
    if len(df) < len(X.columns) + 5:
        raise ValueError(f"not enough clean bars to fit: {len(df)}")
    yv = df.iloc[:, 0].to_numpy(dtype=float)
    Xv = df.iloc[:, 1:].to_numpy(dtype=float)
    A = np.column_stack([np.ones(len(Xv)), Xv])
    beta, *_ = np.linalg.lstsq(A, yv, rcond=None)
    resid = yv - A @ beta
    dof = max(1, len(yv) - A.shape[1])
    sigma2 = float(resid @ resid / dof)
    ss_tot = float(((yv - yv.mean()) ** 2).sum())
    r2 = 0.0 if ss_tot <= 0 else 1.0 - float(resid @ resid) / ss_tot
    return HARFit(
        model=model, horizon=horizon, lags=lags,
        names=["const"] + list(df.columns[1:]),
        beta=beta, se=_newey_west_se(A, resid), sigma2=sigma2,
        r2=r2, n=len(yv), bar_minutes=bar_minutes,
    )


def rolling_forecast(measures: pd.DataFrame, horizon: int = 1,
                     model: str = "har_rv_j", lags: tuple[int, int, int] = (1, 7, 30),
                     min_train: int = 200, refit_every: int = 24,
                     bar_minutes: float = 60.0) -> pd.DataFrame:
    """Walk-forward out-of-sample forecasts. No lookahead, by construction.

    At each refit point we fit on bars [0, t) only, then forecast forward until
    the next refit. `refit_every` trades fidelity for speed: 24 means a daily
    refit on hourly bars, which is what you would actually run in production.

    Returns columns: rv_hat, ann_vol_hat, rv_actual, ann_vol_actual, model.
    """
    X_all = har_features(measures, lags=lags, model=model)
    y_all = har_target(measures, horizon=horizon)
    idx = measures.index
    n = len(idx)
    if n <= min_train + horizon:
        return pd.DataFrame(columns=["rv_hat", "ann_vol_hat", "rv_actual",
                                     "ann_vol_actual", "model"])

    preds: list[tuple] = []
    fit: HARFit | None = None
    for t in range(min_train, n - horizon):
        if fit is None or (t - min_train) % refit_every == 0:
            train = measures.iloc[:t]
            try:
                fit = fit_har(train, horizon=horizon, model=model, lags=lags,
                              bar_minutes=bar_minutes)
            except ValueError:
                continue
        xrow = X_all.iloc[[t]]
        if xrow.isna().any(axis=1).iloc[0]:
            continue
        rv_hat = float(fit.predict_rv(xrow).iloc[0])
        preds.append((idx[t], rv_hat, float(np.exp(y_all.iloc[t])) if np.isfinite(y_all.iloc[t]) else np.nan))

    if not preds:
        return pd.DataFrame(columns=["rv_hat", "ann_vol_hat", "rv_actual",
                                     "ann_vol_actual", "model"])

    from vol.realized import MINUTES_PER_YEAR
    scale = MINUTES_PER_YEAR / bar_minutes
    out = pd.DataFrame(preds, columns=["ts", "rv_hat", "rv_actual"]).set_index("ts")
    out["ann_vol_hat"] = np.sqrt(out["rv_hat"].clip(lower=0.0) * scale)
    out["ann_vol_actual"] = np.sqrt(out["rv_actual"].clip(lower=0.0) * scale)
    out["model"] = model
    return out[["rv_hat", "ann_vol_hat", "rv_actual", "ann_vol_actual", "model"]]
