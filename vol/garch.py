"""GARCH-family baselines, hand-rolled on scipy.

These exist to be beaten. If HAR on 5-minute realized measures cannot beat a
GARCH(1,1) fitted to hourly closes, the high-frequency machinery is not earning
its complexity and you should ship the simpler thing.

No `arch` dependency on purpose — it is one more pin to manage and the two
models here are 40 lines of likelihood each.

  ewma    RiskMetrics. One parameter, not even fitted. The true floor.
  garch   GARCH(1,1), normal innovations, MLE.
  gjr     GJR-GARCH(1,1,1). Adds a leverage term so negative shocks raise vol
          more than positive ones. In equities this is the single biggest
          improvement over plain GARCH; in crypto it is weaker and sometimes
          inverts, which is itself worth knowing about your sample.

All three work on a return series at one frequency, so unlike HAR they throw
away intraday information. That is the comparison.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize

from vol.realized import MINUTES_PER_YEAR


@dataclass
class GarchFit:
    model: str
    params: dict[str, float]
    loglik: float
    sigma2: np.ndarray        # in-sample conditional variance path
    bar_minutes: float

    @property
    def persistence(self) -> float:
        p = self.params
        return p.get("alpha", 0.0) + p.get("beta", 0.0) + 0.5 * p.get("gamma", 0.0)

    @property
    def half_life_bars(self) -> float:
        rho = self.persistence
        return float("inf") if rho >= 1.0 or rho <= 0 else float(np.log(0.5) / np.log(rho))

    def forecast_var(self, horizon: int = 1) -> float:
        """Mean variance per bar over the next `horizon` bars.

        Averaged, not terminal, to match HAR's direct target so the two are
        actually comparable. Mean-reverts toward the unconditional variance at
        the model's own persistence.
        """
        p = self.params
        omega, rho = p["omega"], self.persistence
        s2 = float(self.sigma2[-1])
        uncond = omega / max(1e-12, 1.0 - rho)
        tot = 0.0
        for _ in range(max(1, horizon)):
            s2 = omega + rho * s2
            tot += s2
        _ = uncond
        return tot / max(1, horizon)

    def forecast_ann_vol(self, horizon: int = 1) -> float:
        return float(np.sqrt(max(self.forecast_var(horizon), 0.0)
                             * (MINUTES_PER_YEAR / self.bar_minutes)))


def _garch_recursion(r: np.ndarray, omega: float, alpha: float, beta: float,
                     gamma: float = 0.0) -> np.ndarray:
    n = r.shape[0]
    s2 = np.empty(n)
    s2[0] = max(np.var(r), 1e-14)
    for t in range(1, n):
        e = r[t - 1]
        lev = gamma * (e < 0.0) * e * e
        s2[t] = omega + alpha * e * e + lev + beta * s2[t - 1]
        if not np.isfinite(s2[t]) or s2[t] <= 0:
            s2[t] = 1e-14
    return s2


def _nll(theta: np.ndarray, r: np.ndarray, leverage: bool) -> float:
    if leverage:
        omega, alpha, beta, gamma = theta
    else:
        omega, alpha, beta = theta
        gamma = 0.0
    if omega <= 0 or alpha < 0 or beta < 0 or (alpha + beta + 0.5 * gamma) >= 0.9999:
        return 1e12
    s2 = _garch_recursion(r, omega, alpha, beta, gamma)
    ll = -0.5 * np.sum(np.log(2.0 * np.pi) + np.log(s2) + r * r / s2)
    return 1e12 if not np.isfinite(ll) else -ll


def fit_garch(returns: np.ndarray, bar_minutes: float = 60.0,
              leverage: bool = False) -> GarchFit:
    """MLE on VARIANCE-NORMALIZED returns, then rescale.

    This normalization is not cosmetic. Fitted directly, omega lives at ~1e-6
    while beta lives at ~0.9, and SLSQP's finite-difference gradient cannot see
    omega at all — it returns the starting values unchanged and reports success.
    Dividing returns by their standard deviation puts all three parameters on the
    same order, and omega is mapped back by the variance scale afterwards. The
    likelihood is equivariant under this rescaling, so nothing is lost.
    """
    r = np.asarray(returns, float)
    r = r[np.isfinite(r)]
    r = r - r.mean()
    if r.size < 100:
        raise ValueError(f"need >=100 returns, got {r.size}")

    scale2 = float(np.var(r))
    if scale2 <= 0:
        raise ValueError("returns have zero variance")
    z = r / np.sqrt(scale2)          # unit variance by construction

    if leverage:
        x0 = np.array([0.05, 0.03, 0.90, 0.04])
        bounds = [(1e-8, 1.0), (0.0, 0.5), (0.0, 0.999), (-0.3, 0.5)]
        cons = [{"type": "ineq",
                 "fun": lambda t: 0.9999 - (t[1] + t[2] + 0.5 * t[3])}]
    else:
        x0 = np.array([0.05, 0.05, 0.90])
        bounds = [(1e-8, 1.0), (0.0, 0.5), (0.0, 0.999)]
        cons = [{"type": "ineq", "fun": lambda t: 0.9999 - (t[1] + t[2])}]

    best = None
    # Multi-start: the GARCH likelihood has a flat ridge along alpha+beta, so a
    # single start can stall on it. Three starts spanning low/medium/high
    # persistence is enough in practice.
    for a0, b0 in ((0.05, 0.90), (0.15, 0.75), (0.02, 0.96)):
        xs = x0.copy()
        xs[1], xs[2] = a0, b0
        xs[0] = 1.0 - a0 - b0
        res = minimize(_nll, xs, args=(z, leverage), method="SLSQP",
                       bounds=bounds, constraints=cons,
                       options={"maxiter": 1000, "ftol": 1e-12})
        if np.isfinite(res.fun) and (best is None or res.fun < best.fun):
            best = res
    if best is None:
        raise ValueError("GARCH optimization failed from every start")

    th = best.x
    keys = ["omega", "alpha", "beta"] + (["gamma"] if leverage else [])
    p_z = {k: float(v) for k, v in zip(keys, th)}
    s2_z = _garch_recursion(z, p_z["omega"], p_z["alpha"], p_z["beta"],
                            p_z.get("gamma", 0.0))

    # Map back to the original return scale: omega and sigma2 are in variance
    # units, alpha/beta/gamma are dimensionless.
    params = dict(p_z)
    params["omega"] = p_z["omega"] * scale2

    # Jacobian correction. The likelihood was maximized on z = r/sqrt(scale2),
    # so the reported loglik must be put back on the raw return scale or it is
    # not comparable with a model fitted directly to r (e.g. EWMA below):
    #   log f_r(r) = log f_z(z) - log(sqrt(scale2))
    loglik_raw = -float(best.fun) - 0.5 * z.size * float(np.log(scale2))
    return GarchFit("gjr" if leverage else "garch", params, loglik_raw,
                    s2_z * scale2, bar_minutes)


def fit_ewma(returns: np.ndarray, lam: float = 0.94,
             bar_minutes: float = 60.0) -> GarchFit:
    """RiskMetrics EWMA. Not fitted — lam=0.94 is the published daily constant.

    Formally a GARCH(1,1) with omega=0 and alpha+beta=1, i.e. an integrated
    process with infinite memory. It never mean-reverts, which is why it lags
    badly coming out of a vol spike.
    """
    r = np.asarray(returns, float)
    r = r[np.isfinite(r)]
    s2 = _garch_recursion(r, 1e-14, 1.0 - lam, lam, 0.0)
    ll = -0.5 * float(np.sum(np.log(2 * np.pi) + np.log(s2) + r * r / s2))
    return GarchFit("ewma", {"omega": 0.0, "alpha": 1.0 - lam, "beta": lam},
                    ll, s2, bar_minutes)


def rolling_forecast_garch(returns: np.ndarray, index, horizon: int = 1,
                           model: str = "garch", min_train: int = 500,
                           refit_every: int = 24, bar_minutes: float = 60.0):
    """Walk-forward GARCH forecasts aligned to the same index HAR uses."""
    import pandas as pd
    r = np.asarray(returns, float)
    n = r.size
    rows, fit = [], None
    for t in range(min_train, n - horizon):
        if fit is None or (t - min_train) % refit_every == 0:
            try:
                if model == "ewma":
                    fit = fit_ewma(r[:t], bar_minutes=bar_minutes)
                else:
                    fit = fit_garch(r[:t], bar_minutes=bar_minutes,
                                    leverage=(model == "gjr"))
            except (ValueError, np.linalg.LinAlgError):
                continue
        else:
            # Roll the recursion forward one bar without a full refit.
            p = fit.params
            e = r[t - 1]
            s2_new = (p["omega"] + p["alpha"] * e * e
                      + p.get("gamma", 0.0) * (e < 0) * e * e
                      + p["beta"] * fit.sigma2[-1])
            fit.sigma2 = np.append(fit.sigma2, max(s2_new, 1e-14))
        rv_hat = fit.forecast_var(horizon)
        rv_act = float(np.mean(r[t:t + horizon] ** 2))
        rows.append((index[t], rv_hat, rv_act))

    scale = MINUTES_PER_YEAR / bar_minutes
    out = pd.DataFrame(rows, columns=["ts", "rv_hat", "rv_actual"]).set_index("ts")
    out["ann_vol_hat"] = np.sqrt(out["rv_hat"].clip(lower=0) * scale)
    out["ann_vol_actual"] = np.sqrt(out["rv_actual"].clip(lower=0) * scale)
    out["model"] = model
    return out
