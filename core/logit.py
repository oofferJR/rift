"""Logistic regression by Newton-IRLS, with cluster-robust standard errors.

Hand-rolled for the same reason the GARCH fitter is: no sklearn or statsmodels
in this environment, and more importantly the standard errors here have to be
CLUSTERED. The cascade labels overlap -- a 30-minute-ahead label at 5-minute
sampling shares its window with the next five observations -- so the plain
Fisher-information errors are wrong by a factor of roughly sqrt(6) and every
coefficient would look six times more significant than it is. Clustering by day
is the fix, and it has to be in the fitter, not bolted on afterwards.

Newton-IRLS is the right solver here and not an approximation: the logistic
log-likelihood with an L2 penalty is strictly concave, so there is one optimum
and Newton reaches it in under ten iterations from any start. Where the GARCH
fitter needed multi-starts because its surface is badly scaled, this one needs
none, and claiming otherwise would be cargo-culting.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class LogitFit:
    names: list[str]
    beta: np.ndarray                 # including intercept at index 0
    se: np.ndarray                   # cluster-robust unless n_clusters == 0
    loglik: float
    n: int
    n_pos: int
    n_clusters: int
    iters: int
    converged: bool
    l2: float
    mean_x: np.ndarray = field(default_factory=lambda: np.zeros(0))
    std_x: np.ndarray = field(default_factory=lambda: np.zeros(0))

    @property
    def z(self) -> np.ndarray:
        with np.errstate(divide="ignore", invalid="ignore"):
            return self.beta / self.se

    def table(self) -> list[tuple[str, float, float, float]]:
        """(name, coefficient, robust se, z) rows, intercept first."""
        return [(n, float(b), float(s), float(zz))
                for n, b, s, zz in zip(self.names, self.beta, self.se, self.z)]

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Probabilities for raw (unstandardized) X, columns in `names[1:]` order."""
        Xs = (np.asarray(X, dtype=float) - self.mean_x) / self.std_x
        eta = self.beta[0] + Xs @ self.beta[1:]
        return _sigmoid(eta)


def _sigmoid(z: np.ndarray) -> np.ndarray:
    # Branch to keep exp() away from overflow at either tail.
    out = np.empty_like(z, dtype=float)
    pos = z >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-z[pos]))
    ez = np.exp(z[~pos])
    out[~pos] = ez / (1.0 + ez)
    return out


def fit_logit(X: np.ndarray, y: np.ndarray, names: list[str] | None = None,
              l2: float = 1.0, clusters: np.ndarray | None = None,
              max_iter: int = 50, tol: float = 1e-9) -> LogitFit:
    """Penalized logistic regression. `l2` penalizes slopes only, never the intercept.

    Features are standardized internally, so `l2` means the same thing for every
    column and the coefficients are directly comparable as effect sizes. The
    intercept is left unpenalized because shrinking it would bias the predicted
    base rate, which for a rare event is the one quantity that must stay honest.
    """
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float).ravel()
    if X.ndim == 1:
        X = X[:, None]
    if len(X) != len(y):
        raise ValueError(f"X has {len(X)} rows, y has {len(y)}")
    names = list(names) if names else [f"x{i}" for i in range(X.shape[1])]
    if len(names) != X.shape[1]:
        raise ValueError(f"{len(names)} names for {X.shape[1]} columns")

    mu = X.mean(axis=0)
    sd = X.std(axis=0)
    sd = np.where(sd < 1e-12, 1.0, sd)        # a constant column contributes nothing
    Xs = (X - mu) / sd
    n, k = Xs.shape
    Z = np.hstack([np.ones((n, 1)), Xs])

    # Penalty on slopes only.
    pen = np.full(k + 1, 2.0 * l2)
    pen[0] = 0.0
    P = np.diag(pen)

    beta = np.zeros(k + 1)
    beta[0] = np.log(max(y.mean(), 1e-6) / max(1.0 - y.mean(), 1e-6))
    ll_prev, iters, converged = -np.inf, 0, False
    for iters in range(1, max_iter + 1):
        eta = Z @ beta
        p = _sigmoid(eta)
        w = np.clip(p * (1.0 - p), 1e-10, None)
        grad = Z.T @ (y - p) - pen * beta
        H = Z.T @ (Z * w[:, None]) + P
        try:
            step = np.linalg.solve(H, grad)
        except np.linalg.LinAlgError:
            step = np.linalg.lstsq(H, grad, rcond=None)[0]
        # Backtrack on the penalized log-likelihood: Newton on a concave surface
        # rarely needs it, but a separable feature can throw a huge first step.
        t, ll = 1.0, -np.inf
        for _ in range(30):
            cand = beta + t * step
            pc = _sigmoid(Z @ cand)
            ll = float(np.sum(y * np.log(np.clip(pc, 1e-300, 1))
                              + (1 - y) * np.log(np.clip(1 - pc, 1e-300, 1)))
                       - 0.5 * np.sum(pen * cand ** 2))
            if ll >= ll_prev - 1e-12:
                break
            t *= 0.5
        beta = beta + t * step
        if abs(ll - ll_prev) < tol * (abs(ll_prev) + 1.0):
            ll_prev = ll
            converged = True
            break
        ll_prev = ll

    p = _sigmoid(Z @ beta)
    w = np.clip(p * (1.0 - p), 1e-10, None)
    A = Z.T @ (Z * w[:, None]) + P
    try:
        Ainv = np.linalg.inv(A)
    except np.linalg.LinAlgError:
        Ainv = np.linalg.pinv(A)

    u = Z * (y - p)[:, None]
    ncl = 0
    if clusters is not None:
        cl = np.asarray(clusters).ravel()
        if len(cl) != n:
            raise ValueError("clusters must align with rows of X")
        uniq = np.unique(cl)
        ncl = len(uniq)
        # Sandwich with scores summed WITHIN cluster: this is the whole point.
        # Summing within day lets positively correlated residuals inflate the
        # variance, which is exactly what overlapping labels should do.
        meat = np.zeros((k + 1, k + 1))
        for g in uniq:
            ug = u[cl == g].sum(axis=0)
            meat += np.outer(ug, ug)
        if ncl > 1:
            meat *= ncl / (ncl - 1.0)
        V = Ainv @ meat @ Ainv
    else:
        V = Ainv @ (u.T @ u) @ Ainv       # heteroskedasticity-robust only
    se = np.sqrt(np.clip(np.diag(V), 0.0, None))

    return LogitFit(names=["intercept"] + names, beta=beta, se=se,
                    loglik=float(np.sum(y * np.log(np.clip(p, 1e-300, 1))
                                        + (1 - y) * np.log(np.clip(1 - p, 1e-300, 1)))),
                    n=n, n_pos=int(y.sum()), n_clusters=ncl, iters=iters,
                    converged=converged, l2=l2, mean_x=mu, std_x=sd)


# ---------------------------------------------------------------------------
# Scoring. Every metric here is reported against the base rate, because for a
# rare event accuracy is meaningless and AUC alone hides calibration.
# ---------------------------------------------------------------------------
def auc(y: np.ndarray, s: np.ndarray) -> float:
    """Rank AUC (Mann-Whitney), ties at half credit."""
    y = np.asarray(y).ravel().astype(bool)
    s = np.asarray(s, dtype=float).ravel()
    npos, nneg = int(y.sum()), int((~y).sum())
    if npos == 0 or nneg == 0:
        return float("nan")
    order = np.argsort(s, kind="mergesort")
    ranks = np.empty(len(s), dtype=float)
    ranks[order] = np.arange(1, len(s) + 1, dtype=float)
    # Average ranks within tied score groups.
    ss = s[order]
    i = 0
    while i < len(ss):
        j = i
        while j + 1 < len(ss) and ss[j + 1] == ss[i]:
            j += 1
        if j > i:
            ranks[order[i:j + 1]] = ranks[order[i:j + 1]].mean()
        i = j + 1
    return float((ranks[y].sum() - npos * (npos + 1) / 2.0) / (npos * nneg))


def average_precision(y: np.ndarray, s: np.ndarray) -> float:
    """Area under precision-recall. The metric that actually moves for rare events."""
    y = np.asarray(y).ravel().astype(bool)
    s = np.asarray(s, dtype=float).ravel()
    if y.sum() == 0:
        return float("nan")
    order = np.argsort(-s, kind="mergesort")
    yy = y[order]
    tp = np.cumsum(yy)
    prec = tp / np.arange(1, len(yy) + 1)
    return float(np.sum(prec * yy) / yy.sum())


def brier(y: np.ndarray, s: np.ndarray) -> float:
    y = np.asarray(y, dtype=float).ravel()
    return float(np.mean((np.asarray(s, dtype=float).ravel() - y) ** 2))


def lift_at(y: np.ndarray, s: np.ndarray, q: float = 0.1) -> float:
    """Precision in the top `q` of scores, divided by the base rate.

    Lift 1.0 means the model is worthless no matter how good its AUC looks.
    """
    y = np.asarray(y).ravel().astype(float)
    s = np.asarray(s, dtype=float).ravel()
    base = y.mean()
    if base <= 0:
        return float("nan")
    k = max(1, int(round(q * len(s))))
    top = np.argsort(-s, kind="mergesort")[:k]
    return float(y[top].mean() / base)


def score_all(y: np.ndarray, s: np.ndarray) -> dict[str, float]:
    y = np.asarray(y).ravel()
    return {"n": float(len(y)), "n_pos": float(np.sum(y)),
            "base_rate": float(np.mean(y)), "auc": auc(y, s),
            "avg_precision": average_precision(y, s), "brier": brier(y, s),
            "lift_top10": lift_at(y, s, 0.10), "lift_top5": lift_at(y, s, 0.05),
            "lift_top1": lift_at(y, s, 0.01)}
