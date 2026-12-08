"""What a drawdown barrier is worth, in closed form.

A funded prop account, a managed-money mandate with a hard drawdown limit, and
our own risk cap are the same instrument: a knock-out call. The premium is the
evaluation fee (or the franchise), the strike is the starting equity, and the
max-drawdown limit is the knock-out barrier. Everything about how to size inside
one follows from a single expression, which is why it lives here instead of being
re-derived in a scratch script every time.

Let an additive equity curve have per-trade drift `mu` and per-trade volatility
`sigma`, under a TRAILING drawdown limit `dd` measured from the high-water mark.
Then the expected total gross profit banked before the barrier is hit is

    E = (sigma**2 / (2*mu)) * (exp(2*mu*dd / sigma**2) - 1)

Derivation (the ladder argument): from any high-water mark, reaching `eps` higher
before drawing down `dd` is a gambler's-ruin problem, so the number of successive
`eps` advances is geometric and the total advance is eps * p/(1-p). Taking eps to
zero gives the expression above.

Three consequences, and the third is the one that surprises people:

  1. ZERO drift gives E = dd exactly, for ANY bet size. A coin-flipper under a
     $10k trailing limit banks $10k in expectation before breaching. The barrier,
     not the trader, sets that number.
  2. Everything turns on the dimensionless exponent `2*mu*dd/sigma**2`. Positive
     drift is EXPONENTIAL in it; negative drift is capped below `dd`.
  3. Bet size `s` scales mu linearly and sigma**2 quadratically, so the exponent
     carries a 1/s. An edge is therefore worth exponentially more at SMALL size,
     while a trader whose net edge is NEGATIVE maximises the expected payout by
     betting as LARGE as possible, converging up to `dd` from below.

(3) inverts Kelly. With your own money you maximise log wealth and shrink the bet;
inside somebody else's barrier, a losing trader's best play is maximum variance.
Nothing in the mathematics stops it -- what stops it is the rulebook (daily loss
limits, consistency rules, minimum trading days), which is measured in the
scratch study behind CONTRACT 41, not here.

Caveats that belong next to the formula:

  * This is the UNBOUNDED-horizon expectation. A positive-drift account's E runs to
    astronomical numbers that no finite horizon can deliver, so read large values
    as "the barrier is not the binding constraint, time is".
  * Continuous monitoring is assumed. Real accounts are checked at trade or daily
    granularity, and discrete monitoring lets a path survive an excursion that
    continuous monitoring would have killed, so realised outcomes run ABOVE this
    bound by roughly the step size relative to `dd` (measured: +0.7% at
    sigma/dd = 0.01, +6.2% at sigma/dd = 0.1).
  * STATIC drawdown limits (measured from the initial balance, not the high-water
    mark) are strictly more generous once the account is in profit, so this is a
    lower bound for them.
"""
from __future__ import annotations

import numpy as np

__all__ = ["barrier_exponent", "trailing_barrier_bound", "size_for_exponent"]


def barrier_exponent(mu: float, sigma: float, dd: float) -> float:
    """The dimensionless `2*mu*dd/sigma**2` that the bound depends on.

    Worth naming rather than inlining: it is the only combination of the three
    inputs that matters, and it is what scales as 1/size.
    """
    if sigma <= 0:
        raise ValueError("sigma must be positive")
    if dd <= 0:
        raise ValueError("dd must be positive")
    return 2.0 * mu * dd / sigma**2


def trailing_barrier_bound(mu, sigma, dd):
    """Expected gross profit banked before a trailing drawdown of `dd` is hit.

    `mu` and `sigma` are per trade, in the same currency units as `dd`. Accepts
    scalars or arrays. Returns `dd` exactly at zero drift -- the limit is taken
    analytically rather than left to cancel 0/0 in floating point.
    """
    mu = np.asarray(mu, dtype=float)
    sigma = np.asarray(sigma, dtype=float)
    dd = np.asarray(dd, dtype=float)
    if np.any(sigma <= 0):
        raise ValueError("sigma must be positive")
    if np.any(dd <= 0):
        raise ValueError("dd must be positive")

    x = 2.0 * mu * dd / sigma**2
    # expm1 keeps the small-|x| case accurate, where exp(x)-1 would lose every
    # significant digit; the driftless limit is then substituted exactly.
    tiny = np.abs(x) < 1e-12
    safe = np.where(tiny, 1.0, mu)          # avoid a divide-by-zero warning
    out = np.where(tiny, dd, (sigma**2 / (2.0 * safe)) * np.expm1(x))
    return out if out.ndim else float(out)


def size_for_exponent(target: float, mu_unit: float, sigma_unit: float,
                      dd: float) -> float:
    """Bet size whose barrier exponent equals `target`.

    `mu_unit` and `sigma_unit` are the per-trade edge and vol at unit size; both
    scale with size, which is why the exponent scales as 1/size. Inverting it is
    the practical question -- "how big may I bet before the barrier eats the
    edge" -- so it is given a name here instead of being solved by hand.
    """
    if mu_unit == 0 or target == 0:
        raise ValueError("exponent does not depend on size when either is zero")
    return 2.0 * mu_unit * dd / (sigma_unit**2 * target)
