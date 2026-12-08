"""Latency, and what it actually costs you.

The important design decision in this repo: we do NOT model a "quote fade
probability" as a tunable parameter. That would let the answer be chosen by
whoever sets the knob. Instead we replay the real data forward:

  t_obs    the dislocation exists in the market
  +feed    we see it
  +decide  we act
  +order   our IOC orders reach each matching engine
  t_land   we are filled at whatever the touch is AT t_land

Fade is then an OUTPUT, measured from the data, not an input. If the gap was
gone by t_land, we get no fill and we learn that from the tape rather than from
an assumption. This is also why `LatencyProfile` has separate feed and order
legs: co-location fixes `order_ms` but a slow websocket consumer leaves
`feed_ms` untouched, and the two are not interchangeable.

Jitter is lognormal, not normal. Network latency has a hard floor and a long
right tail — you never beat the speed of light, but you do occasionally eat a
300ms GC pause or a requeue. A normal jitter model would produce negative
latencies and understate tail risk, and the tail is where legging happens.
"""
from __future__ import annotations

import numpy as np

from core.schemas import LatencyProfile


def sample_latency(prof: LatencyProfile, n: int, rng: np.random.Generator,
                   leg: str = "order") -> np.ndarray:
    """n latency draws in ms for one hop. Lognormal around the profile's mean."""
    base = {"feed": prof.feed_ms, "order": prof.order_ms,
            "cancel": prof.cancel_ms, "decide": prof.decide_ms}.get(leg, prof.order_ms)
    if base <= 0:
        return np.zeros(n)
    jit = max(prof.jitter_ms, 1e-6)
    # Solve lognormal params so the MEAN is `base` and the sd is `jit`.
    sigma2 = np.log1p((jit / base) ** 2)
    mu = np.log(base) - 0.5 * sigma2
    return rng.lognormal(mu, np.sqrt(sigma2), n)


def round_trip_ms(prof: LatencyProfile, n: int, rng: np.random.Generator) -> np.ndarray:
    """Total observe->land latency per attempt, with independent hop jitter."""
    return (sample_latency(prof, n, rng, "feed")
            + np.full(n, prof.decide_ms)
            + sample_latency(prof, n, rng, "order"))


def latency_grid(fast_ms: float = 5.0, slow_ms: float = 2_000.0,
                 n: int = 12) -> list[LatencyProfile]:
    """A log-spaced ladder of profiles for the latency sweep.

    The sweep is the deliverable: it turns "is there edge?" into "what latency
    do I need to buy before there is edge?", which is a budget question with a
    price attached. Splits the total 30/5/65 across feed/decide/order, roughly
    the proportions of a websocket-in, REST-out retail stack.
    """
    out = []
    for tot in np.geomspace(fast_ms, slow_ms, n):
        out.append(LatencyProfile(
            feed_ms=0.30 * tot, decide_ms=0.05 * tot, order_ms=0.65 * tot,
            jitter_ms=max(0.5, 0.25 * tot), cancel_ms=0.65 * tot))
    return out
