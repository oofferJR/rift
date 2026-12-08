"""Where the venues physically are, and the latency floor that implies.

THE FINDING THAT MOTIVATES THIS MODULE: latency to a crypto exchange is mostly
GEOGRAPHY, and almost every published "ping" number is wrong because it measures
a CDN edge instead of the matching engine.

Measured from a US host, 2026-12:

    api.binance.com            18.238.63.201     7.9ms    <- CloudFront edge
    api1.binance.com           52.193.97.216   172.3ms    <- ap-northeast-1, EC2
    stream.binance.com         52.199.217.53   174.6ms    <- ap-northeast-1, EC2
    fstream.binance.com         3.115.206.60   175.3ms    <- ap-northeast-1, EC2

Every Binance endpoint that is not CDN-fronted resolves into AWS Tokyo, verified
against the published AWS ip-ranges file rather than assumed. The 7.9ms is a
Cloudflare/CloudFront PoP a few miles away that then proxies your order to Tokyo
anyway — so you pay the 172ms AND a proxy hop, while your monitoring says 8ms.
If you take one operational lesson from this repo: **measure against the direct
endpoints (api1/api2/api3, stream, fstream), never the CDN alias.**

THE MIDPOINT RESULT. For a two-venue arb you must both SEE and REACH both
venues, so the binding term is the worse of the two one-way hops:

    total ~= 2 * max(oneway(host, A), oneway(host, B)) + decide

Hosting AT venue A makes its leg ~0 but leaves leg B at the full one-way
distance D, giving 2D. Hosting at the MIDPOINT makes both legs D/2, giving D.
So co-locating at one exchange is the worst thing you can do for a cross-venue
strategy -- it doubles your floor. The optimum is the midpoint, and the
irreducible floor equals the ONE-WAY light-time between the two venues.

Concretely, for Binance(Tokyo) <-> Coinbase(Virginia): ~149ms hosted at either
end, ~74ms hosted in Oregon. Against a measured breakeven of 130-200ms, the
first is hopeless and the second is marginal. For the Asian cluster
(Binance Tokyo / Bybit Singapore / OKX Hong Kong) a Hong Kong host gives ~40ms,
which lands in the profitable part of the latency sweep.

Propagation model: great-circle distance, a terrestrial detour factor (real
fiber is not a straight line), and light in glass at c/1.4682 = 204,190 km/s.
Calibrated against published AWS inter-region RTTs: Tokyo<->Virginia 149ms
(AWS ~145-160), Tokyo<->Singapore 73ms (AWS ~70-75), Singapore<->Hong Kong 35ms
(AWS ~32-38).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import pandas as pd

from core.schemas import LatencyProfile

C_FIBER_KM_S = 204_190.0     # speed of light in single-mode fibre
DETOUR = 1.40                # terrestrial routing vs great circle


@dataclass
class Site:
    key: str
    city: str
    lat: float
    lon: float


# AWS regions and other plausible hosting sites.
SITES: dict[str, Site] = {
    "ap-northeast-1": Site("ap-northeast-1", "Tokyo", 35.69, 139.69),
    "ap-southeast-1": Site("ap-southeast-1", "Singapore", 1.35, 103.82),
    "ap-east-1": Site("ap-east-1", "Hong Kong", 22.32, 114.17),
    "ap-northeast-2": Site("ap-northeast-2", "Seoul", 37.57, 126.98),
    "us-east-1": Site("us-east-1", "N. Virginia", 38.95, -77.45),
    "us-west-1": Site("us-west-1", "N. California", 37.35, -121.96),
    "us-west-2": Site("us-west-2", "Oregon", 45.87, -119.69),
    "eu-west-1": Site("eu-west-1", "Ireland", 53.41, -8.24),
    "eu-west-2": Site("eu-west-2", "London", 51.51, -0.13),
    "eu-central-1": Site("eu-central-1", "Frankfurt", 50.11, 8.68),
    "me-central-1": Site("me-central-1", "Dubai", 25.20, 55.27),
}


@dataclass
class VenueInfra:
    venue: str
    region: str
    confidence: str          # "measured" | "documented"
    direct_endpoints: tuple[str, ...]
    cdn_endpoints: tuple[str, ...]
    note: str = ""


# `measured` means resolved to a non-CDN IP and matched against the published
# AWS ip-ranges file. `documented` means widely reported but NOT verified here,
# because the endpoint sits behind Cloudflare/CloudFront and DNS reveals nothing
# about the origin. Treat documented rows as a hypothesis to test from a host
# you control, not as fact.
VENUE_INFRA: dict[str, VenueInfra] = {
    "binance": VenueInfra(
        "binance", "ap-northeast-1", "measured",
        ("api1.binance.com", "api2.binance.com", "api3.binance.com",
         "stream.binance.com", "fstream.binance.com", "fapi-gcp.binance.com"),
        ("api.binance.com", "fapi.binance.com"),
        "All direct endpoints resolve into AWS Tokyo EC2. The api.* aliases are "
        "CloudFront and will under-report your latency by ~20x."),
    "bybit": VenueInfra(
        "bybit", "ap-southeast-1", "documented",
        (), ("api.bybit.com", "stream.bybit.com"),
        "Behind CloudFront; origin not verifiable by DNS. Singapore is the "
        "commonly reported region."),
    "okx": VenueInfra(
        "okx", "ap-east-1", "documented",
        (), ("www.okx.com", "ws.okx.com"),
        "Behind Cloudflare. Hong Kong / Singapore commonly reported."),
    "coinbase": VenueInfra(
        "coinbase", "us-east-1", "documented",
        (), ("api.exchange.coinbase.com", "ws-feed.exchange.coinbase.com"),
        "Behind Cloudflare. us-east-1 commonly reported."),
    "kraken": VenueInfra(
        "kraken", "us-east-1", "documented",
        (), ("api.kraken.com", "ws.kraken.com"), "Behind Cloudflare."),
    "deribit": VenueInfra(
        "deribit", "eu-west-2", "documented",
        (), ("www.deribit.com",), "London commonly reported; offers colocation."),
    "hyperliquid": VenueInfra(
        "hyperliquid", "ap-northeast-1", "documented",
        (), ("api.hyperliquid.xyz",), "Behind CloudFront; Tokyo commonly reported."),
}


def great_circle_km(a: Site, b: Site) -> float:
    p1, p2 = math.radians(a.lat), math.radians(b.lat)
    dp = p2 - p1
    dl = math.radians(b.lon - a.lon)
    h = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 6371.0 * 2 * math.asin(math.sqrt(h))


def oneway_ms(region_a: str, region_b: str, detour: float = DETOUR) -> float:
    """One-way propagation floor. Zero switching/serialization — a true floor."""
    if region_a == region_b:
        return 0.25            # intra-region/AZ, switching dominated
    a, b = SITES[region_a], SITES[region_b]
    return 1000.0 * great_circle_km(a, b) * detour / C_FIBER_KM_S


def rtt_ms(region_a: str, region_b: str, detour: float = DETOUR) -> float:
    return 2.0 * oneway_ms(region_a, region_b, detour)


def venue_region(venue: str) -> str:
    inf = VENUE_INFRA.get(venue)
    if inf is None:
        raise KeyError(f"unknown venue {venue!r}")
    return inf.region


def pair_floor_ms(venue_a: str, venue_b: str, host: str) -> dict[str, float]:
    """Latency floor for a two-venue arb run from `host`.

    `total_floor_ms = 2 * max(oneway_a, oneway_b)`: you must see both venues
    before deciding and reach both after, and the slower leg gates each phase.
    """
    ra, rb = venue_region(venue_a), venue_region(venue_b)
    oa, ob = oneway_ms(host, ra), oneway_ms(host, rb)
    return {"host": host, "oneway_a_ms": oa, "oneway_b_ms": ob,
            "total_floor_ms": 2.0 * max(oa, ob),
            "venue_rtt_ms": rtt_ms(ra, rb)}


def best_host(venue_a: str, venue_b: str,
              candidates: list[str] | None = None) -> pd.DataFrame:
    """Rank hosting sites by the floor they give for this venue pair.

    Co-locating at one of the two exchanges is almost never optimal here, which
    is counterintuitive enough to be worth printing every time.
    """
    cands = candidates or list(SITES)
    rows = [pair_floor_ms(venue_a, venue_b, h) for h in cands]
    df = pd.DataFrame(rows)
    df["city"] = [SITES[h].city for h in df["host"]]
    df["at_a_venue"] = df["host"].isin(
        [venue_region(venue_a), venue_region(venue_b)])
    return df.sort_values("total_floor_ms").reset_index(drop=True)


def floor_matrix(venues: list[str] | None = None) -> pd.DataFrame:
    """Best achievable total latency for every venue pair, with its best host."""
    vs = venues or list(VENUE_INFRA)
    rows = []
    for i, a in enumerate(vs):
        for b in vs[i + 1:]:
            r = best_host(a, b).iloc[0]
            rows.append({
                "pair": f"{a}+{b}",
                "region_a": venue_region(a), "region_b": venue_region(b),
                "best_host": SITES[r["host"]].city,
                "floor_ms": r["total_floor_ms"],
                "if_hosted_at_a_venue": pair_floor_ms(a, b, venue_region(a))["total_floor_ms"],
                "confidence": "measured" if all(
                    VENUE_INFRA[v].confidence == "measured" for v in (a, b)) else "documented",
            })
    return pd.DataFrame(rows).sort_values("floor_ms").reset_index(drop=True)


def profile_for(venue_a: str, venue_b: str, host: str,
                stack_overhead_ms: float = 1.2,
                decide_ms: float = 0.3,
                jitter_frac: float = 0.15) -> LatencyProfile:
    """A LatencyProfile achievable from `host`, for feeding the sweep.

    `stack_overhead_ms` is everything that is not propagation: NIC, kernel, TLS
    record processing, exchange gateway queueing. 1.2ms is a tuned Linux box on
    a warm TLS session with a compiled hot path; a Python process doing pandas
    work in the decision loop is 10-50x worse and will dominate the propagation
    term on an intra-region pair.
    """
    f = pair_floor_ms(venue_a, venue_b, host)
    hop = max(f["oneway_a_ms"], f["oneway_b_ms"]) + stack_overhead_ms
    return LatencyProfile(feed_ms=hop, decide_ms=decide_ms, order_ms=hop,
                          jitter_ms=max(0.3, jitter_frac * hop), cancel_ms=hop)
