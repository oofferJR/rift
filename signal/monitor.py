"""The dormant-trigger monitor for the funding carry.

CONTRACT 42-44 left nothing to decide: twenty USDT perps, `funding_ann > 30%`,
armed only once the elevation has held for k >= 3 consecutive settlements, a
14-day hold, entries declustered by the hold. The trigger last fired on BTC in
November 2024 and 19 of the 20 names fired zero times in 2026, so the expected
output of this module is "nothing is armed". That is the point of it: the
mechanism is intact and the opportunity is drained, so the only sensible posture
is to watch cheaply and build the execution path when it fires, not before.

Two deliberate choices:

  TWO SOURCES, AND THE READING SAYS WHICH. The live source is the public
  `/fapi/v1/fundingRate` endpoint, which needs no key. It is not reachable
  everywhere -- from some locations Binance answers its trading API with HTTP
  451 -- so there is a fallback to the data.binance.vision monthly archive, which
  is published only after a month ends and is therefore between one and
  thirty-one days stale depending on the date. The fallback is not silent: every
  reading carries its source and the age of its newest settlement, and a reading
  too old to resolve a run is marked STALE and never counted as quiet.

  SILENCE AND BLINDNESS ARE DIFFERENT ANSWERS. The failure that actually matters
  in a monitor meant to sit dormant for years is not a false alarm, it is
  reporting "nothing is happening" when the truth is "I could not look". So the
  summary refuses to say nothing is armed unless it actually read fresh data for
  every symbol, and says what it could not see otherwise.

  THE INTERVAL IS MEASURED, NOT ASSUMED. Binance runs TIAUSDT 4-hourly and has
  moved others, and annualizing a 4-hourly rate at three settlements a day
  doubles it -- which on this trigger means inventing a firing. The interval is
  taken from the median gap between consecutive settlements in the response, so
  it is read off the same data it is applied to and needs no second endpoint.
  CONTRACT 43 records this as a live bug once already.

Nothing here routes an order or holds a key, consistent with the rest of the
repo: it reports a state and a distance to arming.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from signal.basis import elevated_run_depth

FAPI = "https://fapi.binance.com/fapi/v1/fundingRate"

#: The complex CONTRACT 43 measured. Breadth is for capacity, not edge: twenty
#: names hold 17x the capital at the same return per unit held, and n_eff is
#: only 1.99, so this list buys occupancy rather than diversification.
SYMBOLS = ("BTCUSDT", "ETHUSDT", "BNBUSDT", "SOLUSDT", "XRPUSDT", "ADAUSDT",
           "DOGEUSDT", "AVAXUSDT", "LINKUSDT", "DOTUSDT", "LTCUSDT", "ATOMUSDT",
           "NEARUSDT", "APTUSDT", "ARBUSDT", "OPUSDT", "SUIUSDT", "INJUSDT",
           "TIAUSDT", "FILUSDT")

TRIGGER = 0.30      # funding_ann, CONTRACT 42
DEPTH = 3           # consecutive elevated settlements, CONTRACT 44
HOLD_HOURS = 336    # 14 days


#: A reading is stale once its newest settlement is older than this many
#: intervals: at 2.5 the monitor has missed at least two settlements and cannot
#: tell a live run from a broken one, which is exactly when it must not speak.
STALE_INTERVALS = 2.5


@dataclass(frozen=True)
class Reading:
    """One symbol's state.

    `armed` is the only field a decision to trade depends on, but `usable` is the
    field a decision to BELIEVE it depends on: a stale or failed reading is
    neither armed nor quiet, it is unknown.
    """
    symbol: str
    funding_ann: float
    interval_hours: float
    depth: int
    armed: bool
    settlements: int
    last_settlement: pd.Timestamp
    source: str = ""
    age_hours: float = float("nan")
    stale: bool = True
    error: str = ""

    @property
    def usable(self) -> bool:
        return not self.error and not self.stale


def fetch_funding(symbol: str, limit: int = 12, client=None) -> pd.DataFrame:
    """Realized funding for one symbol, oldest first. Columns ts_ms, rate."""
    import httpx

    own = client is None
    client = client or httpx.Client(timeout=20.0, follow_redirects=True)
    try:
        r = client.get(FAPI, params={"symbol": symbol, "limit": int(limit)})
        r.raise_for_status()
        rows = r.json()
    finally:
        if own:
            client.close()
    if not isinstance(rows, list) or not rows:
        raise ValueError(f"{symbol}: no settlements returned")
    out = pd.DataFrame({
        "ts_ms": pd.to_numeric([x["fundingTime"] for x in rows]).astype("int64"),
        "rate": pd.to_numeric([x["fundingRate"] for x in rows]).astype(float),
    })
    return out.drop_duplicates("ts_ms").sort_values("ts_ms").reset_index(drop=True)


def fetch_funding_archive(symbol: str, limit: int = 12, client=None) -> pd.DataFrame:
    """Realized funding from the monthly archive. STALE BY CONSTRUCTION.

    data.binance.vision publishes a month's file after the month ends, so on the
    1st this trails by a day and on the 31st by a month. It exists so that a
    geo-blocked or unavailable trading API degrades to a dated answer that is
    labelled as such, rather than to silence that reads like calm. `client` is
    accepted and ignored to match the live fetch's signature.
    """
    from data.futures import load_funding

    now = pd.Timestamp.now(tz="UTC")
    frames = []
    for back in (0, 1):
        m = (now - pd.DateOffset(months=back)).strftime("%Y-%m")
        try:
            frames.append(load_funding(symbol, m))
        except Exception:
            continue
    if not frames:
        raise ValueError(f"{symbol}: no archive month available")
    f = (pd.concat(frames, ignore_index=True)
         .drop_duplicates("ts_ms").sort_values("ts_ms"))
    return (f.rename(columns={"funding_rate": "rate"})[["ts_ms", "rate"]]
            .tail(int(limit)).reset_index(drop=True))


def infer_interval_hours(ts_ms) -> float:
    """Funding interval from the gaps between settlements, in hours.

    Median rather than mean: a single missed settlement in the window would drag
    a mean and change every annualized figure that depends on it. One
    settlement, or none, cannot show an interval, so that returns NaN rather
    than a guess -- a monitor that silently assumes 8h is how the archive bug in
    CONTRACT 43 happened.
    """
    t = np.sort(np.asarray(ts_ms, dtype="int64"))
    if t.size < 2:
        return float("nan")
    return float(np.median(np.diff(t)) / 3_600_000.0)


def annualize(rate, interval_hours) -> np.ndarray:
    """Per-settlement rate to an annual decimal, at that symbol's own cadence."""
    return np.asarray(rate, float) * (24.0 / float(interval_hours)) * 365.0


def read_symbol(symbol: str, trigger: float = TRIGGER, k: int = DEPTH,
                limit: int = 12, client=None, fetch=fetch_funding,
                source: str = "live", now=None) -> Reading:
    """One symbol's reading. Never raises: a fetch failure is a reported state.

    A monitor that dies on one bad symbol tells you nothing about the other
    nineteen, so the error travels in the row.

    `armed` requires BOTH a confirmed run and fresh data. A run read off stale
    settlements may well have broken since, and arming on it would be acting on
    a position the venue no longer shows.
    """
    if k < 1:
        raise ValueError(f"k is a number of settlements, got {k}")
    if limit < k:
        raise ValueError(f"limit {limit} cannot confirm a depth of {k}")
    now = pd.Timestamp.now(tz="UTC") if now is None else pd.Timestamp(now)
    try:
        f = fetch(symbol, limit=limit, client=client)
        ivl = infer_interval_hours(f.ts_ms)
        if not np.isfinite(ivl) or ivl <= 0:
            raise ValueError("cannot infer the funding interval")
        ann = annualize(f.rate.to_numpy(), ivl)
        depth = int(elevated_run_depth(ann > trigger)[-1])
        last = pd.Timestamp(int(f.ts_ms.iloc[-1]), unit="ms", tz="UTC")
        age = (now - last).total_seconds() / 3600.0
        stale = age > STALE_INTERVALS * ivl
        return Reading(symbol, float(ann[-1]), ivl, depth,
                       bool(depth >= k and not stale), len(f), last,
                       source, age, stale)
    except Exception as e:                      # reported, not raised
        return Reading(symbol, float("nan"), float("nan"), 0, False, 0,
                       pd.NaT, source, float("nan"), True,
                       f"{type(e).__name__}: {e}")


def check(symbols=SYMBOLS, trigger: float = TRIGGER, k: int = DEPTH,
          limit: int = 12, fetch=fetch_funding, archive=fetch_funding_archive,
          allow_archive: bool = True) -> pd.DataFrame:
    """Read every symbol, hottest first. One HTTP client for the whole sweep.

    Per symbol: try the live source, and on any failure fall back to the archive
    if allowed. The fallback is per symbol rather than per sweep so that a
    partial outage does not downgrade the names that did answer.
    """
    import httpx

    rows = []
    with httpx.Client(timeout=20.0, follow_redirects=True) as client:
        for s in symbols:
            r = read_symbol(s, trigger, k, limit, client, fetch, "live")
            if r.error and allow_archive:
                alt = read_symbol(s, trigger, k, limit, client, archive, "archive")
                if not alt.error:
                    r = alt
            rows.append(r)
    df = pd.DataFrame([{kk: vv for kk, vv in r.__dict__.items()} | {"usable": r.usable}
                       for r in rows])
    return df.sort_values("funding_ann", ascending=False,
                          na_position="last").reset_index(drop=True)


def print_monitor(df: pd.DataFrame, trigger: float = TRIGGER, k: int = DEPTH,
                  console=None) -> None:
    """Print the sweep.

    The headline has THREE states, not two. "Nothing armed" is a claim about the
    market and may only be made when every symbol was read fresh; otherwise the
    honest headline is that the monitor could not see, and it says what it
    missed. Reporting blindness as calm is the one failure that would make a
    dormant monitor worse than no monitor.
    """
    from rich.console import Console
    from rich.table import Table

    c = console or Console(width=150)
    armed = df[df.armed.fillna(False)]
    failed = df[df.error.astype(bool)]
    stale = df[df.stale.fillna(True) & ~df.error.astype(bool)]
    fresh = df[df.get("usable", ~df.stale.fillna(True))]

    t = Table(title=f"funding carry monitor — armed at funding_ann > {trigger:.0%} "
                    f"held for {k} consecutive settlements (CONTRACT 44)",
              title_style="")
    for col in ("symbol", "funding (ann)", "interval", "elevated run", "source",
                "data age", "state"):
        t.add_column(col, justify="right" if col not in ("symbol", "state") else "left")
    for _, r in df.iterrows():
        if r.error:
            t.add_row(r.symbol, "-", "-", "-", "-", "-",
                      f"[red]unreadable:[/red] {str(r.error)[:52]}")
            continue
        age = f"{r.age_hours:.0f}h" if np.isfinite(r.age_hours) else "-"
        if r.armed:
            state = "[bold green]ARMED[/bold green]"
        elif r.stale:
            state = f"[yellow]STALE — cannot confirm[/yellow]"
        elif r.depth:
            state = f"elevated, needs {k - int(r.depth)} more"
        else:
            state = "[dim]quiet[/dim]"
        t.add_row(r.symbol, f"{r.funding_ann:+.2%}", f"{r.interval_hours:.0f}h",
                  f"{int(r.depth)}/{k}", r.source, age, state)
    c.print(t)

    if len(armed):
        c.print(f"\n[bold green]{len(armed)} ARMED[/bold green]: "
                f"{', '.join(armed.symbol)} — short perp / long spot, "
                f"{HOLD_HOURS}h hold, then decluster by the hold before re-entering. "
                f"CONTRACT 44 measures +164bps/trade at k={k}. Margin top-ups and "
                f"venue counterparty risk are NOT priced.")
        return

    if len(fresh) < len(df):
        bits = []
        if len(failed):
            bits.append(f"{len(failed)} unreadable")
        if len(stale):
            bits.append(f"{len(stale)} stale (oldest "
                        f"{stale.age_hours.max():.0f}h)")
        c.print(f"\n[bold yellow]CANNOT CONFIRM[/bold yellow] — read fresh data for "
                f"{len(fresh)} of {len(df)} names: {', '.join(bits)}. This is NOT "
                f"'nothing is happening'; it is 'the monitor could not look'. "
                f"A stale run may have broken since, so nothing arms off it.")
        # The actionable case is the live source failing for EVERY name, which
        # is what a geo-block looks like. It shows up as an all-archive sweep
        # with no errors at all, so keying the hint off `failed` would hide it
        # in exactly the situation it is written for.
        if len(df) and (df.source == "archive").all():
            c.print(f"[dim]Every name came from the archive, so the live API "
                    f"answered for none of them — from some locations Binance "
                    f"refuses its trading API with HTTP 451. The archive trails "
                    f"the current month, which is the {stale.age_hours.max():.0f}h "
                    f"above. To monitor this properly, run it where "
                    f"fapi.binance.com is reachable; nothing else about the trade "
                    f"needs changing.[/dim]")
        elif len(failed):
            c.print(f"[dim]{len(failed)} name(s) answered from neither the live "
                    f"API nor the archive. Re-run; if it persists, check the "
                    f"symbol is still listed.[/dim]")
        return

    hot = fresh[fresh.depth > 0]
    c.print(f"\n[bold]Nothing armed[/bold], all {len(df)} names read fresh. "
            + (f"{len(hot)} elevated but unconfirmed: {', '.join(hot.symbol)}. "
               if len(hot) else "No name is above the trigger at all. ")
            + "Expected: the trigger last fired on BTC in 2024-11 and 19 of 20 "
              "names fired zero times in 2026 (CONTRACT 43). Watch, do not build.")
