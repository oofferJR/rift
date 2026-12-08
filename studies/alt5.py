"""The funding-triggered cash-and-carry across the alt complex, priced like BTC's.

CONTRACT 42 measured this trade on BTC: short perp / long spot entered when
`funding_ann > 30%`, held 14 days, non-overlapping entries -- +120.9bps net over
29 trades, 100% up, 18% capital-time. alt2.py then showed the trigger has not
fired on ANY of twenty names since 2024. So this script cannot be a live
strategy test; it is the question that remains worth answering, which is whether
the alt version was ever BIGGER than BTC's when it did fire. That decides
whether a dormant-trigger monitor is worth running across twenty names or one.

Method is fund3.py's, unchanged, so the numbers are comparable:

    net = forward funding collected - basis give-back - 5.4bps pair round trip
          - 1.096bps/day risk-free forgone on the full notional

Entries sit on funding settlements and the trigger reads the rate that has JUST
settled, which is known at that instant -- no look-ahead. Forward funding sums
settlements strictly after entry. Entries are declustered by the FULL HOLD per
symbol, so no two positions in the same name ever coexist; positions in
different names do, which is what a portfolio actually looks like, and the
bootstrap clusters by DAY so same-day entries across symbols are resampled
together rather than counted as independent.

Three alt-specific things handled rather than carried over from BTC:

  1. LISTING BURN-IN. Each symbol's first 30 days of joined history are dropped.
     FIL's launch month alone holds 261 hours beyond +-100bps of basis, down to
     -35%, because perp and spot were barely the same market yet. Those are real
     prints, not bad data, but they are not a basis anyone could lift at size.
     Genuine later dislocations are KEPT, FTX included -- SOL's 50 extreme hours
     in November 2022 are exactly the kind of event this repo exists to measure.
  2. FUNDING INTERVAL. TIAUSDT settles 4-hourly and SOLUSDT has a 2-hourly
     stretch, so per-settlement rates are summed directly (they are already
     per-interval amounts) and only the TRIGGER is annualized, each by its own
     interval.
  3. SLIPPAGE. The 5.4bps pair cost is BTC's VIP taker round trip. Alt books are
     thinner and CONTRACT 35 flags this bias, so the pooled result is reprinted
     with 10 and 25bps of extra round-trip cost rather than left as though an
     alt pair fills like BTC.
"""
import warnings; warnings.filterwarnings("ignore")
import sys
import numpy as np, pandas as pd
from rich.console import Console
from rich.table import Table

S = "/private/tmp/claude-501/s/166282999828/scratchpad"
c = Console(width=225, file=open(f"{S}/alt5.txt", "w"))
PAIR_FEES, RF_BPS_DAY = 5.4, 0.04 / 365.0 * 1e4
BURN_DAYS, TRIG = 30, 0.30

fund = pd.read_parquet(f"{S}/alt_funding.parquet")
bas = pd.read_parquet(f"{S}/alt_basis.parquet")
SYMS = [s for s in ["BTCUSDT", "ETHUSDT", "BNBUSDT", "SOLUSDT", "XRPUSDT",
                    "ADAUSDT", "DOGEUSDT", "AVAXUSDT", "LINKUSDT", "DOTUSDT",
                    "LTCUSDT", "ATOMUSDT", "NEARUSDT", "APTUSDT", "ARBUSDT",
                    "OPUSDT", "SUIUSDT", "INJUSDT", "TIAUSDT", "FILUSDT"]
        if s in set(fund.sym) and s in set(bas.sym)]


class Sym:
    """One symbol's funding settlements and hourly basis, pre-indexed."""

    def __init__(self, s):
        f = fund[fund.sym == s].sort_values("ts_ms").reset_index(drop=True)
        b = bas[bas.sym == s].sort_values("ts_ms").reset_index(drop=True)
        start = b.ts_ms.iloc[0] + BURN_DAYS * 86_400_000
        f = f[(f.ts_ms >= start) & (f.ts_ms <= b.ts_ms.iloc[-1])].reset_index(drop=True)
        self.s = s
        self.fts, self.rate = f.ts_ms.to_numpy(), f.rate.to_numpy()
        self.ann = (f.rate * (24.0 / f.ivl_h) * 365.0).to_numpy()
        self.fcum = np.concatenate([[0.0], np.cumsum(self.rate)])
        self.bts, self.bbas = b.ts_ms.to_numpy(), b.basis_bps.to_numpy()
        self.years = (self.fts[-1] - self.fts[0]) / (365.25 * 86_400_000) if len(f) > 1 else 0.0

    def basis_at(self, ts):
        """Hourly basis at `ts`, NaN when no bar lands within the hour."""
        pos = np.searchsorted(self.bts, ts, side="left")
        out = np.full(len(ts), np.nan)
        ok = pos < len(self.bts)
        hit = np.zeros(len(ts), bool)
        hit[ok] = np.abs(self.bts[pos[ok]] - ts[ok]) <= 3_600_000
        out[hit] = self.bbas[pos[hit]]
        return out

    def fwd_funding_bps(self, ts, hours):
        lo = np.searchsorted(self.fts, ts, side="right")
        hi = np.searchsorted(self.fts, ts + int(hours * 3_600_000), side="right")
        return (self.fcum[hi] - self.fcum[lo]) * 1e4

    def entries(self, mask, hours):
        """Indices passing `mask`, declustered by the full hold."""
        gap = hours * 3_600_000
        keep, last = [], -10 ** 18
        for i in np.flatnonzero(mask):
            if self.fts[i] - last >= gap:
                keep.append(i); last = self.fts[i]
        return np.array(keep, dtype=int)

    def carry(self, idx, hours, extra=0.0):
        ts = self.fts[idx]
        f = self.fwd_funding_bps(ts, hours)
        db = self.basis_at(ts + int(hours * 3_600_000)) - self.basis_at(ts)
        net = f - db - PAIR_FEES - extra - RF_BPS_DAY * hours / 24.0
        return net, f, db, ts


D = {s: Sym(s) for s in SYMS}
D = {s: v for s, v in D.items() if len(v.fts) > 200}


def boot(v, days, n=4000, seed=0):
    """Day-clustered bootstrap: same-day entries resample together, so positions
    held simultaneously across symbols are not counted as independent."""
    v, days = np.asarray(v, float), np.asarray(days)
    ok = np.isfinite(v); v, days = v[ok], days[ok]
    if len(v) < 3:
        return np.nan, np.nan, np.nan
    g = pd.DataFrame({"v": v, "d": days}).groupby("d")["v"]
    s_, k = g.sum().values, g.count().values
    rng = np.random.default_rng(seed)
    pick = rng.integers(0, len(s_), size=(n, len(s_)))
    m = s_[pick].sum(1) / k[pick].sum(1)
    return float(v.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def day_of(ts):
    return pd.to_datetime(ts, unit="ms", utc=True).date.astype(str) if False else \
        pd.to_datetime(pd.Series(ts), unit="ms", utc=True).dt.date.astype(str).to_numpy()


HOLD = 336
# ---------------------------------------------------- A. per symbol, 14d hold
tA = Table(title=f"A. Funding>{TRIG*100:.0f}% carry per symbol, {HOLD}h hold, "
                 f"non-overlapping entries, net of 5.4bps + risk-free "
                 f"(BTC row reproduces CONTRACT 42)", title_style="")
for col in ("symbol", "entries", "funding earned", "basis give-back", "NET bps",
            "95% CI", "% up", "worst", "best", "bps/yr", "capital-time",
            "last firing"):
    tA.add_column(col, justify="right" if col != "symbol" else "left")
per = {}
for s, v in D.items():
    idx = v.entries(v.ann > TRIG, HOLD)
    if len(idx) < 3:
        tA.add_row(s, f"{len(idx)}", *["-"] * 10); continue
    net, f, db, ts = v.carry(idx, HOLD)
    ok = np.isfinite(net)
    m, lo, hi = boot(net[ok], day_of(ts[ok]))
    per[s] = (net[ok], ts[ok])
    tA.add_row(s, f"{ok.sum()}", f"{np.nanmean(f[ok]):+.1f}",
               f"{np.nanmean(db[ok]):+.1f}", f"[bold]{m:+.1f}[/bold]",
               f"{lo:+.1f}..{hi:+.1f}", f"{100*(net[ok]>0).mean():.0f}%",
               f"{net[ok].min():+.0f}", f"{net[ok].max():+.0f}",
               f"{m*ok.sum()/v.years:+.0f}",
               f"{100*ok.sum()*HOLD/(v.years*8766):.0f}%",
               f"{pd.to_datetime(ts[ok][-1], unit='ms', utc=True):%Y-%m}")
c.print(tA)

# -------------------------------- B. one name or twenty? pooled vs BTC alone
tB = Table(title="B. Pooled complex against BTC alone, by trigger and hold "
                 "(pooled = every symbol's non-overlapping entries together)",
           title_style="")
for col in ("book", "trigger", "hold", "entries", "funding", "basis", "NET bps",
            "95% CI", "% up", "worst", "total bps/yr collected", "names that fire"):
    tB.add_column(col, justify="right" if col not in ("book", "trigger") else "left")
SPAN = max(v.years for v in D.values())
for lab, syms in (("BTC only", ["BTCUSDT"]), ("complex (20)", list(D))):
    for tlab, th in (("funding_ann > 30%", 0.30), ("funding_ann > 100%", 1.00)):
        for h in (72, HOLD):
            nets, tss, names = [], [], set()
            for s in syms:
                v = D[s]
                idx = v.entries(v.ann > th, h)
                if not len(idx):
                    continue
                net, f, db, ts = v.carry(idx, h)
                ok = np.isfinite(net)
                if ok.sum():
                    nets.append(np.column_stack([net[ok], f[ok], db[ok]]))
                    tss.append(ts[ok]); names.add(s)
            if not nets:
                continue
            A = np.vstack(nets); T = np.concatenate(tss)
            m, lo, hi = boot(A[:, 0], day_of(T))
            tB.add_row(lab, tlab, f"{h}h", f"{len(A):,}", f"{A[:,1].mean():+.1f}",
                       f"{A[:,2].mean():+.1f}", f"[bold]{m:+.1f}[/bold]",
                       f"{lo:+.1f}..{hi:+.1f}", f"{100*(A[:,0]>0).mean():.0f}%",
                       f"{A[:,0].min():+.0f}", f"{m*len(A)/SPAN:+,.0f}",
                       f"{len(names)}")
c.print(tB)

# ------------------------------------------- C. does it survive alt slippage?
tC = Table(title=f"C. The pooled funding>{TRIG*100:.0f}% book at {HOLD}h with extra "
                 f"round-trip cost -- alt books are thinner than BTC's (CONTRACT 35)",
           title_style="")
for col in ("extra round-trip cost", "entries", "NET bps", "95% CI", "% up",
            "bps/yr", "verdict"):
    tC.add_column(col, justify="right" if col != "verdict" else "left")
for extra in (0.0, 10.0, 25.0, 50.0):
    nets, tss = [], []
    for s, v in D.items():
        idx = v.entries(v.ann > TRIG, HOLD)
        if not len(idx):
            continue
        net, f, db, ts = v.carry(idx, HOLD, extra=extra)
        ok = np.isfinite(net)
        nets.append(net[ok]); tss.append(ts[ok])
    A = np.concatenate(nets); T = np.concatenate(tss)
    m, lo, hi = boot(A, day_of(T))
    tC.add_row(f"+{extra:.0f}bps", f"{len(A):,}", f"{m:+.1f}", f"{lo:+.1f}..{hi:+.1f}",
               f"{100*(A>0).mean():.0f}%", f"{m*len(A)/SPAN:+,.0f}",
               "[green]survives[/green]" if lo > 0 else "[red]CI crosses zero[/red]")
c.print(tC)

# ------------------------------------------------------ D. era split in P&L
tD = Table(title=f"D. The same pooled book by era -- availability died, so the "
                 f"P&L has to die with it", title_style="")
for col in ("era", "entries", "names firing", "funding", "basis", "NET bps",
            "95% CI", "bps/yr collected"):
    tD.add_column(col, justify="right" if col != "era" else "left")
ERAS = (("2020-2021", 2020, 2021), ("2022-2023", 2022, 2023),
        ("2024", 2024, 2024), ("2025-2026", 2025, 2026))
for lab, y0, y1 in ERAS:
    nets, tss, names = [], [], set()
    for s, v in D.items():
        idx = v.entries(v.ann > TRIG, HOLD)
        if not len(idx):
            continue
        net, f, db, ts = v.carry(idx, HOLD)
        yr = pd.to_datetime(pd.Series(ts), unit="ms", utc=True).dt.year.to_numpy()
        ok = np.isfinite(net) & (yr >= y0) & (yr <= y1)
        if ok.sum():
            nets.append(np.column_stack([net[ok], f[ok], db[ok]]))
            tss.append(ts[ok]); names.add(s)
    if not nets:
        tD.add_row(lab, "0", "0", "-", "-", "-", "-", "-"); continue
    A = np.vstack(nets); T = np.concatenate(tss)
    m, lo, hi = boot(A[:, 0], day_of(T))
    span = (y1 - y0 + 1)
    tD.add_row(lab, f"{len(A):,}", f"{len(names)}", f"{A[:,1].mean():+.1f}",
               f"{A[:,2].mean():+.1f}", f"{m:+.1f}", f"{lo:+.1f}..{hi:+.1f}",
               f"{m*len(A)/span:+,.0f}")
c.print(tD)
c.file.close()
print(open(f"{S}/alt5.txt").read())
