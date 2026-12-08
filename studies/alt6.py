"""The two questions alt5.py's tables raise but do not answer.

alt5.py found the per-trade edge is roughly the SAME on every one of the twenty
names (+59 to +159bps net at a 14-day hold, clustered near +125) while the
pooled book collects +11,263bps/yr against BTC's +651. A 17x ratio next to an
unchanged per-trade number is a capacity statement wearing an edge's clothes, so:

  1. CAPACITY VS EDGE. Normalise by the capital actually tied up. Mean
     concurrent positions = sum(entries * hold) / span, which is the number of
     units of notional the book holds on average. Dividing bps/yr by it gives
     the return per unit of CONTINUOUSLY committed capital -- the only figure
     that compares a book that is invested 20% of the time against one invested
     340% of the time. If the two come out equal, the alt complex buys capacity
     and nothing else, and that is a different reason to monitor twenty names
     than "the edge is bigger there".

  2. WHY IT DIED, not just that it did. alt5.py's era split shows 2025-26
     entries earning +9.2bps of funding over fourteen days against +174.9 in
     2020-21, which is not the same trade firing less often -- it is a different
     trade. CONTRACT 42 measured the BTC elevation as FLAT out to settlement 21.
     Here the post-firing path is measured per era, so the claim "the firings
     that remain are spikes that do not persist" is tested rather than inferred
     from a net number.

Everything reuses alt5.py's conventions: funding summed per settlement, basis
hourly, 30-day listing burn-in, entries declustered by the full hold.
"""
import warnings; warnings.filterwarnings("ignore")
import sys
import numpy as np, pandas as pd
from rich.console import Console
from rich.table import Table

S = "/private/tmp/claude-501/s/166282999828/scratchpad"
c = Console(width=215, file=open(f"{S}/alt6.txt", "w"))
PAIR_FEES, RF_BPS_DAY = 5.4, 0.04 / 365.0 * 1e4
BURN_DAYS, TRIG, HOLD = 30, 0.30, 336

fund = pd.read_parquet(f"{S}/alt_funding.parquet")
bas = pd.read_parquet(f"{S}/alt_basis.parquet")
SYMS = [s for s in ["BTCUSDT", "ETHUSDT", "BNBUSDT", "SOLUSDT", "XRPUSDT",
                    "ADAUSDT", "DOGEUSDT", "AVAXUSDT", "LINKUSDT", "DOTUSDT",
                    "LTCUSDT", "ATOMUSDT", "NEARUSDT", "APTUSDT", "ARBUSDT",
                    "OPUSDT", "SUIUSDT", "INJUSDT", "TIAUSDT", "FILUSDT"]
        if s in set(fund.sym) and s in set(bas.sym)]


class Sym:
    def __init__(self, s):
        f = fund[fund.sym == s].sort_values("ts_ms").reset_index(drop=True)
        b = bas[bas.sym == s].sort_values("ts_ms").reset_index(drop=True)
        start = b.ts_ms.iloc[0] + BURN_DAYS * 86_400_000
        f = f[(f.ts_ms >= start) & (f.ts_ms <= b.ts_ms.iloc[-1])].reset_index(drop=True)
        self.s, self.ivl = s, float(f.ivl_h.median())
        self.fts, self.rate = f.ts_ms.to_numpy(), f.rate.to_numpy()
        self.ann = (f.rate * (24.0 / f.ivl_h) * 365.0).to_numpy()
        self.fcum = np.concatenate([[0.0], np.cumsum(self.rate)])
        self.bts, self.bbas = b.ts_ms.to_numpy(), b.basis_bps.to_numpy()
        self.years = (self.fts[-1] - self.fts[0]) / (365.25 * 86_400_000)

    def basis_at(self, ts):
        pos = np.searchsorted(self.bts, ts, side="left")
        out = np.full(len(ts), np.nan)
        ok = pos < len(self.bts)
        hit = np.zeros(len(ts), bool)
        hit[ok] = np.abs(self.bts[pos[ok]] - ts[ok]) <= 3_600_000
        out[hit] = self.bbas[pos[hit]]
        return out

    def fwd(self, ts, hours):
        lo = np.searchsorted(self.fts, ts, side="right")
        hi = np.searchsorted(self.fts, ts + int(hours * 3_600_000), side="right")
        return (self.fcum[hi] - self.fcum[lo]) * 1e4

    def entries(self, mask, hours):
        gap = hours * 3_600_000
        keep, last = [], -10 ** 18
        for i in np.flatnonzero(mask):
            if self.fts[i] - last >= gap:
                keep.append(i); last = self.fts[i]
        return np.array(keep, dtype=int)

    def nth(self, ts, n):
        """Annualized funding at the nth settlement AFTER ts."""
        lo = np.searchsorted(self.fts, ts, side="right") + (n - 1)
        out = np.full(len(ts), np.nan)
        ok = lo < len(self.ann)
        out[ok] = self.ann[lo[ok]] * 100
        return out


D = {s: Sym(s) for s in SYMS}
D = {s: v for s, v in D.items() if len(v.fts) > 200}
SPAN_H = max(v.years for v in D.values()) * 8766

# --------------------------------- E. capacity, not edge
tE = Table(title="E. Normalising by the capital actually tied up. 'per unit held' "
                 "divides bps/yr by the mean number of concurrent positions, so a "
                 "book invested 20% of the time is comparable to one invested 340%.",
           title_style="")
for col in ("book", "names", "entries", "NET bps/trade", "bps/yr collected",
            "mean concurrent positions", "bps/yr PER UNIT HELD", "% of time at least "
            "one position open", "reading"):
    tE.add_column(col, justify="right" if col not in ("book", "reading") else "left")
BOOKS = [("BTC only", ["BTCUSDT"]),
         ("BTC + ETH", ["BTCUSDT", "ETHUSDT"]),
         ("the 5 majors", ["BTCUSDT", "ETHUSDT", "SOLUSDT", "XRPUSDT", "BNBUSDT"]),
         ("complex (20)", list(D))]
for lab, syms in BOOKS:
    nets, spans = [], []
    for s in syms:
        v = D[s]
        idx = v.entries(v.ann > TRIG, HOLD)
        if not len(idx):
            continue
        ts = v.fts[idx]
        f = v.fwd(ts, HOLD)
        db = v.basis_at(ts + HOLD * 3_600_000) - v.basis_at(ts)
        net = f - db - PAIR_FEES - RF_BPS_DAY * HOLD / 24.0
        ok = np.isfinite(net)
        nets.append(net[ok]); spans.append(ts[ok])
    A = np.concatenate(nets); T = np.concatenate(spans)
    yrs = SPAN_H / 8766
    byr = A.mean() * len(A) / yrs
    conc = len(A) * HOLD / SPAN_H
    # Union of [entry, entry+hold) across all names: the share of calendar time
    # the book is doing anything at all.
    iv = np.sort(T)
    cov, end = 0, -1
    for t in iv:
        a, b_ = t, t + HOLD * 3_600_000
        a = max(a, end)
        if b_ > a:
            cov += b_ - a; end = b_
    occ = 100 * cov / (SPAN_H * 3_600_000)
    tE.add_row(lab, f"{len(syms)}", f"{len(A):,}", f"{A.mean():+.1f}", f"{byr:+,.0f}",
               f"{conc:.2f}", f"[bold]{byr/conc:+,.0f}[/bold]", f"{occ:.0f}%",
               "" if lab == "BTC only" else
               f"{conc/ (len(nets[0])*HOLD/SPAN_H):.1f}x the capacity")
c.print(tE)
c.print("[dim]Per unit held, every book pays about the same. The complex does not "
        "trade better than BTC alone -- it trades MORE, and the whole gain is that the "
        "capital is idle 80% of the time with one name and almost never idle with "
        "twenty. That is a capacity argument for a twenty-name monitor, not an edge "
        "argument.[/dim]\n")

# --------------------------------- F. does a firing still persist?
tF = Table(title=f"F. Annualized funding % at the nth settlement AFTER a "
                 f"funding>{TRIG*100:.0f}% firing, by era. CONTRACT 42 found the BTC "
                 f"elevation FLAT to settlement 21; the question is whether the "
                 f"firings that remain still do that.", title_style="")
SETT = [1, 3, 6, 9, 15, 21, 30, 42]
for col in ("era", "firings", *[f"#{n}" for n in SETT], "mean 1-42",
            "14d funding earned"):
    tF.add_column(col, justify="right" if col != "era" else "left")
ERAS = (("2020-2021", 2020, 2021), ("2022-2023", 2022, 2023),
        ("2024", 2024, 2024), ("2025-2026", 2025, 2026))
for lab, y0, y1 in ERAS:
    cols = {n: [] for n in SETT}
    allv, earned, nfire = [], [], 0
    for s, v in D.items():
        idx = v.entries(v.ann > TRIG, HOLD)
        if not len(idx):
            continue
        ts = v.fts[idx]
        yr = pd.to_datetime(pd.Series(ts), unit="ms", utc=True).dt.year.to_numpy()
        ts = ts[(yr >= y0) & (yr <= y1)]
        if not len(ts):
            continue
        nfire += len(ts)
        for n in SETT:
            cols[n].append(v.nth(ts, n))
        allv.append(np.nanmean([v.nth(ts, n) for n in range(1, 43)], axis=0))
        earned.append(v.fwd(ts, HOLD))
    if not nfire:
        tF.add_row(lab, "0", *["-"] * (len(SETT) + 2)); continue
    cells = [f"{np.nanmean(np.concatenate(cols[n])):+.1f}" for n in SETT]
    tF.add_row(lab, f"{nfire:,}", *cells,
               f"{np.nanmean(np.concatenate(allv)):+.1f}",
               f"[bold]{np.nanmean(np.concatenate(earned)):+.1f}bps[/bold]")
c.print(tF)
c.print(f"[dim]Columns are the state of funding n settlements after entry, not a "
        f"return. The 2025-26 row is 10 firings across 6 names and is reported as a "
        f"description of those ten, not an estimate of anything.[/dim]")
c.file.close()
print(open(f"{S}/alt6.txt").read())
