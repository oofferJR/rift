"""Does gating on PERSISTENCE beat entering on the level alone?

CONTRACT 43 found the firings left in 2025-26 are spikes: funding crosses 30%
annualized and is back to zero by the next settlement, where a 2021 firing stayed
elevated for six weeks. That suggests a rule -- wait for the elevation to survive
a few settlements before committing -- and the honest way to test a rule invented
from a dead era is to run it on the live one, where it has something to lose.

THE GATE. Let r[i] be the number of consecutive settlements up to and including i
with `funding_ann > 30%`. Entering at `r >= k` means entering no earlier than the
kth settlement of an elevated run. k = 1 is exactly CONTRACT 43's rule, so the
ladder is a strict generalisation and the k = 1 row must reproduce it.

NO LOOK-AHEAD, and it is worth being explicit about why, because a persistence
rule is the kind that smuggles it in. r[i] is built only from settlements at or
before i, all of them realized and published at i. Forward funding still sums
settlements strictly after entry. The gate costs real money precisely because it
cannot see forward: it gives up the first k-1 settlements of the richest part of
the episode, which on the 2020-21 path was +60.7% annualized at settlement #1
falling to +39.8% by #42. That is the trade being priced here, and the reason the
answer is not obviously yes.

Entries are declustered by the full hold AFTER gating, so no two positions in one
name coexist; the bootstrap clusters by day. Same 5.4bps pair round trip,
1.096bps/day forgone risk-free, 30-day listing burn-in, per-settlement
annualization by each row's own interval.
"""
import warnings; warnings.filterwarnings("ignore")
import sys
import numpy as np, pandas as pd
from rich.console import Console
from rich.table import Table

S = "/private/tmp/claude-501/s/166282999828/scratchpad"
c = Console(width=225, file=open(f"{S}/alt7.txt", "w"))
PAIR_FEES, RF_BPS_DAY = 5.4, 0.04 / 365.0 * 1e4
BURN_DAYS, TRIG, HOLD = 30, 0.30, 336

fund = pd.read_parquet(f"{S}/alt_funding.parquet")
bas = pd.read_parquet(f"{S}/alt_basis.parquet")
SYMS = [s for s in ["BTCUSDT", "ETHUSDT", "BNBUSDT", "SOLUSDT", "XRPUSDT",
                    "ADAUSDT", "DOGEUSDT", "AVAXUSDT", "LINKUSDT", "DOTUSDT",
                    "LTCUSDT", "ATOMUSDT", "NEARUSDT", "APTUSDT", "ARBUSDT",
                    "OPUSDT", "SUIUSDT", "INJUSDT", "TIAUSDT", "FILUSDT"]
        if s in set(fund.sym) and s in set(bas.sym)]


def run_depth(flag):
    """r[i] = length of the run of True ending at i; 0 where flag is False."""
    out = np.zeros(len(flag), dtype=int)
    n = 0
    for i, v in enumerate(flag):
        n = n + 1 if v else 0
        out[i] = n
    return out


class Sym:
    def __init__(self, s):
        f = fund[fund.sym == s].sort_values("ts_ms").reset_index(drop=True)
        b = bas[bas.sym == s].sort_values("ts_ms").reset_index(drop=True)
        start = b.ts_ms.iloc[0] + BURN_DAYS * 86_400_000
        f = f[(f.ts_ms >= start) & (f.ts_ms <= b.ts_ms.iloc[-1])].reset_index(drop=True)
        self.s = s
        self.fts, self.rate = f.ts_ms.to_numpy(), f.rate.to_numpy()
        self.ann = (f.rate * (24.0 / f.ivl_h) * 365.0).to_numpy()
        self.fcum = np.concatenate([[0.0], np.cumsum(self.rate)])
        self.depth = run_depth(self.ann > TRIG)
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

    def back(self, idx, k):
        """Funding over the k-1 settlements the gate waits through, in bps.

        This is what the rule forgoes, and it is only computable looking back
        from entry, so it is a cost report rather than part of any P&L."""
        lo = np.maximum(idx - (k - 1), 0)
        return (self.fcum[idx] - self.fcum[lo]) * 1e4

    def entries(self, mask, hours):
        gap = hours * 3_600_000
        keep, last = [], -10 ** 18
        for i in np.flatnonzero(mask):
            if self.fts[i] - last >= gap:
                keep.append(i); last = self.fts[i]
        return np.array(keep, dtype=int)

    def carry(self, idx, hours):
        ts = self.fts[idx]
        f = self.fwd(ts, hours)
        db = self.basis_at(ts + int(hours * 3_600_000)) - self.basis_at(ts)
        return f - db - PAIR_FEES - RF_BPS_DAY * hours / 24.0, f, ts


D = {s: Sym(s) for s in SYMS}
D = {s: v for s, v in D.items() if len(v.fts) > 200}
SPAN_H = max(v.years for v in D.values()) * 8766


def boot(v, days, n=4000, seed=0):
    v, days = np.asarray(v, float), np.asarray(days)
    ok = np.isfinite(v); v, days = v[ok], days[ok]
    if len(v) < 3:
        return (float(v.mean()) if len(v) else np.nan), np.nan, np.nan
    g = pd.DataFrame({"v": v, "d": days}).groupby("d")["v"]
    s_, k = g.sum().values, g.count().values
    rng = np.random.default_rng(seed)
    pick = rng.integers(0, len(s_), size=(n, len(s_)))
    m = s_[pick].sum(1) / k[pick].sum(1)
    return float(v.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def days_of(ts):
    return pd.to_datetime(pd.Series(ts), unit="ms", utc=True).dt.date.astype(str).to_numpy()


def yrs_of(ts):
    return pd.to_datetime(pd.Series(ts), unit="ms", utc=True).dt.year.to_numpy()


def book(k, y0=None, y1=None):
    """Pooled complex at gate depth k, optionally restricted to an era."""
    net, fnd, ts, back, names = [], [], [], [], set()
    for s, v in D.items():
        idx = v.entries(v.depth >= k, HOLD)
        if not len(idx):
            continue
        n_, f_, t_ = v.carry(idx, HOLD)
        b_ = v.back(idx, k)
        ok = np.isfinite(n_)
        if y0 is not None:
            yr = yrs_of(t_)
            ok &= (yr >= y0) & (yr <= y1)
        if ok.sum():
            net.append(n_[ok]); fnd.append(f_[ok]); ts.append(t_[ok])
            back.append(b_[ok]); names.add(s)
    if not net:
        return None
    return (np.concatenate(net), np.concatenate(fnd), np.concatenate(ts),
            np.concatenate(back), names)


# ------------------------------------- A. how long do elevated runs actually last?
tA = Table(title="A. Length of elevated runs (consecutive settlements with "
                 f"funding_ann > {TRIG*100:.0f}%), pooled across 20 names by era. "
                 "The gate can only work if runs are long where the money is.",
           title_style="")
for col in ("era", "runs", "median length", "mean length", "% of runs lasting 1 "
            "settlement", "% lasting >= 3", "% lasting >= 6", "longest run"):
    tA.add_column(col, justify="right" if col != "era" else "left")
ERAS = (("2020-2021", 2020, 2021), ("2022-2023", 2022, 2023),
        ("2024", 2024, 2024), ("2025-2026", 2025, 2026))
for lab, y0, y1 in ERAS:
    lens = []
    for s, v in D.items():
        yr = yrs_of(v.fts)
        flag = (v.ann > TRIG) & (yr >= y0) & (yr <= y1)
        d = run_depth(flag)
        # A run's length is its depth at the last settlement before it resets.
        ends = np.flatnonzero(d > 0)
        ends = ends[(ends == len(d) - 1) | (np.append(d[1:], 0)[ends] == 0)]
        lens.extend(d[ends].tolist())
    if not lens:
        tA.add_row(lab, "0", *["-"] * 6); continue
    L = np.array(lens)
    tA.add_row(lab, f"{len(L):,}", f"{np.median(L):.0f}", f"{L.mean():.1f}",
               f"{100*(L==1).mean():.0f}%", f"{100*(L>=3).mean():.0f}%",
               f"{100*(L>=6).mean():.0f}%", f"{L.max()}")
c.print(tA)

# ------------------------------------------------- B. the ladder, whole sample
tB = Table(title=f"B. The persistence gate on the pooled complex, {HOLD}h hold, "
                 "whole sample. k = enter no earlier than the kth consecutive "
                 "elevated settlement; k=1 reproduces CONTRACT 43.", title_style="")
for col in ("gate", "entries", "names", "funding earned", "NET bps/trade", "95% CI",
            "% up", "worst", "bps/yr collected", "mean concurrent",
            "bps/yr PER UNIT HELD", "funding given up waiting"):
    tB.add_column(col, justify="right" if col != "gate" else "left")
base = None
for k in (1, 2, 3, 4, 6, 9):
    r = book(k)
    if r is None:
        tB.add_row(f"k = {k}", "0", *["-"] * 10); continue
    net, fnd, ts, back, names = r
    m, lo, hi = boot(net, days_of(ts))
    conc = len(net) * HOLD / SPAN_H
    byr = m * len(net) / (SPAN_H / 8766)
    if k == 1:
        base = byr / conc
    tB.add_row(f"k = {k}", f"{len(net):,}", f"{len(names)}", f"{fnd.mean():+.1f}",
               f"[bold]{m:+.1f}[/bold]", f"{lo:+.1f}..{hi:+.1f}",
               f"{100*(net>0).mean():.0f}%", f"{net.min():+.0f}", f"{byr:+,.0f}",
               f"{conc:.2f}",
               f"[bold]{byr/conc:+,.0f}[/bold]"
               + ("" if k == 1 else f" ({byr/conc/base-1:+.0%})"),
               f"{back.mean():+.1f}" if k > 1 else "-")
c.print(tB)

# --------------------------------------- C. the decisive view: does it help WHEN IT MATTERED
tC = Table(title="C. The same ladder per era. A rule invented from the dead era has "
                 "to earn its keep in the live one.", title_style="")
for col in ("era", *[f"k={k}" for k in (1, 2, 3, 4, 6)], "best k",
            "net at best k vs k=1"):
    tC.add_column(col, justify="right" if col != "era" else "left")
for lab, y0, y1 in ERAS:
    cells, vals = [], {}
    for k in (1, 2, 3, 4, 6):
        r = book(k, y0, y1)
        if r is None or len(r[0]) < 3:
            cells.append("[dim]none[/dim]" if r is None else f"{r[0].mean():+.0f}*")
            if r is not None:
                vals[k] = (r[0].mean(), len(r[0]))
            continue
        net = r[0]
        vals[k] = (net.mean(), len(net))
        cells.append(f"{net.mean():+.0f} [dim]({len(net)})[/dim]")
    if not vals:
        tC.add_row(lab, *cells, "-", "-"); continue
    bk = max(vals, key=lambda k: vals[k][0])
    d = vals[bk][0] - vals[1][0] if 1 in vals else np.nan
    tC.add_row(lab, *cells, f"k = {bk}",
               f"{d:+.0f}bps" if d == d else "-")
c.print(tC)
c.print("[dim]Cells are NET bps per trade with the entry count in brackets. A cell "
        "marked * has fewer than 3 entries and no CI is computable; 'none' means the "
        "gate refused to trade at all, which for the 2025-26 row is the intended "
        "behaviour rather than a gap in the data.[/dim]\n")

# ------------------------------- D. what the gate buys and what it costs, priced
tD = Table(title="D. What waiting buys and what it costs, per trade, whole sample",
           title_style="")
for col in ("gate", "funding given up while waiting", "funding collected after entry",
            "total funding over the episode", "NET bps/trade", "entries kept",
            "verdict"):
    tD.add_column(col, justify="right" if col not in ("gate", "verdict") else "left")
n1 = len(book(1)[0])
for k in (1, 2, 3, 4, 6):
    r = book(k)
    if r is None:
        continue
    net, fnd, ts, back, _ = r
    tD.add_row(f"k = {k}", f"{back.mean():+.1f}" if k > 1 else "0.0",
               f"{fnd.mean():+.1f}", f"{back.mean()+fnd.mean():+.1f}",
               f"{net.mean():+.1f}", f"{100*len(net)/n1:.0f}%",
               "baseline" if k == 1 else
               ("[green]better per trade[/green]" if net.mean() > book(1)[0].mean()
                else "[red]worse per trade[/red]"))
c.print(tD)
c.file.close()
print(open(f"{S}/alt7.txt").read())
