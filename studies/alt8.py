"""Two checks on the persistence gate before believing it, and the BTC-only case.

alt7.py found the gate improves net bps/trade monotonically in k, in all four
eras, and raises return per unit of capital held by up to 63%. Two reasons that
could be less than it looks:

  1. THE COMPARISON IS NESTED. The k=6 entries are a SUBSET of the k=1 entries,
     so comparing their confidence intervals is not a test of difference -- the
     better set is partly the same trades. The clean version is a DISJOINT split
     of the same k=1 entries: those whose elevated run went on to reach depth k,
     against those whose run died before it. Same population, same era mix, no
     overlap, and it asks the question directly: do short-lived elevations
     underperform long-lived ones?
  2. IT MIGHT ONLY WORK ON TWENTY NAMES. BTC alone has 36 entries at k=1, so a
     gate that keeps half of them leaves very little. Whether the rule survives
     on the one name someone would actually start with is a separate question
     from whether it survives pooled.

Also reports the exact entry counts behind alt7.py's 2025-26 row, because that
cell is the one most likely to be over-read: a positive number on one or two
trades is not a result.
"""
import warnings; warnings.filterwarnings("ignore")
import sys
import numpy as np, pandas as pd
from rich.console import Console
from rich.table import Table

S = "/private/tmp/claude-501/s/166282999828/scratchpad"
c = Console(width=215, file=open(f"{S}/alt8.txt", "w"))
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
    out = np.zeros(len(flag), dtype=int); n = 0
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
        self.fts = f.ts_ms.to_numpy(); self.rate = f.rate.to_numpy()
        self.ann = (f.rate * (24.0 / f.ivl_h) * 365.0).to_numpy()
        self.fcum = np.concatenate([[0.0], np.cumsum(self.rate)])
        self.flag = self.ann > TRIG
        self.depth = run_depth(self.flag)
        # Forward depth: how deep the run containing i will EVENTUALLY get,
        # counted from i. Used only to SPLIT k=1 entries into two groups for the
        # disjoint comparison -- never as an entry condition, since it is not
        # knowable at entry. That is the point of the split: it measures how much
        # of the edge sits in information the gate is a live proxy for.
        fw = np.zeros(len(self.flag), dtype=int); n = 0
        for i in range(len(self.flag) - 1, -1, -1):
            n = n + 1 if self.flag[i] else 0
            fw[i] = n
        self.ahead = fw
        self.bts, self.bbas = b.ts_ms.to_numpy(), b.basis_bps.to_numpy()
        self.years = (self.fts[-1] - self.fts[0]) / (365.25 * 86_400_000)

    def basis_at(self, ts):
        pos = np.searchsorted(self.bts, ts, side="left")
        out = np.full(len(ts), np.nan); ok = pos < len(self.bts)
        hit = np.zeros(len(ts), bool)
        hit[ok] = np.abs(self.bts[pos[ok]] - ts[ok]) <= 3_600_000
        out[hit] = self.bbas[pos[hit]]
        return out

    def fwd(self, ts, hours):
        lo = np.searchsorted(self.fts, ts, side="right")
        hi = np.searchsorted(self.fts, ts + int(hours * 3_600_000), side="right")
        return (self.fcum[hi] - self.fcum[lo]) * 1e4

    def entries(self, mask, hours):
        gap = hours * 3_600_000; keep, last = [], -10 ** 18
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


def diff_boot(a, da, b, db_, n=4000, seed=1):
    """Day-clustered bootstrap of the DIFFERENCE between two disjoint groups."""
    rng = np.random.default_rng(seed)
    out = np.empty(n)
    for name, (v, d) in (("a", (a, da)), ("b", (b, db_))):
        pass
    ga = pd.DataFrame({"v": a, "d": da}).groupby("d")["v"]
    gb = pd.DataFrame({"v": b, "d": db_}).groupby("d")["v"]
    sa, ka = ga.sum().values, ga.count().values
    sb, kb = gb.sum().values, gb.count().values
    for i in range(n):
        pa = rng.integers(0, len(sa), len(sa)); pb = rng.integers(0, len(sb), len(sb))
        out[i] = sa[pa].sum() / ka[pa].sum() - sb[pb].sum() / kb[pb].sum()
    return float(a.mean() - b.mean()), float(np.percentile(out, 2.5)), \
        float(np.percentile(out, 97.5))


# --------------------- A. the disjoint split: same entries, cut by what followed
tA = Table(title="A. DISJOINT split of the SAME k=1 entries: runs that went on to "
                 "reach depth k against runs that died before it. No overlap, same "
                 "era mix -- the clean version of alt7.py's nested ladder.",
           title_style="")
for col in ("split at k", "runs that reached it", "net bps", "runs that died first",
            "net bps ", "difference", "95% CI of the difference", "reading"):
    tA.add_column(col, justify="right" if col not in ("split at k", "reading") else "left")
for k in (2, 3, 4, 6):
    hi_n, hi_t, lo_n, lo_t = [], [], [], []
    for s, v in D.items():
        idx = v.entries(v.flag, HOLD)
        if not len(idx):
            continue
        net, f, ts = v.carry(idx, HOLD)
        ok = np.isfinite(net)
        reach = v.ahead[idx] >= k           # the run, from here, lasts >= k more
        hi_n.append(net[ok & reach]); hi_t.append(ts[ok & reach])
        lo_n.append(net[ok & ~reach]); lo_t.append(ts[ok & ~reach])
    A, At = np.concatenate(hi_n), np.concatenate(hi_t)
    B, Bt = np.concatenate(lo_n), np.concatenate(lo_t)
    d, dlo, dhi = diff_boot(A, days_of(At), B, days_of(Bt))
    tA.add_row(f"k = {k}", f"{len(A):,}", f"[bold]{A.mean():+.1f}[/bold]",
               f"{len(B):,}", f"{B.mean():+.1f}", f"[bold]{d:+.1f}[/bold]",
               f"{dlo:+.1f}..{dhi:+.1f}",
               "[green]real, CI clears zero[/green]" if dlo > 0 else
               "[yellow]CI crosses zero[/yellow]")
c.print(tA)
c.print("[dim]`ahead` looks forward and is therefore NOT tradeable -- it is used only "
        "to partition entries for this comparison. It bounds what the live gate is "
        "chasing: the gate is a causal proxy for this split, so it cannot beat it.[/dim]\n")

# ------------------------------------------- B. BTC alone, the one-name case
tB = Table(title="B. The gate on BTCUSDT alone, where there are only 36 entries to "
                 "start with", title_style="")
for col in ("gate", "entries", "funding earned", "NET bps/trade", "95% CI", "% up",
            "worst", "bps/yr collected", "mean concurrent", "bps/yr PER UNIT HELD"):
    tB.add_column(col, justify="right" if col != "gate" else "left")
v = D["BTCUSDT"]
b1 = None
for k in (1, 2, 3, 4, 6):
    idx = v.entries(v.depth >= k, HOLD)
    if len(idx) < 3:
        tB.add_row(f"k = {k}", f"{len(idx)}", *["-"] * 8); continue
    net, f, ts = v.carry(idx, HOLD)
    ok = np.isfinite(net); net, f, ts = net[ok], f[ok], ts[ok]
    m, lo, hi = boot(net, days_of(ts))
    conc = len(net) * HOLD / (v.years * 8766)
    byr = m * len(net) / v.years
    if k == 1:
        b1 = byr / conc
    tB.add_row(f"k = {k}", f"{len(net)}", f"{f.mean():+.1f}", f"[bold]{m:+.1f}[/bold]",
               f"{lo:+.1f}..{hi:+.1f}", f"{100*(net>0).mean():.0f}%",
               f"{net.min():+.0f}", f"{byr:+,.0f}", f"{conc:.2f}",
               f"[bold]{byr/conc:+,.0f}[/bold]"
               + ("" if k == 1 else f" ({byr/conc/b1-1:+.0%})"))
c.print(tB)

# --------------- C. the counts behind the 2025-26 cell, so it cannot be over-read
tC = Table(title="C. Exactly what survives in 2025-26, per gate depth. The point of "
                 "the gate here is refusal, not profit.", title_style="")
for col in ("gate", "entries kept", "names", "which", "net bps", "reportable?"):
    tC.add_column(col, justify="right" if col not in ("gate", "which", "reportable?") else "left")
for k in (1, 2, 3, 4):
    rows, names = [], []
    for s, v2 in D.items():
        idx = v2.entries(v2.depth >= k, HOLD)
        if not len(idx):
            continue
        net, f, ts = v2.carry(idx, HOLD)
        yr = pd.to_datetime(pd.Series(ts), unit="ms", utc=True).dt.year.to_numpy()
        ok = np.isfinite(net) & (yr >= 2025)
        if ok.sum():
            rows.append(net[ok]); names += [s] * int(ok.sum())
    if not rows:
        tC.add_row(f"k = {k}", "0", "0", "[dim]gate refused to trade[/dim]", "-",
                   "[green]yes: no trade is the finding[/green]"); continue
    A = np.concatenate(rows)
    tC.add_row(f"k = {k}", f"{len(A)}", f"{len(set(names))}",
               ", ".join(sorted(set(names))), f"{A.mean():+.1f}",
               "[green]yes[/green]" if len(A) >= 10 else
               "[red]no -- too few trades to mean anything[/red]")
c.print(tC)
c.file.close()
print(open(f"{S}/alt8.txt").read())
