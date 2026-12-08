import re, io
src = open("ko1.py").read()

# Part A is a 113MB parquet and a 12M-row groupby; cache it so part B can be
# re-run without paying for it again.
old_a = 'p = pd.read_parquet(f"{S}/br_panel.parquet").sort_values(["sym", "ts_ms"])'
new_a = '''import os
CACHE = f"{S}/ko_book.npy"
if os.path.exists(CACHE):
    books = {k: pd.Series(v["net"], index=pd.to_datetime(v["dt"], utc=True))
             for k, v in np.load(CACHE, allow_pickle=True).item().items()}
    YRS = float(open(f"{S}/ko_yrs.txt").read())
    d = None
else:
    p = pd.read_parquet(f"{S}/br_panel.parquet").sort_values(["sym", "ts_ms"])'''
assert src.count(old_a) == 1
src = src.replace(old_a, new_a)

# indent the rest of part A into the else-branch, up to the books dict
start = src.index(new_a) + len(new_a)
end = src.index('t = Table(title="A. The measured reversal book')
body = src[start:end]
body = "\n".join(("    " + ln if ln.strip() else ln) for ln in body.split("\n"))
src = src[:start] + body + src[end:]

# save/caching lines after the table
old_s = '''np.save(f"{S}/ko_book.npy", {k: v.values for k, v in books.items()}, allow_pickle=True)
pd.Series({k: float(pd.Series(v.index).diff().dt.total_seconds().median()/86400)
           for k, v in books.items()}).to_csv(f"{S}/ko_gaps.csv")'''
new_s = '''if d is not None:
    np.save(CACHE, {k: {"net": v.values, "dt": v.index.values}
                    for k, v in books.items()}, allow_pickle=True)
    open(f"{S}/ko_yrs.txt", "w").write(str(YRS))
    pd.Series({k: float(pd.Series(v.index).diff().dt.total_seconds().median()/86400)
               for k, v in books.items()}).to_csv(f"{S}/ko_gaps.csv")'''
assert src.count(old_s) == 1
src = src.replace(old_s, new_s)

# the provenance line reads `d`, which is None on the cached path
old_p = '''c.print(f"[dim]{d.dt.min():%Y-%m} -> {d.dt.max():%Y-%m} ({YRS:.1f}y), {d.sym.nunique()} perps. "'''
new_p = '''c.print(f"[dim]{YRS:.1f} years of 5-minute bars, 20 perps. "'''
assert src.count(old_p) == 1
src = src.replace(old_p, new_p)

# ---- the real fix: the chunked MC allocated a (chunk x paths) grid, which is
# gigabytes at 40k paths. Step one at a time and COMPACT onto survivors instead,
# so the work shrinks as paths die rather than staying rectangular.
old_fn = src[src.index("def trail_mc("):src.index("def analytic(")]
new_fn = '''def trail_mc(mu, sg, D, n=20_000, max_steps=150_000, seed=0):
    """Total gain before a trailing drawdown of D, Gaussian steps per unit time.

    One step at a time over a COMPACTED array of survivors. The chunked version
    of this held a (steps x paths) grid and wanted gigabytes; here the array
    shrinks as paths breach, so the cost tracks sum_t n_alive(t) rather than
    n x max_steps.
    """
    rng = np.random.default_rng(seed)
    eq = np.zeros(n); hwm = np.zeros(n)
    idx = np.arange(n)                  # which original path each slot is
    out_hwm = np.zeros(n); out_day = np.full(n, max_steps, np.int64)
    for s in range(max_steps):
        if idx.size == 0:
            break
        eq += rng.normal(mu, sg, size=idx.size)
        np.maximum(hwm, eq, out=hwm)
        br = (hwm - eq) >= D
        if br.any():
            out_hwm[idx[br]] = hwm[br]
            out_day[idx[br]] = s + 1
            keep = ~br
            idx, eq, hwm = idx[keep], eq[keep], hwm[keep]
    if idx.size:                        # censored: bank what they had reached
        out_hwm[idx] = hwm
    return out_hwm, out_day, np.isin(np.arange(n), idx)


'''
src = src.replace(old_fn, new_fn)

# exponents beyond ~|4| make the MC useless (a +20 exponent never breaches inside
# any horizon), so validate where MC is feasible and let the closed form carry the
# rest -- part C is analytic anyway.
old_grid = '''for mu, sg in ((0.0, 100.0), (0.0, 300.0), (0.0, 1000.0),
               (+2.0, 100.0), (+10.0, 100.0), (-2.0, 100.0), (-10.0, 100.0),
               (-10.0, 300.0)):'''
new_grid = '''for mu, sg in ((0.0, 1000.0), (0.0, 300.0), (0.0, 100.0),
               (+5.0, 300.0), (+15.0, 300.0),
               (-5.0, 300.0), (-15.0, 300.0), (-5.0, 100.0)):'''
assert src.count(old_grid) == 1
src = src.replace(old_grid, new_grid)
open("ko1.py", "w").write(src)
print("patched ok")
