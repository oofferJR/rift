src = open("ko2.py").read()

# The measured book has std 344bps and a worst trade of -2910bps. At 1x notional
# that single trade is -29% of a $100k account -- an instant breach of every term
# sheet here. So the interesting range is well BELOW 1x, and a grid starting at 1x
# would have reported "every leverage breaches" and called it a result.
old = "def sweep(T, bk, gp, levs=(1, 2, 3, 5, 8, 10, 15, 20), **kw):"
new = ("LEVS = (0.1, 0.15, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5, 3.0)\n"
       "LEVS_COARSE = (0.1, 0.2, 0.3, 0.5, 1.0)\n\n\n"
       "def sweep(T, bk, gp, levs=LEVS, **kw):")
assert src.count(old) == 1
src = src.replace(old, new)

old = "def simulate(T, book, gaps, lev, n=40_000, horizon=1095, seed=0):"
new = "def simulate(T, book, gaps, lev, n=20_000, horizon=1095, seed=0):"
assert src.count(old) == 1
src = src.replace(old, new)

old = "    for L in (1, 2, 3, 5, 10):"
new = "    for L in (0.1, 0.2, 0.3, 0.5, 1.0):"
assert src.count(old) == 1
src = src.replace(old, new)

old = '''    z, _ = sweep(T, EDGES["zero edge (demeaned)"], GP)
    rt, _ = sweep(T, EDGES["retail (demeaned - 40bps rt)"], GP)'''
new = '''    z, _ = sweep(T, EDGES["zero edge (demeaned)"], GP, levs=LEVS_COARSE)
    rt, _ = sweep(T, EDGES["retail (demeaned - 40bps rt)"], GP, levs=LEVS_COARSE)'''
assert src.count(old) == 1
src = src.replace(old, new)

old = '''    sm, Lm = sweep(T, BK, GP)
    sz, Lz = sweep(T, EDGES["zero edge (demeaned)"], GP)'''
new = '''    sm, Lm = sweep(T, BK, GP, levs=LEVS_COARSE)
    sz, Lz = sweep(T, EDGES["zero edge (demeaned)"], GP, levs=LEVS_COARSE)'''
assert src.count(old) == 1
src = src.replace(old, new)

# leverage is really notional as a multiple of account equity, and below 1x the
# word misleads
src = src.replace('"leverage", "per-trade vol (% of acct)"',
                  '"notional/account", "per-trade vol (% of acct)"')
src = src.replace('t.add_row(lab, f"{L}x",', 't.add_row(lab, f"{L:g}x",')
src = src.replace('"best lev", "EV net $"', '"best size", "EV net $"')
src = src.replace('f"{T.split*100:.0f}%", rules, f"{L}x",',
                  'f"{T.split*100:.0f}%", rules, f"{L:g}x",')
src = src.replace('("ruleset", "measured: best lev", "measured EV $", "d vs as-written",\n'
                  '            "ZERO-edge: best lev", "zero-edge EV $", "d vs as-written",',
                  '("ruleset", "measured: best size", "measured EV $", "d vs as-written",\n'
                  '            "ZERO-edge: best size", "zero-edge EV $", "d vs as-written",')
src = src.replace('t3.add_row(lab, f"{Lm}x",', 't3.add_row(lab, f"{Lm:g}x",')
src = src.replace('f"[bold]{Lz}x[/bold]",', 'f"[bold]{Lz:g}x[/bold]",')
src = src.replace('"more variance than the rules allow', '"more variance than the rules allow')
# the position-cap ablation has to exceed the grid to mean anything
src = src.replace('("position cap 10x -> 40x", dict(max_lev=40.0)),', '')
open("ko2.py", "w").write(src)
print("patched")
