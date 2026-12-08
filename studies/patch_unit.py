p = "data/aave.py"
s = open(p).read()

# 1. Convert open_time to a day string per MONTH FILE, before concatenation.
old_loop = '''                    with z.open(n) as fh:
                        d = (pd.read_csv(fh, header=None, names=cols)
                             if head[:1].isdigit() else pd.read_csv(fh))
                frames.append(d)'''
new_loop = '''                    with z.open(n) as fh:
                        d = (pd.read_csv(fh, header=None, names=cols)
                             if head[:1].isdigit() else pd.read_csv(fh))
                frames.append(_klines_days(d))'''
assert old_loop in s, "loop anchor not found"
s = s.replace(old_loop, new_loop, 1)

old_tail = '''    d = pd.concat(frames, ignore_index=True)
    ot = pd.to_numeric(d["open_time"], errors="coerce")
    unit = "us" if ot.max() > 1e15 else "ms"
    out = pd.DataFrame({
        "day": pd.to_datetime(ot, unit=unit, utc=True).dt.date.astype(str),
        "close": pd.to_numeric(d["close"], errors="coerce"),
    }).dropna().drop_duplicates("day")
    out.to_parquet(cp, index=False)
    return out.set_index("day")["close"]'''
new_tail = '''    out = (pd.concat(frames, ignore_index=True)
             .dropna().drop_duplicates("day").sort_values("day"))
    # A gap here means a month failed to download, and every event in it would
    # silently lose its USD leg, so say so rather than returning a short series
    # that looks complete.
    span = pd.to_datetime(out["day"])
    missing = (pd.period_range(span.min(), span.max(), freq="M")
                 .difference(span.dt.to_period("M").unique()))
    if len(missing):
        logger.warning(f"{symbol}: no daily closes for {len(missing)} month(s): "
                       f"{[str(m) for m in missing[:6]]}")
    out.to_parquet(cp, index=False)
    return out.set_index("day")["close"]'''
assert old_tail in s, "tail anchor not found"
s = s.replace(old_tail, new_tail, 1)

# 2. The per-file converter, with the reason it has to be per file.
helper = '''def _klines_days(d: pd.DataFrame) -> pd.DataFrame:
    """`day`/`close` from one monthly klines file, with the unit read PER FILE.

    Binance switched `open_time` in these files from milliseconds to
    microseconds partway through 2025, and the two are only distinguishable by
    magnitude. Sniffing the unit once over the whole concatenated history
    therefore reads it off whichever months happen to be present: with any
    microsecond month in the frame the max exceeds 1e15, so EVERY row is parsed
    as microseconds, and the millisecond months land in January 1970.

    That is not a visible failure. The series still returns, still has a
    plausible length, and still covers today -- it has merely thrown two and a
    half years of history into 1970, where no event date can join to it. On the
    four-year Aave pull that emptied `eth_px` for 2023 and 2024, which made gas
    cost exactly $0 in those years, which made the earliest liquidators look
    like they ran at a 100% margin and made it look as though competition
    arrived in 2025. The decay conclusion would have been an artifact of a
    timestamp unit.

    Each file is self-consistent, so the unit is sniffed per file.
    """
    ot = pd.to_numeric(d["open_time"], errors="coerce")
    # Epoch ms for any plausible date is ~1e12-1e13; us is ~1e15-1e16. A
    # threshold of 1e14 sits in the empty space between them.
    unit = "us" if ot.dropna().median() > 1e14 else "ms"
    return pd.DataFrame({
        "day": pd.to_datetime(ot, unit=unit, utc=True).dt.date.astype(str),
        "close": pd.to_numeric(d["close"], errors="coerce"),
    })


'''
anchor = "def _binance_daily_close(symbol: str) -> pd.Series:"
assert anchor in s, "function anchor not found"
s = s.replace(anchor, helper + anchor, 1)
open(p, "w").write(s)
print("patched")
