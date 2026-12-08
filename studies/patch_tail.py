p = "data/aave.py"
s = open(p).read()

old = '''    if not frames:
        return pd.Series(dtype=float)
    out = (pd.concat(frames, ignore_index=True)
             .dropna().drop_duplicates("day").sort_values("day"))'''
new = '''    # The monthly archive only publishes a month once it is over, so it always
    # lags by up to ~5 weeks. On this four-year Aave pull that missing tail was
    # 43% of all 2026 events -- the single year the decay question turns on --
    # and every one of them would have come back with no USD price at all. The
    # daily files cover the gap, so fetch them for whatever the monthly files
    # did not reach.
    last = max((f["day"].max() for f in frames if len(f)), default=None)
    if last is not None:
        start = pd.Timestamp(last, tz="UTC") + pd.Timedelta(days=1)
        with httpx.Client(timeout=120.0, follow_redirects=True) as c:
            for day in pd.date_range(start, pd.Timestamp.utcnow().normalize(),
                                     freq="D", tz="UTC"):
                url = (f"https://data.binance.vision/data/spot/daily/klines/"
                       f"{symbol}/1d/{symbol}-1d-{day:%Y-%m-%d}.zip")
                try:
                    r = c.get(url)
                    if r.status_code != 200:
                        continue
                    with zipfile.ZipFile(io.BytesIO(r.content)) as z:
                        n = next(x for x in z.namelist() if x.endswith(".csv"))
                        with z.open(n) as fh:
                            head = fh.read(64).decode("utf-8", "replace").lstrip()
                        cols = ["open_time", "open", "high", "low", "close",
                                "volume", "close_time", "qv", "n", "tbb",
                                "tbq", "ignore"]
                        with z.open(n) as fh:
                            d = (pd.read_csv(fh, header=None, names=cols)
                                 if head[:1].isdigit() else pd.read_csv(fh))
                    frames.append(_klines_days(d))
                except Exception:
                    continue
    if not frames:
        return pd.Series(dtype=float)
    out = (pd.concat(frames, ignore_index=True)
             .dropna().drop_duplicates("day").sort_values("day"))'''
assert old in s, "tail anchor not found"
s = s.replace(old, new, 1)

# Report a trailing gap too, not only holes inside the span.
old_warn = '''    span = pd.to_datetime(out["day"])
    missing = (pd.period_range(span.min(), span.max(), freq="M")
                 .difference(span.dt.to_period("M").unique()))
    if len(missing):
        logger.warning(f"{symbol}: no daily closes for {len(missing)} month(s): "
                       f"{[str(m) for m in missing[:6]]}")'''
new_warn = '''    span = pd.to_datetime(out["day"])
    # Measured against TODAY, not against the series' own end: a series that
    # simply stops short looks perfectly continuous when you only check for
    # holes between its own first and last day.
    missing = (pd.period_range(span.min(), pd.Timestamp.utcnow(), freq="M")
                 .difference(span.dt.to_period("M").unique()))
    if len(missing):
        logger.warning(f"{symbol}: no daily closes for {len(missing)} month(s): "
                       f"{[str(m) for m in missing[:6]]}")
    gap = (pd.Timestamp.utcnow().normalize().tz_localize(None)
           - span.max().tz_localize(None)).days
    if gap > 2:
        logger.warning(f"{symbol}: daily closes stop {gap} days short of today "
                       f"(last {span.max():%Y-%m-%d})")'''
assert old_warn in s, "warn anchor not found"
s = s.replace(old_warn, new_warn, 1)
open(p, "w").write(s)
print("patched")
