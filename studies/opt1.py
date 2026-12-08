"""Does the 1.69-point BTC/ETH vol convergence survive real bid-ask?

CONTRACT 38 found the ETH-minus-BTC implied vol spread mean-reverts: at a
z-score above +1.5 it narrows 1.69 vol points over five days, 69% of the time.
That number is measured on DVOL, which is an index -- nobody trades it. The
trade is a short BTC straddle against a long ETH straddle, and the question that
decides everything is whether crossing four bid-asks costs more than 1.69 points.

Deribit quotes `bid_iv` and `ask_iv` directly, in annualised vol points, which is
the same unit as the edge. So this is a direct comparison rather than a
conversion.

Only ATM strikes on liquid monthly expiries are used. A far-OTM instrument
quotes bid_iv 0.0 against ask_iv 873 -- there is no bid at all -- and averaging
that into a spread estimate would produce a number describing nothing.
"""
import warnings; warnings.filterwarnings("ignore")
import time, httpx, numpy as np, pandas as pd
from rich.console import Console
from rich.table import Table

S = "/private/tmp/claude-501/s/166282999828/scratchpad"
B = "https://www.deribit.com/api/v2/public"
c = Console(width=175, file=open(f"{S}/opt1.txt", "w"))
cl = httpx.Client(timeout=45.0)


def chain(cur):
    d = get("get_instruments", {"currency": cur, "kind": "option",
                                "expired": "false"})
    df = pd.DataFrame(d)
    df["exp"] = pd.to_datetime(df.expiration_timestamp, unit="ms", utc=True)
    df["dte"] = (df.exp - pd.Timestamp.utcnow()).dt.total_seconds() / 86400
    return df


def get(path, params, tries=6):
    """Deribit rate-limits the public endpoints; a bare call fails intermittently."""
    for a in range(tries):
        try:
            j = cl.get(f"{B}/{path}", params=params).json()
            if "result" in j:
                return j["result"]
        except Exception:
            pass
        time.sleep(0.5 * (a + 1))
    raise RuntimeError(f"{path} {params} failed after {tries}")


def book(name):
    return get("get_order_book", {"instrument_name": name, "depth": 1})


rows = []
for cur in ("BTC", "ETH"):
    df = chain(cur)
    spot = float(get("get_index_price",
                     {"index_name": f"{cur.lower()}_usd"})["index_price"])
    # Liquid monthlies bracketing the 30-day horizon DVOL describes.
    for target in (18, 53):
        pick = df.iloc[(df.dte - target).abs().argsort()[:1]]
        exp = pick.exp.iloc[0]
        sub = df[df.exp == exp].copy()
        sub["kdist"] = (sub.strike.astype(float) - spot).abs()
        k = float(sub.sort_values("kdist").strike.iloc[0])
        for opt in ("C", "P"):
            nm = sub[(sub.strike.astype(float) == k) &
                     (sub.option_type == ("call" if opt == "C" else "put"))]
            if not len(nm):
                continue
            j = book(nm.instrument_name.iloc[0])
            bid_iv, ask_iv = j.get("bid_iv") or 0.0, j.get("ask_iv") or 0.0
            rows.append(dict(cur=cur, dte=round(float(sub.dte.iloc[0]), 1),
                             expiry=f"{exp:%Y-%m-%d}", strike=k, leg=opt,
                             spot=spot, bid_iv=bid_iv, ask_iv=ask_iv,
                             mid_iv=(bid_iv + ask_iv) / 2 if bid_iv else np.nan,
                             half_pts=(ask_iv - bid_iv) / 2 if bid_iv else np.nan,
                             bid=j.get("best_bid_price"), ask=j.get("best_ask_price"),
                             instrument=nm.instrument_name.iloc[0]))
            time.sleep(0.1)

R = pd.DataFrame(rows)
R.to_csv(f"{S}/opt_chain.csv", index=False)

t = Table(title="ATM option quotes, live, bid/ask in annualised vol points",
          title_style="")
for col in ("instrument", "dte", "spot", "strike", "bid IV", "ask IV", "mid IV",
            "half-spread pts", "spread % of mid"):
    t.add_column(col, justify="right" if col != "instrument" else "left")
for _, r in R.iterrows():
    t.add_row(r.instrument, f"{r.dte:.1f}", f"{r.spot:,.0f}", f"{r.strike:,.0f}",
              f"{r.bid_iv:.1f}", f"{r.ask_iv:.1f}",
              f"{r.mid_iv:.1f}" if r.mid_iv == r.mid_iv else "no bid",
              f"{r.half_pts:.2f}" if r.half_pts == r.half_pts else "-",
              f"{r.half_pts*2/r.mid_iv*100:.1f}%" if r.mid_iv == r.mid_iv else "-")
c.print(t)

# Straddle = call + put at the same strike. Vol spread = short BTC, long ETH.
t2 = Table(title="Cost of the BTC/ETH vol spread vs the 1.69pt edge",
           title_style="")
for col in ("expiry bucket", "BTC straddle half-spread", "ETH straddle half-spread",
            "ENTRY cost", "ROUND TRIP cost", "edge at z>1.5", "verdict"):
    t2.add_column(col, justify="right" if col not in ("expiry bucket", "verdict") else "left")
EDGE = 1.69
for dte_b in sorted(R.dte.round(0).unique()):
    g = R[R.dte.round(0) == dte_b]
    hb = g[g.cur == "BTC"].half_pts.mean()
    he = g[g.cur == "ETH"].half_pts.mean()
    if not (hb == hb and he == he):
        continue
    entry = hb + he            # cross one half-spread on each leg
    rt = 2 * entry             # and again to get out
    ok = rt < EDGE
    t2.add_row(f"~{int(dte_b)}d", f"{hb:.2f}", f"{he:.2f}", f"{entry:.2f}",
               f"[{'green' if ok else 'red'}]{rt:.2f}[/]", f"{EDGE:.2f}",
               "[green]edge survives[/green]" if ok
               else f"[red]costs {rt/EDGE:.1f}x the edge[/red]")
c.print(t2)

# Is the trade even live right now?
iv_now = {}
for cur in ("BTC", "ETH"):
    j = get("get_volatility_index_data",
            {"currency": cur,
             "start_timestamp": int((time.time() - 90 * 86400) * 1000),
             "end_timestamp": int(time.time() * 1000),
             "resolution": "1D"})["data"]
    iv_now[cur] = pd.DataFrame(j, columns=["ts", "o", "h", "l", "iv"])
sp = iv_now["ETH"].iv.values - iv_now["BTC"].iv.values
z = (sp[-1] - sp[-60:].mean()) / sp[-60:].std()
c.print(f"\n[bold]Right now[/bold]: BTC DVOL {iv_now['BTC'].iv.iloc[-1]:.1f}, "
        f"ETH DVOL {iv_now['ETH'].iv.iloc[-1]:.1f}, spread "
        f"{sp[-1]:+.1f}pts, 60-day z = [bold]{z:+.2f}[/bold] "
        f"-- {'a signal' if abs(z) >= 1.5 else 'no signal (needs |z| >= 1.5)'}")
c.file.close()
cl.close()
print(open(f"{S}/opt1.txt").read())
