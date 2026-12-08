"""Console tearsheet. Leads with dollars, and refuses to hide the caveats.

Design rule: anything that would let a reader quote a flattering number without
its qualifier gets printed next to that qualifier, or not printed at all. The
fidelity tier, the fill-model bracket and the sign-divergence warning are not
footnotes here — they are in the header.
"""
from __future__ import annotations

import pandas as pd
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

console = Console(force_terminal=True, legacy_windows=False, width=150)


def _tbl(title: str, df: pd.DataFrame, max_rows: int = 24) -> Table:
    t = Table(title=title, header_style="bold", title_justify="left")
    if df is None or df.empty:
        t.add_column("(empty)")
        return t
    for c in df.columns:
        t.add_column(str(c), justify="right" if df[c].dtype.kind in "fiu" else "left")
    for r in df.head(max_rows).itertuples(index=False):
        t.add_row(*[f"{v:,.3f}" if isinstance(v, float) else str(v) for v in r])
    return t


def print_result(res, title: str = "rift backtest") -> None:
    m = res.metrics
    cfg = res.config
    if not m or m.get("n_attempts", 0) == 0:
        console.print(Panel(f"[bold]{title}[/bold]\nNo attempts. "
                            + " ".join(res.notes), border_style="yellow"))
        return

    head = (
        f"[bold]{title}[/bold]\n"
        f"fidelity [bold]{res.fidelity.value}[/bold]   "
        f"fill model [bold]{m.get('fill_model', '?')}[/bold]   "
        f"fee tier [bold]{cfg.get('fee_tier')}[/bold]   "
        f"latency [bold]{m.get('latency_ms_mean', 0):.0f}ms[/bold]\n\n"
        f"P&L [bold]${m.get('total_usd', 0):+,.0f}[/bold]   "
        f"maxDD ${m.get('max_drawdown_usd', 0):,.0f}   "
        f"attempts {m.get('n_attempts', 0):,}   "
        f"filled {m.get('fill_rate_pct', 0):.1f}%   "
        f"legged {m.get('legged_pct', 0):.1f}%\n"
        f"per attempt [bold]{m.get('mean_realized_bps', 0):+.2f}bps[/bold] "
        f"(median {m.get('median_realized_bps', 0):+.2f}, "
        f"win {m.get('win_rate_pct', 0):.1f}%, "
        f"worst {m.get('worst_bps', 0):.1f}, t={m.get('t_stat', 0):.2f})"
    )
    console.print(Panel(head, border_style="cyan"))

    if m.get("sign_divergence"):
        console.print(Panel(
            f"[bold]SIGN DIVERGENCE[/bold]: mean edge is "
            f"{m['mean_realized_bps']:+.2f}bps but the dollar total is "
            f"${m['total_usd']:+,.0f}.\nCompleted arbs average "
            f"${m.get('mean_notional_completed', 0):,.0f} of notional against "
            f"${m.get('mean_notional_legged', 0):,.0f} on legged attempts "
            f"({m.get('size_asymmetry', 0):.2f}x).\nWins are smaller than losses "
            f"because a completed arb needs liquidity on BOTH legs while a legged\n"
            f"position needed only one. The bps figure is not the result here — "
            f"the dollars are.", border_style="red", title="read this"))

    if res.fidelity.value.startswith("candle"):
        console.print(Panel(
            "Candle fidelity: a 1-minute bar cannot show that two venues were "
            "simultaneously executable.\nEvery number above is an UPPER BOUND, "
            "not a P&L.", border_style="yellow"))

    console.print(_tbl("bps attribution per attempt", res.attribution))
    if not res.decay.empty:
        cols = [c for c in ("offset_ms", "median_gross_bps", "median_net_bps",
                            "pct_still_positive", "n") if c in res.decay.columns]
        console.print(_tbl("decay from episode peak (latency budget)",
                           res.decay[cols]))
        console.print(f"  gross dislocation half-life: "
                      f"[bold]{m.get('gross_half_life_ms', float('nan'))/1000:.2f}s[/bold] "
                      f"(fit r2={m.get('gross_half_life_r2', 0):.3f})")
    if not res.staleness.empty:
        console.print(_tbl("venue staleness (gaps against stale quotes are fiction)",
                           res.staleness))
    if not res.episodes.empty:
        e = res.episodes
        console.print(f"  episodes {len(e):,}   duration ms: "
                      f"p50={e.duration_ms.median():.0f} "
                      f"p90={e.duration_ms.quantile(.9):.0f}   "
                      f"peak net bps: p50={e.peak_net_bps.median():.1f} "
                      f"p90={e.peak_net_bps.quantile(.9):.1f}")
    if res.inventory.rebalances:
        console.print(f"  rebalances {res.inventory.rebalances} "
                      f"(${res.inventory.rebalance_cost_usd:,.0f})   "
                      f"blocked {res.inventory.blocked_count}")
    for n in res.notes:
        console.print(f"  [yellow]note[/yellow] {n}")


def print_sweep(df: pd.DataFrame, title: str) -> None:
    console.print(_tbl(title, df, max_rows=40))
