"""rift CLI.

    python -m cli validate                    engine self-check on synthetic data
    python -m cli vol        --days 30        fit + rank volatility models
    python -m cli study      --day 2026-12-03 full backtest on one real day
    python -m cli latency    --day ...        the latency sweep (main deliverable)
    python -m cli fees       --day ...        same data, every fee tier
    python -m cli regime     --day ...        is edge really concentrated in stress?
    python -m cli viability  --day ...        RUN THIS FIRST: does the spread ever
                                             clear your fee tier's cost floor?

Venue defaults are binance/bybit/okx, not binance/coinbase, and that is
deliberate — see data/sources.py for why Coinbase cannot be studied honestly on
free data.
"""
from __future__ import annotations

import argparse
from datetime import date, datetime, timedelta

import pandas as pd

from core.config import Config, ensure_dirs
from core.schemas import LatencyProfile
from backtest.engine import (fee_tier_sweep, latency_sweep, regime_sweep,
                             run_backtest)
from backtest.tearsheet import console, print_result, print_sweep
from backtest import walkforward
from data.sources import (load_binance_trades, load_bybit_trades,
                          load_coinbase_candles, load_okx_trades)

SYMBOLS = {"binance": "BTCUSDT", "bybit": "BTCUSDT", "okx": "BTC-USDT",
           "coinbase": "BTC-USD"}
LOADERS = {"binance": load_binance_trades, "bybit": load_bybit_trades,
           "okx": load_okx_trades, "coinbase": load_coinbase_candles}


def _load(venues: list[str], day: date) -> dict:
    out = {}
    for v in venues:
        try:
            vd = LOADERS[v](SYMBOLS[v], day)
            out[v] = vd
            console.print(f"  [green]loaded[/green] {v:9s} {vd.fidelity.value:10s} {vd.note}")
        except Exception as e:
            console.print(f"  [red]skip[/red]   {v:9s} {type(e).__name__}: {e}")
    if len(out) < 2:
        raise SystemExit("need at least 2 venues with data")
    return out


def _cfg(a) -> Config:
    return Config(fee_tier=a.tier, notional_usd=a.notional, min_net_bps=a.min_bps,
                  vol_model=a.vol_model,
                  latency=LatencyProfile(feed_ms=0.3 * a.latency,
                                         decide_ms=0.05 * a.latency,
                                         order_ms=0.65 * a.latency,
                                         jitter_ms=max(0.5, 0.25 * a.latency),
                                         cancel_ms=0.65 * a.latency))


def cmd_validate(a) -> None:
    """Prove the engine recovers a planted dislocation half-life."""
    from data.align import align_venues
    from data.synthetic import generate_stress_path
    from signal.dislocation import (decay_curve, episodes, half_life_ms,
                                    scan_pairs)
    console.print("[bold]engine self-check[/bold] — recover planted half-lives "
                  "(OU deviation off, cascades only)\n")
    rows = []
    for planted in (1.0, 2.0, 4.0, 8.0):
        vd, gt, _ = generate_stress_path(
            seconds=28800, seed=19, dev_scale_bps=0.0, jump_per_hour=0.0,
            cascade_per_hour=12.0, cascade_half_life_s=planted,
            vol_of_vol=0.0, vol_persistence=1.0, trades_per_sec_base=25.0)
        sc = scan_pairs(align_venues(vd, grid_ms=50), fee_tier="vip", max_age_ms=300)
        dc = decay_curve(sc, episodes(sc, min_net_bps=2.0), anchor="peak",
                         min_peak_bps=40.0)
        h = half_life_ms(dc)
        rows.append({"planted_s": planted, "measured_s": h["half_life_ms"] / 1000.0,
                     "fit_r2": h["r2"],
                     "err_pct": 100.0 * (h["half_life_ms"] / 1000.0 - planted) / planted})
    print_sweep(pd.DataFrame(rows), "half-life recovery")

    vd, gt, _ = generate_stress_path(seconds=7200, seed=7)
    for fm in ("optimistic", "trade_through"):
        print_result(run_backtest(vd, Config(fee_tier="vip"), grid_ms=50,
                                  compute_vol=False, fill_model=fm),
                     f"synthetic / {fm}")


def cmd_vol(a) -> None:
    """Fit and rank volatility models on real Binance data, walk-forward."""
    from vol.evaluate import pairwise_dm, score_table
    from vol.garch import rolling_forecast_garch
    from vol.har import fit_har, rolling_forecast
    from vol.realized import realized_measures, signature_plot
    import numpy as np

    end = a.end or (datetime.utcnow().date() - timedelta(days=2))
    days = [end - timedelta(days=i) for i in range(a.days)][::-1]
    console.print(f"[bold]loading {a.days} days of Binance 1s klines[/bold]")
    frames = []
    for d in days:
        try:
            from data.sources import load_binance_klines_1s
            frames.append(load_binance_klines_1s("BTCUSDT", d).frame)
        except Exception as e:
            console.print(f"  skip {d}: {e}")
    if not frames:
        raise SystemExit("no data")
    px = pd.concat(frames, ignore_index=True).sort_values("ts_ms")
    px = px.rename(columns={"close": "price"})[["ts_ms", "price"]]
    console.print(f"  {len(px):,} 1s bars over {len(frames)} days\n")

    print_sweep(signature_plot(px["ts_ms"].to_numpy(), px["price"].to_numpy(),
                               bar="1D"),
                "volatility signature plot (pick where mean_rv stops falling)")

    m = realized_measures(px["ts_ms"].to_numpy(), px["price"].to_numpy(),
                          interval_min=a.sample_min, bar="1h")
    console.print(f"\n  {len(m):,} hourly bars, mean ann vol "
                  f"{m['ann_vol'].mean():.1%}, max {m['ann_vol'].max():.1%}\n")

    for mod in ("har_rv", "har_rv_j", "har_rs"):
        f = fit_har(m, horizon=1, model=mod, lags=(1, 8, 24), bar_minutes=60.0)
        console.print(f"[bold]{mod}[/bold] in-sample R2={f.r2:.4f} n={f.n}")
        console.print(f.summary().to_string())
        console.print("")

    fcs = {}
    for mod in ("har_rv", "har_rv_j", "har_rs"):
        fcs[mod] = rolling_forecast(m, horizon=1, model=mod, lags=(1, 8, 24),
                                    min_train=200, refit_every=24, bar_minutes=60.0)
    bar_ret = np.sqrt(m["rv"].to_numpy()) * np.where(
        np.random.default_rng(0).normal(size=len(m)) > 0, 1, -1)
    for mod in ("garch", "gjr", "ewma"):
        try:
            fcs[mod] = rolling_forecast_garch(bar_ret, m.index, horizon=1, model=mod,
                                              min_train=500, refit_every=24,
                                              bar_minutes=60.0)
        except Exception as e:
            console.print(f"  {mod} failed: {e}")
    print_sweep(score_table(fcs), "walk-forward forecast ranking (lower qlike better)")
    print_sweep(pairwise_dm(fcs, benchmark="ewma"),
                "Diebold-Mariano vs EWMA baseline")


def cmd_study(a) -> None:
    cfg = _cfg(a)
    console.print(f"[bold]loading {a.day}[/bold]")
    vd = _load(a.venues, a.day)
    r = run_backtest(vd, cfg, gate=a.gate, grid_ms=a.grid_ms,
                     compute_vol=not a.no_vol, fill_model=a.fill_model)
    print_result(r, f"BTC cross-venue {a.day} / {a.fill_model} / {a.tier}")
    v = walkforward.evaluate(r.fills, n_windows=cfg.n_windows,
                             min_trades=cfg.min_trades, t_stat_min=cfg.t_stat_min,
                             bootstrap=cfg.bootstrap, seed=cfg.seed,
                             fidelity=r.fidelity.value, fill_model=a.fill_model)
    console.print(f"\n[bold]walk-forward gate[/bold]  {v.summary()}")
    console.print(f"  window means (bps): "
                  f"{', '.join(f'{m:+.2f}' for m in v.window_means)}")
    console.print(f"  window P&L ($):     "
                  f"{', '.join(f'{u:+,.0f}' for u in v.window_usd)}")


def cmd_latency(a) -> None:
    cfg = _cfg(a)
    vd = _load(a.venues, a.day)
    for fm in (["optimistic", "trade_through"] if a.both else [a.fill_model]):
        print_sweep(latency_sweep(vd, cfg, gate=a.gate, grid_ms=a.grid_ms,
                                  fill_model=fm,
                                  fixed_cooldown_ms=None if a.vary_cooldown else 500),
                    f"LATENCY SWEEP — {a.day} / {fm} / tier={a.tier} "
                    f"(what must I buy for this to work?)")


def cmd_viability(a) -> None:
    """The cheapest useful question: does the spread EVER clear your cost floor?

    Run this before any backtest. It compares the distribution of gross
    cross-venue spread against the breakeven your fee tier implies. If the 99th
    percentile sits below breakeven, there is nothing to backtest and no latency
    budget worth computing — which is the case on most days for BTC spot
    majors, and is why 22 of 31 sampled days produced zero attempts.
    """
    from core.fees import breakeven_gross_bps, rebalance_bps
    from data.align import add_trailing_volume, align_venues
    from signal.dislocation import scan_pairs
    vd = _load(a.venues, a.day)
    cfg = _cfg(a)
    rb = rebalance_bps(cfg.notional_usd, cfg.cycles_per_rebalance, cfg.rebalance_rail, 0.8)
    aligned = add_trailing_volume(align_venues(vd, grid_ms=a.grid_ms), vd, 1_000)
    sc = scan_pairs(aligned, fee_tier=a.tier, max_age_ms=500,
                    notional_usd=cfg.notional_usd)
    rows = []
    for (b, s_), g in sc.groupby(["buy_venue", "sell_venue"], sort=True):
        be = breakeven_gross_bps(b, s_, a.tier, rb)
        gr = g["gross_bps"]
        rows.append({"pair": f"{b}->{s_}", "breakeven_bps": be,
                     "p50": gr.quantile(.50), "p99": gr.quantile(.99),
                     "p99.9": gr.quantile(.999), "max": gr.max(),
                     "pct_over_be": 100.0 * (gr > be).mean(),
                     "verdict": "tradeable" if (gr > be).mean() > 0.001 else "nothing here"})
    print_sweep(pd.DataFrame(rows).sort_values("pct_over_be", ascending=False),
                f"VIABILITY — {a.day} / tier={a.tier} "
                f"(gross spread vs the cost floor)")
    console.print(f"  rebalance drag {rb:.2f}bps at ${cfg.notional_usd:,.0f} notional, "
                  f"rail={cfg.rebalance_rail}")


def cmd_fees(a) -> None:
    vd = _load(a.venues, a.day)
    print_sweep(fee_tier_sweep(vd, _cfg(a), gate=a.gate, grid_ms=a.grid_ms),
                f"FEE TIER SWEEP — {a.day} (usually the widest-swinging axis)")


def cmd_regime(a) -> None:
    vd = _load(a.venues, a.day)
    print_sweep(regime_sweep(vd, _cfg(a), grid_ms=a.grid_ms),
                f"REGIME SWEEP — {a.day} (is edge concentrated in stress?)")



def cmd_basis(a) -> None:
    """Perp-spot basis: level, deviation, reversion speed, carry, convergence."""
    from rich.console import Console
    from rich.table import Table

    from data.panel import build_panel, day_range
    from signal import basis as B

    c = Console(width=150)
    end = a.end or (date.today() - timedelta(days=2))
    p = build_panel(day_range(end - timedelta(days=a.days), end))
    st = B.analyze(p)

    c.print(f"\n[bold]perp-spot basis[/bold]  {st.n_bars:,} bars  {st.n_days} days")
    t = Table(title="basis level and tradeable deviation (bps)")
    t.add_column("stat"); t.add_column("level", justify="right")
    t.add_column("|deviation|", justify="right")
    for k in ("mean", "std", "p50", "p95", "p99", "p99.9", "max"):
        t.add_row(k, f"{st.level_bps.get(k, float('nan')):.2f}",
                  f"{st.dev_bps.get(k, float('nan')):.2f}")
    c.print(t)
    c.print(f"mean reversion half-life [bold]{st.half_life_min:.0f} min[/bold] "
            f"(r2={st.hl_r2:.3f}, lag-1 ac={st.ar1:.3f})")

    t2 = Table(title="round-trip cost vs how often the deviation clears it")
    for col in ("tier", "all taker", "taker in/maker out", "all maker",
                "% bars |dev| > all-taker cost"):
        t2.add_column(col, justify="right" if col != "tier" else "left")
    for tier in ("retail", "active", "prop", "vip"):
        t2.add_row(tier, f"{B.roundtrip_cost_bps(tier):.2f}",
                   f"{B.roundtrip_cost_bps(tier, maker_exit=True):.2f}",
                   f"{B.roundtrip_cost_bps(tier, maker_entry=True, maker_exit=True):.2f}",
                   f"{st.clear_rate.get(tier, 0.0)*100:.4f}%")
    c.print(t2)
    c.print(f"[bold]verdict[/bold] {st.verdict}\n")

    if not st.by_regime.empty:
        c.print("by volatility quintile:")
        c.print(st.by_regime.to_string(index=False))

    c.print("\n[bold]carry[/bold] (long spot / short perp, hold and collect funding)")
    c.print(B.carry_grid(p, maker_entry=a.maker, maker_exit=a.maker)
            .to_string(index=False, float_format=lambda x: f"{x:9.3f}"))

    c.print("\n[bold]convergence[/bold] (trade the deviation), three fill assumptions")
    rows = []
    for label, me, mx in (("all taker", False, False),
                          ("taker in / maker out", False, True),
                          ("all maker (upper bound)", True, True)):
        tr = B.convergence_study(p, tier=a.tier, maker_entry=me, maker_exit=mx)
        rows.append({"assumption": label,
                     "cost_bps": B.roundtrip_cost_bps(a.tier, maker_entry=me, maker_exit=mx),
                     "n": len(tr),
                     "net_bps": tr["net_bps"].mean() if len(tr) else float("nan"),
                     "total_usd": (tr["net_bps"].sum() / 1e4 * a.notional) if len(tr) else 0.0,
                     "win_%": (tr["net_bps"] > 0).mean() * 100 if len(tr) else float("nan")})
    c.print(pd.DataFrame(rows).to_string(index=False,
                                         float_format=lambda x: f"{x:,.2f}"))
    c.print("[dim]a high win rate here is structural: the exit rule holds until "
            "reversion, so only timeouts lose[/dim]\n")


def cmd_levels(a) -> None:
    """Do round-number breaks differ from breaks of an equally spaced non-round grid?"""
    from data.panel import build_panel, day_range
    from signal.cascade import LADDER_LEVELS, run_ladder, print_ladder
    from signal.levels import (MAJOR_TARGET, MINOR_TARGET, HandLevels,
                               derive_level_features, level_break_study)
    from rich import box
    from rich.table import Table

    end = a.end or (date.today() - timedelta(days=2))
    p = build_panel(day_range(end - timedelta(days=a.days), end))
    hand = HandLevels.from_yaml(a.hand) if a.hand else None
    p = derive_level_features(p, hand=hand)

    c = console
    for tgt, nm in [(MAJOR_TARGET, "major grid"), (MINOR_TARGET, "minor grid")]:
        st = level_break_study(p, tgt, horizon_min=a.horizon, min_gap_bars=a.min_gap)
        t = Table(title=f"{nm}: {len(st.real):,} round-level breaks vs "
                        f"{len(st.placebo):,} half-step placebo breaks, "
                        f"{a.horizon}min forward", box=box.SIMPLE_HEAVY)
        for col in ("measure", "real", "placebo", "diff", "lo95", "hi95",
                    "boot p", "MW p"):
            t.add_column(col, justify="left" if col == "measure" else "right")
        for _, r in st.table.iterrows():
            t.add_row(r["measure"], f"{r['real']:.4f}", f"{r['placebo']:.4f}",
                      f"{r['diff']:+.4f}", f"{r['lo95']:+.4f}", f"{r['hi95']:+.4f}",
                      f"{r['boot_p']:.4f}", f"{r['mw_p']:.4f}")
        c.print("[dim]read boot p (days resampled); MW p treats overlapping "
                "events as independent and is too small[/dim]")
        c.print(t)
        c.print(f"[bold]{st.verdict}[/bold]\n")

    if a.ladder:
        r = run_ladder(p, horizon_min=a.horizon, threshold=a.threshold / 100.0,
                       kind=a.kind, train_days=a.train_days, test_days=a.test_days,
                       l2=a.l2, n_boot=a.boot, ladder=LADDER_LEVELS)
        print_ladder(r)


def cmd_gate(a) -> None:
    """Is it worth having the capital parked, and how wide must one capture be?"""
    from data.panel import build_panel, day_range
    from data.panel import feature_columns
    from signal.cascade import label_cascade, purged_walkforward
    from signal.gate import (ArmPolicy, GateEconomics, HandVeto, apply_veto,
                             print_gate, walk_forward_gate)
    from signal.levels import HandLevels

    end = a.end or (date.today() - timedelta(days=2))
    p = build_panel(day_range(end - timedelta(days=a.days), end))
    feats = feature_columns(*a.features.split(","))
    y = label_cascade(p, horizon_min=a.horizon, threshold=a.threshold / 100.0, kind=a.kind)
    wf = purged_walkforward(p, y, feats, train_days=a.train_days,
                            test_days=a.test_days, l2=a.l2)
    wf.oos.attrs["label"] = wf.label

    econ = GateEconomics(carry_bps_per_day=a.carry_bps_day, arm_cost_bps=a.arm_bps)
    policy = ArmPolicy(arm_q=a.arm_q, min_dwell_bars=a.dwell, warmup_bars=a.warmup)
    st = walk_forward_gate(wf.oos, econ, policy, min_gap_bars=a.min_gap,
                           select_days=a.select_days)
    if a.hand:
        st = apply_veto(st, p, HandVeto(HandLevels.from_yaml(a.hand),
                                        max_dist_sig=a.veto_sig))
    print_gate(st, hurdle_bps=a.hurdle_bps)


def cmd_monitor(a) -> None:
    """Is the dormant funding trigger firing? Expected answer: no."""
    from signal.monitor import SYMBOLS, check, print_monitor

    syms = tuple(a.symbols.split(",")) if a.symbols else SYMBOLS
    console.print(f"[bold]reading funding for {len(syms)} perps[/bold] "
                  f"(last {a.limit} settlements each)")
    df = check(syms, trigger=a.trigger, k=a.depth, limit=a.limit)
    print_monitor(df, trigger=a.trigger, k=a.depth)


def cmd_cascade(a) -> None:
    """Can positioning, depth or de-levering predict a cascade better than vol alone?"""
    from data.panel import build_panel, day_range
    from signal.cascade import LADDER, LADDER_NO_DEPTH, run_ladder, print_ladder

    end = a.end or (date.today() - timedelta(days=2))
    p = build_panel(day_range(end - timedelta(days=a.days), end))
    ladder = LADDER_NO_DEPTH if a.no_depth else LADDER
    r = run_ladder(p, horizon_min=a.horizon, threshold=a.threshold / 100.0,
                   kind=a.kind, train_days=a.train_days, test_days=a.test_days,
                   l2=a.l2, n_boot=a.boot, ladder=ladder)
    print_ladder(r)


def cmd_aave(a) -> None:
    """Who captures Aave liquidation bonuses, and what survives the costs."""
    from rich.console import Console
    from rich.table import Table

    import data.aave as A
    import backtest.liquidation as L

    c = Console(width=160)
    df = A.load_liquidations(a.from_block, a.to_block, with_gas=True)
    if df.empty:
        c.print("[red]no liquidations in that range[/red]")
        return
    df = A.price_liquidations(A.enrich(df))

    span = f"blocks {a.from_block:,}-{a.to_block:,}"
    if "dt" in df.columns and df["dt"].notna().any():
        span += (f"  ({df['dt'].min():%Y-%m-%d} -> {df['dt'].max():%Y-%m-%d})")
    c.print(f"\n[bold]{len(df):,} liquidations[/bold]   {span}")

    stable = df["debt_sym"].isin(L.STABLE)
    sh = df.loc[stable, "debt_usd"].sum() / df["debt_usd"].sum() * 100.0
    c.print(f"debt repaid ${df['debt_usd'].sum():,.0f}  "
            f"({sh:.1f}% of it stablecoin, so revenue needs no volatile price)")

    comp = L.competition(df)
    t = Table(title="who captured it", title_style="")
    for col in ("liquidator", "events", "revenue", "gas", "net", "share %"):
        t.add_column(col, justify="right" if col != "liquidator" else "left")
    for addr, r in comp.table.head(a.top).iterrows():
        t.add_row(addr[:10] + ".." + addr[-4:], f"{int(r['n']):,}",
                  f"${r['revenue']:,.0f}", f"${r['gas']:,.0f}",
                  f"${r['net']:,.0f}", f"{r['share_pct']:.1f}")
    c.print(t)
    c.print(f"{comp.n_liquidators} liquidators, HHI {comp.hhi:.0f} "
            f"({comp.verdict}); top 3 take {comp.top3_share:.1f}%")
    if len(comp.losers):
        worst = comp.losers.sort_values("net").iloc[0]
        c.print(f"[yellow]{len(comp.losers)} of them paid more gas than they "
                f"earned[/yellow] -- worst won {int(worst['n'])} events and lost "
                f"${-worst['net']:,.0f}. Reverted attempts are not even in this "
                f"frame, so that is pure bid-away.")

    gb = L.gas_breakeven(df)
    if not gb.empty:
        c.print(f"\n[bold]gas floor[/bold]  at {gb.attrs['gwei']:.1f} gwei a "
                f"liquidation tx costs ${gb.attrs['tx_cost_usd']:,.2f}, so "
                f"positions below roughly "
                f"${gb['breakeven_debt_usd'].median():,.0f} of debt are not "
                f"worth clearing")

    t2 = Table(title="net P&L under competitive assumptions", title_style="")
    for col in ("scenario", "won", "gross", "gas", "priority", "exit", "NET"):
        t2.add_column(col, justify="right" if col != "scenario" else "left")
    scen = [("win all, no rivals, instant exit", 1.0, 0.0, 0.0),
            ("win all, bid half the bonus", 1.0, 0.50, 0.0),
            ("win 10%, bid half, 50bps exit", 0.10, 0.50, 50.0),
            ("win 25%, bid 70%, 100bps exit", 0.25, 0.70, 100.0),
            ("win 25%, bid 70%, 300bps exit", 0.25, 0.70, 300.0)]
    for name, w, pr, sl in scen:
        e = L.economics(df, win_share=w, priority_share_of_bonus=pr,
                        exit_slippage_bps=sl)
        t2.add_row(name, f"{e.won:,}", f"${e.gross_usd:,.0f}",
                   f"${e.gas_usd:,.0f}", f"${e.priority_usd:,.0f}",
                   f"${e.inventory_usd:,.0f}",
                   f"[{'green' if e.net_usd > 0 else 'red'}]${e.net_usd:,.0f}[/]")
    c.print(t2)
    c.print("[dim]Only the first row is what an event log alone can tell you. "
            "The log holds winners, so it cannot price the auction you lose or "
            "the collateral you still have to sell.[/dim]\n")


def main() -> None:
    ensure_dirs()
    p = argparse.ArgumentParser(prog="rift", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    def common(sp):
        sp.add_argument("--day", type=lambda s: date.fromisoformat(s),
                        default=date.today() - timedelta(days=2))
        sp.add_argument("--venues", nargs="+", default=["binance", "bybit", "okx"])
        sp.add_argument("--tier", default="retail",
                        choices=["retail", "active", "prop", "vip"])
        sp.add_argument("--latency", type=float, default=70.0,
                        help="total round-trip ms")
        sp.add_argument("--notional", type=float, default=25_000.0)
        sp.add_argument("--min-bps", dest="min_bps", type=float, default=2.0)
        sp.add_argument("--grid-ms", dest="grid_ms", type=int, default=50)
        sp.add_argument("--gate", default="all",
                        choices=["all", "calm", "elevated", "stress", "crisis",
                                 "stress+", "elevated+"])
        sp.add_argument("--fill-model", dest="fill_model", default="trade_through",
                        choices=["optimistic", "trade_through"])
        sp.add_argument("--vol-model", dest="vol_model", default="har_rv_j")
        sp.add_argument("--no-vol", dest="no_vol", action="store_true")

    sub.add_parser("validate").set_defaults(func=cmd_validate)
    sv = sub.add_parser("vol")
    sv.add_argument("--days", type=int, default=30)
    sv.add_argument("--end", type=lambda s: date.fromisoformat(s), default=None)
    sv.add_argument("--sample-min", dest="sample_min", type=float, default=5.0)
    sv.set_defaults(func=cmd_vol)
    sb = sub.add_parser("basis", help="perp-spot basis: carry and convergence")
    sb.add_argument("--days", type=int, default=180)
    sb.add_argument("--end", type=lambda s: date.fromisoformat(s), default=None)
    sb.add_argument("--tier", default="vip",
                    choices=["retail", "active", "prop", "vip"])
    sb.add_argument("--notional", type=float, default=25_000.0)
    sb.add_argument("--maker", action="store_true",
                    help="assume both legs rest on entry and exit (upper bound)")
    sb.set_defaults(func=cmd_basis)

    sc = sub.add_parser("cascade", help="cascade prediction, nested feature ladder")
    sc.add_argument("--days", type=int, default=2280)
    sc.add_argument("--end", type=lambda s: date.fromisoformat(s), default=None)
    sc.add_argument("--horizon", type=int, default=60, help="forward window, minutes")
    sc.add_argument("--threshold", type=float, default=0.5,
                    help="1-min move that counts as a cascade, PERCENT")
    sc.add_argument("--kind", default="abs", choices=["abs", "down", "up"])
    sc.add_argument("--train-days", dest="train_days", type=int, default=180)
    sc.add_argument("--test-days", dest="test_days", type=int, default=30)
    sc.add_argument("--l2", type=float, default=1.0)
    sc.add_argument("--boot", type=int, default=400)
    sc.add_argument("--no-depth", dest="no_depth", action="store_true",
                    help="drop depth features to reach back before 2023")
    sc.set_defaults(func=cmd_cascade)

    sl = sub.add_parser("levels", help="round-number levels vs a shifted placebo grid")
    sl.add_argument("--days", type=int, default=720)
    sl.add_argument("--end", type=lambda s: datetime.strptime(s, "%Y-%m-%d").date(),
                    default=None)
    sl.add_argument("--horizon", type=int, default=240, help="forward window, minutes")
    sl.add_argument("--min-gap", type=int, default=12,
                    help="bars between breaks counted as separate events")
    sl.add_argument("--hand", default=None, help="path to a hand-level YAML ledger")
    sl.add_argument("--ladder", action="store_true",
                    help="also run the nested ladder with the + levels rung")
    sl.add_argument("--threshold", type=float, default=0.5, help="cascade label, percent")
    sl.add_argument("--kind", default="abs", choices=["abs", "down", "up"])
    sl.add_argument("--train-days", type=int, default=60)
    sl.add_argument("--test-days", type=int, default=15)
    sl.add_argument("--l2", type=float, default=1.0)
    sl.add_argument("--boot", type=int, default=800)
    sl.set_defaults(func=cmd_levels)

    sm = sub.add_parser("monitor",
                        help="dormant funding-carry trigger: is anything armed?")
    sm.add_argument("--symbols", default=None,
                    help="comma-separated; default is the 20 perps of CONTRACT 43")
    sm.add_argument("--trigger", type=float, default=0.30,
                    help="funding_ann that counts as elevated (CONTRACT 42)")
    sm.add_argument("--depth", type=int, default=3,
                    help="consecutive elevated settlements before arming "
                         "(CONTRACT 44 measures 3 as worth +38bps/trade over 1)")
    sm.add_argument("--limit", type=int, default=12,
                    help="settlements to read per symbol; must exceed --depth")
    sm.set_defaults(func=cmd_monitor)

    sg = sub.add_parser("gate", help="deployment gate: fund the apparatus, or stand down")
    sg.add_argument("--days", type=int, default=720)
    sg.add_argument("--end", type=lambda s: datetime.strptime(s, "%Y-%m-%d").date(),
                    default=None)
    sg.add_argument("--features", default="vol,liquidation,ews",
                    help="default is the best-scoring block from the cascade ladder "
                         "(AUC 0.8394); adding the level features subtracts 0.0006")
    sg.add_argument("--horizon", type=int, default=60, help="label window, minutes")
    sg.add_argument("--threshold", type=float, default=0.5, help="cascade label, percent")
    sg.add_argument("--kind", default="abs", choices=["abs", "down", "up"])
    sg.add_argument("--train-days", type=int, default=60)
    sg.add_argument("--test-days", type=int, default=15)
    sg.add_argument("--l2", type=float, default=1.0)
    # the two costs. No defensible default exists for either -- see CONTRACT 16 --
    # so these are printed back in the output as the assumptions they are.
    sg.add_argument("--carry-bps-day", type=float, required=True,
                    help="cost of parked capital per armed day, bps of notional")
    sg.add_argument("--arm-bps", type=float, required=True,
                    help="cost of one arm-and-disarm cycle, bps of notional")
    sg.add_argument("--hurdle-bps", type=float, required=True,
                    help="net bps you will defend for one CAUGHT dislocation")
    sg.add_argument("--arm-q", type=float, default=0.99,
                    help="fallback arming quantile for folds with no history")
    sg.add_argument("--dwell", type=int, default=12, help="minimum armed bars")
    sg.add_argument("--warmup", type=int, default=2, help="bars before capital lands")
    sg.add_argument("--min-gap", type=int, default=12, help="bars between distinct episodes")
    sg.add_argument("--select-days", type=int, default=120,
                    help="trailing window the threshold is chosen on")
    sg.add_argument("--hand", default=None, help="hand-level YAML ledger, used as a veto")
    sg.add_argument("--veto-sig", type=float, default=1.0,
                    help="arm only within this many hourly sigma of a hand level")
    sg.set_defaults(func=cmd_gate)

    sa = sub.add_parser("aave", help="Aave V3 liquidations: who captures the bonus")
    sa.add_argument("--from-block", type=int, default=23_520_000,
                    help="default spans the 2025-10-10 record cascade")
    sa.add_argument("--to-block", type=int, default=23_560_000)
    sa.add_argument("--top", type=int, default=10, help="liquidators to list")
    sa.set_defaults(func=cmd_aave)


    for name, fn in (("study", cmd_study), ("latency", cmd_latency),
                     ("fees", cmd_fees), ("regime", cmd_regime),
                     ("viability", cmd_viability)):
        sp = sub.add_parser(name)
        common(sp)
        if name == "latency":
            sp.add_argument("--both", action="store_true",
                            help="run both fill models to bracket the answer")
            sp.add_argument("--vary-cooldown", dest="vary_cooldown",
                            action="store_true",
                            help="let cooldown scale with latency (realistic, "
                                 "but confounds the comparison)")
        sp.set_defaults(func=fn)

    a = p.parse_args()
    a.func(a)


if __name__ == "__main__":
    main()
