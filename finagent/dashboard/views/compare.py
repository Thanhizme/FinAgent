"""Side-by-side comparison of two to eight stocks."""

from __future__ import annotations

import html

import pandas as pd
import streamlit as st

from finagent.dashboard import components as ui
from finagent.dashboard import data, formatting as f, theme, universe
from finagent.dashboard.charts import fundamentals as fundamental_charts
from finagent.dashboard.charts import risk as risk_charts
from finagent.dashboard.views.stock import HEALTH_NOTE
from finagent.analysis import analytics

ROLLING = {
    "Volatility": ("volatility", ".0%", ".1%"),
    "Sharpe": ("sharpe", ".1f", ".2f"),
    "Beta": ("beta", ".1f", ".2f"),
    "Benchmark correlation": ("correlation", ".1f", ".2f"),
}


def render() -> None:
    ui.page_header("Compare", f"Put 2 to {theme.MAX_SERIES} stocks from one market side by side")
    ui.load_result()
    _open_link()
    market, tickers = _selection()
    ui.share_link("tickers", tickers)
    if len(tickers) < 2:
        st.info("Choose at least two tickers to compare.")
        return

    if data.is_demo():
        unavailable = ui.fetch_missing(tickers)
        tickers = [t for t in tickers if t not in unavailable]
        if len(tickers) < 2:
            return
    frames = {t: data.prices(t) for t in tickers}
    if data.as_of() and (later := [t for t, frame in frames.items() if frame is None and data.stored_range(t)]):
        st.warning(f"No prices up to {data.as_of():%d %b %Y} for {', '.join(later)}, so they are left out.")
        tickers = [t for t in tickers if t not in later]
        frames = {t: frames[t] for t in tickers}
        if len(tickers) < 2:
            return
    # A peer fetched by the pipeline has prices but no statements, so it still needs loading.
    loaded = data.loaded_tickers(market)
    missing = [t for t, frame in frames.items() if frame is None or t not in loaded]
    if missing:
        note, action = st.columns([4, 1], vertical_alignment="center")
        note.warning(f"No data yet for {', '.join(missing)}. Loading refreshes the whole selection so every "
                     "ticker covers the same dates.")
        if action.button("Load data", type="primary", width="stretch", key="compare_load"):
            ui.run_and_report([tickers], *ui.default_window())
        tickers = [t for t in tickers if t not in missing]
        if len(tickers) < 2:
            return

    full = analytics.align_closes({t: frames[t] for t in tickers})
    if len(full) < 3:
        st.warning("These tickers share too few trading days. Reload them together on the Data page.")
        return
    a, b, c = st.columns([2.7, 1.1, 1.4], vertical_alignment="bottom")
    period = a.segmented_control("Period", ["1M", "3M", "6M", "YTD", "1Y", "All"], required=True,
                                 **ui.kept("compare_period", "1Y"))
    rf = b.number_input("Risk-free rate (%)", 0.0, 20.0, step=0.25,
                        **ui.kept(data.dated(f"risk_free_{market}"), data.risk_free_default(market))) / 100
    closes = analytics.slice_period(full, period)
    c.caption(f"{closes.index[0]:%d %b %Y} to {closes.index[-1]:%d %b %Y}, "
              f"{len(closes) - 1} shared sessions")
    if len(closes) < 3:
        st.warning("This period is too short for the shared history. Pick a longer one.")
        return
    if len({frames[t]["date"].iloc[-1] for t in tickers}) > 1:
        st.caption("Some tickers were last updated on different days, so the comparison stops at the "
                   "earliest one. Reload them together to bring all of them up to date.")

    name = data.benchmark_name(market)
    benchmark_frame = data.benchmark(market)
    benchmark = None
    if benchmark_frame is not None:
        benchmark = analytics.align_benchmark(analytics.close_series(benchmark_frame), full.index)
        if benchmark.reindex(closes.index).isna().any():
            benchmark = None
    if benchmark is None:
        st.caption(f"{name} does not cover this window, so benchmark metrics are hidden. "
                   "Reload the selection to add it.")
    elif data.benchmark_note(market):
        st.caption(data.benchmark_note(market))

    colors = theme.series_colors(tickers)
    snapshots = {t: data.snapshot(t) for t in tickers}
    _summary(tickers, closes, snapshots, rf)
    performance, risk, fundamentals, valuation, diversification = st.tabs(
        ["Performance", "Risk", "Fundamentals", "Valuation", "Diversification"]
    )
    with performance:
        _performance(tickers, closes, full, benchmark, name, colors)
    with risk:
        _risk(tickers, closes, full, benchmark, name, colors, rf)
    with fundamentals:
        _fundamentals(tickers, snapshots, colors)
    with valuation:
        _valuation(tickers, snapshots, full, colors, universe.currency_symbol(market))
    with diversification:
        _diversification(closes, colors, rf)


def _summary(tickers: list[str], closes: pd.DataFrame, snapshots: dict[str, dict], rf: float) -> None:
    """Which stock leads on the questions people compare stocks for."""
    metrics = {t: analytics.performance_metrics(closes[t], rf) for t in tickers}
    items = []
    for label, source, key, show, best in (
        ("Highest return", metrics, "total_return", f.signed_percent, max),
        ("Calmest", metrics, "volatility", lambda v: f"{f.percent(v)} volatility", min),
        ("Best for its risk", metrics, "sharpe", lambda v: f"Sharpe {f.number(v)}", max),
        ("Smallest fall", metrics, "max_drawdown", f.percent, max),
        ("Lowest P/E", snapshots, "pe", f.multiple, min),
        ("Fastest growing", snapshots, "revenue_growth", lambda v: f"{f.signed_percent(v)} revenue", max),
    ):
        known = {t: source[t][key] for t in tickers if pd.notna(source[t][key])}
        winner = best(known, key=known.get) if len(known) > 1 else None
        items.append((label, winner or f.MISSING, show(known[winner]) if winner else "not enough data"))
    ui.stat_strip(items)


def _open_link() -> None:
    """Select the tickers named in the address, for example ``?tickers=AAPL,MSFT``."""
    asked = ui.linked_tickers("tickers")
    if not asked:
        return
    market = universe.market_of(asked[0])
    known = {*universe.tickers_in(market), *data.loaded_tickers(market)}
    chosen = [t for t in asked if t in known][: theme.MAX_SERIES]
    left_out = [t for t in asked if t not in chosen]
    if left_out:
        st.warning(f"Left out of the link: {', '.join(left_out)}. A comparison takes up to {theme.MAX_SERIES} "
                   "known stocks from one market.")
    if chosen:
        for key, value in (("compare_market", market), (f"compare_tickers_{market}", chosen)):
            st.session_state[key] = value
            ui.save(key)


def _selection() -> tuple[str, list[str]]:
    loaded = {m: data.loaded_tickers(m) for m in universe.SECTORS}
    first_market = "US" if loaded["US"] or not loaded["VN"] else "VN"
    ui.remember("compare_market", first_market)
    left, right = st.columns([1.3, 4])
    market = left.selectbox("Market", list(universe.SECTORS), key="compare_market", on_change=ui.save,
                            args=("compare_market",), format_func=universe.MARKET_NAMES.get)
    key = f"compare_tickers_{market}"
    if key not in st.session_state and f"_saved_{key}" not in st.session_state:
        # Open with the stocks that have the fewest gaps in their statements.
        gaps = {t: sum(map(pd.isna, data.snapshot(t).values())) for t in loaded[market]}
        ui.remember(key, sorted(sorted(loaded[market], key=gaps.get)[:4]))
    ui.remember(key, [])
    # Manually loaded symbols are not part of the built-in universe.
    options = sorted({*universe.tickers_in(market), *loaded[market], *st.session_state[key]})
    selected = right.multiselect(
        "Tickers", options, key=key, max_selections=theme.MAX_SERIES, on_change=ui.save, args=(key,),
        format_func=lambda t: t if data.is_demo() or t in loaded[market] else f"{t} (not loaded)",
    )
    if selected:
        peers = [t for t in universe.sector_peers(selected[0])
                 if t not in selected and (universe.is_listed(t) or not data.is_demo())]
        room = theme.MAX_SERIES - len(selected)
        if peers and room > 0:
            def add(ticker: str) -> None:
                st.session_state[key] = [*st.session_state[key], ticker]
                ui.save(key)

            with st.container(horizontal=True, vertical_alignment="center"):
                st.caption(f"Add from {universe.sector_of(selected[0])}", width="content")
                for peer in sorted(peers, key=lambda t: t not in loaded[market])[:6]:
                    ready = peer in loaded[market]
                    st.button(peer, key=f"add_{peer}", on_click=add, args=(peer,),
                              icon=":material/add:" if ready else ":material/download:",
                              help=None if ready else "Fetched when you add it." if data.is_demo() else
                              "Not loaded yet. Adding it asks for a data load.")
    return market, selected


def _performance(tickers, closes, full, benchmark, name, colors) -> None:
    lines = closes / closes.iloc[0] - 1
    modes = ["Return"] + ([f"Relative to {name}"] if benchmark is not None else [])
    mode = st.segmented_control("Show", modes, required=True, **ui.kept("compare_mode", "Return", modes))
    if benchmark is not None:
        market_line = benchmark.reindex(closes.index)
        market_line = market_line / market_line.iloc[0] - 1
        if mode == "Return":
            lines[name] = market_line
        else:
            lines = lines.add(1).div(market_line.add(1), axis=0) - 1
    ui.chart_card(
        "Cumulative return" if mode == "Return" else f"Return relative to {name}",
        risk_charts.multi_line(lines, colors, baseline=0), key="compare_cumulative",
        caption="Every line starts at 0% on the first shared session of the period.",
        table=lines.iloc[::-1].map(lambda v: f"{v:+.2%}"),
    )
    left, right = st.columns([1.1, 1.75])
    trailing = pd.DataFrame({t: analytics.trailing_returns(full[t]) for t in tickers}).T
    with left:
        ui.chart_card("Trailing returns", risk_charts.returns_heatmap(trailing), key="compare_trailing", wide=True,
                      caption="Up to the last shared session.",
                      table=trailing.map(lambda v: f.signed_percent(v, 2)))
    monthly = pd.DataFrame({t: analytics.monthly_returns(full[t]) for t in tickers}).tail(12).T
    monthly.columns = [d.strftime("%b %y") for d in monthly.columns]
    with right:
        ui.chart_card("Monthly returns", risk_charts.returns_heatmap(monthly), key="compare_monthly", wide=True,
                      caption="Last 12 months. The current month is partial.",
                      table=monthly.map(lambda v: f.signed_percent(v, 2)))


def _risk(tickers, closes, full, benchmark, name, colors, rf) -> None:
    metrics = {t: analytics.performance_metrics(closes[t], rf) for t in tickers}
    if benchmark is not None:
        for t in tickers:
            metrics[t].update(analytics.relative_metrics(closes[t], benchmark, rf))

    def row(label, key, fmt, direction):
        return label, {t: metrics[t].get(key) for t in tickers}, fmt, direction

    rows = [
        row("Total return", "total_return", f.signed_percent, 1),
        row("Annualised return (CAGR)", "cagr", f.signed_percent, 1),
        row("Volatility", "volatility", f.percent, -1),
        row("Sharpe", "sharpe", f.number, 1),
        row("Sortino", "sortino", f.number, 1),
        row("Calmar", "calmar", f.number, 1),
        row("Max drawdown", "max_drawdown", f.percent, 1),
        row("Current drawdown", "current_drawdown", f.percent, 1),
        row("VaR 95% (1 day)", "var_95", f.percent, 1),
        row("CVaR 95% (1 day)", "cvar_95", f.percent, 1),
        row("Positive days", "win_rate", f.percent, 1),
        row("Best day", "best_day", f.signed_percent, 0),
        row("Worst day", "worst_day", f.signed_percent, 0),
    ]
    if benchmark is not None:
        rows += [
            row("Beta", "beta", f.number, 0),
            row("Alpha (annual)", "alpha", f.signed_percent, 1),
            row("Benchmark correlation", "correlation", f.number, 0),
            row("Tracking error", "tracking_error", f.percent, 0),
            row("Information ratio", "information_ratio", f.number, 1),
            row("Up capture", "up_capture", lambda v: f.percent(v, 0), 1),
            row("Down capture", "down_capture", lambda v: f.percent(v, 0), -1),
        ]

    left, right = st.columns([1, 1])
    with left:
        returns = closes.pct_change().dropna()
        points = pd.DataFrame({
            "volatility": {t: metrics[t]["volatility"] for t in tickers},
            "return": returns.mean() * analytics.TRADING_DAYS,
            "sharpe": {t: metrics[t]["sharpe"] for t in tickers},
        })
        if benchmark is not None:
            b = benchmark.reindex(closes.index)
            stats = analytics.performance_metrics(b, rf)
            points.loc[name] = [stats["volatility"], b.pct_change().mean() * analytics.TRADING_DAYS,
                                stats["sharpe"]]
        ui.chart_card("Risk and return", risk_charts.risk_return(points, colors, rf), key="compare_scatter",
                      caption="Up and to the left is better. Return is the average daily return "
                              "times 252, which sits above the compounded return in the scorecard.")
    with right:
        ui.chart_card("Daily return spread", risk_charts.return_boxes(returns, colors), key="compare_boxes",
                      caption="Boxes hold the middle half of days. Dots are unusual days.")

    drawdowns = analytics.drawdown(closes)
    ui.chart_card("Drawdown", risk_charts.multi_line(drawdowns, colors, height=360), key="compare_drawdown",
                  caption="Distance below each stock's highest close in the period.")

    a, b, _ = st.columns([2.6, 1.4, 1.5])
    choices = list(ROLLING) if benchmark is not None else list(ROLLING)[:2]
    choice = a.segmented_control("Rolling metric", choices, required=True,
                                 **ui.kept("compare_rolling_metric", "Volatility", choices))
    window = b.select_slider("Window (sessions)", [20, 30, 60, 90, 120], **ui.kept("compare_window", 60))
    metric, axis, hover = ROLLING[choice]
    # Warm up on earlier history so the line fills the selected period when it can.
    rolling = analytics.rolling_metric(full, metric, window, benchmark, rf)
    rolling = rolling[rolling.index >= closes.index[0]] if not rolling.empty else rolling
    ui.chart_card(f"Rolling {choice.lower()} ({window} sessions)",
                  risk_charts.multi_line(rolling, colors, axis, hover, 360) if len(rolling) > 1 else None,
                  key="compare_rolling", empty="Not enough history for this window.")

    st.subheader("Risk scorecard", anchor=False)
    st.caption("The highlighted cell is the best value in its row. Beta, correlation, tracking error and "
               "single best or worst days are shown without a winner.")
    ui.comparison_table(rows, tickers, key="compare_risk_table")


def _fundamental_rows(tickers, snapshots, spec):
    return [(label, {t: snapshots[t][key] for t in tickers}, fmt, direction)
            for label, key, fmt, direction in spec]


def _fundamentals(tickers, snapshots, colors) -> None:
    ui.short_history_note(tickers)
    if all(pd.isna(v) for s in snapshots.values() for v in s.values()):
        st.info("No financial statements are available for this selection.")
        return
    rows = _fundamental_rows(tickers, snapshots, [
        ("Revenue growth (YoY)", "revenue_growth", f.signed_percent, 1),
        ("Gross margin (TTM)", "gross_margin", f.percent, 1),
        ("Operating margin (TTM)", "operating_margin", f.percent, 1),
        ("Net margin (TTM)", "net_margin", f.percent, 1),
        ("ROE (TTM)", "roe", f.percent, 1),
        ("ROA (TTM)", "roa", f.percent, 1),
        ("Current ratio", "current_ratio", f.number, 0),
        ("Debt / equity", "debt_to_equity", f.number, -1),
        ("Interest cover", "interest_coverage", f.multiple, 1),
        ("Cash conversion cycle", "cash_conversion_cycle", f.days, -1),
    ])
    _health(tickers, snapshots, colors)
    by_label = {r[0]: r for r in rows}
    chosen = ["Revenue growth (YoY)", "Net margin (TTM)", "ROE (TTM)", "Debt / equity",
              "Current ratio", "Interest cover"]
    ui.chart_card("Key ratios", fundamental_charts.metric_bars(
        [by_label[c][:3] for c in chosen], tickers, colors), key="compare_ratios", wide=True,
        caption="Each panel has its own scale, so read lengths within a panel only.")
    st.subheader("Fundamental scorecard", anchor=False)
    st.caption("TTM means trailing twelve months. It shows N/A when the source is missing one of the "
               "last four quarters.")
    ui.comparison_table(rows, tickers, key="compare_fundamental_table")


def _health(tickers, snapshots, colors) -> None:
    """One radar per stock, in separate charts so that they can stack on a narrow screen."""
    with st.container(border=True, key="card_compare_health"):
        st.markdown("**Financial health**")
        st.caption(HEALTH_NOTE)
        figures = {t: fundamental_charts.health_radars({t: analytics.health_scores(snapshots[t])}, colors)
                   for t in tickers}
        if missing := [t for t, fig in figures.items() if fig is None]:
            st.caption(f"Too few figures for {', '.join(missing)}.")
        shown = [t for t in tickers if t not in missing]
        for start in range(0, len(shown), 4):
            for slot, ticker in zip(st.columns(min(len(shown), 4)), shown[start:start + 4]):
                with slot:
                    st.html(f"<div class='fa-center'>{html.escape(ticker)}</div>")
                    figure = figures[ticker].update_layout(height=250, margin=dict(l=60, r=50, t=20, b=20))
                    st.plotly_chart(figure.update_polars(angularaxis_tickfont_size=11), width="stretch", theme=None,
                                    key=f"compare_health_{ticker}", config=ui.PLOT_CONFIG)


def _valuation(tickers, snapshots, full, colors, symbol) -> None:
    ui.short_history_note(tickers)
    rows = _fundamental_rows(tickers, snapshots, [
        ("Market cap", "market_cap", lambda v: f.compact(v, symbol), 0),
        ("P/E", "pe", f.multiple, -1),
        ("P/B", "pb", f.multiple, -1),
        ("P/S", "ps", f.multiple, -1),
        ("FCF yield", "fcf_yield", f.percent, 1),
        ("DCF estimate", "dcf_price", lambda v: f.price(v, symbol), 0),
        ("DCF upside", "dcf_upside", f.signed_percent, 0),
    ])
    if all(pd.isna(v) for _, values, *_ in rows for v in values.values()):
        st.info("No valuation data is available for this selection.")
        return
    ui.chart_card("Valuation multiples", fundamental_charts.metric_bars(
        [r[:3] for r in rows[1:4]], tickers, colors), key="compare_multiples", wide=True,
        caption="Multiples use the market price from the last data load. N/A means negative earnings or "
                "equity, a missing quarter, or statements in another currency than the share price.")
    if given := [t for t in tickers if pd.isna(snapshots[t]["net_income_ttm"]) and pd.notna(snapshots[t]["pe"])]:
        st.caption(f"The P/E of {', '.join(given)} is the one Yahoo gives, because a quarter is missing on file.")
    dcf = pd.DataFrame({
        "price": {t: snapshots[t]["dcf_price"] / (1 + snapshots[t]["dcf_upside"]) for t in tickers},
        "dcf": {t: snapshots[t]["dcf_price"] for t in tickers},
    })
    ui.chart_card("DCF estimate against price", fundamental_charts.price_vs_dcf(dcf, colors),
                  key="compare_dcf", empty="No DCF estimate is available for these tickers.",
                  caption=f"Free cash flow growing {data.DCF_GROWTH:.0%} a year for {data.DCF_YEARS} years, then "
                          f"{data.DCF_TERMINAL:.1%}, for every company. Change the inputs on a stock's DCF model "
                          "tab. Left out: financial firms, negative cash flow and missing quarters.")
    st.subheader("Valuation scorecard", anchor=False)
    st.caption("A lower multiple is highlighted as cheaper, which is not the same as better. "
               "DCF has no winner because its result swings with its assumptions.")
    ui.comparison_table(rows, tickers, key="compare_valuation_table")


def _diversification(closes, colors, rf) -> None:
    left, right = st.columns(2)
    matrix = closes.pct_change().corr()
    with left:
        ui.chart_card("Return correlation", risk_charts.correlation_heatmap(matrix), key="compare_corr", wide=True,
                      caption="Lower correlation means the stocks offset each other more.")
    with right:
        try:
            result = analytics.efficient_frontier(closes, rf)
        except ValueError:
            result = None
        ui.chart_card("Efficient frontier",
                      risk_charts.frontier(result, colors) if result else None, key="compare_frontier",
                      empty="The frontier needs at least 30 shared sessions. Pick a longer period.",
                      caption="Long-only mixes of this selection, from past returns. "
                              "Past returns are a weak guide to future ones.")
    if result:
        st.subheader("Portfolio mixes on the frontier", anchor=False)
        picks = result["portfolios"]
        table = pd.DataFrame({
            label: {**{t: f"{row[t]:.0%}" for t in closes.columns}, "Return": f"{row['return']:.1%}",
                    "Volatility": f"{row['volatility']:.1%}", "Sharpe": f"{row['sharpe']:.2f}"}
            for label, row in picks.iterrows()
        }).T
        st.dataframe(table, width="stretch")
