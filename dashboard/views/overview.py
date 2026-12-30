"""Workspace at a glance."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from dashboard import components as ui
from dashboard import data, formatting as f, theme, universe
from modules import analytics


def _change_color(value: float) -> str:
    if pd.isna(value) or abs(value) < 0.0005:
        return ""
    return f"color: {'#2fc447' if value > 0 else '#f0696a'}"


def render() -> None:
    markets = [m for m in universe.SECTORS if data.loaded_tickers(m)]
    ui.page_header("Overview", "Every stock in your workspace at a glance")
    if not markets:
        ui.empty_workspace()
        return
    market = markets[0]
    if len(markets) > 1:
        ui.remember("overview_market", markets[0])
        market = st.segmented_control("Market", markets, key="overview_market", required=True,
                                      on_change=ui.save, args=("overview_market",))
    symbol = universe.currency_symbol(market)

    rows = []
    for ticker in data.loaded_tickers(market):
        frame = data.prices(ticker)
        if frame is None:
            continue
        closes = analytics.close_series(frame)
        if len(closes) < 2:
            continue
        low, high = analytics.year_range(frame)
        rows.append({
            "Ticker": ticker,
            "Sector": data.sector_label(ticker),
            "Close": closes.iloc[-1],
            "1D": closes.iloc[-1] / closes.iloc[-2] - 1,
            **{k: v for k, v in analytics.trailing_returns(closes).items() if k in ("1W", "1M", "YTD", "1Y")},
            "Trend (3M)": analytics.slice_period(closes, "3M").round(2).tolist(),
            "52W position": (closes.iloc[-1] - low) / (high - low) if high > low else None,
            "RSI 14": pd.to_numeric(frame.get("rsi_14"), errors="coerce").iloc[-1] if "rsi_14" in frame else None,
            "Volatility (60D)": closes.pct_change().tail(60).std() * analytics.TRADING_DAYS ** 0.5,
            "Updated": closes.index[-1],
        })
    table = pd.DataFrame(rows)
    if table.empty:
        ui.empty_workspace()
        return

    benchmark = data.benchmark(market)
    if benchmark is not None:
        index_closes = analytics.close_series(benchmark)
        index_card = (universe.benchmark_name(market), f"{index_closes.iloc[-1]:,.0f}",
                      f"Close on {index_closes.index[-1]:%d %b %Y}",
                      f.signed_percent(index_closes.pct_change().iloc[-1], 2))
    else:
        index_card = (universe.benchmark_name(market), f.MISSING,
                      "The last data load covered the other market.")
    best, worst = table.loc[table["1D"].idxmax()], table.loc[table["1D"].idxmin()]
    ui.metric_row([
        index_card,
        ("Stocks rising today", f"{(table['1D'] > 0).sum()} of {len(table)}"),
        ("Best today", best["Ticker"], None, f.signed_percent(best["1D"], 2)),
        ("Weakest today", worst["Ticker"], None, f.signed_percent(worst["1D"], 2)),
    ])
    if table["Updated"].nunique() > 1:
        st.caption("Stocks were last updated on different days. The Updated column shows each date.")

    changes = ["1D", "1W", "1M", "YTD", "1Y"]
    styled = table.style.format(
        {"Close": lambda v: f.price(v, symbol), **dict.fromkeys(changes, f.signed_percent)}
    ).map(_change_color, subset=changes)
    st.caption("Select a row to open that stock.")
    choice = st.dataframe(
        styled, key=f"overview_table_{market}", on_select="rerun", selection_mode="single-row",
        hide_index=True, width="stretch",
        height=36 * (len(table) + 1) + 2 if len(table) < 18 else 640,
        column_config={
            "Trend (3M)": st.column_config.LineChartColumn(color=theme.ACCENT, width="small"),
            "52W position": st.column_config.ProgressColumn(
                format="percent", min_value=0.0, max_value=1.0, color=theme.ACCENT,
                help="0% is the 52-week low, 100% the 52-week high."),
            "RSI 14": st.column_config.NumberColumn(format="%.0f"),
            "Volatility (60D)": st.column_config.NumberColumn(format="percent", help="Annualised, last 60 sessions."),
            "Updated": st.column_config.DateColumn(format="DD MMM YYYY"),
        },
    )
    picked = choice.selection.rows
    if picked and "stock_page" in st.session_state:
        st.session_state["active_ticker"] = table["Ticker"].iloc[picked[0]]
        ui.save("active_ticker")
        st.switch_page(st.session_state["stock_page"])
