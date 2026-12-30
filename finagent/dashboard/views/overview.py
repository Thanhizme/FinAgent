"""Workspace at a glance."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from finagent.dashboard import components as ui
from finagent.dashboard import data, formatting as f, theme, universe
from finagent.analysis import analytics


# Label -> (snapshot key or table column, shown as a percentage).
FILTERS = {
    "P/E": ("pe", False), "P/B": ("pb", False), "ROE (%)": ("roe", True),
    "Net margin (%)": ("net_margin", True), "Revenue growth (%)": ("revenue_growth", True),
    "Debt / equity": ("debt_to_equity", False), "FCF yield (%)": ("fcf_yield", True),
    "RSI 14": ("RSI 14", False), "Volatility (%)": ("Volatility (60D)", True),
    "1-year return (%)": ("1Y", True),
}


def _change_color(value: float) -> str:
    if pd.isna(value) or abs(value) < 0.0005:
        return ""
    return f"color: {'#2fc447' if value > 0 else '#f0696a'}"


def render() -> None:
    markets = [m for m in universe.SECTORS if data.loaded_tickers(m)]
    ui.page_header("Overview", "Compare US and Vietnamese stocks on price, risk, fundamentals and valuation")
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
            "52W position": (closes.iloc[-1] - low) / (high - low) * 100 if high > low else None,
            "RSI 14": pd.to_numeric(frame.get("rsi_14"), errors="coerce").iloc[-1] if "rsi_14" in frame else None,
            "Volatility (60D)": closes.pct_change().tail(60).std() * analytics.TRADING_DAYS ** 0.5,
            "Updated": closes.index[-1],
            **data.snapshot(ticker),
        })
    table = pd.DataFrame(rows)
    if table.empty:
        ui.empty_workspace()
        return

    benchmark = data.benchmark(market)
    if benchmark is not None:
        index_closes = analytics.close_series(benchmark)
        index_card = (data.benchmark_name(market), f"{index_closes.iloc[-1]:,.0f}",
                      f"Close on {index_closes.index[-1]:%d %b %Y}",
                      f.signed_percent(index_closes.pct_change().iloc[-1], 2))
    else:
        index_card = (data.benchmark_name(market), f.MISSING,
                      "Load a stock from this market to add its index.")
    best, worst = table.loc[table["1D"].idxmax()], table.loc[table["1D"].idxmin()]
    ui.metric_row([
        index_card,
        ("Up last session", f"{(table['1D'] > 0).sum()} of {len(table)}"),
        ("Best last session", best["Ticker"], None, f.signed_percent(best["1D"], 2)),
        ("Worst last session", worst["Ticker"], None, f.signed_percent(worst["1D"], 2)),
    ])
    if table["Updated"].nunique() > 1:
        st.caption("Stocks were last updated on different days. The Updated column shows each date.")

    view = st.segmented_control("Show", ["Price", "Fundamentals"], required=True,
                                **ui.kept("overview_view", "Price"))
    table = _filtered(table, market)
    if table.empty:
        st.info("No stock matches these filters. Widen a limit or remove a filter.")
        return
    st.caption("Select a row to open that stock.")
    choice = _price_table(table, symbol, market) if view == "Price" else _fundamental_table(table, symbol, market)
    picked = choice.selection.rows
    if picked and "stock_page" in st.session_state:
        st.session_state["active_ticker"] = table["Ticker"].iloc[picked[0]]
        ui.save("active_ticker")
        st.switch_page(st.session_state["stock_page"])


def _filtered(table: pd.DataFrame, market: str) -> pd.DataFrame:
    """Narrow the table by sector and by limits on any metric in ``FILTERS``."""
    with st.expander("Filter stocks", icon=":material/filter_alt:",
                     expanded=bool(st.session_state.get("_saved_overview_filters"))):
        a, b = st.columns(2)
        sectors = sorted(table["Sector"].unique())
        key = f"overview_sectors_{market}"
        ui.remember(key, [])
        st.session_state[key] = [s for s in st.session_state[key] if s in sectors]
        chosen = a.multiselect("Sectors", sectors, key=key, on_change=ui.save, args=(key,), placeholder="All sectors")
        metrics = b.multiselect("Metrics", list(FILTERS), **ui.kept("overview_filters", []),
                                placeholder="Choose metrics to limit")
        limits = {}
        for start in range(0, len(metrics), 3):
            for slot, label in zip(st.columns(3), metrics[start:start + 3]):
                low, high = slot.columns(2)
                limits[label] = tuple(
                    side.number_input(f"{label} {word}", value=None, placeholder="No limit",
                                      **ui.kept(f"overview_{word}_{label}", None))
                    for side, word in ((low, "min"), (high, "max"))
                )
    in_sector = table["Sector"].isin(chosen) if chosen else pd.Series(True, index=table.index)
    keep, unknown = in_sector.copy(), pd.Series(False, index=table.index)
    for label, (low, high) in limits.items():
        if low is None and high is None:
            continue
        column, is_percent = FILTERS[label]
        values = pd.to_numeric(table[column], errors="coerce") * (100 if is_percent else 1)
        unknown |= values.isna()
        keep &= values.between(float("-inf") if low is None else low, float("inf") if high is None else high)
    if not keep.all():
        note = f"{keep.sum()} of {len(table)} stocks match."
        left_out = table.loc[unknown & in_sector, "Ticker"].tolist()
        if left_out:
            note += f" Left out because a filtered metric is N/A: {', '.join(left_out)}."
        st.caption(note)
    return table[keep].reset_index(drop=True)


def _show(styled, table: pd.DataFrame, key: str, columns: dict):
    # The rows are part of the key, so a selection never carries over to a filtered table.
    return st.dataframe(
        styled, key=f"{key}_{hash(tuple(table['Ticker']))}", on_select="rerun", selection_mode="single-row",
        hide_index=True, width="stretch", column_config=columns,
        placeholder=f.MISSING,
        height=36 * (len(table) + 1) + 2 if len(table) < 18 else 640,
    )


def _fundamental_table(table: pd.DataFrame, symbol: str, market: str):
    columns = {
        "market_cap": ("Market cap", lambda v: f.compact(v, symbol)),
        "pe": ("P/E", f.multiple), "pb": ("P/B", f.multiple), "ps": ("P/S", f.multiple),
        "roe": ("ROE", f.percent), "net_margin": ("Net margin", f.percent),
        "revenue_growth": ("Revenue growth", f.signed_percent),
        "debt_to_equity": ("Debt / equity", f.number), "fcf_yield": ("FCF yield", f.percent),
    }
    shown = table[["Ticker", "Sector", *columns]].rename(columns={k: label for k, (label, _) in columns.items()})
    styled = shown.style.format(dict(columns.values()))
    return _show(styled, table, f"overview_fundamentals_{market}", {})


def _price_table(table: pd.DataFrame, symbol: str, market: str):
    changes = ["1D", "1W", "1M", "YTD", "1Y"]
    table = table[["Ticker", "Sector", "Close", *changes, "Trend (3M)", "52W position", "RSI 14",
                   "Volatility (60D)", "Updated"]]
    styled = table.style.format(
        {"Close": lambda v: f.price(v, symbol), **dict.fromkeys(changes, f.signed_percent),
         "Volatility (60D)": f.percent}
    ).map(_change_color, subset=changes)
    return _show(
        styled, table, f"overview_table_{market}", {
            "Trend (3M)": st.column_config.LineChartColumn(color=theme.ACCENT, width="small"),
            "52W position": st.column_config.ProgressColumn(
                format="%.0f%%", min_value=0, max_value=100, color=theme.ACCENT,
                help="0% is the 52-week low, 100% the 52-week high."),
            "RSI 14": st.column_config.NumberColumn(format="%.0f"),
            "Volatility (60D)": st.column_config.NumberColumn(help="Annualised, last 60 sessions."),
            "Updated": st.column_config.DateColumn(format="DD MMM YYYY"),
        },
    )
