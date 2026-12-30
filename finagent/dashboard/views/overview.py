"""Workspace at a glance."""

from __future__ import annotations

import html
from urllib.parse import urlencode

import pandas as pd
import streamlit as st

from finagent.dashboard import components as ui
from finagent.dashboard import data, formatting as f, theme, universe
from finagent.dashboard.charts import market as market_charts
from finagent.analysis import analytics

CHANGES = ["1D", "1W", "1M", "YTD", "1Y"]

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
    return f"color: {theme.UP_TEXT if value > 0 else theme.DOWN_TEXT}"


def render() -> None:
    markets = [m for m in universe.SECTORS if data.loaded_tickers(m)]
    ui.page_header("Market overview", "Your stocks at a glance: what moved, how much, and why it might matter")
    if not markets:
        ui.empty_workspace()
        return
    ui.data_notice()
    market = markets[0]
    if len(markets) > 1:
        market = st.segmented_control("Market", markets, required=True, label_visibility="collapsed",
                                      format_func=universe.MARKET_NAMES.get, **ui.kept("overview_market", markets[0], markets))
    symbol = universe.currency_symbol(market)
    table = _stocks(market)
    if table.empty:
        ui.empty_workspace()
        return

    _headline_figures(table, market)
    left, right = st.columns([1.75, 1])
    with left:
        _index_card(table, market)
    with right:
        _movers(table)
    _heatmap(table, symbol)
    _table(table, symbol, market)
    _headlines(table)


def _stocks(market: str) -> pd.DataFrame:
    tickers = data.loaded_tickers(market)
    return _measure(str(data.folder()), tickers, [data.version(t) for t in tickers], data.version(f"benchmark_{market}"))


@st.cache_data(show_spinner="Measuring your stocks", max_entries=32)
def _measure(folder: str, tickers: list[str], versions: list[tuple], index_version: tuple) -> pd.DataFrame:
    # The versions hold the chosen day and the file times, so new data or another day is measured again.
    rows = []
    for ticker in tickers:
        frame = data.prices(ticker)
        if frame is None:
            continue
        closes = analytics.close_series(frame)
        if len(closes) < 2:
            continue
        low, high = analytics.year_range(frame)
        rows.append({
            "Ticker": ticker,
            "Name": universe.name_of(ticker),
            "Sector": data.sector_label(ticker),
            "Close": closes.iloc[-1],
            "1D": closes.iloc[-1] / closes.iloc[-2] - 1,
            **{k: v for k, v in analytics.trailing_returns(closes).items() if k in CHANGES},
            "Trend (3M)": analytics.slice_period(closes, "3M").round(2).tolist(),
            "52W position": (closes.iloc[-1] - low) / (high - low) * 100 if high > low else None,
            "RSI 14": pd.to_numeric(frame.get("rsi_14"), errors="coerce").iloc[-1] if "rsi_14" in frame else None,
            "Volatility (60D)": closes.pct_change().tail(60).std() * analytics.TRADING_DAYS ** 0.5,
            "Updated": closes.index[-1],
            **data.snapshot(ticker),
        })
    return pd.DataFrame(rows)


def _headline_figures(table: pd.DataFrame, market: str) -> None:
    items, frame = [], data.benchmark(market)
    if frame is None or len(analytics.close_series(frame)[:table["Updated"].max()]) < 2:
        items.append((data.benchmark_name(market), f.MISSING, "Load a stock to add it"))
    else:
        # The index can be a day ahead of the stocks. Both have to show the same session.
        closes = analytics.close_series(frame)[:table["Updated"].max()]
        change = closes.pct_change().iloc[-1]
        items.append((data.benchmark_name(market), f"{closes.iloc[-1]:,.0f}",
                      f"{f.signed_percent(change, 2)} on {closes.index[-1]:%d %b}", change))
    rising = int((table["1D"] > 0).sum())
    items.append(("Rising", f"{rising} of {len(table)}", f"on {table['Updated'].max():%d %b}"))
    for label, column in (("Median 1 month", "1M"), ("Median year to date", "YTD")):
        middle = table[column].median()
        items.append((label, f.signed_percent(middle), f"{(table[column] > 0).sum()} of {len(table)} up"))
    sectors = table.groupby("Sector")["1M"].mean().dropna().sort_values()
    if len(sectors) > 1:
        for label, place in (("Strongest sector, 1M", -1), ("Weakest sector, 1M", 0)):
            items.append((label, sectors.index[place], f.signed_percent(sectors.iloc[place]), sectors.iloc[place]))
    ui.stat_strip(items)


def _index_card(table: pd.DataFrame, market: str) -> None:
    name, frame = data.benchmark_name(market), data.benchmark(market)
    with st.container(border=True, key="card_overview_index"):
        period = ui.card_title(f"{name} and your stocks", "Period", ["1M", "3M", "6M", "YTD", "1Y"],
                               "overview_period", "6M")
        closes = {t: analytics.close_series(data.prices(t)) for t in table["Ticker"]}
        lines = pd.DataFrame(closes).sort_index()
        lines = analytics.slice_period(lines.ffill(), period)
        if wanted := {"1M": 1, "3M": 3, "6M": 6, "1Y": 12}.get(period):
            if len(lines) and lines.index[0] > lines.index[-1] - pd.DateOffset(months=wanted) + pd.Timedelta(days=10):
                st.caption(f"The history starts on {lines.index[0]:%d %b %Y}.")
        # Equal parts bought on the first day and then left alone. The part of a later listing waits as cash.
        lines = lines.bfill()
        basket = (lines / lines.iloc[0]).mean(axis=1).rename("Your stocks")
        both = basket.to_frame()
        if frame is not None:
            index = analytics.align_benchmark(analytics.close_series(frame), basket.index)
            both.insert(0, name, index)
        both = both.dropna()
        if len(both) < 2:
            st.info("Not enough shared history for this period.")
            return
        both = both / both.iloc[0] - 1
        st.plotly_chart(market_charts.index_line(both, both.columns[0]), width="stretch", theme=None,
                        key="overview_index", config=ui.PLOT_CONFIG)


def _movers(table: pd.DataFrame) -> None:
    with st.container(border=True, key="card_overview_movers"):
        period = ui.card_title("Movers", "Movers over", ["1D", "1W", "1M"], "overview_movers", "1D")
        known = table.dropna(subset=[period]).sort_values(period, ascending=False)
        count = min(4, max(len(known) // 2, 1))
        chosen = known if len(known) <= 2 * count else pd.concat([known.head(count), known.tail(count)])
        widest = chosen[period].abs().max() or 1.0
        rows = []
        for row in chosen.itertuples():
            value = getattr(row, "_" + str(table.columns.get_loc(period) + 1))
            side = ui.direction(value)
            rows.append(
                f"<a class='fa-mover' href='{html.escape(_stock_link(row.Ticker), quote=True)}' target='_self'>"
                f"<b>{html.escape(row.Ticker)}</b><span>{html.escape(row.Name or row.Sector)}</span>"
                f"<i><u class='{side}' style='width:{abs(value) / widest:.0%}'></u></i>"
                f"<em class='fa-num {side}'>{f.signed_percent(value, 2)}</em></a>")
        st.html("".join(rows))


def _stock_link(ticker: str) -> str:
    day = data.as_of()
    return "stock?" + urlencode({"ticker": ticker, **({"asof": day.isoformat()} if day else {})})


def _heatmap(table: pd.DataFrame, symbol: str) -> None:
    if len(table) < 3:
        return
    with st.container(border=True, key="card_overview_heatmap"):
        period = ui.card_title("Heatmap", "Heatmap change over", CHANGES, "overview_heat", "1D")
        fig = market_charts.treemap(table, period, symbol)
        if fig is None:
            st.info("Not enough history for this period.")
            return
        st.plotly_chart(fig, width="stretch", theme=None, key="overview_treemap", config={"displayModeBar": False})
        sized = "Bigger tiles are larger companies. " if table["market_cap"].notna().any() else \
            "Market values are not known for this day, so all tiles have the same size. "
        st.caption(sized + "Colour shows the change over the chosen period.")


def _table(table: pd.DataFrame, symbol: str, market: str) -> None:
    view = ui.card_title("All stocks", "Show", ["Price", "Fundamentals"], "overview_view", "Price")
    if table["Updated"].nunique() > 1:
        st.caption("Stocks were last updated on different days. The Updated column shows each date.")
    watched = data.watchlist()
    if table["Ticker"].isin(watched).any() and st.toggle("Only my watchlist", **ui.kept("overview_watched", False)):
        table = table[table["Ticker"].isin(watched)].reset_index(drop=True)
    table = _filtered(table, market)
    if table.empty:
        st.info("No stock matches these filters. Widen a limit or remove a filter.")
        return
    choice = _price_table(table, symbol, market) if view == "Price" else _fundamental_table(table, symbol, market)
    st.caption("Click any cell to open that stock. Click a column name to sort. The star on a stock's page adds it "
               "to your watchlist.")
    if view == "Fundamentals" and table["revenue_growth"].isna().any():
        st.caption("Revenue growth is N/A where the source has no figure for the same quarter last year.")
    cells = choice.selection.cells
    if cells and "stock_page" in st.session_state:
        ui.open_stock(table["Ticker"].iloc[cells[0][0]])


def _headlines(table: pd.DataFrame) -> None:
    news = data.news()
    if news is None:
        return
    latest = news[news["ticker"].isin(table["Ticker"])].sort_values("date", ascending=False).head(6)
    if latest.empty:
        return
    with st.container(border=True, key="card_overview_news"):
        st.markdown("**Latest headlines**")
        ui.headlines(latest, summary=False)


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
        styled, key=f"{key}_{hash(tuple(table['Ticker']))}", on_select="rerun", selection_mode="single-cell",
        hide_index=True, width="stretch",
        # Narrow enough for a phone to show the last change next to the price.
        column_config={"Ticker": st.column_config.TextColumn(pinned=True, width=70),
                       "Name": st.column_config.TextColumn(width=130), **columns},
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
    shown = table[["Ticker", "Name", *columns]].rename(columns={k: label for k, (label, _) in columns.items()})
    styled = shown.style.format(dict(columns.values()))
    return _show(styled, table, f"overview_fundamentals_{market}", {})


def _price_table(table: pd.DataFrame, symbol: str, market: str):
    changes = CHANGES
    # A metric used as a filter is shown, so that the result can be checked.
    extra = {label: FILTERS[label] for label in st.session_state.get("overview_filters", [])
             if FILTERS[label][0].islower()}
    table = table.assign(**{label: table[key] for label, (key, _) in extra.items()})
    table = table[["Ticker", "Name", "Close", *changes, *extra, "Trend (3M)", "52W position", "RSI 14",
                   "Volatility (60D)", "Sector", "Updated"]]
    styled = table.style.format(
        {"Close": lambda v: f.price(v, symbol), **dict.fromkeys(changes, f.signed_percent),
         "Volatility (60D)": f.percent,
         **{label: f.percent if is_percent else f.number for label, (_, is_percent) in extra.items()}}
    ).map(_change_color, subset=changes)
    return _show(
        styled, table, f"overview_table_{market}", {
            "Close": st.column_config.Column(width=92), "1D": st.column_config.Column(width=62),
            "Trend (3M)": st.column_config.LineChartColumn(color=theme.ACCENT, width="small"),
            "52W position": st.column_config.ProgressColumn(
                format="%.0f%%", min_value=0, max_value=100, color=theme.ACCENT,
                help="0% is the 52-week low, 100% the 52-week high."),
            "RSI 14": st.column_config.NumberColumn(format="%.0f"),
            "Volatility (60D)": st.column_config.NumberColumn(help="Annualised, last 60 sessions."),
            "Updated": st.column_config.DateColumn(format="DD MMM YYYY"),
        },
    )
