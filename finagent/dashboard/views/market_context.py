"""Macro backdrop and news flow."""

from __future__ import annotations

import html

import pandas as pd
import streamlit as st

from finagent.dashboard import components as ui
from finagent.dashboard import data, theme
from finagent.dashboard.charts import context as context_charts
from finagent.dashboard.charts import risk as risk_charts
from finagent.analysis import analytics

INDICATORS = {
    "US": {
        "fed_funds_rate": ("Fed funds rate", "%"),
        "us_interest_rate": ("US 10-year yield", "%"),
        "us_cpi": ("US CPI index", ""),
        "us_gdp_growth": ("US GDP growth", "%"),
        "us_fx_rate": ("US dollar index", ""),
        "oil_price": ("Crude oil (USD)", ""),
    },
    "VN": {
        "vn_interest_rate": ("Lending rate", "%"),
        "vn_cpi": ("CPI inflation", "%"),
        "vn_gdp_growth": ("GDP growth", "%"),
        "vn_fx_rate": ("USD/VND", ""),
        "vn_unemployment": ("Unemployment", "%"),
        "oil_price": ("Crude oil (USD)", ""),
    },
}
FACTORS = {"oil_price": "pct", "us_fx_rate": "pct", "us_interest_rate": "diff", "vn_fx_rate": "pct"}
FACTOR_LABELS = {
    "oil_price": "Crude oil", "us_fx_rate": "US dollar index",
    "us_interest_rate": "US 10-year yield", "vn_fx_rate": "USD/VND",
}


def title() -> str:
    """The demo has no headlines, because publishers do not allow them to be redistributed."""
    return "Macro" if data.is_demo() else "Macro & News"


def render() -> None:
    ui.page_header(title(), "What is moving around your stocks")
    if data.using_sample() and data.news() is None:
        _macro()
        st.caption("Headlines appear here once you load your own stocks with a NewsAPI key.")
        return
    macro_tab, news_tab = st.tabs(["Macro", "News"])
    with macro_tab:
        _macro()
    with news_tab:
        _news()


def _macro() -> None:
    macro = data.macro()
    if macro is None and data.as_of():
        st.info("No economic data on file for this day.")
        return
    if macro is None:
        st.info("No macro data yet. It is collected with every data load.")
        return
    region = st.segmented_control("Economy", ["US", "VN"], default="US", key="macro_region", required=True)
    series = INDICATORS[region]
    present = [c for c in series if c in macro and macro[c].notna().any()]
    st.caption("Monthly and yearly series look like steps because they hold their last published value.")
    if not present:
        st.info("No indicators were collected for this economy.")
    # Separate charts, unlike subplots, stack on a narrow screen.
    for start in range(0, len(present), 3):
        for slot, column in zip(st.columns(3), present[start:start + 3]):
            label, suffix = series[column]
            latest = macro[column].dropna().iloc[-1]
            with slot:
                ui.chart_card(f"{label} · {latest:,.2f}{suffix}",
                              context_charts.macro_line(macro, column, label, suffix), key=f"macro_{region}_{column}")

    with st.expander("Indicator data"):
        st.dataframe(macro[["date", *present]].iloc[::-1].rename(columns={c: series[c][0] for c in present}),
                     width="stretch", hide_index=True)

    pick_ticker, pick_factor = st.columns(2)
    with pick_ticker:
        ticker = ui.ticker_picker("macro_ticker")
    if ticker is None:
        return
    factor = pick_factor.selectbox("Overlay", [c for c in FACTORS if c in macro],
                                   format_func=FACTOR_LABELS.get, key="macro_overlay")
    if data.prices(ticker) is None:
        st.info(f"{ticker} has no prices up to the chosen day.")
        return
    closes = analytics.close_series(data.prices(ticker))
    left, right = st.columns([1, 1.3])
    sensitivity = analytics.macro_sensitivity(closes, macro, FACTORS)
    with left:
        ui.chart_card(
            f"{ticker} against macro moves", context_charts.sensitivity_bars(sensitivity, FACTOR_LABELS),
            key="macro_sensitivity", empty="Needs at least 20 weeks of overlapping history.",
            caption="Correlation of weekly returns with weekly changes. Small values mean little "
                    "relationship, and correlation does not show cause.",
        )
    with right:
        if factor:
            levels = pd.to_numeric(macro.set_index("date")[factor], errors="coerce")
            levels = levels[~levels.index.duplicated(keep="last")]
            both = pd.concat({ticker: closes, FACTOR_LABELS[factor]: levels}, axis=1, sort=True).ffill()
            both = both.reindex(closes.index).dropna()
            fig = None
            if len(both) > 1:
                fig = risk_charts.multi_line(both / both.iloc[0] * 100, {ticker: theme.ACCENT}, ".0f", ".1f", 340)
            ui.chart_card(f"{ticker} and {FACTOR_LABELS[factor]}, rebased to 100", fig, key="macro_overlay_chart")


def _news() -> None:
    news = data.news()
    if news is None:
        if data.as_of():
            st.info("No headlines on file up to this day.")
            return
        st.info("No news yet. Add NEWS_API_KEY to your .env file, then load data to collect headlines.")
        return
    first, last = news["date"].min(), news["date"].max()
    st.caption(f"Headlines from {first:%d %b %Y} to {last:%d %b %Y}, collected by a past data load. Sentiment "
               "is a keyword match on the headline, so read it as a rough signal.")
    newest_price = max((data.prices(t)["date"].iloc[-1] for t in data.loaded_tickers()
                        if data.prices(t) is not None), default=last)
    if (newest_price - last).days > 14:
        st.warning("These headlines are much older than your prices. Reload the tickers to refresh them.")
    tickers = sorted(news["ticker"].dropna().unique())
    a, b = st.columns(2)
    chosen = a.multiselect("Tickers", tickers, default=tickers, key=f"news_tickers_{'_'.join(tickers)}")
    moods = b.pills("Sentiment", ["positive", "neutral", "negative"], selection_mode="multi",
                    default=["positive", "neutral", "negative"], format_func=str.capitalize, key="news_moods")
    view = news[news["ticker"].isin(chosen) & news["sentiment"].isin(moods or [])]
    if view.empty:
        st.info("No headlines match these filters.")
        return

    left, right = st.columns([1.6, 1])
    with left:
        ui.chart_card("Articles by day and sentiment", context_charts.sentiment_timeline(view), key="news_timeline")
    with right:
        ui.chart_card("Topics", context_charts.event_bars(view), key="news_events")

    st.subheader(f"Headlines ({len(view)})", anchor=False)
    with st.container(border=True, height=560):
        rows = []
        for item in view.sort_values("date", ascending=False).head(100).itertuples():
            source = "" if pd.isna(item.source) else f" · {item.source}"
            summary = "" if pd.isna(item.summary) else str(item.summary)[:220]
            meta = f"{item.ticker} · {item.date:%d %b %Y}{source} · {item.sentiment.capitalize()}"
            rows.append(f"<div class='fa-news'><b>{html.escape(str(item.headline))}</b><br>"
                        f"<small>{html.escape(meta)}</small><br><small>{html.escape(summary)}</small></div>")
        st.html("".join(rows))
