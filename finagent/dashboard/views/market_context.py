"""Macro backdrop and news flow."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from finagent.dashboard import components as ui
from finagent.dashboard import data, theme, universe
from finagent.dashboard.charts import context as context_charts
from finagent.dashboard.charts import risk as risk_charts
from finagent.analysis import analytics, point_in_time

INDICATORS = {
    "US": {
        "fed_funds_rate": ("Fed funds rate", "%"),
        "us_interest_rate": ("US 10-year yield", "%"),
        "us_inflation": ("US inflation, a year", "%"),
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
YEARLY = {c for c, lag in point_in_time.MACRO_LAG.items() if lag > 365}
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
        if not data.is_demo():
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
    region = st.segmented_control("Economy", list(INDICATORS), required=True, label_visibility="collapsed",
                                  format_func=universe.MARKET_NAMES.get, **ui.kept("macro_region", "US"))
    series = INDICATORS[region]
    macro = macro.assign(us_inflation=_inflation(macro))
    present = [c for c in series if c in macro and macro[c].notna().any()]
    if not present:
        st.info("No indicators were collected for this economy.")
    # Separate charts, unlike subplots, stack on a narrow screen.
    for start in range(0, len(present), 3):
        for slot, column in zip(st.columns(3), present[start:start + 3]):
            label, suffix = series[column]
            with slot, st.container(border=True, key=f"card_macro_{region}_{column}"):
                known = macro.set_index("date")[column].dropna()
                if column in YEARLY:
                    years = _by_year(known, column)
                    value, note = f"{years.iloc[-1]:,.2f}{suffix}", f"figure for {years.index[-1]}, published yearly"
                    fig = context_charts.macro_bars(years, label, suffix)
                else:
                    value, note = _reading(known, suffix)
                    fig = context_charts.macro_line(macro, column, label, suffix)
                st.html(f"<div class='fa-cell plain'><span>{label}</span><b class='fa-num'>{value}</b>"
                        f"<small>{note}</small></div>")
                st.plotly_chart(fig, width="stretch", theme=None, key=f"macro_{region}_{column}",
                                config=ui.PLOT_CONFIG)
    note = "" if region != "US" or "us_inflation" in present else \
        " US inflation needs a price index from a year earlier, which is not on file for this day."
    st.caption(f"A line with steps holds the last published value until the next release.{note}")

    with st.expander("Indicator data"):
        st.dataframe(macro[["date", *present]].iloc[::-1].rename(columns={c: series[c][0] for c in present}),
                     width="stretch", hide_index=True)

    pick_ticker, pick_factor = st.columns(2)
    with pick_ticker:
        ticker = ui.ticker_picker(f"macro_ticker_{region}", market=region)
    if ticker is None:
        return
    factor = pick_factor.selectbox("Overlay", sorted((c for c in FACTORS if c in macro),
                                                           key=lambda c: c != "vn_fx_rate" if region == "VN" else 0),
                                   format_func=FACTOR_LABELS.get, key=f"macro_overlay_{region}")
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


def _inflation(macro: pd.DataFrame) -> pd.Series:
    """Change of the US price index from the same month a year earlier, in percent.

    The file repeats the last index until the next release. A month that only repeats the one before has no
    figure of its own yet, so it keeps the last known rate.
    """
    if "us_cpi" not in macro:
        return pd.Series(float("nan"), macro.index)
    # On a past day the dates are those of the release.
    lag = pd.Timedelta(days=point_in_time.MACRO_LAG["us_cpi"] if data.as_of() else 0)
    months = (macro["date"] - lag).dt.to_period("M")
    index = pd.to_numeric(macro["us_cpi"], errors="coerce").groupby(months).last().dropna()
    index = index[index.diff() != 0]
    rate = (index / index.reindex(index.index - 12).to_numpy() - 1) * 100
    return months.map(rate.dropna().reindex(sorted(months.unique()), method="ffill"))


def _by_year(series: pd.Series, column: str) -> pd.Series:
    """Yearly figures by the year they describe. On a past day the dates are those of the release."""
    changes = series[series.diff().fillna(1) != 0]
    lag = pd.Timedelta(days=point_in_time.MACRO_LAG[column] if data.as_of() else 0)
    return changes.groupby((changes.index - lag).year).last()


def _reading(series: pd.Series, suffix: str) -> tuple[str, str]:
    """Latest value, and what it was before: a year ago for daily series, else the previous figure."""
    def show(value: float) -> str:
        return f"{value:,.{0 if abs(value) >= 1000 else 2}f}{suffix}"

    changes = series[series.diff().fillna(0) != 0]
    if changes.empty:
        return show(series.iloc[-1]), f"unchanged since {series.index[0]:%b %Y}"
    if len(changes) < len(series) / 4:
        return show(series.iloc[-1]), f"{show(series[:changes.index[-1]].iloc[-2])} until {changes.index[-1]:%b %Y}"
    past = series[:series.index[-1] - pd.DateOffset(years=1)]
    place = len(past) - 1 if len(past) else 0
    return show(series.iloc[-1]), f"{show(series.iloc[place])} in {series.index[place]:%b %Y}"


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
    ui.remember("news_tickers", [])
    st.session_state["news_tickers"] = [t for t in st.session_state["news_tickers"] if t in tickers]
    chosen = a.multiselect("Tickers", tickers, key="news_tickers", on_change=ui.save, args=("news_tickers",),
                           placeholder="All stocks", format_func=ui.stock_label) or tickers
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
        general = int((view["event_type"].fillna("general") == "general").sum())
        ui.chart_card("Topics", context_charts.event_bars(view), key="news_events",
                      empty="None of these headlines matches a topic.",
                      caption=f"{general} of {len(view)} articles match no topic." if general else None)

    st.subheader(f"Headlines ({len(view)})", anchor=False)
    with st.container(border=True, height=560):
        ui.headlines(view.sort_values("date", ascending=False).head(100))
