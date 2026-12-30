"""Load and refresh market data."""

from __future__ import annotations

from datetime import date

import pandas as pd
import streamlit as st

from finagent.dashboard import components as ui
from finagent.dashboard import data, universe

MAX_PER_RUN = 12


def render() -> None:
    ui.page_header("Data", "The stocks in this demo" if data.is_demo() else
                   "Load tickers into your workspace or bring them up to date")
    ui.load_result()
    if data.is_demo():
        st.caption("To add a stock, pick it on the Stock or Compare page. It then appears on every page.")
    else:
        _loader()
    _workspace()
    logs = st.session_state.get("pipeline_logs")
    if logs:
        with st.expander("Last pipeline log", expanded=not st.session_state.get("pipeline_ok", True)):
            st.code(logs[-20000:], language=None, height=400)


def _loader() -> None:
    with st.container(border=True):
        a, b = st.columns([1, 4])
        market = a.selectbox("Market", list(universe.SECTORS), key="load_market")
        sector = b.selectbox("Sector", ["All sectors", *universe.SECTORS[market]], key=f"load_sector_{market}")
        options = universe.tickers_in(market) if sector == "All sectors" else universe.SECTORS[market][sector]
        key = f"load_tickers_{market}"
        kept = st.session_state.get(key, [])
        picked = st.multiselect(
            "Tickers", sorted({*options, *kept}), key=key, max_selections=MAX_PER_RUN,
            help="Load tickers you want to compare in one run, so they share dates, benchmark and news.",
        )
        extra = ""
        if market == "US":
            extra = st.text_input("Other US symbols", key="load_extra", placeholder="NVDA, COST",
                                  help="Any Yahoo Finance symbol, separated by commas or spaces.")
        first, last = ui.default_window()
        c, d = st.columns(2)
        start = c.date_input("From", first, max_value=date.today(), key="load_start",
                             help="MA 200 and one-year metrics need at least a year of history.")
        end = d.date_input("To", last, max_value=date.today(), key="load_end")

        typed, rejected = universe.parse_tickers(extra)
        wrong_market = [t for t in typed if universe.market_of(t) != market]
        tickers = list(dict.fromkeys([*picked, *(t for t in typed if t not in wrong_market)]))
        problem = None
        if rejected:
            problem = f"Not a valid symbol: {', '.join(rejected)}"
        elif wrong_market:
            problem = f"Pick these from the VN market instead: {', '.join(wrong_market)}"
        elif len(tickers) > MAX_PER_RUN:
            problem = f"Load at most {MAX_PER_RUN} tickers per run."
        elif start >= end:
            problem = "The From date must be before the To date."
        if problem:
            st.error(problem)
        if st.button("Load data", type="primary", disabled=not tickers or problem is not None):
            ui.run_and_report(tickers, start, end)
        st.caption("A run takes about a minute. It also updates the index, macro and news for these stocks.")


def _workspace() -> None:
    st.subheader("Workspace", anchor=False)
    rows = []
    for ticker in data.loaded_tickers():
        frame = data.prices(ticker)
        if frame is None:
            continue
        statements = data.fundamentals(ticker)
        rows.append({
            "Ticker": ticker, "Market": universe.market_of(ticker), "Sector": data.sector_label(ticker),
            "From": frame["date"].iloc[0], "To": frame["date"].iloc[-1], "Sessions": len(frame),
            "Quarters": 0 if statements is None else len(statements),
        })
    if not rows:
        st.info("Your workspace is empty. Pick a few tickers above and load them.")
        return
    dates = st.column_config.DateColumn(format="DD MMM YYYY")
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch",
                 column_config={"From": dates, "To": dates})
