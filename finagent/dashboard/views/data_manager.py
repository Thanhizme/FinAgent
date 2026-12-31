"""Load and refresh market data."""

from __future__ import annotations

from datetime import date

import pandas as pd
import streamlit as st

from finagent.dashboard import components as ui
from finagent.dashboard import data, universe

MAX_PER_RUN = 12
STARTERS = {
    "US": ["AAPL", "AMZN", "COST", "GOOGL", "JPM", "LLY", "META", "MSFT", "NVDA", "TSLA", "V", "XOM"],
    "VN": ["FPT", "GAS", "HPG", "MBB", "MSN", "MWG", "SSI", "TCB", "VCB", "VHM", "VIC", "VNM"],
}


def render() -> None:
    ui.page_header("Data", "The stocks in this demo" if data.is_demo() else
                   "Load tickers into your workspace or bring them up to date")
    ui.load_result()
    if data.is_demo():
        st.caption("To add a stock, pick it on the Stock or Compare page. It then appears on every page.")
    else:
        _update_all()
        _loader()
    _workspace()
    logs = st.session_state.get("pipeline_logs")
    if logs:
        with st.expander("Last pipeline log", expanded=not st.session_state.get("pipeline_ok", True)):
            st.code(logs[-20000:], language=None, height=400)


def _update_all() -> None:
    """Bring every loaded stock up to the last session, one market at a time."""
    loaded = {m: data.loaded_tickers(m) for m in universe.SECTORS}
    count = sum(map(len, loaded.values()))
    if not count or data.last_session() is None:
        return
    note, action = st.columns([5, 1], vertical_alignment="center")
    note.caption(f"{count} stocks loaded, with prices to {data.last_session():%d %b %Y}." + _late_sessions(loaded))
    asked = action.button("Update all", icon=":material/update:", width="stretch", key="update_all_here")
    if asked or st.session_state.pop("update_all_now", False):
        groups = [group[i:i + MAX_PER_RUN] for group in loaded.values() for i in range(0, len(group), MAX_PER_RUN)]
        ui.run_and_report(groups, *ui.default_window())


def _late_sessions(loaded: dict[str, list[str]]) -> str:
    """Say so when the index already has sessions that Yahoo has not published for the stocks."""
    notes = []
    for market, tickers in loaded.items():
        index = data.benchmark(market)
        ends = [r[1] for t in tickers if (r := data.stored_range(t))]
        if index is None or not ends or data.as_of():
            continue
        newest = index["date"].iloc[-1].date()
        if max(ends) < newest:
            notes.append(f" The {data.benchmark_name(market)} runs to {newest:%d %b %Y}, but the stocks loaded from "
                         f"{universe.MARKET_NAMES[market]} end on {max(ends):%d %b}. If an update does not change "
                         "that, Yahoo has no trades for the later sessions yet.")
    return "".join(notes)


def _loader() -> None:
    with st.container(border=True):
        with st.container(horizontal=True, vertical_alignment="center"):
            st.caption("Fill in the best known companies", width="content")
            for name, tickers in STARTERS.items():
                st.button(universe.MARKET_NAMES[name], icon=":material/bolt:", key=f"starter_{name}",
                          on_click=_choose, args=(name, tickers))
        a, b = st.columns([1, 4])
        market = a.selectbox("Market", list(universe.SECTORS), key="load_market",
                             format_func=universe.MARKET_NAMES.get)
        sector = b.selectbox("Sector", ["All sectors", *universe.SECTORS[market]], key=f"load_sector_{market}")
        options = universe.tickers_in(market) if sector == "All sectors" else universe.SECTORS[market][sector]
        key = f"load_tickers_{market}"
        kept = st.session_state.get(key, [])
        picked = st.multiselect(
            "Tickers", sorted({*options, *kept}), key=key, max_selections=MAX_PER_RUN, format_func=ui.stock_label,
            placeholder=f"Choose up to {MAX_PER_RUN}",
            help="Load tickers you want to compare in one run, so they share dates, benchmark and news.",
        )
        extra = ""
        if market == "US":
            extra = st.text_input("Other US symbols", key="load_extra", placeholder="NVDA, COST",
                                  help="Any Yahoo Finance symbol, separated by commas or spaces.")
        first, last = ui.default_window()
        c, d = st.columns(2)
        start = c.date_input("From", first, max_value=date.today(), key="load_start", format="YYYY-MM-DD",
                             help="MA 200 and one-year metrics need at least a year of history.")
        end = d.date_input("To", last, max_value=date.today(), key="load_end", format="YYYY-MM-DD")

        typed, rejected = universe.parse_tickers(extra)
        wrong_market = [t for t in typed if universe.market_of(t) != market]
        tickers = list(dict.fromkeys([*picked, *(t for t in typed if t not in wrong_market)]))
        problem = None
        if rejected:
            problem = f"Not a valid symbol: {', '.join(rejected)}"
        elif wrong_market:
            problem = f"Pick these from the Vietnamese market instead: {', '.join(wrong_market)}"
        elif len(tickers) > MAX_PER_RUN:
            problem = f"Load at most {MAX_PER_RUN} tickers per run."
        elif start >= end:
            problem = "The From date must be before the To date."
        if problem:
            st.error(problem)
        if st.button("Load data", type="primary", disabled=not tickers or problem is not None):
            ui.run_and_report([tickers], start, end)
        st.caption("A run takes about a minute. It also updates the index, macro and news for these stocks.")


def _choose(market: str, tickers: list[str]) -> None:
    st.session_state["load_market"] = market
    st.session_state[f"load_sector_{market}"] = "All sectors"
    st.session_state[f"load_tickers_{market}"] = tickers


def _workspace() -> None:
    st.subheader("Workspace", anchor=False)
    rows = []
    for ticker in data.loaded_tickers():
        frame, statements = data.stored(ticker)
        if frame is None:
            continue
        rows.append({
            "Ticker": ticker, "Name": universe.name_of(ticker),
            "Market": universe.MARKET_NAMES[universe.market_of(ticker)], "Sector": data.sector_label(ticker),
            "From": frame["date"].iloc[0], "To": frame["date"].iloc[-1], "Sessions": len(frame),
            "Quarters": 0 if statements is None else len(statements),
        })
    if not rows:
        st.info("Your workspace is empty. Pick a few tickers above and load them.")
        return
    dates = st.column_config.DateColumn(format="DD MMM YYYY")
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch",
                 placeholder="", column_config={"From": dates, "To": dates})
