"""Reusable page building blocks."""

from __future__ import annotations

import html
from datetime import date, timedelta

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from finagent.analysis import analytics, point_in_time
from finagent.dashboard import data, theme, universe

PLOT_CONFIG = {"displaylogo": False, "modeBarButtonsToRemove": ["lasso2d", "select2d", "autoScale2d"]}


def page_header(title: str, subtitle: str, tags: list[str] | None = None) -> None:
    st.title(title, anchor=False)
    chips = "".join(f"<span class='fa-tag'>{html.escape(t)}</span>" for t in tags or [])
    st.markdown(f"<p class='fa-sub'>{chips}{html.escape(subtitle)}</p>", unsafe_allow_html=True)


def remember(key: str, default):
    """Restore a widget's value after visiting another page.

    Streamlit drops widget state when the widget is not rendered, so the value
    is mirrored under a second key. Call before creating the widget.
    """
    # Assign even when the key exists: a value left by the same key on another
    # page is not picked up by this page's widget unless it is set again.
    st.session_state[key] = st.session_state.get(key, st.session_state.get(f"_saved_{key}", default))


def save(key: str) -> None:
    st.session_state[f"_saved_{key}"] = st.session_state[key]


def kept(key: str, default, options=None) -> dict:
    """Widget arguments that carry a setting across pages.

    ``options`` guards choices that can disappear, such as benchmark metrics.
    """
    remember(key, default)
    if options is not None and st.session_state[key] not in options:
        st.session_state[key] = default
    return {"key": key, "on_change": save, "args": (key,)}


def linked_tickers(name: str) -> list[str]:
    """Tickers asked for in the page address, such as ``?ticker=FPT``, once per address.

    Later choices on the page win until a different address is opened.
    """
    asked = st.query_params.get(name)
    if not asked or asked == st.session_state.get(f"_link_{name}"):
        return []
    st.session_state[f"_link_{name}"] = asked
    return universe.parse_tickers(asked)[0]


def share_link(name: str, tickers: list[str]) -> None:
    """Keep the page address in step with the page, so that it can be copied and sent."""
    value = ",".join(tickers)
    st.session_state[f"_link_{name}"] = value
    if value:
        st.query_params[name] = value
    else:
        st.query_params.pop(name, None)


def metric_row(items: list[tuple]) -> None:
    """Render ``(label, value, help, delta)`` tuples as equal cards."""
    for column, item in zip(st.columns(len(items)), items):
        label, value, help_text, delta = (*item, None, None)[:4]
        column.metric(label, value, delta=delta, help=help_text, border=True, height="stretch")


def chart_card(
    title: str,
    fig: go.Figure | None,
    key: str,
    caption: str | None = None,
    table: pd.DataFrame | None = None,
    empty: str = "Not enough data for this chart.",
    wide: bool = False,
) -> None:
    """Show a chart in a card with an optional table view of the same data.

    ``wide`` charts keep their width on a phone and scroll sideways.
    """
    with st.container(border=True, key=f"card_wide_{key}" if wide else f"card_{key}"):
        with st.container(horizontal=True, horizontal_alignment="distribute", vertical_alignment="center"):
            st.markdown(f"**{title}**", width="content")
            if fig is not None and table is not None:
                with st.popover("Data", icon=":material/table:", type="tertiary"):
                    st.dataframe(table, width="stretch")
        if fig is None:
            st.info(empty)
            return
        if caption:
            st.caption(caption)
        st.plotly_chart(fig, width="stretch", theme=None, key=key, config=PLOT_CONFIG)


def comparison_table(
    rows: list[tuple[str, dict[str, float], object, int]], tickers: list[str], key: str
) -> None:
    """Metric-by-ticker table with the best value in each row emphasised.

    Each row is ``(label, values, formatter, direction)`` where direction is
    1 when higher is better, -1 when lower is better and 0 when neither is.
    """
    text = pd.DataFrame(
        [[fmt(values.get(t)) for t in tickers] for _, values, fmt, _ in rows],
        index=[label for label, *_ in rows], columns=tickers,
    )
    marks = pd.DataFrame("", index=text.index, columns=tickers)
    for label, values, _, direction in rows:
        known = pd.Series({t: values.get(t) for t in tickers}, dtype=float).dropna()
        if direction and len(known) > 1 and known.nunique() > 1:
            best = known.idxmax() if direction > 0 else known.idxmin()
            marks.loc[label, best] = f"background-color: {theme.ACCENT}33; font-weight: 600"
    st.dataframe(
        text.style.apply(lambda _: marks, axis=None), width="stretch", key=key,
        height=36 * (len(rows) + 1) + 2,
    )


def run_and_report(tickers: list[str], start: date, end: date) -> None:
    """Run the pipeline with live progress, then reload the page on success."""
    with st.status(f"Loading {', '.join(tickers)}", expanded=True) as status:
        stage = st.empty()

        def on_line(line: str) -> None:
            message = line.rsplit("|", 1)[-1].strip()
            if message.startswith(("Stage ", "Fetching ")) and "complete" not in message:
                stage.markdown(message.split(" (")[0])

        ok, logs = data.run_pipeline(tickers, start, end, on_line)
        missing = [t for t in tickers if f"No price data for {t}." in logs]
        st.session_state["pipeline_logs"] = logs
        st.session_state["pipeline_ok"] = ok
        if not ok:
            if len(missing) == len(tickers):
                status.update(label=f"No usable price data for {', '.join(missing)}", state="error")
                stage.markdown("Check the symbol, which follows Yahoo Finance, or pick a range of at least six weeks.")
                return
            status.update(label="The pipeline stopped before finishing", state="error")
            stage.markdown("Open **Data** to read the log, then try again.")
            return
        status.update(label="Data updated", state="complete")
    # Shown after the rerun, which clears everything drawn so far.
    st.session_state["load_result"] = ([t for t in tickers if t not in missing], missing)
    st.rerun()


def load_result() -> None:
    """Confirm the last data load once, on the page that started it."""
    loaded, missing = st.session_state.pop("load_result", ([], []))
    if loaded:
        st.success(f"Loaded {', '.join(loaded)}.", icon=":material/check_circle:")
    if missing:
        st.warning(f"No usable price data for {', '.join(missing)}. Check the symbol or pick a longer range.")


def default_window() -> tuple[date, date]:
    """Two years: enough for MA200 and one-year rolling metrics."""
    end = date.today() - timedelta(days=1)
    return end - timedelta(days=730), end


def sample_notice() -> None:
    """Say so when the pages show the bundled sample instead of the user's own data."""
    if not data.using_sample() or not data.loaded_tickers():
        return
    last = {market: f"{max(data.stored_range(t)[1] for t in tickers):%d %b %Y}"
            for market in ("US", "VN") if (tickers := data.loaded_tickers(market))}
    same_day = len(set(last.values())) == 1
    dates = next(iter(last.values())) if same_day else " and ".join(f"{day} ({m})" for m, day in last.items())
    action = ("Other stocks you pick are fetched from Yahoo Finance for the same dates." if data.is_demo()
              else "Load your own stocks on the **Data** page to replace it.")
    st.caption(f":material/dataset: Sample data to {dates}. {action}")


def as_of_picker() -> None:
    """Sidebar control that hides everything after a chosen day, on every page."""
    ranges = [r for t in data.loaded_tickers() if (r := data.stored_range(t))]
    if not ranges:
        return
    first, last = min(r[0] for r in ranges), max(r[1] for r in ranges)
    # A quarter of history, so that the pages have something to measure.
    first = min(first + timedelta(days=90), last)
    asked = st.query_params.get("asof")
    if asked and asked != st.session_state.get("_link_asof"):
        st.session_state["_link_asof"] = asked
        day = pd.to_datetime(asked, format="%Y-%m-%d", errors="coerce")
        if pd.notna(day):
            st.session_state["as_of_input"] = day.date()
    remember("as_of_input", last)
    chosen = st.session_state["as_of_input"] or last
    st.session_state["as_of_input"] = min(max(chosen, first), last)

    def latest() -> None:
        st.session_state["as_of_input"] = last
        save("as_of_input")

    with st.sidebar:
        day = st.date_input(
            "As of", min_value=first, max_value=last, key="as_of_input", on_change=save, args=("as_of_input",),
            format="DD/MM/YYYY",
            help="Go back to a past day. Prices, statements, economic releases and news from after that day "
                 "are hidden everywhere, so that nothing known only later can influence what you see.",
        ) or last
        # On the last day everything on file is shown, as it is without this control.
        st.session_state["as_of_day"] = None if day >= last else day
        if data.as_of():
            st.button("Back to latest", on_click=latest, width="stretch", key="as_of_latest")
    share_link("asof", [day.isoformat()] if data.as_of() else [])


def as_of_notice() -> None:
    """Say on every page that later data is hidden, and what that means."""
    day = data.as_of()
    if day:
        st.info(f"**As of {day:%d %b %Y}.** Later data is hidden. Statements count as public "
                f"{point_in_time.STATEMENT_LAG} days after the quarter ends, and economic figures from their usual "
                "release date.", icon=":material/history:")


def short_history_note(tickers: list[str]) -> None:
    """Explain N/A figures caused by going back further than the statements on file."""
    if not data.as_of():
        return
    short = [t for t in tickers if (f := data.fundamentals(t)) is None or len(f) < analytics.QUARTERS_PER_YEAR]
    if short:
        st.caption(f"Fewer than four quarters on file were public by this day for {', '.join(short)}, so P/E, P/S, "
                   "margins and DCF are N/A. The free source only keeps about five quarters.")


def empty_workspace() -> None:
    st.info("No market data yet. Open **Data** in the sidebar to load your first tickers.")


def fetch_missing(tickers: list[str]) -> list[str]:
    """In the demo, fetch the stocks that are not there yet. Returns those that stay missing."""
    missing = [t for t in tickers if t not in data.loaded_tickers()]
    if not missing or not data.is_demo():
        return missing
    failed = st.session_state.setdefault("demo_failed", set())
    wanted = [t for t in missing if t not in failed]
    if wanted:
        with st.spinner(f"Fetching {', '.join(wanted)} from Yahoo Finance. This can take half a minute."):
            failed.update(data.add_to_demo(wanted))
    missing = [t for t in missing if t in failed]
    if missing:
        note, action = st.columns([4, 1], vertical_alignment="center")
        note.warning(f"Yahoo Finance returned no data for {', '.join(missing)}. "
                     "The stock may be delisted, or the service is busy.")
        action.button("Try again", on_click=failed.clear, width="stretch", key="demo_retry")
    return missing


def ticker_picker(key: str = "active_ticker", any_listed: bool = False) -> str | None:
    """Single-ticker selector shared by the pages that analyse one stock.

    ``any_listed`` also offers stocks that the demo can fetch.
    """
    options = data.loaded_tickers()
    if not options:
        return None
    if any_listed:
        options += [t for m in universe.SECTORS for t in universe.tickers_in(m) if t not in options]
    remember(key, options[0])
    if st.session_state[key] not in options:
        st.session_state[key] = options[0]
    return st.selectbox(
        "Ticker", options, key=key, on_change=save, args=(key,),
        format_func=lambda t: f"{t} · {data.sector_label(t)}",
    )
