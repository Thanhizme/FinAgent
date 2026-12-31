"""Reusable page building blocks."""

from __future__ import annotations

import html
import textwrap
from datetime import date, timedelta
from urllib.parse import parse_qsl

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from finagent.analysis import analytics, point_in_time
from finagent.dashboard import data, theme, universe

STALE_AFTER = 7  # Days. A long weekend with holidays stays below it.
PLOT_CONFIG = {"displaylogo": False, "modeBarButtonsToRemove": ["lasso2d", "select2d", "autoScale2d"]}


def page_header(title: str, subtitle: str, tags: list[str] | None = None) -> None:
    """Title and subtitle, with the age of the data on the right."""
    chips = "".join(f"<span class='fa-tag'>{html.escape(t)}</span>" for t in tags or [])
    st.html(f"<div class='fa-head'><div><h1>{html.escape(title)}</h1>"
            f"<p class='fa-sub'>{chips}{html.escape(subtitle)}</p></div>{_freshness()}</div>")


def _freshness() -> str:
    """Which day the page shows, in amber when the user's own data has fallen behind."""
    if day := data.as_of():
        return f"<span class='fa-status past'>As of {day:%d %b %Y}</span>"
    last = data.last_session()
    if last is None:
        return ""
    age = (date.today() - last).days
    if data.using_sample():
        return f"<span class='fa-status past'>Sample data to {_sample_dates()}</span>"
    old = age > STALE_AFTER
    note = f" · {age} days old" if old else ""
    return f"<span class='fa-status{' old' if old else ''}'>Data to {last:%d %b %Y}{note}</span>"


def card_title(title: str, label: str, options: list[str], key: str, default: str) -> str:
    """Heading of a card with a row of choices on its right. Returns the choice."""
    with st.container(horizontal=True, horizontal_alignment="distribute", vertical_alignment="center"):
        st.markdown(f"**{title}**", width="content")
        return st.segmented_control(label, options, required=True, label_visibility="collapsed", width="content",
                                    **kept(key, default))


def stat_strip(items: list[tuple]) -> None:
    """Compact row of figures from ``(label, value, note, change)`` tuples.

    ``change`` colours the note by its sign and may be left out.
    """
    cells = []
    for item in items:
        label, value, note, change = (*item, None, None)[:4]
        small = f"<small class='{direction(change)}'>{html.escape(str(note))}</small>" if note else ""
        # Without a note, the figure itself is the change.
        tone = f" {direction(change)}" if change is not None and not note else ""
        cells.append(f"<div class='fa-cell'><span title='{html.escape(label, quote=True)}'>{html.escape(label)}</span>"
                     f"<b class='fa-num{tone}{' long' if len(str(value)) > 14 else ''}'>{html.escape(str(value))}</b>{small}</div>")
    half = -(-len(items) // 2) if len(items) > 4 else len(items)
    st.html(f"<div class='fa-strip' style='--wide:{len(items)};--narrow:{half}'>{''.join(cells)}</div>")


def direction(change: float | None) -> str:
    """CSS class for a change: up, down or neither."""
    if change is None or pd.isna(change) or abs(change) < 0.0005:
        return "fa-flat"
    return "fa-up" if change > 0 else "fa-down"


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
    if value and st.query_params.get(name) != value:
        st.query_params[name] = value
    elif value:
        return
    else:
        st.query_params.pop(name, None)


# Streamlit does not run the page again when Back changes only the query, and reports the old query when it
# changes the page. This reports the real address instead, and keeps one history entry per action of the user.
# Streamlit Cloud shows the app in a frame under /~/+/ of a page of the same site, which adds entries of its own and
# can restore an old query. There the address and the history are those of that page, and the frame leads.
_BROWSER_HISTORY = st.components.v2.component("browser_history", js="""
export default function ({ setTriggerValue }) {
    const first = !window.faHistory;
    const state = (window.faHistory ??= { acted: false });
    state.report = (address) => setTriggerValue("address", address);
    if (!first) return;
    for (const kind of ["pointerdown", "keydown"])
        window.addEventListener(kind, () => { state.acted = true; }, true);
    const back = (address) => {
        state.acted = false;
        state.report({ path: address.pathname, search: address.search });
    };
    let host = window;
    try {
        if (location.pathname.startsWith("/~/+") && parent.location.origin === location.origin) host = parent;
    } catch { /* A page of another site: leave it alone. */ }

    if (host === window) {
        const push = history.pushState.bind(history);
        history.pushState = (data, title, url) => {
            if (state.acted) push(data, title, url);
            else history.replaceState(data, title, url);
            state.acted = false;
        };
        window.addEventListener("popstate", (event) => {
            if (location.hash) return;
            event.stopImmediatePropagation();
            back(location);
        }, true);
        return;
    }

    // Kept on the page, because the frame may load again while the page stays.
    if (!host.faHistory) {
        host.faHistory = {
            push: host.history.pushState.bind(host.history),
            replace: host.history.replaceState.bind(host.history),
        };
        host.addEventListener("popstate", () => {
            if (!host.location.hash) host.faHistory.back(host.location);
        });
    }
    const page = host.faHistory;
    const replace = history.replaceState.bind(history);
    const address = () => location.pathname.replace("/~/+", "") + location.search + location.hash;
    page.back = back;
    host.history.pushState = host.history.replaceState = (data, title) => page.replace(data, title, address());
    history.pushState = (data, title, url) => {
        replace(data, title, url);
        (state.acted ? page.push : page.replace)(host.history.state, "", address());
        state.acted = false;
    };
    history.replaceState = (data, title, url) => {
        replace(data, title, url);
        page.replace(host.history.state, "", address());
    };
}
""")


def follow_browser_history(pages: list, current) -> None:
    """Show what the address says after Back or Forward, without losing the rest of the session."""
    with st.container(key="browser_history"):
        address = _BROWSER_HISTORY(key="browser_address", on_address_change=lambda: None).address
    if not address:
        return
    asked = dict(parse_qsl(address["search"].lstrip("?")))
    for name in ("ticker", "tickers", "asof"):
        st.session_state.pop(f"_link_{name}", None)
    if "asof" not in asked:
        for key in ("as_of_input", "_saved_as_of_input"):
            st.session_state.pop(key, None)
    name = address["path"].rstrip("/").rsplit("/", 1)[-1]
    target = next((p for p in pages if p.url_path == name), pages[0])
    if target.url_path != current.url_path:
        st.switch_page(target, query_params=asked)
    st.query_params.from_dict(asked)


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
        height=35 * (len(rows) + 1) + 2,
    )


def run_and_report(groups: list[list[str]], start: date, end: date) -> None:
    """Run the pipeline once per group of tickers with live progress, then reload the page on success."""
    tickers = [t for group in groups for t in group]
    names = ", ".join(tickers) if len(tickers) <= 12 else f"{len(tickers)} stocks"
    with st.status(f"Loading {names}", expanded=True) as status:
        stage = st.empty()
        logs, missing = "", []
        for number, group in enumerate(groups, start=1):
            part = f"Part {number} of {len(groups)}: " if len(groups) > 1 else ""

            def on_line(line: str) -> None:
                message = line.rsplit("|", 1)[-1].strip()
                if message.startswith(("Stage ", "Fetching ")) and "complete" not in message:
                    stage.markdown(part + message.split(" (")[0])

            ok, output = data.run_pipeline(group, start, end, on_line)
            logs += output + "\n"
            absent = [t for t in group if f"No price data for {t}." in output]
            missing += absent
            st.session_state["pipeline_logs"] = logs
            st.session_state["pipeline_ok"] = ok
            if ok:
                continue
            if len(absent) == len(group):
                status.update(label=f"No usable price data for {', '.join(absent)}", state="error")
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
        names = ", ".join(loaded) if len(loaded) <= 12 else f"{len(loaded)} stocks"
        st.success(f"Loaded {names}.", icon=":material/check_circle:")
    if missing:
        st.warning(f"No usable price data for {', '.join(missing)}. Check the symbol or pick a longer range.")


def default_window() -> tuple[date, date]:
    """Two years: enough for MA200 and one-year rolling metrics."""
    end = date.today() - timedelta(days=1)
    return end - timedelta(days=730), end


def _sample_dates() -> str:
    """Last day of the sample, for each market when they differ."""
    last = {market: f"{max(data.stored_range(t)[1] for t in tickers):%d %b %Y}"
            for market in ("US", "VN") if (tickers := data.loaded_tickers(market))}
    if len(set(last.values())) == 1:
        return next(iter(last.values()))
    return " and ".join(f"{day} ({market})" for market, day in last.items())


def sample_notice() -> None:
    """Say so when the pages show the bundled sample instead of the user's own data."""
    if not data.using_sample() or not data.loaded_tickers():
        return
    action = ("Other stocks you pick are fetched from Yahoo Finance for the same dates." if data.is_demo()
              else "Load your own stocks on the **Data** page to replace it.")
    st.caption(f":material/dataset: Sample data to {_sample_dates()}. {action}")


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
        if pd.isna(day):
            st.session_state["_asof_note"] = f"The day in the link, {asked[:20]}, is not a date, so it is ignored."
        elif not first <= day.date() <= last:
            st.session_state["_asof_note"] = (f"The link asks for {asked[:20]}. The data covers {first:%d %b %Y} to "
                                              f"{last:%d %b %Y}, so the nearest day is shown.")
    # Whoever was on the latest day stays there when a data load brings a later one.
    before = st.session_state.get("_last_session")
    if before and before != last and st.session_state.get("as_of_day") is None and not asked:
        st.session_state.pop("as_of_input", None)
        st.session_state.pop("_saved_as_of_input", None)
    st.session_state["_last_session"] = last
    remember("as_of_input", last)
    chosen = st.session_state["as_of_input"] or last
    st.session_state["as_of_input"] = min(max(chosen, first), last)

    def latest() -> None:
        st.session_state["as_of_input"] = last
        save("as_of_input")

    with st.sidebar:
        day = st.date_input(
            "As of", min_value=first, max_value=last, key="as_of_input", on_change=save, args=("as_of_input",),
            format="YYYY-MM-DD",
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
    if note := st.session_state.pop("_asof_note", None):
        st.warning(html.escape(note))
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


def data_notice() -> None:
    """Offer an update when the user's own files are old or were written by an earlier version."""
    if data.using_sample() or data.as_of():
        return
    old, last = data.outdated(), data.last_session()
    age = (date.today() - last).days if last else 0
    if old:
        message = (f"**{', '.join(old)}** {'was' if len(old) == 1 else 'were'} processed before growth, ROE and ROA were "
                   "corrected, so those figures are hidden.")
    elif age > STALE_AFTER:
        message = f"Prices end on {last:%d %b %Y}, {age} days ago."
    else:
        return
    note, action = st.columns([5, 1], vertical_alignment="center")
    note.warning(message, icon=":material/update:")
    if action.button("Update now", type="primary", width="stretch", key="update_all",
                     help="Downloads all loaded stocks again, up to the last session."):
        st.session_state["update_all_now"] = True
        st.switch_page(st.session_state["data_page"])


def headlines(news: pd.DataFrame, summary: bool = True) -> None:
    """List of articles, newest first, with their source and mood."""
    rows = []
    for item in news.itertuples():
        source = "" if pd.isna(item.source) else f" · {item.source}"
        mood = {"positive": "fa-up", "negative": "fa-down"}.get(item.sentiment, "fa-flat")
        text = "" if not summary or pd.isna(item.summary) else \
            f"<br><small>{html.escape(textwrap.shorten(str(item.summary), 220, placeholder=' …'))}</small>"
        rows.append(f"<div class='fa-news'><b>{html.escape(str(item.headline))}</b><br><small>"
                    f"<span class='fa-tag'>{html.escape(str(item.ticker))}</span>{item.date:%d %b %Y}"
                    f"{html.escape(source)} · <span class='{mood}'>{html.escape(str(item.sentiment).capitalize())}</span>"
                    f"</small>{text}</div>")
    st.html("".join(rows))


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


def stock_label(ticker: str) -> str:
    name = universe.name_of(ticker)
    return f"{ticker} · {name if name and name != ticker else data.sector_label(ticker)}"


def stock_search() -> None:
    """Jump to any stock from any page."""
    options = data.loaded_tickers()
    if data.is_demo():
        options += [t for m in universe.SECTORS for t in universe.tickers_in(m) if t not in options]
    if not options:
        return

    def remember_choice() -> None:
        st.session_state["_search_open"] = st.session_state["stock_search"]
        st.session_state["stock_search"] = None

    st.selectbox("Find a stock", options, index=None, placeholder="Find a stock", key="stock_search",
                 on_change=remember_choice, format_func=stock_label, label_visibility="collapsed")
    if ticker := st.session_state.pop("_search_open", None):
        open_stock(ticker)


def open_stock(ticker: str) -> None:
    """Go to the stock page. The address is complete from the start, so that Back leaves it again."""
    st.session_state["active_ticker"] = ticker
    save("active_ticker")
    day = data.as_of()
    st.switch_page(st.session_state["stock_page"],
                   query_params={"ticker": ticker, **({"asof": day.isoformat()} if day else {})})


def ticker_picker(key: str = "active_ticker", any_listed: bool = False, market: str | None = None) -> str | None:
    """Single-ticker selector shared by the pages that analyse one stock.

    ``any_listed`` also offers stocks that the demo can fetch.
    """
    options = data.loaded_tickers(market)
    if not options:
        return None
    if any_listed:
        options += [t for m in universe.SECTORS for t in universe.tickers_in(m) if t not in options]
    remember(key, options[0])
    if st.session_state[key] not in options:
        st.session_state[key] = options[0]
    return st.selectbox(
        "Ticker", options, key=key, on_change=save, args=(key,),
        format_func=stock_label,
    )
