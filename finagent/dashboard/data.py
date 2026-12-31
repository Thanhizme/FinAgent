"""Cached access to processed files and the pipeline runner."""

from __future__ import annotations

import json
import logging
import os
import subprocess
import sys
import tempfile
import threading
from collections.abc import Callable
from datetime import date
from pathlib import Path

import pandas as pd
import streamlit as st

from finagent import companies, paths
from finagent.dashboard import universe
from finagent.analysis import analytics, point_in_time

logger = logging.getLogger(__name__)

APP_DIR, PROCESSED_DIR, RAW_DIR, SAMPLE_DIR = paths.ROOT, paths.PROCESSED, paths.RAW, paths.SAMPLE
WATCHLIST = paths.WORKSPACE / "processed" / "watchlist.json"
SHARED_FILES = ("benchmark", "industry", "macro", "news")
# Starting assumptions of the DCF model. CAPM inputs are in percent, the rest are rates.
RISK_FREE, EQUITY_PREMIUM = 4.5, 5.5
DCF_GROWTH, DCF_TERMINAL, DCF_YEARS = 0.05, 0.025, 5
# Stocks a demo visitor may add in one go, and how long that may take.
DEMO_MAX_PER_LOAD, DEMO_TIMEOUT = 8, 120


@st.cache_data(show_spinner=False, max_entries=256)
def _read(path: str, modified: float) -> pd.DataFrame:
    # ``modified`` is part of the cache key, so a new pipeline run invalidates it.
    frame = pd.read_csv(path)
    if "date" in frame.columns:
        frame["date"] = pd.to_datetime(frame["date"], errors="coerce")
        frame = frame.dropna(subset=["date"]).sort_values("date").reset_index(drop=True)
    return frame


def is_demo() -> bool:
    """Public deployment on the sample data, set by demo/app.py."""
    return os.environ.get("FINAGENT_DEMO") == "1"


def using_sample() -> bool:
    """Whether pages show the bundled sample: in the demo, and until the first data load."""
    return is_demo() or not _tickers_in(PROCESSED_DIR)


def folder() -> Path:
    return SAMPLE_DIR if using_sample() else PROCESSED_DIR


def _tickers_in(folder: Path) -> list[str]:
    return _names_in(str(folder), folder.stat().st_mtime) if folder.exists() else []


@st.cache_data(show_spinner=False, max_entries=16)
def _names_in(path: str, modified: float) -> list[str]:
    # A folder's time changes whenever a file is added or removed, which is all that matters here.
    folder = Path(path)
    names = {p.name.removesuffix("_processed.csv") for p in folder.glob("*_processed.csv")}
    return sorted(n for n in names if not n.startswith(SHARED_FILES) and not n.endswith("_fundamental"))


def _path(name: str) -> Path:
    """File of ``name``: the sample's in the demo, or else one fetched for a visitor."""
    path = folder() / f"{name}_processed.csv"
    return _fetched_dir() / path.name if is_demo() and not path.exists() else path


def _load(name: str) -> pd.DataFrame | None:
    path = _path(name)
    if not path.exists():
        return None
    try:
        frame = _read(str(path), path.stat().st_mtime)
    except (pd.errors.EmptyDataError, pd.errors.ParserError):
        return None
    return None if frame.empty else frame


def watchlist() -> list[str]:
    """Stocks marked with a star. A demo visitor's list lasts as long as the visit."""
    if is_demo():
        return st.session_state.get("watchlist", [])
    try:
        saved = json.loads(WATCHLIST.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    return [t for t in saved if isinstance(t, str)] if isinstance(saved, list) else []


def watch(ticker: str, wanted: bool) -> None:
    tickers = sorted({*watchlist(), ticker} if wanted else {*watchlist()} - {ticker})
    if is_demo():
        st.session_state["watchlist"] = tickers
        return
    WATCHLIST.parent.mkdir(parents=True, exist_ok=True)
    WATCHLIST.write_text(json.dumps(tickers), encoding="utf-8")


def as_of() -> date | None:
    """Day chosen in the sidebar. Nothing later may be shown. None means the latest data."""
    return st.session_state.get("as_of_day")


def dated(key: str) -> str:
    """Widget key for an input whose starting value depends on the data of the chosen day."""
    return f"{key}_{as_of():%Y%m%d}" if as_of() else key


def stored_range(ticker: str) -> tuple[date, date] | None:
    """First and last session on file, whatever day is chosen."""
    path = _path(ticker)
    return _range(str(path), path.stat().st_mtime) if path.exists() else None


@st.cache_data(show_spinner=False, max_entries=512)
def _range(path: str, modified: float) -> tuple[date, date] | None:
    try:
        frame = _read(path, modified)
    except (pd.errors.EmptyDataError, pd.errors.ParserError):
        return None
    return None if frame.empty else (frame["date"].iloc[0].date(), frame["date"].iloc[-1].date())


def last_session() -> date | None:
    """Latest session on file for any stock."""
    return max((r[1] for t in loaded_tickers() if (r := stored_range(t))), default=None)


def outdated() -> list[str]:
    """Stocks processed before the pipeline corrected ROE, ROA and revenue growth.

    Files written since then also name the currency of the statements.
    """
    return [t for t in loaded_tickers() if _is_outdated(t)]


def _is_outdated(ticker: str) -> bool:
    path = _path(f"{ticker}_fundamental")
    return not using_sample() and path.exists() and "statement_currency" not in _columns(str(path), path.stat().st_mtime)


@st.cache_data(show_spinner=False, max_entries=512)
def _columns(path: str, modified: float) -> list[str]:
    with open(path, encoding="utf-8") as file:
        return file.readline().strip().split(",")


def stored(ticker: str) -> tuple[pd.DataFrame | None, pd.DataFrame | None]:
    """Prices and statements on file, whatever day is chosen."""
    return _load(ticker), _load(f"{ticker}_fundamental")


def _known(frame: pd.DataFrame | None) -> pd.DataFrame | None:
    """Rows up to the chosen day."""
    day = as_of()
    if frame is None or day is None:
        return frame
    frame = point_in_time.rows_until(frame, day)
    return None if frame.empty else frame


def version(ticker: str) -> tuple:
    """Chosen day and modification times of a ticker's files, to tell fresh results from stale ones."""
    paths = (_path(f"{ticker}{suffix}") for suffix in ("", "_fundamental"))
    day = (as_of(),) if as_of() else ()
    return *day, *(p.stat().st_mtime for p in paths if p.exists())


def prices(ticker: str) -> pd.DataFrame | None:
    """Daily prices, without those too short to measure a change."""
    frame = _known(_load(ticker))
    if as_of() is None or frame is None:
        return frame
    if len(frame) < 3:
        return None
    if {"is_outlier", "daily_return"}.issubset(frame.columns):
        # The file judges each day by the whole history, including what came later.
        frame = frame.assign(is_outlier=analytics.unusual_moves(frame["daily_return"]))
    return frame


def fundamentals(ticker: str) -> pd.DataFrame | None:
    """Quarterly statements that were public on the chosen day, valued at that day's price."""
    frame, day = _load(f"{ticker}_fundamental"), as_of()
    if frame is None:
        return None
    traded = prices(ticker)
    if day is None:
        frame = frame.sort_values("date").reset_index(drop=True)
        if traded is not None and "market_cap" in frame:
            frame["market_cap"] = analytics.market_value(frame, analytics.close_series(traded).iloc[-1])
        # The source gives these for today only, and the files repeat them on every quarter.
        today = [c for c in point_in_time.TODAY_ONLY if c in frame]
        frame[today] = frame[today].where(pd.Series(frame.index == frame.index[-1]), axis=0)
        return frame
    if traded is None:
        return None
    frame = point_in_time.statements(frame, day, analytics.close_series(traded).iloc[-1])
    return None if frame.empty else frame


def snapshot(ticker: str) -> dict[str, float]:
    """Latest fundamentals, without the measures that mislead for financial firms.

    The DCF figures come from the model on the stock page with its starting assumptions,
    so every page shows the same estimate.
    """
    result = analytics.fundamental_snapshot(fundamentals(ticker))
    if universe.is_financial(ticker, industry_of(ticker)):
        # Deposits and lending run through debt, interest and operating cash flow.
        for key in ("current_ratio", "debt_to_equity", "interest_coverage", "cash_conversion_cycle",
                    "fcf_ttm", "fcfe_ttm", "fcf_yield"):
            result[key] = float("nan")
    if _is_outdated(ticker):
        for key in ("revenue_growth", "roe", "roa", "cash_conversion_cycle"):
            result[key] = float("nan")
    result["dcf_price"], result["dcf_upside"] = _dcf_estimate(ticker, result)
    return result


def dcf_shares(snapshot: dict[str, float], price: float) -> float:
    return snapshot["shares"] if snapshot["shares"] > 0 else snapshot["market_cap"] / price


def dcf_beta(ticker: str) -> float:
    """Beta over the whole history, pulled a third towards 1 (Blume adjustment).

    The 60-session beta on the stock page is too noisy to set a long-term discount rate.
    """
    frame, index = prices(ticker), benchmark(universe.market_of(ticker))
    if frame is None or index is None:
        return 1.0
    closes = analytics.close_series(frame)
    aligned = analytics.align_benchmark(analytics.close_series(index), closes.index).dropna()
    beta = analytics.relative_metrics(closes, aligned)["beta"]
    return 1.0 if pd.isna(beta) else 2 / 3 * beta + 1 / 3


def dcf_discount(beta: float) -> float:
    """CAPM rate in percent, rounded to the slider step and kept inside its range."""
    return min(max(round((RISK_FREE + beta * EQUITY_PREMIUM) * 4) / 4, 6.0), 20.0)


def _dcf_estimate(ticker: str, snapshot: dict[str, float]) -> tuple[float, float]:
    frame, symbol = prices(ticker), universe.currency_symbol(universe.market_of(ticker))
    if frame is None or not snapshot["fcf_ttm"] > 0 or statement_symbol(ticker, symbol) != symbol:
        return float("nan"), float("nan")
    price = analytics.close_series(frame).iloc[-1]
    shares = dcf_shares(snapshot, price)
    if not shares > 0:
        return float("nan"), float("nan")
    value = analytics.discounted_cash_flows(
        snapshot["fcf_ttm"], DCF_GROWTH, DCF_TERMINAL, dcf_discount(dcf_beta(ticker)) / 100, DCF_YEARS,
    ).sum() / shares
    return value, value / price - 1


def analysis_fundamentals(ticker: str) -> pd.DataFrame | None:
    """Statements for the AI briefing, without the ratios the dashboard also hides."""
    frame = fundamentals(ticker)
    if frame is None:
        return None
    frame, shown = frame.copy(), snapshot(ticker)
    for key, column, averages in (
        ("pe", "pe", ["pe_1y_avg", "pe_5y_avg"]), ("pb", "pb", ["pb_1y_avg", "pb_5y_avg"]),
        ("debt_to_equity", "debt_to_equity", []), ("current_ratio", "current_ratio", []),
        ("interest_coverage", "interest_coverage", []), ("cash_conversion_cycle", "cash_conversion_cycle", []),
        ("dcf_price", "dcf_intrinsic_price", []), ("dcf_upside", "dcf_upside", []),
    ):
        if column not in frame:
            continue
        value, latest = shown[key], frame[column].iloc[-1]
        if pd.isna(value) or value != latest:
            frame[[column, *(a for a in averages if a in frame)]] = float("nan")
            frame.loc[frame.index[-1], column] = value
    # The pipeline's "industry" figures are those of a single peer of the first ticker loaded.
    frame = frame.drop(columns=["pe_industry", "pb_industry"], errors="ignore")
    if universe.is_financial(ticker, industry_of(ticker)):
        frame[[c for c in ("fcff", "fcfe", "operating_cash_flow") if c in frame]] = float("nan")
    return frame


def sample_analyses() -> list[dict]:
    """AI analyses bundled with the sample data, written by scripts/build_sample_analysis.py."""
    return [json.loads(p.read_text(encoding="utf-8")) for p in sorted(SAMPLE_DIR.glob("analysis_*.json"))]


def industry_of(ticker: str) -> str | None:
    """Industry reported by the data source, if any."""
    frame = _load(f"{ticker}_fundamental")
    value = frame["industry"].iloc[-1] if frame is not None and "industry" in frame else None
    return None if pd.isna(value) else str(value)


def sector_label(ticker: str) -> str:
    """Built-in sector, or the reported industry for symbols that are in none of the lists."""
    sector = universe.sector_of(ticker)
    return industry_of(ticker) or sector if sector == "Unclassified" else sector


def statement_symbol(ticker: str, price_symbol: str) -> str:
    """Currency of the statements: the price symbol, or a code such as TWD when it differs."""
    frame = _load(f"{ticker}_fundamental")
    if frame is None or not {"price_currency", "statement_currency"}.issubset(frame.columns):
        return price_symbol
    price, statement = frame[["price_currency", "statement_currency"]].iloc[-1]
    return price_symbol if pd.isna(price) or pd.isna(statement) or price == statement else str(statement)


def macro() -> pd.DataFrame | None:
    frame, day = _load("macro"), as_of()
    if frame is None or day is None:
        return frame
    frame = point_in_time.macro(frame, day)
    return None if frame.empty else frame


@st.cache_data(show_spinner=False, max_entries=8)
def _on_topic(frame: pd.DataFrame) -> pd.DataFrame:
    keep = [companies.about(*row) for row in frame[["ticker", "headline", "summary"]].itertuples(index=False)]
    return frame[keep].drop_duplicates(["ticker", "headline"], keep="last").reset_index(drop=True)


def news() -> pd.DataFrame | None:
    """Headlines about the loaded companies, without those that only share a ticker with one."""
    frame = _known(_load("news"))
    if frame is None:
        return None
    frame = _on_topic(frame)
    return None if frame.empty else frame


def benchmark(market: str) -> pd.DataFrame | None:
    """Index of ``market``. Older workspaces keep one file for both markets."""
    frame = _known(_load(f"benchmark_{market}"))
    if frame is not None:
        return frame
    frame = _known(_load("benchmark"))
    if frame is None or "ticker" not in frame.columns:
        return None
    stored = "VN" if "VN" in str(frame["ticker"].iloc[-1]).upper() else "US"
    return frame if stored == market else None


def benchmark_name(market: str) -> str:
    """Name of the stored index. TR marks the version that reinvests dividends."""
    name, frame = universe.benchmark_name(market), benchmark(market)
    symbol = None if frame is None else frame["ticker"].iloc[-1]
    if symbol == "VNINDEX_PROXY":
        return "VN large caps"
    return f"{name} TR" if symbol == "^SP500TR" else name


def benchmark_note(market: str) -> str | None:
    """What to keep in mind when comparing stocks with the stored index, if anything."""
    name = benchmark_name(market)
    if name == "VN large caps":
        return ("The VN-Index was not available, so this is an equally weighted basket of ten large "
                "Vietnamese stocks.")
    if benchmark(market) is None or name.endswith(" TR"):
        return None
    return f"{name} excludes dividends while stock prices include them, which slightly favours the stocks."


def _is_peer_only(ticker: str) -> bool:
    return (RAW_DIR / f"peer_{ticker}.csv").exists() and not (RAW_DIR / f"{ticker}_prices.csv").exists()


def loaded_tickers(market: str | None = None) -> list[str]:
    """Tickers the user loaded, without the peers the pipeline fetches on its own."""
    tickers = _tickers_in(folder())
    if not using_sample():
        tickers = [t for t in tickers if not _is_peer_only(t)]
    if is_demo():
        # Other visitors' picks stay out of this visitor's pages.
        tickers = sorted({*tickers, *st.session_state.get("demo_added", [])})
    return [t for t in tickers if market is None or universe.market_of(t) == market]


def risk_free_default(market: str) -> float:
    """Latest US 10-year yield for US stocks, otherwise a neutral 3%."""
    frame = macro()
    if market == "US" and frame is not None and "us_interest_rate" in frame.columns:
        values = pd.to_numeric(frame["us_interest_rate"], errors="coerce").dropna()
        if not values.empty:
            return round(float(values.iloc[-1]), 2)
    return 3.0


def sample_window(market: str) -> tuple[date, date]:
    """Dates covered by the sample stocks of ``market``."""
    days = [_read(str(p), p.stat().st_mtime)["date"] for t in _tickers_in(SAMPLE_DIR)
            if universe.market_of(t) == market for p in [SAMPLE_DIR / f"{t}_processed.csv"]]
    return min(d.iloc[0] for d in days).date(), max(d.iloc[-1] for d in days).date()


def _fetched_dir() -> Path:
    """Stocks fetched for demo visitors. A newer sample starts a new folder, so that dates match."""
    return Path(tempfile.gettempdir()) / "finagent_demo" / f"{sample_window('US')[1]:%Y%m%d}"


@st.cache_resource
def _demo_lock() -> threading.Lock:
    """One download at a time for all visitors, to stay within the limits of the source."""
    return threading.Lock()


def add_to_demo(tickers: list[str]) -> list[str]:
    """Fetch listed stocks for the same dates as the sample. Returns those without data.

    Files are shared between visitors, so each stock is fetched once.
    """
    folder = _fetched_dir()
    wanted = [t for t in tickers if universe.is_listed(t)][:DEMO_MAX_PER_LOAD]
    for market in universe.SECTORS:
        group = [t for t in wanted if universe.market_of(t) == market]
        with _demo_lock():
            # Without statements the last attempt was cut short, so try again.
            group = [t for t in group if not (folder / f"{t}_fundamental_processed.csv").exists()]
            if not group:
                continue
            start, end = sample_window(market)
            command = [sys.executable, str(APP_DIR / "demo" / "load.py"), "--tickers", *group,
                       "--start", start.isoformat(), "--end", end.isoformat(), "--out", str(folder)]
            try:
                subprocess.run(command, cwd=APP_DIR, timeout=DEMO_TIMEOUT, check=True,
                               env={**os.environ, "PYTHONIOENCODING": "utf-8"})
            except (subprocess.SubprocessError, OSError) as error:
                logger.warning("Loading %s for the demo failed: %s", ", ".join(group), error)
    found = [t for t in wanted if (folder / f"{t}_processed.csv").exists()]
    st.session_state["demo_added"] = sorted({*st.session_state.get("demo_added", []), *found})
    return [t for t in tickers if t not in found]


def run_pipeline(
    tickers: list[str], start: date, end: date, on_line: Callable[[str], None]
) -> tuple[bool, str]:
    """Run the pipeline in a subprocess, streaming each log line to ``on_line``."""
    command = [
        sys.executable, "-u", "main.py", "--tickers", *tickers,
        "--start", start.isoformat(), "--end", end.isoformat(),
    ]
    process = subprocess.Popen(
        command, cwd=APP_DIR, text=True, encoding="utf-8", errors="replace",
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        env={**os.environ, "PYTHONIOENCODING": "utf-8"},
    )
    lines: list[str] = []
    try:
        assert process.stdout is not None
        for line in process.stdout:
            lines.append(line.rstrip())
            on_line(lines[-1])
        process.wait()
    finally:
        # Streamlit raises inside the loop when the user reruns or closes the page.
        if process.poll() is None:
            process.terminate()
    return process.returncode == 0, "\n".join(lines)
