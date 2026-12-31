
import argparse
import logging
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta

import pandas as pd
from dateutil.relativedelta import relativedelta

from finagent import paths
from finagent.analysis import point_in_time
from finagent.pipeline.collector import DataCollector
from finagent.pipeline.processor import PROCESSED_DATA_DIR, DataProcessor
from finagent.pipeline.visualizer import DataVisualizer
from finagent.quant.backtester import Backtester
from finagent.quant.portfolio import PortfolioOptimizer
from finagent.quant.risk_manager import RiskManager
from finagent.quant.strategy import QuantStrategy

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler("finagent.log", encoding="utf-8"),
    ],
)
logger = logging.getLogger(__name__)

_TODAY         = datetime.today()
_YESTERDAY     = _TODAY - timedelta(days=1)

DEFAULT_TICKERS  = ["V"]
DEFAULT_END      = _YESTERDAY.strftime("%Y-%m-%d")      

SUGGESTED_TICKERS = [
    "AAPL", "MSFT", "GOOGL", "AMZN", "TSLA", "V", "JPM", "META",
    "FPT", "VCB", "VHM", "HPG",
]


# ADX and the other 14-session indicators fail on shorter histories.
MIN_BARS = 28


def _infer_market_from_tickers(tickers: list[str]) -> str:
    """Infer market scope for benchmark selection.

    Returns "VN" only when all input tickers are VN tickers.
    Otherwise defaults to "GLOBAL".
    """
    if not tickers:
        return "GLOBAL"

    vn_set = getattr(DataCollector, "_VN_TICKERS", set())
    normalized = [(t or "").strip().upper() for t in tickers]
    if normalized and all(t in vn_set for t in normalized):
        return "VN"
    return "GLOBAL"

def _parse_ticker_input(raw_value: str) -> list[str]:
    parts = raw_value.replace(",", " ").split()
    cleaned = []
    for item in parts:
        ticker = item.strip().upper()
        if ticker and ticker not in cleaned:
            cleaned.append(ticker)
    return cleaned

def prompt_tickers_from_terminal(default_tickers: list[str]) -> list[str]:
    if not sys.stdin.isatty():
        logger.info("Non-interactive terminal detected, using default tickers: %s", default_tickers)
        return default_tickers

    print("\nTicker Selection")
    print("1) Use default ticker(s):", ", ".join(default_tickers))
    print("2) Pick from suggested list")
    print("3) Enter custom ticker(s)")

    choice = input("Choose option [1/2/3] (default=1): ").strip() or "1"

    if choice == "2":
        print("\nSuggested tickers:")
        for idx, ticker in enumerate(SUGGESTED_TICKERS, start=1):
            print(f"  {idx:>2}. {ticker}")
        raw_idx = input("Enter one or more indexes (e.g. 1 6 10): ").strip()
        selected = []
        for part in raw_idx.replace(",", " ").split():
            if part.isdigit():
                index = int(part)
                if 1 <= index <= len(SUGGESTED_TICKERS):
                    ticker = SUGGESTED_TICKERS[index - 1]
                    if ticker not in selected:
                        selected.append(ticker)
        if selected:
            return selected
        logger.warning("No valid index selected. Falling back to default tickers.")
        return default_tickers

    if choice == "3":
        raw_tickers = input("Enter ticker(s), separated by comma or space: ").strip()
        parsed = _parse_ticker_input(raw_tickers)
        if parsed:
            return parsed
        logger.warning("No valid ticker entered. Falling back to default tickers.")
        return default_tickers

    return default_tickers

def _past_day(text: str) -> str:
    try:
        day = datetime.strptime(text, "%Y-%m-%d")
    except ValueError:
        raise argparse.ArgumentTypeError(f"{text} is not a date such as 2026-07-01") from None
    if day > _YESTERDAY:
        raise argparse.ArgumentTypeError("the day must be in the past")
    return text


def _run_in_past_workspace(day: str) -> int:
    """Start this command again with its files under data/as_of/<day>.

    Every stage, the quant code included, then only finds files without later data.
    """
    folder = paths.AS_OF / day
    logger.info("As of %s: files are kept in %s", day, folder)
    # Tickers may come from the prompt, so the child process keeps this terminal.
    return subprocess.run([sys.executable, *sys.argv], env={**os.environ, "FINAGENT_WORKSPACE": str(folder)}).returncode


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="FinAgent",
        description="AI-Powered Financial Data Agent - end-to-end pipeline runner.",
    )
    parser.add_argument(
        "--tickers",
        nargs="+",
        default=None,
        metavar="TICKER",
        help="One or more stock ticker symbols. If omitted, terminal will prompt.",
    )
    parser.add_argument(
        "--start",
        default=None,
        metavar="YYYY-MM-DD",
        help="Historical data start date (default: 30 months before the end).",
    )
    parser.add_argument(
        "--end",
        default=DEFAULT_END,
        metavar="YYYY-MM-DD",
        help="Historical data end date (default: yesterday).",
    )
    parser.add_argument(
        "--as-of",
        type=_past_day,
        default=None,
        metavar="YYYY-MM-DD",
        help="Use only what was public on this day, to avoid look-ahead bias. Files go to data/as_of/<day>/.",
    )
    parser.add_argument(
        "--timeframe",
        default="daily",
        choices=["daily", "weekly", "monthly", "yearly", "all"],
        help="Chart timeframe for auto-visualization export (default: %(default)s).",
    )
    parser.add_argument(
        "--skip-quant",
        action="store_true",
        help="Skip quant stages (signal generation, backtest, portfolio).",
    )
    return parser

def drop_untraded_bars(prices: pd.DataFrame) -> pd.DataFrame:
    """Remove bars without a price and flat zero-volume bars, which are not trading sessions.

    Yahoo repeats the last close on Vietnamese holidays and on sessions it has no
    data for yet, or gives the volume of a session before its prices. Those bars
    break rolling beta, show a false 0% day and dilute every per-day statistic.
    """
    if "close" in prices.columns:
        prices = prices[pd.to_numeric(prices["close"], errors="coerce").notna()].reset_index(drop=True)
    if not {"open", "high", "low", "volume"}.issubset(prices.columns):
        return prices
    untraded = (
        pd.to_numeric(prices["volume"], errors="coerce").eq(0)
        & prices["high"].eq(prices["low"])
        & prices["open"].eq(prices["close"])
    )
    # Mutual funds publish one price a day and never report volume: keep them whole.
    if untraded.all() and len(prices) >= MIN_BARS:
        return prices
    return prices[~untraded].reset_index(drop=True)


def usable_prices(frames: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    """Clean every price history and leave out those too short for the indicators."""
    usable = {}
    for ticker, frame in frames.items():
        cleaned = drop_untraded_bars(frame)
        if len(cleaned) >= MIN_BARS:
            usable[ticker] = cleaned
        else:
            logger.warning("No price data for %s. Only %d traded sessions found.", ticker, len(cleaned))
    return usable


def add_to_stored(new: pd.DataFrame, filename: str, keys: list[str]) -> pd.DataFrame:
    """Combine this run's rows with the stored file, so other dates and tickers survive.

    New values win. A stored value only fills in where this run has none.
    """
    path = PROCESSED_DATA_DIR / filename
    try:
        stored = pd.read_csv(path)
    except (FileNotFoundError, pd.errors.EmptyDataError):
        return new
    if stored.empty or not set(keys).issubset(stored.columns):
        return new
    new = new.copy()
    for frame in (new, stored):
        frame["date"] = pd.to_datetime(frame["date"], errors="coerce")
    new, stored = (f.dropna(subset=keys).drop_duplicates(keys, keep="last").set_index(keys) for f in (new, stored))
    combined = new.combine_first(stored.reindex(columns=new.columns)).reset_index()
    return combined[[*keys, *new.columns]].sort_values(keys).reset_index(drop=True)


def keep_known(raw_data: dict, day: str) -> dict:
    """Drop what was not public on ``day`` yet. Prices already stop at that day."""
    closes = {t: float(frame.sort_values("date")["close"].iloc[-1]) for t, frame in raw_data["prices"].items()}
    statements = {t: point_in_time.statements(frame, day, closes[t])
                  for t, frame in raw_data["fundamental"].items() if t in closes}
    news, macro = raw_data["news"], raw_data["macro"]
    for pattern in ("*_fundamental.csv", "macro_indicators.csv", "industry_data.csv", "news_*.csv",
                    "company_profiles.json"):
        for path in paths.RAW.glob(pattern):
            path.unlink()  # The untouched downloads still hold later figures.
    return {
        **raw_data,
        "fundamental": {t: frame for t, frame in statements.items() if not frame.empty},
        "macro": macro if macro is None or macro.empty else point_in_time.macro(macro, day),
        "news": news if news is None or news.empty else point_in_time.rows_until(news, day),
        # The source only has the peers' multiples of today.
        "industry": None,
    }


def run_collection(tickers: list[str], start: str, end: str) -> dict:
    logger.info("Stage 1: Data Collection")
    market = _infer_market_from_tickers(tickers)
    collector = DataCollector(tickers=tickers, start_date=start, end_date=end, market=market)

    prices = usable_prices(collector.fetch_stock_prices())
    if not prices:
        logger.error("No price data found for %s. Check the symbols.", ", ".join(tickers))
        sys.exit(1)
    # Unknown symbols would fail every later step, so continue without them.
    collector.tickers = [t for t in collector.tickers if t in prices]
    collector.market = _infer_market_from_tickers(collector.tickers)

    # Independent sources: waiting for them side by side takes as long as the slowest one.
    sources = {
        "benchmark"   : collector.fetch_benchmark,
        "peers"       : lambda: usable_prices(collector.fetch_peers()),
        "fundamental" : collector.fetch_financial_statements,
        "macro"       : collector.fetch_macro_indicators,
        "industry"    : collector.fetch_industry_data,
        "news"        : lambda: collector.fetch_news(query=" ".join(tickers)),
    }
    with ThreadPoolExecutor(len(sources)) as pool:
        futures = {name: pool.submit(fetch) for name, fetch in sources.items()}
        raw_data = {name: future.result() for name, future in futures.items()}
    raw_data["market"] = "VN" if collector.market == "VN" else "US"
    raw_data["prices"] = prices
    logger.info("Data collection complete - %d ticker(s) collected.", len(prices))
    return raw_data

def build_processors(raw_data: dict) -> dict:
    logger.info("Wrapper: build_processors() - bat dau clean toan bo data")
    processed = {}

    processed["prices"] = {}
    for ticker, df in raw_data.get("prices", {}).items():
        if df is not None and not df.empty:
            logger.info("  Processing price: %s", ticker)
            processed["prices"][ticker] = DataProcessor(df=df, ticker=ticker).run_pipeline()

    bm_df = raw_data.get("benchmark")
    if bm_df is not None and len(bm_df) >= MIN_BARS:
        logger.info("  Processing benchmark")
        processed["benchmark"] = DataProcessor(df=bm_df, ticker="benchmark").run_pipeline()
    else:
        logger.warning("  Benchmark data unavailable for this run. The stored benchmark stays as it is.")
        processed["benchmark"] = pd.DataFrame(columns=["date", "ticker", "close", "volume"])

    processed["peers"] = {}
    for ticker, df in raw_data.get("peers", {}).items():
        if df is not None and not df.empty:
            logger.info("  Processing peer: %s", ticker)
            processed["peers"][ticker] = DataProcessor(df=df, ticker=ticker).run_pipeline()

    news_df = raw_data.get("news")
    if news_df is not None and not news_df.empty:
        logger.info("  Processing news/sentiment data")
        p = DataProcessor(df=news_df, ticker="news")
        p.process_news()
        processed["news"] = p.df
        DataProcessor(
            df=add_to_stored(p.df, "news_processed.csv", ["date", "ticker", "headline"]), ticker="news",
        )._save_csv(filename="news_processed.csv")
    elif news_df is not None:
        # A failed or empty request must not erase the headlines collected earlier.
        news_path = PROCESSED_DATA_DIR / "news_processed.csv"
        keep_stored = news_path.exists() and len(pd.read_csv(news_path)) > 0
        processed["news"] = pd.DataFrame(
            columns=[
                "date", "ticker", "article_count", "headline", "summary", "source",
                "sentiment", "sentiment_score", "positive_count", "neutral_count",
                "negative_count", "event_type",
            ]
        )
        if not keep_stored:
            DataProcessor(df=processed["news"], ticker="news")._save_csv(filename="news_processed.csv")

    processed["fundamental"] = {}
    for ticker, df in raw_data.get("fundamental", {}).items():
        if df is not None and not df.empty:
            logger.info("  Processing fundamental: %s", ticker)
            p = DataProcessor(df=df, ticker=ticker)
            p.normalise_types()
            p.remove_duplicates()
            # Never fill statement gaps: another quarter's figure is not an estimate.
            p.engineer_fundamental_features(
                news_df=processed.get("news"),
                industry_df=raw_data.get("industry"),
            )
            processed["fundamental"][ticker] = p.df
            p._save_csv(filename=f"{ticker}_fundamental_processed.csv")

    macro_df = raw_data.get("macro")
    if macro_df is not None and not macro_df.empty:
        logger.info("  Processing macro indicators")
        p = DataProcessor(df=macro_df, ticker="macro")
        p.normalise_types()
        p.remove_duplicates()
        p.handle_missing_values(strategy="ffill")
        processed["macro"] = p.df
        DataProcessor(
            df=add_to_stored(p.df, "macro_processed.csv", ["date"]), ticker="macro",
        )._save_csv(filename="macro_processed.csv")

    industry_df = raw_data.get("industry")
    if industry_df is not None and not industry_df.empty:
        logger.info("  Processing industry data")
        p = DataProcessor(df=industry_df, ticker="industry")
        p.normalise_types()
        p.remove_duplicates()
        p.handle_missing_values(strategy="ffill")
        processed["industry"] = p.df
        p._save_csv(filename=f"industry_{raw_data.get('market', 'US')}_processed.csv")

    logger.info("Wrapper: build_processors() hoan tat.")
    return processed

def run_processing(raw_data: dict) -> dict:
    logger.info("Stage 2: Data Processing")

    processed_data = build_processors(raw_data)
    market = raw_data.get("market", "US")
    benchmark_df = processed_data.get("benchmark")
    has_benchmark = (
        benchmark_df is not None
        and not benchmark_df.empty
        and "daily_return" in benchmark_df.columns
    )
    peer_frames = processed_data.get("peers", {})
    price_frames = processed_data.get("prices", {})

    def enrich_and_save(collection_key: str, ticker: str, df, comparison_frames: list) -> None:
        processor = DataProcessor(df=df, ticker=ticker)
        processor.df = df.copy()

        if has_benchmark:
            processor.calc_beta(benchmark_df)
            processor.calc_relative_strength(benchmark_df)

        if comparison_frames:
            processed_data.setdefault("correlation", {})[ticker] = processor.calc_correlation_matrix(comparison_frames)

        processor._save_csv()
        processed_data[collection_key][ticker] = processor.df

    for ticker, df in price_frames.items():
        comparison_frames = []
        if has_benchmark:
            comparison_frames.append(benchmark_df)
        comparison_frames.extend(other_df for other_ticker, other_df in peer_frames.items() if other_ticker != ticker)
        enrich_and_save("prices", ticker, df, comparison_frames)

        # DCF: compute intrinsic price using beta and latest close from price pipeline
        fund_df = processed_data.get("fundamental", {}).get(ticker)
        if fund_df is not None and not fund_df.empty:
            price_df_enriched = processed_data["prices"].get(ticker)
            beta_val: float | None = None
            latest_close: float | None = None
            if price_df_enriched is not None:
                beta_series = price_df_enriched.get("beta", pd.Series(dtype=float))
                if isinstance(beta_series, pd.Series) and not beta_series.dropna().empty:
                    beta_val = float(beta_series.dropna().iloc[-1])
                close_series = price_df_enriched.get("close", pd.Series(dtype=float))
                if isinstance(close_series, pd.Series) and not close_series.dropna().empty:
                    latest_close = float(close_series.dropna().iloc[-1])
            fund_proc = DataProcessor(df=fund_df, ticker=ticker)
            fund_proc.calc_dcf_valuation(beta=beta_val, current_price=latest_close)
            processed_data["fundamental"][ticker] = fund_proc.df
            fund_proc._save_csv(filename=f"{ticker}_fundamental_processed.csv")

    for ticker, df in peer_frames.items():
        comparison_frames = []
        if has_benchmark:
            comparison_frames.append(benchmark_df)
        comparison_frames.extend(other_df for other_ticker, other_df in peer_frames.items() if other_ticker != ticker)
        comparison_frames.extend(other_df for other_ticker, other_df in price_frames.items() if other_ticker != ticker)
        enrich_and_save("peers", ticker, df, comparison_frames)

    if has_benchmark:
        assert benchmark_df is not None
        benchmark_processor = DataProcessor(df=benchmark_df, ticker="benchmark")
        benchmark_processor.df = benchmark_df.copy()
        benchmark_processor.df["beta"] = 1.0
        benchmark_processor.df["relative_strength"] = 1.0
        all_null_columns = [
            column
            for column in benchmark_processor.df.columns
            if benchmark_processor.df[column].isna().all()
        ]
        if all_null_columns:
            logger.info("Dropping benchmark all-null columns before save: %s", all_null_columns)
            benchmark_processor.df = benchmark_processor.df.drop(columns=all_null_columns)
        processed_data["benchmark"] = benchmark_processor.df
        # One file per market: loading Vietnamese stocks must not replace the US index.
        filename = f"benchmark_{market}_processed.csv"
        symbol = processed_data["benchmark"]["ticker"].iloc[-1]
        # Every index has its own level, and the proxy restarts at 1,000 on each run,
        # so only rows of the same published index can continue each other.
        if symbol != "VNINDEX_PROXY":
            combined = add_to_stored(benchmark_processor.df, filename, ["date", "ticker"])
            benchmark_processor.df = combined[combined["ticker"] == symbol]
        benchmark_processor._save_csv(filename=filename)

    logger.info("Processing complete.")
    return processed_data

def run_visualisation(processed_data: dict, timeframe: str = "daily") -> None:
    logger.info("Stage 3: Visualisation")

    chart_frames = {}

    for ticker, df in processed_data.get("prices", {}).items():
        if df is not None and not df.empty:
            chart_frames[ticker] = df

    if not chart_frames:
        logger.warning("No chart-ready price frames found. Skipping visualisation stage.")
        return

    visualizer = DataVisualizer(data=chart_frames)
    visualizer.render_all(timeframe=timeframe, chart_type="candlestick", include_rolling=True)
    logger.info("Visualisation complete.")

def generate_checklist_report(processed_data: dict) -> None:

    _PRICE_COLS = [
        "open", "high", "low", "close", "volume",
        "rsi_14", "macd_line", "macd_signal", "atr_14",
        "sharpe_ratio", "beta", "relative_strength",
        "stoch_k", "stoch_d", "adx_14", "williams_r_14", "cci_14",
        "ultimate_oscillator", "roc_12",
        "pivot", "pivot_s1", "pivot_r1",
    ]
    _FUNDAMENTAL_COLS = [
        "current_ratio", "quick_ratio", "cash_ratio",
        "debt_to_assets", "debt_to_capital", "financial_leverage",
        "receivable_turnover", "inventory_turnover", "cash_conversion_cycle",
        "fcf", "fcff", "fcfe",
        "gross_profit_margin", "net_profit_margin", "roe", "roa",
        "pe", "pb",
    ]
    _MACRO_COLS = [
        "fed_funds_rate", "us_interest_rate", "us_cpi", "us_gdp_growth", "us_fx_rate", "oil_price",
        "vn_interest_rate", "vn_cpi", "vn_gdp_growth", "vn_fx_rate",
    ]
    _INDUSTRY_COLS = ["industry_pe", "industry_pb"]
    _NEWS_COLS     = ["sentiment", "sentiment_score", "event_type"]

    results = []

    def check_df(label: str, df, required_cols: list[str], min_rows: int = 1) -> None:
        if df is None or (hasattr(df, "empty") and df.empty):
            results.append((label, "dataframe", "FAIL", "empty or None"))
            return
        row_count = len(df)
        results.append((label, "row_count", "PASS" if row_count >= min_rows else "FAIL",
                         f"{row_count} rows"))
        for col in required_cols:
            present   = col in df.columns
            non_null  = int(df[col].notna().sum()) if present else 0
            pct       = round(100 * non_null / row_count, 1) if row_count else 0
            status    = "PASS" if present and non_null > 0 else ("WARN" if present else "FAIL")
            note      = f"{pct}% non-null" if present else "missing column"
            results.append((label, col, status, note))

    prices_dict = processed_data.get("prices", {})
    for ticker, df in prices_dict.items():
        check_df(f"price:{ticker}", df, _PRICE_COLS, min_rows=100)

    fundamental_dict = processed_data.get("fundamental", {})
    for ticker, df in fundamental_dict.items():
        check_df(f"fundamental:{ticker}", df, _FUNDAMENTAL_COLS, min_rows=1)

    check_df("macro",    processed_data.get("macro"),    _MACRO_COLS,    min_rows=10)
    check_df("industry", processed_data.get("industry"), _INDUSTRY_COLS, min_rows=1)
    news = processed_data.get("news")
    if news is None or news.empty:
        results.append(("news", "dataframe", "WARN", "no headlines, which need NEWS_API_KEY"))
    else:
        check_df("news", news, _NEWS_COLS, min_rows=1)

    pass_n = sum(1 for _, _, s, _ in results if s == "PASS")
    warn_n = sum(1 for _, _, s, _ in results if s == "WARN")
    fail_n = sum(1 for _, _, s, _ in results if s == "FAIL")

    separator = "-" * 72
    logger.info(separator)
    logger.info("CHECKLIST REPORT   PASS:%d  WARN:%d  FAIL:%d  (total %d checks)",
                pass_n, warn_n, fail_n, len(results))
    logger.info(separator)
    logger.info("%-28s %-26s %-6s %s", "SECTION", "ITEM", "STATUS", "NOTE")
    logger.info(separator)
    for section, item, status, note in results:
        if status != "PASS":
            logger.info("%-28s %-26s %-6s %s", section[:28], item[:26], status, note)
    logger.info(separator)
    if fail_n == 0 and warn_n == 0:
        logger.info("All checks PASSED.")
    else:
        logger.info("Review WARN/FAIL rows above. WARN = optional or empty, FAIL = missing.")
    logger.info(separator)

def run_quant_pipeline(tickers: list[str]) -> dict[str, dict]:
    """Run quant extension stages (5-7) with per-stage fault isolation."""
    quant_results: dict[str, dict] = {
        "signals": {},
        "backtests": {},
        "portfolio": {},
        "risk": {},
    }

    logger.info("Stage 5: Quant Signal Generation")
    signal_results = QuantStrategy.run_for_universe(tickers)
    quant_results["signals"] = signal_results
    success_signal_tickers = list(signal_results.keys())
    logger.info(
        "Stage 5 complete | requested=%d | success=%d",
        len(tickers),
        len(success_signal_tickers),
    )

    if not success_signal_tickers:
        logger.warning("No successful signal outputs. Skipping Stage 6-7.")
        return quant_results

    logger.info("Stage 6: Strategy Backtesting")
    backtest_results = Backtester.run_for_universe(success_signal_tickers)
    quant_results["backtests"] = backtest_results
    success_backtest_tickers = list(backtest_results.keys())
    logger.info(
        "Stage 6 complete | input=%d | success=%d",
        len(success_signal_tickers),
        len(success_backtest_tickers),
    )

    if not success_backtest_tickers:
        logger.warning("No successful backtest outputs. Skipping Stage 7.")
        return quant_results

    logger.info("Stage 7: Portfolio Optimization")
    try:
        portfolio_optimizer = PortfolioOptimizer(tickers=success_backtest_tickers)
        portfolio_results = portfolio_optimizer.run_for_universe()
        quant_results["portfolio"] = portfolio_results
        logger.info("Stage 7 complete | strategies=%s", list(portfolio_results.keys()))

        logger.info("Stage 8: Risk Overlay & Position Management")
        risk_manager = RiskManager()
        risk_results = risk_manager.run_for_universe()
        quant_results["risk"] = risk_results
        logger.info("Stage 8 complete | strategies=%s", list(risk_results.keys()))
    except Exception as exc:
        logger.exception("Stage 7/8 failed: %s", exc)

    return quant_results

def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    if args.as_of:
        if paths.WORKSPACE != paths.AS_OF / args.as_of:
            sys.exit(_run_in_past_workspace(args.as_of))
        args.end = min(args.end, args.as_of)
    if args.start is None:
        args.start = (pd.Timestamp(args.end) - relativedelta(months=30)).strftime("%Y-%m-%d")
    if args.start >= args.end:
        parser.error("the start date must be before the end date")

    args.tickers = [ticker.upper() for ticker in args.tickers] if args.tickers else prompt_tickers_from_terminal(DEFAULT_TICKERS)

    logger.info("FinAgent pipeline starting.")
    logger.info("Tickers : %s", args.tickers)
    logger.info("Period  : %s to %s", args.start, args.end)
    logger.info("Charts  : timeframe=%s", args.timeframe)
    logger.info("Quant   : %s", "disabled" if args.skip_quant else "enabled")

    try:
        raw_data       = run_collection(args.tickers, args.start, args.end)
        if args.as_of:
            raw_data = keep_known(raw_data, args.as_of)
        processed_data = run_processing(raw_data)
        run_visualisation(processed_data, timeframe=args.timeframe)

        generate_checklist_report(processed_data)

        if not args.skip_quant:
            quant_results = run_quant_pipeline(args.tickers)
            logger.info(
                "Quant summary | signals=%d | backtests=%d | portfolio_strategies=%d | risk_strategies=%d",
                len(quant_results.get("signals", {})),
                len(quant_results.get("backtests", {})),
                len(quant_results.get("portfolio", {})),
                len(quant_results.get("risk", {})),
            )

    except KeyboardInterrupt:
        logger.warning("Pipeline interrupted by user.")
        sys.exit(0)
    except Exception as exc:
        logger.exception("Pipeline failed with an unexpected error: %s", exc)
        sys.exit(1)

    logger.info("FinAgent pipeline finished successfully.")
