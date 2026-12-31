# Reference

Details behind the [README](../README.md): command line, modules, file formats and data sources.
The design notes written for each stage are in [`docs/stages/`](stages/).

- [Command line](#command-line)
- [Past days](#past-days)
- [Modules](#modules)
- [Processed data schema](#processed-data-schema)
- [Data sources](#data-sources)
- [Exported charts](#exported-charts)
- [Quant outputs](#quant-outputs)
- [Sample data](#sample-data)

## Command line

```bash
# Run with interactive ticker selection prompt
python main.py

# Specify tickers directly via CLI
python main.py --tickers AAPL MSFT

# Custom date range
python main.py --tickers TSLA --start 2024-01-01 --end 2024-12-31

# Only what was public on a past day
python main.py --tickers AAPL MSFT --as-of 2026-07-01

# Data and charts only, without the quant stages
python main.py --tickers FPT VCB --skip-quant
```

| Argument       | Default       | Description                                                        |
| -------------- | ------------- | ------------------------------------------------------------------ |
| `--tickers`    | _(prompt)_    | One or more stock ticker symbols. Omit to get an interactive menu. |
| `--start`      | 30 months before the end | Historical data start date (YYYY-MM-DD)                 |
| `--end`        | Yesterday     | Historical data end date (YYYY-MM-DD)                              |
| `--as-of`      | _(off)_       | Use only what was public on this past day (YYYY-MM-DD)             |
| `--timeframe`  | `daily`       | Chart timeframe: `daily`, `weekly`, `monthly`, `yearly`, `all`     |
| `--skip-quant` | `False`       | Skip signals, backtest, portfolio and risk stages                  |

> **Note:** Keep at least a year of history. Long-window indicators (MA200, rolling
> 252-day Sharpe) are empty until they have enough sessions.

## Past days

Judging a decision with figures published after it is look-ahead bias. Two controls remove them, with the
same rules in `analysis/point_in_time.py`:

- **Dashboard:** *As of* in the sidebar applies to every page. The address keeps the day, as in
  `/stock?ticker=AAPL&asof=2026-07-01`.
- **Command line:** `--as-of` cuts the data before any indicator, signal or backtest is computed. All files
  of that run go to `data/as_of/<day>/`, apart from the latest data. The environment variable
  `FINAGENT_WORKSPACE` points the dashboard to such a folder.

| Data | Known on the chosen day |
| --- | --- |
| Prices, benchmark, news | Rows dated up to that day |
| Quarterly statements | 60 days after the quarter ends |
| Fed funds rate, US CPI, US GDP | 32, 45 and 121 days after the date of the figure |
| Yearly World Bank and IMF series | About 18 months after the start of the year they cover |
| Market value, P/E, P/S, P/B | Recalculated with the close of that day |
| Peer averages | Left out: the source only has today's |

Limits to keep in mind:

- The release delays are typical values, not the actual date of each release.
- Statements and economic series are the versions available today, so later revisions are included.
- Prices are adjusted for dividends and splits that came later. Returns are not affected, price levels are.
- The free source keeps about five quarters. Further back, figures that need four quarters show N/A.
- Today's list of stocks leaves out companies that were delisted since.

## Modules

### pipeline/collector.py — Data Collection

`DataCollector` fetches raw financial data from multiple sources and saves
everything to `data/raw/` as CSV files.

**Public methods:**

| Method                         | Output file                | Description                                               |
| ------------------------------ | -------------------------- | --------------------------------------------------------- |
| `fetch_stock_prices()`         | `<TICKER>_prices.csv`      | OHLCV daily history via yfinance                          |
| `fetch_benchmark()`            | `benchmark_<SYMBOL>.csv`   | Benchmark index: VN uses official `VNINDEX` via vnstock (VCI) with yfinance/proxy fallback; US uses the S&P 500 total return index `^SP500TR`, because stock prices include dividends, with `^GSPC` as fallback |
| `fetch_peers(peers)`           | `peer_<TICKER>.csv`        | Peer tickers matched by sector and market-cap             |
| `fetch_financial_statements()` | `<TICKER>_fundamental.csv` | Quarterly income statement, balance sheet, cash flow      |
| `fetch_macro_indicators()`     | `macro_indicators.csv`     | FRED rates/CPI + yfinance commodities/FX in wide format   |
| `fetch_industry_data(peers)`   | `industry_data.csv`        | Peer-averaged fundamental metrics                         |
| `fetch_news(query)`            | `news_<TICKER>.csv`        | Relevance-filtered news from NewsAPI, one row per article |
| `fetch_intraday()`             | `intraday_<TICKER>.csv`    | Optional short-term 5-minute OHLCV                        |

**Requests:** prices are downloaded in one batch and the independent sources run side by side,
with at most six company requests at a time. Sector and market cap, used to pick peers, are kept
for a week in `data/raw/company_profiles.json`. `vnstock` is only loaded for Vietnamese stocks.

**News relevance filtering:**  
Short or ambiguous tickers (e.g. `V` for Visa) are automatically expanded to
their full company names using `_NEWS_ENTITY_ALIASES`. Each article is checked
against finance-context keywords and per-ticker exclusion keywords before being
kept. Articles that pass the filter carry one of eight `event_type` labels:
`dividend`, `earnings`, `m&a`, `management_change`, `expansion`, `legal`,
`macro`, `general`.

**Data validation (`_validate_df`)** runs after every fetch and:

1. Logs missing value counts.
2. Drops rows where all value columns are NaN.
3. Sorts by `date` ascending.

### pipeline/processor.py — Data Cleaning & Feature Engineering

`DataProcessor` is initialised with a single raw DataFrame and a ticker
symbol. All methods return `self` for chaining. The full pipeline is
executed by `run_pipeline()` which saves the result to `data/processed/`.

**Cleaning steps:**

| Method                               | Description                                                                                                   |
| ------------------------------------ | ------------------------------------------------------------------------------------------------------------- |
| `handle_missing_values(strategy)`    | `ffill` then `bfill` for price series; statements keep their gaps                                             |
| `remove_duplicates()`                | Deduplicates on `(date, ticker)` with logging                                                                 |
| `normalise_types()`                  | Casts `date` to datetime, auto-detects and casts all numeric-like columns to float64, strips currency symbols |
| `detect_outliers(method, threshold)` | IQR method on `daily_return`; flags an `is_outlier` boolean column                                            |

**Feature engineering — return metrics:**

| Column                                                                | Description                         |
| --------------------------------------------------------------------- | ----------------------------------- |
| `daily_return`                                                        | $r_t = (P_t - P_{t-1}) / P_{t-1}$   |
| `log_return`                                                          | $\ln(P_t / P_{t-1})$                |
| `cum_return_7d`, `cum_return_30d`, `cum_return_90d`, `cum_return_ytd` | Cumulative returns over each window |

**Feature engineering — trend indicators:**

| Column                                 | Description                                   |
| -------------------------------------- | --------------------------------------------- |
| `ma7`, `ma20`, `ma30`, `ma50`, `ma200` | Simple moving averages                        |
| `ema12`, `ema26`                       | Exponential moving averages (inputs for MACD) |

**Feature engineering — volatility & risk:**

| Column                              | Description                                          |
| ----------------------------------- | ---------------------------------------------------- |
| `volatility_20`, `volatility_60`    | Rolling std dev of daily returns (annualised)        |
| `bb_upper`, `bb_middle`, `bb_lower` | Bollinger Bands (20-day, 2 σ)                        |
| `atr_14`                            | Average True Range (14-day)                          |
| `drawdown`                          | Peak-to-trough drawdown                              |
| `sharpe_ratio`                      | Rolling 252-day annualised Sharpe ratio              |
| `beta`                              | Rolling 60-day beta vs benchmark (first 60 rows NaN) |

**Feature engineering — momentum oscillators:**

| Column                                  | Description                                  |
| --------------------------------------- | -------------------------------------------- |
| `rsi_14`                                | Relative Strength Index (14-day)             |
| `macd_line`, `macd_signal`, `macd_hist` | MACD (EMA12 − EMA26, EMA9 signal, histogram) |

**Multi-asset features:**

| Method                                 | Description                                             |
| -------------------------------------- | ------------------------------------------------------- |
| `calc_correlation_matrix(other_dfs)`   | Pairwise return correlation across assets               |
| `calc_relative_strength(benchmark_df)` | Ratio of stock cumulative return to benchmark (RS Line) |

**Fundamental periods:**

| Metric                               | Basis                                                        |
| ------------------------------------ | ------------------------------------------------------------ |
| `revenue_growth`                     | Latest quarter vs the same quarter one year earlier          |
| `roe`, `roa`                         | Trailing twelve-month net income over latest balance sheet   |
| Turnover, DSO, DIO, DPO, CCC         | Quarterly flows annualised to match a 365-day year           |

A metric is `NaN` when a quarter it needs was not reported.

**News processing:**

`process_news()` is a standalone method (not part of the price pipeline). It
removes duplicate headlines, encodes sentiment (`positive=1`, `neutral=0`,
`negative=-1`) and keeps **one row per article**.

**Pipeline execution:**

| Method                    | Description                                                                |
| ------------------------- | -------------------------------------------------------------------------- |
| `run_pipeline()`          | Runs all cleaning + feature engineering steps; returns processed DataFrame |
| `run_pipeline_and_save()` | Runs pipeline and saves result to `data/processed/<TICKER>_processed.csv`  |

### pipeline/visualizer.py — Visualisation

Generates chart files and saves them to `data/processed/visualization/`.

| Method                          | Description                                          |
| ------------------------------- | ---------------------------------------------------- |
| `price_trend_chart(ticker)`     | Closing price with MA overlays and volume bars       |
| `correlation_heatmap()`         | Correlation heatmap across selected indicators       |
| `returns_distribution(tickers)` | Histogram and KDE of daily returns (robust fallback) |
| `rolling_stats_chart(ticker)`   | Moving averages with Bollinger Bands shading         |

Notes:

- Returns distribution includes risk marker lines (Return=0, Mean, Median, VaR 95%, VaR 99%) and a dedicated right-side legend panel.
- KDE rendering includes a fallback smoothed density line when SciPy KDE is not stable for a given sample.

### analysis/ai_agent.py — AI Analysis

Builds structured JSON context from processed DataFrames and submits
grounded prompts to the configured LLM provider.

| Method                     | Description                                                      |
| -------------------------- | ---------------------------------------------------------------- |
| `generate_full_analysis()` | Every section for one stock, plus a comparison if a peer is given |

## Processed data schema

All processed CSVs are saved to `data/processed/processed_data/`. Loading more stocks
adds to these files; it does not remove other tickers, dates or markets.

| File                                 | Description                                  | Main columns |
| ------------------------------------ | -------------------------------------------- | ------------ |
| `<TICKER>_processed.csv`             | Prices and indicators                        | OHLCV, `daily_return`, `ma20`, `ma50`, `ma200`, `rsi_14`, `macd_line`, `bb_upper`, `bb_lower`, `volatility_30`, `volatility_60`, `beta`, `var_95`, `drawdown`, `sharpe_ratio`, `relative_strength`, event flags |
| `<TICKER>_fundamental_processed.csv` | Quarterly statements and ratios              | `revenue`, `net_income`, `equity`, `total_debt`, `operating_cash_flow`, `fcfe`, `roe`, `pe`, `pb`, `market_cap`, `quote_price`, `dcf_intrinsic_price`, `industry`, currencies |
| `benchmark_<US or VN>_processed.csv` | Market index, one file per market            | `date`, `ticker`, `close`, `daily_return` |
| `macro_processed.csv`                | US and Vietnamese macro series, daily        | `fed_funds_rate`, `us_interest_rate`, `us_cpi`, `us_gdp_growth`, `oil_price`, `vn_interest_rate`, `vn_cpi`, `vn_fx_rate` |
| `industry_<US or VN>_processed.csv`  | Averages of the main ticker's peers          | `industry_roe`, `industry_margin`, `industry_pe`, `industry_pb` |
| `news_processed.csv`                 | One row per article                          | `headline`, `source`, `sentiment`, `sentiment_score`, `event_type` |

## Data sources

| Source        | Library / API   | Data Type                                    | Free Tier           |
| ------------- | --------------- | -------------------------------------------- | ------------------- |
| vnstock (VCI) | vnstock API     | Official VNINDEX EOD benchmark (VN market)  | Public access       |
| Yahoo Finance | yfinance        | Stock prices, benchmark, peers, fundamentals | No API key required |
| NewsAPI       | REST API        | Financial news articles                      | 100 requests/day    |
| FRED          | REST API (HTTP) | Fed funds rate, 10Y yield, CPI               | API key optional    |
| yfinance      | yfinance        | DXY, gold price (GC=F), oil price (CL=F)     | No API key required |

## Exported charts

| No. | Chart                         | Library | Description                                       |
| --- | ----------------------------- | ------- | ------------------------------------------------- |
| 1   | Price Trend + Volume          | Plotly  | Closing price with MA overlays and volume bars    |
| 2   | Correlation Heatmap           | Plotly  | Correlation matrix across selected indicators     |
| 3   | Returns Distribution          | Plotly  | Histogram + KDE of daily returns with VaR markers |
| 4   | Rolling Stats/Bollinger Bands | Plotly  | SMA with upper and lower band shading             |

Generated files are exported to `data/processed/visualization/` as both HTML and PNG (PNG export is best-effort depending on local image backend availability).

## Quant outputs

The stages below run with `main.py`. To write and compare your own strategies, see the [strategy lab](strategies.md).

| Folder | Written by |
| --- | --- |
| `data/quant_outputs/signals/` | `quant/strategy.py`: Buy, Sell or Hold signals |
| `data/quant_outputs/backtests/` | `quant/backtester.py`: equity curve, trade log and metrics |
| `data/quant_outputs/portfolio/` | `quant/portfolio.py`: weights and portfolio results |
| `data/quant_outputs/strategies/` | `quant/lab.py`: daily results, weights and summary per strategy |
| `data/quant_outputs/risk/` | `quant/risk_manager.py`: exposure, equity and metrics after the risk rules |

## Sample data

Until you load your first stock, the pages show the sample in `data/sample/`. To refresh it,
load the tickers and run `python scripts/build_sample_data.py AAPL MSFT FPT`. Then rewrite
the example analyses with `python scripts/build_sample_analysis.py AAPL FPT AAPL:MSFT`, which
needs a Gemini key.
