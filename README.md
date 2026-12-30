# FinAgent

**AI-Powered Financial Data Agent**
IT Application in Banking and Finance - 2026

FinAgent collects prices, financial statements, macro series and news for US and
Vietnamese stocks, checks and enriches them, and presents them in an interactive
dashboard. A separate quant extension turns the same data into signals and backtests.

[![Open the live demo](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://finagent-thanhizme.streamlit.app/)

**[Open the live demo](https://finagent-thanhizme.streamlit.app/)** with sample data for 14 stocks. No installation or account needed. If the app
is asleep, wake it with the button on the page and wait a moment.

![Compare page: cumulative return of four stocks against the S&P 500](docs/images/compare.png)

| Overview | Stock |
| --- | --- |
| ![Overview table with filters](docs/images/overview.png) | ![Candlestick chart with moving averages](docs/images/stock.png) |

**Interactive DCF:** move the growth and discount rates, see the growth the market price
already assumes, and check how much the answer depends on each input.

![DCF model with sensitivity table](docs/images/dcf.png)

**AI analysis:** a Gemini briefing written from the same figures. The demo shows three
finished examples.

![AI analysis of Apple](docs/images/ai.png)

**Run it locally in two commands.** The repository includes the same sample data, so the
dashboard works before you download anything or set an API key:

```bash
pip install -r demo/requirements.txt
streamlit run web_app.py
```

To load your own stocks, follow the [Quick Start](#quick-start).

---

## Table of Contents

- [Project Structure](#project-structure)
- [Features](#features)
- [Quant Extension](#quant-extension)
- [Quick Start](#quick-start)
- [Configuration](#configuration)
- [Usage](#usage)
- [Pipeline Overview](#pipeline-overview)
- [Modules](#modules)
- [Processed Data Schema](#processed-data-schema)
- [Data Sources](#data-sources)
- [Visualisations](#visualisations)
- [Local Dashboard](#local-dashboard)
- [Public Demo](#public-demo)
- [AI Analysis](#ai-analysis)
- [License](#license)

---

## Project Structure

```
FinAgent/
├── data/
│   ├── raw/                         # Raw data fetched from APIs
│   ├── processed/
│       ├── processed_data/          # Cleaned, feature-engineered CSVs
│       └── visualization/           # Exported HTML/PNG charts
│   ├── sample/                      # Data shown before the first load
│   └── quant_outputs/               # Quant artifacts (signals, backtests, portfolio)
│       ├── signals/                 # Strategy signals (Buy/Sell/Hold)
│       ├── backtests/               # Equity curves, trade logs, metrics
│       └── portfolio/               # Weights and portfolio-level outputs
├── dashboard/                       # Streamlit presentation layer
│   ├── charts/                      # Plotly figure builders
│   ├── views/                       # One module per page
│   ├── components.py                # Cards, tables, pickers
│   ├── data.py                      # Cached file access and pipeline runner
│   ├── theme.py                     # Design tokens and Plotly template
│   └── universe.py                  # Tickers by market and sector
├── modules/
│   ├── __init__.py        # Package exports
│   ├── analytics.py       # Descriptive metrics for the dashboard
│   ├── collector.py       # Stage 1 - Data Collection
│   ├── processor.py       # Stage 2 - Data Processing & Feature Engineering
│   ├── visualizer.py      # Stage 3 - Visualization & Reporting
│   ├── ai_agent.py        # Stage 4 - AI Financial Interpretation
│   ├── quant_strategy.py  # Stage 5 - Signal Generation
│   ├── backtester.py      # Stage 6 - Strategy Backtesting
│   ├── portfolio.py       # Stage 7 - Portfolio Construction & Optimization
│   └── risk_manager.py    # Stage 8 - Risk Overlay & Position Management
├── notebooks/
│   └── docs/
│       ├── stage1_data_collection.md
│       ├── stage2_processing_feature_engineering.md
│       ├── stage3_visualization_reporting.md
│       ├── stage4_ai_financial_interpretation.md
│       ├── stage5_signal_generation.md
│       ├── stage6_strategy_backtesting.md
│       ├── stage7_portfolio_optimization.md
│       └── stage8_risk_overlay_position_management.md
├── demo/                  # Read-only entry point for a public deployment
├── scripts/               # Builders for the sample data and example analyses
├── cleanup/               # Remove generated files
├── docs/images/           # README screenshots
├── .env                   # Local secrets - never commit (git-ignored)
├── .env.example           # API key configuration template
├── .gitignore
├── requirements.txt
├── main.py                # Pipeline entry point
├── web_app.py             # Dashboard entry point and page navigation
├── LICENSE
└── README.md
```

---

## Features

| Module         | Capability                                                                                                                                                                               |
| -------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **Collector**  | Stock prices, financial statements, benchmark & peers (yfinance), news with relevance filtering (NewsAPI), macro indicators (FRED + yfinance), industry aggregates                       |
| **Processor**  | Missing value handling, duplicate removal, type normalisation, IQR outlier detection, full technical indicator suite, rolling beta/Sharpe, relative strength, news sentiment aggregation |
| **Visualizer** | Price trend + volume, correlation heatmap, returns distribution, rolling stats / Bollinger Bands                                                                                         |
| **AI Agent**   | Executive summary, macro, financial health, valuation and peer comparison, written by Gemini |
| **Quant Strategy** | Converts processed indicators into explicit trading signals (`Buy/Sell/Hold`) with combined signal scoring                                                                          |
| **Backtester** | Vectorized backtest with transaction cost + slippage, equity curve, trade log, and core performance metrics                                                                             |
| **Portfolio**  | Portfolio construction helpers: equal-weight, Max Sharpe search, and Risk Parity approximation                                                                                           |
| **Risk Manager** | Risk overlays for stop-loss, trailing stop, and volatility-targeted position sizing                                                                                                    |

---

## Quant Extension

The quant extension is additive and non-breaking:

- Existing modules (`collector.py`, `processor.py`, `visualizer.py`, `ai_agent.py`) remain unchanged in role.
- Quant artifacts are isolated under `data/quant_outputs/`.
- The Streamlit entrypoint remains `web_app.py`.

### Quant Output Paths

- `data/quant_outputs/signals/`: signal files from `quant_strategy.py`
- `data/quant_outputs/backtests/`: equity curve, trade log, metrics from `backtester.py`
- `data/quant_outputs/portfolio/`: optimized weights and portfolio outputs from `portfolio.py`

---

## Quick Start

### 1. Clone the repository

```bash
git clone https://github.com/Thanhizme/FinAgent.git
cd FinAgent
```

### 2. Create and activate a virtual environment

Python 3.12 or newer. The pinned versions are tested on Python 3.14.

```bash
python -m venv .venv

# Windows
.venv\Scripts\activate

# macOS / Linux
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

**Official VN-Index.** The pipeline reads it through `vnstock` when that package is installed.
`vnstock` and its dependency `vnai` are currently not available on PyPI, so they are not in
`requirements.txt`. Without them, Vietnamese stocks are compared with an equally weighted
basket of ten large caps, and the dashboard says so.

### 4. Configure API keys (optional)

Prices, statements and macro data need no key. NewsAPI adds headlines and Gemini adds the
AI analysis.

```bash
# Windows
copy .env.example .env

# macOS / Linux
cp .env.example .env
```

Open `.env` and fill in your API keys. See the [Configuration](#configuration) section for details.

### 5. Open the dashboard

```bash
streamlit run web_app.py
```

Load stocks on the **Data** page, or run the pipeline from the command line:

```bash
python main.py
```

When `--tickers` is not provided, an interactive menu lets you choose the default ticker, pick from a suggested list, or enter any custom symbols.

---

## Configuration

All secrets and runtime settings are managed via the `.env` file.
See [`.env.example`](.env.example) for the complete list of supported variables.

| Variable         | Needed for                                                             |
| ---------------- | ---------------------------------------------------------------------- |
| `GEMINI_API_KEY` | The AI Analysis page                                                   |
| `NEWS_API_KEY`   | Headlines and sentiment                                                |
| `FRED_API_KEY`   | Nothing by default: without it the same series come from FRED's public CSV files |

Get your free Gemini API key at: https://aistudio.google.com/app/apikey  
Get your free FRED API key at: https://fred.stlouisfed.org/docs/api/api_key.html

---

## Usage

```bash
# Run with interactive ticker selection prompt
python main.py

# Specify tickers directly via CLI
python main.py --tickers AAPL MSFT

# Custom date range
python main.py --tickers TSLA --start 2024-01-01 --end 2024-12-31

# Data and charts only, without the quant stages
python main.py --tickers FPT VCB --skip-quant
```

### CLI Reference

| Argument       | Default       | Description                                                        |
| -------------- | ------------- | ------------------------------------------------------------------ |
| `--tickers`    | _(prompt)_    | One or more stock ticker symbols. Omit to get an interactive menu. |
| `--start`      | 30 months ago | Historical data start date (YYYY-MM-DD)                            |
| `--end`        | Yesterday     | Historical data end date (YYYY-MM-DD)                              |
| `--timeframe`  | `daily`       | Chart timeframe: `daily`, `weekly`, `monthly`, `yearly`, `all`     |
| `--skip-quant` | `False`       | Skip signals, backtest, portfolio and risk stages                  |
| `--skip-ai`    | `False`       | Skip the AI stage. The written analysis runs from the dashboard.   |
| `--provider`   | `gemini`      | LLM provider. Only `gemini` is supported.                          |

> **Note:** Keep at least a year of history. Long-window indicators (MA200, rolling
> 252-day Sharpe) are empty until they have enough sessions.

---

## Pipeline Overview

```
Stage 1             Stage 2             Stage 3             Stages 5-8 (optional)
Data Collection --> Data Processing --> Chart Export   --> Signals, Backtest, Portfolio, Risk
collector.py        processor.py        visualizer.py       quant modules
                          |
                          +--> Dashboard (web_app.py) --> Stage 4: AI Analysis (ai_agent.py)
```

Each stage passes its output to the next. Failures are caught, logged, and
propagated cleanly to avoid silent data corruption.

---

## Modules

### collector.py — Data Collection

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

---

### processor.py — Data Cleaning & Feature Engineering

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

---

### visualizer.py — Visualisation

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

---

### ai_agent.py — AI Analysis

Builds structured JSON context from processed DataFrames and submits
grounded prompts to the configured LLM provider.

| Method                     | Description                                                      |
| -------------------------- | ---------------------------------------------------------------- |
| `generate_full_analysis()` | Every section for one stock, plus a comparison if a peer is given |

---

## Processed Data Schema

All processed CSVs are saved to `data/processed/processed_data/`. Loading more stocks
adds to these files; it does not remove other tickers, dates or markets.

| File                                 | Description                                  | Main columns |
| ------------------------------------ | -------------------------------------------- | ------------ |
| `<TICKER>_processed.csv`             | Prices and indicators                        | OHLCV, `daily_return`, `ma20`, `ma50`, `ma200`, `rsi_14`, `macd_line`, `bb_upper`, `bb_lower`, `volatility_30`, `volatility_60`, `beta`, `var_95`, `drawdown`, `sharpe_ratio`, `relative_strength`, event flags |
| `<TICKER>_fundamental_processed.csv` | Quarterly statements and ratios              | `revenue`, `net_income`, `equity`, `total_debt`, `operating_cash_flow`, `fcfe`, `roe`, `pe`, `pb`, `market_cap`, `dcf_intrinsic_price`, `industry`, currencies |
| `benchmark_<US or VN>_processed.csv` | Market index, one file per market            | `date`, `ticker`, `close`, `daily_return` |
| `macro_processed.csv`                | US and Vietnamese macro series, daily        | `fed_funds_rate`, `us_interest_rate`, `us_cpi`, `us_gdp_growth`, `oil_price`, `vn_interest_rate`, `vn_cpi`, `vn_fx_rate` |
| `industry_<US or VN>_processed.csv`  | Averages of the main ticker's peers          | `industry_roe`, `industry_margin`, `industry_pe`, `industry_pb` |
| `news_processed.csv`                 | One row per article                          | `headline`, `source`, `sentiment`, `sentiment_score`, `event_type` |

---

## Data Sources

| Source        | Library / API   | Data Type                                    | Free Tier           |
| ------------- | --------------- | -------------------------------------------- | ------------------- |
| vnstock (VCI) | vnstock API     | Official VNINDEX EOD benchmark (VN market)  | Public access       |
| Yahoo Finance | yfinance        | Stock prices, benchmark, peers, fundamentals | No API key required |
| NewsAPI       | REST API        | Financial news articles                      | 100 requests/day    |
| FRED          | REST API (HTTP) | Fed funds rate, 10Y yield, CPI               | API key optional    |
| yfinance      | yfinance        | DXY, gold price (GC=F), oil price (CL=F)     | No API key required |

---

## Visualisations

| No. | Chart                         | Library | Description                                       |
| --- | ----------------------------- | ------- | ------------------------------------------------- |
| 1   | Price Trend + Volume          | Plotly  | Closing price with MA overlays and volume bars    |
| 2   | Correlation Heatmap           | Plotly  | Correlation matrix across selected indicators     |
| 3   | Returns Distribution          | Plotly  | Histogram + KDE of daily returns with VaR markers |
| 4   | Rolling Stats/Bollinger Bands | Plotly  | SMA with upper and lower band shading             |

Generated files are exported to `data/processed/visualization/` as both HTML and PNG (PNG export is best-effort depending on local image backend availability).

---

## Local Dashboard

Run the local dashboard with:

```bash
python -m streamlit run web_app.py
```

| Page             | What it shows                                                                                                                                  |
| ---------------- | ---------------------------------------------------------------------------------------------------------------------------------------------- |
| **Overview**     | Every loaded stock with returns, trend and risk, or with fundamentals. Filter by sector and by limits on ten metrics |
| **Stock**        | Candles with overlays, RSI/MACD panels and event markers; drawdown, return distribution, monthly heatmap; quarterly results, margins, valuation; interactive DCF |
| **Compare**      | 2 to 8 stocks from one market: performance, 20 risk metrics, fundamentals, valuation, correlation and efficient frontier                       |
| **Macro & News** | US and Vietnamese indicators, sensitivity of a stock to macro moves, headline sentiment and topics                                             |
| **AI Analysis**  | Gemini briefing for one stock or a pair                                                                                                        |
| **Data**         | Load or refresh tickers with live pipeline progress                                                                                            |

Load the tickers you want to compare in a single run, so they cover the same dates. The
US index includes dividends, like the stock prices. The VN-Index does not, and the pages
say so where it matters.

Until you load your first stock, the pages show the sample in `data/sample/`. To refresh it,
load the tickers and run `python scripts/build_sample_data.py AAPL MSFT FPT`. Then rewrite
the example analyses with `python scripts/build_sample_analysis.py AAPL FPT AAPL:MSFT`, which
needs a Gemini key.

Every page shows the same DCF estimate: free cash flow growing 5% a year for five years and
2.5% after that, discounted at a CAPM rate. It is a starting point, not a forecast. Change the
inputs on the DCF tab of the Stock page.

To add a page, create a module with a `render()` function in `dashboard/views/` and register it
in `web_app.py`.

---

## Public Demo

The [live demo](https://finagent-thanhizme.streamlit.app/) runs `demo/app.py`, which serves the same pages from the sample data only: visitors cannot run the
pipeline or use an API key. To host your own copy for free on
[Streamlit Community Cloud](https://share.streamlit.io), create an app from this repository
with `demo/app.py` as the main file. It installs only `demo/requirements.txt` and needs no
secrets.

---

## AI Analysis

The AI module serialises key statistics from processed DataFrames into a
structured JSON prompt, instructing the model to reference specific figures
in its output. This approach minimises hallucinations and ensures all
commentary is grounded in the actual dataset.

The AI Analysis page sends the figures to Google Gemini and shows five sections: executive
summary, macro, financial health, valuation, and a comparison when you pick a second stock.
Returns, twelve-month cash flows and the DCF estimate are the ones shown on the other pages.

Disclaimer: AI-generated outputs are for educational purposes only and do
not constitute financial advice.

---

## Tests with full data

- VN: ADS vs TCM
- US: AAPL vs MSFT

---

## License

Released under the [MIT License](LICENSE). Market data belongs to its providers and is
included for demonstration only.
