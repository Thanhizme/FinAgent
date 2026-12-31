# FinAgent

[![Open the live demo](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://finagent-thanhizme.streamlit.app/)

FinAgent compares US and Vietnamese stocks on price, risk, fundamentals and valuation. A data
pipeline collects prices, financial statements, macro series and news, checks them, and feeds an
interactive dashboard. A separate quant extension turns the same data into signals and backtests.

**[Open the live demo](https://finagent-thanhizme.streamlit.app/)** with sample data for 14 stocks. Pick one
of more than 200 other US and Vietnamese companies and it is fetched for you. No installation or account
needed. If the app is asleep, wake it with the button on the page. Or go straight to:

- [Four US stocks side by side](https://finagent-thanhizme.streamlit.app/compare?tickers=AAPL,MSFT,LMT,XOM)
- [Vietnamese stocks against the VN-Index](https://finagent-thanhizme.streamlit.app/compare?tickers=FPT,HPG,VNM,GAS)
- [One company in depth](https://finagent-thanhizme.streamlit.app/stock?ticker=AAPL)

![Compare page: cumulative return of four stocks against the S&P 500](docs/images/compare.png)

| Overview | Stock |
| --- | --- |
| ![Market overview with movers and a heatmap by sector](docs/images/overview.png) | ![Candlestick chart with moving averages](docs/images/stock.png) |
| **DCF model** | **AI analysis** |
| ![DCF model with sensitivity table](docs/images/dcf.png) | ![AI analysis of Apple](docs/images/ai.png) |

## What it does

| Page | What it shows |
| --- | --- |
| **Overview** | The market at a glance: index, movers and a heatmap by sector, then every loaded stock with returns, trend and risk, or with fundamentals. Filter by sector, watchlist and limits on ten metrics |
| **Stock** | Candles with overlays and indicators, drawdown, return distribution, quarterly results, valuation, headlines and an interactive DCF. Star it to add it to your watchlist |
| **Compare** | 2 to 8 stocks from one market: performance, 20 risk metrics, fundamentals, valuation, correlation and efficient frontier |
| **Macro & News** | US and Vietnamese indicators, sensitivity of a stock to macro moves, headline sentiment and topics |
| **AI Analysis** | A Gemini briefing for one stock or a pair, written from the figures on the other pages |
| **Data** | Load or refresh tickers with live pipeline progress |
| **Strategies** | Backtest results side by side. Only when you run the app yourself, not in the demo |

**As of** in the sidebar takes every page back to a past day and hides everything that was not public yet.

The address of the Stock and Compare pages follows your selection, so you can copy it to share a view.

**Strategy lab.** Write a trading strategy in one short file and backtest it against others on the same stocks,
days and costs. A strategy that uses future data is rejected. Three examples are included: a moving-average
cross, a multi-factor score and a Bayesian volatility model. Ranking, pairs and machine learning strategies are
planned. It runs on your own computer: `python -m finagent.quant run`. See the [guide](docs/strategies.md).

**Built with** Python, pandas, NumPy, SciPy, Streamlit, Plotly, yfinance and the Gemini API.

## Design decisions

- **Like is compared with like.** Growth is measured against the same quarter a year earlier, and
  trailing figures need four consecutive quarters. When a quarter is missing, the page shows N/A
  instead of a wrong number. Statements in another currency than the share price are not mixed with it.
- **No look-ahead.** On a past day, a statement counts as public 60 days after its quarter ends and an
  economic figure after its usual release delay. P/E, P/B and market value combine that day's price with the
  statements on file. The command line has the same option, which cuts the data before the signals and
  backtests run.
- **A fair benchmark.** Stock prices include dividends, so US stocks are measured against the S&P 500
  total return index. The VN-Index has no such version here, and the pages say so.
- **A DCF you can question.** Every page uses one estimate: free cash flow growing 5% a year for five
  years and 2.5% after that, discounted at a CAPM rate. The Stock page lets you change the inputs, see
  the growth the market price already assumes, and check how much the answer depends on each input.
- **Grounded AI.** The model receives the computed figures and is told to cite them, so its numbers can
  be checked against the other pages. It can still be wrong, and the page says so.
- **Fast loading.** Prices are downloaded in one batch and independent sources run side by side. Loading
  four US stocks went from about 95 to 20 seconds.
- **A safe public demo.** It opens on sample files and fetches other companies when a visitor picks them,
  for the same dates as the sample. Each stock is fetched once and shared. No API key is involved.

## Quick start

Python 3.12 or newer; the pinned versions are tested on Python 3.14.

```bash
git clone https://github.com/Thanhizme/FinAgent.git
cd FinAgent
python -m venv .venv
.venv\Scripts\activate             # Windows
source .venv/bin/activate          # macOS / Linux
```

**Look around with the sample data:**

```bash
pip install -r demo/requirements.txt
streamlit run web_app.py
```

**Load your own stocks** on the **Data** page, or from the command line:

```bash
pip install -r requirements.txt
streamlit run web_app.py
python main.py --tickers AAPL MSFT
python main.py --tickers AAPL MSFT --as-of 2026-07-01   # only what was public that day
```

Load the tickers you want to compare in a single run, so that they cover the same dates.

Prices, statements and macro data need no key. For the rest, copy [`.env.example`](.env.example) to `.env`
and fill in:

| Variable | Needed for |
| --- | --- |
| `GEMINI_API_KEY` | The AI Analysis page ([free key](https://aistudio.google.com/app/apikey)) |
| `NEWS_API_KEY` | Headlines and sentiment ([free key](https://newsapi.org/register)) |
| `FRED_API_KEY` | Optional: without it the same series come from FRED's public CSV files |

**Official VN-Index.** The pipeline reads it through `vnstock` when that package is installed. `vnstock` is
currently not available on PyPI, so it is not in `requirements.txt`. Without it, Vietnamese stocks are
compared with an equally weighted basket of ten large caps, and the dashboard says so.

## How it works

```
Collect ------------> Process ------------> Export charts ------> Signals, backtest,
collector.py          processor.py          visualizer.py         portfolio, risk (optional)
                          |
                          +--> Dashboard (web_app.py) --> AI analysis (ai_agent.py)
```

```
main.py              Pipeline entry point
web_app.py           Dashboard entry point
finagent/
  pipeline/          Collect, process and chart the data
  analysis/          Metrics shared by the pages, and the AI analysis
  quant/             Strategy lab, signals, backtest, portfolio and risk overlay
  dashboard/         Streamlit pages, charts and theme
  paths.py           Every data folder in one place
demo/                Public demo: entry point and on-demand loader
data/sample/         Data shown before the first load
scripts/             Build the sample data, remove generated files
docs/                Reference, design notes per stage and screenshots
```

Command line options, modules, file formats and data sources are in the [reference](docs/reference.md).

To host your own copy for free on [Streamlit Community Cloud](https://share.streamlit.io), create an app from
this repository with `demo/app.py` as the main file. It needs no secrets.

## About

Designed and built by Phạm Quang Tiến Thành: the data pipeline, the quant extension, the dashboard and the
AI analysis. It started as a group project for the course IT Application in Banking and Finance (2026), where
my teammates gave feedback and taught me the finance behind it.

## License

Released under the [MIT License](LICENSE). Market data belongs to its providers and is included for
demonstration only. For education only: nothing here is financial advice.
