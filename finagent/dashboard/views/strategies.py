"""Backtests from the strategy lab, side by side. Only shown on the user's own computer."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from finagent.analysis import analytics
from finagent.dashboard import components as ui
from finagent.dashboard import data, formatting as f, theme
from finagent.dashboard.charts import risk as risk_charts
from finagent.quant import lab

ROWS = [
    ("Return a year", "cagr", f.signed_percent, 1),
    ("Volatility", "volatility", f.percent, -1),
    ("Sharpe", "sharpe", f.number, 1),
    ("Sortino", "sortino", f.number, 1),
    ("Deepest drawdown", "max_drawdown", f.percent, 1),
    ("Capital traded a year", "turnover", f.multiple, 0),
    ("Costs a year", "cost", f.percent, -1),
    ("Average capital in the market", "gross", f.percent, 0),
    ("Average net exposure", "net", f.percent, 0),
]


def render() -> None:
    ui.page_header("Strategies", "Backtests on the same stocks, days and costs")
    folders = sorted(p.parent.parent.name for p in lab.FOLDER.glob(f"*/{lab.EQUAL_WEIGHT}/summary.json"))
    if not folders:
        st.info("No backtests yet. Run them in a terminal, then reload this page.")
        st.code("python -m finagent.quant run", language="bash")
        return
    left, middle, right = st.columns([1.2, 3.4, 1.2])
    folder = left.selectbox("Stocks", folders, **ui.kept("lab_folder", folders[0], folders))
    daily, details, other = lab.results(lab.FOLDER / folder)
    if data.as_of():
        daily = {n: d.loc[:pd.Timestamp(data.as_of())] for n, d in daily.items()}
    names = [n for n in daily if details[n]["method"] != "baseline"]
    references = [n for n in daily if n not in names]
    if other:
        st.warning(f"Left out because they were tested with other stocks, dates or costs: {', '.join(other)}. "
                   "Run all of them together to compare.")
    if not names:
        st.info("No strategy finished in the latest run.")
        return
    key = f"lab_names_{folder}"
    ui.remember(key, names[:theme.MAX_SERIES])
    st.session_state[key] = [n for n in st.session_state[key] if n in names]
    chosen = middle.multiselect("Strategies", names, key=key, on_change=ui.save, args=(key,),
                                max_selections=theme.MAX_SERIES, format_func=lambda n: _label(n, details))
    reference = right.selectbox("Compare with", references, format_func=_reference_name,
                                **ui.kept(f"lab_reference_{folder}", lab.EQUAL_WEIGHT, references))
    if not chosen:
        st.info("Choose at least one strategy.")
        return

    daily = lab.shared_days({n: daily[n] for n in [*chosen, reference]})
    days = daily[reference].index
    if len(days) < 30:
        st.warning("The strategies share too few days up to this date to compare them.")
        return
    settings = details[reference]["settings"]
    st.caption(
        f"{days[1]:%d %b %Y} to {days[-1]:%d %b %Y}, {len(settings['tickers'])} {settings['market']} stocks, "
        f"{settings['cost_bps']:g} basis points per trade, "
        + ("filled one session after the signal" if settings["delay"] else "filled at the close of the signal")
        + ". Cash earns nothing. The stocks are large companies of today, which flatters every past result, "
          "so look at the difference to the reference rather than the level.")
    if settings["market"] == "VN" and any((daily[n]["net"] < daily[n]["gross"] - 1e-9).any() for n in chosen):
        st.warning("Some of these strategies sell short, which is not possible for Vietnamese stocks in practice.")

    # The colour belongs to the strategy, whichever others are chosen.
    colors = {n: theme.SERIES[names.index(n) % theme.MAX_SERIES] for n in chosen}
    equity = pd.DataFrame({_reference_name(n): d["equity"] for n, d in daily.items()})
    equity = equity / equity.iloc[0]
    figures = {_reference_name(n): lab.summarise(d) for n, d in daily.items()}
    ui.comparison_table([(label, {n: v[k] for n, v in figures.items()}, fmt, best) for label, k, fmt, best in ROWS],
                        list(figures), key="lab_table")

    performance, risk, overlap, positions = st.tabs(["Performance", "Risk", "Overlap", "Positions"])
    with performance:
        ui.chart_card("Cumulative return after costs", risk_charts.multi_line(equity - 1, colors, baseline=0),
                      key="lab_growth", wide=True)
        years = equity.apply(_by_year).T
        ui.chart_card("Return by calendar year", risk_charts.returns_heatmap(years), key="lab_years", wide=True,
                      caption="The first and last year may be incomplete. A strategy that only did well in one year "
                              "may have been lucky.")
    with risk:
        ui.chart_card("Drawdown", risk_charts.multi_line(analytics.drawdown(equity), colors, end_labels=False),
                      key="lab_drawdown", wide=True)
        points = pd.DataFrame({n: {"volatility": v["volatility"], "sharpe": v["sharpe"],
                                   "return": v["sharpe"] * v["volatility"]} for n, v in figures.items()}).T
        ui.chart_card("Risk against return", risk_charts.risk_return(points, colors, 0.0), key="lab_risk")
    with overlap:
        correlation = equity.pct_change().iloc[1:].corr()
        ui.chart_card("Correlation of daily returns", risk_charts.correlation_heatmap(correlation),
                      key="lab_correlation", wide=True,
                      caption="Strategies with a low correlation add more to each other when they are combined.")
    with positions:
        _positions(folder, chosen, daily, details, colors)


def _label(name: str, details: dict[str, dict]) -> str:
    return f"{lab.method_label(details[name]['method'])} · {name}"


def _reference_name(name: str) -> str:
    return "Equal weight" if name == lab.EQUAL_WEIGHT else name


def _by_year(equity: pd.Series) -> pd.Series:
    # The first row is the starting capital, on the day before the first result.
    ends = equity.iloc[1:].groupby(equity.index[1:].year).last()
    starts = ends.shift(1)
    starts.iloc[0] = equity.iloc[0]
    out = ends / starts - 1
    out.index = out.index.astype(str)
    return out


def _positions(folder: str, chosen: list[str], daily: dict, details: dict, colors: dict[str, str]) -> None:
    gross = pd.DataFrame({n: daily[n]["gross"].iloc[1:] for n in chosen})
    ui.chart_card("Capital in the market", risk_charts.multi_line(gross, colors, end_labels=False),
                  key="lab_gross", wide=True, caption="Long and short positions added up. The rest is cash.")
    name = st.selectbox("Latest positions of", chosen, format_func=lambda n: _label(n, details),
                        **ui.kept("lab_positions", chosen[0], chosen))
    st.caption(details[name]["description"])
    weights = pd.read_csv(lab.FOLDER / folder / name / "weights.csv", index_col="date", parse_dates=True)
    last = weights.loc[:daily[name].index[-1]].iloc[-1]
    held = last[last.abs() > 1e-4].sort_values(ascending=False)
    if held.empty:
        st.info("All in cash.")
        return
    table = pd.DataFrame({"Ticker": held.index, "Wanted share of capital": [f.signed_percent(v) for v in held]})
    st.dataframe(table, hide_index=True, width="stretch")
