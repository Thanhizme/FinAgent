"""Discounted cash flow model with adjustable assumptions."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from finagent.dashboard import components as ui
from finagent.dashboard import data, formatting as f, universe
from finagent.dashboard.charts import fundamentals as fundamental_charts
from finagent.analysis import analytics

BASES = {"Free cash flow": "fcf_ttm", "FCFE (adds new borrowing)": "fcfe_ttm"}
GROWTH_STEPS, DISCOUNT_STEPS = (-4, -2, 0, 2, 4), (-2, -1, 0, 1, 2)


def render(ticker: str, symbol: str, closes: pd.Series) -> None:
    price = closes.iloc[-1]
    s = data.snapshot(ticker)
    shares = data.dcf_shares(s, price)
    bases = {label: s[key] for label, key in BASES.items() if s[key] > 0}
    problem = _problem(ticker, symbol, s, shares)
    if problem:
        st.info(problem)
        return

    keys = {name: data.dated(f"dcf_{name}_{ticker}") for name in ("base", "growth", "discount", "terminal", "years")}
    beta = data.dcf_beta(ticker)

    def reset() -> None:
        for key in keys.values():
            st.session_state.pop(key, None)
            st.session_state.pop(f"_saved_{key}", None)

    a, b, c = st.columns([2.6, 1.3, 1], vertical_alignment="bottom")
    base = a.segmented_control("Starting cash flow", list(bases), required=True,
                               **ui.kept(keys["base"], next(iter(bases)), list(bases)),
                               help="Last twelve months. FCFE also counts money borrowed in the year as cash "
                                    "for shareholders, so one large loan can inflate the value.")
    years = b.segmented_control("Forecast years", [5, 10], required=True, **ui.kept(keys["years"], data.DCF_YEARS))
    c.button("Reset", on_click=reset, width="stretch", key="dcf_reset")
    a, b, c = st.columns(3)
    growth = a.slider("Growth in the forecast years (%)", -10.0, 40.0, step=0.5, format="%.1f",
                      **ui.kept(keys["growth"], data.DCF_GROWTH * 100))
    discount = b.slider("Discount rate (%)", 6.0, 20.0, step=0.25,
                        **ui.kept(keys["discount"], data.dcf_discount(beta)),
                        help=f"Return shareholders require. Starts at {data.RISK_FREE}% + {beta:.2f} x "
                             f"{data.EQUITY_PREMIUM}%, where {beta:.2f} is the beta over all loaded history, "
                             "moved a third of the way to 1.")
    terminal = c.slider("Growth after that (%)", 0.0, 4.0, step=0.25,
                        **ui.kept(keys["terminal"], data.DCF_TERMINAL * 100),
                        help="Growth for ever. Above the economy's own growth it stops being realistic.")

    cash_flow = bases[base]
    rates = growth / 100, terminal / 100, discount / 100
    values = analytics.discounted_cash_flows(cash_flow, *rates, years) / shares
    value = values.sum()
    implied = analytics.implied_growth(price * shares, cash_flow, *rates[1:], years)
    ui.metric_row([
        ("Value per share", f.price(value, symbol), f"{base}: {f.compact(cash_flow, symbol)} over twelve months."),
        ("Upside to price", f.signed_percent(value / price - 1), f"Last close {f.price(price, symbol)}."),
        ("Growth priced in", f.signed_percent(implied),
         f"Yearly growth over {years} years that would justify today's price, with your other inputs."),
        ("Value from later years", f.percent(values.iloc[-1] / value, 0),
         f"Share of the value earned after year {years}, which rests on the last two sliders."),
    ])

    left, right = st.columns([1.15, 1])
    gaps = pd.DataFrame({
        f"{growth + g:.1f}%": {
            f"{discount + d:.2f}%": _gap(cash_flow, growth + g, terminal, discount + d, years, price * shares)
            for d in DISCOUNT_STEPS
        } for g in GROWTH_STEPS
    })
    with left:
        ui.chart_card("Value against price", fundamental_charts.dcf_sensitivity(gaps), key="dcf_sensitivity",
                      wide=True, table=gaps.map(f.signed_percent),
                      caption="Your inputs are outlined. Nearby inputs show how firm the answer is.")
    with right:
        ui.chart_card("Value per share by period", fundamental_charts.value_by_year(values, symbol), key="dcf_periods",
                      caption="Discounted to today.")
    st.caption("A model, not a price target. Other pages show its result with the starting assumptions, which "
               "Reset brings back.")


def _gap(cash_flow: float, growth: float, terminal: float, discount: float, years: int, market_value: float) -> float:
    if discount - terminal < 1:
        return float("nan")  # Too close: the value explodes and says nothing.
    flows = analytics.discounted_cash_flows(cash_flow, growth / 100, terminal / 100, discount / 100, years)
    return flows.sum() / market_value - 1


def _problem(ticker: str, symbol: str, s: dict[str, float], shares: float) -> str | None:
    """Why the model does not apply to this stock, if it does not."""
    if data.fundamentals(ticker) is None:
        return (f"No statements of {ticker} on file were public by {data.as_of():%d %b %Y}." if data.as_of() else
                f"No financial statements were found for {ticker}.")
    if universe.is_financial(ticker, data.industry_of(ticker)):
        return (f"{ticker} is a financial firm. Lending and deposits run through its cash flow, so a cash flow "
                "model does not fit. P/B and ROE say more.")
    reported = data.statement_symbol(ticker, symbol)
    if reported != symbol:
        return (f"{ticker} reports in {reported} but trades in {symbol}, so its cash flow cannot be set "
                "against the price.")
    if pd.isna(s["fcf_ttm"]) and pd.isna(s["fcfe_ttm"]):
        return ("The model needs cash flow for four consecutive quarters, and "
                + (f"not all of them were on file and public by {data.as_of():%d %b %Y}." if data.as_of() else
                   "the source is missing at least one."))
    if not s["fcf_ttm"] > 0:
        return (f"{ticker} had negative free cash flow over the last twelve months "
                f"({f.compact(s['fcf_ttm'], symbol)}), so growing it forward has no meaning.")
    if not shares > 0:
        return "The source has no share count or market cap for this stock."
    return None
