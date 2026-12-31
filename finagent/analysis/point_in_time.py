"""Data as it was known on a past day, to avoid look-ahead bias.

Cutting rows by date is not enough. Statements and economic series are dated by the
period they describe but published later, and the source reports today's market value
next to every past quarter. Figures revised after publication cannot be undone: the
source only keeps the latest version.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from finagent.analysis.analytics import QUARTERS_PER_YEAR

# Days from the end of a quarter until its statements count as public. Large US companies
# must file within 40 days, or 60 for the annual report; the longer limit is used for all.
STATEMENT_LAG = 60
# Days from the date of an observation, which is the first day of its period, to its release.
MACRO_LAG = {
    "fed_funds_rate": 32, "us_cpi": 45, "us_gdp_growth": 121,
    # Yearly figures of the World Bank and the IMF come out in the middle of the next year.
    **dict.fromkeys(("imf_global_growth", "us_fdi_inflow", "vn_gdp_growth", "vn_interest_rate", "vn_fdi_inflow",
                     "vn_cpi", "vn_unemployment"), 547),
}
# Multiples that the source gives for today only, and figures derived from them.
TODAY_ONLY = ("market_cap", "quote_price", "pe", "pb", "pe_1y_avg", "pe_5y_avg", "pb_1y_avg", "pb_5y_avg", "pe_industry",
              "pb_industry", "dcf_intrinsic_price", "dcf_upside", "dcf_is_valid", "dividend")
# A larger change in the share count means a split, which past prices already reflect.
SPLIT = 1.5


def rows_until(frame: pd.DataFrame, day, lag: int = 0) -> pd.DataFrame:
    """Rows dated at least ``lag`` days before the end of ``day``."""
    dates = pd.to_datetime(frame["date"], errors="coerce")
    return frame[dates <= pd.Timestamp(day) - pd.Timedelta(days=lag)].reset_index(drop=True)


def statements(frame: pd.DataFrame, day, close: float) -> pd.DataFrame:
    """Statements public on ``day``, with market value and multiples at that day's ``close``.

    Only the latest row carries a market value. It is N/A when the share count is unknown or
    a later split makes it incomparable with the adjusted price.
    """
    frame = frame.sort_values("date").reset_index(drop=True)
    known = rows_until(frame, day, STATEMENT_LAG)
    known[[c for c in TODAY_ONLY if c in known]] = np.nan
    if known.empty:
        return known

    def numbers(source: pd.DataFrame, column: str) -> pd.Series:
        return pd.to_numeric(source.get(column, pd.Series(np.nan, source.index)), errors="coerce")

    counts, current = numbers(known, "shares_outstanding").dropna(), numbers(frame, "shares_outstanding").dropna()
    if counts.empty or not 1 / SPLIT < current.iloc[-1] / counts.iloc[-1] < SPLIT:
        return known
    value, last = counts.iloc[-1] * close, known.index[-1]
    known.loc[last, "market_cap"] = value
    currencies = [known[c].iloc[-1] if c in known else None for c in ("price_currency", "statement_currency")]
    if not any(pd.isna(c) for c in currencies) and currencies[0] != currencies[1]:
        return known
    recent = known.tail(QUARTERS_PER_YEAR)
    gaps = pd.to_datetime(recent["date"]).diff().dropna().dt.days
    if len(recent) == QUARTERS_PER_YEAR and gaps.between(71, 111).all():
        earnings = numbers(recent, "net_income").sum(min_count=QUARTERS_PER_YEAR)
        known.loc[last, "pe"] = value / earnings if earnings > 0 else np.nan
    equity = numbers(known, "equity").iloc[-1]
    known.loc[last, "pb"] = value / equity if equity > 0 else np.nan
    return known


def macro(frame: pd.DataFrame, day) -> pd.DataFrame:
    """Economic series up to ``day``, each value shown from its release instead of its period."""
    frame = frame.sort_values("date").reset_index(drop=True)
    dates = pd.to_datetime(frame["date"], errors="coerce")
    known = frame.copy()
    for column, lag in MACRO_LAG.items():
        if column in frame:
            released = pd.Series(frame[column].to_numpy(), dates + pd.Timedelta(days=lag))
            released = released[~released.index.duplicated(keep="last")]
            known[column] = released.reindex(dates, method="ffill").to_numpy()
    return rows_until(known, day)
