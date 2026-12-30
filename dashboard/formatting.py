"""Number formatting shared by cards, tables and chart labels."""

from __future__ import annotations

import pandas as pd

MISSING = "N/A"


def percent(value, digits: int = 1) -> str:
    return MISSING if pd.isna(value) else f"{value:.{digits}%}"


def signed_percent(value, digits: int = 1) -> str:
    if pd.isna(value):
        return MISSING
    rounded = round(value, digits + 2)
    return f"{rounded:+.{digits}%}" if rounded else f"{0:.{digits}%}"


def number(value, digits: int = 2) -> str:
    return MISSING if pd.isna(value) else f"{value:,.{digits}f}"


def multiple(value) -> str:
    return MISSING if pd.isna(value) else f"{value:,.1f}x"


def days(value) -> str:
    return MISSING if pd.isna(value) else f"{value:,.0f} days"


def price(value, symbol: str = "$") -> str:
    if pd.isna(value):
        return MISSING
    return f"{value:,.0f} {symbol}" if symbol == "₫" else f"{symbol}{value:,.2f}"


def compact(value, symbol: str = "") -> str:
    """Shorten large amounts: 1.23T, 45.6B, 7.8M."""
    if pd.isna(value):
        return MISSING
    sign = "-" if value < 0 else ""
    size = abs(value)
    for limit, suffix in ((1e12, "T"), (1e9, "B"), (1e6, "M"), (1e3, "K")):
        if size >= limit:
            body = f"{size / limit:.2f}{suffix}"
            break
    else:
        body = f"{size:,.0f}"
    return f"{sign}{body} {symbol}" if symbol == "₫" else f"{sign}{symbol}{body}"
