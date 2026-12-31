"""Descriptive analytics shared by the dashboard.

Everything here is a pure function of price or statement history. The module
measures what happened; it does not generate signals or simulate strategies.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import brentq, minimize

TRADING_DAYS = 252
QUARTERS_PER_YEAR = 4
# Smaller opening gaps happen most weeks and say little.
GAP_THRESHOLD = 0.01

PERIOD_OFFSETS = {
    "1W": pd.DateOffset(weeks=1),
    "1M": pd.DateOffset(months=1),
    "3M": pd.DateOffset(months=3),
    "6M": pd.DateOffset(months=6),
    "1Y": pd.DateOffset(years=1),
}


# --- Price alignment and windows -------------------------------------------------

def close_series(frame: pd.DataFrame) -> pd.Series:
    """Return a clean close series indexed by date."""
    dates = pd.to_datetime(frame["date"], errors="coerce")
    closes = pd.Series(pd.to_numeric(frame["close"], errors="coerce").to_numpy(), index=dates)
    closes = closes[closes.index.notna()].dropna().sort_index()
    return closes[~closes.index.duplicated(keep="last")]


def align_closes(frames: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Join closes on the dates every ticker traded, so returns are comparable."""
    if not frames:
        return pd.DataFrame()
    return pd.concat({t: close_series(f) for t, f in frames.items()}, axis=1, join="inner")


def align_benchmark(benchmark: pd.Series, dates: pd.DatetimeIndex) -> pd.Series:
    """Benchmark closes on ``dates``, carrying the last one over short gaps only.

    An older benchmark file must not turn into a flat line after its last session.
    """
    source = pd.Series(benchmark.index, index=benchmark.index)
    calendar = benchmark.index.union(dates)
    aligned = benchmark.reindex(calendar).ffill().reindex(dates)
    age = dates.to_series() - source.reindex(calendar).ffill().reindex(dates)
    return aligned.where(age <= pd.Timedelta(days=5))


def slice_period(prices: pd.DataFrame | pd.Series, period: str):
    """Trim to a trailing window, keeping the base close the return is measured from."""
    if period == "All" or prices.empty:
        return prices
    end = prices.index[-1]
    if period == "YTD":
        cutoff = pd.Timestamp(year=end.year, month=1, day=1) - pd.Timedelta(days=1)
    else:
        cutoff = end - PERIOD_OFFSETS[period]
    base = prices.index.searchsorted(cutoff, side="right") - 1
    return prices.iloc[max(base, 0):]


def trailing_returns(closes: pd.Series) -> dict[str, float]:
    """Return over each standard window; NaN when history is shorter than the window."""
    periods = ["1W", "1M", "3M", "6M", "YTD", "1Y"]
    if closes.empty:
        return dict.fromkeys(periods, np.nan)
    result: dict[str, float] = {}
    for period in periods:
        window = slice_period(closes, period)
        end = closes.index[-1]
        if period == "YTD":
            required = pd.Timestamp(year=end.year, month=1, day=1)
        else:
            required = end - PERIOD_OFFSETS[period]
        covered = len(window) > 1 and closes.index[0] <= required
        result[period] = float(window.iloc[-1] / window.iloc[0] - 1) if covered else np.nan
    return result


def year_range(frame: pd.DataFrame) -> tuple[float, float]:
    """Lowest low and highest high of the last twelve months."""
    dates = pd.to_datetime(frame["date"])
    year = frame[dates > dates.max() - pd.DateOffset(years=1)]
    return float(year["low"].min()), float(year["high"].max())


def monthly_returns(closes: pd.Series) -> pd.Series:
    """Calendar-month returns. The first month starts at the first available close."""
    month_end = closes.resample("ME").last().dropna()
    base = month_end.shift(1)
    if not base.empty:
        base.iloc[0] = closes.iloc[0]
    return month_end / base - 1


def drawdown(closes: pd.DataFrame | pd.Series):
    return closes / closes.cummax() - 1


# --- Risk and performance --------------------------------------------------------

def performance_metrics(closes: pd.Series, risk_free_rate: float = 0.0) -> dict[str, float]:
    """Summarise one price series. Rates are annual decimals."""
    returns = closes.pct_change().dropna()
    keys = [
        "total_return", "cagr", "volatility", "sharpe", "sortino", "calmar",
        "max_drawdown", "current_drawdown", "var_95", "cvar_95", "win_rate",
        "best_day", "worst_day", "skew", "kurtosis",
    ]
    if len(returns) < 2:
        known = {"total_return": returns.iloc[0]} if len(returns) else {}
        return {**dict.fromkeys(keys, np.nan), **known}

    mean = returns.mean() * TRADING_DAYS
    volatility = returns.std() * np.sqrt(TRADING_DAYS)
    excess = returns - risk_free_rate / TRADING_DAYS
    downside = np.sqrt((excess.clip(upper=0) ** 2).mean()) * np.sqrt(TRADING_DAYS)
    dd = drawdown(closes)
    max_dd = dd.min()
    total = closes.iloc[-1] / closes.iloc[0] - 1
    years = (closes.index[-1] - closes.index[0]).days / 365.25
    # Annualising a few months of returns produces headline numbers nobody earned.
    cagr = (1 + total) ** (1 / years) - 1 if years >= 0.99 else np.nan
    var_95 = returns.quantile(0.05)

    return {
        "total_return": total,
        "cagr": cagr,
        "volatility": volatility,
        "sharpe": (mean - risk_free_rate) / volatility if volatility > 0 else np.nan,
        "sortino": (mean - risk_free_rate) / downside if downside > 0 else np.nan,
        "calmar": cagr / abs(max_dd) if max_dd < 0 else np.nan,
        "max_drawdown": max_dd,
        "current_drawdown": dd.iloc[-1],
        "var_95": var_95,
        "cvar_95": returns[returns <= var_95].mean(),
        "win_rate": (returns > 0).mean(),
        "best_day": returns.max(),
        "worst_day": returns.min(),
        "skew": returns.skew(),
        "kurtosis": returns.kurt(),
    }


def relative_metrics(
    closes: pd.Series, benchmark: pd.Series, risk_free_rate: float = 0.0
) -> dict[str, float]:
    """Compare one price series with its benchmark over their shared dates."""
    keys = ["beta", "alpha", "correlation", "tracking_error", "information_ratio",
            "up_capture", "down_capture"]
    joined = pd.concat([closes, benchmark], axis=1, join="inner").pct_change().dropna()
    if len(joined) < 20 or joined.iloc[:, 1].var() == 0:
        return dict.fromkeys(keys, np.nan)

    asset, market = joined.iloc[:, 0], joined.iloc[:, 1]
    beta = asset.cov(market) / market.var()
    asset_mean, market_mean = asset.mean() * TRADING_DAYS, market.mean() * TRADING_DAYS
    active = asset - market
    tracking_error = active.std() * np.sqrt(TRADING_DAYS)
    up, down = market > 0, market < 0
    return {
        "beta": beta,
        "alpha": asset_mean - (risk_free_rate + beta * (market_mean - risk_free_rate)),
        "correlation": asset.corr(market),
        "tracking_error": tracking_error,
        "information_ratio": (
            active.mean() * TRADING_DAYS / tracking_error if tracking_error > 0 else np.nan
        ),
        "up_capture": asset[up].mean() / market[up].mean() if up.any() else np.nan,
        "down_capture": asset[down].mean() / market[down].mean() if down.any() else np.nan,
    }


def rolling_metric(
    closes: pd.DataFrame,
    metric: str,
    window: int,
    benchmark: pd.Series | None = None,
    risk_free_rate: float = 0.0,
) -> pd.DataFrame:
    """Rolling volatility, Sharpe, beta or benchmark correlation per column."""
    returns = closes.pct_change()
    std = returns.rolling(window).std()
    if metric == "volatility":
        return (std * np.sqrt(TRADING_DAYS)).dropna(how="all")
    if metric == "sharpe":
        excess = returns.rolling(window).mean() * TRADING_DAYS - risk_free_rate
        return (excess / (std.where(std > 0) * np.sqrt(TRADING_DAYS))).dropna(how="all")
    if benchmark is None:
        return pd.DataFrame()
    market = benchmark.reindex(closes.index).pct_change()
    if metric == "beta":
        variance = market.rolling(window).var()
        return returns.apply(lambda c: c.rolling(window).cov(market) / variance).dropna(how="all")
    if metric == "correlation":
        return returns.apply(lambda c: c.rolling(window).corr(market)).dropna(how="all")
    raise ValueError(f"Unknown rolling metric: {metric}")


def efficient_frontier(
    closes: pd.DataFrame, risk_free_rate: float = 0.0, points: int = 40
) -> dict[str, pd.DataFrame]:
    """Long-only mean-variance frontier from historical returns.

    Returns ``curve`` (the efficient set), ``assets`` (each single holding) and
    ``portfolios`` (minimum volatility and maximum Sharpe), all annualised.
    """
    returns = closes.pct_change().dropna()
    names = list(closes.columns)
    n = len(names)
    if n < 2 or len(returns) < 30:
        raise ValueError("Efficient frontier needs two assets and 30 shared returns")
    mean = returns.mean().to_numpy() * TRADING_DAYS
    cov = returns.cov().to_numpy() * TRADING_DAYS

    def volatility(w: np.ndarray) -> float:
        return float(np.sqrt(max(w @ cov @ w, 0.0)))

    def solve(objective, extra=()) -> np.ndarray | None:
        outcome = minimize(
            objective, np.full(n, 1 / n), method="SLSQP", bounds=[(0, 1)] * n,
            constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1}, *extra],
            options={"maxiter": 300, "ftol": 1e-10},
        )
        return np.clip(outcome.x, 0, 1) if outcome.success else None

    def row(weights: np.ndarray) -> dict[str, float]:
        vol, ret = volatility(weights), float(weights @ mean)
        return {
            "volatility": vol,
            "return": ret,
            "sharpe": (ret - risk_free_rate) / vol if vol > 0 else np.nan,
            **dict(zip(names, weights)),
        }

    min_vol = solve(volatility)
    if min_vol is None:
        raise ValueError("Efficient frontier optimisation did not converge")
    curve = [row(min_vol)]
    for target in np.linspace(float(min_vol @ mean), mean.max(), points)[1:]:
        weights = solve(volatility, [{"type": "eq", "fun": lambda w, t=target: w @ mean - t}])
        if weights is not None:
            curve.append(row(weights))
    curve_df = pd.DataFrame(curve)
    best = curve_df.loc[curve_df["sharpe"].idxmax()]
    # The efficient set always contains the tangency portfolio when it exists.
    return {
        "curve": curve_df,
        "assets": pd.DataFrame([row(np.eye(n)[i]) for i in range(n)], index=names),
        "portfolios": pd.DataFrame(
            [curve_df.iloc[0], best], index=["Minimum volatility", "Maximum Sharpe"]
        ),
    }


# --- Technical view --------------------------------------------------------------

def resample_ohlcv(frame: pd.DataFrame, timeframe: str) -> pd.DataFrame:
    """Aggregate daily bars into weekly or monthly bars."""
    bars = frame.copy()
    bars["date"] = pd.to_datetime(bars["date"], errors="coerce")
    bars = bars.dropna(subset=["date", "close"]).sort_values("date")
    if timeframe == "Daily":
        return bars.reset_index(drop=True)
    rule = {"Weekly": "W-FRI", "Monthly": "MS"}[timeframe]
    grouped = (
        bars.set_index("date")
        .resample(rule)
        .agg({"open": "first", "high": "max", "low": "min", "close": "last",
              "volume": lambda v: v.sum(min_count=1)})
        .dropna(subset=["close"])
        .reset_index()
    )
    # A running week is labelled with its latest session, not a Friday still to come.
    grouped["date"] = grouped["date"].clip(upper=bars["date"].iloc[-1])
    return grouped


def add_indicators(bars: pd.DataFrame) -> pd.DataFrame:
    """Add chart overlays computed on the bars' own timeframe."""
    out = bars.copy()
    close = out["close"]
    if {"open", "high", "low"}.issubset(out.columns):
        out["gap_up"] = out["open"] > out["high"].shift(1) * (1 + GAP_THRESHOLD)
        out["gap_down"] = out["open"] < out["low"].shift(1) * (1 - GAP_THRESHOLD)
    for window in (20, 50, 200):
        out[f"ma{window}"] = close.rolling(window).mean()
    std = close.rolling(20).std()
    out["bb_upper"], out["bb_lower"] = out["ma20"] + 2 * std, out["ma20"] - 2 * std

    change = close.diff()
    gain = change.clip(lower=0).ewm(alpha=1 / 14, min_periods=14, adjust=False).mean()
    loss = (-change.clip(upper=0)).ewm(alpha=1 / 14, min_periods=14, adjust=False).mean()
    out["rsi_14"] = 100 * gain / (gain + loss)

    fast = close.ewm(span=12, min_periods=12, adjust=False).mean()
    slow = close.ewm(span=26, min_periods=26, adjust=False).mean()
    out["macd_line"] = fast - slow
    out["macd_signal"] = out["macd_line"].ewm(span=9, min_periods=9, adjust=False).mean()
    out["macd_hist"] = out["macd_line"] - out["macd_signal"]
    return out


def unusual_moves(returns: pd.Series, threshold: float = 3.0) -> pd.Series:
    """Days whose return lies far outside the middle half of ``returns``."""
    low, high = returns.quantile(0.25), returns.quantile(0.75)
    room = threshold * (high - low)
    return (returns < low - room) | (returns > high + room)


# --- Fundamentals ----------------------------------------------------------------

def _numeric(frame: pd.DataFrame, column: str) -> pd.Series:
    if column not in frame.columns:
        return pd.Series(np.nan, index=frame.index, dtype=float)
    return pd.to_numeric(frame[column], errors="coerce")


def free_cash_flow(frame: pd.DataFrame) -> pd.Series:
    return _numeric(frame, "operating_cash_flow") - _numeric(frame, "capital_expenditure").abs()


def market_value(frame: pd.DataFrame, close: float) -> float:
    """Market value from the source at ``close``, or price times shares when the source missed a bonus issue.

    The source values a company at its price of the moment, which may be days away from ``close``. Files that do
    not hold that price use the share count instead, when it gives nearly the same value.

    After Vinhomes doubled its shares in August 2026, Yahoo halved the price but kept the old share count.
    The count in the statements is only trusted when their earnings per share also explain the P/E of
    the source, which rules out other share classes and splits that the statements do not include yet.
    """
    listed, quoted, pe = (float(_numeric(frame, c).iloc[-1]) for c in ("market_cap", "quote_price", "pe"))
    shares = float(_numeric(frame, "shares_outstanding").ffill().iloc[-1])
    if quoted > 0:
        listed *= close / quoted
    earnings = _numeric(frame, "eps").tail(QUARTERS_PER_YEAR).sum(min_count=QUARTERS_PER_YEAR)
    own = close * shares
    currencies = {frame[c].iloc[-1] for c in ("price_currency", "statement_currency") if c in frame}
    if len({c for c in currencies if pd.notna(c)}) > 1:
        return listed  # The earnings per share say nothing about a price in another currency.
    if own > 0 and pe > 0 and 1.1 < own / listed < 3 and abs(close / pe / earnings - 1) < 0.1:
        return own
    if not quoted > 0 and 0.9 < own / listed < 1.1:
        return own
    return listed


def fundamental_snapshot(frame: pd.DataFrame | None) -> dict[str, float]:
    """Latest fundamentals: balance sheet at quarter end, flows over twelve months."""
    keys = [
        "revenue_growth", "gross_margin", "operating_margin", "net_margin", "roe", "roa",
        "current_ratio", "debt_to_equity", "interest_coverage", "cash_conversion_cycle",
        "market_cap", "pe", "pb", "ps", "fcf_yield", "dcf_price", "dcf_upside",
        "revenue_ttm", "net_income_ttm", "fcf_ttm", "fcfe_ttm", "shares",
    ]
    empty = dict.fromkeys(keys, np.nan)
    if frame is None or frame.empty:
        return empty
    data = frame.sort_values("date").reset_index(drop=True)

    def last(column: str) -> float:
        return float(_numeric(data, column).iloc[-1])

    dates = pd.to_datetime(data["date"], errors="coerce")
    recent = data.tail(QUARTERS_PER_YEAR)
    # Check every step: a repeated quarter could otherwise hide a missing one.
    steps = dates.tail(QUARTERS_PER_YEAR).diff().dropna().dt.days
    consecutive = len(recent) == QUARTERS_PER_YEAR and bool(steps.between(71, 111).all())

    def ttm(values: pd.Series) -> float:
        if not consecutive:
            return np.nan
        return float(values.tail(QUARTERS_PER_YEAR).sum(min_count=QUARTERS_PER_YEAR))

    def ratio(numerator: float, denominator: float) -> float:
        return numerator / denominator if denominator > 0 else np.nan

    revenue, net_income, fcf = (
        ttm(_numeric(data, "revenue")), ttm(_numeric(data, "net_income")), ttm(free_cash_flow(data))
    )

    def text(column: str) -> str | None:
        value = data[column].iloc[-1] if column in data else None
        return None if pd.isna(value) else str(value)

    def positive(column: str) -> float:
        # Losses or negative equity turn these ratios negative, which would rank as "best".
        value = last(column)
        return value if value >= 0 else np.nan

    price_currency, statement_currency = text("price_currency"), text("statement_currency")
    same_currency = None in (price_currency, statement_currency) or price_currency == statement_currency
    market_cap = last("market_cap")
    # Market value can only be divided by statement figures in the same currency.
    comparable_cap = market_cap if same_currency else np.nan
    # From the same quarters as the margins and P/S. The source may already count a quarter whose statement is
    # missing here, and it mixes share classes: Berkshire B shows a P/B of 0.001. Its figures only fill gaps.
    pe = positive("pe") if pd.isna(net_income * comparable_cap) else ratio(comparable_cap, net_income)
    pb = positive("pb") if pd.isna(last("equity") * comparable_cap) else ratio(comparable_cap, last("equity"))
    dcf_valid = text("dcf_is_valid") == "True" and consecutive and same_currency
    return {
        **{k: last(k) for k in (
            "revenue_growth", "roe", "roa", "current_ratio",
            "interest_coverage", "cash_conversion_cycle", "market_cap")},
        "pe": pe,
        "debt_to_equity": positive("debt_to_equity"),
        "pb": pb if same_currency else np.nan,
        "gross_margin": ratio(ttm(_numeric(data, "gross_profit")), revenue),
        "operating_margin": ratio(ttm(_numeric(data, "operating_profit")), revenue),
        "net_margin": ratio(net_income, revenue),
        "ps": ratio(comparable_cap, revenue),
        "fcf_yield": ratio(fcf, comparable_cap),
        "dcf_price": last("dcf_intrinsic_price") if dcf_valid else np.nan,
        "dcf_upside": last("dcf_upside") if dcf_valid else np.nan,
        "revenue_ttm": revenue,
        "net_income_ttm": net_income,
        "fcf_ttm": fcf,
        "fcfe_ttm": ttm(_numeric(data, "fcfe")),
        "shares": last("shares_outstanding"),
    }


def discounted_cash_flows(
    cash_flow: float, growth: float, terminal_growth: float, discount: float, years: int = 5
) -> pd.Series:
    """Present value of each forecast year and of everything after it.

    Cash flow grows at ``growth`` for ``years``, then at ``terminal_growth`` for ever.
    The sum of the result is the value of the equity.
    """
    if discount <= terminal_growth:
        raise ValueError("The discount rate must exceed terminal growth.")
    year = np.arange(1, years + 1)
    flows = cash_flow * (1 + growth) ** year
    values = pd.Series(flows / (1 + discount) ** year, index=[f"Year {y}" for y in year])
    terminal = flows[-1] * (1 + terminal_growth) / (discount - terminal_growth)
    values["Later years"] = terminal / (1 + discount) ** years
    return values


def implied_growth(
    equity_value: float, cash_flow: float, terminal_growth: float, discount: float, years: int = 5
) -> float:
    """Growth over the forecast years that makes the model equal ``equity_value``."""
    def gap(growth: float) -> float:
        return discounted_cash_flows(cash_flow, growth, terminal_growth, discount, years).sum() - equity_value

    low, high = -0.9, 3.0
    if not cash_flow > 0 or not gap(low) < 0 < gap(high):
        return np.nan
    return float(brentq(gap, low, high))


# (metric, value scoring 0, value scoring 100). Reversed bounds mean lower is better.
HEALTH_SCALE = {
    "Growth": ("revenue_growth", -0.10, 0.30),
    "Profitability": ("net_margin", 0.0, 0.30),
    "ROE": ("roe", 0.0, 0.30),
    "Liquidity": ("current_ratio", 0.5, 2.5),
    "Low leverage": ("debt_to_equity", 2.0, 0.0),
    "Interest cover": ("interest_coverage", 1.0, 15.0),
}


def health_scores(snapshot: dict[str, float]) -> dict[str, float]:
    """Map fundamentals to 0-100 on fixed scales so scores never depend on peers."""
    scores = {}
    for label, (metric, low, high) in HEALTH_SCALE.items():
        value = snapshot.get(metric, np.nan)
        scores[label] = (
            float(np.clip((value - low) / (high - low), 0, 1) * 100) if pd.notna(value) else np.nan
        )
    return scores


# --- Macro -----------------------------------------------------------------------

def macro_sensitivity(closes: pd.Series, macro: pd.DataFrame, factors: dict[str, str]) -> pd.DataFrame:
    """Correlate weekly returns with weekly changes of market-priced macro factors.

    ``factors`` maps a column to ``"pct"`` (prices) or ``"diff"`` (rates).
    """
    weekly_returns = closes.resample("W-FRI").last().pct_change()
    levels = macro.assign(date=pd.to_datetime(macro["date"], errors="coerce")).dropna(subset=["date"])
    levels = levels.set_index("date").sort_index()
    rows = []
    for column, kind in factors.items():
        if column not in levels:
            continue
        weekly = pd.to_numeric(levels[column], errors="coerce").resample("W-FRI").last()
        change = weekly.pct_change(fill_method=None) if kind == "pct" else weekly.diff()
        pair = pd.concat([weekly_returns, change], axis=1, join="inner").dropna()
        # Series published monthly or yearly barely move week to week: not comparable.
        if len(pair) >= 20 and (pair.iloc[:, 1] != 0).mean() > 0.5:
            rows.append({"factor": column, "correlation": pair.corr().iloc[0, 1], "weeks": len(pair)})
    return pd.DataFrame(rows, columns=["factor", "correlation", "weeks"])
