"""Single-stock price charts."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from finagent.dashboard import theme

OVERLAYS = {
    "MA 20": ("ma20", theme.SERIES[3]),
    "MA 50": ("ma50", theme.SERIES[0]),
    "MA 200": ("ma200", theme.SERIES[4]),
}
EVENTS = {
    "volume_spike": ("Volume spike", "diamond"),
    "sudden_price_movement": ("Sudden move", "star"),
    "gap_up": ("Gap up over 1%", "triangle-up"),
    "gap_down": ("Gap down over 1%", "triangle-down"),
}
PANELS = ["Volume", "RSI", "MACD"]


def _closed_days(dates: pd.Series) -> list[dict]:
    """Hide weekends and holidays so daily candles stay contiguous."""
    weekdays = pd.bdate_range(dates.iloc[0], dates.iloc[-1])
    holidays = weekdays.difference(pd.DatetimeIndex(dates))
    return [dict(bounds=["sat", "mon"]), dict(values=[d.strftime("%Y-%m-%d") for d in holidays])]


def price_chart(
    bars: pd.DataFrame,
    overlays: list[str],
    panels: list[str],
    events: list[str],
    daily: bool,
    year_range: tuple[float, float] | None = None,
) -> go.Figure:
    """Candles with optional overlays and up to three indicator panels."""
    panels = [p for p in PANELS if p in panels]
    heights = [1.0, *[0.24] * len(panels)]
    fig = make_subplots(
        rows=len(heights), cols=1, shared_xaxes=True, vertical_spacing=0.025, row_heights=heights
    )
    x = bars["date"]

    if "Bollinger Bands" in overlays:
        band = dict(mode="lines", line=dict(width=1, color="rgba(156,160,168,0.55)"),
                    legendgroup="bb")
        fig.add_scatter(x=x, y=bars["bb_upper"], name="Bollinger Bands",
                        hovertemplate="Upper band %{y:,.2f}<extra></extra>", **band)
        fig.add_scatter(x=x, y=bars["bb_lower"], showlegend=False, fill="tonexty",
                        fillcolor="rgba(156,160,168,0.08)",
                        hovertemplate="Lower band %{y:,.2f}<extra></extra>", **band)

    # Event names travel with the candle: in a unified tooltip, a sparse marker
    # trace would also answer for the days next to its own.
    notes = pd.Series("", index=bars.index)
    for column in events:
        if column in bars:
            notes += bars[column].astype(str).eq("True").map({True: f"{EVENTS[column][0]}<br>", False: ""})
    fig.add_candlestick(
        hovertext=notes, x=x, open=bars["open"], high=bars["high"], low=bars["low"], close=bars["close"],
        name="Price", showlegend=False,
        increasing=dict(line=dict(color=theme.UP, width=1), fillcolor=theme.UP),
        decreasing=dict(line=dict(color=theme.DOWN, width=1), fillcolor=theme.DOWN),
    )
    for label in overlays:
        if label in OVERLAYS:
            column, color = OVERLAYS[label]
            fig.add_scatter(x=x, y=bars[column], mode="lines", name=label,
                            line=dict(color=color, width=1.6),
                            hovertemplate=f"{label} %{{y:,.2f}}<extra></extra>")
    for column in events:
        if column not in bars:
            continue
        hits = bars[bars[column].astype(str) == "True"]
        label, symbol = EVENTS[column]
        above = column != "gap_down"
        fig.add_scatter(
            x=hits["date"], y=hits["high"] * 1.015 if above else hits["low"] * 0.985,
            mode="markers", name=label,
            marker=dict(symbol=symbol, size=9, color=theme.WARNING,
                        line=dict(width=1, color=theme.SURFACE)),
            hoverinfo="skip",
        )
    if year_range:
        for value, label in zip(year_range, ("52-week low", "52-week high")):
            fig.add_hline(y=value, line=dict(color=theme.MUTED, width=1, dash="dot"),
                          annotation_text=f"{label}<br>{value:,.2f}",
                          annotation_position="right", annotation_align="left",
                          annotation_font=dict(size=11, color=theme.MUTED), row=1, col=1)

    for row, panel in enumerate(panels, start=2):
        if panel == "Volume":
            colors = [theme.UP if c >= o else theme.DOWN for o, c in zip(bars["open"], bars["close"])]
            fig.add_bar(x=x, y=bars["volume"], marker=dict(color=colors, line_width=0), opacity=0.7,
                        name="Volume", showlegend=False, row=row, col=1,
                        hovertemplate="Volume %{y}<extra></extra>")
        elif panel == "RSI":
            fig.add_scatter(x=x, y=bars["rsi_14"], mode="lines", name="RSI 14", showlegend=False,
                            line=dict(color=theme.ACCENT, width=1.6), row=row, col=1,
                            hovertemplate="RSI %{y:.1f}<extra></extra>")
            for level in (30, 70):
                fig.add_hline(y=level, line=dict(color=theme.MUTED, width=1, dash="dot"),
                              row=row, col=1)
            fig.update_yaxes(range=[0, 100], tickvals=[30, 70], row=row, col=1)
        else:
            colors = [theme.UP if v >= 0 else theme.DOWN for v in bars["macd_hist"].fillna(0)]
            fig.add_bar(x=x, y=bars["macd_hist"], marker=dict(color=colors, line_width=0),
                        opacity=0.6, name="MACD histogram", showlegend=False, row=row, col=1,
                        hovertemplate="Histogram %{y:.2f}<extra></extra>")
            for column, label, color in (("macd_line", "MACD", theme.ACCENT),
                                         ("macd_signal", "Signal", theme.SERIES[1])):
                fig.add_scatter(x=x, y=bars[column], mode="lines", name=label, showlegend=False,
                                line=dict(color=color, width=1.4), row=row, col=1,
                                hovertemplate=f"{label} %{{y:.2f}}<extra></extra>")
        fig.update_yaxes(title=dict(text=panel, font=dict(size=11)), nticks=3, row=row, col=1)

    theme.style(fig, height=470 + 115 * len(panels), hovermode="x unified", bargap=0.15)
    if year_range:
        fig.update_layout(margin_r=95)
    fig.update_xaxes(rangeslider_visible=False, rangebreaks=_closed_days(x) if daily else None)
    return fig


INDICATORS = {
    "close": "Close", "volume": "Volume", "daily_return": "Daily return", "rsi_14": "RSI 14",
    "macd_line": "MACD", "macd_hist": "MACD histogram", "ma20": "MA 20", "ma50": "MA 50",
    "ma200": "MA 200", "volatility_30": "Volatility 30D", "beta": "Beta",
    "relative_strength": "Rel. strength",
}


def indicator_matrix(frame: pd.DataFrame) -> pd.DataFrame:
    columns = [c for c in INDICATORS if c in frame.columns]
    matrix = frame[columns].apply(pd.to_numeric, errors="coerce").corr(min_periods=30)
    matrix = matrix.dropna(how="all").dropna(how="all", axis=1)
    return matrix.rename(index=INDICATORS, columns=INDICATORS)
