"""Statement, valuation and financial-health charts."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from finagent.dashboard import theme
from finagent.dashboard.charts.risk import heatmap
from finagent.dashboard.formatting import price
from finagent.analysis import analytics


def quarter_labels(dates: pd.Series) -> list[str]:
    """Label by calendar quarter: fiscal calendars differ between companies."""
    return [f"Q{d.quarter} {d.year}" for d in pd.to_datetime(dates)]


def with_gaps(frame: pd.DataFrame) -> pd.DataFrame:
    """Insert empty rows for unreported quarters so the time axis stays honest."""
    quarters = pd.PeriodIndex(pd.to_datetime(frame["date"]), freq="Q")
    indexed = frame.set_axis(quarters)[~quarters.duplicated(keep="last")]
    full = indexed.reindex(pd.period_range(quarters.min(), quarters.max(), freq="Q"))
    full["date"] = full.index.end_time.normalize()
    return full.reset_index(drop=True)


def _numeric(frame: pd.DataFrame, column: str) -> pd.Series:
    if column not in frame:
        return pd.Series(float("nan"), index=frame.index)
    return pd.to_numeric(frame[column], errors="coerce")


def grouped_bars(frame: pd.DataFrame, columns: dict[str, pd.Series]) -> go.Figure | None:
    if all(values.isna().all() for values in columns.values()):
        return None
    fig = go.Figure()
    x = quarter_labels(frame["date"])
    for (label, values), color in zip(columns.items(), theme.SERIES):
        fig.add_bar(x=x, y=values, name=label, marker=dict(color=color, cornerradius=4),
                    hovertemplate=f"{label} %{{y}}<extra></extra>")
    return theme.style(fig, 340, barmode="group", bargap=0.3, bargroupgap=0.08, hovermode="x unified")


def revenue_profit(frame: pd.DataFrame) -> go.Figure | None:
    frame = with_gaps(frame)
    return grouped_bars(frame, {
        "Revenue": _numeric(frame, "revenue"),
        "Gross profit": _numeric(frame, "gross_profit"),
        "Net income": _numeric(frame, "net_income"),
    })


def cash_flow(frame: pd.DataFrame) -> go.Figure | None:
    frame = with_gaps(frame)
    return grouped_bars(frame, {
        "Operating cash flow": _numeric(frame, "operating_cash_flow"),
        "Capital expenditure": -_numeric(frame, "capital_expenditure").abs(),
        "Free cash flow": analytics.free_cash_flow(frame),
    })


def margins(frame: pd.DataFrame) -> go.Figure | None:
    frame = with_gaps(frame)
    revenue = _numeric(frame, "revenue")
    lines = pd.DataFrame({
        "Gross": _numeric(frame, "gross_profit") / revenue,
        "Operating": _numeric(frame, "operating_profit") / revenue,
        "Net": _numeric(frame, "net_income") / revenue,
    }).dropna(axis=1, how="all")
    if lines.empty:
        return None
    fig = go.Figure()
    for (label, values), color in zip(lines.items(), theme.SERIES):
        fig.add_scatter(x=quarter_labels(frame["date"]), y=values, mode="lines+markers", name=label,
                        line=dict(color=color, width=2), marker=dict(size=8),
                        hovertemplate=f"{label} %{{y:.1%}}<extra></extra>")
    return theme.style(fig, 340, ".0%", hovermode="x unified", showlegend=True)


def health_radars(scores: dict[str, dict[str, float]], colors: dict[str, str]) -> go.Figure | None:
    """One radar per ticker. Overlapping polygons stop being readable past two."""
    usable = {t: s for t, s in scores.items() if sum(pd.notna(v) for v in s.values()) >= 3}
    if not usable:
        return None
    columns = min(len(usable), 4)
    rows = math.ceil(len(usable) / columns)
    fig = make_subplots(
        rows=rows, cols=columns, specs=[[{"type": "polar"}] * columns] * rows,
        subplot_titles=list(usable) if len(usable) > 1 else None,
        horizontal_spacing=0.11, vertical_spacing=0.16,
    )
    step = 360 / len(analytics.HEALTH_SCALE)
    for index, (ticker, values) in enumerate(usable.items()):
        # Axes stay in place across tickers. A missing metric is named as such
        # and skipped by the outline instead of being drawn as zero.
        points = [(i * step, label, v) for i, (label, v) in enumerate(values.items()) if pd.notna(v)]
        points.append(points[0])
        color = colors[ticker]
        fig.add_trace(go.Scatterpolar(
            r=[p[2] for p in points], theta=[p[0] for p in points], text=[p[1] for p in points],
            fill="toself", name=ticker, mode="lines+markers", showlegend=False,
            line=dict(color=color, width=2), marker=dict(size=6),
            fillcolor=f"rgba({int(color[1:3], 16)},{int(color[3:5], 16)},{int(color[5:], 16)},0.2)",
            hovertemplate="%{text}: %{r:.0f}/100<extra>" + ticker + "</extra>",
        ), row=index // columns + 1, col=index % columns + 1)
        fig.update_polars(angularaxis=dict(
            tickmode="array", tickvals=[i * step for i in range(len(values))],
            ticktext=[k if pd.notna(v) else f"{k}<br>N/A" for k, v in values.items()],
        ), row=index // columns + 1, col=index % columns + 1)
    single = len(usable) == 1
    theme.style(fig, 340 if single else 265 * rows + 10, margin=dict(l=55, r=55, t=50, b=30))
    fig.update_polars(bgcolor=theme.SURFACE,
                      radialaxis=dict(range=[0, 100], tickvals=[50, 100], showline=False),
                      angularaxis=dict(tickfont=dict(size=12 if single else 10, color=theme.MUTED)))
    # Lift subplot titles clear of the topmost axis label.
    fig.update_annotations(yshift=20, font=dict(color=theme.INK, size=14))
    return fig


def metric_bars(
    metrics: list[tuple[str, dict[str, float], object]], tickers: list[str], colors: dict[str, str],
    columns: int = 3,
) -> go.Figure:
    """Small multiples, one per metric, each on its own scale."""
    rows = math.ceil(len(metrics) / columns)
    fig = make_subplots(rows=rows, cols=columns, subplot_titles=[m[0] for m in metrics],
                        horizontal_spacing=0.11, vertical_spacing=0.30 / rows)
    for index, (label, values, fmt) in enumerate(metrics):
        row, col = index // columns + 1, index % columns + 1
        numbers = [values.get(t, float("nan")) for t in tickers]
        known = [v for v in numbers if pd.notna(v)]
        fig.add_bar(
            x=[0 if pd.isna(v) else v for v in numbers], y=tickers, orientation="h",
            marker=dict(color=[colors[t] for t in tickers], cornerradius=4), showlegend=False,
            text=[fmt(v) for v in numbers], textposition="outside", cliponaxis=False,
            textfont=dict(color=theme.INK, size=12),
            hovertemplate=f"%{{y}}<br>{label}: %{{text}}<extra></extra>", row=row, col=col,
        )
        low, high = min([0, *known]), max([0, *known])
        room = ((high - low) or 1) * 0.5
        fig.update_xaxes(range=[low - (room * 1.3 if low < 0 else 0), high + room], showticklabels=False,
                         showgrid=False, zeroline=True, zerolinecolor=theme.BORDER, row=row, col=col)
        fig.update_yaxes(autorange="reversed", showgrid=False, type="category",
                         tickfont=dict(color=theme.MUTED), row=row, col=col)
    theme.style(fig, rows * (80 + 30 * len(tickers)), bargap=0.35, margin=dict(l=8, r=8, t=40, b=8))
    fig.update_annotations(font=dict(color=theme.INK, size=13))
    return fig


def dcf_sensitivity(gaps: pd.DataFrame) -> go.Figure:
    """Value against price for nearby assumptions, with the chosen pair outlined."""
    limit = float(np.nanmax(np.abs(gaps.to_numpy())))
    fig = heatmap(gaps, theme.CHANGE_SCALE, min(max(limit, 0.1), 1.0), "+.0%", 90 + 48 * len(gaps),
                  "Discount rate %{y}, growth %{x}<br>Value against price %{text}<extra></extra>")
    row, column = len(gaps) // 2, len(gaps.columns) // 2
    fig.add_shape(type="rect", x0=column - 0.5, x1=column + 0.5, y0=row - 0.5, y1=row + 0.5,
                  line=dict(color=theme.INK, width=2))
    fig.update_xaxes(title="Growth in the forecast years")
    fig.update_yaxes(title="Discount rate")
    return fig.update_layout(margin_t=56)


def value_by_year(values: pd.Series, symbol: str) -> go.Figure:
    """Where the value comes from: each forecast year, then everything after."""
    text = [price(v, symbol) for v in values]
    fig = go.Figure(go.Bar(
        x=list(values.index), y=values, text=text, textposition="outside", cliponaxis=False,
        textfont=dict(color=theme.INK), showlegend=False,
        marker=dict(color=[theme.ACCENT] * (len(values) - 1) + [theme.MUTED], cornerradius=4),
        customdata=values / values.sum(),
        hovertemplate="%{x}<br>%{text} per share<br>%{customdata:.0%} of the value<extra></extra>",
    ))
    fig.update_xaxes(type="category")
    fig.update_yaxes(showticklabels=False, showgrid=False, range=[0, values.max() * 1.15])
    return theme.style(fig, 330, bargap=0.35)


def price_vs_dcf(values: pd.DataFrame, colors: dict[str, str]) -> go.Figure | None:
    """DCF estimate relative to the market price, so currencies and scales do not matter."""
    data = values.dropna()
    if data.empty:
        return None
    gap = data["dcf"] / data["price"] - 1
    fig = go.Figure(go.Bar(
        x=gap, y=list(data.index), orientation="h", showlegend=False,
        marker=dict(color=[colors[t] for t in data.index], cornerradius=4),
        text=[f"{g:+.0%}" for g in gap], textposition="outside", cliponaxis=False,
        textfont=dict(color=theme.INK), customdata=data[["price", "dcf"]],
        hovertemplate="%{y}<br>Price %{customdata[0]:,.2f}<br>DCF %{customdata[1]:,.2f}<extra></extra>",
    ))
    low, high = min(0, gap.min()), max(0, gap.max())
    pad = (high - low) * 0.18 or 0.1
    fig.update_xaxes(range=[low - pad, high + pad], tickformat=".0%", showgrid=True, zeroline=True,
                     zerolinecolor=theme.MUTED, title="DCF estimate against market price")
    fig.update_yaxes(autorange="reversed", showgrid=False, type="category")
    return theme.style(fig, 120 + 40 * len(data), bargap=0.4)
