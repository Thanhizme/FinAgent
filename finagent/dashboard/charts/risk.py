"""Performance, risk and diversification charts for one or many tickers."""

from __future__ import annotations

import calendar

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from finagent.dashboard import theme
from finagent.analysis import analytics


def _end_labels(fig: go.Figure, lines: pd.DataFrame, fmt: str) -> None:
    """Name each line at its end, pushing labels apart when they would collide."""
    last = lines.ffill().iloc[-1].dropna().sort_values()
    span = float(np.nanmax(lines.to_numpy()) - np.nanmin(lines.to_numpy())) or 1.0
    position = -np.inf
    for name, value in last.items():
        position = max(value, position + span * 0.06)
        fig.add_annotation(
            x=1.0, xref="paper", y=position, xanchor="left", xshift=6, showarrow=False,
            text=f"{name} {value:{fmt}}", font=dict(size=12, color=theme.INK),
        )
    fig.update_layout(margin_r=120)


def multi_line(
    lines: pd.DataFrame,
    colors: dict[str, str],
    y_format: str = ".0%",
    hover_format: str = ".1%",
    height: int = 420,
    baseline: float | None = None,
    end_labels: bool = True,
) -> go.Figure:
    """One line per column. Columns without a colour are drawn as the benchmark."""
    fig = go.Figure()
    for name in lines.columns:
        is_benchmark = name not in colors
        fig.add_scatter(
            x=lines.index, y=lines[name], mode="lines", name=name,
            line=dict(color=colors.get(name, theme.BENCHMARK), width=2,
                      dash="dot" if is_benchmark else theme.line_dash(colors[name])),
            hovertemplate=f"%{{y:{hover_format}}}",
        )
    if baseline is not None:
        fig.add_hline(y=baseline, line=dict(color=theme.MUTED, width=1), opacity=0.5)
    if y_format == ".0%":
        y_format = theme.percent_ticks(lines.stack())
    theme.style(fig, height, y_format, hovermode="x unified", showlegend=len(lines.columns) > 1)
    if end_labels and 1 < len(lines.columns) <= 5:
        _end_labels(fig, lines, hover_format)
    return fig


def drawdown_area(closes: pd.Series) -> go.Figure:
    values = analytics.drawdown(closes)
    fig = go.Figure(go.Scatter(
        x=values.index, y=values, mode="lines", fill="tozeroy",
        line=dict(color=theme.DOWN, width=1.6), fillcolor="rgba(220,60,61,0.16)",
        hovertemplate="%{x|%d %b %Y}<br>%{y:.1%} from peak<extra></extra>",
    ))
    trough = values.idxmin()
    fig.add_annotation(x=trough, y=values.min(), text=f"Deepest {values.min():.1%}", ay=24, ax=0,
                       arrowcolor=theme.MUTED, font=dict(color=theme.INK, size=12))
    fig.update_yaxes(range=[min(values.min() * 1.25, -0.01), 0])
    return theme.style(fig, 340, ".0%")


def return_histogram(returns: pd.Series, var_95: float, cvar_95: float) -> go.Figure:
    fig = go.Figure(go.Histogram(
        x=returns, nbinsx=60, marker=dict(color=theme.ACCENT, line=dict(width=1, color=theme.SURFACE)),
        hovertemplate="%{x}<br>%{y} days<extra></extra>",
    ))
    for value, label, anchor, y in ((var_95, "VaR 95%", "left", 1.0), (cvar_95, "CVaR 95%", "right", 1.0)):
        fig.add_vline(x=value, line=dict(color=theme.WARNING, width=1.5, dash="dot"))
        fig.add_annotation(x=value, y=y, yref="paper", xanchor=anchor, showarrow=False,
                           text=f" {label} {value:.1%} ", font=dict(size=12, color=theme.INK))
    fig.update_xaxes(tickformat=".0%")
    fig.update_yaxes(title="Trading days")
    return theme.style(fig, 340, bargap=0.02)


def heatmap(matrix: pd.DataFrame, scale, limit: float, text_format: str, height: int,
            hover: str) -> go.Figure:
    fig = go.Figure(go.Heatmap(
        z=matrix.to_numpy(dtype=float), x=list(matrix.columns), y=list(matrix.index),
        colorscale=scale, zmin=-limit, zmax=limit, xgap=2, ygap=2, showscale=False,
        text=[["" if pd.isna(v) else f"{v:{text_format}}" for v in row] for row in matrix.to_numpy()],
        texttemplate="%{text}", textfont=dict(color=theme.INK, size=12), hoverongaps=False,
        hovertemplate=hover,
    ))
    fig.update_yaxes(autorange="reversed", showgrid=False, type="category")
    fig.update_xaxes(side="top", type="category")
    return theme.style(fig, height, margin=dict(l=8, r=8, t=28, b=8))


def returns_heatmap(matrix: pd.DataFrame) -> go.Figure:
    """Rows of returns coloured by direction, on a shared symmetric scale."""
    values = np.abs(matrix.to_numpy(dtype=float))
    values = values[~np.isnan(values)]
    # Cap at the 90th percentile so one extreme month does not wash out the rest.
    limit = float(np.quantile(values, 0.9)) if values.size else 0.1
    return heatmap(matrix, theme.CHANGE_SCALE, max(limit, 0.01), "+.1%",
                   90 + 38 * len(matrix), "%{y} · %{x}<br>%{text}<extra></extra>")


def monthly_table(closes: pd.Series) -> pd.DataFrame:
    """Years by months, with the compounded calendar-year return last."""
    monthly = analytics.monthly_returns(closes)
    table = monthly.groupby([monthly.index.year, monthly.index.month]).first().unstack()
    table = table.reindex(columns=range(1, 13))
    table.columns = list(calendar.month_abbr)[1:]
    table["Year"] = (1 + monthly).groupby(monthly.index.year).prod() - 1
    table.index = table.index.astype(str)
    return table


def correlation_heatmap(matrix: pd.DataFrame) -> go.Figure:
    return heatmap(matrix, theme.CORRELATION_SCALE, 1.0, ".2f", max(440, 110 + 42 * len(matrix)),
                   "%{y} and %{x}<br>Correlation %{text}<extra></extra>")


def risk_return(points: pd.DataFrame, colors: dict[str, str], risk_free_rate: float) -> go.Figure:
    """Scatter of annualised volatility and return. Points further up-left did better."""
    fig = go.Figure()
    for name, row in points.iterrows():
        benchmark = name not in colors
        fig.add_scatter(
            x=[row["volatility"]], y=[row["return"]], mode="markers+text", text=[name],
            textposition="top center", textfont=dict(color=theme.INK, size=12), showlegend=False,
            marker=dict(size=14, color=colors.get(name, theme.BENCHMARK),
                        symbol="diamond" if benchmark else "circle",
                        line=dict(width=2, color=theme.SURFACE)),
            hovertemplate=(f"<b>{name}</b><br>Volatility %{{x:.1%}}<br>Return %{{y:.1%}}"
                           f"<br>Sharpe {row['sharpe']:.2f}<extra></extra>"),
        )
    fig.add_hline(y=risk_free_rate, line=dict(color=theme.MUTED, width=1, dash="dot"),
                  annotation_text=f"Risk-free {risk_free_rate:.1%}",
                  annotation_font=dict(size=11, color=theme.MUTED))
    fig.update_xaxes(title="Annualised volatility", tickformat=".0%", showgrid=True,
                     range=[0, float(points["volatility"].max()) * 1.15])
    fig.update_yaxes(title="Mean return, annualised")
    return theme.style(fig, 420, ".0%")


def return_boxes(returns: pd.DataFrame, colors: dict[str, str]) -> go.Figure:
    fig = go.Figure()
    for name in returns.columns:
        fig.add_box(y=returns[name], name=name, marker=dict(color=colors[name], size=4),
                    line_width=1.5, boxpoints="outliers", showlegend=False)
    fig.add_hline(y=0, line=dict(color=theme.MUTED, width=1), opacity=0.5)
    return theme.style(fig, 420, ".0%")


def frontier(result: dict[str, pd.DataFrame], colors: dict[str, str]) -> go.Figure:
    curve, assets, picks = result["curve"], result["assets"], result["portfolios"]
    names = list(assets.index)

    def weights(row: pd.Series) -> str:
        return "<br>".join(f"{n} {row[n]:.0%}" for n in names if row[n] >= 0.005)

    fig = go.Figure(go.Scatter(
        x=curve["volatility"], y=curve["return"], mode="lines", name="Efficient frontier",
        line=dict(color=theme.INK, width=2), customdata=[weights(r) for _, r in curve.iterrows()],
        hovertemplate="Volatility %{x:.1%}<br>Return %{y:.1%}<br>%{customdata}<extra></extra>",
    ))
    for name, row in assets.iterrows():
        fig.add_scatter(
            x=[row["volatility"]], y=[row["return"]], mode="markers+text", text=[name],
            textposition="bottom center", textfont=dict(color=theme.INK, size=12), showlegend=False,
            marker=dict(size=12, color=colors[name], line=dict(width=2, color=theme.SURFACE)),
            hovertemplate=f"<b>{name}</b><br>Volatility %{{x:.1%}}<br>Return %{{y:.1%}}<extra></extra>",
        )
    for (label, row), symbol in zip(picks.iterrows(), ("diamond", "star")):
        fig.add_scatter(
            x=[row["volatility"]], y=[row["return"]], mode="markers", name=label,
            marker=dict(size=16, symbol=symbol, color=theme.WARNING,
                        line=dict(width=2, color=theme.SURFACE)),
            hovertemplate=(f"<b>{label}</b><br>Volatility %{{x:.1%}}<br>Return %{{y:.1%}}"
                           f"<br>Sharpe {row['sharpe']:.2f}<br>{weights(row)}<extra></extra>"),
        )
    fig.update_xaxes(title="Annualised volatility", showgrid=True,
                     tickformat=theme.percent_ticks(assets["volatility"], curve["volatility"]))
    fig.update_yaxes(title="Mean return, annualised")
    return theme.style(fig, 440, theme.percent_ticks(assets["return"], curve["return"]))
