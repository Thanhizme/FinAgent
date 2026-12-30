"""Macro and news charts."""

from __future__ import annotations

import math

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from dashboard import theme

SENTIMENT = {
    "Positive": ("positive_count", theme.UP),
    "Neutral": ("neutral_count", "#6b7079"),
    "Negative": ("negative_count", theme.DOWN),
}


def macro_panels(macro: pd.DataFrame, series: dict[str, tuple[str, str]], columns: int = 3) -> go.Figure | None:
    """Small multiples of macro levels; ``series`` maps column to (label, suffix)."""
    present = {c: v for c, v in series.items() if c in macro and macro[c].notna().any()}
    if not present:
        return None
    rows = math.ceil(len(present) / columns)
    fig = make_subplots(rows=rows, cols=columns, vertical_spacing=0.32 / rows, horizontal_spacing=0.07,
                        subplot_titles=[f"{label} · {macro[c].dropna().iloc[-1]:,.2f}{suffix}"
                                        for c, (label, suffix) in present.items()])
    for index, (column, (label, suffix)) in enumerate(present.items()):
        fig.add_scatter(
            x=macro["date"], y=macro[column], mode="lines", showlegend=False,
            line=dict(color=theme.ACCENT, width=2),
            hovertemplate=f"%{{x|%d %b %Y}}<br>{label} %{{y:,.2f}}{suffix}<extra></extra>",
            row=index // columns + 1, col=index % columns + 1,
        )
    theme.style(fig, 210 * rows + 30)
    fig.update_yaxes(nticks=4)
    fig.update_xaxes(nticks=4)
    fig.update_annotations(font=dict(color=theme.INK, size=13))
    return fig


def sensitivity_bars(values: pd.DataFrame, labels: dict[str, str]) -> go.Figure | None:
    if values.empty:
        return None
    data = values.sort_values("correlation")
    fig = go.Figure(go.Bar(
        x=data["correlation"], y=[labels.get(f, f) for f in data["factor"]], orientation="h",
        marker=dict(color=[theme.ACCENT if v >= 0 else theme.SERIES[1] for v in data["correlation"]],
                    cornerradius=4),
        text=[f"{v:+.2f}" for v in data["correlation"]], textposition="outside", cliponaxis=False,
        textfont=dict(color=theme.INK), customdata=data["weeks"],
        hovertemplate="%{y}<br>Correlation %{x:.2f} over %{customdata} weeks<extra></extra>",
    ))
    fig.update_xaxes(range=[-1, 1], tickvals=[-1, -0.5, 0, 0.5, 1], showgrid=True, zeroline=True,
                     zerolinecolor=theme.MUTED)
    fig.update_yaxes(showgrid=False)
    return theme.style(fig, 110 + 48 * len(data), bargap=0.45)


def sentiment_timeline(news: pd.DataFrame) -> go.Figure | None:
    daily = news.groupby("date")[[c for c, _ in SENTIMENT.values()]].sum()
    if daily.empty:
        return None
    fig = go.Figure()
    for label, (column, color) in SENTIMENT.items():
        fig.add_bar(x=daily.index, y=daily[column], name=label,
                    marker=dict(color=color, line=dict(width=1, color=theme.SURFACE)),
                    hovertemplate=f"{label} %{{y}}<extra></extra>")
    busiest = daily.sum(axis=1).max()
    fig.update_xaxes(tickformat="%d %b", nticks=8)
    fig.update_yaxes(title="Articles", dtick=max(1, math.ceil(busiest / 5)), rangemode="tozero")
    return theme.style(fig, 320, barmode="stack", bargap=0.35, hovermode="x unified")


def event_bars(news: pd.DataFrame) -> go.Figure | None:
    counts = news["event_type"].fillna("general").str.replace("_", " ").str.capitalize().value_counts()
    if counts.empty:
        return None
    counts = counts.sort_values()
    fig = go.Figure(go.Bar(
        x=counts, y=list(counts.index), orientation="h", text=counts, textposition="outside",
        cliponaxis=False, textfont=dict(color=theme.INK),
        marker=dict(color=theme.ACCENT, cornerradius=4), hovertemplate="%{y}: %{x} articles<extra></extra>",
    ))
    fig.update_xaxes(showticklabels=False, range=[0, counts.max() * 1.15])
    fig.update_yaxes(showgrid=False)
    return theme.style(fig, 320, bargap=0.4)
