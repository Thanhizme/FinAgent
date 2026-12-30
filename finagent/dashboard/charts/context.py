"""Macro and news charts."""

from __future__ import annotations

import math

import pandas as pd
import plotly.graph_objects as go

from finagent.dashboard import theme

SENTIMENT = {
    "Positive": ("positive_count", theme.UP),
    "Neutral": ("neutral_count", "#6b7079"),
    "Negative": ("negative_count", theme.DOWN),
}


def macro_line(macro: pd.DataFrame, column: str, label: str, suffix: str) -> go.Figure:
    fig = go.Figure(go.Scatter(
        x=macro["date"], y=macro[column], mode="lines", showlegend=False,
        line=dict(color=theme.ACCENT, width=2),
        hovertemplate=f"%{{x|%d %b %Y}}<br>{label} %{{y:,.2f}}{suffix}<extra></extra>",
    ))
    fig.update_yaxes(nticks=4)
    fig.update_xaxes(nticks=4)
    return theme.style(fig, 180, margin=dict(l=8, r=8, t=8, b=8))


def macro_bars(yearly: pd.Series, label: str, suffix: str) -> go.Figure:
    """One bar a year, for figures that are only published once a year."""
    fig = go.Figure(go.Bar(
        x=yearly.index.astype(str), y=yearly, marker=dict(color=theme.ACCENT, cornerradius=4),
        text=[f"{v:,.2f}{suffix}" for v in yearly], textposition="outside", cliponaxis=False,
        textfont=dict(color=theme.INK), hovertemplate=f"%{{x}}<br>{label} %{{y:,.2f}}{suffix}<extra></extra>",
    ))
    top, bottom = max(yearly.max(), 0), min(yearly.min(), 0)
    fig.update_yaxes(range=[bottom * 1.25, top * 1.25 or 1], nticks=4)
    fig.update_xaxes(type="category")
    return theme.style(fig, 180, margin=dict(l=8, r=8, t=8, b=8), bargap=0.65)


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
    counts = news.loc[news["event_type"].fillna("general") != "general", "event_type"].str.replace("_", " ").str.capitalize().replace("M&a", "M&A").value_counts()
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
