"""Whole-market charts for the overview."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.colors import sample_colorscale

from finagent.dashboard import formatting as f, theme


def treemap(table: pd.DataFrame, change: str, symbol: str) -> go.Figure | None:
    """Tiles sized by market value and coloured by the ``change`` column, grouped by sector."""
    known = table[table[change].notna()]
    if known.empty:
        return None
    # A stock without a market value gets the smallest tile instead of vanishing.
    size = pd.to_numeric(known["market_cap"], errors="coerce")
    size = size.fillna(size.min() if size.notna().any() else 1.0)
    # Tiles by the square root: otherwise two giants would leave the rest unreadable.
    size = np.sqrt(size)
    sectors = size.groupby(known["Sector"]).sum()
    limit = max(float(known[change].abs().quantile(0.9)), 0.01)
    # Colours are worked out here: with a colour scale, plotly paints the frame around the sectors grey.
    places = (known[change].clip(-limit, limit) / limit + 1) / 2
    colors = [theme.RAISED] * len(sectors) + sample_colorscale(theme.CHANGE_SCALE, places.tolist())
    fig = go.Figure(go.Treemap(
        ids=[f"s:{s}" for s in sectors.index] + list(known["Ticker"]),
        labels=list(sectors.index) + list(known["Ticker"]),
        parents=[""] * len(sectors) + [f"s:{s}" for s in known["Sector"]],
        values=[*sectors, *size], branchvalues="total", sort=True,
        marker=dict(colors=colors, line=dict(width=2, color=theme.SURFACE), cornerradius=4,
                    pad=dict(t=22, l=2, r=2, b=2)),
        text=[""] * len(sectors) + [f.signed_percent(v) for v in known[change]],
        customdata=[""] * len(sectors) + [
            f"{n or t}<br>{f.signed_percent(v, 2)}<br>Market cap {f.compact(c, symbol)}"
            for t, n, v, c in zip(known["Ticker"], known["Name"], known[change], known["market_cap"])],
        texttemplate="<b>%{label}</b><br>%{text}", hovertemplate="%{customdata}<extra></extra>",
        textfont=dict(color="#ffffff", size=14), textposition="middle center", tiling=dict(pad=2),
        pathbar=dict(visible=False),
        # Text that would become too small to read is left out; a tap shows it.
        root=dict(color=theme.SURFACE),
    ))
    return theme.style(fig, 400, margin=dict(l=0, r=0, t=0, b=0), uniformtext=dict(minsize=11, mode="hide"))


def index_line(lines: pd.DataFrame, name: str) -> go.Figure:
    """The index as an area, with the average of the loaded stocks as a second line."""
    index = lines[name]
    fig = go.Figure()
    fig.add_scatter(x=lines.index, y=index, mode="lines", name=name, line=dict(color=theme.ACCENT, width=2),
                    fill="tozeroy", fillcolor="rgba(51,140,237,0.10)", hovertemplate="%{y:+.1%}")
    for column in lines.columns.drop(name):
        fig.add_scatter(x=lines.index, y=lines[column], mode="lines", name=column,
                        line=dict(color=theme.SERIES[1], width=1.8), hovertemplate="%{y:+.1%}")
    fig.add_hline(y=0, line=dict(color=theme.MUTED, width=1), opacity=0.4)
    # A fixed width: measured before the font has loaded, the names would overlap.
    fig.update_layout(legend=dict(entrywidth=90, entrywidthmode="pixels"))
    return theme.style(fig, 300, theme.percent_ticks(lines.stack()), hovermode="x unified")
