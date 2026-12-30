"""Design tokens, page styling and the shared Plotly template."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st

LOGO = Path(__file__).with_name("logo.svg")

PAGE = "#0e1014"
SURFACE = "#16181d"
BORDER = "#272a31"
GRID = "#24272e"
INK = "#efefef"
MUTED = "#9ca0a8"
ACCENT = "#338ced"

# Reserved for direction of change, never for identifying a series.
UP = "#0aac23"
DOWN = "#dc3c3d"
WARNING = "#fbb315"
NEUTRAL = "#383b42"
BENCHMARK = "#9ca0a8"

# Order matters: neighbours stay distinguishable under colour-vision deficiency
# on SURFACE. Re-validate the whole set before changing any value.
SERIES = [
    "#338ced", "#e76624", "#00a888", "#d28e05",
    "#e24d8b", "#0aac23", "#9887ef", "#eb6263",
]
MAX_SERIES = len(SERIES)

CHANGE_SCALE = [[0.0, DOWN], [0.5, NEUTRAL], [1.0, UP]]
CORRELATION_SCALE = [[0.0, "#e76624"], [0.5, NEUTRAL], [1.0, ACCENT]]

TEMPLATE = "finagent"

pio.templates[TEMPLATE] = go.layout.Template(
    layout=go.Layout(
        colorway=SERIES,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Source Sans Pro, Segoe UI, Arial, sans-serif", size=13, color=MUTED),
        margin=dict(l=8, r=16, t=36, b=8),
        hoverlabel=dict(bgcolor="#1f2229", bordercolor=BORDER, font=dict(color=INK, size=13)),
        legend=dict(orientation="h", x=0, y=1.02, xanchor="left", yanchor="bottom",
                    font=dict(color=MUTED)),
        xaxis=dict(gridcolor=GRID, linecolor=BORDER, zeroline=False, showgrid=False, automargin=True),
        yaxis=dict(gridcolor=GRID, linecolor=BORDER, zeroline=False, automargin=True),
        polar=dict(
            bgcolor="rgba(0,0,0,0)",
            radialaxis=dict(gridcolor=GRID, linecolor=BORDER, tickfont=dict(size=10)),
            angularaxis=dict(gridcolor=GRID, linecolor=BORDER),
        ),
    )
)

_CSS = f"""
<style>
.block-container {{ padding: 3rem 2.5rem; max-width: 1480px; }}
/* Share, star, edit and fork buttons that Streamlit Community Cloud adds. */
[data-testid="stToolbarActions"] {{ display: none; }}
h1 {{ font-size: 1.75rem !important; letter-spacing: -0.01em; padding-bottom: 0.1rem !important; }}
h3 {{ font-size: 1.1rem !important; padding-top: 0.75rem !important; }}
[data-testid="stMetric"], [class*="st-key-card_"] {{ background: {SURFACE}; }}
[data-testid="stMetricValue"] {{ font-size: 1.45rem; }}
[data-testid="stMetricLabel"] {{ color: {MUTED}; }}
.fa-sub {{ color: {MUTED}; font-size: 0.95rem; margin: 0 0 0.75rem 0; }}
.fa-tag {{
    display: inline-block; border: 1px solid {BORDER}; border-radius: 999px;
    padding: 0.05rem 0.6rem; margin-right: 0.4rem; font-size: 0.8rem; color: {MUTED};
}}
@media (max-width: 640px) {{
    /* Two cards per row, so the charts start within one or two screens. */
    [data-testid="stHorizontalBlock"]:has(> [data-testid="stColumn"] [data-testid="stMetric"]) {{ gap: 0.6rem; }}
    [data-testid="stHorizontalBlock"] > [data-testid="stColumn"]:has([data-testid="stMetric"]) {{
        min-width: calc(50% - 0.3rem); flex: 1 1 calc(50% - 0.3rem);
    }}
    /* Wide charts scroll inside their card instead of squeezing their labels. */
    [class*="st-key-card_wide"] {{ overflow-x: auto; }}
    [class*="st-key-card_wide"] :is([data-testid="stElementContainer"], [data-testid="stFullScreenFrame"],
        [data-testid="stPlotlyChart"]):has(.js-plotly-plot),
    [class*="st-key-card_wide"] [data-testid="stPlotlyChart"] {{ min-width: 760px; }}
}}
.fa-news {{ border-bottom: 1px solid {BORDER}; padding: 0.65rem 0; }}
.fa-news:last-child {{ border-bottom: 0; }}
.fa-news b {{ font-weight: 600; }}
.fa-news small {{ color: {MUTED}; }}
</style>
"""


def inject_css() -> None:
    st.markdown(_CSS, unsafe_allow_html=True)


def series_colors(tickers: list[str]) -> dict[str, str]:
    """Give each ticker a colour that survives adding or removing other tickers."""
    slots: dict[str, int] = st.session_state.setdefault("_series_slots", {})
    for ticker in [t for t in slots if t not in tickers]:
        del slots[ticker]
    for ticker in tickers:
        if ticker not in slots:
            slots[ticker] = next(i for i in range(len(tickers)) if i not in slots.values())
    return {t: SERIES[slots[t] % MAX_SERIES] for t in tickers}


def line_dash(color: str) -> str:
    """Dash the later colours: eight hues alone cannot all be told apart."""
    return "solid" if SERIES.index(color) < 4 else "8px,3px"


def percent_ticks(*values: pd.Series) -> str:
    """Tick format with enough decimals that neighbouring ticks never read the same."""
    known = pd.concat(values).dropna()
    return ".1%" if not known.empty and known.max() - known.min() < 0.08 else ".0%"


def style(fig: go.Figure, height: int = 380, y_format: str | None = None, **layout) -> go.Figure:
    # Set on the figure itself: Streamlit replaces background and font colours
    # that only come from the template.
    fig.update_layout(template=TEMPLATE, height=height, paper_bgcolor=SURFACE, plot_bgcolor=SURFACE,
                      font_color=MUTED, **layout)
    fig.update_xaxes(tickfont_color=MUTED, title_font=dict(color=MUTED, size=12))
    fig.update_yaxes(tickfont_color=MUTED, title_font=dict(color=MUTED, size=12), exponentformat="B")
    if y_format:
        fig.update_yaxes(tickformat=y_format)
    return fig
