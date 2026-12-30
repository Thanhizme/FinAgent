"""Design tokens, page styling and the shared Plotly template."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st

LOGO = Path(__file__).with_name("logo.svg")

# Keep in step with .streamlit/config.toml, which colours Streamlit's own widgets.
PAGE = "#0b0d12"
SURFACE = "#14171e"
RAISED = "#1b1f28"
BORDER = "#232833"
GRID = "#20242d"
INK = "#e8eaed"
MUTED = "#9aa1ad"
ACCENT = "#338ced"
ACCENT_TEXT = "#6aaefc"  # Readable as text on PAGE and SURFACE.
ACCENT_FILL = "#2463c4"  # Readable under white text.

# Reserved for direction of change, never for identifying a series.
UP = "#0aac23"
DOWN = "#dc3c3d"
UP_TEXT = "#3ecf6b"
DOWN_TEXT = "#ff7374"
WARNING = "#fbb315"
NEUTRAL = "#2c313c"
BENCHMARK = "#9aa1ad"

# Order matters: neighbours stay distinguishable under colour-vision deficiency
# on SURFACE. Re-validate the whole set before changing any value.
SERIES = [
    "#338ced", "#e76624", "#00a888", "#d28e05",
    "#e24d8b", "#0aac23", "#9887ef", "#eb6263",
]
MAX_SERIES = len(SERIES)

# Darker than UP and DOWN, so that white figures stay readable in every cell.
CHANGE_SCALE = [[0.0, "#b32c33"], [0.5, NEUTRAL], [1.0, "#0b7d2b"]]
CORRELATION_SCALE = [[0.0, "#b34c17"], [0.5, NEUTRAL], [1.0, ACCENT_FILL]]

TEMPLATE = "finagent"
FONT = "Inter, Segoe UI, Arial, sans-serif"

pio.templates[TEMPLATE] = go.layout.Template(
    layout=go.Layout(
        colorway=SERIES,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family=FONT, size=12, color=MUTED),
        margin=dict(l=4, r=12, t=30, b=4),
        hoverlabel=dict(bgcolor=RAISED, bordercolor=BORDER, font=dict(color=INK, size=12)),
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
:root {{ --fa-up: {UP_TEXT}; --fa-down: {DOWN_TEXT}; --fa-muted: {MUTED}; --fa-ink: {INK}; --fa-line: {BORDER}; }}
/* ---- Page frame ---- */
[data-testid="stHeader"] {{ height: 2.75rem; min-height: 2.75rem; background: transparent; }}
.block-container {{ padding: 1.6rem 2.25rem 3rem; max-width: 1560px; }}
/* Share, star, edit and fork buttons that Streamlit Community Cloud adds. */
[data-testid="stToolbarActions"] {{ display: none; }}
[data-testid="stSidebarUserContent"] {{ padding-top: 0.25rem; }}
h3 {{ font-size: 1.05rem !important; padding: 1rem 0 0.1rem !important; letter-spacing: -0.005em; }}
[data-testid="stMetricValue"], [data-testid="stDataFrame"], .fa-num, .js-plotly-plot {{
    font-variant-numeric: tabular-nums; font-feature-settings: "tnum";
}}
/* ---- Cards ---- */
[data-testid="stMetric"], [class*="st-key-card_"] {{ background: {SURFACE}; border-color: {BORDER} !important; }}
[data-testid="stMetric"] {{ padding: 0; }}
[data-testid="stMetricValue"] {{ font-size: 1.35rem; font-weight: 600; letter-spacing: -0.01em; }}
[data-testid="stMetricLabel"] {{ color: {MUTED}; }}
[class*="st-key-card_"] {{ padding: 0.85rem 1rem 0.9rem; gap: 0.35rem; height: 100%; }}
/* Paired cards end on the same line. */
[data-testid="stHorizontalBlock"]:has(> [data-testid="stColumn"] [class*="st-key-card_"]) {{ align-items: stretch; }}
[data-testid="stColumn"] > [data-testid="stVerticalBlock"]:has(> [data-testid="stLayoutWrapper"]:only-child)
    > [data-testid="stLayoutWrapper"]:has(> [class*="st-key-card_"]) {{ height: 100%; }}
/* ---- Controls ---- */
[data-testid="stBaseButton-primary"] {{ background: {ACCENT_FILL}; border-color: {ACCENT_FILL}; color: #fff; }}
[data-testid="stBaseButton-primary"]:hover {{ background: #2f74dc; border-color: #2f74dc; }}
[data-testid="stMultiSelect"] [data-baseweb="tag"] {{
    background: rgba(74, 155, 245, 0.16) !important; color: {INK} !important; border: 1px solid rgba(74, 155, 245, 0.35);
}}
[data-testid="stMultiSelect"] [data-baseweb="tag"] * {{ color: {INK} !important; }}
[data-testid="stTabs"] [role="tab"] p {{ font-weight: 500; }}
:is(button, a, input, [role="tab"], [role="radio"], [data-baseweb="select"]):focus-visible {{
    outline: 2px solid {ACCENT_TEXT} !important; outline-offset: 2px;
}}
/* ---- Page header ---- */
.fa-head {{ display: flex; flex-wrap: wrap; align-items: flex-end; justify-content: space-between;
    gap: 0.4rem 1.5rem; margin-bottom: 0.4rem; }}
.fa-head h1 {{ font-size: 1.6rem; font-weight: 650; letter-spacing: -0.02em; padding: 0; margin: 0; line-height: 1.25; }}
.fa-sub {{ color: {MUTED}; font-size: 0.92rem; margin: 0.15rem 0 0; }}
.fa-tag, .fa-status {{
    display: inline-flex; align-items: center; gap: 0.4rem; border: 1px solid {BORDER}; border-radius: 999px;
    padding: 0.1rem 0.65rem; margin-right: 0.35rem; font-size: 0.78rem; color: {MUTED}; white-space: nowrap;
}}
.fa-status {{ background: {SURFACE}; margin: 0; padding: 0.25rem 0.75rem; }}
.fa-status::before {{ content: ""; width: 7px; height: 7px; border-radius: 50%; background: {UP_TEXT}; }}
.fa-status.old {{ color: {WARNING}; border-color: rgba(251, 179, 21, 0.4); }}
.fa-status.old::before {{ background: {WARNING}; }}
.fa-status.past::before {{ background: {ACCENT_TEXT}; }}
/* ---- Figures ---- */
.fa-up {{ color: {UP_TEXT}; }}
.fa-down {{ color: {DOWN_TEXT}; }}
.fa-flat {{ color: {MUTED}; }}
.fa-strip {{ display: grid; grid-template-columns: repeat(var(--wide), minmax(0, 1fr)); gap: 1px;
    background: {BORDER}; border: 1px solid {BORDER}; border-radius: 0.6rem; overflow: hidden; }}
.fa-cell {{ background: {SURFACE}; padding: 0.7rem 0.95rem; min-width: 0; }}
.fa-cell span {{ display: block; color: {MUTED}; font-size: 0.78rem; white-space: nowrap; overflow: hidden;
    text-overflow: ellipsis; }}
.fa-cell b {{ display: block; font-size: 1.12rem; font-weight: 600; letter-spacing: -0.01em; margin-top: 0.1rem;
    white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }}
.fa-cell b.long {{ font-size: 0.95rem; white-space: normal; line-height: 1.25; }}
.fa-cell.plain {{ background: none; padding: 0; }}
.fa-cell small {{ font-size: 0.8rem; color: {MUTED}; }}
.fa-cell small.fa-up {{ color: {UP_TEXT}; }}
.fa-cell small.fa-down {{ color: {DOWN_TEXT}; }}
/* ---- Quote ---- */
.fa-quote {{ display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: 0.5rem 2rem; }}
.fa-quote h1 {{ font-size: 1.55rem; font-weight: 650; letter-spacing: -0.02em; padding: 0; margin: 0 0 0.35rem; }}
.fa-quote h1 span {{ color: {MUTED}; font-weight: 500; font-size: 1.1rem; margin-left: 0.3rem; }}
.fa-price {{ display: grid; grid-template-columns: auto auto; align-items: baseline; gap: 0 0.7rem; }}
.fa-price b {{ font-size: 1.9rem; font-weight: 650; letter-spacing: -0.02em; line-height: 1.15; }}
.fa-price span {{ font-size: 1rem; font-weight: 600; }}
.fa-price small {{ grid-column: 1 / -1; color: {MUTED}; font-size: 0.8rem; }}
.fa-range {{ display: flex; align-items: center; gap: 0.9rem; color: {MUTED}; font-size: 0.8rem; }}
.fa-range span {{ white-space: nowrap; }}
.fa-range b {{ color: {INK}; font-weight: 600; }}
.fa-range i {{ position: relative; flex: 1; height: 5px; border-radius: 3px;
    background: linear-gradient(90deg, rgba(220, 60, 61, 0.55), {NEUTRAL}, rgba(10, 172, 35, 0.55)); }}
.fa-range u {{ position: absolute; top: 50%; width: 12px; height: 12px; border-radius: 50%; background: {INK};
    border: 2px solid {PAGE}; transform: translate(-50%, -50%); }}
/* ---- Movers ---- */
.fa-mover {{ display: grid; grid-template-columns: 3.6rem minmax(0, 1.3fr) minmax(2rem, 1fr) 4.2rem; gap: 0.6rem;
    align-items: center; padding: 0.38rem 0.35rem; border-radius: 0.4rem; color: {INK} !important;
    text-decoration: none !important; font-size: 0.86rem; }}
.fa-mover:hover {{ background: {RAISED}; }}
.fa-mover b {{ font-weight: 600; }}
.fa-mover span {{ color: {MUTED}; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }}
.fa-mover i {{ height: 6px; border-radius: 3px; background: {RAISED}; overflow: hidden; }}
.fa-mover u {{ display: block; height: 100%; border-radius: 3px; background: currentColor; }}
.fa-mover em {{ font-style: normal; text-align: right; font-weight: 600; }}
/* ---- News ---- */
.fa-news {{ border-bottom: 1px solid {BORDER}; padding: 0.65rem 0; }}
.fa-news:last-child {{ border-bottom: 0; }}
.fa-news b {{ font-weight: 600; }}
.fa-news small {{ color: {MUTED}; }}
.fa-center {{ text-align: center; font-weight: 600; }}
.st-key-browser_history {{ display: none; }}
.fa-foot {{ color: {MUTED}; font-size: 0.78rem; line-height: 1.5; }}
.fa-foot a {{ color: {ACCENT_TEXT}; text-decoration: none; }}
@media (max-width: 1250px) {{
    .fa-strip {{ grid-template-columns: repeat(var(--narrow), minmax(0, 1fr)); }}
    .st-key-card_compare_health [data-testid="stHorizontalBlock"] {{ flex-wrap: wrap; }}
    .st-key-card_compare_health [data-testid="stColumn"] {{ min-width: calc(50% - 1rem); }}
    /* Heatmaps and movers need the whole width before their text collides. */
    [data-testid="stHorizontalBlock"]:has(> [data-testid="stColumn"] :is(.st-key-card_wide_compare_monthly,
        .st-key-card_overview_movers)) {{ flex-wrap: wrap; }}
    [data-testid="stHorizontalBlock"] > [data-testid="stColumn"]:has(:is(.st-key-card_wide_compare_monthly,
        .st-key-card_wide_compare_trailing, .st-key-card_overview_movers, .st-key-card_overview_index)) {{
        min-width: 100%;
    }}
}}
@media (min-width: 641px) and (max-width: 1250px) {{
    /* Three cards per row, or two rows of two, so that no figure is cut off. */
    [data-testid="stHorizontalBlock"]:has(> [data-testid="stColumn"] [data-testid="stMetric"]) {{ flex-wrap: wrap; }}
    [data-testid="stHorizontalBlock"] > [data-testid="stColumn"]:has([data-testid="stMetric"]) {{
        min-width: calc(33.3% - 1rem); flex: 1 1 calc(33.3% - 1rem);
    }}
    [data-testid="stHorizontalBlock"] > [data-testid="stColumn"]:has([data-testid="stMetric"]):is(
        :first-child:nth-last-child(4), :first-child:nth-last-child(4) ~ *) {{ min-width: calc(50% - 1rem); }}
}}
@media (max-width: 640px) {{
    .st-key-card_compare_health [data-testid="stColumn"] {{ min-width: 100%; }}
    /* The chart buttons would cover the legend, and pinching does their job. */
    .modebar, [data-testid="stElementToolbar"] {{ display: none !important; }}
    .block-container {{ padding: 3.4rem 0.9rem 2.5rem; }}
    .fa-strip {{ grid-template-columns: repeat(2, 1fr); }}
    .fa-cell:last-child:nth-child(odd) {{ grid-column: 1 / -1; }}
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
    fig.update_xaxes(tickfont_color=MUTED, title_font=dict(color=MUTED, size=11))
    fig.update_yaxes(tickfont_color=MUTED, title_font=dict(color=MUTED, size=11), exponentformat="B")
    if y_format:
        fig.update_yaxes(tickformat=y_format)
    return fig
