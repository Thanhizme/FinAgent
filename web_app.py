"""FinAgent dashboard entry point. Run with ``streamlit run web_app.py``."""

from pathlib import Path

import streamlit as st

from dashboard import components as ui
from dashboard import theme
from dashboard.views import ai_analysis, compare, data_manager, market_context, overview, stock

st.set_page_config(page_title="FinAgent", page_icon=":material/monitoring:", layout="wide")
theme.inject_css()

# To add a page, create a module in dashboard/views with a render() function
# and register it here.
PAGES = {
    "Markets": [
        st.Page(overview.render, title="Overview", icon=":material/dashboard:", default=True),
        st.Page(stock.render, title="Stock", icon=":material/candlestick_chart:", url_path="stock"),
        st.Page(compare.render, title="Compare", icon=":material/compare_arrows:", url_path="compare"),
        st.Page(market_context.render, title=market_context.title(), icon=":material/public:", url_path="context"),
    ],
    "Workspace": [
        st.Page(ai_analysis.render, title="AI Analysis", icon=":material/auto_awesome:", url_path="ai"),
        st.Page(data_manager.render, title="Data", icon=":material/database:", url_path="data"),
    ],
}

st.logo(str(Path(__file__).with_name("dashboard") / "logo.svg"), size="large")
st.session_state["stock_page"] = PAGES["Markets"][1]
page = st.navigation(PAGES)
st.sidebar.caption("Built by Phạm Quang Tiến Thành · [Code on GitHub](https://github.com/Thanhizme/FinAgent)")
ui.sample_notice()
page.run()
