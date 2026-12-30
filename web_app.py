"""FinAgent dashboard entry point. Run with ``streamlit run web_app.py``."""

import streamlit as st

from finagent.dashboard import components as ui
from finagent.dashboard import data, theme
from finagent.dashboard.views import ai_analysis, compare, data_manager, market_context, overview, stock, strategies

st.set_page_config(page_title="FinAgent", page_icon=":material/monitoring:", layout="wide")
theme.inject_css()

# To add a page, create a module in finagent/dashboard/views with a render() function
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
if not data.is_demo():
    PAGES["Workspace"].append(
        st.Page(strategies.render, title="Strategies", icon=":material/experiment:", url_path="strategies"))

st.logo(str(theme.LOGO), size="large")
st.session_state["stock_page"] = PAGES["Markets"][1]
st.session_state["data_page"] = PAGES["Workspace"][1]
page = st.navigation(PAGES)
ui.follow_browser_history([p for group in PAGES.values() for p in group], page)
with st.sidebar:
    ui.stock_search()
ui.as_of_picker()
st.sidebar.html("<div class='fa-foot'>Built by Phạm Quang Tiến Thành<br>"
                "<a href='https://github.com/Thanhizme/FinAgent'>Code on GitHub</a></div>")
ui.sample_notice()
ui.as_of_notice()
page.run()
