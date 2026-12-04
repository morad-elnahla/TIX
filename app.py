"""TIX AI shopping assistant floating over a simulated storefront.
Run: streamlit run app.py
Widget placement is controlled by ASSISTANT_SIDE=right|left (default right).
The agent and chat behavior are unchanged; visual styling lives in ui/styles.py.
"""
import logging

import streamlit as st

from agent.agent import SalesAgent
from ui import styles
from ui.chat import render_chat

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")

st.set_page_config(page_title="TIX", page_icon="🛒", layout="wide")


@st.cache_resource(show_spinner=False)
def get_agent() -> SalesAgent:
    """Share the agent and its catalog of API products enriched with storefront links."""
    return SalesAgent()


styles.render_store_page(st)
st.html(styles.FAB_HTML)
agent = get_agent()
render_chat(agent)
st.html(styles.widget_js(st.session_state.get("tix_trial_anon_id")), unsafe_allow_javascript=True)
