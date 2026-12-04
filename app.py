"""TIX AI shopping assistant floating over a simulated storefront.
Run: streamlit run app.py
Widget placement is controlled by ASSISTANT_SIDE=right|left (default right).
The agent and chat behavior are unchanged; visual styling lives in ui/styles.py.
"""
import logging
import threading

import streamlit as st

from agent.agent import SalesAgent
from ui import styles
from ui.chat import render_chat

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")

st.set_page_config(page_title="TIX", page_icon="🛒", layout="wide")


@st.cache_resource(show_spinner=False)
def get_agent() -> SalesAgent:
    """Warm search data off the UI thread so greetings never block on ONNX."""
    agent = SalesAgent()

    def warm_in_background():
        try:
            agent.warmup(block=True)
        except Exception:
            logging.getLogger("tix.startup").exception("background search warm-up failed")

    threading.Thread(target=warm_in_background, daemon=True, name="tix-index-warmup").start()
    return agent


styles.render_store_page(st)
st.html(styles.FAB_HTML)
agent = get_agent()
# The chat opens immediately. Product searches wait for the startup index if
# necessary; casual turns work instantly without index/LLM calls.
render_chat(agent)
st.html(styles.widget_js(st.session_state.get("tix_trial_anon_id")), unsafe_allow_javascript=True)
