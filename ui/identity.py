"""Best-effort stable anonymous browser identity for Streamlit's trial ledger.

A cookie is shared across Streamlit reconnects / app reruns / ZIP upgrades.
It is NOT an authenticated account: deleting cookies or changing browsers can
create a new anonymous identity. Strict per-person quotas need storefront login.
"""
from __future__ import annotations

import re
import uuid

COOKIE_NAME = "tix_guest_id"
_COOKIE_PATTERN = re.compile(r"^[a-f0-9]{32}$")


def get_trial_identity(st) -> tuple[str, str | None]:
    """(server trial subject, unsigned opaque browser cookie to set, if any)."""
    user = getattr(st, "user", None)
    if user is not None:
        try:
            if user.get("is_logged_in", False):
                subject = user.get("sub") or user.get("email")
                if subject:
                    return "ui:user:" + str(subject), None
        except (AttributeError, TypeError):
            pass
    cookie_id = None
    try:
        cookie_id = st.context.cookies.get(COOKIE_NAME)
    except (AttributeError, TypeError, KeyError, RuntimeError):
        pass
    if isinstance(cookie_id, str) and _COOKIE_PATTERN.fullmatch(cookie_id):
        st.session_state["tix_trial_anon_id"] = cookie_id
        return "ui:browser:" + cookie_id, cookie_id
    session_id = st.session_state.get("tix_trial_anon_id")
    if not isinstance(session_id, str) or not _COOKIE_PATTERN.fullmatch(session_id):
        session_id = uuid.uuid4().hex
        st.session_state["tix_trial_anon_id"] = session_id
    return "ui:browser:" + session_id, session_id
