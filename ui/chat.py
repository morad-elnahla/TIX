"""Chat panel rendering (presentation only). State lives in st.session_state (one Session per browser session);
all conversation and retrieval logic lives in the agent."""
from __future__ import annotations

import html
import logging
import re
import time
from urllib.parse import urlsplit

import streamlit as st

from agent.agent import UnavailableLLM
from agent.render import detect_lang, fmt_price, msg
from agent.state import Session
from tix.schemas import storefront_url
from ui import styles

log = logging.getLogger("tix.ui")
# Starter actions as (icon key, message), in DOM order of the RTL 2x2 grid: first = top-right. The icon is drawn by CSS; the message is
# an ordinary user message: clicking a chip sends it through the SAME agent flow as typing it. Only capabilities TIX really supports
# (browse, budget filter, discounted products, sort=newest); there is no verified best-seller capability.
CHIPS = [("price", "منتجات تحت 300 جنيه"), ("new", "وصل حديثًا"), ("deal", "عروض وخصومات")]
AV_A, AV_U = '<div class="av a"></div>', '<div class="av u"></div>'


def get_session() -> Session:
    from ui.identity import get_trial_identity

    if "tix_session" not in st.session_state:
        st.session_state["tix_session"] = Session()
    sess = st.session_state["tix_session"]
    subject, _ = get_trial_identity(st)
    # Keep the ledger bound to the login/cookie; a new chat resets only memory.
    if not sess.trial_subject:
        sess.trial_subject = subject
    elif sess.trial_subject != subject:
        # Identity changed (e.g. account login): NEVER transfer chat history.
        sess.reset()
        sess.trial_subject = subject
    return sess


def _esc(text: str) -> str:
    """Single-line HTML (blank lines would end the markdown HTML block): newlines -> <br>, indents kept."""
    text = str(text or "")
    lines = []
    for line in html.escape(text).split("\n"):
        indent = len(line) - len(line.lstrip(" "))
        lines.append("&nbsp;" * indent + line.lstrip(" "))
    return "<br>".join(lines)


# Reply-to: the quoted message travels WITH the user's text so TIX knows what it refers to. Stored form: REPLY_MARK + quote + "\n" + text.
REPLY_MARK = "↩ رد على: "
_REPLY_RE = re.compile(r"^↩ رد على: «(.*?)»\n(.*)$", re.S)


def _short(text: str, n: int = 110) -> str:
    t = " ".join(text.split())
    return t if len(t) <= n else t[:n].rstrip() + "…"


def _with_reply(text: str, quote: str | None) -> str:
    return f"{REPLY_MARK}«{_short(quote)}»\n{text}" if quote else text


def _bubble(role: str, text: str) -> str:
    if role == "assistant":
        text = re.sub(r"\[([^\]]+)\]\((?:[^()]|\([^()]*\))*\)", r"\1", str(text or ""))
        text = re.sub(r"<[^>]*>", "", text)
    quote = ""
    hit = _REPLY_RE.match(text)
    if hit:
        quote, text = f'<div class="rq">{_esc(hit.group(1))}</div>', hit.group(2)
    if role == "user":
        return f'<div class="row u">{AV_U}<div class="bubble u">{quote}{_esc(text)}</div></div>'
    return f'<div class="row a"><div class="bubble a">{quote}{_esc(text)}</div>{AV_A}</div>'


def _safe_url(u) -> str:
    if not isinstance(u, str):
        return ""
    try:
        parsed = urlsplit(u.strip())
    except ValueError:
        return ""
    if parsed.scheme.lower() not in {"http", "https"} or not parsed.hostname:
        return ""
    return html.escape(u.strip(), quote=True)


def _cards(products: list[dict], lang: str) -> str:
    """Screenshot-matched shopping cards, backed ONLY by actual catalogue data.

    An entire verified product tile is a normal link; JS also redirects the top
    browser tab to the product detail page (not an iframe or a new tab).
    """
    cur = msg(lang, "currency")
    out = []
    for c in products:
        name = html.escape(str(c.get("name") or ""))
        brand = html.escape(str(c.get("brand") or ""))
        price = html.escape(fmt_price(c.get("price")))
        previous = c.get("price_before")
        old = f'<span class="cs">{html.escape(fmt_price(previous))} {html.escape(cur)}</span>' if previous else ""
        try:
            discount_pct = float(c.get("discount_pct") or 0)
        except (ValueError, TypeError):
            discount_pct = 0
        badge = f'<span class="cd">-{discount_pct:g}%</span>' if discount_pct > 0 else ""
        image_url = _safe_url(c.get("image"))
        pic = (f'<img class="ci" src="{image_url}" alt="{name}" loading="lazy" referrerpolicy="no-referrer">'
               if image_url else '<div class="ci ci-empty" aria-hidden="true">TIX</div>')
        image = f'<div class="cimage">{pic}</div>'
        title = f'<div class="ct" dir="auto" title="{name}">{name}</div>'
        brand_html = f'<div class="cb">{brand}</div>' if brand else ''
        price_html = f'<div class="cp"><b>{price} {html.escape(cur)}</b>{old}</div>'
        url = html.escape(storefront_url(c.get("url"), c.get("id")) or "", quote=True)
        action = 'عرض المنتج <span aria-hidden="true">↗</span>' if url else 'غير متاح'
        content = (f'{badge}{image}{title}{brand_html}{price_html}'
                   f'<span class="cbuy">{action}</span>')
        if url:
            body = f'<a class="cl" href="{url}" data-tix-product-link="1" target="_top" rel="noopener">{content}</a>'
        else:
            body = f'<div class="cl cl-unavailable" aria-disabled="true">{content}</div>'
        try:
            card_id = int(c.get("id"))
        except (TypeError, ValueError):
            card_id = 0
        favorite = (f'<button class="tix-fav" type="button" data-tix-fav="{card_id}"'
                    f' aria-label="حفظ المنتج" aria-pressed="false">♡</button>') if card_id and url else ''
        vid = _safe_url(c.get("video"))
        video = (f'<a class="cv" href="{vid}" target="_blank" rel="noopener noreferrer">▶ فيديو</a>'
                 if vid else '')
        out.append(f'<div class="card">{favorite}{body}{video}</div>')
    return f'<div class="cards">{"".join(out)}</div>'


def _message_html(m: dict, text: str | None = None) -> str:
    if m["role"] == "user":
        return _bubble("user", m["content"])
    if text is not None:  # streaming: text only, cards appear when the answer is complete
        return _bubble("assistant", text)
    cards = _cards(m["products"], detect_lang(m["content"])) if m.get("products") else ""
    return _bubble("assistant", m["content"]) + cards


def _chunks(text: str):
    words = re.split(r"(\s+)", text)  # keep whitespace so the layout is identical while streaming
    for i in range(0, len(words), 6):
        yield "".join(words[i:i + 6])


def _new_conversation() -> None:
    """Clears chat history AND shopping state of THIS session only."""
    get_session().reset()


def _queue_prompt(text: str) -> None:
    st.session_state["queued_prompt"] = text
    st.session_state.pop("reply_to", None)  # suggestions start a new turn, not a quoted reply


def _set_reply(text: str) -> None:
    st.session_state["reply_to"] = text


def _clear_reply() -> None:
    st.session_state.pop("reply_to", None)


def _trial_balance(sess: Session) -> tuple[int, int, bool, bool]:
    """(questions remaining today, daily maximum, locked, readable)."""
    try:
        import config
        from agent.trial import get_trial_store
        limit = max(0, int(config.TRIAL_DAILY_QUESTIONS))
        if not limit or not sess.trial_subject:
            return 0, limit, False, True
        store = get_trial_store(config.TRIAL_DB_PATH, limit, config.TRIAL_DAY_TIMEZONE)
        remaining = store.remaining(sess.trial_subject)
        return remaining, limit, remaining <= 0, True
    except Exception:
        log.exception("daily question balance unavailable")
        return 0, 0, True, False


def _trial_footer(sess: Session) -> str:
    remaining, limit, locked, readable = _trial_balance(sess)
    if not readable:
        return '<div class="tix-trial-footer tix-trial-ended" dir="rtl"><strong>العداد غير متاح مؤقتًا</strong></div>'
    if not limit:
        return '<div class="tix-trial-footer"><span>TIX</span></div>'
    progress = max(0, min(100, round(100 * remaining / limit)))
    if locked:
        line = 'خلصت أسئلتك النهارده · ترجع بكرة أو رقّي باقتك'
    else:
        line = f'{remaining} من {limit} أسئلة متبقية اليوم'
    return ('<div class="tix-trial-footer' + (' tix-trial-ended' if locked else '') + '" dir="rtl">'
            '<span class="tix-trial-brand">TIX</span>'
            '<span class="tix-trial-caption">' + line + '</span>'
            '<span class="tix-trial-progress" role="progressbar" aria-valuemin="0"'
            f' aria-valuemax="{limit}" aria-valuenow="{remaining}">'
            f'<i style="width:{progress}%"></i></span></div>')


def render_chat(agent) -> None:
    sess = get_session()
    queued = st.session_state.pop("queued_prompt", None)
    _, _, locked, _ = _trial_balance(sess)
    if locked:
        queued = None
    with st.container(key="chat_panel"):
        st.html(styles.header_html())
        st.button(":material/edit_square:", key="new_chat", help="\u0645\u062d\u0627\u062f\u062b\u0629 \u062c\u062f\u064a\u062f\u0629", on_click=_new_conversation)
        msgs = st.container(key="chat_msgs", border=False)
        if isinstance(agent.llm, UnavailableLLM):
            st.caption("\u26a0\ufe0f \u062e\u062f\u0645\u0629 \u0627\u0644\u0631\u062f \u063a\u064a\u0631 \u0645\u062a\u0627\u062d\u0629 \u2014 \u0627\u0644\u0634\u0627\u062a \u0634\u063a\u0651\u0627\u0644 \u0628\u0627\u0644\u0648\u0636\u0639 \u0627\u0644\u0645\u062d\u062f\u0648\u062f.")
        with st.container(key="chat_composer"):
            reply_to = st.session_state.get("reply_to")
            if reply_to:
                with st.container(key="chat_replybar"):
                    st.html(f'<div class="rbar"><b>\u0631\u062f \u0639\u0644\u0649</b><span>{_esc(_short(reply_to, 80))}</span></div>')
                    st.button("\u2715", key="reply_cancel", help="\u0625\u0644\u063a\u0627\u0621 \u0627\u0644\u0631\u062f", on_click=_clear_reply)
            typed = st.chat_input("\u0627\u0633\u0623\u0644 \u0639\u0646 \u0645\u0646\u062a\u062c \u0623\u0648 \u0639\u0631\u0636...", key="chat_in", disabled=locked)
            st.html(_trial_footer(sess))
        if typed and reply_to:
            typed = _with_reply(typed, reply_to)
            st.session_state.pop("reply_to", None)
        prompt = typed or queued

    with msgs:
        if not sess.messages and not prompt:
            with st.container(key="chat_welcome"):
                st.html(styles.WELCOME_HTML)
                if not locked:
                    with st.container(key="chat_chips"):
                        for icon, text in CHIPS:
                            st.button(text, key=f"chip_{icon}", on_click=_queue_prompt, args=(text,))
        for i, m in enumerate(sess.messages):
            st.html(_message_html(m))
            hit = _REPLY_RE.match(m["content"])
            side = "u" if m["role"] == "user" else "a"
            st.button("\u21a9 \u0631\u062f", key=f"reply_{side}_{i}", on_click=_set_reply,
                      args=(hit.group(2) if hit else m["content"],))
        if prompt:
            st.html(_bubble("user", prompt))
            slot = st.empty()
            slot.html(styles.TYPING_HTML)
            try:
                agent.run(prompt, sess)
            except Exception:
                log.exception("agent failure")
                answer = msg(detect_lang(prompt), "llm_down")
                sess.messages += [{"role": "user", "content": prompt}, {"role": "assistant", "content": answer}]
            last = sess.messages[-1]
            to_stream = last["content"]
            shown = ""
            for piece in _chunks(to_stream):
                shown += piece
                slot.html(_bubble("assistant", shown + "\u258d"))
                time.sleep(0.008)
            slot.html(_message_html(last))
            st.rerun()
