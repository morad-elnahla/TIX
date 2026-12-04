"""2026-12-04 customer report: visual cards, quota, browser identity, social path."""
from __future__ import annotations

import types

import pytest

from agent.conversation import casual_reply
from agent.trial import FREE_TRIAL_ENDED_AR, TrialStore
from agent.agent import SalesAgent
from agent.state import Session
from ui.identity import get_trial_identity, COOKIE_NAME


def test_greeting_and_hunger_are_instant_without_model_or_catalog(monkeypatch):
    import config
    monkeypatch.setattr(config, 'TRIAL_DAILY_QUESTIONS', 0)

    class Tools:
        class catalog:
            version = 0

    agent = SalesAgent(tools=Tools(), llm=object())
    agent.warmup = lambda *_a, **_k: pytest.fail('must not warm retrieval or call Groq')
    s = Session()
    reply = agent.run('ازيك يا معلم', s)
    assert 'إنت أخبارك إيه' in reply
    assert len(s.messages) == 2 and s.v2_fast_path
    assert s.search_outcome == ''
    assert 'مالحة' in agent.run('أنا جعان', s)
    assert not any(m.get('products') for m in s.messages)
    assert casual_reply('إزيك، عايز سماعة تحت 300 جنيه') is None
    assert casual_reply('عايز هودي رجالي') is None
    assert casual_reply('تمام') is not None


def test_quota_preflight_rejects_eleventh_question_and_stays_locked(tmp_path):
    path = str(tmp_path / 'store.sqlite')
    first = TrialStore(path, daily_limit=10)
    for i in range(10):
        lease = first.reserve('account:7')
        assert lease is not None
        assert first.finish(lease, 100000 if i == 0 else 0, successful=True) == 1
    assert first.is_exhausted('account:7')
    assert first.reserve('account:7') is None
    assert TrialStore(path, 10).reserve('account:7') is None
    assert first.status('account:7') == (10, 10)


def test_browser_cookie_identity_survives_reconnect_and_chat_restart():
    class Guest:
        def __init__(self, cookie=None):
            self.session_state = {}
            self.user = {'is_logged_in': False}
            self.context = types.SimpleNamespace(cookies={COOKIE_NAME: cookie} if cookie else {})

    guest1 = Guest()
    sub1, issued = get_trial_identity(guest1)
    assert issued and sub1 == 'ui:browser:' + issued
    s = Session(trial_subject=sub1)
    s.reset()
    assert s.trial_subject == sub1
    guest2 = Guest(issued)
    sub2, _ = get_trial_identity(guest2)
    assert sub1 == sub2
    guest3 = Guest('not-a-valid-uuid')
    sub3, _ = get_trial_identity(guest3)
    assert sub3 != sub1
    signed = Guest()
    signed.user = {'is_logged_in': True, 'sub': 'user-123'}
    assert get_trial_identity(signed) == ('ui:user:user-123', None)


def test_html_product_cards_link_entire_tile_to_real_tix_page(monkeypatch):
    from ui import chat
    card = {
        'id': 1350, 'name': 'Test <TIX>', 'brand':'Brand', 'price':1200.0,
        'price_before':1500.0,'discount_pct':20,'image':'https://cdn.example.org/img.jpg',
        'url':'https://tix-eg.com/product/1350/test',
    }
    html = chat._cards([card], 'ar')
    assert 'target="_top"' in html and 'data-tix-product-link="1"' in html
    assert 'href="https://tix-eg.com/product/1350/test"' in html
    assert 'عرض المنتج' in html and 'class="cimage"' in html
    assert 'class="tix-fav"' in html
    assert 'Test &lt;TIX&gt;' in html
    bad = dict(card, url='https://evil.example.com/product/1350')
    assert 'href="https://evil.example.com' not in chat._cards([bad], 'ar')
    assert 'cl-unavailable' in chat._cards([bad], 'ar')


def test_reference_styling_uses_tix_brand_and_real_browser_navigation():
    from ui import styles
    assert 'data:image/webp;base64' in styles.WELCOME_HTML
    assert 'أهلًا بك في' in styles.WELCOME_HTML
    assert 'grid-template-columns: repeat(3,minmax(0,1fr))' in styles.CSS
    assert 'width: 525px !important' in styles.CSS
    assert '--tix-window-red' in styles.CSS
    assert "productLink.target = window === window.parent ? '_self' : '_blank'" in styles.WIDGET_JS
    assert "location.assign" not in styles.WIDGET_JS  # Allow native target="_top" navigation
    assert "#tix-expand" in styles.WIDGET_JS
    assert "d.cookie" in styles.widget_js('a'*32)
    assert 'tix_guest_id=' in styles.widget_js('a'*32)
    assert 'secret' not in styles.widget_js('a'*32)


def test_cards_require_an_explicit_api_storefront_link():
    from agent.render import card
    from tix.schemas import Product
    raw = {"id": 42, "slug": "shirt", "price_after": 80, "price_before": 100}
    assert card(Product.from_raw(raw))["url"] is None
    for link in ("javascript:bad()", "/", "/product/41", "/product/42/..", "//other.example/product/42"):
        assert card(Product.from_raw(dict(raw, url=link)))["url"] is None
    product = card(Product.from_raw(dict(raw, product_url="/product/42/shirt")))
    assert product["url"] == "https://tix-eg.com/product/42/shirt"
    assert product["discount_pct"] == 20
