"""Direct regression tests for the customer conversation shared in production QA."""
from __future__ import annotations

import math

from agent.followup_context import (latest_list_ids, product_fits_apparel,
                                    refine_spec_from_context, requested_list_position,
                                    stated_price_bounds)
from agent.orchestrator import V2Orchestrator
from agent.state import Session
from agent.understand import QuerySpec
from tix.schemas import Product


def test_arabic_above_under_and_between_are_strict_where_requested():
    low, high = stated_price_bounds("عايز لبس شتوي رجالي فوق 1000 جنيه")
    assert 1000 < low < 1001 and high is None
    assert stated_price_bounds("خلي الميزانية من 500 لـ 900 جنيه") == (500, 900)
    lo, hi = stated_price_bounds("عايز اقل من 700 جنيه")
    assert lo is None and 699 < hi < 700


def test_womens_followup_retains_winter_clothing_and_original_price():
    prior = QuerySpec(intent="search", kinds=["لبس شتوي رجالي"], audience="men",
                      min_price=math.nextafter(1000, math.inf))
    parsed = QuerySpec(intent="search", kinds=[], audience="women")
    changed = refine_spec_from_context("طب وريني الحريمي بنفس الميزانية", parsed, prior)
    assert changed.intent == "search"
    assert changed.kinds and "حريمي" in changed.kinds[0] and "شتوي" in changed.kinds[0]
    assert "رجالي" not in changed.kinds[0]
    assert changed.audience == "women" and changed.min_price == prior.min_price
    assert changed.max_price is None
    new_price = refine_spec_from_context("طب خلي الميزانية من 500 لـ 900 جنيه",
                                         QuerySpec(intent="more", kinds=[]), changed)
    assert new_price.intent == "search"
    assert (new_price.min_price, new_price.max_price) == (500, 900)
    assert new_price.audience == "women"
    assert "حريمي" in new_price.kinds[0]


def test_shoes_and_handbags_cannot_pass_clothing_type_gate():
    spec = QuerySpec(kinds=["لبس شتوي رجالي"], audience="men")
    assert not product_fits_apparel(Product(id=1, name="لوفر رجالي بني", price=1100,
                                            category="احذية رجالي"), spec)
    assert not product_fits_apparel(Product(id=2, name="شنطة حريمي", price=600,
                                            category="شنط حريمي"), spec)
    assert product_fits_apparel(Product(id=3, name="هودي رجالي بسوستة", price=1200,
                                        category="ملابس رجالي"), spec)
    women = QuerySpec(kinds=["ملابس نسائية"], audience="women")
    assert product_fits_apparel(Product(id=4, name="طقم حريمي", category="ملابس نسائية",
                                        audience="women", price=1450), women)


def test_numbered_card_details_use_last_user_visible_list_even_after_correction():
    previous = [Product(id=11, name="فستان حريمي", price=500),
                Product(id=12, name="قميص حريمي أزرق", price=500)]
    session = Session(last_product_list_ids=[11, 12], seen={p.id: p for p in previous})
    ordinal = requested_list_position("وريني رقم 2 بتفاصيله", session)
    assert requested_list_position("رقم 2", session) == 2
    assert requested_list_position("هات تفاصيل المنتج التاني", session) == 2
    assert ordinal == 2 and latest_list_ids(session) == [11, 12]
    reply = V2Orchestrator._answer_list_reference("وريني رقم 2 بتفاصيله", session, ordinal, previous)
    assert "قميص حريمي أزرق" in reply and "500" in reply
    assert session.messages[-1]["shown_ids"] == [12]
    assert latest_list_ids(session) == [11, 12]
    assert requested_list_position("يبني اقصد ف الملابس", session) == 2
    # Never reinterpret 2 as an arbitrary catalog product ID.
    assert 2 not in latest_list_ids(session)


def test_welcome_new_arrivals_returns_newest_cards_without_model_or_index(monkeypatch):
    import config
    from agent.agent import SalesAgent
    from agent.tools import TixTools
    from tests.fakes import FakeClient

    rows = [{"id": i, "name": name, "price_after": 99} for i, name in
            [(7, "قميص"), (12, "test product"), (9, "جاكيت"), (4, "فستان")]]
    monkeypatch.setattr(config, "MAX_CARDS", 2)
    agent = SalesAgent(TixTools(FakeClient(rows)), llm=object())
    session = Session()
    agent.run("وصل حديثًا", session)
    assert [card["id"] for card in session.messages[-1]["products"]] == [9, 7]
    assert session.last_product_list_ids == [9, 7]
    assert agent._v2 is None


def test_recommendation_turn_keeps_single_outfit_and_budget(monkeypatch, tmp_path):
    from tests.test_startup_readiness import _install_fast_embeddings
    from agent.agent import SalesAgent
    from agent.tools import TixTools
    from tests.fakes import FakeClient

    _install_fast_embeddings(monkeypatch, tmp_path)
    outfit = {"id": 12, "name": "طقم حريمي قطعتين قميص بأكمام طويلة وفستان جينز",
              "category": "ملابس حريمي", "price": 1450}
    session = Session(last_product_list_ids=[12], v2_query_spec={
        "intent": "search", "kinds": ["ملابس شتوي"], "audience": "women",
        "min_price": math.nextafter(1000, math.inf)})
    agent = SalesAgent(TixTools(FakeClient([outfit])), llm=object())
    for question in ("هل بترشحهولي", "يبني لا بقولك هلي بترشحلي الطقم ده", "قولي لي ممكن اشتريه"):
        reply = agent.run(question, session)
        assert outfit["name"] in reply and "1,450" in reply and "نطاق السعر" in reply
        assert session.messages[-1]["shown_ids"] == [12]
        assert session.v2_query_spec["min_price"] > 1000


def test_ambiguous_buying_question_and_outfit_category():
    session = Session(last_product_list_ids=[11, 12])
    reply = V2Orchestrator._answer_list_reference("اشتريه؟", session, None, [], advice=True)
    assert "أنهي منتج" in reply and "products" not in session.messages[-1]
    spec = refine_spec_from_context("طقم بناتي فوق الالف", QuerySpec(kinds=["طقم"]), None)
    assert spec.min_price > 1000 and spec.audience == "women"
    assert not product_fits_apparel(Product(1, "طقم كيبورد وماوس", 1500, category="إلكترونيات"), spec)
    assert not product_fits_apparel(Product(2, "طقم عناية", 1600), spec)
