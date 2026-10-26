"""Adversarial retrieval and stale-fallback regressions; no live services."""
import pytest

from agent.agent import SalesAgent
from agent.llm import LLMError
from agent.state import Session
from agent.tools import TixTools
from tests.fakes import FakeClient, ScriptedLLM, call, page, prod, say, show
from tix.catalog import Catalog
from tix.client import TixAPIError


SHELF = (15, "الموبايلات والتابلت وإكسسواراتها")
ROOT = (1, "الإلكترونيات")
PRODUCTS = [
    prod(1, "هاتف اقتصادي", 4500, sub=SHELF, cat=ROOT, subsubcategories=[{"id": 1, "name": "موبايلات"}]),
    prod(2, "كابل صوت", 25, sub=SHELF, cat=ROOT, subsubcategories=[{"id": 2, "name": "شواحن وكابلات"}]),
    prod(3, "حامل موبايل", 95, sub=SHELF, cat=ROOT, subsubcategories=[{"id": 3, "name": "حوامل الموبايل والايباد"}]),
    prod(4, "هاتف أغلى", 6500, sub=SHELF, cat=ROOT, subsubcategories=[{"id": 1, "name": "موبايلات"}]),
]


class NoisySearch(FakeClient):
    def search(self, q):
        self._chk("search", q, search=True)
        return page(self.catalog)  # server ignores query, price and category


def ids(session):
    return [p["id"] for p in session.messages[-1].get("products", [])]


def test_exact_reported_mixed_shelf_does_not_prove_child_type():
    t = TixTools(NoisySearch(PRODUCTS))
    s = Session(user_text="عايز موبايل تحت 5000 جنيه")
    r = t.run("search_products", {"queries": ["موبايل", "هاتف ذكي"],
              "category": "الموبايلات والتابلت وإكسسواراتها > موبايلات", "max_price": 5000}, s)
    assert [p["id"] for p in r["products"]] == [1]
    assert s.found[1]


def test_missing_child_never_resolves_to_an_ancestor_word():
    cat = Catalog(FakeClient(PRODUCTS[1:3]))
    cat.load()
    assert not cat.path_matches("الموبايلات والتابلت وإكسسواراتها > موبايلات")
    assert not cat.path_matches("موبايلات")


def test_unknown_category_retry_and_provider_failure_never_show_accessories():
    s = Session()
    llm = ScriptedLLM(call("search_products", queries=["موبايل"], category="هواتف غير موجودة", max_price=5000),
                      call("search_products", queries=["موبايل"], category="الإلكترونيات", max_price=5000))
    agent = SalesAgent(TixTools(NoisySearch(PRODUCTS[1:3])), llm)
    agent.run("عايز موبايل تحت 5000 جنيه", s)
    assert ids(s) == [] and s.search_outcome == "empty"


@pytest.mark.parametrize("noun,accessory", [("camera", "camera bag"), ("laptop", "laptop stand"),
                                           ("printer", "printer cable"), ("coffee", "coffee grinder")])
def test_product_kind_is_not_a_compatibility_or_parent_match(noun, accessory):
    catalog = [prod(1, noun, 900, sub=(1, noun), cat=(1, "Department")),
               prod(2, accessory, 50, sub=(2, "Accessories"), cat=(1, "Department"),
                    subsubcategories=[{"id": 2, "name": "Accessories"}])]
    t, s = TixTools(NoisySearch(catalog)), Session(user_text=f"show me {noun}")
    r = t.run("search_products", {"queries": [noun], "product_types": [noun],
                                    "category": "Department", "max_price": 100}, s)
    assert r["products"] == []
    assert s.found is None


def test_accessories_are_valid_when_the_customer_requests_them():
    t, s = TixTools(NoisySearch(PRODUCTS)), Session(user_text="عايز كابل للموبايل")
    r = t.run("search_products", {"queries": ["كابل"], "product_types": ["كابل", "cable"],
                                    "category": "الإلكترونيات", "max_price": 100}, s)
    assert [p["id"] for p in r["products"]] == [2]


@pytest.mark.parametrize("bad", [{"queries": ["nothing"]}, {"queries": ["x"], "category": "imaginary"}, {}])
def test_every_new_search_invalidates_previous_fallback_evidence(bad):
    t, s = TixTools(FakeClient(PRODUCTS)), Session()
    assert t.run("search_products", {"queries": ["موبايل"], "max_price": 5000}, s)["total"]
    t.run("search_products", bad, s)
    assert s.found is None and not s.search_eligible
    a = SalesAgent(t, ScriptedLLM())
    a._fallback(s, "ar", "down")
    assert not s.pending_cards


def test_transient_search_failure_is_not_reported_as_absence():
    t, s = TixTools(FakeClient(PRODUCTS, search_fail=True)), Session(user_text="عايز كاميرا")
    a = SalesAgent(t, ScriptedLLM(call("search_products", queries=["camera"], product_types=["camera"]),
                                say("No cameras in the store")))
    answer = a.run("عايز كاميرا", s)
    assert s.search_outcome == "uncertain" and s.degraded
    assert "مش قادر أتحقق" in answer and ids(s) == []


def test_seen_product_ids_cannot_bypass_a_later_search_budget():
    s = Session()
    a = SalesAgent(TixTools(NoisySearch(PRODUCTS)), ScriptedLLM(
        call("search_products", queries=["موبايل"], product_types=["موبايل"], max_price=5000), show("تمام", 1),
        call("search_products", queries=["موبايل"], product_types=["موبايل"], max_price=100), show("تمام", 1)))
    a.run("عايز موبايل", s)
    assert ids(s) == [1]
    a.run("الأرخص تحت 100", s)
    assert ids(s) == []


def test_type_survives_followup_then_changes_on_a_new_topic():
    catalog = PRODUCTS + [prod(5, "كاميرا رقمية", 300, sub=(5, "كاميرات"), cat=ROOT)]
    a, s = SalesAgent(TixTools(NoisySearch(catalog)), ScriptedLLM(
        call("search_products", queries=["موبايل"], max_price=5000), show("تمام", 1),
        call("search_products", category="الإلكترونيات", max_price=100), say("تمام"),
        call("search_products", queries=["كاميرا"], product_types=["كاميرا"], max_price=500), show("تمام", 5))), Session()
    a.run("وريني موبايل", s)
    a.run("الأرخص تحت 100", s)
    assert ids(s) == [] and s.last_search["product_types"] == ["موبايلات"]
    a.run("سيبك من الموبايل وريني كاميرا", s)
    assert ids(s) == [5]


def test_cli_uses_the_same_search_guard(capsys):
    from chat_cli import say as cli_say
    s = Session()
    agent = SalesAgent(TixTools(NoisySearch(PRODUCTS)), ScriptedLLM(
        call("search_products", queries=["موبايل"], product_types=["موبايل"], max_price=100), show("تمام", 2)))
    cli_say(agent, s, "عايز موبايل تحت 100 جنيه")
    assert ids(s) == []
    assert "كابل صوت" not in capsys.readouterr().out


@pytest.mark.parametrize("kind,misfiled", [("phone", "RGB ring light with stand"),
                                         ("printer", "Replacement ink cartridge"),
                                         ("laptop", "Protective carrying bag")])
def test_misfiled_products_need_semantic_acceptance_before_fallback(kind, misfiled):
    class RejectingLLM(ScriptedLLM):
        def verify_products(self, request, candidates, history):
            assert candidates[0]["name"] == misfiled
            assert request == f"show me a {kind}"
            return {"accepted_ids": [], "uncertain_ids": []}

    t = TixTools(NoisySearch([prod(90, misfiled, 100, sub=(1, kind), cat=(2, "Store"))]))
    s = Session()
    a = SalesAgent(t, RejectingLLM(call("search_products", queries=[kind], product_types=[kind], max_price=5000)))
    a.run(f"show me a {kind}", s)  # subsequent model request fails; rejected candidate must not survive
    assert ids(s) == [] and s.search_outcome == "empty" and 90 not in s.seen


def test_verification_outage_cannot_expose_unverified_candidates_in_this_or_next_turn():
    class UnavailableVerifier(ScriptedLLM):
        def verify_products(self, *args):
            raise LLMError("verification provider failed")
    a = SalesAgent(TixTools(NoisySearch(PRODUCTS)), UnavailableVerifier(
        call("search_products", queries=["موبايل"], product_types=["موبايل"], max_price=5000),
        show("تمام", 1), show("تمام", 1)))
    s = Session()
    a.run("عايز موبايل", s)
    assert s.degraded and not ids(s) and 1 not in s.seen
    a.run("وريني", s)
    assert not ids(s)


@pytest.mark.parametrize("content", ['not json', '{}', '{"accepted_ids":[999],"uncertain_ids":[]}',
                                    '{"accepted_ids":[true],"uncertain_ids":[]}',
                                    '{"accepted_ids":[1],"uncertain_ids":[1]}'])
def test_semantic_verdict_schema_fails_closed(content):
    from agent.verification import verify
    with pytest.raises(LLMError):
        verify(ScriptedLLM(say(content)), "a phone", [{"id": 1, "name": "ring light"}], [])


def test_real_groq_adapter_uses_separate_json_verification_call():
    from tests.test_llm import llm, resp
    g, sdk, _ = llm(resp('{"accepted_ids":[],"uncertain_ids":[]}'))
    assert g.verify_products("phone", [{"id": 1, "name": "light", "path": "phones"}], []) == {
        "accepted_ids": [], "uncertain_ids": []}
    sent = sdk.kwargs[0]
    assert "tools" not in sent and "misfile" in sent["messages"][0]["content"]


def test_partial_verified_results_have_an_explicit_freshness_caveat():
    a = SalesAgent(TixTools(FakeClient(PRODUCTS, search_fail=True)), ScriptedLLM(
        call("search_products", queries=["موبايل"], product_types=["موبايل"], max_price=5000), show("تمام", 1)))
    s = Session()
    a.run("عايز موبايل", s)
    assert ids(s) == [1] and s.degraded and "محدثين" in s.messages[-1]["content"]


def test_live_product_scoring_does_not_reuse_stale_text_for_same_id():
    from tix.schemas import Product
    cat = Catalog(FakeClient([prod(1, "red shirt", 100)]))
    cat.load()
    assert cat.score(["red"], Product.from_raw(prod(1, "blue shirt", 100))) == 0


def test_legacy_memory_cannot_replay_a_misfiled_item_without_verification():
    from tix.schemas import Product
    class Rejecting(ScriptedLLM):
        def verify_products(self, *args):
            return {"accepted_ids": [], "uncertain_ids": []}
    s = Session(messages=[{"role": "user", "content": "show me a phone"},
                          {"role": "assistant", "content": "Found"}])
    s.remember([Product.from_raw(prod(99, "Ring light", 100, sub=(1, "phones")))])
    a = SalesAgent(TixTools(FakeClient()), Rejecting(show("Here", 99)))
    a.run("show it again", s)
    assert ids(s) == [] and 99 not in s.seen
