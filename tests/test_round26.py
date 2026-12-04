from __future__ import annotations

import types
from datetime import date

import pytest
import numpy as np

import config
from agent.llm import GroqLLM, RateLimited
from agent.understand import PROMPT, BROWSE_EXAMPLES, QuerySpec, _chat_for_stage, understand
from agent.respond import respond
from agent.orchestrator import _merge_followup_spec
from agent.agent import SalesAgent
from agent.state import Session
from agent.tools import TixTools
from tests.fakes import FakeClient, prod
from tix.index import CatalogIndex


class HttpError(Exception):
    def __init__(self, status, headers=None, text="rate limited"):
        super().__init__(text)
        self.status_code = status
        self.response = types.SimpleNamespace(headers=headers or {})


def result(text="ok"):
    message = types.SimpleNamespace(content=text, tool_calls=None)
    return types.SimpleNamespace(choices=[types.SimpleNamespace(message=message, finish_reason="stop")])


class Transport:
    def __init__(self, *outcomes):
        self.outcomes = list(outcomes)
        self.calls = []
        self.chat = types.SimpleNamespace(completions=types.SimpleNamespace(create=self.create))

    def create(self, **kwargs):
        self.calls.append(kwargs)
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


class FakeClock:
    def __init__(self):
        self.now_value = 1000.0
        self.sleeps = []

    def now(self):
        return self.now_value

    def sleep(self, seconds):
        self.sleeps.append(seconds)
        self.now_value += seconds


def test_primary_model_429_fails_over_same_model_to_key2(monkeypatch):
    model = "openai/gpt-oss-120b"
    monkeypatch.setattr(config, "RESPOND_MODELS", [model])
    clock = FakeClock()
    key1 = Transport(HttpError(429, {"retry-after": "30"}))
    key2 = Transport(result())
    llm = GroqLLM(clients={"key1": key1, "key2": key2}, sleep=clock.sleep, clock=clock.now)
    assert llm.chat([], stage="respond")["content"] == "ok"
    assert [call["model"] for call in key1.calls + key2.calls] == [model, model]
    assert clock.sleeps == []


def test_two_keys_limited_on_primary_model_fall_to_qwen_third_lane(monkeypatch):
    primary, qwen = "openai/gpt-oss-120b", "qwen/qwen3.8-27b"
    monkeypatch.setattr(config, "RESPOND_MODELS", [primary, qwen])
    clock = FakeClock()
    key1 = Transport(HttpError(429, {"retry-after": "40"}), result())
    key2 = Transport(HttpError(429, {"retry-after": "40"}))
    llm = GroqLLM(clients={"key1": key1, "key2": key2}, sleep=clock.sleep, clock=clock.now)
    assert llm.chat([], stage="respond")["content"] == "ok"
    assert [call["model"] for call in key1.calls] == [primary, qwen]
    assert [call["model"] for call in key2.calls] == [primary]
    assert key1.calls[1]["reasoning_effort"] == "none"
    assert key1.calls[1]["response_format"]["type"] == "json_schema"
    assert key1.calls[1]["max_tokens"] <= 16384


def test_all_lanes_limited_returns_rate_limited_without_retry_storm(monkeypatch):
    monkeypatch.setattr(config, "RESPOND_MODELS", ["openai/gpt-oss-120b"])
    clock = FakeClock()
    key1 = Transport(HttpError(429, {"retry-after": "60"}))
    key2 = Transport(HttpError(429, {"retry-after": "60"}))
    llm = GroqLLM(clients={"key1": key1, "key2": key2}, sleep=clock.sleep, clock=clock.now)
    with pytest.raises(RateLimited):
        llm.chat([], stage="respond")
    assert len(key1.calls) + len(key2.calls) == 2
    assert clock.sleeps == []


def test_lane_cooldown_expires_and_retry_after_is_per_key(monkeypatch):
    model = "openai/gpt-oss-120b"
    monkeypatch.setattr(config, "RESPOND_MODELS", [model])
    clock = FakeClock()
    key1 = Transport(HttpError(429, {"retry-after": "20"}), result())
    key2 = Transport(result(), result())
    llm = GroqLLM(clients={"key1": key1, "key2": key2}, sleep=clock.sleep, clock=clock.now)
    llm.chat([], stage="respond")
    llm.chat([], stage="respond")
    assert len(key1.calls) == 1 and len(key2.calls) == 2
    clock.now_value += 21
    llm.chat([], stage="respond")
    assert len(key1.calls) == 2


def test_qwen_model_table_uses_instruct_json_schema_and_completion_limit(monkeypatch):
    qwen = "qwen/qwen3.8-27b"
    monkeypatch.setattr(config, "RESPOND_MODELS", [qwen])
    sdk = Transport(result())
    llm = GroqLLM(client=sdk)
    llm.chat([], stage="respond")
    call = sdk.calls[0]
    assert call["reasoning_effort"] == "none"
    assert call["response_format"]["type"] == "json_schema"
    assert 0 < call["max_tokens"] <= 16384


def test_gpt_oss_stage_effort_is_configurable_and_qwen_is_third_fallback():
    assert config.RESPOND_MODELS[-1] == "qwen/qwen3.8-27b"
    assert config.MODEL_PARAMS["openai/gpt-oss-120b"]["reasoning_effort"] == "low"
    assert config.MODEL_PARAMS["openai/gpt-oss-20b"]["reasoning_effort"] == "low"
    assert set(config.MODEL_PARAMS["openai/gpt-oss-120b"]["reasoning_effort"] for _ in [0]) == {"low"}
    assert config.UNDERSTAND_REASONING_EFFORT in {"low", "medium", "high"}
    assert config.RESPOND_REASONING_EFFORT in {"low", "medium", "high"}


def test_understand_prompt_covers_grocery_budget_followups_and_tone():
    assert "جعان" in PROMPT and "السوبر ماركت" in PROMPT
    assert "700" in PROMPT and "يعني عندكو" in PROMPT
    assert "هو انت غبي" in PROMPT and "calm" in PROMPT
    assert "انا جعان" in BROWSE_EXAMPLES


def test_stage_wrapper_passes_model_table_parameters_to_stub(monkeypatch):
    class StageStub:
        supports_stage_models = True
        def __init__(self):
            self.kwargs = None
        def chat(self, messages, tools=None, **kwargs):
            self.kwargs = kwargs
            return {"content": "{}"}

    stub = StageStub()
    monkeypatch.setattr(config, "RESPOND_REASONING_EFFORT", "high")
    _chat_for_stage(stub, [], "respond")
    assert stub.kwargs["stage"] == "respond"
    assert stub.kwargs["reasoning_effort"] == "high"
    assert stub.kwargs["response_format"] == config.MODEL_PARAMS[config.RESPOND_MODELS[0]]["response_format"]


class ScriptedLLM:
    def __init__(self, *outputs):
        self.outputs = list(outputs)
        self.calls = []

    def chat(self, messages, tools=None):
        self.calls.append(messages)
        return {"content": self.outputs.pop(0)}


def test_stub_understand_and_response_for_hunger_and_insult_are_offline():
    hungry = ScriptedLLM('{"intent":"search","kinds":["أكل","سناكس","مشروبات"]}')
    spec = understand(hungry, "انا جعان", [])
    assert spec.intent == "search" and spec.kinds[0] == "أكل"

    rude = ScriptedLLM('{"intent":"chat","kinds":[]}')
    chat_spec = understand(rude, "هو انت غبي", [])
    responder = ScriptedLLM('{"match":"none","yes":[],"maybe":[],"reply":"ولا يهمك، أنا هنا أساعدك. تحب أساعدك في إيه؟"}')
    answer = respond(responder, chat_spec, [], [], "هو انت غبي")
    assert chat_spec.intent == "chat"
    assert "أساعدك" in answer["reply"] and answer["show_ids"] == []


def test_stub_followup_refinement_keeps_hoodie_and_sets_maximum_price():
    prior = QuerySpec(intent="search", kinds=["هودي"], max_price=None)
    parsed = QuerySpec(intent="more", kinds=[], max_price=700)
    merged = _merge_followup_spec(prior, parsed)
    assert merged.intent == "more" and merged.kinds == ["هودي"] and merged.max_price == 700


def test_eight_round26_behaviour_cases_are_reviewed_and_not_live_only():
    import json
    from pathlib import Path

    cases = json.loads(Path("eval/cases.yaml").read_text(encoding="utf-8"))
    selected = [case for case in cases if case["id"].startswith("round26-")]
    assert len(selected) == 8
    assert all(case.get("reviewed") and case.get("review_status") == "approved" for case in selected)
    assert not any(case.get("live_only") for case in selected)


def test_local_daily_budget_is_distinct_from_provider_rate_limit(monkeypatch, caplog):
    class Catalog:
        ready = False
        products = []
        version = 0

    class Tools:
        catalog = Catalog()
        client = None
        def warmup(self, block=False):
            return None

    monkeypatch.setattr(config, "SESSION_DAILY_TOKEN_BUDGET", 10)
    caplog.set_level("WARNING", logger="tix.agent")
    session = Session(daily_token_date=date.today().isoformat(), daily_token_count=10)
    reply = SalesAgent(tools=Tools(), llm=object()).run("نكمل؟", session)
    assert "ميزانية الاستخدام اليومية للتطبيق" in reply
    assert session.search_reason == "daily_token_budget"
    assert "reason=application_daily_token_budget" in caplog.text


def test_runner_entrypoint_budget_refinement_keeps_hoodie_and_shows_nearest_price(monkeypatch, tmp_path):
    import tix.index as index_module

    class FastEmbedder:
        def embed(self, texts):
            return np.tile(np.asarray([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32), (len(texts), 1))
        def query_embed(self, texts):
            return self.embed(texts)

    monkeypatch.setattr(config, "EMBEDDER", "fastembed")
    monkeypatch.setattr(index_module, "_TEXT_CACHE_PATH", tmp_path / "texts.json")
    monkeypatch.setattr(index_module, "_EMBEDDING_CACHE_PATH", tmp_path / "embeddings.sqlite3")

    def fast_embeddings(index):
        index.embedding_backend = FastEmbedder()
        index.embedding_backend_type = "fastembed"
        vectors = index._cached_product_embeddings()
        index.embeddings = np.asarray(vectors, dtype=np.float32)
        index.embedding_dimension = index.embeddings.shape[1]

    monkeypatch.setattr(CatalogIndex, "_encode_documents", lambda self, texts: FastEmbedder().embed(texts))
    monkeypatch.setattr(CatalogIndex, "_try_embeddings", fast_embeddings)
    rows = [
        prod(11, "هودي رجالي بسوستة", 850, sub=(80, "هوديز"), cat=(8, "ملابس رجالي")),
        prod(12, "تيشيرت رجالي", 450, sub=(81, "تيشيرتات"), cat=(8, "ملابس رجالي")),
        prod(13, "شاحن USB سريع", 250, sub=(82, "شواحن"), cat=(9, "الإلكترونيات")),
        prod(14, "طقم حريمي قطعتين", 1450, sub=(83, "أطقم"), cat=(10, "ملابس نسائية")),
    ]
    llm = ScriptedLLM(
        '{"intent":"search","kinds":["هودي"]}',
        '{"match":"exact","yes":[11],"maybe":[],"reply":"لقيتلك هودي مناسب."}',
        '{"intent":"more","kinds":["هودي"],"max_price":700}',
        '{"match":"none","yes":[],"maybe":[],"reply":"مش متوفر."}',
        '{"match":"alternatives","yes":[11],"maybe":[],"reply":"مش متوفر."}',
    )
    agent = SalesAgent(TixTools(client=FakeClient(rows)), llm=llm)
    assert agent.warmup(block=True)
    session = Session()
    agent.run("هودي", session)
    reply = agent.run("لا عايز اقل من 700 جنيه", session)
    assert "أرخص المتاح 850 جنيه" in reply
    assert [card["id"] for card in session.messages[-1]["products"]] == [11]
    assert session.v2_query_spec["kinds"] == ["هودي"]
    # "اقل من" excludes exactly 700, so the numeric retrieval bound is
    # the closest representable float below 700 (not 700 inclusive).
    assert 699 < session.v2_query_spec["max_price"] < 700
