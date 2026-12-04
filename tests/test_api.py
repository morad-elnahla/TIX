import time

import pytest
from fastapi.testclient import TestClient

import config
from agent.agent import SalesAgent
from agent.state import Session
from agent.tools import TixTools
from api import create_app
from tests.fakes import FakeClient


class StubLLM:
    def __init__(self, content="اتفضل."):
        self.content = content
        self.calls = 0

    def chat(self, messages, tools=None):
        self.calls += 1
        return {"content": self.content, "tool_calls": []}


class StubAgent:
    def __init__(self):
        self.llm = StubLLM("<b>أهلاً</b> [لينك](javascript:alert(1))")

    def warmup(self, block=True):
        return None

    def run(self, message, session):
        result = self.llm.chat([{"role": "user", "content": message}])
        session.messages.extend([
            {"role": "user", "content": message},
            {"role": "assistant", "content": result["content"], "products": [
                {"id": 17, "name": "هودي <script>bad()</script>", "price": 850,
                 "url": "https://tix-eg.com/product/17", "image": "javascript:bad()"},
                {"id": 18, "name": "unsafe link", "price": 10,
                 "url": "javascript:bad()", "image": "https://img.example/18.jpg"},
            ]},
        ])
        session.v2_response_absent = False
        session.search_outcome = "matches"
        return result["content"]


@pytest.fixture
def stub_client(monkeypatch):
    agent = StubAgent()
    app = create_app(agent_factory=lambda: agent, api_key="test-api-key",
                     allowed_origins=["https://client.example"])
    with TestClient(app) as client:
        yield client, app, agent


def test_chat_endpoint_uses_stub_llm_and_returns_sanitized_cards(stub_client):
    client, _, agent = stub_client
    response = client.post("/chat", headers={"X-API-Key": "test-api-key"},
                           json={"session_id": "s-1", "message": "عايز هودي"})
    assert response.status_code == 200
    payload = response.json()
    assert payload == {
        "reply": "أهلاً لينك",
        "absent": False,
        "cards": [
            {"id": 17, "name": "هودي", "price": 850, "url": "https://tix-eg.com/product/17", "image": None},
            {"id": 18, "name": "unsafe link", "price": 10, "url": None,
             "image": "https://img.example/18.jpg"},
        ],
    }
    assert agent.llm.calls == 1


def test_chat_endpoint_rejects_missing_or_wrong_api_key(stub_client):
    client, _, _ = stub_client
    payload = {"session_id": "s-1", "message": "hello"}
    assert client.post("/chat", json=payload).status_code == 401
    assert client.post("/chat", headers={"X-API-Key": "wrong"}, json=payload).status_code == 401


def test_chat_endpoint_rejects_oversized_message(stub_client):
    client, _, agent = stub_client
    response = client.post("/chat", headers={"X-API-Key": "test-api-key"},
                           json={"session_id": "s-long", "message": "x" * 501})
    assert response.status_code == 413
    assert agent.llm.calls == 0


def test_chat_endpoint_reuses_salesagent_session_message_limit(monkeypatch):
    monkeypatch.setattr(config, "SESSION_MESSAGE_LIMIT", 1)
    llm = StubLLM()
    agent = SalesAgent(TixTools(FakeClient.from_real_fixture()), llm)
    # The request reaches the existing SalesAgent limit before the v2 model/tools.
    agent.warmup = lambda block=True: None
    monkeypatch.setattr(SalesAgent, "ready", property(lambda self: True))
    app = create_app(agent_factory=lambda: agent, api_key="test-api-key")
    with TestClient(app) as client:
        entry = app.state.sessions.get("limited-session")
        entry.session.message_timestamps.append(time.monotonic())
        response = client.post("/chat", headers={"X-API-Key": "test-api-key"},
                               json={"session_id": "limited-session", "message": "عايز هودي"})
    assert response.status_code == 200
    assert "عدد الرسائل" in response.json()["reply"]
    assert response.json()["cards"] == []
    assert response.json()["absent"] is False
    assert llm.calls == 0


def test_api_health_and_chat_stay_not_ready_when_warmup_fails():
    class UnreadyAgent(StubAgent):
        ready = False
        def warmup(self, block=True):
            return False

    app = create_app(agent_factory=UnreadyAgent, api_key="test-api-key")
    with TestClient(app) as client:
        headers = {"X-API-Key": "test-api-key"}
        assert client.get("/health", headers=headers).status_code == 503
        assert client.post("/chat", headers=headers,
                           json={"session_id": "s-unready", "message": "عايز هودي"}).status_code == 503


def test_health_becomes_ready_after_warmup_and_version_is_available(stub_client):
    client, _, _ = stub_client
    headers = {"X-API-Key": "test-api-key"}
    assert client.get("/health", headers=headers).json() == {"status": "ready", "llm_lanes_alive": 0}
    assert client.get("/version", headers=headers).json() == {"version": "2.0.0", "pipeline": "v2"}
