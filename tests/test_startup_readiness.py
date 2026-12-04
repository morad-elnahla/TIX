from __future__ import annotations

import hashlib
import time

import numpy as np
import pytest

import config
from agent.agent import SalesAgent
from agent.state import Session
from agent.tools import TixTools
from tests.fakes import FakeClient, prod
from tix.index import CatalogIndex, IndexDegradedError, IndexManager


class _FastEmbedder:
    @staticmethod
    def _vector(text):
        return np.asarray([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)

    def embed(self, texts):
        return np.asarray([self._vector(text) for text in texts], dtype=np.float32)

    def query_embed(self, texts):
        return self.embed(texts)


def _install_fast_embeddings(monkeypatch, tmp_path):
    import tix.index as index_module

    monkeypatch.setattr(config, "EMBEDDER", "fastembed")
    monkeypatch.setattr(index_module, "_TEXT_CACHE_PATH", tmp_path / "texts.json")
    monkeypatch.setattr(index_module, "_EMBEDDING_CACHE_PATH", tmp_path / "embeddings.sqlite3")

    def try_embeddings(index):
        index.embedding_backend = _FastEmbedder()
        index.embedding_backend_type = "fastembed"
        vectors = index._cached_product_embeddings()
        index.embeddings = np.asarray(vectors, dtype=np.float32)
        norms = np.linalg.norm(index.embeddings, axis=1, keepdims=True)
        index.embeddings /= np.maximum(norms, 1e-12)
        index.embedding_dimension = index.embeddings.shape[1]

    monkeypatch.setattr(CatalogIndex, "_encode_documents",
                        lambda self, texts: _FastEmbedder().embed(texts))
    monkeypatch.setattr(CatalogIndex, "_try_embeddings", try_embeddings)


def _catalog_rows():
    return [
        prod(1, "هودي رجالي", 850, before=1000, discount=15,
             sub=(80, "هوديز"), cat=(8, "ملابس رجالي")),
        prod(2, "شاحن USB", 250, sub=(81, "شواحن"), cat=(9, "الإلكترونيات")),
        prod(3, "طقم حريمي قطعتين", 1450, sub=(82, "أطقم"), cat=(10, "ملابس نسائية")),
    ]


def test_app_startup_waits_for_delayed_catalog_and_builds_a_populated_embedded_index(monkeypatch, tmp_path):
    _install_fast_embeddings(monkeypatch, tmp_path)
    base = FakeClient(_catalog_rows())

    class DelayedClient:
        def products(self, page_no=1):
            time.sleep(0.08)
            return base.products(page_no)

    tools = TixTools(client=DelayedClient())
    agent = SalesAgent(tools, llm=object())

    # Match app.py's background-startup race, then use the same blocking warmup
    # that the UI/API readiness path must use.
    tools.warmup(block=False)
    started = time.perf_counter()
    assert agent.warmup(block=True) is True
    assert time.perf_counter() - started >= 0.06
    assert tools.catalog.ready and len(tools.catalog.products) == 3
    index = agent._v2.index.current
    assert index is not None and index.version == tools.catalog.version
    assert len(index.products) == 3 and index.embeddings.shape == (3, 8)
    assert index.retriever_info()["embedding_active"] is True
    assert index.embedding_cache_stats["snapshot_hash"]
    assert index.embedding_cache_stats["computed"] == 3
    assert agent.ready is True


def test_empty_catalogue_never_builds_or_replaces_an_index(monkeypatch):
    manager = IndexManager()
    builds = []
    monkeypatch.setattr(CatalogIndex, "build_cached", lambda products, version: builds.append(products))
    assert manager.get([], 0, wait_initial=True) is None
    assert builds == [] and manager.current is None


def test_empty_failed_snapshot_returns_maintenance_never_a_false_absence(monkeypatch):
    agent = SalesAgent(TixTools(client=FakeClient(fail=True)), llm=object())
    session = Session()
    reply = agent.run("هودي", session)
    assert "صيانة مؤقتة" in reply
    assert "مفيش هودي" not in reply
    assert session.search_outcome == "uncertain" and session.search_reason == "policy_degraded"
    assert session.messages[-1].get("products") is None


def test_changed_snapshot_builds_in_background_while_old_index_stays_served(monkeypatch):
    from tix.schemas import Product
    from threading import Event

    started, release = Event(), Event()

    class BuiltIndex:
        def __init__(self, products, version):
            self.products, self.version = products, version
            self.embeddings = np.ones((len(products), 2), dtype=np.float32)
        def retriever_info(self):
            return {"embedding_active": True, "embedding_dimension": 2}
        def retrieve_rrf(self, query, kinds, limit=1):
            return [(1.0, self.products[0])]

    def build(products, version):
        if version == 2:
            started.set()
            assert release.wait(2)
        return BuiltIndex(products, version)

    monkeypatch.setattr(CatalogIndex, "build_cached", build)
    manager = IndexManager()
    first = [Product(id=1, name="hoodie", price=10)]
    second = [Product(id=2, name="charger", price=20)]
    assert manager.get(first, 1, wait_initial=True).version == 1

    assert manager.get(second, 2).version == 1
    assert started.wait(1)
    assert manager.current.version == 1
    release.set()
    deadline = time.monotonic() + 2
    while time.monotonic() < deadline and manager.current.version != 2:
        time.sleep(0.01)
    assert manager.current.version == 2


def test_query_embedding_dimension_valueerror_is_loud_and_never_lexically_hidden(caplog):
    from tix.schemas import Product

    index = CatalogIndex([Product(id=1, name="sample charger", price=10)], 1, embedder="none")
    index.embedder = "fastembed"
    index.embedding_backend = _FastEmbedder()
    index.embedding_backend_type = "fastembed"
    index.embeddings = np.ones((1, 3), dtype=np.float32)
    index.embedding_dimension = 3
    index._encode_query_batch = lambda queries: {queries[0]: np.ones(2, dtype=np.float32)}

    with pytest.raises(IndexDegradedError, match="query embedding scoring"):
        index.retrieve("charger")
    assert "ValueError" in (index.embedding_error or "")
    assert index.retriever_info()["embedding_active"] is False
    with pytest.raises(IndexDegradedError, match="embeddings are not active"):
        index.retrieve("charger")
    assert sum("retriever embeddings failed" in row.message for row in caplog.records) == 1


def test_empty_embedding_matrix_does_not_reach_query_matrix_multiply():
    index = CatalogIndex([], 1, embedder="none")
    index.embedder = "fastembed"
    index.embedding_backend = _FastEmbedder()
    index.embedding_backend_type = "fastembed"
    index.embeddings = np.asarray([], dtype=np.float32)  # the old startup race produced shape (0,)
    index.embedding_dimension = None
    with pytest.raises(IndexDegradedError, match="embeddings are not active"):
        index.retrieve("هودي")


def test_generic_browse_examples_are_explicitly_searches_instead_of_greetings():
    from agent import understand

    for message in ("وريني المنتجات", "وريني", "متوريني"):
        assert message in understand.PROMPT
        assert f"{message}=>intent=search,kinds=[],only_discounted=true,clarify=null" in understand.BROWSE_EXAMPLES
    assert "intent=search، kinds=[]، only_discounted=true" in understand.STORE_POLICY_AR


def test_generic_browse_and_hoodie_messages_show_real_cards_first(monkeypatch, tmp_path):
    _install_fast_embeddings(monkeypatch, tmp_path)

    class BrowseLLM:
        def chat(self, messages, tools=None, **kwargs):
            if "Candidates=" not in messages[0]["content"]:
                if messages[-1]["content"].endswith('"هودي"'):
                    return {"content": '{"intent":"search","kinds":["هودي"]}'}
                return {"content": '{"intent":"search","kinds":[],"only_discounted":true}'}
            return {"content": '{"match":"exact","yes":[1],"maybe":[],"reply":"تمام"}'}

    tools = TixTools(client=FakeClient(_catalog_rows()))
    agent = SalesAgent(tools, llm=BrowseLLM())
    for message in ("وريني المنتجات", "وريني", "متوريني"):
        session = Session()
        reply = agent.run(message, session)
        assert session.messages[-1].get("products")
        assert "فئة معينة" in reply and "مفيش" not in reply

    session = Session()
    reply = agent.run("هودي", session)
    assert session.messages[-1].get("products")
    assert "مفيش هودي" not in reply
