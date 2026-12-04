from __future__ import annotations

import hashlib
import time

import numpy as np

from tix import index as index_module
from tix.index import CatalogIndex, IndexManager
from tix.schemas import Product


def _product(pid: int, name: str) -> Product:
    return Product(id=pid, name=name, price=10.0)


def test_embedding_disk_cache_reuses_unchanged_products_and_recomputes_only_changed(monkeypatch, tmp_path):
    monkeypatch.setattr(index_module, "_EMBEDDING_CACHE_PATH", tmp_path / "embeddings.sqlite3")
    monkeypatch.setattr(index_module, "_TEXT_CACHE_PATH", tmp_path / "texts.json")
    computed = []

    def fake_try_embeddings(self):
        self.embedding_backend = object()
        self.embedding_backend_type = "fake"
        vectors = self._cached_product_embeddings()
        self.embeddings = np.asarray(vectors, dtype=np.float32)
        self.embedding_dimension = self.embeddings.shape[1]

    def fake_encode(self, texts):
        computed.extend(texts)
        return np.asarray([[len(text), sum(text.encode("utf-8")) % 97, 1.0] for text in texts], dtype=np.float32)

    monkeypatch.setattr(CatalogIndex, "_try_embeddings", fake_try_embeddings)
    monkeypatch.setattr(CatalogIndex, "_encode_documents", fake_encode)
    first_products = [_product(1, "hoodie"), _product(2, "charger")]

    first = CatalogIndex.build_cached(first_products, 1, embedding_model="fixture", embedder="fastembed")
    assert first.embedding_cache_stats["computed"] == 2
    second = CatalogIndex.build_cached(first_products, 2, embedding_model="fixture", embedder="fastembed")
    assert second.embedding_cache_stats["reused"] == 2
    assert second.embedding_cache_stats["computed"] == 0

    third = CatalogIndex.build_cached([_product(1, "hoodie"), _product(2, "USB charger")], 3,
                                      embedding_model="fixture", embedder="fastembed")
    assert third.embedding_cache_stats["reused"] == 1
    assert third.embedding_cache_stats["computed"] == 1
    assert len(computed) == 3
    assert third.embedding_cache_stats["snapshot_hash"] == hashlib.sha256(
        "\n".join(hashlib.sha256((str(p.id) + "\n" + index_module.normalize(p.search_text)).encode()).hexdigest()
                   for p in [_product(1, "hoodie"), _product(2, "USB charger")]).encode()).hexdigest()


def test_index_manager_initial_wait_includes_full_build(monkeypatch):
    import numpy as np

    class Built:
        def __init__(self, version):
            self.version = version
            self.products = [_product(1, "hoodie")]
            self.embeddings = np.ones((1, 2), dtype=np.float32)
        def retriever_info(self):
            return {"embedding_active": True, "embedding_dimension": 2}
        def retrieve_rrf(self, query, kinds, limit=1):
            return [(1.0, self.products[0])]

    def slow_build(products, version):
        time.sleep(0.08)
        return Built(version)

    monkeypatch.setattr(CatalogIndex, "build_cached", slow_build)
    manager = IndexManager()
    started = time.perf_counter()
    result = manager.get([_product(1, "hoodie")], 1, wait_initial=True)

    assert result is not None
    assert time.perf_counter() - started >= 0.07


def test_catalog_refresh_shares_fastembed_session_and_bounds_inference_batches(monkeypatch, tmp_path):
    import fastembed

    sessions = []
    batches = []

    class Model:
        def __init__(self, **kwargs):
            sessions.append(kwargs)

        def embed(self, passages, *, batch_size):
            batches.append(batch_size)
            return (np.asarray([1, 2], dtype=np.float32) for _ in passages)

    monkeypatch.setattr(fastembed, "TextEmbedding", Model)
    monkeypatch.setattr(index_module, "_EMBEDDING_CACHE_PATH", tmp_path / "vectors.sqlite3")
    monkeypatch.setenv("TIX_EMBEDDING_MODEL_CACHE", str(tmp_path))
    first = CatalogIndex([_product(1, "shirt")], 1, embedder="fastembed")
    second = CatalogIndex([_product(2, "coat")], 2, embedder="fastembed")
    assert first.embedding_backend is second.embedding_backend
    assert len(sessions) == 1 and sessions[0]["enable_cpu_mem_arena"] is False
    assert batches == [4, 4]
