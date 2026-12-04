"""Snapshot-versioned CPU lexical index with optional cached multilingual embeddings."""
from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import re
import tempfile
import threading
import sqlite3
import time
import numpy as np
import config
from contextlib import closing
from functools import lru_cache
from dataclasses import replace
from collections import Counter, defaultdict, OrderedDict
from pathlib import Path

from agent.guards import normalize, tokens
from tix.schemas import Product
from tix.lexicon import normalize_units

log = logging.getLogger("tix.index")
_TOKEN = re.compile(r"[^\W_]+", re.UNICODE)
_TEXT_CACHE_LOCK = threading.RLock()
_TEXT_CACHE_PATH = Path(tempfile.gettempdir()) / "tix-index-texts.json"
_EMBEDDING_CACHE_PATH = Path.home() / ".cache" / "tix-sales-agent" / "embeddings.sqlite3"
_EXPANSIONS_PATH = Path(__file__).resolve().parents[1] / "data" / "expansions.json"
DEFAULT_EMBEDDING_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"


class IndexDegradedError(RuntimeError):
    """Raised when semantic retrieval cannot be trusted for an answer."""
FIELD_WEIGHTS = {"name": 3.0, "brand": 2.0, "aliases": 2.0, "path": 0.5, "description": 0.5}
QUERY_EMBEDDING_CACHE_MAXSIZE = 2048
FASTEMBED_THREADS = 2
FASTEMBED_BATCH_SIZE = 4


@lru_cache(maxsize=1)
def _fastembed_model(name: str, cache_dir: str | None):
    """Catalog generations share one inference session during index replacement."""
    from fastembed import TextEmbedding

    return TextEmbedding(model_name=name, threads=FASTEMBED_THREADS, cache_dir=cache_dir,
                         enable_cpu_mem_arena=False)


def expansion_source_hash(product: Product) -> str:
    return hashlib.sha256(f"{product.name}\n{product.path}".encode("utf-8")).hexdigest()


def _with_expansions(products: list[Product], path: Path | str | None = None) -> list[Product]:
    if path is False:
        return products
    source = Path(path) if path is not None else _EXPANSIONS_PATH
    try:
        entries = json.loads(source.read_text(encoding="utf-8"))
    except (OSError, ValueError, TypeError):
        return products
    if not isinstance(entries, dict):
        return products
    expanded = []
    for product in products:
        entry = entries.get(str(product.id)) if product.id is not None else None
        if not isinstance(entry, dict) or entry.get("source_hash") != expansion_source_hash(product):
            expanded.append(product)
            continue
        aliases = entry.get("aliases", [])
        aliases = tuple(dict.fromkeys(str(alias).strip() for alias in aliases
                                      if isinstance(alias, str) and alias.strip()))[:8]
        expanded.append(replace(product, aliases=aliases,
                                audience=str(entry.get("audience") or "").strip()))
    return expanded


def _ngrams(text: str) -> set[str]:
    padded = f"  {text}  "
    return {padded[i:i + 3] for i in range(max(0, len(padded) - 2))}


class CatalogIndex:
    def __init__(self, products: list[Product], version: int, cached_texts: list[str] | None = None,
                 embedding_model: str | None = None, embedder: str | None = None):
        constructor_started = time.perf_counter()
        self.build_stage_timings: dict[str, float] = {"model_load_ms": 0.0, "expansions_ms": 0.0,
                                                       "index_build_ms": 0.0}
        self.version = version
        self.products = tuple(products)
        self.texts = tuple(cached_texts) if cached_texts and len(cached_texts) == len(products) else tuple(
            normalize_units(p.search_text) for p in products)
        self.docs = tuple(tokens(text) for text in self.texts)
        self.normalized_names = tuple(normalize_units(p.name) for p in products)
        self.path_grams = tuple(_ngrams(normalize_units(p.path)) for p in products)
        self.field_docs = {
            "name": tuple(tokens(normalize_units(p.name)) for p in products),
            "brand": tuple(tokens(normalize_units(p.brand)) for p in products),
            "aliases": tuple(tokens(normalize_units(" ".join(p.aliases))) for p in products),
            "path": tuple(tokens(normalize_units(p.path)) for p in products),
            "description": tuple(tokens(normalize_units(" ".join((p.short_description, p.description, p.keywords)))) for p in products),
        }
        self.field_df: dict[str, Counter[str]] = {}
        self.field_postings: dict[str, dict[str, list[tuple[int, int]]]] = {}
        self.field_avg_len: dict[str, float] = {}
        self.df: Counter[str] = Counter()
        self.postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
        for field_name, field_docs in self.field_docs.items():
            df: Counter[str] = Counter(t for doc in field_docs for t in set(doc))
            postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
            for i, doc in enumerate(field_docs):
                for term, freq in Counter(doc).items():
                    postings[term].append((i, freq))
            self.field_df[field_name] = df
            self.field_postings[field_name] = postings
            self.field_avg_len[field_name] = sum(map(len, field_docs)) / max(len(field_docs), 1)
        for i in range(len(products)):
            unique = set(term for docs in self.field_docs.values() for term in docs[i])
            self.df.update(unique)
        # Preserve the aggregate postings interface for diagnostics.
        for field_name, postings in self.field_postings.items():
            for term, rows in postings.items():
                self.postings[term].extend(rows)
        self.avg_len = sum(map(len, self.docs)) / max(len(self.docs), 1)
        self.grams = tuple(_ngrams(text) for text in self.texts)
        self.embeddings = None
        self.embedding_model = embedding_model or DEFAULT_EMBEDDING_MODEL
        self.embedder = (embedder or config.EMBEDDER).strip().lower()
        if self.embedder not in {"none", "minilm", "fastembed"}:
            raise ValueError("EMBEDDER must be none, minilm or fastembed")
        self.embedding_dimension = None
        self.embedding_backend = None
        self.embedding_backend_type = None
        self.embedding_cache_stats = {"snapshot_hash": "", "reused": 0, "computed": 0}
        self.embedding_error: str | None = None
        self._embedding_failure_logged = False
        self._query_embedding_cache: OrderedDict[str, np.ndarray] = OrderedDict()
        self._query_embedding_lock = threading.RLock()
        self.last_retrieval_stages: dict[str, float] = {}
        self._try_embeddings()
        constructor_ms = (time.perf_counter() - constructor_started) * 1000
        self.build_stage_timings["index_build_ms"] = round(
            max(0.0, constructor_ms - self.build_stage_timings.get("model_load_ms", 0.0)), 3)

    @classmethod
    def build_cached(cls, products: list[Product], version: int, embedding_model: str | None = None,
                     embedder: str | None = None, expansions_path: Path | str | None = None):
        expansion_started = time.perf_counter()
        products = _with_expansions(products, expansions_path)
        expansions_ms = round((time.perf_counter() - expansion_started) * 1000, 3)
        digest = hashlib.sha256(("index-v3-unit-lexicon\n" + "\n".join(
            f"{p.id}:{p.price}:{p.search_text}" for p in products)).encode()).hexdigest()[:20]
        with _TEXT_CACHE_LOCK:
            try:
                data = json.loads(_TEXT_CACHE_PATH.read_text(encoding="utf-8"))
                if data.get("hash") == digest and len(data.get("texts", [])) == len(products):
                    index = cls(products, version, data["texts"], embedding_model, embedder)
                    index.build_stage_timings["expansions_ms"] = expansions_ms
                    return index
            except (OSError, ValueError, TypeError):
                pass
            index = cls(products, version, embedding_model=embedding_model, embedder=embedder)
            index.build_stage_timings["expansions_ms"] = expansions_ms
            try:
                _TEXT_CACHE_PATH.write_text(
                    json.dumps({"hash": digest, "texts": index.texts}, ensure_ascii=False), encoding="utf-8")
            except OSError:
                log.warning("could not persist the catalogue text cache")
            return index

    def _try_embeddings(self) -> None:
        if self.embedder == "none":
            self.embedding_backend = None
            self.embedding_backend_type = None
            self.embeddings = None
            self.embedding_dimension = None
            return
        try:
            if self.embedder == "fastembed":
                model_started = time.perf_counter()
                model = _fastembed_model(self.embedding_model, os.getenv("TIX_EMBEDDING_MODEL_CACHE") or None)
                self.build_stage_timings["model_load_ms"] = round((time.perf_counter() - model_started) * 1000, 3)
                self.embedding_backend = model
                self.embedding_backend_type = "fastembed"
            else:
                from sentence_transformers import SentenceTransformer
                model_started = time.perf_counter()
                model = SentenceTransformer(self.embedding_model, device="cpu")
                self.build_stage_timings["model_load_ms"] = round((time.perf_counter() - model_started) * 1000, 3)
                self.embedding_backend = model
                self.embedding_backend_type = "sentence_transformers"
            vectors = self._cached_product_embeddings()
            self.embeddings = np.asarray(vectors, dtype=np.float32)
            if (self.embeddings.ndim != 2 or len(self.embeddings) != len(self.products) or
                    self.embeddings.shape[1] < 1):
                raise ValueError("document embedding matrix does not match catalogue")
            norms = np.linalg.norm(self.embeddings, axis=1, keepdims=True)
            self.embeddings = self.embeddings / np.maximum(norms, 1e-12)
            self.embedding_dimension = int(self.embeddings.shape[1])
        except Exception as exc:  # an embedding failure marks this index unusable for v2 readiness
            self.embeddings = None
            self.embedding_dimension = None
            self.embedding_backend = None
            self.embedding_backend_type = None
            self.embedding_error = f"{type(exc).__name__}: {exc}"
            self._log_embedding_failure("document embedding build", exc)

    def _log_embedding_failure(self, stage: str, exc: Exception) -> None:
        if not self._embedding_failure_logged:
            log.error("retriever embeddings failed at %s; index is degraded (%s)", stage, type(exc).__name__)
            self._embedding_failure_logged = True

    def _encode_documents(self, texts: list[str]) -> np.ndarray:
        if self.embedding_backend_type == "fastembed":
            passages = (f"passage: {text}" for text in texts)
            return np.asarray(list(self.embedding_backend.embed(passages, batch_size=FASTEMBED_BATCH_SIZE)),
                              dtype=np.float32)
        prefix = "passage: " if self.embedding_model.startswith("intfloat/multilingual-e5") else ""
        return np.asarray(self.embedding_backend.encode([prefix + text for text in texts], normalize_embeddings=True,
                                                        convert_to_numpy=True, show_progress_bar=False), dtype=np.float32)

    def _cached_product_embeddings(self) -> np.ndarray:
        if not self.products:
            return np.empty((0, 0), dtype=np.float32)
        keys, hashes = [], []
        for product, text in zip(self.products, self.texts):
            key = str(product.id) if product.id is not None else hashlib.sha256(product.name.encode()).hexdigest()
            keys.append(key)
            hashes.append(hashlib.sha256((key + "\n" + text).encode()).hexdigest())
        snapshot_hash = hashlib.sha256("\n".join(hashes).encode()).hexdigest()
        self.embedding_cache_stats["snapshot_hash"] = snapshot_hash
        cache_key = f"{self.embedder}:{self.embedding_model}"
        cached = {}
        _EMBEDDING_CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(_EMBEDDING_CACHE_PATH, timeout=30)) as db:
            db.execute("CREATE TABLE IF NOT EXISTS product_embeddings ("
                       "embedder_model TEXT NOT NULL, product_key TEXT NOT NULL, product_hash TEXT NOT NULL, "
                       "snapshot_hash TEXT NOT NULL, dimension INTEGER NOT NULL, vector BLOB NOT NULL, "
                       "PRIMARY KEY(embedder_model, product_key))")
            rows = db.execute("SELECT product_key, product_hash, dimension, vector FROM product_embeddings "
                              "WHERE embedder_model=?", (cache_key,)).fetchall()
        for key, product_hash, dimension, blob in rows:
            cached[key] = (product_hash, int(dimension), np.frombuffer(blob, dtype=np.float32).copy())
        vectors: list[np.ndarray | None] = [None] * len(keys)
        missing = []
        for i, (key, product_hash) in enumerate(zip(keys, hashes)):
            entry = cached.get(key)
            if entry is not None and entry[0] == product_hash:
                vectors[i] = entry[2]
                self.embedding_cache_stats["reused"] += 1
            else:
                missing.append(i)
        if missing:
            computed = self._encode_documents([self.texts[i] for i in missing])
            for row, i in zip(computed, missing):
                vectors[i] = row
                self.embedding_cache_stats["computed"] += 1
        complete = np.asarray(vectors, dtype=np.float32)
        if not complete.size:
            return complete
        with closing(sqlite3.connect(_EMBEDDING_CACHE_PATH, timeout=30)) as db:
            db.execute("BEGIN IMMEDIATE")
            db.executemany("INSERT INTO product_embeddings(embedder_model,product_key,product_hash,snapshot_hash,dimension,vector) "
                           "VALUES(?,?,?,?,?,?) ON CONFLICT(embedder_model,product_key) DO UPDATE SET "
                           "product_hash=excluded.product_hash,snapshot_hash=excluded.snapshot_hash,"
                           "dimension=excluded.dimension,vector=excluded.vector",
                           [(cache_key, key, product_hash, snapshot_hash, int(complete.shape[1]),
                             complete[i].astype(np.float32, copy=False).tobytes())
                            for i, (key, product_hash) in enumerate(zip(keys, hashes))])
            placeholders = ",".join("?" for _ in keys)
            db.execute(f"DELETE FROM product_embeddings WHERE embedder_model=? AND product_key NOT IN ({placeholders})",
                       [cache_key, *keys])
            db.commit()
        return complete

    def retriever_info(self) -> dict:
        return {"active": "hybrid" if self.embeddings is not None else "bm25+ngram_fallback",
                "embedding_active": self.embeddings is not None,
                "embedding_model": self.embedding_model,
                "embedder": self.embedder,
                "embedding_threads": FASTEMBED_THREADS if self.embedder == "fastembed" else None,
                "embedding_dimension": self.embedding_dimension,
                "embedding_cache": dict(self.embedding_cache_stats),
                "bm25": True, "ngram_fallback": self.embeddings is None}

    def _encode_query_batch(self, queries: list[str]) -> dict[str, np.ndarray]:
        """Embed unique normalized queries together and keep a bounded, locked LRU."""
        if self.embedding_backend is None or self.embeddings is None:
            return {}
        keys = list(dict.fromkeys(normalize_units(query) for query in queries if normalize_units(query)))
        if not keys:
            return {}
        with self._query_embedding_lock:
            missing = [key for key in keys if key not in self._query_embedding_cache]
            available = {key: self._query_embedding_cache[key] for key in keys if key in self._query_embedding_cache}
            if missing:
                try:
                    if self.embedding_backend_type == "fastembed":
                        vectors = np.asarray(list(self.embedding_backend.query_embed(missing)), dtype=np.float32)
                    else:
                        prefix = "query: " if self.embedding_model.startswith("intfloat/multilingual-e5") else ""
                        vectors = np.asarray(self.embedding_backend.encode(
                            [prefix + query for query in missing], normalize_embeddings=True,
                            convert_to_numpy=True, show_progress_bar=False), dtype=np.float32)
                    if vectors.ndim == 1:
                        vectors = vectors.reshape(1, -1)
                    if (vectors.ndim != 2 or len(vectors) != len(missing) or
                            vectors.shape[1] != self.embedding_dimension):
                        raise ValueError("query embedding matrix does not match document embedding dimension")
                    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
                    vectors = vectors / np.maximum(norms, 1e-12)
                    for key, vector in zip(missing, vectors):
                        self._query_embedding_cache[key] = vector.copy()
                        self._query_embedding_cache.move_to_end(key)
                        available[key] = self._query_embedding_cache[key]
                    while len(self._query_embedding_cache) > QUERY_EMBEDDING_CACHE_MAXSIZE:
                        self._query_embedding_cache.popitem(last=False)
                except Exception as exc:
                    self.embedding_error = f"{type(exc).__name__}: {exc}"
                    self.embedding_backend = None
                    self.embedding_backend_type = None
                    self.embeddings = None
                    self.embedding_dimension = None
                    self._log_embedding_failure("query embedding", exc)
                    raise IndexDegradedError("query embeddings are not usable") from exc
            result = {}
            for key in keys:
                if key in self._query_embedding_cache:
                    self._query_embedding_cache.move_to_end(key)
                result[key] = available[key]
            return result

    def retrieve(self, query: str, *, limit: int = 20, min_price=None, max_price=None,
                 brand: str = "", only_discounted: bool = False, audience: str = "",
                 hide_ids=frozenset(), _query_vector: np.ndarray | None = None) -> list[tuple[float, Product]]:
        canonical_query = normalize_units(query)
        terms = set(tokens(canonical_query))
        n = max(len(self.products), 1)
        eligible = [i for i, p in enumerate(self.products) if p.id not in hide_ids and
                    _price_ok(p.price, min_price, max_price) and
                    (not brand or normalize(brand) in normalize(f"{p.brand} {p.name}")) and
                    (not only_discounted or p.has_discount)]
        eligible_set = set(eligible)
        bm25_by_field: dict[str, dict[int, float]] = {}
        for field_name, field_docs in self.field_docs.items():
            field_scores: dict[int, float] = defaultdict(float)
            df = self.field_df[field_name]
            postings = self.field_postings[field_name]
            avg_len = max(self.field_avg_len[field_name], 1.0)
            for term in terms:
                doc_freq = df.get(term, 0)
                idf = math.log(1 + (n - doc_freq + .5) / (doc_freq + .5))
                for i, freq in postings.get(term, ()):
                    if i not in eligible_set:
                        continue
                    length = len(field_docs[i])
                    field_scores[i] += idf * freq * 2.2 / (freq + 1.2 * (.25 + .75 * length / avg_len))
            bm25_by_field[field_name] = dict(field_scores)
        field_max = {name: max(scores.values(), default=0.0) for name, scores in bm25_by_field.items()}
        weighted_lexical = {}
        for i in eligible:
            total = 0.0
            for field_name, weight in FIELD_WEIGHTS.items():
                score = bm25_by_field[field_name].get(i, 0.0)
                denom = score + max(1.0, field_max[field_name] * .35)
                total += weight * score / denom if score else 0.0
            weighted_lexical[i] = total
        semantic_scores = {}
        if self.embedder != "none" and (self.embedding_backend is None or self.embeddings is None or
                                         self.embedding_dimension is None):
            raise IndexDegradedError("catalogue embeddings are not active")
        if self.embedding_backend is not None and self.embeddings is not None and canonical_query:
            try:
                vector = _query_vector
                if vector is None:
                    vector = self._encode_query_batch([canonical_query]).get(canonical_query)
                if vector is not None:
                    query_vector = np.asarray(vector, dtype=np.float32)
                    if query_vector.ndim != 1 or query_vector.shape[0] != self.embedding_dimension:
                        raise ValueError("query embedding dimension does not match catalogue index")
                else:
                    query_vector = None
                if query_vector is not None:
                    q_norm = np.linalg.norm(query_vector) or 1.0
                    semantic_scores = {i: float(score) for i, score in zip(
                        eligible, self.embeddings[eligible] @ query_vector / q_norm)}
            except Exception as exc:
                self.embedding_error = f"{type(exc).__name__}: {exc}"
                self.embedding_backend = None
                self.embedding_backend_type = None
                self.embeddings = None
                self.embedding_dimension = None
                self._log_embedding_failure("query scoring", exc)
                raise IndexDegradedError("query embedding scoring failed") from exc
        qgrams = _ngrams(canonical_query)
        if qgrams:
            for i in eligible:
                name_alias = self.grams[i]
                name_overlap = len(qgrams & name_alias) / max(len(qgrams | name_alias), 1)
                path_grams = self.path_grams[i]
                path_overlap = len(qgrams & path_grams) / max(len(qgrams | path_grams), 1)
                weighted_lexical[i] += .1 * name_overlap + .05 * path_overlap
        exact = canonical_query
        query_terms = set(tokens(canonical_query))
        exact_unit_terms = {term for term in query_terms if re.fullmatch(
            r"\d+(?:\.\d+)?(?:w|ml|g|gb|tb|mah|inch|cm|hz)", term)}
        ranked = []
        audience_key = normalize(audience)
        for i in eligible:
            product = self.products[i]
            lexical = weighted_lexical.get(i, 0.0)
            lexical_norm = lexical / (lexical + 1.0) if lexical > 0 else 0.0
            semantic = max(0.0, semantic_scores.get(i, 0.0))
            score = .58 * lexical_norm + .42 * semantic if semantic_scores else lexical
            if not semantic_scores:
                score = lexical
            # A complete name/alias phrase is stronger evidence than a loose
            # single-token match in another product's name or category path.
            # Keep this phrase boost separate from the field weights so exact
            # catalogue vocabulary can survive RRF's candidate window.
            name_terms = set(self.field_docs["name"][i])
            alias_terms = set(self.field_docs["aliases"][i])
            if query_terms and any(query_terms.issubset(field_terms)
                                   for field_terms in (name_terms, alias_terms)):
                score += 2.0
            for unit_term in exact_unit_terms & (name_terms | alias_terms):
                doc_freq = self.df.get(unit_term, 0)
                idf = math.log(1 + (n - doc_freq + .5) / (doc_freq + .5))
                score += 2.0 * idf
            name = self.normalized_names[i]
            if exact and (exact == name or exact in name):
                score += 1000
            elif exact and name in exact:
                score += 100
            if audience_key and normalize(product.audience) == audience_key:
                score += .12  # soft metadata boost; never excludes other candidates
            ranked.append((score, product))
        return sorted(ranked, key=lambda row: (-row[0], row[1].price is None, row[1].price or 0))[:limit]

    def retrieve_rrf(self, raw_query: str, kinds: list[str] | tuple[str, ...], *, limit: int = 20,
                     min_price=None, max_price=None, brand: str = "", only_discounted: bool = False,
                     audience: str = "", hide_ids=frozenset(), rrf_k: int = 60) -> list[tuple[float, Product]]:
        """Fuse raw-message and LLM-kind searches so an imperfect translation cannot hide a match."""
        retrieval_started = time.perf_counter()
        queries: list[str] = []
        for query in [raw_query, *kinds, " ".join(kinds)]:
            query = str(query or "").strip()
            key = normalize_units(query)
            if key and key not in {normalize_units(q) for q in queries}:
                queries.append(query)
        # Add a corpus-statistics-filtered variant. Tokens with zero document
        # frequency are omitted when the query also contains catalogue terms;
        # ubiquitous tokens are omitted by IDF. The raw query remains in the RRF.
        raw_terms = list(dict.fromkeys(tokens(normalize_units(raw_query))))
        n = max(len(self.products), 1)
        informative = [term for term in raw_terms if self.df.get(term, 0) > 0 and
                       math.log(1 + (n - self.df[term] + .5) / (self.df[term] + .5)) >= .1]
        if informative and len(informative) < len(raw_terms):
            filtered = " ".join(informative)
            if normalize_units(filtered) not in {normalize_units(q) for q in queries}:
                queries.append(filtered)
        if not queries:
            result = self.retrieve("", limit=limit, min_price=min_price, max_price=max_price,
                                   brand=brand, only_discounted=only_discounted, audience=audience, hide_ids=hide_ids)
            self.last_retrieval_stages = {"query_embedding_ms": 0.0,
                                          "per_query_scoring_ms": (time.perf_counter() - retrieval_started) * 1000,
                                          "fusion_ms": 0.0}
            return result

        embed_started = time.perf_counter()
        query_vectors = self._encode_query_batch(queries)
        embedding_ms = (time.perf_counter() - embed_started) * 1000

        fused: dict[int, float] = defaultdict(float)
        products: dict[int, Product] = {}
        scoring_ms = 0.0
        for query in queries:
            query_started = time.perf_counter()
            ranked = self.retrieve(query, limit=max(limit, 20), min_price=min_price, max_price=max_price,
                                   brand=brand, only_discounted=only_discounted, audience=audience, hide_ids=hide_ids,
                                   _query_vector=query_vectors.get(normalize_units(query)))
            scoring_ms += (time.perf_counter() - query_started) * 1000
            for rank, (score, product) in enumerate(ranked, 1):
                if product.id is None:
                    continue
                fused[product.id] += 1.0 / (rrf_k + rank)
                products[product.id] = product
        audience_key = normalize(audience)
        if audience_key:
            for pid, product in products.items():
                if normalize(product.audience) == audience_key:
                    fused[pid] += .12  # metadata is a ranking preference, never a hard filter
        result = sorted(((score, products[pid]) for pid, score in fused.items()),
                        key=lambda row: (-row[0], row[1].price is None, row[1].price or 0, row[1].id or 0))[:limit]
        total_ms = (time.perf_counter() - retrieval_started) * 1000
        self.last_retrieval_stages = {"query_embedding_ms": round(embedding_ms, 3),
                                      "per_query_scoring_ms": round(scoring_ms, 3),
                                      "fusion_ms": round(max(0.0, total_ms - embedding_ms - scoring_ms), 3)}
        return result


def _price_ok(price, low, high):
    return (price is not None and (low is None or price >= low) and (high is None or price <= high)) if low is not None or high is not None else True


def diversify_ranked(ranked: list[tuple[float, Product]], limit: int = 20,
                     max_per_leaf: int = 5) -> list[tuple[float, Product]]:
    """Greedy MMR-style selection with a hard per-leaf category cap."""
    if not ranked:
        return []
    scores = [float(score) for score, _ in ranked]
    lo, hi = min(scores), max(scores)
    span = max(hi - lo, 1e-12)
    normalized_scores = [(score - lo) / span for score in scores]
    name_tokens = [set(tokens(product.name)) for _, product in ranked]
    leaves = [product.path.rsplit(">", 1)[-1].strip() if product.path.strip() else ""
              for _, product in ranked]
    selected: list[int] = []
    remaining = set(range(len(ranked)))
    leaf_counts: Counter[str] = Counter()
    while remaining and len(selected) < limit:
        best_index, best_value = None, float("-inf")
        for index in remaining:
            if leaf_counts[leaves[index]] >= max_per_leaf:
                continue
            relevance = normalized_scores[index]
            similarity = 0.0
            for chosen in selected:
                union = name_tokens[index] | name_tokens[chosen]
                overlap = len(name_tokens[index] & name_tokens[chosen]) / max(1, len(union))
                similarity = max(similarity, overlap)
            value = .75 * relevance - .25 * similarity
            if value > best_value or (value == best_value and (best_index is None or index < best_index)):
                best_index, best_value = index, value
        if best_index is None:
            break
        selected.append(best_index)
        remaining.remove(best_index)
        leaf_counts[leaves[best_index]] += 1
    return [ranked[index] for index in selected]


class IndexManager:
    """Stale-while-revalidate manager; search calls never wait for a refresh build."""
    def __init__(self):
        self._index: CatalogIndex | None = None
        self._building = False
        self._building_version = -1
        self._build_thread: threading.Thread | None = None
        self._pending: tuple[list[Product], int] | None = None
        self._build_done = threading.Event()
        self._build_done.set()
        self._failed_build_versions: set[int] = set()
        self._lock = threading.RLock()

    @property
    def current(self):
        with self._lock:
            return self._index if self._usable(self._index) else None

    @staticmethod
    def _usable(index) -> bool:
        if index is None or not getattr(index, "products", None):
            return False
        try:
            info = index.retriever_info()
            vectors = index.embeddings
            if (not info.get("embedding_active") or vectors is None or vectors.ndim != 2 or
                    vectors.shape[0] != len(index.products) or vectors.shape[1] < 1 or
                    info.get("embedding_dimension") != vectors.shape[1]):
                return False
        except Exception:
            return False
        return True

    @staticmethod
    def _self_test(index) -> bool:
        return all(index.retrieve_rrf(query, [query], limit=1)
                   for query in ("هودي", "شاحن", "طقم"))

    def get(self, products: list[Product], version: int, *, wait_initial: bool = False):
        if not products:
            # Never turn a transient/failed empty snapshot into the served index.
            with self._lock:
                return self._index if self._usable(self._index) else None
        requested = (tuple(products), version)
        with self._lock:
            if self._index and self._index.version == version:
                if self._usable(self._index):
                    return self._index
                self._index = None
            if self._building:
                if version > self._building_version and (
                        self._pending is None or version >= self._pending[1]):
                    self._pending = requested
            else:
                self._building = True
                self._building_version = version
                self._build_done.clear()
                self._build_thread = threading.Thread(target=self._build, args=requested, daemon=True,
                                                      name=f"tix-index-v{version}")
                self._build_thread.start()
            current = self._index if self._usable(self._index) else None
        if wait_initial and (current is None or current.version < version):
            self._build_done.wait()
            with self._lock:
                current = self._index if self._usable(self._index) else None
        return current

    def _build(self, products, version):
        while True:
            built = None
            try:
                candidate = CatalogIndex.build_cached(list(products), version)
                if self._usable(candidate) and self._self_test(candidate):
                    built = candidate
                else:
                    raise IndexDegradedError("built index failed embedding/readiness self-test")
            except Exception as exc:
                if version not in self._failed_build_versions:
                    log.error("catalogue index build failed for version %s (%s)", version, type(exc).__name__)
                    self._failed_build_versions.add(version)
            with self._lock:
                if built is not None and (self._index is None or version >= self._index.version):
                    self._index = built
                pending = self._pending
                self._pending = None
                if pending and pending[1] > version:
                    products, version = pending
                    self._building_version = version
                    continue
                self._building = False
                self._building_version = -1
                self._build_thread = None
                self._build_done.set()
                return
