"""Small v2 pipeline coordinator: understand -> hybrid retrieve -> grounded respond."""
from __future__ import annotations

import json
import logging
import re
import time
import threading
import hashlib
from pathlib import Path

import config
from agent import guards, render, trace
from agent.understand import QuerySpec, understand
from agent.respond import respond
from agent.retrieve import retrieve_pool, relevance_window, fallback_candidates
from agent.guards import normalize
from agent.prompt_data import clean_model_reply
from agent.llm import LLMError, RateLimited, TransportError, is_transport_exception
from agent.followup_context import (
    asks_about_recommendation, refine_spec_from_context, requested_list_position, latest_list_ids,
    is_apparel_request, product_fits_apparel, stated_price_bounds,
)
from tix.index import IndexDegradedError, IndexManager

log = logging.getLogger("tix.pipeline")

_GENERIC_ERROR_REPLY = "حصلت مشكلة عندنا، جرّب تاني كمان شوية"
_LOW_CONFIDENCE_REPLY = "أهلاً! لو بتدور على منتج، قولّي اسمه وأنا أساعدك."
_SORT_SELECTION_POLICY = "v2.relevance-ranked-window40-then-judged-yes-price-sort.v1"


def _merge_followup_spec(previous: QuerySpec, parsed: QuerySpec) -> QuerySpec:
    """Keep the prior product context while applying only newly stated refinements."""
    updates = {"intent": "more"}
    for field in ("kinds", "audience", "brand", "min_price", "max_price", "sort", "only_discounted"):
        value = getattr(parsed, field, None)
        if value not in (None, [], False):
            updates[field] = value
    # A newly stated one-sided bound replaces the opposite previous bound.
    if parsed.min_price is not None and parsed.max_price is None:
        updates["max_price"] = None
    elif parsed.max_price is not None and parsed.min_price is None:
        updates["min_price"] = None
    return previous.model_copy(update=updates)


def _sha256_file(path: Path | None) -> str | None:
    try:
        return hashlib.sha256(path.read_bytes()).hexdigest() if path and path.is_file() else None
    except OSError:
        return None


def _sort_provenance(tools, products: list, index=None) -> dict:
    """Describe the exact catalogue, expansion and source code used by a sort replay."""
    client = getattr(tools, "client", None)
    source_path = getattr(client, "snapshot_source_path", None)
    if source_path:
        source_path = str(Path(source_path).resolve())
    else:
        source_path = f"{type(client).__module__}.{type(client).__qualname__}: /api/products"
    file_path = Path(source_path) if source_path and Path(source_path).is_file() else None
    rows = []
    for product in sorted(products, key=lambda p: (p.id is None, p.id or 0)):
        dump = product.model_dump(mode="json") if hasattr(product, "model_dump") else str(product)
        rows.append(dump)
    catalog_hash = hashlib.sha256(json.dumps(rows, sort_keys=True, ensure_ascii=False,
                                               separators=(",", ":")).encode("utf-8")).hexdigest()
    import tix.index as index_module
    expansions_path = Path(index_module._EXPANSIONS_PATH).resolve()
    indexed_products = getattr(index, "products", ()) if index is not None else ()
    effective_aliases = {
        str(product.id): list(getattr(product, "aliases", ()) or ())
        for product in indexed_products if getattr(product, "id", None) is not None
    }
    code_path = Path(__file__).resolve()
    return {
        "source_path": source_path,
        "product_count": len(products),
        "file_hash_sha256": _sha256_file(file_path),
        "snapshot_content_hash_sha256": catalog_hash,
        "expansions_path": str(expansions_path),
        "expansions_file_hash_sha256": _sha256_file(expansions_path),
        "effective_expansion_product_count": sum(bool(aliases) for aliases in effective_aliases.values()),
        "effective_expansion_aliases_hash_sha256": hashlib.sha256(
            json.dumps(effective_aliases, sort_keys=True, ensure_ascii=False,
                       separators=(",", ":")).encode("utf-8")).hexdigest(),
        "code_path": str(code_path),
        "code_file_hash_sha256": _sha256_file(code_path),
        "bytecode_path": globals().get("__cached__"),
        "sort_env_override_names": ["V2_RELEVANCE_SCORE_RATIO"],
    }


def _record_unexpected_llm_error(exc: Exception, stage: str, session) -> None:
    session.v2_error_type = type(exc).__name__
    session.v2_error_category = "timeout" if is_transport_exception(exc) else "bug"
    trace.llm_failure(exc)
    log.exception("v2 unexpected LLM failure stage=%s error_type=%s", stage, type(exc).__name__)


def _correct_chat_misclassification(spec: QuerySpec, message: str, index) -> QuerySpec:
    """Honor structured discount intent and retrieval confidence without phrase lists."""
    filter_only = not spec.kinds and (spec.min_price is not None or spec.max_price is not None or
                                      bool(spec.brand) or bool(spec.audience))
    if spec.only_discounted or filter_only:
        return spec.model_copy(update={"intent": "search", "clarify": None})
    if spec.intent != "chat" and not (spec.clarify and not spec.kinds):
        return spec
    if index is None:
        return spec
    ranked = index.retrieve(message, limit=1)
    if not ranked or ranked[0][0] < config.V2_RATE_LIMIT_CONFIDENCE:
        return spec
    return spec.model_copy(update={"intent": "search", "kinds": spec.kinds or [message], "clarify": None})


class V2Orchestrator:
    def __init__(self, tools, llm):
        self.tools, self.llm = tools, llm
        self.index = IndexManager()
        self._candidate_cache: dict[tuple, dict] = {}
        self._respond_cache: dict[tuple, dict] = {}
        self.cache_enabled = True
        self._cache_lock = threading.RLock()
        self._retriever_startup_logged = False
        self._warmed_index_key = None
        self.warmup_breakdown_ms = {}
        self.ready = False
        self._readiness_failure_logged = False
        self._failed_readiness_key = None

    def _warm_query_index(self, index):
        if (index is None or not hasattr(index, "embedding_backend") or
                not callable(getattr(index, "retrieve_rrf", None))):
            return
        key = (index.version, id(index))
        if key == self._warmed_index_key:
            return
        started = time.perf_counter()
        for query in ("هودي", "شاحن", "طقم"):
            if not index.retrieve_rrf(query, [query], limit=1):
                raise IndexDegradedError(f"startup self-test returned no candidates for {query}")
        elapsed = time.perf_counter() - started
        self._warmed_index_key = key
        self.warmup_breakdown_ms = {**getattr(index, "build_stage_timings", {}),
                                    "dummy_queries_ms": round(elapsed * 1000, 3)}
        log.info("retrieval query warm-up complete in %.3fs (3 queries)", elapsed)

    def warmup(self):
        self.ready = False
        self.tools.warmup(block=True)
        readiness_key = (self.tools.catalog.version, len(self.tools.catalog.products),
                         getattr(self.tools.catalog, "state", "ready"))
        if readiness_key == self._failed_readiness_key:
            return False
        if not self.tools.catalog.ready or not self.tools.catalog.products:
            if not self._readiness_failure_logged:
                log.error("v2 is not ready: catalogue snapshot is empty or unavailable")
                self._readiness_failure_logged = True
            self._failed_readiness_key = readiness_key
            return False
        index = self.index.get(self.tools.catalog.products, self.tools.catalog.version, wait_initial=True)
        if not index or index.version != self.tools.catalog.version or not IndexManager._usable(index):
            if not self._readiness_failure_logged:
                log.error("v2 is not ready: catalogue index is empty or embeddings are inactive")
                self._readiness_failure_logged = True
            self._failed_readiness_key = readiness_key
            return False
        info = index.retriever_info()
        if not info["embedding_active"]:
            if not self._readiness_failure_logged:
                log.error("v2 startup embeddings are inactive: %s", json.dumps(info))
                self._readiness_failure_logged = True
            self._failed_readiness_key = readiness_key
            return False
        try:
            self._warm_query_index(index)
        except IndexDegradedError as exc:
            if not self._readiness_failure_logged:
                log.error("v2 startup retrieval self-test failed (%s)", type(exc).__name__)
                self._readiness_failure_logged = True
            self._failed_readiness_key = readiness_key
            return False
        log.info("v2 retriever active: %s", json.dumps(info))
        self._retriever_startup_logged = True
        if not self.warmup_breakdown_ms:
            self.warmup_breakdown_ms = {**getattr(index, "build_stage_timings", {}), "dummy_queries_ms": 0.0}
        self.ready = True
        self._readiness_failure_logged = False
        self._failed_readiness_key = None
        return True

    def mark_degraded(self):
        self.ready = False
        self._failed_readiness_key = (self.tools.catalog.version, len(self.tools.catalog.products),
                                      getattr(self.tools.catalog, "state", "ready"))

    @staticmethod
    def _record_maintenance(message, session):
        reply = "المتجر في صيانة مؤقتة ومش قادر أتحقق من المنتجات دلوقتي. جرّب تاني بعد شوية."
        session.user_text = message
        session.shown = []
        session.search_active = False
        session.search_verified = False
        session.search_eligible = set()
        session.search_outcome = "uncertain"
        session.search_reason = "index_unavailable"
        session.v2_response_absent = None
        session.v2_response_match = "none"
        session.v2_retrieved_candidates = []
        session.v2_error_type = "IndexDegradedError"
        session.messages += [{"role": "user", "content": message}, {"role": "assistant", "content": reply}]
        return reply

    def _log_retriever_startup(self, index):
        if self._retriever_startup_logged or not index:
            return
        info = index.retriever_info()
        if not info["embedding_active"]:
            log.error("v2 startup retriever is not embedding-active: %s", json.dumps(info))
        else:
            log.info("v2 startup retriever: %s", json.dumps(info))
        self._retriever_startup_logged = True

    @staticmethod
    def _index_is_healthy(index) -> bool:
        if index is None:
            return False
        if hasattr(index, "embeddings") and hasattr(index, "products"):
            return IndexManager._usable(index)
        try:
            info = index.retriever_info()
            return bool(info.get("embedding_active") and info.get("embedding_dimension"))
        except Exception:
            return False

    @staticmethod
    def _answer_list_reference(message, session, ordinal, products, *, advice=False):
        """Resolve UI number by the *last displayed list*, not by product search/LLM.

        We validate again against the current index snapshot: stale/deleted items
        cannot be silently resurrected from the old conversation's card cache.
        """
        ids = latest_list_ids(session)
        product = None
        if ordinal is not None and 1 <= ordinal <= len(ids):
            product = next((p for p in products if p.id == ids[ordinal - 1]), None)
        if ordinal is None:
            reply = "تقصد أنهي منتج من اللي عرضتهم؟ اكتب مثلاً «بترشحهولي رقم ٢؟» عشان أقولك رأيي فيه."
            cards = []
        elif product is None:
            reply = ("رقم ده مش موجود في آخر قائمة عرضتها. ابعتلي رقم من القائمة." if ids and ordinal > len(ids)
                     else "المنتج ده مش متاح في بيانات المتجر الحالية؛ أقدر أبحثلك عن بديل.")
            cards = []
        else:
            detail = (product.short_description or product.description or "").strip()
            detail = re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", detail))[:350]
            price = render.fmt_price(product.price)
            reply = f"ده المنتج رقم {ordinal} من آخر قائمة: {product.name}. السعر الحالي {price} جنيه."
            if advice:
                spec = QuerySpec.model_validate(session.v2_query_spec or {})
                price_fits = ((spec.min_price is None or product.price is not None and product.price >= spec.min_price)
                              and (spec.max_price is None or product.price is not None and product.price <= spec.max_price))
                if not price_fits:
                    reply = f"مش هرشّح {product.name} على أساس الميزانية اللي حددتها؛ سعره الحالي {price} جنيه."
                else:
                    reply = f"أيوه، أرشّح {product.name} لو دي المواصفات اللي بتدور عليها."
                    if product.price is not None:
                        reply += f" سعره {price} جنيه"
                        reply += " وده مناسب لنطاق السعر اللي طلبته." if spec.min_price or spec.max_price else "."
                    if detail:
                        reply += f" حسب وصف المتجر: {detail}"
                    if is_apparel_request(spec) and "شتوي" in " ".join(spec.kinds):
                        reply += " لو أهم حاجة عندك الدفا، راجع نوع الخامة وسُمكها في صفحة المنتج قبل ما تختار المقاس."
                    elif not detail and is_apparel_request(spec):
                        reply += " قبل ما تطلبه، راجع المقاس والخامة في صفحة المنتج."
            elif detail:
                reply += f" التفاصيل: {detail}"
            else:
                reply += " مفيش تفاصيل إضافية متاحة في بيانات المتجر دلوقتي."
            cards = [render.card(product, session.media.get(product.id))]
            session.remember([product])
            session.v2_shown_ids.add(product.id)
            session.last_reference_ordinal = ordinal
        session.shown = [product] if product else []
        session.user_text = message
        session.search_active = bool(product)
        session.search_verified = bool(product)
        session.search_eligible = {product.id} if product else set()
        session.search_outcome = "matches" if product else "uncertain"
        session.search_reason = "direct_list_reference" if product else "reference_unavailable"
        session.v2_fast_path = True
        session.v2_response_match = "exact" if product else "none"
        session.v2_response_absent = ordinal is not None and not bool(product)
        session.v2_judgments = [{"id": product.id, "fit": "yes"}] if product else []
        session.v2_retrieved_candidates = []
        session.v2_stage_timings = {"understand": 0, "retrieve": 0, "respond": 0, "total": 0}
        session.messages += [{"role": "user", "content": message},
                             {"role": "assistant", "content": reply,
                              **({"products": cards, "shown_ids": [product.id]} if cards else {})}]
        log.info("v2_card_reference ordinal=%s found=%s", ordinal, bool(product))
        return reply

    def run(self, message, session):
        # Startup warm-up runs outside turn timing, so cold ONNX/thread creation
        # and the first embedding batch do not count against customer latency.
        if not self.tools.catalog.ready:
            self.tools.warmup(block=True)
        else:
            # This starts stale-while-revalidate catalogue refreshes without
            # holding the turn on an already-served snapshot.
            self.tools.warmup(block=False)
        if not self.tools.catalog.ready or not self.tools.catalog.products:
            self.mark_degraded()
            return self._record_maintenance(message, session)
        current_index = getattr(self.index, "current", None)
        startup_index = self.index.get(self.tools.catalog.products, self.tools.catalog.version,
                                       wait_initial=True)
        if (startup_index is None or not self._index_is_healthy(startup_index)
                or getattr(startup_index, "version", self.tools.catalog.version) != self.tools.catalog.version):
            self.mark_degraded()
            return self._record_maintenance(message, session)
        if current_index is None or startup_index is current_index:
            self.ready = True
        snapshot_products = list(getattr(startup_index, "products", self.tools.catalog.products))
        snapshot_version = getattr(startup_index, "version", self.tools.catalog.version)
        self._log_retriever_startup(startup_index)
        # Numbered card references are deterministic conversation-state reads.
        # They must not be embedded, semantically retrieved, or sent to Groq.
        ordinal = requested_list_position(message, session)
        advice = asks_about_recommendation(message)
        ids = latest_list_ids(session) if advice else []
        if ids and ordinal is None:
            ordinal = session.last_reference_ordinal or (1 if len(ids) == 1 else None)
        if ordinal is not None or ids:
            return self._answer_list_reference(message, session, ordinal, snapshot_products, advice=advice)
        try:
            self._warm_query_index(startup_index)
        except IndexDegradedError:
            self.mark_degraded()
            return self._record_maintenance(message, session)
        started = time.perf_counter()
        stages = {}
        session.search_active = False
        session.search_verified = False
        session.search_eligible = set()
        session.v2_response_absent = True
        session.v2_response_match = "none"
        session.v2_judgments = []
        session.v2_retrieved_candidates = []
        session.v2_sort_trace = {}
        session.v2_rate_limited = False
        session.v2_prompt_stats = {}
        session.v2_fast_path = False
        session.v2_error_type = None
        session.v2_error_category = None
        session.search_outcome = ""
        session.search_reason = ""
        previous = QuerySpec.model_validate(session.v2_query_spec) if session.v2_query_spec else None
        history_shown = {int(pid) for turn in session.messages if turn.get("role") == "assistant"
                         for pid in turn.get("shown_ids", []) if str(pid).isdigit()}
        session.v2_shown_ids.update(history_shown)
        history_excluded_ids = set(session.v2_shown_ids)
        fast_path = False
        untrusted_reference_ids: set[int] = set()
        unavailable_kind = None
        unexpected_failure = False
        understand_unavailable = False
        t = time.perf_counter()
        exact_key = normalize(message)
        exact_products = [p for p in guards.hide_test_products(snapshot_products, message) if p.id is not None and
                          normalize(p.name) == exact_key] if exact_key else []
        if exact_products:
            spec = QuerySpec(intent="search", kinds=[message])
            fast_path = True
            understand_unavailable = False
        else:
            try:
                spec = understand(self.llm, message, session.history(), previous)
                understand_unavailable = False
            except RateLimited as exc:
                log.warning("v2 stage=understand rate limited; retry_after=%.0fs", exc.retry_after)
                session.v2_rate_limited = True
                session.v2_error_type = type(exc).__name__
                session.v2_error_category = "rate_limit"
                understand_unavailable = True
                unavailable_kind = "rate_limit"
                spec = QuerySpec(intent="search", kinds=[message])
            except TransportError as exc:
                log.warning("v2 stage=understand transport failure; error=%s", type(exc).__name__)
                session.v2_error_type = type(exc).__name__
                session.v2_error_category = "timeout"
                understand_unavailable = True
                unavailable_kind = "transport"
                spec = QuerySpec(intent="search", kinds=[message])
            except LLMError as exc:
                _record_unexpected_llm_error(exc, "understand", session)
                unexpected_failure = True
                spec = QuerySpec(intent="chat")
            except Exception as exc:
                if is_transport_exception(exc):
                    log.warning("v2 stage=understand transport failure; error=%s", type(exc).__name__)
                    session.v2_error_type = type(exc).__name__
                    session.v2_error_category = "timeout"
                    understand_unavailable = True
                    unavailable_kind = "transport"
                    spec = QuerySpec(intent="search", kinds=[message])
                else:
                    _record_unexpected_llm_error(exc, "understand", session)
                    unexpected_failure = True
                    spec = QuerySpec(intent="chat")
        if not fast_path and not understand_unavailable and not unexpected_failure:
            requested_ids = set(spec.refers_to_ids)
            allowed_ids = requested_ids & session.v2_shown_ids
            if requested_ids:
                untrusted_reference_ids = requested_ids - allowed_ids
                spec = spec.model_copy(update={"refers_to_ids": sorted(allowed_ids)})
            spec = refine_spec_from_context(message, spec, previous)
            spec = _correct_chat_misclassification(spec, message, startup_index)
            if (spec.intent == "search" and not spec.kinds and
                    not spec.only_discounted and startup_index):
                raw_hits = startup_index.retrieve(
                    message, limit=1, min_price=spec.min_price, max_price=spec.max_price,
                    brand=spec.brand or "", audience=spec.audience or "")
                if raw_hits and raw_hits[0][0] >= config.V2_RATE_LIMIT_CONFIDENCE:
                    spec = spec.model_copy(update={"kinds": [message], "clarify": None})
        stages["understand"] = round((time.perf_counter() - t) * 1000)
        session.user_text = message
        if unexpected_failure:
            reply, cards = _GENERIC_ERROR_REPLY, []
            session.shown = []
            session.search_active = False
            session.search_outcome, session.search_reason = "error", "unexpected_llm_error"
            session.search_verified = False
            session.search_eligible = set()
            session.v2_query_spec = spec.model_dump()
            session.v2_retrieved_candidates = []
            stages["retrieve"] = 0
            stages["respond"] = 0
        elif fast_path:
            session.v2_fast_path = True
            selected = exact_products[:5]
            reply = "أيوه، المنتج متاح. دي تفاصيله."
            candidates = selected
            session.v2_retrieved_candidates = [{"id": p.id, "name": p.name, "score": 1.0} for p in selected]
            cards = [render.card(p, session.media.get(p.id)) for p in selected]
            stages["retrieve"] = 0
            stages["respond"] = 0
            session.v2_query_spec = spec.model_dump()
            session.v2_shown_ids.clear()
            session.remember(selected)
            session.shown = selected
            session.v2_shown_ids.update(p.id for p in selected if p.id is not None)
            session.search_active = True
            session.search_verified = True
            session.search_eligible = {p.id for p in selected}
            session.search_outcome, session.search_reason = "matches", ""
            session.v2_response_match = "exact"
            session.v2_response_absent = not bool(selected)
            session.v2_judgments = [{"id": p.id, "fit": "yes"} for p in selected]
            session.search_signature = (snapshot_version, exact_key)
            session.last_search = {"queries": [message], "product_types": [message]}
        elif understand_unavailable:
            index = startup_index
            visible = {p.id for p in guards.hide_test_products(snapshot_products, message) if p.id is not None}
            all_ids = {p.id for p in snapshot_products if p.id is not None}
            ranked = index.retrieve(message, limit=20, hide_ids=all_ids - visible) if index else []
            session.v2_retrieved_candidates = [{"id": p.id, "name": p.name, "score": round(float(score), 6)}
                                                for score, p in ranked]
            confident_candidates = [p for score, p in ranked if score >= config.V2_RATE_LIMIT_CONFIDENCE]
            selected = fallback_candidates(confident_candidates, [message], limit=3)
            confident = bool(selected)
            if confident:
                reply = ("الخدمة بطيئة شوية، دي أقرب نتايج لطلبك" if unavailable_kind == "transport"
                         else "الخدمة زحمة شوية، دي أقرب نتايج لطلبك")
                session.search_outcome, session.search_reason = "matches", f"{unavailable_kind}_fallback"
                session.search_verified = True
                session.search_eligible = {p.id for p in selected}
            else:
                selected = []
                reply = _LOW_CONFIDENCE_REPLY
                session.search_outcome, session.search_reason = "uncertain", "low_retrieval_confidence"
                session.search_verified = False
                session.search_eligible = set()
            cards = [render.card(p, session.media.get(p.id)) for p in selected]
            stages["retrieve"] = 0
            stages["respond"] = 0
            session.remember(selected)
            session.shown = selected
            session.v2_shown_ids.update(p.id for p in selected if p.id is not None)
            session.search_active = confident
            session.v2_query_spec = spec.model_dump()
            session.v2_response_match = "alternatives" if selected else "none"
            session.v2_response_absent = not bool(selected)
            session.v2_judgments = [{"id": p.id, "fit": "maybe"} for p in selected]
            if confident:
                session.last_search = {"queries": [message], "product_types": [message]}
        elif spec.intent == "chat":
            # The understand JSON carries a short chat_reply, so casual chat
            # needs no catalogue search or second provider call.
            reply = clean_model_reply(spec.chat_reply or "أهلاً! 😊 تحب أتكلم معاك في إيه؟")[:240]
            cards = []
            session.v2_response_absent = True
            session.v2_response_match = "none"
            session.v2_judgments = []
            stages["retrieve"] = 0
            stages["respond"] = 0
        elif spec.intent in {"other"}:
            reply, cards = (spec.clarify or "قولّي بتدور على إيه؟", [])
        else:
            scope_changed = bool(previous is not None and
                                 (spec.audience != previous.audience or spec.kinds != previous.kinds))
            if spec.intent != "more":
                session.v2_shown_ids.clear()
                session.v2_query_spec = spec.model_dump()
                session.v2_search_seed = message
            # Only an explicit offers request bypasses the fit judge. Other filters
            # still retrieve a relevant candidate window and let respond decide.
            pure_filter = bool(spec.only_discounted)
            index = startup_index
            if index is None:
                # Cold-start retrieval uses the same index builder synchronously only at startup;
                # normal request refreshes use the stale index if present.
                index = self.index.get(snapshot_products, snapshot_version, wait_initial=True)
            self._log_retriever_startup(index)
            t = time.perf_counter()
            if spec.intent == "more" and previous:
                spec = _merge_followup_spec(previous, spec)
                session.v2_query_spec = spec.model_dump()
                if normalize(message) in {normalize("الأرخص"), normalize("ارخص")}:
                    spec = spec.model_copy(update={"sort": "price_low"})
                    session.v2_query_spec = spec.model_dump()
            elif spec.intent == "more":
                session.v2_query_spec = spec.model_dump()
            is_price_sort = spec.sort in {"price_low", "price_asc", "cheapest", "price_high", "price_desc"}
            index_version = getattr(index, "version", snapshot_version)
            signature = (_SORT_SELECTION_POLICY, index_version, spec.model_dump_json(),
                         normalize(message),
                         tuple(sorted(session.v2_shown_ids)) if spec.intent == "more" else ())
            with self._cache_lock:
                cached = self._candidate_cache.get(signature) if self.cache_enabled else None
            retrieval_cache_state = "disabled" if not self.cache_enabled else ("hit" if cached is not None else "miss")
            if cached is None:
                visible = {p.id for p in guards.hide_test_products(snapshot_products, message) if p.id is not None}
                all_ids = {p.id for p in snapshot_products if p.id is not None}
                hide = all_ids - visible
                previous_message = next((row.get("content", "") for row in reversed(session.messages)
                                         if row.get("role") == "user"), "")
                if spec.intent == "more" and scope_changed and spec.kinds:
                    # A gender/type change must NEVER retrieve using the previous
                    # (now incorrect) 'رجالي' customer sentence.
                    retrieval_message = spec.kinds[0]
                    retrieval_kinds = list(spec.kinds)
                    session.v2_search_seed = retrieval_message
                elif spec.intent == "more":
                    retrieval_message = session.v2_search_seed or previous_message or message
                    # Only the original product request is kept for pure pagination/price changes.
                    retrieval_kinds = [retrieval_message]
                else:
                    retrieval_message, retrieval_kinds = message, spec.kinds
                    # Context-only changes should search the inferred category,
                    # not the bare phrase 'same budget' / 'less than 700'.
                    if previous is not None and spec.kinds and (
                        stated_price_bounds(message) is not None or
                        re.search(r"(?:بنفس|نفس)\s+(?:الميزاني|السعر)", normalize(message))
                    ) and not any(token in normalize(message) for token in (
                        "هودي", "لبس", "هدوم", "ملابس", "قميص", "فستان", "شاحن",
                        "سماعه", "سماعة", "جاكيت", "تيشيرت", "حذاء", "لوفر",
                    )):
                        retrieval_message = spec.kinds[0]
                if pure_filter and not spec.kinds:
                    retrieval_message, retrieval_kinds = "", []
                retrieval_hide = (hide | untrusted_reference_ids |
                                  (session.v2_shown_ids if spec.intent == "more" else set()))
                sort_window = 40 if is_price_sort else 20
                ranked = retrieve_pool(index, retrieval_message,
                                            retrieval_kinds,
                                             limit=(max(len(snapshot_products), 1) if pure_filter else
                                                   sort_window if is_price_sort else 60),
                                            min_price=spec.min_price,
                                            max_price=spec.max_price, brand=spec.brand or "",
                                            only_discounted=spec.only_discounted, audience=spec.audience or "",
                                            hide_ids=retrieval_hide) if index else []
                if is_apparel_request(spec):
                    ranked = [(score, p) for score, p in ranked if product_fits_apparel(p, spec)]
                pool_size_after_filters = len(ranked)
                nearest_budget = False
                if (not ranked and not pure_filter and not is_price_sort and
                        (spec.min_price is not None or spec.max_price is not None) and index):
                    # If a budget removed all relevant matches, retrieve the same
                    # kind without price bounds and let the fit judge identify the
                    # nearest real product. This never relaxes brand/audience/type.
                    nearest_ranked = retrieve_pool(
                        index, retrieval_message, retrieval_kinds, limit=60,
                        min_price=None, max_price=None, brand=spec.brand or "",
                        only_discounted=spec.only_discounted, audience=spec.audience or "",
                        hide_ids=hide | untrusted_reference_ids)
                    if is_apparel_request(spec):
                        nearest_ranked = [(score, product) for score, product in nearest_ranked
                                          if product_fits_apparel(product, spec)]
                    if nearest_ranked:
                        ranked = nearest_ranked
                        nearest_budget = True
                        pool_size_after_filters = len(ranked)
                else:
                    nearest_budget = False
                if pure_filter:
                    def discount_percent(product):
                        before, price = product.price_before, product.price
                        return ((before - price) / before) if before and price is not None and before > 0 else 0.0
                    ranked.sort(key=lambda row: (-discount_percent(row[1]),
                                                 -((row[1].price_before or 0) - (row[1].price or 0)),
                                                 row[1].price is None, row[1].price or 0, row[1].id or 0))
                    ranked = ranked[:5]
                else:
                    ranked = relevance_window(ranked, sort_request=is_price_sort, limit=sort_window)
                candidates = [p for _, p in ranked]
                scores = {p.id: float(score) for score, p in ranked if p.id is not None}
                if self.cache_enabled:
                    with self._cache_lock:
                        if len(self._candidate_cache) >= 500:
                            self._candidate_cache.pop(next(iter(self._candidate_cache)))
                self._candidate_cache[signature] = {"products": candidates, "scores": scores,
                                                        "pool_size": pool_size_after_filters,
                                                        "nearest_budget": nearest_budget}
            else:
                candidates = cached["products"]
                scores = cached["scores"]
                pool_size_after_filters = int(cached.get("pool_size", len(candidates)))
                nearest_budget = bool(cached.get("nearest_budget", False))
            if is_price_sort:
                session.v2_sort_trace = {
                    "code_path_name": _SORT_SELECTION_POLICY,
                    "sort": spec.sort,
                    "relevance_cutoff": None,
                    "relevance_cutoff_config_name": "V2_RELEVANCE_SCORE_RATIO",
                    "pool_size_after_filters": pool_size_after_filters,
                    "retrieval_limit": 40,
                    "window_size": len(candidates),
                    "window_ids_prices": [{"id": p.id, "price": p.price} for p in candidates],
                    "first_20_window_ids_prices": [{"id": p.id, "price": p.price} for p in candidates[:20]],
                    "history_excluded_ids": sorted(history_excluded_ids) if spec.intent == "more" else [],
                    "retrieval_cache": retrieval_cache_state,
                    "response_cache": "not_checked",
                    "snapshot": _sort_provenance(self.tools, snapshot_products, index),
                }
            session.v2_retrieved_candidates = [{"id": p.id, "name": p.name,
                                                "score": round(scores.get(p.id, 0.0), 6)} for p in candidates]
            stages["retrieve"] = round((time.perf_counter() - t) * 1000)
            page = [p for p in candidates if nearest_budget or p.id not in session.v2_shown_ids][:40 if is_price_sort else 20]
            respond_unavailable = None
            unexpected_failure = False
            fallback_confident = None
            if pure_filter:
                selected = candidates[:5]
                reply = ("دي أحسن العروض عندنا دلوقتي. بتحب أدورلك على فئة معينة؟" if selected else
                         "مش لاقي عروض متاحة دلوقتي. تحب تدور على فئة معينة؟")
                session.v2_response_match = "alternatives" if selected else "none"
                session.v2_response_absent = not selected
                session.v2_judgments = [{"id": p.id, "fit": "maybe"} for p in selected]
                session.search_eligible = {p.id for p in selected}
                session.search_verified = True
                stages["respond"] = 0
            else:
                t = time.perf_counter()
                try:
                    response_key = (_SORT_SELECTION_POLICY, index_version, spec.model_dump_json(),
                                    tuple(p.id for p in page[:40 if is_price_sort else 20]), normalize(message))
                    with self._cache_lock:
                        result = self._respond_cache.get(response_key) if self.cache_enabled else None
                    response_cache_state = "disabled" if not self.cache_enabled else ("hit" if result is not None else "miss")
                    if result is None:
                        result = respond(self.llm, spec, page[:40 if is_price_sort else 20], session.history(), message,
                                         candidate_scores=scores)
                        if self.cache_enabled:
                            with self._cache_lock:
                                if len(self._respond_cache) >= 512:
                                    self._respond_cache.pop(next(iter(self._respond_cache)))
                                self._respond_cache[response_key] = dict(result)
                    if (not pure_filter and not is_price_sort and not nearest_budget and
                            (spec.min_price is not None or spec.max_price is not None) and
                            not result.get("yes")):
                        # The in-budget window may contain nearby but different
                        # products. If the judge finds no exact type match, ask it
                        # to judge the same kind without the price bounds so we can
                        # offer a truthful nearest-price option.
                        nearest_rows = retrieve_pool(
                            index, retrieval_message, retrieval_kinds, limit=60,
                            min_price=None, max_price=None, brand=spec.brand or "",
                            only_discounted=spec.only_discounted, audience=spec.audience or "",
                            hide_ids=hide | untrusted_reference_ids)
                        if is_apparel_request(spec):
                            nearest_rows = [(score, product) for score, product in nearest_rows
                                            if product_fits_apparel(product, spec)]
                        nearest_rows = relevance_window(nearest_rows, limit=20)
                        if nearest_rows:
                            page = [product for _, product in nearest_rows]
                            candidates = page
                            scores = {product.id: float(score) for score, product in nearest_rows
                                      if product.id is not None}
                            nearest_budget = True
                            result = respond(self.llm, spec, page, session.history(), message,
                                             candidate_scores=scores)
                    by_id = {p.id: p for p in page if p.id is not None}
                    if is_price_sort:
                        yes_ids = []
                        for value in result.get("yes", []):
                            try:
                                pid = int(value)
                            except (TypeError, ValueError):
                                continue
                            if pid in by_id and pid not in yes_ids:
                                yes_ids.append(pid)
                        reverse = spec.sort in {"price_high", "price_desc"}
                        selected_yes = [by_id[pid] for pid in yes_ids]
                        selected_yes.sort(key=lambda product: (
                            product.price is None,
                            -(product.price or 0) if reverse else (product.price or 0),
                            -scores.get(product.id, 0.0),
                        ))
                        selected = selected_yes[:5]
                        if selected:
                            reply = ("دي أعلى الاختيارات المطابقة لطلبك من حيث السعر." if reverse else
                                     "دي أقل الاختيارات المطابقة لطلبك من حيث السعر.")
                        else:
                            maybe_ids = []
                            for value in result.get("maybe", []):
                                try:
                                    pid = int(value)
                                except (TypeError, ValueError):
                                    continue
                                if pid in by_id and pid not in maybe_ids:
                                    maybe_ids.append(pid)
                            selected = [by_id[pid] for pid in maybe_ids[:3]]
                            reply = ("مش لاقي نفس النوع، بس دي أقرب اختيارات عندنا." if selected else
                                     "ملقتش اختيارات مطابقة للطلب ده.")
                        session.v2_sort_trace.update({
                            "response_cache": response_cache_state,
                            "judged_yes_ids": yes_ids,
                            "ordered_verified_yes_ids": [p.id for p in selected_yes[:5]],
                            "price_sort_applied_after_judgment": True,
                            "model_reply_shown": False,
                        })
                    else:
                        if nearest_budget:
                            yes = []
                            for value in result.get("yes", []):
                                try:
                                    pid = int(value)
                                except (TypeError, ValueError):
                                    continue
                                if pid in by_id and pid not in yes:
                                    yes.append(pid)
                            accepted = [by_id[pid] for pid in yes]
                            accepted.sort(key=lambda p: (p.price is None, p.price or 0,
                                                         -scores.get(p.id, 0.0)))
                            selected = accepted[:3]
                            if selected:
                                cheapest = selected[0].price
                                budget = spec.max_price if spec.max_price is not None else spec.min_price
                                if spec.max_price is not None:
                                    reply = (f"مفيش {spec.kinds[0] if spec.kinds else 'النوع ده'} بالسعر ده؛ "
                                             f"أرخص المتاح {cheapest:g} جنيه. دي أقرب اختيارات من نفس النوع.")
                                else:
                                    reply = (f"مفيش {spec.kinds[0] if spec.kinds else 'النوع ده'} بالسعر ده؛ "
                                             f"أعلى سعر متاح {cheapest:g} جنيه. دي أقرب اختيارات من نفس النوع.")
                                session.v2_response_absent = False
                                session.v2_response_match = "alternatives"
                            else:
                                selected, reply = [], "ملقتش المنتج ده بالسعر المطلوب أو بسعر قريب دلوقتي."
                                session.v2_response_absent = True
                                session.v2_response_match = "none"
                        else:
                            selected = [by_id[pid] for pid in result["show_ids"] if pid in by_id]
                            reply = result["reply"]
                    session.v2_prompt_stats = {
                        "candidate_prompt_tokens_est": result.get("candidate_prompt_tokens_est", 0),
                        "candidate_prompt_token_delta_est": result.get("candidate_prompt_token_delta_est", 0),
                    }
                    if not nearest_budget:
                        session.v2_response_absent = result["absent"]
                        session.v2_response_match = result["match"]
                    session.v2_judgments = result["judgments"]
                except RateLimited as exc:
                    log.warning("v2 stage=respond rate limited; retry_after=%.0fs", exc.retry_after)
                    respond_unavailable = "rate_limit"
                    session.v2_rate_limited = True
                    session.v2_error_type = type(exc).__name__
                    session.v2_error_category = "rate_limit"
                except TransportError as exc:
                    log.warning("v2 stage=respond transport failure; error=%s", type(exc).__name__)
                    respond_unavailable = "transport"
                    session.v2_error_type = type(exc).__name__
                    session.v2_error_category = "timeout"
                except LLMError as exc:
                    _record_unexpected_llm_error(exc, "respond", session)
                    respond_unavailable = "error"
                    unexpected_failure = True
                except Exception as exc:
                    if is_transport_exception(exc):
                        log.warning("v2 stage=respond transport failure; error=%s", type(exc).__name__)
                        respond_unavailable = "transport"
                        session.v2_error_type = type(exc).__name__
                        session.v2_error_category = "timeout"
                    else:
                        _record_unexpected_llm_error(exc, "respond", session)
                        respond_unavailable = "error"
                        unexpected_failure = True
                if unexpected_failure:
                    selected = []
                    reply = _GENERIC_ERROR_REPLY
                    session.search_outcome, session.search_reason = "error", "unexpected_llm_error"
                    session.search_verified = False
                    session.search_eligible = set()
                elif respond_unavailable:
                    confident_candidates = [p for p in page
                                            if scores.get(p.id, 0.0) >= config.V2_RATE_LIMIT_CONFIDENCE]
                    selected = fallback_candidates(confident_candidates, spec.kinds or [message], limit=5,
                                                   rank_scores=scores)
                    confident = bool(selected)
                    fallback_confident = confident
                    if selected:
                        reply = ("الخدمة بطيئة شوية، دي أقرب نتايج لطلبك" if respond_unavailable == "transport"
                                 else "الخدمة زحمة شوية، دي أقرب نتايج لطلبك")
                        session.search_outcome, session.search_reason = "matches", f"{respond_unavailable}_fallback"
                        session.search_verified = True
                        session.search_eligible = {p.id for p in selected}
                    else:
                        reply = _LOW_CONFIDENCE_REPLY
                        session.search_outcome, session.search_reason = "uncertain", "low_retrieval_confidence"
                        session.search_active = False
                        session.search_verified = False
                        session.search_eligible = set()
                    session.v2_response_match = "alternatives" if selected else "none"
                    session.v2_response_absent = not bool(selected)
                    session.v2_judgments = [{"id": p.id, "fit": "maybe"} for p in selected]
                stages["respond"] = round((time.perf_counter() - t) * 1000)
            if not selected and candidates and spec.intent == "more" and not respond_unavailable:
                reply = "دي كل النتائج اللي لقيتها للطلب ده."
            # Final invariant: an LLM judgment cannot re-introduce an accessory,
            # wrong-gender item or a product outside the explicit price interval.
            if not nearest_budget:
                selected = [p for p in selected
                            if product_fits_apparel(p, spec) and
                            (spec.min_price is None or p.price is not None and p.price >= spec.min_price) and
                            (spec.max_price is None or p.price is not None and p.price <= spec.max_price)]
            if selected and is_apparel_request(spec) and not nearest_budget and not is_price_sort:
                reply = "لقيتلك اختيارات ملابس مناسبة لطلبك."
            cards = [render.card(p, session.media.get(p.id)) for p in selected]
            session.remember(selected)
            session.shown = selected
            session.v2_shown_ids.update(p.id for p in selected if p.id is not None)
            if unexpected_failure:
                session.search_active = True
                session.search_verified = False
                session.search_eligible = set()
            elif respond_unavailable and fallback_confident is False:
                session.search_active = False
                session.search_verified = False
                session.search_eligible = set()
            else:
                session.search_active = True
                session.search_verified = True
                session.search_eligible = {p.id for p in selected}
            if not respond_unavailable and not unexpected_failure:
                session.search_outcome = "matches" if selected else "empty"
                session.search_reason = "" if selected else "no_results"
            session.search_signature = signature
            session.last_search = {"queries": spec.kinds, "product_types": spec.kinds,
                                   **({"min_price": spec.min_price} if spec.min_price is not None else {}),
                                   **({"max_price": spec.max_price} if spec.max_price is not None else {})}
        if cards:
            session.last_product_list_ids = [p["id"] for p in cards]
            session.last_reference_ordinal = None
        session.messages += [{"role": "user", "content": message},
                             {"role": "assistant", "content": reply,
                              **({"products": cards, "shown_ids": [p["id"] for p in cards]} if cards else {})}]
        stages["total"] = round((time.perf_counter() - started) * 1000)
        session.v2_stage_timings = dict(stages)
        index = startup_index
        retriever = index.retriever_info() if index else {
            "active": "initializing", "embedding_active": False,
            "embedding_model": "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
            "embedding_dimension": None, "bm25": True, "ngram_fallback": True}
        log.info(json.dumps({"event": "v2_turn", "stages_ms": stages, "retriever": retriever,
                             "fast_path": fast_path,
                             "models": {"understand": config.UNDERSTAND_MODEL,
                                        "respond": config.RESPOND_MODEL},
                             "llm_usage": trace.current_llm_summary(),
                             "rate_limited": session.v2_rate_limited,
                             "error_type": session.v2_error_type,
                             "error_category": session.v2_error_category,
                             "response_match": session.v2_response_match,
                             "candidate_prompt": session.v2_prompt_stats,
                             "llm_calls": 0 if fast_path else int(spec.intent != "chat") + int(spec.intent not in {"chat", "other"}),
                             "shown_ids": [p["id"] for p in cards]}, ensure_ascii=False))
        return reply
