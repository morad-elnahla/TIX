"""The v2 sales agent, backed by the catalogue index and structured response flow."""
from __future__ import annotations

import logging
import threading
import time
from datetime import date

import config
from tix.index import IndexDegradedError
from agent import guards, render, trace
from agent.llm import LLMError, create_provider
from agent.prompt_data import clean_model_reply
from agent.state import Session
from agent.tools import TixTools
from agent.trial import DuplicateQuestion, FREE_TRIAL_ENDED_AR, get_trial_store

log = logging.getLogger("tix.agent")


class UnavailableLLM:
    """Used when no GROQ_API_KEY is configured: every call fails cleanly so the UI can say so."""

    def chat(self, messages, tools=None):
        raise LLMError("GROQ_API_KEY is not set")


def default_llm():
    try:
        return create_provider()
    except LLMError:
        return UnavailableLLM()


class SalesAgent:
    def __init__(self, tools: TixTools | None = None, llm=None):
        self.tools = tools or TixTools()
        self.llm = llm or default_llm()
        self._v2 = None
        self._warmup_lock = threading.RLock()

    def warmup(self, block: bool = True) -> bool:
        with self._warmup_lock:
            started = time.perf_counter()
            from agent.orchestrator import V2Orchestrator
            if self._v2 is None:
                self._v2 = V2Orchestrator(self.tools, self.llm)
            ready = self._v2.warmup()
            index = self._v2.index.current
            info = index.retriever_info() if index else {"embedder": "initializing"}
            breakdown = getattr(self._v2, "warmup_breakdown_ms", {})
            log.info("agent warm-up %s in %.3fs; embedder=%s; stages_ms=%s",
                     "complete" if ready else "incomplete",
                     time.perf_counter() - started, info.get("embedder", "unknown"), breakdown)
            return ready
    @property
    def ready(self) -> bool:
        if self._v2 is None or not self.tools.catalog.ready:
            return False
        index = self._v2.index.current
        return bool(index and index.retriever_info().get("embedding_active"))

    # ------------------------------------------------------------------ public
    def run(self, user_text: str, session: Session, *, request_id: str | None = None) -> str:
        """Answer one customer message. Appends the user + assistant turn (with product cards) to session.messages."""
        current_version = self.tools.catalog.version
        if session.reply_cache_catalog_version != current_version:
            session.reply_cache.clear()
            session.reply_cache_catalog_version = current_version
        turn = trace.begin_turn((user_text or "").strip())  # diagnostics only (agent/trace.py): one JSON line per search
        trial_store = None
        trial_lease = None
        trial_successful = False
        quota_banner_appended = False
        try:
            # The customer trial is independent of Groq key/provider quotas.
            # Missing identity means an internal agent call, not a public customer.
            if session.trial_subject and config.TRIAL_DAILY_QUESTIONS > 0:
                try:
                    trial_store = get_trial_store(config.TRIAL_DB_PATH, config.TRIAL_DAILY_QUESTIONS,
                                                  config.TRIAL_DAY_TIMEZONE)
                    trial_lease = trial_store.reserve(session.trial_subject, request_id)
                except DuplicateQuestion:
                    raise
                except Exception:
                    log.exception("trial ledger unavailable; denying public trial request")
                    return self._record_policy_reply(
                        user_text, "خدمة المساعد مش متاحة مؤقتًا، جرّب تاني بعد شوية.", session)
                if trial_lease is None:
                    return self._trial_exhausted(user_text, session)
            # A fallback or paywall on the previous turn does not mean this
            # turn degraded; the current pipeline can set the flag again.
            session.degraded = False
            answer = self._run(user_text, session)
            answer = clean_model_reply(answer)
            if session.messages and session.messages[-1].get("role") == "assistant":
                session.messages[-1]["content"] = answer
                cards = session.messages[-1].get("products")
                resolve = getattr(getattr(self.tools, "client", None), "complete_card_links", None)
                if cards and resolve:
                    resolve(cards)
            trial_successful = bool(answer and not session.degraded and
                                    session.search_reason not in {"policy_degraded", "daily_token_budget"})
            if trial_store is not None and trial_lease is not None:
                charged = trial_store.finish(trial_lease, successful=trial_successful)
                trial_lease = None
                if charged:
                    log.info("daily free question counted: %d of %d", *trial_store.status(session.trial_subject))
                    # Attach the message to the 10th answer; later questions
                    # are blocked before the model or product retrieval starts.
                    if trial_store.is_exhausted(session.trial_subject):
                        answer += "\n\n" + FREE_TRIAL_ENDED_AR
                        quota_banner_appended = True
                        if session.messages and session.messages[-1].get("role") == "assistant":
                            session.messages[-1]["content"] = answer
            if session.messages and session.messages[-1].get("role") == "assistant":
                key = guards.normalize(user_text)
                if key and not session.degraded and not quota_banner_appended:
                    session.reply_cache[key] = {
                        "content": answer,
                        "products": [dict(card) for card in session.messages[-1].get("products", [])],
                        "shown_ids": list(session.messages[-1].get("shown_ids", [])),
                    }
                    session.reply_cache.move_to_end(key)
                    while len(session.reply_cache) > 100:
                        session.reply_cache.popitem(last=False)
            return answer
        finally:
            usage = turn.llm_summary() if turn is not None else {}
            today = date.today().isoformat()
            if session.daily_token_date != today:
                session.daily_token_date, session.daily_token_count = today, 0
            session.daily_token_count += int(usage.get("tokens_in", 0) or 0) + int(usage.get("tokens_out", 0) or 0)
            trace.end_turn(turn, session)
            if trial_store is not None and trial_lease is not None:
                try:
                    charged = trial_store.finish(trial_lease, successful=trial_successful)
                    if charged:
                        log.info("daily free question counted after recovery: %d", charged)
                except Exception:
                    log.exception("trial ledger failed to commit usage")
                    raise  # never silently give away unlimited trials if storage is broken

    @staticmethod
    def _trial_exhausted(message: str, session: Session) -> str:
        """One short upsell, no phantom products or model/provider calls."""
        session.messages += [{"role": "user", "content": message},
                             {"role": "assistant", "content": FREE_TRIAL_ENDED_AR}]
        session.shown = []
        session.pending_cards = []
        session.search_active = False
        session.search_verified = False
        session.search_eligible = set()
        session.search_outcome = "uncertain"
        session.search_reason = "daily_questions_exhausted"
        session.v2_response_absent = False
        session.degraded = True
        return FREE_TRIAL_ENDED_AR

    @staticmethod
    def _record_policy_reply(message: str, reply: str, session: Session, *, cached: dict | None = None) -> str:
        products = [dict(card) for card in (cached or {}).get("products", [])]
        session.messages += [{"role": "user", "content": message},
                             {"role": "assistant", "content": reply,
                              **({"products": products, "shown_ids": list((cached or {}).get("shown_ids", []))}
                                 if products else {})}]
        session.search_active = False
        session.search_verified = bool(products)
        session.search_outcome = "matches" if products else "uncertain"
        session.search_reason = "policy_degraded"
        session.degraded = True
        return reply

    def _daily_degrade(self, message: str, session: Session) -> str:
        key = guards.normalize(message)
        cached = session.reply_cache.get(key) if key else None
        if cached:
            session.reply_cache.move_to_end(key)
            session.shown = [session.seen[pid] for pid in cached.get("shown_ids", []) if pid in session.seen]
            return self._record_policy_reply(message, cached["content"], session, cached=cached)
        if self._v2 is None:
            from agent.orchestrator import V2Orchestrator
            self._v2 = V2Orchestrator(self.tools, self.llm)
        if not self.tools.catalog.ready:
            self.tools.warmup(block=False)
        index = self._v2.index.get(self.tools.catalog.products, self.tools.catalog.version)
        selected = []
        if index is not None:
            visible_products = guards.hide_test_products(self.tools.catalog.products, message)
            visible_ids = {p.id for p in visible_products if p.id is not None}
            all_ids = {p.id for p in self.tools.catalog.products if p.id is not None}
            ranked = index.retrieve_rrf(message, [message], limit=5, hide_ids=all_ids - visible_ids)
            selected = [p for score, p in ranked if score >= config.V2_RATE_LIMIT_CONFIDENCE][:3]
        session.shown = selected
        session.remember(selected)
        cards = [render.card(p, session.media.get(p.id)) for p in selected]
        reply = ("ميزانية الاستخدام اليومية للتطبيق خلصت؛ دي أقرب اختيارات متاحة عندي دلوقتي." if selected else
                 "ميزانية الاستخدام اليومية للتطبيق خلصت؛ جرّب تاني بعد ما تتجدد.")
        session.messages += [{"role": "user", "content": message},
                             {"role": "assistant", "content": reply,
                              **({"products": cards, "shown_ids": [p["id"] for p in cards]} if cards else {})}]
        session.search_active = bool(selected)
        session.search_verified = bool(selected)
        session.search_eligible = {p.id for p in selected}
        session.search_outcome = "matches" if selected else "uncertain"
        session.search_reason = "daily_token_budget"
        session.degraded = True
        return reply

    def _new_arrivals(self, message: str, session: Session) -> str:
        catalog = self.tools.catalog
        if not catalog.ensure(block=not catalog.ready):
            return self._record_policy_reply(message, "مش قادر أحمّل المنتجات دلوقتي. جرّب تاني بعد شوية.", session)

        visible = guards.hide_test_products(catalog.products, message)
        newest = guards.sort_products([p for p in visible if p.id is not None], "newest")[:config.MAX_CARDS]
        ids = [p.id for p in newest]
        cards = [render.card(p) for p in newest]
        reply = "دي آخر المنتجات المضافة للكتالوج." if cards else "مفيش منتجات ظاهرة في الكتالوج دلوقتي."
        session.user_text = message
        session.remember(newest)
        session.shown = newest
        session.last_product_list_ids = ids
        session.last_reference_ordinal = None
        session.search_active = session.search_verified = True
        session.search_eligible = set(ids)
        session.search_outcome = "matches" if cards else "empty"
        session.search_reason = "new_arrivals"
        session.v2_response_absent = not cards
        session.v2_response_match = "exact" if cards else "none"
        session.v2_fast_path = True
        session.v2_shown_ids.update(ids)
        session.v2_query_spec = {"intent": "search", "sort": "newest", "kinds": []}
        session.v2_search_seed = message
        session.messages.extend([{"role": "user", "content": message},
                                 {"role": "assistant", "content": reply, "products": cards, "shown_ids": ids}])
        return reply

    def _run(self, user_text: str, session: Session) -> str:
        user_text = (user_text or "").strip()
        if len(user_text) > config.MAX_USER_MESSAGE_CHARS:
            return self._record_policy_reply(user_text[:config.MAX_USER_MESSAGE_CHARS],
                                             "اختصر رسالتك لـ 500 حرف عشان أقدر أساعدك.", session)
        now = time.monotonic()
        session.message_timestamps = [t for t in session.message_timestamps
                                      if now - t < config.SESSION_MESSAGE_WINDOW_S]
        if len(session.message_timestamps) >= config.SESSION_MESSAGE_LIMIT:
            return self._record_policy_reply(user_text, "وصلنا لعدد الرسائل المؤقت المسموح. جرّب تاني بعد شوية.", session)
        session.message_timestamps.append(now)
        today = date.today().isoformat()
        if session.daily_token_date != today:
            session.daily_token_date, session.daily_token_count = today, 0
        if config.SESSION_DAILY_TOKEN_BUDGET > 0 and session.daily_token_count >= config.SESSION_DAILY_TOKEN_BUDGET:
            log.warning("request degraded reason=application_daily_token_budget")
            return self._daily_degrade(user_text, session)
        # Instant, natural Egyptian conversation for greetings and other obvious
        # non-shopping turns. Do not waste a Groq call or query the product index.
        if guards.normalize(user_text) in {"وصل حديثا", "وصل حديث", "new arrivals"}:
            return self._new_arrivals(user_text, session)
        from agent.conversation import casual_reply
        quick_answer = casual_reply(user_text)
        if quick_answer is not None:
            session.user_text = user_text
            session.search_active = False
            session.search_verified = False
            session.search_outcome = ""
            session.search_reason = "casual_fast_path"
            session.v2_response_absent = False
            session.v2_response_match = "none"
            session.v2_fast_path = True
            session.v2_stage_timings = {"understand": 0, "retrieve": 0, "respond": 0, "total": 0}
            session.messages.extend([{"role": "user", "content": user_text},
                                     {"role": "assistant", "content": quick_answer}])
            return quick_answer
        if self._v2 is None:
            from agent.orchestrator import V2Orchestrator
            self._v2 = V2Orchestrator(self.tools, self.llm)
        if not self.ready and not self.warmup(block=True):
            return self._record_policy_reply(
                user_text, "المتجر في صيانة مؤقتة ومش قادر أتحقق من المنتجات دلوقتي. جرّب تاني بعد شوية.", session)
        session.user_text = user_text
        try:
            return self._v2.run(user_text, session)
        except IndexDegradedError:
            self._v2.mark_degraded()
            return self._record_policy_reply(
                user_text, "المتجر في صيانة مؤقتة ومش قادر أتحقق من المنتجات دلوقتي. جرّب تاني بعد شوية.", session)
        except Exception:
            log.exception("v2 pipeline failed")
            session.degraded = True
            return self._record_policy_reply(user_text, "مش قادر أتحقق من المنتجات دلوقتي، جرّب تاني بعد شوية.", session)
