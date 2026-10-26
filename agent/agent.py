"""The sales agent: a tool-calling loop with a fail-closed relevance gate.

    customer message -> LLM (sees history + what is on screen) -> [tool calls -> real TIX data -> LLM]* -> reply (+ cards)

The conversational model decides when to call tools and how to search. Candidate
identity is independently checked before display/fallback because real catalogue
categories can be wrong. Deterministic code enforces constraints, IDs and prices;
missing or invalid semantic verification cannot authorize product cards."""
from __future__ import annotations

import json
import logging
import re

import config
from agent import guards, render
from agent.llm import GroqLLM, LLMError, RateLimited
from agent.prompts import SYSTEM, context_block
from agent.state import Session
from agent.tools import SCHEMAS, TixTools

log = logging.getLogger("tix.agent")


class UnavailableLLM:
    """Used when no GROQ_API_KEY is configured: every call fails cleanly so the UI can say so."""

    def chat(self, messages, tools=None):
        raise LLMError("GROQ_API_KEY is not set")


def default_llm():
    try:
        return GroqLLM()
    except LLMError:
        return UnavailableLLM()


class SalesAgent:
    def __init__(self, tools: TixTools | None = None, llm=None):
        self.tools = tools or TixTools()
        self.llm = llm or default_llm()

    def warmup(self, block: bool = False) -> None:
        self.tools.warmup(block)

    # ------------------------------------------------------------------ public
    def run(self, user_text: str, session: Session) -> str:
        """Answer one customer message. Appends the user + assistant turn (with product cards) to session.messages."""
        user_text = (user_text or "").strip()
        lang = render.detect_lang(user_text)
        session.user_text, session.pending_cards, session.found = user_text, [], None
        session.degraded = False
        session.search_active, session.search_outcome = False, ""
        session.search_partial = False
        session.search_verified = False
        session.search_intent, session.search_eligible = [], set()
        try:
            text = self._converse(user_text, session)
        except RateLimited as e:
            log.warning("LLM rate limited (retry in ~%.0fs): answering from what was already found", e.retry_after)
            text = self._fallback(session, lang, "busy")
        except LLMError as e:
            log.warning("LLM failure: %s", e)
            text = self._fallback(session, lang, "down")
        except Exception:  # noqa: BLE001 - never leak a stack trace to a customer
            log.exception("agent failure")
            text = self._fallback(session, lang, "down")
        text = text or render.msg(lang, "llm_down")
        cards = list(session.pending_cards)
        session.messages += [{"role": "user", "content": user_text},
                             {"role": "assistant", "content": text, **({"products": cards} if cards else {})}]
        return text

    # ------------------------------------------------------------------ the loop
    def _converse(self, user_text: str, session: Session) -> str:
        lang = render.detect_lang(user_text)
        messages = [{"role": "system", "content": SYSTEM + "\n\n" + context_block(session)},
                    *session.history(), {"role": "user", "content": user_text}]
        corrected = False
        for step in range(config.MAX_STEPS + 1):  # the extra pass offers no tools: it forces a final answer
            tools = SCHEMAS if step < config.MAX_STEPS else None
            reply = self.llm.chat(messages, tools)
            calls = reply["tool_calls"] if tools else []
            if calls:
                messages.append({"role": "assistant", "content": reply["content"] or None, "tool_calls": [
                    {"id": c["id"], "type": "function", "function": {"name": c["name"], "arguments": c["arguments"]}} for c in calls]})
                search_batches = []
                batch_partial = False
                for c in calls:
                    messages.append({"role": "tool", "tool_call_id": c["id"], "content": self._execute(c, session)})
                    if c["name"] == "search_products":
                        batch_partial |= session.search_partial
                        search_batches.append((session.search_outcome, session.found, set(session.search_eligible)))
                # Independent successful searches in one model batch (e.g. two
                # brands to compare) can be displayed together. Never merge a
                # failed/empty refinement or evidence from an earlier round.
                if len(search_batches) > 1 and all(outcome == "matches" and found for outcome, found, _ in search_batches):
                    session.search_partial = batch_partial
                    session.search_eligible = set().union(*(eligible for _, _, eligible in search_batches))
                    products = {p.id: p for _, found, _ in search_batches for p in found[0]}
                    session.found = (list(products.values()), all(found[1] for _, found, _ in search_batches))
                continue
            ids, text = guards.extract_show(reply["content"])
            if ids and not session.search_active:
                # Details/history can contain legacy or previously unverified items.
                # Apply the same semantic gate before replaying their cards.
                selected = [p for p in session.seen.values() if p.id in ids][:config.MAX_CARDS]
                session.search_active = True
                session.found = (selected, True)
                session.search_outcome = "matches"
                self._verify_search({"total": len(selected), "products": [
                    {"id": p.id, "name": p.name, "price": p.price, "path": p.path} for p in selected]}, session)
            if session.search_active and session.search_outcome in {"empty", "uncertain", "error"}:
                # An unavailable search is not evidence of absence. Do not let a
                # confident final model sentence turn it into a false claim.
                return self._search_message(session, lang)
            bad_prices = guards.unverified_prices(text, self._allowed_prices(session, user_text))
            problem = (guards.reply_problem(text)
                       or ("products outside latest search" if session.search_active and
                           ids and not any(i in session.search_eligible for i in ids) else None)
                       or self._contradictory_no_result(text, session)
                       or (f"price {bad_prices}" if bad_prices else None))
            if problem:
                log.warning("reply rejected (%s): %.80r", problem, reply["content"])
                if corrected or getattr(self.llm, "cooling", lambda: 0)() > 0:
                    return self._fallback(session, lang, "bad")  # one correction at most, and never while rate-limited
                corrected = True
                note = ("[system] Your last reply could not be shown to the customer. Answer again in one or two clear, natural sentences"
                        + (f", using only real prices from the tool results (not {', '.join(f'{b:g}' for b in bad_prices)})."
                           if bad_prices else ", and do not say that no products were found when the latest search returned products." if problem == "contradicts tool results" else "."))
                messages.append({"role": "user", "content": note})
                continue
            self._show(ids, session)
            if session.search_active and session.search_partial:
                text = guards.plain_text(text) + "\n" + render.msg(lang, "partial_results")
            return guards.plain_text(text)
        return self._fallback(session, lang, "down")

    def _show(self, ids: list[int], session: Session) -> None:
        """Cards for the ids the model asked to display: only products a tool returned in this conversation."""
        by_id = {p.id: p for p in session.seen.values() if p.id is not None}
        if session.search_active:
            by_id = {i: p for i, p in by_id.items() if session.search_verified and i in session.search_eligible}
        chosen = [by_id[i] for i in ids if i in by_id][: config.MAX_CARDS]
        if ids and len(chosen) < len(ids):
            log.warning("model asked to show unknown product ids: %s", [i for i in ids if i not in by_id])
        if chosen:
            session.pending_cards = [render.card(p, session.media.get(p.id)) for p in chosen]
            session.shown = chosen

    def _fallback(self, session: Session, lang: str, why: str) -> str:
        """Customer-facing text when the LLM cannot produce a usable reply. Valid results already fetched this turn survive:
        if the latest search was unambiguous (one category, or the model had narrowed by category) its products are shown."""
        session.degraded = True
        session.pending_cards = []
        if session.search_active and session.search_outcome in {"empty", "uncertain", "error"}:
            return self._search_message(session, lang)
        found = session.found
        if found and found[0] and found[1] and session.search_verified:
            products = found[0][: config.MAX_CARDS]
            session.pending_cards = [render.card(p, session.media.get(p.id)) for p in products]
            session.shown = list(products)
            return render.msg(lang, "partial_results" if session.search_partial else "found")
        if found and found[0] and why == "bad":
            return render.msg(lang, "unsure")  # ambiguous results + unusable reply: ask rather than guess
        return render.msg(lang, "busy" if why == "busy" else "llm_down")

    @staticmethod
    def _search_message(session, lang):
        if session.search_outcome == "empty":
            return render.msg(lang, "no_verified_match")
        session.degraded = True
        return render.msg(lang, "search_uncertain")

    def _execute(self, call: dict, session: Session) -> str:
        try:
            args = json.loads(call["arguments"] or "{}")
            if not isinstance(args, dict):
                raise ValueError
        except ValueError:
            if call["name"] == "search_products":
                session.search_active, session.search_outcome = True, "error"
                session.found, session.pending_cards, session.search_eligible = None, [], set()
            return json.dumps({"error": "invalid_arguments", "hint": "Arguments must be a JSON object."})
        payload = self.tools.run(call["name"], args, session)
        if call["name"] == "search_products" and session.search_outcome == "matches":
            payload = self._verify_search(payload, session)
        if payload.get("error"):
            session.degraded = True
        result = json.dumps(payload, ensure_ascii=False, default=str)
        if len(result) > config.TOOL_RESULT_CHARS:  # hard cap: never flood the model
            if call["name"] == "search_products":
                session.found, session.search_eligible = None, set()
                session.search_outcome = "error"
            session.degraded = True
            result = json.dumps({"error": "result_too_large", "hint": "Narrow the request (category, brand, price)."})
        return result

    def _verify_search(self, payload, session):
        candidates, unambiguous = session.found
        # Clear eligibility BEFORE calling the provider: failures cannot expose raw candidates.
        session.found, session.search_eligible = None, set()
        session.search_outcome, session.search_verified = "uncertain", False
        for p in candidates:
            session.seen.pop(p.id if p.id is not None else p.name, None)
        data = [{"id": p.id, "name": p.name, "path": p.path, "brand": p.brand,
                 "description": (p.description or p.short_description)[:300], "price": p.price,
                 "has_video": bool(session.media.get(p.id, {}).get("videos") or p.videos)}
                for p in candidates if p.id is not None]
        try:
            verifier = getattr(self.llm, "verify_products", None)
            if verifier is None:
                raise LLMError("product verification unavailable")
            verdict = verifier(session.user_text, data, session.history())
            accepted = set(verdict["accepted_ids"])
            uncertain = bool(verdict["uncertain_ids"])
        except Exception:
            session.degraded, session.search_partial = True, True
            logging.getLogger("tix.search_audit").info("verification outcome=unavailable accepted=0")
            return {"error": "verification_unavailable", "products": [], "search_status": "uncertain",
                    "hint": "Cannot verify product relevance now. Do not show candidates or claim absence."}
        chosen = [p for p in candidates if p.id in accepted]
        session.remember(chosen)
        # Only this bounded candidate window was checked, not all catalogue hits.
        partial = session.search_partial or uncertain or payload["total"] > len(candidates)
        session.search_partial = partial
        session.degraded |= partial
        session.search_verified = True
        session.search_eligible = {p.id for p in chosen}
        session.search_outcome = "matches" if chosen else ("uncertain" if partial else "empty")
        session.found = (chosen, unambiguous) if chosen else None
        logging.getLogger("tix.search_audit").info("verification outcome=%s candidates=%d accepted=%d",
                                                 session.search_outcome, len(candidates), len(chosen))
        if len(chosen) == len(candidates) and not partial:
            return {**payload, "verified": True}
        out = {"products": [p for p in payload["products"] if p["id"] in accepted], "total": len(chosen),
               "verified": True, "partial": partial, "search_status": session.search_outcome,
               "note": "Only these products were verified against the customer request. No rejected candidates may be shown."}
        if chosen:
            prices = [p.price for p in chosen if p.price is not None]
            if prices:
                out["price_range"] = [min(prices), max(prices)]
        return out

    @staticmethod
    def _allowed_prices(session: Session, user_text: str) -> set[float]:
        products = session.found[0] if session.search_active and session.found else []
        allowed = ({float(v) for p in products for v in (p.price, p.price_before) if v is not None}
                   if session.search_active else set(session.allowed_prices))
        if session.search_active:
            allowed.update(float(v) for k in ("min_price", "max_price")
                           if (v := session.last_search.get(k)) is not None)
        for x in re.findall(r"\d+(?:\.\d+)?", guards.normalize(user_text).replace(",", "")):
            allowed.update({float(x), float(x) * 1000})  # "15 ألف" may be echoed back as 15000
        for p in products if session.search_active else session.seen.values():  # derived savings
            if p.price and p.price_before and p.price_before > p.price:
                allowed.add(p.price_before - p.price)
        return allowed

    @staticmethod
    def _contradictory_no_result(text: str, session: Session) -> str | None:
        """Reject a no-results claim when this turn's tool search returned products.

        This prevents a real product under the budget from being followed by a false
        "nothing exists under that budget" response. The check is limited to the current
        turn because a later customer message may legitimately change the request.
        """
        if not (session.found and session.found[0] and session.found[1]):
            return None
        normalized = guards.normalize(text)
        no_result = re.search(
            r"(?:مفيش|لا يوجد|مش موجود|غير موجود|nothing\s+(?:available|found)|"
            r"no\s+(?:\w+\s+)?(?:products?|phones?|matches?|items?)|couldn['’]?t\s+find)",
            normalized,
            re.IGNORECASE,
        )
        return "contradicts tool results" if no_result else None
