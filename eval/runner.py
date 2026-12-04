"""Offline retrieval/cassette evaluation and optional throttled live v2 evaluation."""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import random
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path

from agent.agent import SalesAgent
from agent.state import Session
from agent.tools import TixTools
from tests.fakes import FakeClient
from agent.guards import normalize
from agent.structured_json import first_json_object
from agent import trace
from agent.llm import RateLimited, parse_duration
from agent import relevance
import config

ROOT = Path(__file__).resolve().parent
FIXTURE = ROOT.parent / "tests" / "fixtures" / "snapshot_real.json"
CASES = ROOT / "cases.yaml"
_SECRET_FIELD = re.compile(r"(?i)(api[_-]?key|token|secret|passw|authorization|credential)")
_SAFE_TOKEN_METRIC_FIELDS = {
    "tokens_in", "tokens_out", "total_tokens", "estimated_tokens_in", "request_tokens",
    "reasoning_tokens", "remaining_tokens", "reset_tokens_s", "avg_tokens_in_per_turn", "avg_tokens_out_per_turn",
    "avg_tokens_per_turn",
}


def _sensitive_record_key(key) -> bool:
    name = str(key).lower()
    if name in _SAFE_TOKEN_METRIC_FIELDS or (name.startswith("avg_tokens_") and name.endswith("_per_turn")):
        return False
    return bool(_SECRET_FIELD.search(name))


def _integer_header(value):
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _duration_header(value):
    """Parse Groq reset headers (for example 1s, 250ms, or a plain number)."""
    if value is None:
        return None
    text = str(value).strip().lower()
    try:
        if text.endswith("ms"):
            return max(0.0, float(text[:-2]) / 1000)
        if text.endswith("s"):
            return max(0.0, float(text[:-1]))
        return max(0.0, float(text))
    except ValueError:
        try:
            return max(0.0, float(parse_duration(text)))
        except (TypeError, ValueError):
            return None


def load_cases(reviewed_only: bool = True) -> list[dict]:
    cases = json.loads(CASES.read_text(encoding="utf-8"))
    return [case for case in cases if case.get("reviewed") is True and
            case.get("review_status", "approved") == "approved"] if reviewed_only else cases


def search_args(case: dict) -> dict:
    spec = case.get("query_spec", {})
    args = {"queries": spec.get("kinds", []), "product_types": spec.get("kinds", [])}
    for key in ("category", "brand", "min_price", "max_price", "sort", "only_discounted"):
        if key in spec and spec[key] is not None:
            args[key] = spec[key]
    if spec.get("intent") == "more":
        args["continue_search"] = True
    return args


def _retrieval_case(tools: TixTools, case: dict) -> dict:
    if case.get("live_only"):
        return {"ids": [], "reply": "", "searched": None, "outcome": "skipped", "reason": "live_only", "elapsed_ms": 0}
    if case["query_spec"].get("intent") == "chat":
        return {"ids": [], "reply": "", "searched": False, "outcome": "chat", "reason": "", "elapsed_ms": 0}
    session = Session(user_text=case["message"])
    started = time.perf_counter()
    payload = tools.run("search_products", search_args(case), session)
    return {"ids": [int(p["id"]) for p in payload.get("products", []) if p.get("id") is not None],
            "reply": "", "searched": True, "outcome": session.search_outcome, "reason": session.search_reason,
            "elapsed_ms": round((time.perf_counter() - started) * 1000)}


class CassetteLLM:
    """Replays per-case tool decisions and deterministic verifier verdicts without network calls."""
    def __init__(self, case: dict):
        self.case = case
        self.called = False

    def chat(self, messages, tools=None):
        if self.case.get("must_not_search") or self.case.get("query_spec", {}).get("intent") == "chat":
            return {"content": "أهلاً، تحت أمرك.", "tool_calls": []}
        if not self.called and tools:
            self.called = True
            return {"content": "", "tool_calls": [{"id": self.case["id"], "name": "search_products",
                    "arguments": json.dumps(search_args(self.case), ensure_ascii=False)}]}
        tool = next((m for m in reversed(messages) if m.get("role") == "tool"), None)
        payload = json.loads(tool["content"]) if tool else {}
        ids = [p["id"] for p in payload.get("products", []) if p.get("id") is not None]
        reply = "لقيتلك دول." if ids else "مش لاقي حاجة قريبة في البيانات المتاحة."
        if ids:
            reply += "\n[[show: " + ", ".join(map(str, ids[:5])) + "]]"
        return {"content": reply, "tool_calls": []}

    def verify_products(self, request, candidates, history):
        expected = set(self.case.get("expected_ids_any", []))
        expected_paths = [normalize(x) for x in self.case.get("expected_path_contains", [])]
        accepted = [p["id"] for p in candidates if p["id"] in expected or
                    (p.get("path") and any(path in normalize(p["path"]) for path in expected_paths))]
        return {"accepted_ids": accepted, "uncertain_ids": []}


def _cassette_case(tools, case):
    if case.get("live_only"):
        return {"ids": [], "reply": "", "searched": None, "outcome": "skipped", "reason": "live_only", "elapsed_ms": 0}
    session = Session()
    history = case.get("history", [])
    session.messages = [{"role": row.get("role", "user"), "content": row.get("content", ""),
                         **({"shown_ids": row["shown_ids"]} if "shown_ids" in row else {})} for row in history]
    shown_history = [row for row in history if row.get("role") == "assistant" and row.get("shown_ids")]
    if shown_history:
        if any(row.get("content") for row in history if row.get("role") == "user"):
            # Establish the matching search signature, then exclude the IDs explicitly
            # carried by the preceding assistant turn before evaluating the follow-up.
            session.user_text = case["message"]
            tools.run("search_products", search_args(case), session)
            session.shown_ids = {int(pid) for row in shown_history for pid in row.get("shown_ids", [])}
    started = time.perf_counter()
    SalesAgent(tools, CassetteLLM(case)).run(case["message"], session)
    return {"ids": [int(p["id"]) for p in (session.messages[-1].get("products", []) if session.messages else [])],
            "reply": session.messages[-1].get("content", "") if session.messages else "",
            "searched": session.search_active,
            "outcome": session.search_outcome or "chat", "reason": session.search_reason,
            "elapsed_ms": round((time.perf_counter() - started) * 1000)}


def _explicit_unavailable_reply(reply: str) -> bool:
    """Return whether reply text clearly says the requested item is unavailable.

    This eval-only check permits a store-unavailable sentence followed by real
    alternatives. Forbidden product ids and paths are checked independently.
    """
    normalized = normalize(reply)
    unavailable_phrases = (
        "مفيش", "مش لاقي", "ملقتش", "غير متاح", "مش متاح", "مش موجود", "مش عندنا", "مش متوفر",
        "not available", "unavailable",
    )
    return any(normalize(phrase) in normalized for phrase in unavailable_phrases)


def _case_violations(case: dict, result: dict, product_by_id: dict[int, dict],
                     snapshot_products=None) -> list[str]:
    if result.get("skipped") or result.get("outcome") == "skipped":
        return []
    ids = result.get("ids", [])
    cards = [product_by_id.get(int(pid)) for pid in ids]
    cards = [p for p in cards if p is not None]
    violations = []
    if case.get("expected_ids_any") and not set(case["expected_ids_any"]) & set(ids):
        violations.append("expected_ids_any")
    expected_paths = [normalize(v) for v in case.get("expected_path_contains", [])]
    if expected_paths and not any(p.get("category_path") and any(
            path in normalize(p["category_path"]) for path in expected_paths) for p in cards):
        violations.append("expected_path_contains")
    every_card_paths = [normalize(v) for v in case.get("cards_path_contains", [])]
    if every_card_paths and any(not p.get("category_path") or not any(
            path in normalize(p["category_path"]) for path in every_card_paths) for p in cards):
        violations.append("cards_path_contains")
    if set(case.get("forbidden_ids", [])) & set(ids):
        violations.append("forbidden_ids")
    forbidden_paths = [normalize(v) for v in case.get("forbidden_path_contains", [])]
    if forbidden_paths and any(p.get("category_path") and any(
            path in normalize(p["category_path"]) for path in forbidden_paths) for p in cards):
        violations.append("forbidden_path_contains")
    if "must_show_cards" in case:
        if case["must_show_cards"] and not ids:
            violations.append("must_show_cards")
        if case["must_show_cards"] is False and ids:
            violations.append("must_show_cards=false")
    if len(ids) < int(case.get("min_cards", 0)):
        violations.append("min_cards")
    if case.get("must_not_search") and result.get("searched") is not False:
        violations.append("must_not_search")
    for key, predicate in (("cards_price_min", lambda price, value: price >= value),
                           ("cards_price_max", lambda price, value: price <= value)):
        if key in case and any(p.get("price") is None or not predicate(p["price"], case[key]) for p in cards):
            violations.append(key)
    if "first_card_price_max" in case:
        first = product_by_id.get(int(ids[0])) if ids else None
        if first is None or first.get("price") is None or first["price"] > case["first_card_price_max"]:
            violations.append("first_card_price_max")
    if case.get("first_card_ids") and (not ids or int(ids[0]) not in {int(pid) for pid in case["first_card_ids"]}):
        violations.append("first_card_ids")
    if case.get("first_card_is_cheapest_of_kind"):
        products = list(snapshot_products or [])
        kinds = case.get("query_spec", {}).get("kinds", [])
        generic = relevance.generic_leaves(products)
        matching = [p for p in products if relevance.type_matches(p, kinds, generic)]
        prices = [p.price for p in matching if p.price is not None]
        first = next((p for p in products if p.id is not None and ids and int(p.id) == int(ids[0])), None)
        if not prices or first is None or first.price is None or first.price != min(prices):
            violations.append("first_card_is_cheapest_of_kind")
    if case.get("all_cards_discounted") and (not ids or any(
            not product_by_id.get(int(pid), {}).get("discounted") for pid in ids)):
        violations.append("all_cards_discounted")
    if case.get("expected_match") is not None and result.get("response_match") is not None and \
            result.get("response_match") != case["expected_match"]:
        violations.append("expected_match")
    reply = normalize(result.get("reply", ""))
    if any(normalize(text) in reply for text in case.get("reply_must_not_contain", [])):
        violations.append("reply_must_not_contain")
    expected_any = bool(case.get("expected_ids_any") or case.get("expected_path_contains"))
    structured_absent = result.get("response_absent")
    has_structured_absent = isinstance(structured_absent, bool)
    if expected_any and not case.get("expect_absent") and (
            (structured_absent is True) if has_structured_absent else
            _explicit_unavailable_reply(result.get("reply", ""))):
        violations.append("false_absence_reply")
    if case.get("expect_absent"):
        absent_ok = (structured_absent is True or _explicit_unavailable_reply(result.get("reply", "")))
        if not absent_ok:
            violations.append("expect_absent_reply")
        if set(case.get("forbidden_ids", [])) & set(ids):
            violations.append("expect_absent_forbidden_card")
        if forbidden_paths and any(p.get("category_path") and any(
                path in normalize(p["category_path"]) for path in forbidden_paths) for p in cards):
            violations.append("expect_absent_forbidden_path")
    return violations


def _evaluate(results: list[dict], cases: list[dict], *, mode: str, snapshot_products=None) -> dict:
    reviewed = [i for i, case in enumerate(cases) if case.get("reviewed") is True and
                case.get("review_status", "approved") == "approved"]
    product_by_id = {int(p["id"]): p for p in json.loads(FIXTURE.read_text(encoding="utf-8"))}
    evaluated = [i for i in reviewed if not cases[i].get("live_only") and
                 not (mode == "retrieval" and cases[i].get("must_not_search"))]
    skipped = len(cases) - len(evaluated)
    hits = forbidden = false_absence = exact_rank1 = 0
    failures = []
    for i in evaluated:
        case, result = cases[i], results[i]
        ids = result["ids"]
        violations = _case_violations(case, result, product_by_id, snapshot_products)
        hits += int(not any(v.startswith("expected_") for v in violations) and
                     "first_card_is_cheapest_of_kind" not in violations)
        forbidden += int(any(v.startswith("forbidden_") for v in violations))
        false_absence += int("false_absence_reply" in violations)
        expected = set(case.get("expected_ids_any", []))
        exact_rank1 += int("exact_name" not in case.get("tags", []) or bool(ids and expected and ids[0] in expected))
        if violations:
            failures.append({"id": case["id"], "violations": violations})
    return {"mode": mode, "case_count": len(cases), "reviewed_count": len(reviewed),
            "unreviewed_count": sum(c.get("reviewed") is not True for c in cases),
            "duplicate_count": sum(c.get("review_status") == "duplicate" for c in cases),
            "evaluated_count": len(evaluated), "skipped_count": skipped,
            "recall_at_5": hits / len(evaluated) if evaluated else None,
            "forbidden_card_rate": forbidden / len(evaluated) if evaluated else None,
            "false_absence": false_absence, "exact_rank1": exact_rank1,
            "invariant_failures": failures,
            "non_llm_p95_ms": _percentile([results[i]["elapsed_ms"] for i in evaluated], .95)}


def _percentile(values, q):
    if not values:
        return None
    vals = sorted(values)
    return vals[min(len(vals) - 1, int((len(vals) - 1) * q + .999))]


def _snapshot_identity(products) -> dict:
    """Stable, content-based identity attached to each evaluation result."""
    rows = []
    for product in products or []:
        if hasattr(product, "__dataclass_fields__"):
            from dataclasses import asdict
            row = asdict(product)
        elif hasattr(product, "model_dump"):
            row = product.model_dump(mode="json")
        else:
            row = dict(product)
        price_before = row.get("price_before")
        price = row.get("price")
        discounted = row.get("discounted")
        if discounted is None:
            discounted = bool((row.get("discount") or 0) > 0 or
                              (price_before is not None and price is not None and price_before > price))
        category_path = row.get("category_path") or row.get("path") or " > ".join(
            str(row.get(key) or "") for key in ("category", "subcategory", "subsubcategory") if row.get(key))
        rows.append({
            "id": row.get("id"), "name": row.get("name", ""), "price": price,
            "brand": row.get("brand", ""),
            "category_path": category_path,
            "category": row.get("category", ""), "subcategory": row.get("subcategory", ""),
            "sub_id": row.get("sub_id", row.get("subcategory_id")),
            "price_before": price_before, "discounted": bool(discounted),
        })
    rows.sort(key=lambda row: (str(row.get("id", "")), json.dumps(row, ensure_ascii=False, sort_keys=True, default=str)))
    encoded = json.dumps(rows, ensure_ascii=False, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")
    return {"product_count": len(rows), "content_hash_sha256": hashlib.sha256(encoded).hexdigest()}


def _snapshot_difference(live_products, fixture_rows) -> dict:
    live = _snapshot_identity(live_products)
    fixture_ids = {int(row["id"]) for row in fixture_rows if row.get("id") is not None}
    live_ids = {int(p.id if hasattr(p, "id") else p.get("id"))
                for p in live_products if (p.id if hasattr(p, "id") else p.get("id")) is not None}
    return {**live, "fixture_product_count": len(fixture_rows),
            "ids_added": len(live_ids - fixture_ids), "ids_removed": len(fixture_ids - live_ids),
            "differs": live_ids != fixture_ids or live["content_hash_sha256"] != _snapshot_identity(fixture_rows)["content_hash_sha256"]}


def run_offline(mode: str, all_cases: bool = False) -> dict:
    cases = load_cases(reviewed_only=not all_cases)
    client = FakeClient.from_real_fixture(FIXTURE)
    tools = TixTools(client)
    tools.warmup(block=True)
    def run_case(case):
        return _retrieval_case(tools, case) if mode == "retrieval" else _cassette_case(tools, case)
    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(run_case, cases))
    snapshot_products = tools.catalog.products
    metrics = _evaluate(results, cases, mode=mode, snapshot_products=snapshot_products)
    snapshot = _snapshot_identity(snapshot_products)
    metrics["case_results"] = [{"id": c["id"], **snapshot, **r} for c, r in zip(cases, results)]
    metrics["status"] = "NO REVIEWED CASES; no gate claim" if metrics["evaluated_count"] == 0 else "measured"
    return metrics


class _LLMCapture:
    """Eval-only wrapper that records scrubbed model outputs without changing agent behavior."""
    def __init__(self, llm):
        self.llm = llm
        self.supports_stage_models = bool(getattr(llm, "supports_stage_models", False))
        self.case_id: str | None = None
        self.responses: list[dict] = []
        self.request_events: list[dict] = []
        self.rate_limits: list[float] = []
        self.sleep_events: list[dict] = []
        self.errors: list[dict] = []
        self.chat_ms = 0.0
        self.provider_requests = 0
        self.successful_calls = 0
        self.current_estimated_tokens = 0
        self.current_stage = "understand"
        self.next_wait_s = 0.0
        self.remaining_tokens: int | None = None
        self.remaining_requests: int | None = None
        self.reset_tokens_s: float | None = None
        self.reset_requests_s: float | None = None
        self.original_chat = getattr(llm, "chat", None)
        self.original_call = getattr(llm, "_call", None)
        self.original_sleep = getattr(llm, "_sleep", None)
        if callable(self.original_chat):
            llm.chat = self.chat
        if callable(self.original_call):
            original = self.original_call
            def counted_call(*args, **kwargs):
                self._pace_before_provider_call()
                self.provider_requests += 1
                return original(*args, **kwargs)
            llm._call = counted_call
        if callable(self.original_sleep):
            def recorded_sleep(seconds):
                started = time.perf_counter()
                self.original_sleep(seconds)
                self.sleep_events.append({"kind": "llm_cooldown_or_retry", "seconds": round(time.perf_counter() - started, 3)})
            llm._sleep = recorded_sleep
        self._install_http_capture()

    def _install_http_capture(self):
        client = getattr(self.llm, "_client", None)
        http_client = getattr(client, "_client", None)
        hooks = getattr(http_client, "event_hooks", None)
        if isinstance(hooks, dict):
            hook = self._response_hook
            hooks.setdefault("response", []).append(hook)
        try:
            endpoint = client.chat.completions
            original_create = endpoint.create
            def recorded_create(*args, **kwargs):
                before = len(self.request_events)
                started = time.perf_counter()
                model = kwargs.get("model")
                try:
                    response = original_create(*args, **kwargs)
                    usage = getattr(response, "usage", None)
                    event = self._request_event(before, model)
                    if event is not None:
                        event["tokens_in"] = getattr(usage, "prompt_tokens", None)
                        event["tokens_out"] = getattr(usage, "completion_tokens", None)
                        event["total_tokens"] = getattr(usage, "total_tokens", None)
                        details = getattr(usage, "completion_tokens_details", None)
                        event["reasoning_tokens"] = getattr(details, "reasoning_tokens", None)
                        event["token_counts_estimated"] = event["tokens_in"] is None or event["tokens_out"] is None
                    return response
                except Exception as exc:
                    event = self._request_event(before, model)
                    if event is not None:
                        event["error_type"] = type(exc).__name__
                        event["http_status"] = getattr(exc, "status_code", None)
                    raise
                finally:
                    event = self._request_event(before, model)
                    if event is not None:
                        event["elapsed_ms"] = round((time.perf_counter() - started) * 1000)
            endpoint.create = recorded_create
        except Exception:
            # SDK internals vary by version. The chat wrapper still records outputs and
            # the GroqLLM _call hook still counts provider attempts.
            return

    def _request_event(self, before: int, model: str | None) -> dict | None:
        if len(self.request_events) > before:
            event = self.request_events[-1]
            if model:
                event["model"] = trace.scrub(model, 80)
            return event
        event = {"case_id": self.case_id, "stage": self.current_stage, "model": trace.scrub(model or "", 80),
                 "estimated_tokens_in": self.current_estimated_tokens, "tokens_in": None,
                 "tokens_out": None, "total_tokens": None, "http_status": None,
                 "token_counts_estimated": True,
                 "remaining_tokens": None, "reset_tokens_s": None,
                 "remaining_requests": None, "reset_requests_s": None}
        self.request_events.append(event)
        return event

    def _response_hook(self, response):
        try:
            path = response.request.url.path
            if not path.endswith("/chat/completions"):
                return
            headers = response.headers
            get = lambda key: headers.get(key) or headers.get(key.lower())
            event = {"case_id": self.case_id, "stage": self.current_stage, "model": "", "estimated_tokens_in": self.current_estimated_tokens,
                     "tokens_in": None, "tokens_out": None, "total_tokens": None,
                     "token_counts_estimated": True,
                     "http_status": int(response.status_code),
                     "remaining_tokens": _integer_header(get("x-ratelimit-remaining-tokens")),
                     "reset_tokens_s": _duration_header(get("x-ratelimit-reset-tokens")),
                     "remaining_requests": _integer_header(get("x-ratelimit-remaining-requests")),
                     "reset_requests_s": _duration_header(get("x-ratelimit-reset-requests"))}
            try:
                body = response.json()
                usage = body.get("usage", {}) if isinstance(body, dict) else {}
                event["tokens_in"] = usage.get("prompt_tokens")
                event["tokens_out"] = usage.get("completion_tokens")
                event["total_tokens"] = usage.get("total_tokens")
                event["reasoning_tokens"] = (usage.get("completion_tokens_details") or {}).get("reasoning_tokens")
                if event["tokens_in"] is not None or event["tokens_out"] is not None:
                    event["token_counts_estimated"] = event["tokens_in"] is None or event["tokens_out"] is None
            except Exception:
                pass
            self.request_events.append(event)
            waits = []
            if event["remaining_tokens"] is not None and event["remaining_tokens"] < self.current_estimated_tokens:
                waits.append(event["reset_tokens_s"])
            if event["remaining_requests"] is not None and event["remaining_requests"] <= 0:
                waits.append(event["reset_requests_s"])
            waits = [x for x in waits if x is not None]
            if waits:
                self.next_wait_s = max(self.next_wait_s, max(waits))
            elif ((event["remaining_tokens"] is not None and event["remaining_tokens"] < self.current_estimated_tokens) or
                  (event["remaining_requests"] is not None and event["remaining_requests"] <= 0)):
                self.next_wait_s = max(self.next_wait_s, 60.0)
            if event["remaining_tokens"] is not None:
                self.remaining_tokens = event["remaining_tokens"]
            if event["remaining_requests"] is not None:
                self.remaining_requests = event["remaining_requests"]
            self.reset_tokens_s = event["reset_tokens_s"]
            self.reset_requests_s = event["reset_requests_s"]
        except Exception:
            return

    def _pace_before_provider_call(self):
        waits = []
        if self.remaining_tokens is not None and self.remaining_tokens < self.current_estimated_tokens:
            waits.append(self.reset_tokens_s)
        if self.remaining_requests is not None and self.remaining_requests <= 0:
            waits.append(self.reset_requests_s)
        wait_s = max((wait for wait in waits if wait is not None), default=0.0)
        if waits and wait_s <= 0:
            wait_s = 60.0
        if wait_s > 0:
            wait_s = min(wait_s, 3.0)
            started = time.perf_counter()
            time.sleep(wait_s)
            self.sleep_events.append({"kind": "token_pacing", "seconds": round(time.perf_counter() - started, 3)})
            self.next_wait_s = max(self.next_wait_s, wait_s)
            if self.remaining_tokens is not None:
                self.remaining_tokens = None
            if self.remaining_requests is not None:
                self.remaining_requests = None

    @staticmethod
    def _estimate_tokens(messages, tools) -> int:
        try:
            chars = len(json.dumps(messages, ensure_ascii=False, default=str))
            if tools:
                chars += len(json.dumps(tools, ensure_ascii=False, default=str))
            prompt_estimate = max(1, (chars + 3) // 4)
        except Exception:
            prompt_estimate = 1024
        completion_reserve = min(max(int(getattr(config, "LLM_MAX_TOKENS", 512)), 128), 512)
        return prompt_estimate + completion_reserve

    def chat(self, messages, tools=None, *args, **kwargs):
        started = time.perf_counter()
        first_prompt = str(messages[0].get("content", "")) if messages else ""
        self.current_stage = "respond" if "Candidates=" in first_prompt else "understand"
        self.current_estimated_tokens = self._estimate_tokens(messages, tools)
        try:
            if not callable(self.original_call):
                self.provider_requests += 1
            response = self.original_chat(messages, tools, *args, **kwargs)
            self.successful_calls += 1
            calls = response.get("tool_calls", []) if isinstance(response, dict) else []
            content = trace.scrub((response or {}).get("content", ""), 4000)
            clean_calls = _clean_eval(calls)
            self.responses.append({"case_id": self.case_id, "stage": self.current_stage, "content": content,
                                   "tool_calls": clean_calls})
            if self.request_events:
                latest = self.request_events[-1]
                if latest.get("tokens_out") is None:
                    output_text = content + json.dumps(clean_calls, ensure_ascii=False)
                    latest["tokens_out"] = max(0, (len(output_text) + 3) // 4)
            return response
        except RateLimited as exc:
            self.rate_limits.append(max(float(exc.retry_after), 0.0))
            self.errors.append({"type": "RateLimited", "message": trace.scrub(str(exc), 200)})
            raise
        except Exception as exc:
            self.errors.append({"type": type(exc).__name__, "message": trace.scrub(str(exc), 200)})
            raise
        finally:
            self.chat_ms += (time.perf_counter() - started) * 1000

    def reset(self, case_id: str | None = None):
        self.case_id = case_id
        self.responses.clear()
        self.request_events.clear()
        self.rate_limits.clear()
        self.sleep_events.clear()
        self.errors.clear()
        self.chat_ms = 0.0
        self.provider_requests = 0
        self.successful_calls = 0
        self.current_estimated_tokens = 0
        self.current_stage = "understand"
        self.next_wait_s = 0.0
        self.remaining_tokens = None
        self.remaining_requests = None
        self.reset_tokens_s = None
        self.reset_requests_s = None

    def case_responses(self) -> list[dict]:
        """Return an immutable-by-convention snapshot before the recorder is reused."""
        return [dict(row) for row in self.responses]


def _selected_live_cases(subset: str) -> list[dict]:
    all_cases = json.loads(CASES.read_text(encoding="utf-8"))
    reviewed = [c for c in all_cases if c.get("reviewed") is True and
                c.get("review_status", "approved") == "approved"]
    if subset == "full":
        return reviewed
    non_exact = [c for c in reviewed if "exact_name" not in c.get("tags", [])]
    exact = [c for c in reviewed if c.get("review_status", "approved") == "approved" and
             "exact_name" in c.get("tags", [])]
    exact = random.Random(20261121).sample(exact, min(25, len(exact)))
    chosen = {c["id"] for c in non_exact + exact}
    return [c for c in reviewed if c["id"] in chosen]


def _safe_record_text(value):
    return _clean_eval(value)


def _clean_eval(value, depth: int = 0):
    """Preserve full diagnostic text while scrubbing credentials/contact details."""
    if depth > 12:
        return "…"
    if isinstance(value, str):
        return trace.scrub(value, 5000)
    if isinstance(value, dict):
        return {str(key): ("[REDACTED]" if _sensitive_record_key(key) and item not in (None, "", False)
                           else _clean_eval(item, depth + 1)) for key, item in value.items()}
    if isinstance(value, (list, tuple, set, frozenset)):
        items = sorted(value, key=str) if isinstance(value, (set, frozenset)) else list(value)
        return [_clean_eval(item, depth + 1) for item in items[:250]]
    return value if value is None or isinstance(value, (bool, int, float)) else trace.scrub(value, 5000)


def _new_search_traces(previous_ids: set[str]) -> list[dict]:
    with trace._BUF_LOCK:
        return [dict(r) for r in trace._BUFFER if r.get("trace_id") not in previous_ids]


def _live_candidates(agent: SalesAgent, pipeline: str, session: Session, tool_args: list[dict],
                     search_traces: list[dict]) -> tuple[dict | None, list[dict]]:
    if agent._v2 is not None:
        spec = session.v2_query_spec
        if spec is None:
            return None, []
        return spec, list(session.v2_retrieved_candidates[:40])
    return None, []



def _understand_spec_from_capture(responses: list[dict], fallback):
    from agent.understand import QuerySpec
    for response in responses:
        parsed = first_json_object(response.get("content", ""))
        if parsed is None:
            continue
        if isinstance(parsed, dict) and "intent" in parsed and not any(k in parsed for k in ("reply", "show_ids")):
            try:
                return QuerySpec.model_validate(parsed).model_dump()
            except Exception as exc:
                logging.getLogger("tix.eval").warning("captured QuerySpec could not be normalized: %s", type(exc).__name__)
    return _safe_record_text(fallback)


def _constraint_details(case: dict, ids: list[int], reply: str, searched: bool,
                        violations: list[str], products: dict[int, dict]) -> list[dict]:
    descriptions = {
        "expected_ids_any": f"none of expected IDs {case.get('expected_ids_any')} appeared in shown IDs {ids}",
        "expected_path_contains": f"no shown product path matched {case.get('expected_path_contains')}",
        "forbidden_ids": f"forbidden IDs {sorted(set(case.get('forbidden_ids', [])) & set(ids))} were shown",
        "forbidden_path_contains": f"a shown path matched forbidden path text {case.get('forbidden_path_contains')}",
        "must_show_cards": "the case requires at least one shown card, but none was shown",
        "must_show_cards=false": f"the case forbids cards, but IDs {ids} were shown",
        "min_cards": f"shown {len(ids)} card(s), minimum is {case.get('min_cards')}",
        "must_not_search": f"search occurred={searched}; this case requires no search",
        "cards_price_min": f"at least one shown card is missing a price or below {case.get('cards_price_min')}",
        "cards_price_max": f"at least one shown card is missing a price or above {case.get('cards_price_max')}",
        "first_card_price_max": "first shown card is missing or exceeds the maximum price",
        "first_card_is_cheapest_of_kind": "first shown card is not tied for the minimum price among matching products in this snapshot",
        "first_card_ids": f"first shown ID is not one of {case.get('first_card_ids')}",
        "all_cards_discounted": "one or more shown cards are not discounted",
        "expected_match": f"structured match was not {case.get('expected_match')}",
        "reply_must_not_contain": f"reply contains one of {case.get('reply_must_not_contain')}",
        "expect_absent_reply": "reply does not clearly state that the requested item is unavailable",
        "expect_absent_forbidden_card": "an explicitly forbidden card was shown in an absence case",
        "expect_absent_forbidden_path": "a forbidden category path was shown in an absence case",
        "false_absence_reply": "reply claims unavailability despite an expected product/path",
    }
    return [{"type": key, "why": descriptions.get(key, f"invariant {key} failed"),
             "reply_excerpt": trace.scrub(reply, 500)} for key in violations]


def _collect_case(agent: SalesAgent, capture: _LLMCapture, pipeline: str, case: dict) -> dict:
    before_ids = set()
    with trace._BUF_LOCK:
        before_ids = {r.get("trace_id") for r in trace._BUFFER}
    session = Session()
    session.messages = [{"role": turn.get("role", "user"), "content": turn.get("content", ""),
                         **({"shown_ids": turn["shown_ids"]} if "shown_ids" in turn else {}),
                         **({"query_spec": turn["query_spec"]} if "query_spec" in turn else {})}
                        for turn in case.get("history", [])]
    if pipeline == "v2":
        if agent._v2 is None:
            from agent.orchestrator import V2Orchestrator
            agent._v2 = V2Orchestrator(agent.tools, agent.llm)
        # Evaluation records must always come from a fresh retrieval and response,
        # never from the orchestrator's per-agent result caches.
        agent._v2.cache_enabled = False
        for turn in reversed(case.get("history", [])):
            if turn.get("role") == "assistant" and isinstance(turn.get("query_spec"), dict):
                session.v2_query_spec = dict(turn["query_spec"])
                break
        if session.v2_query_spec is None and (case.get("query_spec") or {}).get("kinds") and any(
                turn.get("role") == "user" for turn in case.get("history", [])):
            session.v2_query_spec = dict(case["query_spec"])
    capture.reset(case["id"])
    started = time.perf_counter()
    run_ms = 0.0
    retry_wait_ms = 0.0
    attempts = 0
    final_rate_limited = False
    final_pending = False
    pending_eta = None
    while attempts < 2:
        attempts += 1
        rates_before = len(capture.rate_limits)
        cool_before = dict(getattr(capture.llm, "_cool", {}))
        attempt_started = time.perf_counter()
        agent.run(case["message"], session)
        run_ms += (time.perf_counter() - attempt_started) * 1000
        cool_after = getattr(capture.llm, "_cool", {})
        cooldown_now = getattr(capture.llm, "_now", time.monotonic)()
        increased = [max(0.0, float(deadline) - cooldown_now)
                     for model, deadline in cool_after.items()
                     if float(deadline) > float(cool_before.get(model, 0.0))]
        if increased and len(capture.rate_limits) == rates_before:
            capture.rate_limits.append(max(increased))
        if len(capture.rate_limits) == rates_before:
            break
        wait_requested = max(capture.rate_limits[-1], 0.0)
        if _rate_limit_is_pending(wait_requested):
            final_pending = True
            pending_eta = (datetime.now(timezone.utc) + timedelta(seconds=wait_requested)).isoformat()
            break
        if attempts == 2:
            final_rate_limited = True
            break
        wait_s = min(wait_requested, 3.0)
        if wait_s <= 0:
            wait_s = 1.0
        sleep_started = time.perf_counter()
        time.sleep(wait_s)
        capture.sleep_events.append({"kind": "runner_429_retry", "seconds": round(time.perf_counter() - sleep_started, 3)})
        retry_wait_ms += wait_s * 1000
        session = Session()
        session.messages = [{"role": turn.get("role", "user"), "content": turn.get("content", ""),
                             **({"shown_ids": turn["shown_ids"]} if "shown_ids" in turn else {}),
                             **({"query_spec": turn["query_spec"]} if "query_spec" in turn else {})}
                            for turn in case.get("history", [])]
        # Retain first attempt request/error evidence, but the second result replaces this session.
        # The capture remains cumulative so a successful retry still reports the rate-limit event.
    total_ms = (time.perf_counter() - started) * 1000
    search_traces = _new_search_traces(before_ids)
    latest = search_traces[-1] if search_traces else {}
    tool_args = []
    for response in capture.responses:
        for call in response.get("tool_calls", []) if isinstance(response.get("tool_calls"), list) else []:
            if call.get("name") == "search_products":
                raw = call.get("arguments", {})
                if isinstance(raw, str):
                    try:
                        raw = json.loads(raw)
                    except ValueError:
                        raw = {"_raw": raw}
                tool_args.append(raw if isinstance(raw, dict) else {"_raw": raw})
    query_spec, candidates = _live_candidates(agent, pipeline, session, tool_args, search_traces)
    query_spec = _understand_spec_from_capture(capture.responses, query_spec)
    shown_ids = [int(p["id"]) for p in (session.messages[-1].get("products", []) if session.messages else [])
                 if p.get("id") is not None]
    fixture_by_id = {int(p["id"]): p for p in json.loads(FIXTURE.read_text(encoding="utf-8"))}
    actual_by_id = {int(p.id): p for p in agent.tools.catalog.products if p.id is not None}
    for candidate in candidates:
        live = actual_by_id.get(int(candidate["id"]))
        row = fixture_by_id.get(int(candidate["id"]))
        if live is not None:
            candidate["category_path"] = live.path or ""
            candidate["price"] = live.price
        elif row:
            candidate["category_path"] = row.get("category_path", "")
            candidate["price"] = row.get("price")
    product_by_id = fixture_by_id
    accepted_ids = sorted(int(x) for x in (session.search_eligible or set()) if x is not None)
    error_info = [e for e in capture.errors if e.get("type") != "RateLimited"]
    if session.v2_error_type and not any(e.get("type") == session.v2_error_type for e in error_info):
        error_info.append({"type": session.v2_error_type, "message": "unexpected v2 LLM failure"})
    reply = session.messages[-1].get("content", "") if session.messages else ""
    searched = session.search_active
    outcome, reason = session.search_outcome, session.search_reason
    snapshot_products = agent.tools.catalog.products
    failed_constraints = _case_violations(case, {"ids": shown_ids, "reply": reply, "searched": searched,
                                                  "response_absent": session.v2_response_absent,
                                                  "response_match": session.v2_response_match,
                                                  "judgments": session.v2_judgments}, product_by_id,
                                      snapshot_products)
    if outcome in {"api_timeout", "api_incomplete", "verifier_unavailable", "rate_limited"} or reason in {
            "api_timeout", "api_incomplete", "verifier_unavailable", "invalid_arguments"}:
        error_info.append({"type": "search_infrastructure", "message": reason or outcome})
    if final_pending:
        status = "PENDING (rate limited)"
    elif final_rate_limited:
        status = "SKIPPED (rate limited)"
    elif error_info:
        status = "FAIL"
    elif failed_constraints:
        status = "FAIL"
    else:
        status = "PASS"
    llm_ms = capture.chat_ms
    token_usage_by_stage = {}
    for event in capture.request_events:
        stage = event.get("stage") or "unknown"
        usage = token_usage_by_stage.setdefault(stage, {"requests": 0, "tokens_in": 0, "tokens_out": 0,
                                                         "reasoning_tokens": 0})
        usage["requests"] += 1
        usage["tokens_in"] += event.get("tokens_in") or event.get("estimated_tokens_in") or 0
        usage["tokens_out"] += event.get("tokens_out") or 0
        usage["reasoning_tokens"] += event.get("reasoning_tokens") or 0
    return {
        "id": case["id"], "review_status": case.get("review_status", "approved"),
        **_snapshot_identity(snapshot_products),
        "message": trace.scrub(case.get("message", ""), 4000),
        "history": _safe_record_text(case.get("history", [])),
        "query_spec": _safe_record_text(query_spec), "tool_args": _safe_record_text(tool_args),
        "retrieved_candidates": candidates, "verified_ids": accepted_ids, "accepted_ids": accepted_ids,
        "shown_ids": shown_ids, "reply": trace.scrub(reply, 4000), "searched": searched,
        "outcome": outcome, "reason": reason,
        "response_absent": session.v2_response_absent,
        "response_match": session.v2_response_match,
        "judgments": _safe_record_text(session.v2_judgments),
        "candidate_prompt_stats": _safe_record_text(session.v2_prompt_stats) if pipeline == "v2" else {},
        "followup_trace": _safe_record_text(getattr(session, "v2_sort_trace", {})) if pipeline == "v2" else {},
        "llm_requests": capture.provider_requests,
        "llm_successful_calls": capture.successful_calls,
        "fast_path": bool(getattr(session, "v2_fast_path", False)) if pipeline == "v2" else False,
        "error_type": session.v2_error_type,
        "tokens_in": sum((r.get("tokens_in") or r.get("estimated_tokens_in") or 0)
                         for r in capture.request_events),
        "tokens_out": sum((r.get("tokens_out") or 0) for r in capture.request_events),
        "token_usage_by_stage": token_usage_by_stage,
        "request_tokens": [dict(r) for r in capture.request_events],
        "non_llm_ms": round(max(0.0, run_ms - llm_ms)), "total_ms": round(total_ms),
        "timing_split_ms": dict(session.v2_stage_timings) if pipeline == "v2" else {},
        "retries": max(0, capture.provider_requests - len(capture.responses)),
        "sleeps": [dict(row) for row in capture.sleep_events],
        "runner_retry_wait_ms": round(retry_wait_ms),
        "rate_limited": bool(capture.rate_limits) or bool(session.v2_rate_limited), "rate_limit_events": len(capture.rate_limits),
        "rate_limit_wait_s": round(sum(capture.rate_limits), 2),
        "pending_eta": pending_eta,
        "attempts": attempts, "infra_errors": error_info,
        "constraint_failures": _constraint_details(case, shown_ids, reply, searched, failed_constraints, product_by_id),
        # These lists must be copied: reset() clears the recorder for the next case.
        "status": status, "model_raw_json": capture.case_responses(),
        "trace": _clean_eval(latest) if latest else None,
    }


def _percentile(values: list[float], q: float) -> float | None:
    if not values:
        return None
    rows = sorted(values)
    return rows[min(len(rows) - 1, int((len(rows) - 1) * q + .999))]


def _rate_limit_is_pending(wait_seconds: float) -> bool:
    return float(wait_seconds) > 120.0


def _case_infra_error_type(record: dict) -> str | None:
    return next((str(error.get("type")) for error in record.get("infra_errors", [])
                 if error.get("type") != "RateLimited"), None)


def _live_metrics(records: list[dict], cases_by_id: dict[str, dict], selected_ids=None,
                  pipeline: str | None = None) -> dict:
    product_by_id = {int(p["id"]): p for p in json.loads(FIXTURE.read_text(encoding="utf-8"))}
    approved = [r for r in records if
                r.get("review_status", "approved") == "approved" and
                not cases_by_id.get(r["id"], {}).get("live_only")]
    denominator = ([cases_by_id[cid] for cid in selected_ids if cid in cases_by_id]
                   if selected_ids is not None else [cases_by_id[r["id"]] for r in approved if r["id"] in cases_by_id])
    denominator = [c for c in denominator if c.get("review_status", "approved") == "approved" and not c.get("live_only")]
    eligible = [r for r in approved if r.get("status") not in {"SKIPPED (rate limited)", "PENDING (rate limited)"} and
                not r.get("infra_errors")]
    expected_cases = []
    exact_expected_cases = []
    llm_expected_cases = []
    hits = exact_hits = llm_hits = 0
    false_absence = forbidden = 0
    token_totals_by_stage: dict[str, dict[str, float]] = {}
    failures_by_type: dict[str, int] = {k: 0 for k in (
        "min_cards", "price_bounds", "must_not_search", "expect_absent", "reply_must_not_contain",
        "all_cards_discounted", "false_absence", "forbidden_card", "expected_ids_any", "expected_path_contains", "other")}
    for record in eligible:
        case = cases_by_id[record["id"]]
        for stage, usage in (record.get("token_usage_by_stage") or {}).items():
            total = token_totals_by_stage.setdefault(stage, {"requests": 0, "tokens_in": 0,
                                                              "tokens_out": 0, "reasoning_tokens": 0})
            for key in total:
                total[key] += usage.get(key, 0) or 0
        if case.get("expected_ids_any") or case.get("expected_path_contains"):
            ids = set(record.get("shown_ids", []))
            id_hit = bool(set(case.get("expected_ids_any", [])) & ids)
            path_hit = any(product_by_id.get(pid, {}).get("category_path") and
                           any(normalize(expected) in normalize(product_by_id[pid]["category_path"])
                               for expected in case.get("expected_path_contains", []))
                           for pid in ids)
            hit = id_hit or path_hit
            expected_cases.append(record)
            hits += int(hit)
            if record.get("fast_path"):
                exact_expected_cases.append(record)
                exact_hits += int(hit)
            else:
                llm_expected_cases.append(record)
                llm_hits += int(hit)
        violations = {f.get("type") for f in record.get("constraint_failures", [])}
        forbidden_hit = bool(violations & {"forbidden_ids", "forbidden_path_contains",
                                           "expect_absent_forbidden_card", "expect_absent_forbidden_path"})
        forbidden += int(forbidden_hit)
        false_absence += int("false_absence_reply" in violations)
        for violation in violations:
            bucket = ("min_cards" if violation in {"min_cards", "must_show_cards", "must_show_cards=false"} else
                      "price_bounds" if violation in {"cards_price_min", "cards_price_max", "first_card_price_max"} else
                      "all_cards_discounted" if violation == "all_cards_discounted" else
                      "false_absence" if violation == "false_absence_reply" else
                      "expect_absent" if violation.startswith("expect_absent") else
                      "forbidden_card" if violation in {"forbidden_ids", "forbidden_path_contains"} else
                      violation if violation in failures_by_type else "other")
            failures_by_type[bucket] += 1
        if record.get("infra_errors"):
            failures_by_type["other"] += 1
    run_records = [r for r in records if r.get("status") not in {"SKIPPED (rate limited)", "PENDING (rate limited)"}]
    skipped = sum(r.get("status") in {"SKIPPED (rate limited)", "PENDING (rate limited)"} for r in records)
    pending = [r for r in records if r.get("status") == "PENDING (rate limited)"]
    unscored = max(0, len(denominator) - len(eligible))
    scored_pct = len(eligible) / len(denominator) if denominator else 0.0
    infra_types: dict[str, int] = {}
    for record in records:
        for error in record.get("infra_errors", []):
            error_type = str(error.get("type") or "UnknownError")
            infra_types[error_type] = infra_types.get(error_type, 0) + 1
    non_fast_records = [record for record in records if not record.get("fast_path") and
                        record.get("status") not in {"SKIPPED (rate limited)", "PENDING (rate limited)"}]
    llm_requests_outside_fast_path = sum(int(row.get("llm_requests", 0) or 0) for row in non_fast_records)
    zero_llm_invalid = pipeline == "v2" and bool(non_fast_records) and llm_requests_outside_fast_path == 0
    low_scoring_invalid = pipeline == "v2" and scored_pct < .8
    invalid_run = zero_llm_invalid or low_scoring_invalid
    return {
        "cases_run": len(run_records), "cases_skipped_rate_limited": skipped,
        "cases_pending_rate_limited": len(pending),
        "pending_cases": [{"id": r.get("id"), "eta": r.get("pending_eta")} for r in pending],
        "scored_percentage": round(scored_pct * 100, 1),
        "skipped_percentage": round((skipped / len(denominator) * 100) if denominator else 0.0, 1),
        "unscored_cases": unscored,
        "data_label": "DIRECTIONAL ONLY" if scored_pct < .8 else "SCORABLE",
        "selected_scoreable_cases": len(denominator),
        "scored_cases": len(eligible), "recall_at_5": hits / len(expected_cases) if expected_cases else None,
        "recall_at_5_overall": hits / len(expected_cases) if expected_cases else None,
        "recall_at_5_exact_name_fast_path": exact_hits / len(exact_expected_cases) if exact_expected_cases else None,
        "recall_at_5_exact_name_denominator": len(exact_expected_cases),
        "recall_at_5_llm_path": llm_hits / len(llm_expected_cases) if llm_expected_cases else None,
        "recall_at_5_llm_path_denominator": len(llm_expected_cases),
        "recall_denominator": len(expected_cases), "false_absence_count": false_absence,
        "forbidden_card_count": forbidden, "constraint_failures_by_type": failures_by_type,
        "infra_errors_by_type": infra_types,
        "llm_requests_outside_fast_path": llm_requests_outside_fast_path,
        "llm_successful_calls": sum(int(row.get("llm_successful_calls", 0) or 0) for row in records),
        "invalid_run": invalid_run,
        "invalid_run_reason": ("no LLM requests outside exact-name fast path" if zero_llm_invalid else
                               "fewer than 80% of cases scored" if low_scoring_invalid else ""),
        "avg_llm_requests_per_turn": (sum(r.get("llm_requests", 0) for r in eligible) / len(eligible)) if eligible else None,
        "avg_tokens_in_per_turn": (sum(r.get("tokens_in", 0) for r in eligible) / len(eligible)) if eligible else None,
        "avg_tokens_out_per_turn": (sum(r.get("tokens_out", 0) for r in eligible) / len(eligible)) if eligible else None,
        "avg_tokens_per_turn": (sum(r.get("tokens_in", 0) + r.get("tokens_out", 0) for r in eligible) / len(eligible)) if eligible else None,
        "p50_non_llm_ms": _percentile([r["non_llm_ms"] for r in eligible], .5),
        "p95_non_llm_ms": _percentile([r["non_llm_ms"] for r in eligible], .95),
        "p50_total_ms": _percentile([r["total_ms"] for r in eligible], .5),
        "p95_total_ms": _percentile([r["total_ms"] for r in eligible], .95),
        "stage_timing_p95_ms": {stage: _percentile([r.get("timing_split_ms", {}).get(stage, 0) for r in eligible], .95)
                                 for stage in ("understand", "retrieve", "respond")},
        "avg_tokens_by_stage": {stage: {key: round(value / max(len(eligible), 1), 2)
                                        for key, value in usage.items()}
                                for stage, usage in token_totals_by_stage.items()},
    }


_FIX_SUGGESTIONS = {
    "UNDERSTAND": "Review the understanding prompt/few-shot examples or QuerySpec fields; avoid hard-coded Arabic rules.",
    "RETRIEVE": "Tune lexical/embedding retrieval weights or candidate count so the expected item reaches top 20; do not add a new gate.",
    "SELECT": "Improve the grounded response prompt or candidate presentation so the model selects the relevant retrieved item.",
    "CASE": "Correct the evaluation expectation against the snapshot evidence, then re-review that case.",
    "INFRA": "Improve retry/timeout/parsing observability or pacing; do not count this infrastructure event as a product miss.",
}


def _diagnose(record: dict, case: dict) -> tuple[str, str]:
    if record.get("infra_errors"):
        return "INFRA", _FIX_SUGGESTIONS["INFRA"]
    failures = {f.get("type") for f in record.get("constraint_failures", [])}
    candidates = {int(p["id"]) for p in record.get("retrieved_candidates", []) if p.get("id") is not None}
    shown = set(record.get("shown_ids", []))
    expected = {int(x) for x in case.get("expected_ids_any", [])}
    fixture = {int(p["id"]): p for p in json.loads(FIXTURE.read_text(encoding="utf-8"))}
    expected_paths = [normalize(x) for x in case.get("expected_path_contains", [])]
    matching_paths = [p for p in fixture.values() if p.get("category_path") and any(
        path in normalize(p["category_path"]) for path in expected_paths)]
    if expected and expected & set(case.get("forbidden_ids", [])):
        return "CASE", _FIX_SUGGESTIONS["CASE"]
    if expected_paths and not matching_paths:
        return "CASE", _FIX_SUGGESTIONS["CASE"]
    # If the product that should have been shown never reached the response
    # candidate list, the failure happened in retrieval regardless of phrasing.
    if expected and not (expected & candidates):
        return "RETRIEVE", _FIX_SUGGESTIONS["RETRIEVE"]
    if expected_paths and not any(int(p["id"]) in candidates for p in matching_paths):
        return "RETRIEVE", _FIX_SUGGESTIONS["RETRIEVE"]
    if expected & candidates or (expected_paths and any(int(p["id"]) in candidates for p in matching_paths)):
        return "SELECT", _FIX_SUGGESTIONS["SELECT"]
    spec = record.get("query_spec")
    if case.get("all_cards_discounted") and isinstance(spec, dict) and (
            spec.get("intent") == "chat" or not spec.get("only_discounted")):
        return "UNDERSTAND", _FIX_SUGGESTIONS["UNDERSTAND"]
    kinds = record.get("query_spec")
    if isinstance(kinds, dict):
        search_terms = " ".join(str(x) for x in kinds.get("kinds", []))
    else:
        args = record.get("tool_args") or []
        search_terms = " ".join(str(q) for a in args for q in (a.get("product_types", []) + a.get("queries", [])))
    target_terms = " ".join(fixture[pid].get("name", "") for pid in expected if pid in fixture)
    target_terms += " " + " ".join(x for p in matching_paths for x in [p.get("category_path", "")])
    target_tokens = set(normalize(target_terms).split())
    query_tokens = set(normalize(search_terms).split())
    if target_tokens and not target_tokens & query_tokens and expected:
        return "UNDERSTAND", _FIX_SUGGESTIONS["UNDERSTAND"]
    if failures & {"reply_must_not_contain", "expect_absent_reply", "must_not_search", "must_show_cards", "must_show_cards=false"}:
        return "SELECT", _FIX_SUGGESTIONS["SELECT"]
    return "RETRIEVE", _FIX_SUGGESTIONS["RETRIEVE"]


def _first_reply_gate(records: list[dict], cases_by_id: dict[str, dict]) -> dict[str, str]:
    target_messages = ("عايز هدوم", "عايز طقم", "ايز هدوم")
    output = {}
    for message in target_messages:
        case = next((c for c in cases_by_id.values() if c.get("message") == message), None)
        record = next((r for r in records if case and r.get("id") == case.get("id")), None)
        output[message] = ("NOT EVALUATED (case not in subset)" if record is None else
                           "SKIPPED (rate limited)" if record.get("status") == "SKIPPED (rate limited)" else
                           "PASS" if record.get("shown_ids") else "FAIL")
    return output


def _live_failure_report(records: list[dict], cases_by_id: dict[str, dict], pipeline: str) -> list[dict]:
    reports = []
    for record in records:
        if record.get("status") == "SKIPPED (rate limited)":
            continue
        case = cases_by_id.get(record["id"], {})
        if case.get("review_status") == "rejected" or record.get("review_status") == "rejected":
            continue
        if not record.get("constraint_failures") and not record.get("infra_errors"):
            continue
        classification, fix = _diagnose(record, case)
        report = {"pipeline": pipeline, "message": record.get("message"),
                  "QuerySpec": record.get("query_spec"), "tool_args": record.get("tool_args"),
                  "top10_retrieved_candidates": record.get("retrieved_candidates", [])[:10],
                  "model_raw_json": record.get("model_raw_json"), "judgments": record.get("judgments"),
                  "shown_ids": record.get("shown_ids"),
                  "constraint_failures": record.get("constraint_failures"), "infra_errors": record.get("infra_errors"),
                  "classification": classification, "proposed_fix": fix}
        reports.append(report)
    return reports


def _table_and_gates(summaries: dict[str, dict], first_replies: dict[str, dict]) -> tuple[str, list[dict]]:
    pipelines = ["v2"] if "v2" in summaries else list(summaries)
    headers = ["Metric", *pipelines]
    keys = [
        ("Cases run / skipped", lambda s: f"{s.get('cases_run', 0)} / {s.get('cases_skipped_rate_limited', 0)}"),
        ("Skipped percentage", lambda s: f"{s.get('skipped_percentage', 0):.1f}%"),
        ("Recall@5 overall", lambda s: "n/a" if s.get("recall_at_5_overall", s.get("recall_at_5")) is None else
         f"{s.get('recall_at_5_overall', s.get('recall_at_5')):.1%}"),
        ("Recall@5 exact-name fast path", lambda s: "n/a" if s.get("recall_at_5_exact_name_fast_path") is None else
         f"{s['recall_at_5_exact_name_fast_path']:.1%}"),
        ("Recall@5 LLM path", lambda s: "n/a" if s.get("recall_at_5_llm_path") is None else
         f"{s['recall_at_5_llm_path']:.1%}"),
        ("Infra errors by type", lambda s: json.dumps(s.get("infra_errors_by_type", {}), ensure_ascii=False, sort_keys=True)),
        ("False-absence count", lambda s: str(s.get("false_absence_count", 0))),
        ("Forbidden-card count", lambda s: str(s.get("forbidden_card_count", 0))),
        ("Constraint failures by type", lambda s: json.dumps(s.get("constraint_failures_by_type", {}), ensure_ascii=False, sort_keys=True)),
        ("Avg LLM requests/turn", lambda s: "n/a" if s.get("avg_llm_requests_per_turn") is None else f"{s['avg_llm_requests_per_turn']:.2f}"),
        ("Avg tokens/turn (in + out)", lambda s: "n/a" if s.get("avg_tokens_per_turn") is None else f"{s['avg_tokens_per_turn']:.0f} ({s.get('avg_tokens_in_per_turn', 0):.0f} + {s.get('avg_tokens_out_per_turn', 0):.0f})"),
        ("Non-LLM p50 / p95 ms", lambda s: f"{s.get('p50_non_llm_ms')} / {s.get('p95_non_llm_ms')}"),
        ("Understand / retrieve / respond p95 ms", lambda s: json.dumps(s.get("stage_timing_p95_ms", {}), sort_keys=True)),
        ("Average tokens by LLM stage", lambda s: json.dumps(s.get("avg_tokens_by_stage", {}), sort_keys=True)),
        ("Total p50 / p95 ms", lambda s: f"{s.get('p50_total_ms')} / {s.get('p95_total_ms')}"),
    ]
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    if any(s.get("data_label") == "DIRECTIONAL ONLY" for s in summaries.values()):
        lines.append("| Data sufficiency | " + " | ".join(
            f"**{summaries[p].get('data_label')}** ({summaries[p].get('scored_percentage', 0):.1f}% scored; skipped {summaries[p].get('skipped_percentage', 0):.1f}%)"
            for p in pipelines) + " |")
    for label, formatter in keys:
        lines.append(f"| {label} | " + " | ".join(formatter(summaries[p]) for p in pipelines) + " |")
    gates = []
    if "v2" not in summaries:
        return "\n".join(lines), gates
    v2 = summaries["v2"]
    if v2.get("invalid_run"):
        return "\n".join(lines), gates

    def add(name, passed, detail):
        gates.append({"gate": name, "status": "PASS" if passed is True else "FAIL" if passed is False else "NOT EVALUATED",
                      "detail": detail})

    llm_recall = v2.get("recall_at_5_llm_path")
    add("LLM-path recall@5 >= 95%", None if llm_recall is None else llm_recall >= .95,
        f"{llm_recall if llm_recall is not None else 'no data'} over {v2.get('recall_at_5_llm_path_denominator', 0)} expected LLM-path cases")
    add("false-absence = 0", v2.get("false_absence_count", 0) == 0, str(v2.get("false_absence_count", 0)))
    add("forbidden-card = 0", v2.get("forbidden_card_count", 0) == 0, str(v2.get("forbidden_card_count", 0)))
    for message, status in first_replies.get("v2", {}).items():
        add(f"first reply shows cards: {message}", True if status == "PASS" else False if status == "FAIL" else None, status)
    p95_non_llm = v2.get("p95_non_llm_ms")
    add("non-LLM p95 < 500 ms", None if p95_non_llm is None else p95_non_llm < 500, str(p95_non_llm))
    p95_total = v2.get("p95_total_ms")
    add("end-to-end p95 < 5000 ms", None if p95_total is None else p95_total < 5000, str(p95_total))
    avg_requests = v2.get("avg_llm_requests_per_turn")
    add("avg LLM requests <= 1.7", None if avg_requests is None else avg_requests <= 1.7, str(avg_requests))
    return "\n".join(lines), gates

def report_live_result(baseline: dict) -> None:
    metrics = baseline.get("metrics", {})
    if metrics.get("data_label") == "DIRECTIONAL ONLY":
        print(f"\n*** DIRECTIONAL ONLY: {metrics.get('scored_percentage', 0):.1f}% scored; "
              f"{metrics.get('skipped_percentage', 0):.1f}% skipped by rate limits. ***")
    print(f"\n{baseline['pipeline']} smoke metrics:")
    print(json.dumps(baseline["metrics"], ensure_ascii=False, indent=2))
    if baseline.get("failures"):
        print(f"\n{len(baseline['failures'])} failed case(s) for {baseline['pipeline']}:")
        for failure in baseline["failures"]:
            print(json.dumps(failure, ensure_ascii=False, indent=2))
    else:
        print(f"No failed cases for {baseline['pipeline']}.")
    if baseline.get("pipeline") == "v2" and metrics.get("invalid_run"):
        print("\nINVALID RUN: no LLM call succeeded")
        table, _ = _table_and_gates({"v2": metrics}, {"v2": baseline.get("first_reply_cards", {})})
        print("\nv2 metrics table (invalid run; gates suppressed)")
        print(table)
        return
    if baseline["subset"] != "smoke":
        return
    if not baseline.get("complete"):
        print(f"Smoke is incomplete; {baseline.get('blocked_reason') or ''}")
        return
    table, gates = _table_and_gates({"v2": metrics}, {"v2": baseline.get("first_reply_cards", {})})
    print("\nv2 metrics table")
    print(table)
    print("\nV2 gates:")
    for gate in gates:
        print(f"{gate['status']}: {gate['gate']} ({gate['detail']})")


def run_live_pipeline(pipeline: str, subset: str, pause: float, resume: bool = False,
                      only: list[str] | None = None) -> dict:
    import config
    if pipeline != "v2":
        raise ValueError("Only the v2 pipeline is supported")
    results_dir = ROOT / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    if resume:
        existing = []
        for candidate in sorted(results_dir.glob(f"{pipeline}_*.jsonl"), key=lambda p: p.stat().st_mtime):
            try:
                first = next(json.loads(line) for line in candidate.read_text(encoding="utf-8").splitlines() if line.strip())
            except (StopIteration, ValueError):
                continue
            if first.get("subset") == subset:
                existing.append(candidate)
        if existing:
            output = existing[-1]
            records = []
            for line in output.read_text(encoding="utf-8").splitlines():
                try:
                    records.append(json.loads(line))
                except ValueError:
                    continue
        else:
            # --resume is also a safe way to start when no matching run exists.
            stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
            output = results_dir / f"{pipeline}_{stamp}.jsonl"
            records = []
    else:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        output = results_dir / f"{pipeline}_{stamp}.jsonl"
        records = []
    cases = _selected_live_cases(subset)
    if only:
        wanted = list(dict.fromkeys(case_id.strip() for case_id in only if case_id.strip()))
        by_id = {case["id"]: case for case in _selected_live_cases("full")}
        missing = [case_id for case_id in wanted if case_id not in by_id]
        if missing:
            raise ValueError("Unknown or ineligible case id(s): " + ", ".join(missing))
        cases = [by_id[case_id] for case_id in wanted]
    def auth_failure(row):
        return any("authentication failed (401)" in str(err.get("message", ""))
                   for err in row.get("infra_errors", []))
    completed = {r.get("id") for r in records if r.get("status") not in
                 {"SKIPPED (rate limited)", "PENDING (rate limited)"}}
    pending = [case for case in cases if case["id"] not in completed]
    agent = SalesAgent()
    capture = _LLMCapture(agent.llm)
    logging.getLogger("tix.search_audit").setLevel(logging.ERROR)
    logging.getLogger("tix.llm").setLevel(logging.ERROR)
    logging.getLogger("tix.agent").setLevel(logging.ERROR)
    warmup_started = time.perf_counter()
    agent.warmup(block=True)
    catalog = getattr(getattr(agent, "tools", None), "catalog", None)
    if catalog is not None:
        fixture_rows = json.loads(FIXTURE.read_text(encoding="utf-8"))
        snapshot_diff = _snapshot_difference(catalog.products, fixture_rows)
        if snapshot_diff["differs"]:
            print("WARNING live snapshot differs from tests/fixtures/snapshot_real.json: "
                  f"live_products={snapshot_diff['product_count']} fixture_products={snapshot_diff['fixture_product_count']} "
                  f"ids_added={snapshot_diff['ids_added']} ids_removed={snapshot_diff['ids_removed']}", flush=True)
    if pipeline == "v2" and getattr(agent, "_v2", None) is not None:
        agent._v2.cache_enabled = False
    v2_orchestrator = getattr(agent, "_v2", None)
    warm_index = (v2_orchestrator.index.get(agent.tools.catalog.products, agent.tools.catalog.version)
                  if v2_orchestrator and hasattr(agent, "tools") else None)
    warm_embedder = warm_index.retriever_info().get("embedder", "unknown") if warm_index else "unavailable"
    print(f"{pipeline} warm-up complete in {time.perf_counter() - warmup_started:.2f}s; embedder={warm_embedder}",
          flush=True)
    blocked_reason = None
    def save_case(case, index, total, second_pass=False):
        row = _collect_case(agent, capture, pipeline, case)
        row["subset"] = subset
        row["second_pass"] = second_pass
        row["timestamp"] = datetime.now(timezone.utc).isoformat()
        with output.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(_clean_eval(row), ensure_ascii=False, separators=(",", ":")) + "\n")
            stream.flush()
            import os
            os.fsync(stream.fileno())
        if pipeline == "v2":
            cassettes = ROOT / "cassettes"
            cassettes.mkdir(parents=True, exist_ok=True)
            cassette_path = cassettes / f"understand_{datetime.now(timezone.utc):%Y-%m-%d}.jsonl"
            cassette = {"id": row["id"], "message": row.get("message"),
                        "query_spec": row.get("query_spec"), "status": row.get("status"),
                        "timestamp": row["timestamp"]}
            with cassette_path.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(_clean_eval(cassette), ensure_ascii=False, separators=(",", ":")) + "\n")
                stream.flush()
        records.append(row)
        print(f"{pipeline} {index + 1}/{total} {case['id']}: {row['status']} shown={row['shown_ids']} "
              f"rate_limited={row['rate_limited']} tokens={row['tokens_in']}/{row['tokens_out']} "
              f"stage_ms={row.get('timing_split_ms')} total_ms={row['total_ms']}", flush=True)
        if row.get("status") == "FAIL":
            print("FAILED CASE DETAIL " + json.dumps({
                "message": row.get("message"),
                "raw_understand_json": [r for r in row.get("model_raw_json", []) if r.get("stage") == "understand"],
                "normalized_spec": row.get("query_spec"), "top10_candidates": row.get("retrieved_candidates", [])[:10],
                "judgments": row.get("judgments"), "shown_ids": row.get("shown_ids"),
                "followup_trace": row.get("followup_trace"),
                "broken_constraints": row.get("constraint_failures"),
            }, ensure_ascii=False), flush=True)
        return row

    infra_streak_type = None
    infra_streak_count = 0
    for old_record in records:
        old_type = _case_infra_error_type(old_record)
        if old_type and old_type == infra_streak_type:
            infra_streak_count += 1
        elif old_type:
            infra_streak_type, infra_streak_count = old_type, 1
        else:
            infra_streak_type, infra_streak_count = None, 0

    def update_infra_streak(row):
        nonlocal infra_streak_type, infra_streak_count
        error_type = _case_infra_error_type(row)
        if error_type and error_type == infra_streak_type:
            infra_streak_count += 1
        elif error_type:
            infra_streak_type, infra_streak_count = error_type, 1
        else:
            infra_streak_type, infra_streak_count = None, 0
        if infra_streak_count >= 3:
            reason = f"Aborted: {error_type} occurred in 3 consecutive cases."
            print(reason, flush=True)
            return reason
        return None

    for index, case in enumerate(pending):
        row = save_case(case, index, len(pending))
        streak_abort = update_infra_streak(row)
        if streak_abort:
            blocked_reason = streak_abort
            break
        if auth_failure(row):
            blocked_reason = "Groq authentication returned HTTP 401; remaining cases were not sent."
            break
        if index + 1 < len(pending):
            pacing_wait = max(pause, capture.next_wait_s)
            if pacing_wait <= 120:
                time.sleep(pacing_wait)
    # A second, slower pass gets one more chance to recover rate-limited cases.
    if blocked_reason is None:
        first_pass_latest = {}
        for row in records:
            first_pass_latest[row["id"]] = row
        retry_cases = [case for case in cases if first_pass_latest.get(case["id"], {}).get("status") in
                       {"SKIPPED (rate limited)", "PENDING (rate limited)"}
                       and not first_pass_latest[case["id"]].get("second_pass")]
        for index, case in enumerate(retry_cases):
            prior = first_pass_latest[case["id"]]
            wait = max(20.0, pause, capture.next_wait_s,
                       float(prior.get("rate_limit_wait_s", 0.0) or 0.0))
            if prior.get("status") == "PENDING (rate limited)" or _rate_limit_is_pending(wait):
                eta_wait = max(wait, float(prior.get("rate_limit_wait_s", 0.0) or 0.0))
                row = {**prior, "status": "PENDING (rate limited)", "second_pass": True,
                       "pending_eta": (datetime.now(timezone.utc) + timedelta(seconds=eta_wait)).isoformat()}
                with output.open("a", encoding="utf-8") as stream:
                    stream.write(json.dumps(_clean_eval(row), ensure_ascii=False, separators=(",", ":")) + "\n")
                    stream.flush()
                records.append(row)
                print(f"{pipeline} {index + 1}/{len(retry_cases)} {case['id']}: PENDING (rate limited, "
                      f"eta={row['pending_eta']})", flush=True)
                continue
            print(f"{pipeline} second pass {index + 1}/{len(retry_cases)} {case['id']}: waiting {wait:.1f}s", flush=True)
            time.sleep(wait)
            row = save_case(case, index, len(retry_cases), second_pass=True)
            streak_abort = update_infra_streak(row)
            if streak_abort:
                blocked_reason = streak_abort
                break
            if auth_failure(row):
                blocked_reason = "Groq authentication returned HTTP 401; remaining cases were not sent."
                break
    # A resumed file can contain an earlier skipped row and its retry; latest result wins.
    latest: dict[str, dict] = {}
    for row in records:
        latest[row["id"]] = row
    records = [latest[c["id"]] for c in cases if c["id"] in latest]
    cases_by_id = {case["id"]: case for case in json.loads(CASES.read_text(encoding="utf-8"))}
    metrics = _live_metrics(records, cases_by_id, [c["id"] for c in cases], pipeline=pipeline)
    if metrics.get("pending_cases"):
        print("Pending cases (rate limited): " + json.dumps(metrics["pending_cases"], ensure_ascii=False), flush=True)
    failures = _live_failure_report(records, cases_by_id, pipeline)
    baseline = {"pipeline": pipeline, "subset": subset, "records_file": str(output.relative_to(ROOT.parent)),
                "reviewed_selected": len(cases), "completed_records": len(records),
                "complete": len(records) == len(cases), "blocked_reason": blocked_reason,
                "case_ids": [c["id"] for c in cases], "metrics": metrics,
                "first_reply_cards": _first_reply_gate(records, cases_by_id), "failures": failures}
    baseline_path = ROOT / f"baseline_{pipeline}.json"
    baseline_path.write_text(json.dumps(_clean_eval(baseline), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return baseline


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("retrieval", "cassette"), default="retrieval")
    parser.add_argument("--all", action="store_true", help="Run unreviewed cases for exploration; never score them")
    parser.add_argument("--live", action="store_true", help="Run a paced, resumable live pipeline evaluation")
    parser.add_argument("--pipeline", choices=("v2",), default="v2")
    parser.add_argument("--subset", choices=("smoke", "full"), default="smoke")
    parser.add_argument("--resume", action="store_true", help="Resume the latest JSONL for this pipeline and subset")
    parser.add_argument("--pause", type=float, default=8.0)
    parser.add_argument("--only", help="Comma-separated case id(s) to run, for example cheapest-followup")
    args = parser.parse_args()
    if args.live:
        result = run_live_pipeline(args.pipeline, args.subset, max(0.0, args.pause), args.resume,
                                   [part.strip() for part in args.only.split(",") if part.strip()] if args.only else None)
        report_live_result(result)
        return
    result = run_offline(args.mode, args.all)
    print(json.dumps({k: v for k, v in result.items() if k != "case_results"}, ensure_ascii=False, indent=2))
    for row in result["case_results"]:
        print(f"{row['id']}: ids={row['ids']} outcome={row['outcome']} elapsed_ms={row['elapsed_ms']}")


if __name__ == "__main__":
    main()
