"""Search diagnostics (Fix 5): ONE structured JSON log line per customer search, plus an owner-only readable report.

Why: when the agent says it cannot find a product the store owner must be able to tell WHY (slow/incomplete API, snapshot
gaps, type-gate rejection, verifier rejection, rate limits) and which endpoint to investigate with the TIX data team.

Design rules
  * Observation only. Nothing here feeds back into matching, ranking, gating, verification or customer text. Every public
    helper swallows its own errors, and is a no-op when no trace is active (tests, scripts, direct tool calls).
  * Extends the existing audit logging: the line goes to logger ``tix.search_audit.trace`` (a child of ``tix.search_audit``,
    so ``chat_cli.py --diagnostics`` and any handler already attached to the audit logger pick it up).
  * Nothing sensitive is logged: secrets (env values and token patterns) are redacted, customer contact details are masked,
    long fields are truncated (see ``scrub``).
  * The owner report exists only when the environment variable OWNER_MODE=1. It is reachable from chat_cli.py --owner and
    from nowhere else: no tool schema, no UI and no customer message can call it.
"""
from __future__ import annotations

import contextvars
import csv
import functools
import json
import logging
import os
import re
import threading
import time
import uuid
from collections import Counter, deque
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

from tix import endpoints as ep

LOG = logging.getLogger("tix.search_audit.trace")
TURN_LOG = logging.getLogger("tix.agent.events")
_dbg = logging.getLogger("tix.trace")

SCHEMA_VERSION = 1
MAX_TEXT = 200          # customer text / free text fields
MAX_NAME = 80           # product names, leaf labels
MAX_ERR = 160           # error strings
MAX_REJECTIONS = 20     # rejected products logged per search (type gate + verifier together)
MAX_API_CALLS = 40
MAX_IDS = 10
SLOW_MS = 3000          # an API call slower than this is reported as a data gap
OWNER_ENV = "OWNER_MODE"

_SEARCH: contextvars.ContextVar = contextvars.ContextVar("tix_search_trace", default=None)
_TURN: contextvars.ContextVar = contextvars.ContextVar("tix_turn_trace", default=None)
_LLM_CALL: contextvars.ContextVar = contextvars.ContextVar("tix_llm_call", default=None)
_BUFFER: deque = deque(maxlen=20)   # scrubbed records of the latest searches (owner report source)
_BUF_LOCK = threading.Lock()


class OwnerModeDisabled(PermissionError):
    """The owner report was requested without OWNER_MODE=1."""


def _safe(default=None):
    """Diagnostics must never break a customer turn."""
    def deco(fn):
        @functools.wraps(fn)
        def wrapper(*a, **kw):
            try:
                return fn(*a, **kw)
            except Exception:  # noqa: BLE001
                _dbg.debug("trace helper %s failed", fn.__name__, exc_info=True)
                return default
        return wrapper
    return deco


# ---------------------------------------------------------------------------------------------- scrubbing
_SECRET_KEY = re.compile(r"(?i)(api[_-]?key|token|secret|passw|authorization|credential)")
_SECRET_ENV = re.compile(r"(?i)(key|token|secret|passw|credential|auth)")
_PATTERNS = [
    (re.compile(r"\bgsk_[A-Za-z0-9]{8,}"), "[REDACTED]"),
    (re.compile(r"\bsk-[A-Za-z0-9_\-]{8,}"), "[REDACTED]"),
    (re.compile(r"(?i)\bbearer\s+[A-Za-z0-9._~+/=\-]{6,}"), "Bearer [REDACTED]"),
    (re.compile(r"\beyJ[A-Za-z0-9_\-]{8,}\.[A-Za-z0-9_\-]{8,}\.[A-Za-z0-9_\-]*"), "[REDACTED]"),
    (re.compile(r"(?i)\b(api[_-]?key|access[_-]?token|auth[_-]?token|token|secret|password|passwd|authorization)(\s*[=:]\s*)[^\s&,;\"']+"),
     r"\1\2[REDACTED]"),
]
_EMAIL = re.compile(r"[\w.+\-]+@[\w\-]+(?:\.[\w\-]+)+")
_PHONES = [re.compile(r"\+\d[\d ()\-]{7,}\d"),                                # +20 102 401 1971
           re.compile(r"(?<!\d)0\d{2}[ \-.]?\d{4}[ \-.]?\d{4}(?!\d)"),         # 010 1234 5678
           re.compile(r"(?<!\d)\d{2,4}[\-.]\d{3,4}[\-.]\d{3,4}(?!\d)")]        # 02-1234-5678
_LONG_NUMBER = re.compile(r"\d{8,}")  # \d is Unicode: Arabic-Indic digits too (card / phone / id numbers)


def _secret_values() -> list[str]:
    vals: set[str] = set()
    for k, v in os.environ.items():
        if _SECRET_ENV.search(k) and isinstance(v, str) and len(v.strip()) >= 8:
            vals.add(v.strip())
    try:
        import config
        for v in (getattr(config, "TIX_ACCESS_TOKEN", ""), os.environ.get("GROQ_API_KEY") or config.get_groq_key()):
            if isinstance(v, str) and len(v.strip()) >= 8:
                vals.add(v.strip())
    except Exception:  # noqa: BLE001
        pass
    return sorted(vals, key=len, reverse=True)


def scrub(value, limit: int = MAX_TEXT, _secrets: list[str] | None = None) -> str:
    """Redact secrets, mask customer contact details, truncate. Safe on any input."""
    try:
        t = value if isinstance(value, str) else str(value)
        for secret in (_secret_values() if _secrets is None else _secrets):
            t = t.replace(secret, "[REDACTED]")
        for pat, repl in _PATTERNS:
            t = pat.sub(repl, t)
        t = _EMAIL.sub("[email]", t)
        for pat in _PHONES:
            t = pat.sub("[phone]", t)
        t = _LONG_NUMBER.sub("[number]", t)
        return t if len(t) <= limit else t[: max(limit - 1, 0)] + "…"
    except Exception:  # noqa: BLE001
        return "[unprintable]"


def clean(obj, depth: int = 0, _secrets: list[str] | None = None):
    """Recursively scrub a record (strings scrubbed, big lists capped, values under secret-looking keys redacted)."""
    if depth > 8:
        return "…"
    secrets = _secret_values() if _secrets is None else _secrets
    if isinstance(obj, str):
        return scrub(obj, MAX_TEXT, secrets)
    if isinstance(obj, dict):
        return {str(k): ("[REDACTED]" if _SECRET_KEY.search(str(k)) and v not in (None, "", False) else clean(v, depth + 1, secrets))
                for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set, frozenset)):
        items = sorted(obj, key=str) if isinstance(obj, (set, frozenset)) else list(obj)
        return [clean(v, depth + 1, secrets) for v in items[:60]]
    if obj is None or isinstance(obj, (bool, int, float)):
        return obj
    return scrub(obj, MAX_TEXT, secrets)


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"


# ---------------------------------------------------------------------------------------------- state objects
class TurnTrace:
    """One customer message: LLM usage plus the searches it triggered."""

    def __init__(self, user_text: str):
        self.started_monotonic = time.perf_counter()
        self.request_id = uuid.uuid4().hex
        self.user_text = user_text
        self.lock = threading.Lock()
        self.searches: list[SearchTrace] = []
        self.calls: Counter = Counter()        # logical LLM calls: converse / verify
        self.provider_requests = 0             # requests that actually reached the provider (GroqLLM hook)
        self.models: Counter = Counter()
        self.tokens_in = 0
        self.tokens_out = 0
        self.reasoning_tokens = 0
        self.rate_limit_hits = 0               # HTTP 429s from the LLM provider
        self.rate_limited: list[dict] = []
        self.errors: list[str] = []
        self.failures: list[str] = []          # exception types that ended an LLM call (e.g. RateLimited)
        self.error_type: str | None = None
        self.llm_calls: list[dict] = []

    def llm_summary(self) -> dict:
        with self.lock:
            return {"total_calls": sum(self.calls.values()), "calls": dict(self.calls),
                    "provider_requests": self.provider_requests, "models": dict(self.models),
                    "tokens_in": self.tokens_in, "tokens_out": self.tokens_out,
                    "reasoning_tokens": self.reasoning_tokens,
                    "rate_limit_hits": self.rate_limit_hits, "rate_limited_models": list(self.rate_limited[:6]),
                    "errors": list(self.errors[:6]), "failures": list(self.failures[:6]),
                    "error_type": self.error_type,
                    "call_details": [dict(x) for x in self.llm_calls[:20]]}


class SearchTrace:
    def __init__(self, turn: TurnTrace | None, user_text: str, tool_args: dict):
        self.turn = turn
        self.lock = threading.Lock()
        self.t0 = time.perf_counter()
        self.gate: list[dict] = []
        self.gate_total = 0
        self.verifier_rejections: list[dict] = []
        self._seen: set = set()
        self.rec: dict = {
            "event": "search_trace", "v": SCHEMA_VERSION, "trace_id": uuid.uuid4().hex[:8], "ts": _now(),
            "user_text": user_text, "tool_args": tool_args, "effective_params": {},
            "snapshot": None, "api_calls": [], "api_calls_total": 0, "retrieval": {},
            "stages": {"retrieved": None, "after_type_gate": None, "after_filters": None,
                       "sent_to_verifier": None, "accepted": None},
            "stages_detail": {}, "rejections": [], "rejections_total": {"type_gate": 0, "verifier": 0},
            "verifier": {"ran": False, "error": None, "accepted_ids": [], "uncertain_ids": []},
            "search_reason": "", "outcome": "", "partial": None, "reliable": None, "result": {},
            "llm": None, "turn": {}}


def _leaf(p) -> str:
    try:
        from agent.relevance import leaf_of
        return leaf_of(p) or ""
    except Exception:  # noqa: BLE001
        return ""


# ---------------------------------------------------------------------------------------------- turn / search lifecycle
@_safe()
def begin_turn(user_text: str):
    turn = TurnTrace(user_text)
    turn._token = _TURN.set(turn)
    return turn


@_safe()
def end_turn(turn, session) -> None:
    """Emit one line per search made in this turn (after the reply is known, so LLM usage and cards are final)."""
    if turn is None:
        return
    try:
        shown = [getattr(p, "id", None) for p in (getattr(session, "shown", None) or [])]
        cards = (session.messages[-1].get("products") or []) if getattr(session, "messages", None) else []
        turn_info = {"request_id": turn.request_id, "cards_shown": len(cards), "shown_ids": [i for i in shown if i is not None][:MAX_IDS],
                     "degraded": bool(getattr(session, "degraded", False)),
                     "final_outcome": getattr(session, "search_outcome", ""), "final_reason": getattr(session, "search_reason", ""),
                     "followup_trace": getattr(session, "v2_sort_trace", {})}
        llm = turn.llm_summary()
        turn_record = clean({
            "event": "agent_turn", "request_id": turn.request_id, "ts": _now(),
            "stage_timings_ms": getattr(session, "v2_stage_timings", {}),
            "models": llm.get("models", {}), "llm_requests": llm.get("provider_requests", 0),
            "llm_calls": llm.get("call_details", []),
            "tokens_in": llm.get("tokens_in", 0), "tokens_out": llm.get("tokens_out", 0),
            "reasoning_tokens": llm.get("reasoning_tokens", 0),
            "fallback": bool(getattr(session, "degraded", False)),
            "absent": getattr(session, "v2_response_absent", None),
            "match": getattr(session, "v2_response_match", None),
            "outcome": getattr(session, "search_outcome", ""),
            "reason": getattr(session, "search_reason", ""),
            "error_type": getattr(session, "v2_error_type", None),
            "error_category": getattr(session, "v2_error_category", None),
            "followup_trace": getattr(session, "v2_sort_trace", {}),
            "_message_for_owner": turn.user_text,
            "error_category": getattr(session, "v2_error_category", None),
        })
        _emit_turn(turn_record)
        _record_no_result(turn_record)
        n = len(turn.searches)
        for i, st in enumerate(turn.searches, 1):
            st.rec["turn"] = {**turn_info, "search_index": i, "searches_in_turn": n}
            st.rec["llm"] = llm
            st.rec["rate_limited"] = bool(llm.get("rate_limit_hits"))
            _emit(st)
    finally:
        try:
            _TURN.reset(turn._token)
        except Exception:  # noqa: BLE001
            _TURN.set(None)


_EVENTS_PATH = Path(__file__).resolve().parents[1] / "outputs" / "agent-events.jsonl"
_NO_RESULTS_DIR = Path(__file__).resolve().parents[1] / "data" / "owner-reports"
_PERSIST_LOCK = threading.RLock()


@_safe()
def _emit_turn(record: dict) -> None:
    # Customer text belongs only in the owner's 14-day no-result CSV, not in general JSON logs.
    public_record = {key: value for key, value in record.items() if key != "_message_for_owner"}
    line = json.dumps(public_record, ensure_ascii=False, separators=(",", ":"), default=str)
    TURN_LOG.info("%s", line)
    with _PERSIST_LOCK:
        _EVENTS_PATH.parent.mkdir(parents=True, exist_ok=True)
        with _EVENTS_PATH.open("a", encoding="utf-8") as stream:
            stream.write(line + "\n")


@_safe()
def _record_no_result(record: dict) -> None:
    if record.get("outcome") not in {"empty", "uncertain"}:
        return
    day = datetime.now(timezone.utc).date()
    path = _NO_RESULTS_DIR / f"no_result_queries_{day.isoformat()}.csv"
    with _PERSIST_LOCK:
        _NO_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        new_file = not path.exists()
        with path.open("a", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=("timestamp", "request_id", "message", "outcome", "reason"))
            if new_file:
                writer.writeheader()
            writer.writerow({"timestamp": record.get("ts"), "request_id": record.get("request_id"),
                             "message": record.get("_message_for_owner", ""), "outcome": record.get("outcome"),
                             "reason": record.get("reason")})
        cutoff = day - timedelta(days=14)
        for old in _NO_RESULTS_DIR.glob("no_result_queries_*.csv"):
            try:
                stamp = old.stem.removeprefix("no_result_queries_")
                if date.fromisoformat(stamp) < cutoff:
                    old.unlink()
            except (ValueError, OSError):
                continue


@_safe()
def begin_search(call: dict, session):
    """Start tracing one search_products tool call. Returns a scope for end_search (None for other tools)."""
    if not isinstance(call, dict) or call.get("name") != "search_products":
        return None
    raw = call.get("arguments") or "{}"
    try:
        args = json.loads(raw)
        args = args if isinstance(args, dict) else {"_invalid": str(raw)}
    except ValueError:
        args = {"_invalid_json": str(raw)}
    st = SearchTrace(_TURN.get(), getattr(session, "user_text", ""), _brief(args))
    return st, _SEARCH.set(st)


@_safe()
def end_search(scope, session, result) -> None:
    if not scope:
        return
    st, token = scope
    try:
        rec = st.rec
        rec["outcome"] = getattr(session, "search_outcome", "")
        rec["search_reason"] = getattr(session, "search_reason", "")
        rec["partial"] = bool(getattr(session, "search_partial", False))
        rec["search_more"] = bool(getattr(session, "search_more", False))
        rec["elapsed_ms"] = round((time.perf_counter() - st.t0) * 1000)
        summary = {"chars": len(result) if isinstance(result, str) else None}
        try:
            payload = json.loads(result) if isinstance(result, str) else {}
            for k in ("error", "total", "partial", "search_status", "more_results_available", "real_categories"):
                if isinstance(payload, dict) and k in payload:
                    summary[k] = payload[k]
        except ValueError:
            pass
        rec["result"] = summary
        stages = rec["stages"]
        if stages["after_filters"] is not None:   # the search reached the end: what the verifier did not get, it did not accept
            if stages["sent_to_verifier"] is None:
                stages["sent_to_verifier"] = 0
            if stages["accepted"] is None:
                stages["accepted"] = 0
        room = max(MAX_REJECTIONS - len(st.verifier_rejections[:MAX_REJECTIONS]), 0)
        rec["rejections"] = st.gate[:room] + st.verifier_rejections[:MAX_REJECTIONS]
        rec["rejections_total"] = {"type_gate": st.gate_total, "verifier": len(st.verifier_rejections)}
        if st.turn is not None:
            st.turn.searches.append(st)
        else:
            rec["llm"] = None
            _emit(st)
    finally:
        try:
            _SEARCH.reset(token)
        except Exception:  # noqa: BLE001
            _SEARCH.set(None)


@_safe()
def _emit(st: SearchTrace) -> None:
    rec = clean(st.rec)
    line = json.dumps(rec, ensure_ascii=False, separators=(",", ":"), default=str)
    with _BUF_LOCK:
        _BUFFER.append(rec)
    LOG.info("%s", line)


# ---------------------------------------------------------------------------------------------- recording helpers
def active() -> bool:
    return _SEARCH.get() is not None


def _brief(v, depth: int = 0):
    if isinstance(v, str):
        return scrub(v, 120)
    if isinstance(v, dict):
        return {str(k): _brief(x, depth + 1) for k, x in list(v.items())[:20]}
    if isinstance(v, (list, tuple)):
        return [_brief(x, depth + 1) for x in list(v)[:8]]
    return v if v is None or isinstance(v, (bool, int, float)) else scrub(v, 60)


@_safe()
def params(**kw) -> None:
    st = _SEARCH.get()
    if st:
        st.rec["effective_params"].update({k: _brief(v) for k, v in kw.items() if v not in (None, "", [])})


@_safe()
def stage(**kw) -> None:
    st = _SEARCH.get()
    if not st:
        return
    for k, v in kw.items():
        (st.rec["stages"] if k in st.rec["stages"] else st.rec["stages_detail"])[k] = v


@_safe()
def live_group(name: str, elapsed_ms: int) -> None:
    """Record wall time for one grouped live retrieval path, including parallel calls."""
    st = _SEARCH.get()
    if st:
        st.rec["stages_detail"].setdefault("live_groups", []).append(
            {"group": scrub(name, 50), "elapsed_ms": max(int(elapsed_ms), 0)})


@_safe()
def stage_elapsed(name: str, elapsed_ms: int) -> None:
    """Record named wall time for local work and flag any stage over 300 ms."""
    elapsed_ms = max(int(elapsed_ms), 0)
    st = _SEARCH.get()
    if st:
        st.rec["stages_detail"].setdefault("stage_elapsed_ms", {})[scrub(name, 60)] = elapsed_ms
    if elapsed_ms > 300:
        logging.getLogger("tix.search_audit").warning("slow search stage %s: %d ms", scrub(name, 60), elapsed_ms)


@_safe()
def note(**kw) -> None:
    """reliable / live_checks / api_errors: how the search judged its own completeness."""
    st = _SEARCH.get()
    if st:
        st.rec.update({k: v for k, v in kw.items() if k in ("reliable",)})
        st.rec["stages_detail"].update({k: v for k, v in kw.items() if k != "reliable"})


@_safe()
def snapshot(catalog, served: bool) -> None:
    st = _SEARCH.get()
    if not st:
        return
    s = dict(catalog.status())
    s["failed_pages"] = list(s.get("failed_pages") or [])[:10]
    s["missing_pages"] = list(s.get("missing_pages") or [])[:30]
    s["served"] = bool(served)
    st.rec["snapshot"] = s


@_safe()
def retrieval(snap_keys, live_products, merged_scored, key) -> None:
    """How the live search endpoint and the snapshot compare for THIS query (snapshot gaps / search-endpoint recall gaps)."""
    st = _SEARCH.get()
    if not st:
        return
    live_keys = {key(p) for p in live_products}
    merged = set(merged_scored)
    live_only = merged - set(snap_keys)
    snap_not_live = set(snap_keys) - live_keys
    st.rec["retrieval"].update({
        "snapshot_matches": len(snap_keys), "live_search_items": len(live_keys), "matches_after_merge": len(merged),
        "live_only_ids": sorted(map(str, live_only))[:MAX_IDS], "live_only_total": len(live_only),
        "snapshot_not_in_live_ids": sorted(map(str, snap_not_live))[:MAX_IDS], "snapshot_not_in_live_total": len(snap_not_live)})


@_safe()
def live_category(added_keys, catalog, key) -> None:
    st = _SEARCH.get()
    if not st or not added_keys:
        return
    known = {key(p) for p in catalog.products}
    missing = sorted(map(str, set(added_keys) - known))
    st.rec["retrieval"].update({"live_category_added": len(added_keys), "live_category_not_in_snapshot_ids": missing[:MAX_IDS],
                                "live_category_not_in_snapshot_total": len(missing)})


# ---------------------------------------------------------------------------------------------- API calls
_ENDPOINT_OF = {"search": ep.SEARCH, "filter": ep.FILTER, "discounted": ep.DISCOUNTED}


def _describe(method: str, args: tuple, kwargs: dict) -> tuple[str, dict]:
    if method == "search":
        path, p = ep.SEARCH, {"q": args[0] if args else kwargs.get("q")}
    elif method == "filter":
        page = args[0] if args else kwargs.get("page", 1)
        path, p = ep.FILTER, {**{k: v for k, v in kwargs.items() if k != "page"}, "page": page}
    elif method == "discounted":
        path, p = ep.DISCOUNTED, {"page": args[0] if args else kwargs.get("page", 1)}
    elif method == "subcategory_products":
        sid = args[0] if args else kwargs.get("sid")
        path, p = ep.SUBCATEGORY_PRODUCTS.format(id=sid), {"page": args[1] if len(args) > 1 else kwargs.get("page_no", 1)}
    else:
        path, p = f"/{method}", {}
    return "GET " + path, {k: v for k, v in p.items() if v not in (None, "")}


def _outcome(status, error: str) -> str:
    if not error:
        return "ok"
    e = error.lower()
    if status == 429:
        return "rate_limited"
    if status:
        return f"http_{status}"
    if e.startswith("timeout"):
        return "timeout"
    if "invalid json" in e:
        return "invalid_json"
    if e.startswith("network error"):
        return "network_error"
    return "error"


@_safe()
def _record_api(st, client, method, args, kwargs, ts, started, result=None, error=None) -> None:
    endpoint, prm = _describe(method, args, kwargs)
    pop = getattr(client, "pop_last_call", None)
    info = pop() if callable(pop) else None
    status = getattr(error, "status", None) if error is not None else 200
    if info and error is None and info.get("statuses"):
        last = info["statuses"][-1]
        status = last if isinstance(last, int) else status
    entry = {"t": ts, "endpoint": endpoint, "params": {k: _brief(v) for k, v in prm.items()},
             "status": status, "elapsed_ms": round((time.perf_counter() - started) * 1000),
             "retries": max(int(info.get("attempts", 1)) - 1, 0) if info else 0,
             "attempt_statuses": list(info["statuses"]) if info and len(info.get("statuses") or []) > 1 else None,
             "cache": bool(info and info.get("cache_hit")), "items": None, "last_page": None,
             "error": scrub(str(error), MAX_ERR) if error is not None else None}
    entry["outcome"] = _outcome(status, entry["error"] or "")
    if error is None:
        try:
            from tix.schemas import extract_items, extract_last_page
            entry["items"] = len(extract_items(result))
            lp = extract_last_page(result)
            entry["last_page"] = lp if lp and lp > 1 else None
        except Exception:  # noqa: BLE001
            pass
    with st.lock:
        st.rec["api_calls_total"] += 1
        if len(st.rec["api_calls"]) < MAX_API_CALLS:
            st.rec["api_calls"].append(entry)


def api(client, method: str, *args, **kwargs):
    """client.<method>(*args, **kwargs), recording endpoint/params/status/elapsed/retries when a search is being traced.
    Exceptions and results pass through untouched."""
    fn = getattr(client, method)
    st = _SEARCH.get()
    if st is None:
        return fn(*args, **kwargs)
    try:
        pop = getattr(client, "pop_last_call", None)
        if callable(pop):
            pop()  # drop a stale record of an earlier call on this thread
    except Exception:  # noqa: BLE001
        pass
    ts, started = _now(), time.perf_counter()
    try:
        result = fn(*args, **kwargs)
    except Exception as e:
        _record_api(st, client, method, args, kwargs, ts, started, error=e)
        raise
    _record_api(st, client, method, args, kwargs, ts, started, result=result)
    return result


def bind(fn):
    """Make a worker-thread function see the current search trace (ThreadPoolExecutor threads do not inherit contextvars)."""
    st = _SEARCH.get()
    if st is None:
        return fn

    @functools.wraps(fn)
    def run(*a, **kw):
        token = _SEARCH.set(st)
        try:
            return fn(*a, **kw)
        finally:
            _SEARCH.reset(token)
    return run


# ---------------------------------------------------------------------------------------------- rejections
def explain_gate(p, aliases, generic, paths) -> tuple[str, str]:
    """(code, human detail) for why relevance.type_matches / the category filter refused `p`. Read-only re-derivation."""
    try:
        from agent import relevance as r
        if paths and p.path not in paths:
            return "outside_category", f"category path {scrub(p.path or '—', MAX_NAME)!r} is not in the requested category"
        leaf = r.leaf_of(p)
        want = ", ".join(scrub(a, 30) for a in list(aliases)[:4])
        if not leaf:
            return "no_leaf_name_mismatch", f"no category leaf, and the name does not start with a requested type ({want})"
        if not (r.generic_leaf_by_label(leaf) or r.normalize(leaf) in generic):
            return "leaf_conflict", f"leaf {scrub(leaf, MAX_NAME)!r} is a specific shelf that does not name the requested type ({want})"
        if r._modifier_in_leaf(leaf, aliases):
            return "leaf_compat_modifier", f"leaf {scrub(leaf, MAX_NAME)!r} names the type only as a compatibility target"
        return "name_mismatch", f"generic leaf {scrub(leaf, MAX_NAME)!r} and the name has no requested type ({want}) before a compatibility marker"
    except Exception:  # noqa: BLE001
        return "type_gate", "rejected by the product-type gate"


def _gate_entry(p, aliases, generic, paths, via: str) -> dict:
    code, detail = explain_gate(p, aliases, generic, paths)
    return {"stage": "type_gate", "id": getattr(p, "id", None), "name": scrub(getattr(p, "name", ""), MAX_NAME),
            "leaf": scrub(_leaf(p), MAX_NAME), "reason": code, "detail": scrub(detail, MAX_ERR), "via": via}


@_safe()
def gate_diff(before, after, aliases, generic, paths, key, via: str = "snapshot_or_live_search") -> None:
    """Products in `before` ((score, Product) pairs) that are not in `after` were refused by the type gate."""
    st = _SEARCH.get()
    if not st:
        return
    kept = {key(p) for _, p in after}
    refused = sorted((t for t in before if key(t[1]) not in kept), key=lambda t: -t[0])  # most query-like first
    for _, p in refused:
        _add_gate(st, p, aliases, generic, paths, via, key)


@_safe()
def gate_reject(p, aliases, generic, paths, key) -> None:
    st = _SEARCH.get()
    if st:
        _add_gate(st, p, aliases, generic, paths, "price_filter_fallback", key)


def _add_gate(st, p, aliases, generic, paths, via, key) -> None:
    with st.lock:
        k = key(p)
        if k in st._seen:
            return
        st._seen.add(k)
        st.gate_total += 1
        if len(st.gate) < MAX_REJECTIONS:
            st.gate.append(_gate_entry(p, aliases, generic, paths, via))


@_safe()
def verifier(candidates, accepted_ids, uncertain_ids, error=None) -> None:
    """What the semantic verifier did with the candidates it was sent. It returns ids only, so the reason is the verdict class."""
    st = _SEARCH.get()
    if not st:
        return
    accepted, uncertain = set(accepted_ids or ()), set(uncertain_ids or ())
    v = st.rec["verifier"]
    accepted |= set(v.get("accepted_ids") or ())
    uncertain |= set(v.get("uncertain_ids") or ())
    v.update({"ran": True, "error": type(error).__name__ if error is not None else None,
              "accepted_ids": sorted(map(str, accepted))[:MAX_IDS * 2], "uncertain_ids": sorted(map(str, uncertain))[:MAX_IDS * 2]})
    stages = st.rec["stages"]
    stages["sent_to_verifier"] = (stages["sent_to_verifier"] or 0) + len(candidates)
    stages["accepted"] = len(accepted)
    detail = st.rec["stages_detail"]
    detail["verifier_uncertain"] = len(uncertain)
    detail["verifier_calls"] = detail.get("verifier_calls", 0) + 1
    for p in candidates:
        if error is not None:
            reason = "verifier_unavailable"
        elif p.id in accepted:
            continue
        elif p.id in uncertain:
            reason = "verifier_uncertain"
        else:
            reason = "verifier_rejected"
        st.verifier_rejections.append({"stage": "verifier", "id": p.id, "name": scrub(p.name, MAX_NAME), "leaf": scrub(_leaf(p), MAX_NAME),
                                       "reason": reason, "detail": {"verifier_unavailable": "verifier call failed: " + scrub(error, 60) if error is not None else "",
                                                                    "verifier_uncertain": "verifier was not sure this is the requested product",
                                                                    "verifier_rejected": "verifier judged this is not the requested product"}[reason]})


# ---------------------------------------------------------------------------------------------- LLM usage
def _turn() -> TurnTrace | None:
    return _TURN.get()


def turn_deadline(budget_seconds: float) -> float | None:
    """One monotonic deadline shared by every provider call in the current turn."""
    turn = _turn()
    return turn.started_monotonic + budget_seconds if turn else None


@_safe({})
def current_llm_summary() -> dict:
    t = _turn()
    return t.llm_summary() if t else {}


@_safe()
def llm_call(kind: str):
    t = _turn()
    scope = {"kind": kind, "index": 0, "started": time.perf_counter(), "models": [], "requests": 0,
             "retry_sleeps_s": [], "cooldown_sleeps_s": [], "responses": []}
    if t:
        with t.lock:
            t.calls[kind] += 1
            scope["index"] = sum(t.calls.values())
    token = _LLM_CALL.set(scope)
    return t, scope, token


@_safe()
def llm_call_end(handle) -> None:
    if not handle:
        return
    t, scope, token = handle
    scope["elapsed_ms"] = round((time.perf_counter() - scope.pop("started")) * 1000)
    if t:
        with t.lock:
            t.llm_calls.append(dict(scope))
    try:
        _LLM_CALL.reset(token)
    except Exception:  # noqa: BLE001
        _LLM_CALL.set(None)


@_safe()
def llm_sleep(seconds: float, cooldown: bool = False) -> None:
    scope = _LLM_CALL.get()
    if scope:
        key = "cooldown_sleeps_s" if cooldown else "retry_sleeps_s"
        scope[key].append(round(float(seconds), 2))


@_safe()
def llm_request(model: str) -> None:
    t = _turn()
    if t:
        with t.lock:
            t.provider_requests += 1
            t.models[scrub(model, 60)] += 1
    scope = _LLM_CALL.get()
    if scope:
        scope["requests"] += 1
        if scrub(model, 60) not in scope["models"]:
            scope["models"].append(scrub(model, 60))


@_safe()
def llm_tokens(tokens_in=None, tokens_out=None, reasoning_tokens=None) -> None:
    """Record provider usage when the response exposes it; never infer or log prompt text."""
    t = _turn()
    scope = _LLM_CALL.get()
    values = {
        "tokens_in": max(0, int(tokens_in or 0)),
        "tokens_out": max(0, int(tokens_out or 0)),
        "reasoning_tokens": max(0, int(reasoning_tokens or 0)),
    }
    if t:
        with t.lock:
            t.tokens_in += values["tokens_in"]
            t.tokens_out += values["tokens_out"]
            t.reasoning_tokens += values["reasoning_tokens"]
    if scope:
        for key, value in values.items():
            scope[key] = scope.get(key, 0) + value


@_safe()
def llm_response_metadata(finish_reason=None, completion_tokens=None, reasoning_tokens=None) -> None:
    """Attach provider response metadata to the active logical understand/respond call."""
    scope = _LLM_CALL.get()
    if scope is not None:
        scope.setdefault("responses", []).append({
            "finish_reason": scrub(finish_reason, 40) if finish_reason is not None else None,
            "completion_tokens": max(0, int(completion_tokens or 0)),
            "reasoning_tokens": max(0, int(reasoning_tokens or 0)),
        })


@_safe()
def llm_rate_limit(model: str, wait_s: float, daily: bool) -> None:
    t = _turn()
    if t:
        with t.lock:
            t.rate_limit_hits += 1
            t.rate_limited.append({"model": scrub(model, 60), "wait_s": round(float(wait_s), 1), "daily": bool(daily)})
    st = _SEARCH.get()
    if st:
        st.rec["rate_limited"] = True


@_safe()
def llm_error(model: str, kind: str) -> None:
    t = _turn()
    if t:
        with t.lock:
            t.errors.append(scrub(f"{model}: {kind}", 100))


@_safe()
def llm_failure(exc: BaseException) -> None:
    t = _turn()
    if t:
        with t.lock:
            t.failures.append(type(exc).__name__)
            t.error_type = type(exc).__name__


# ---------------------------------------------------------------------------------------------- owner report
def owner_mode() -> bool:
    return os.environ.get(OWNER_ENV, "").strip() == "1"


def last_trace(n: int = 1) -> list[dict]:
    """Scrubbed records of the latest searches (newest last). Owner mode only."""
    if not owner_mode():
        raise OwnerModeDisabled(f"owner report is disabled: set {OWNER_ENV}=1 in the environment")
    with _BUF_LOCK:
        return list(_BUFFER)[-n:]


def trace_count() -> int:
    with _BUF_LOCK:
        return len(_BUFFER)


def reset_buffer() -> None:
    with _BUF_LOCK:
        _BUFFER.clear()


def _status_text(c: dict) -> str:
    o = c.get("outcome")
    return {"ok": "HTTP 200", "rate_limited": "HTTP 429 (rate limited)", "timeout": "timed out", "invalid_json": "response was not valid JSON",
            "network_error": "network error"}.get(o, o.replace("http_", "HTTP ") if o else "?")


def _url(c: dict) -> str:
    path = c["endpoint"].split(" ", 1)[-1]
    q = "&".join(f"{k}={v}" for k, v in (c.get("params") or {}).items())
    return f"GET {path}" + (f"?{q}" if q else "")


def data_gaps(rec: dict) -> list[dict]:
    """Evidence for the TIX data team, derived from one trace record: {kind, endpoint, time, status, problem}."""
    gaps: list[dict] = []
    snap, calls, ret = rec.get("snapshot") or {}, rec.get("api_calls") or [], rec.get("retrieval") or {}
    taken = rec.get("ts")

    for c in calls:
        problems = []
        if c.get("outcome") != "ok":
            problems.append(f"call failed: {_status_text(c)}" + (f" ({c['error']})" if c.get("error") else ""))
        elif c.get("retries"):
            problems.append(f"succeeded only after {c['retries']} retr{'y' if c['retries'] == 1 else 'ies'} (attempt statuses {c.get('attempt_statuses')})")
        if (c.get("elapsed_ms") or 0) >= SLOW_MS:
            problems.append(f"slow: {c['elapsed_ms']} ms")
        if c.get("last_page") and c["last_page"] > _max_pages() and "page" in (c.get("params") or {}):
            problems.append(f"API reports {c['last_page']} pages but this agent reads only the first {_max_pages()} (agent limit MAX_PAGES): result is incomplete")
        for text in problems:
            gaps.append({"kind": "api_call", "endpoint": _url(c), "time": c.get("t"), "status": _status_text(c), "problem": text})

    if snap:
        if snap.get("state") != "ready":
            gaps.append({"kind": "snapshot", "endpoint": "GET /api/products?page=1", "time": taken, "status": f"snapshot state={snap.get('state')}",
                         "problem": "the product snapshot is not loaded, so this search relied on live endpoints only"})
        for f in snap.get("failed_pages") or []:
            m = re.search(r"HTTP (\d{3})", str(f.get("error")))
            gaps.append({"kind": "snapshot", "endpoint": f"GET /api/products?page={f.get('page')}", "time": f"snapshot age {snap.get('age_s')}s (at {taken})",
                         "status": f"HTTP {m.group(1)}" if m else str(f.get("error")),
                         "problem": f"page {f.get('page')} could not be downloaded ({f.get('error')}): products on it are invisible to the cache"})
        if snap.get("truncated"):
            gaps.append({"kind": "snapshot", "endpoint": "GET /api/products?page=1", "time": taken, "status": "HTTP 200",
                         "problem": f"catalogue has more than {snap.get('pages')} pages; the snapshot stops at CATALOG_MAX_PAGES (agent limit), so it is incomplete"})
        total = snap.get("api_reports_total")
        if total is not None and not snap.get("reliable") and total != snap.get("products"):
            gaps.append({"kind": "snapshot", "endpoint": "GET /api/products (meta.total)", "time": taken, "status": "HTTP 200",
                         "problem": f"API says meta.total={total} but only {snap.get('products')} distinct products were loaded (duplicates, nameless rows or missing pages)"})
        if snap.get("refresh_error"):
            gaps.append({"kind": "snapshot", "endpoint": "GET /api/products", "time": taken, "status": "refresh failed",
                         "problem": snap["refresh_error"]})

    searches = [c for c in calls if c["endpoint"].endswith(ep.SEARCH)]
    q_desc = ", ".join(_url(c) for c in searches[:4]) or "GET /api/search"
    if ret.get("live_only_total"):
        gaps.append({"kind": "snapshot_gap", "endpoint": q_desc, "time": taken, "status": "HTTP 200",
                     "problem": f"{ret['live_only_total']} matching product(s) came only from the live search, not from the snapshot (ids {ret['live_only_ids']}): "
                                "/api/products is stale or a page is missing"})
    if ret.get("live_category_not_in_snapshot_total"):
        gaps.append({"kind": "snapshot_gap", "endpoint": "GET /api/subcategory/{id}/products", "time": taken, "status": "HTTP 200",
                     "problem": f"{ret['live_category_not_in_snapshot_total']} product(s) listed live under the category but absent from the snapshot "
                                f"(ids {ret['live_category_not_in_snapshot_ids']})"})
    if ret.get("snapshot_not_in_live_total") and searches and all(c.get("outcome") == "ok" for c in searches):
        gaps.append({"kind": "search_recall", "endpoint": q_desc, "time": taken, "status": "HTTP 200",
                     "problem": f"search endpoint did not return {ret['snapshot_not_in_live_total']} product(s) that /api/products lists and that match the query "
                                f"(ids {ret['snapshot_not_in_live_ids']}); live search returned {ret.get('live_search_items')} item(s)"})

    if rec.get("outcome") == "empty" and snap.get("reliable") and rec.get("search_reason") == "no_results":
        empty_calls = [c for c in searches if c.get("outcome") == "ok" and c.get("items") == 0]
        gaps.append({"kind": "empty_with_reliable_snapshot", "endpoint": ", ".join(_url(c) for c in empty_calls[:4]) or "GET /api/products (all pages)",
                     "time": taken, "status": "HTTP 200",
                     "problem": f"the snapshot is complete ({snap.get('products')} products, no failed page) and every live call succeeded, yet nothing matched the request "
                                f"words (retrieved={rec['stages'].get('retrieved')}). Ask TIX whether the product exists, and under which name/category"})

    rej = [r for r in rec.get("rejections") or [] if r.get("stage") == "type_gate"]
    if rej and not (rec.get("stages") or {}).get("accepted"):
        by_leaf: dict[str, list] = {}
        for r in rej:
            by_leaf.setdefault(r.get("leaf") or "(no leaf)", []).append(r["id"])
        for leaf, ids in list(by_leaf.items())[:5]:
            gaps.append({"kind": "possible_misfiled", "endpoint": "GET /api/products/{id}", "time": taken, "status": "n/a",
                         "problem": f"{len(ids)} candidate(s) refused by the type gate under leaf {leaf!r} (ids {ids[:MAX_IDS]}). "
                                    "If one of them IS the requested product, its category/subcategory in TIX is probably wrong"})
    return gaps


def _max_pages() -> int:
    try:
        import config
        return int(config.MAX_PAGES)
    except Exception:  # noqa: BLE001
        return 3


_STAGE_NAME = {"after_type_gate": "the type/category gate", "after_filters": "the brand/price/discount filters",
               "sent_to_verifier": "the verifier hand-off", "accepted": "the verifier (it accepted none)"}
_REASONS = {
    "": "Products were found and verified.",
    "no_results": "Reliable empty result: complete snapshot and successful live calls, but nothing matched the request.",
    "budget_filtered": "Candidates passed the type/category/brand gates, but the price filter removed all of them.",
    "filtered_out": "Candidates existed, but type/category/brand filters or the verifier removed all of them.",
    "api_incomplete": "Store data was incomplete or a call failed. This is NOT evidence that the product is missing.",
    "api_timeout": "A TIX API call timed out. NOT evidence that the product is missing.",
    "verifier_unavailable": "The LLM verifier failed or was unsure, so candidates were withheld (fail-closed).",
    "rate_limited": "Rate limited (see TIX API calls and LLM section to tell which side).",
    "invalid_arguments": "The model's search call was malformed or did not contain enough search arguments.",
}


def owner_report(rec: dict | None = None) -> str:
    """Readable report for the last search (or `rec`). Raises OwnerModeDisabled unless OWNER_MODE=1."""
    if not owner_mode():
        raise OwnerModeDisabled(f"owner report is disabled: set {OWNER_ENV}=1 in the environment")
    if rec is None:
        with _BUF_LOCK:
            rec = _BUFFER[-1] if _BUFFER else None
    if rec is None:
        return "No search has been traced yet."
    L: list[str] = []
    add = L.append
    st, snap, ret, llm = rec.get("stages") or {}, rec.get("snapshot") or {}, rec.get("retrieval") or {}, rec.get("llm") or {}
    host = ""
    try:
        import config
        from urllib.parse import urlsplit
        host = urlsplit(config.TIX_BASE_URL).hostname or ""
    except Exception:  # noqa: BLE001
        pass
    add(f"TIX SEARCH REPORT  trace={rec.get('trace_id')}  {rec.get('ts')}  host={host}")
    add("=" * 78)
    add(f"Customer text : {rec.get('user_text')}")
    add(f"Tool args     : {json.dumps(rec.get('tool_args'), ensure_ascii=False)}")
    add(f"Effective     : {json.dumps(rec.get('effective_params'), ensure_ascii=False)}")
    add(f"Outcome       : {rec.get('outcome')}   reason={rec.get('search_reason') or '-'}   partial={rec.get('partial')}   reliable={rec.get('reliable')}")
    add(f"Meaning       : {_REASONS.get(rec.get('search_reason') or '', '')}")
    t = rec.get("turn") or {}
    add(f"Customer saw  : {t.get('cards_shown', 0)} product card(s) {t.get('shown_ids') or ''}  degraded={t.get('degraded')}")
    add("")
    add("SNAPSHOT (cached copy of GET /api/products)")
    if snap:
        add(f"  state={snap.get('state')} served={snap.get('served')} reliable={snap.get('reliable')} products={snap.get('products')} "
            f"pages loaded={snap.get('loaded_pages')}/{snap.get('pages')} truncated={snap.get('truncated')} "
            f"api_total={snap.get('api_reports_total')} age={snap.get('age_s')}s")
        for f in snap.get("failed_pages") or []:
            add(f"  FAILED page {f.get('page')}: {f.get('error')}")
        if snap.get("refresh_error"):
            add(f"  refresh: {snap['refresh_error']}")
    else:
        add("  (not captured: the search ended before the snapshot was read)")
    add("")
    add("CANDIDATE FUNNEL")
    add(f"  retrieved {st.get('retrieved')} -> type gate {st.get('after_type_gate')} -> price/brand/filters {st.get('after_filters')}"
        f" -> sent to verifier {st.get('sent_to_verifier')} -> accepted {st.get('accepted')}")
    if ret:
        add(f"  snapshot matches={ret.get('snapshot_matches')} live search items={ret.get('live_search_items')} merged={ret.get('matches_after_merge')}")
    order = ["retrieved", "after_type_gate", "after_filters", "sent_to_verifier", "accepted"]
    prev = None
    for k in order:
        v = st.get(k)
        if v is None:
            break
        if prev and prev > 0 and v == 0:
            add(f"  !! every candidate was lost at: {_STAGE_NAME[k]}")
        prev = v
    add("")
    add(f"API CALLS ({rec.get('api_calls_total', 0)}; showing {len(rec.get('api_calls') or [])})")
    for c in rec.get("api_calls") or []:
        extra = f" retries={c['retries']} {c['attempt_statuses']}" if c.get("retries") else ""
        add(f"  {c.get('t')}  {_url(c)}  -> {_status_text(c)}  {c.get('elapsed_ms')} ms  items={c.get('items')}{extra}")
    if not rec.get("api_calls"):
        add("  (none)")
    add("")
    rej = rec.get("rejections") or []
    tot = rec.get("rejections_total") or {}
    add(f"REJECTED PRODUCTS (type gate {tot.get('type_gate', 0)}, verifier {tot.get('verifier', 0)}; first {len(rej)} listed)")
    for r in rej:
        add(f"  [{r.get('stage')}] id={r.get('id')} '{r.get('name')}' leaf='{r.get('leaf')}' -> {r.get('reason')}: {r.get('detail')}")
    if not rej:
        add("  (none)")
    add("")
    add("LLM (this turn)")
    if llm:
        add(f"  calls={llm.get('calls')} provider_requests={llm.get('provider_requests')} models={llm.get('models')} "
            f"rate_limit_hits={llm.get('rate_limit_hits')} {llm.get('rate_limited_models') or ''}")
        if llm.get("errors") or llm.get("failures"):
            add(f"  errors={llm.get('errors')} failures={llm.get('failures')}")
    v = rec.get("verifier") or {}
    add(f"  verifier ran={v.get('ran')} error={v.get('error')}")
    add("")
    gaps = data_gaps(rec)
    add("DATA GAPS  (paste this section to the TIX data team)")
    if not gaps:
        add("  none detected: every endpoint answered normally and the snapshot looks complete.")
    for i, g in enumerate(gaps, 1):
        add(f"  [{i}] {g['endpoint']}")
        add(f"      time: {g['time']}   status: {g['status']}   kind: {g['kind']}")
        add(f"      problem: {g['problem']}")
    return "\n".join(L)
