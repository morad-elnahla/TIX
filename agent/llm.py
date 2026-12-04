"""Groq chat client with tool calling. One job: return {"content", "tool_calls"} or raise LLMError.

Rate limits (HTTP 429) are the normal condition of a free/low tier, not a failure, so they are handled explicitly:
  * a 429 is never retried on the same model: that model goes on COOLDOWN (Retry-After header, else the "try again in 7.2s"
    hint in the message, else a default; a daily quota gets a long cooldown) and the next configured model, which has its
    own bucket, is tried immediately;
  * if every model is cooling and the shortest wait fits LLM_MAX_WAIT we pause ONCE (with jitter); otherwise RateLimited is
    raised straight away so the caller can answer from data it already has instead of hammering Groq;
  * cooldowns persist across customer turns, so the next message does not spend a request on a model known to be limited;
  * a 404/"model not found" marks the model dead for the life of the process (and the configured list is checked once
    against GET /models), so a retired model costs at most one request, once.
Other quirks: gpt-oss spends max_tokens on hidden reasoning (empty content), `tool_use_failed` 400s, <think> blocks."""
from __future__ import annotations

import logging
import random
import re
import threading
import time

import config
from agent import trace

log = logging.getLogger("tix.llm")


class LLMError(Exception):
    pass


class RateLimited(LLMError):
    def __init__(self, retry_after: float, daily: bool = False):
        super().__init__(f"rate limited, retry in ~{retry_after:.0f}s")
        self.retry_after, self.daily = retry_after, daily


class TransportError(LLMError):
    """All configured models failed because of a timeout or network/server issue."""


_THINK = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)


def clean_content(text: str | None) -> str:
    return _THINK.sub("", text or "").strip()


def parse_duration(text: str) -> float | None:
    """'7.2s', '1m26.4s', '350ms', '2' -> seconds."""
    m = re.fullmatch(r"\s*(?:(\d+)h)?\s*(?:(\d+)m(?!s))?\s*(?:(\d+(?:\.\d+)?)s)?\s*(?:(\d+(?:\.\d+)?)ms)?\s*", text or "")
    if m and any(m.groups()):
        h, mi, sec, ms = (float(x) if x else 0.0 for x in m.groups())
        return h * 3600 + mi * 60 + sec + ms / 1000
    try:
        return float(text)
    except (TypeError, ValueError):
        return None


def retry_after_of(e: Exception) -> tuple[float | None, bool]:
    """(seconds to wait or None, is_daily_quota) from a 429's headers / message."""
    headers = getattr(getattr(e, "response", None), "headers", None) or {}
    get = (lambda k: headers.get(k) or headers.get(k.title())) if hasattr(headers, "get") else (lambda k: None)
    text = str(e)
    daily = bool(re.search(r"per day|\bTPD\b|\bRPD\b|daily", text, re.IGNORECASE))
    for key in ("retry-after", "x-ratelimit-reset-tokens", "x-ratelimit-reset-requests"):
        v = get(key)
        sec = parse_duration(str(v)) if v is not None else None
        if sec is not None:
            return sec, daily
    m = re.search(r"try again in\s+((?:\d+(?:\.\d+)?(?:ms|h|m|s))+)", text, re.IGNORECASE)
    if m:
        sec = parse_duration(m.group(1))
        if sec is not None:
            return sec, daily
    return None, daily


class _Retryable(Exception):
    pass


class _TransportRetryable(_Retryable):
    pass


class _NextModel(Exception):
    pass


class _TransportRetryExhausted(_NextModel):
    pass


class _Dead(Exception):
    pass


class _AuthFailed(Exception):
    """A credential is invalid: skip that key across all configured models."""
    pass


class _Limited(Exception):
    def __init__(self, wait: float, daily: bool):
        super().__init__(f"429 wait {wait:.1f}s")
        self.wait, self.daily = wait, daily


class _LaneCooldowns(dict):
    """Lane-keyed cooldown map with a model-only read alias for older diagnostics."""
    def __getitem__(self, key):
        if isinstance(key, str):
            values = [value for lane, value in self.items() if isinstance(lane, tuple) and lane[1] == key]
            if values:
                return max(values)
        return super().__getitem__(key)

    def get(self, key, default=None):
        try:
            return self[key]
        except KeyError:
            return default


class GroqLLM:
    supports_stage_models = True

    def __init__(self, api_key: str | None = None, models: list[str] | None = None, client=None,
                 clients: dict[str, object] | None = None, sleep=time.sleep, clock=time.monotonic,
                 base_url: str | None = None):
        self.models = list(models or config.RESPOND_MODELS)
        self._configured_models = list(dict.fromkeys([*self.models, *config.UNDERSTAND_MODELS,
                                                       *config.RESPOND_MODELS]))
        self._sleep, self._now = sleep, clock
        self._cool: dict[tuple[str, str], float] = _LaneCooldowns()  # (key slot, model) -> retry time
        self._breaker_failures: dict[tuple[str, str], int] = {}
        self._breaker_open_until: dict[tuple[str, str], float] = {}
        self._dead: set[tuple[str, str]] = set()
        self._invalid_slots: set[str] = set()  # 401/403: do not retry a rejected key each turn
        self._checked = False
        self._lock = threading.Lock()
        if clients is not None:
            self._clients = dict(clients)
        elif client is not None:
            self._clients = {"key1": client}
        else:
            keys = {"key1": api_key} if api_key is not None else config.get_groq_keys()
            if not keys:
                legacy_key = config.get_groq_key()
                if legacy_key:
                    keys = {"key1": legacy_key}
            if not keys:
                raise LLMError("GROQ_API_KEY or GROQ_API_KEY_2 is not set")
            from openai import OpenAI  # lazy: tests and the no-key UI do not need the SDK
            self._clients = {slot: OpenAI(api_key=key, base_url=base_url or config.GROQ_BASE_URL,
                                           timeout=config.LLM_TIMEOUT, max_retries=0)
                             for slot, key in keys.items() if key}
        self._slot_order = [slot for slot in ("key1", "key2") if slot in self._clients]
        if not self._slot_order:
            raise LLMError("GROQ_API_KEY or GROQ_API_KEY_2 is not set")
        self._client = self._clients[self._slot_order[0]]  # compatibility for diagnostics

    # ------------------------------------------------------------------ state
    def cooling(self) -> float:
        """Seconds until some usable model is available again (0 if one is available now)."""
        with self._lock:
            alive = [(slot, m) for m in self._slot_order for m in self.models
                     if (slot, m) not in self._dead and slot not in self._invalid_slots]
            if not alive:
                return float("inf")
            return max(0.0, min(self._cool.get(lane, 0.0) for lane in alive) - self._now())

    @property
    def alive_lanes(self) -> int:
        now = self._now()
        with self._lock:
            models = set((*config.UNDERSTAND_MODELS, *config.RESPOND_MODELS))
            return sum(1 for slot in self._slot_order for model in models
                       if (slot, model) not in self._dead and slot not in self._invalid_slots
                       and self._cool.get((slot, model), 0.0) <= now
                       and self._breaker_open_until.get((slot, model), 0.0) <= now)

    def _check_models_once(self, deadline: float | None = None) -> None:
        """Compare the configured models with GET /models once; models Groq does not list are dead."""
        with self._lock:
            if self._checked:
                return
            self._checked = True
        for slot, client in self._clients.items():
            if deadline is not None and time.perf_counter() >= deadline:
                return
            try:
                remaining = max(0.1, deadline - time.perf_counter()) if deadline is not None else config.LLM_TIMEOUT
                try:
                    response = client.models.list(timeout=min(config.LLM_TIMEOUT, remaining))
                except TypeError:  # lightweight SDK-compatible test clients may not expose request options
                    response = client.models.list()
                available = {m.id for m in response.data}
            except Exception as e:  # noqa: BLE001 - advisory only
                log.info("could not list Groq models for slot=%s (%s); using per-call fallback", slot,
                         type(e).__name__)
                continue
            if not available:
                continue
            missing = [m for m in self._configured_models if m not in available]
            with self._lock:
                self._dead.update((slot, model) for model in missing)
            for model in missing:
                log.warning("configured model lane unavailable slot=%s model=%s", slot, model)

    # ------------------------------------------------------------------ public
    def chat(self, messages: list[dict], tools: list[dict] | None = None, *,
             max_tokens: int | None = None, reasoning_effort: str | None = None,
             model: str | None = None, stage: str | None = None,
             response_format: dict | None = None) -> dict:
        deadline = trace.turn_deadline(config.LLM_TURN_LATENCY_BUDGET)
        if deadline is None:
            deadline = time.perf_counter() + config.LLM_TURN_LATENCY_BUDGET
        self._check_models_once(deadline)
        models = list(config.UNDERSTAND_MODELS if stage == "understand" else
                      config.RESPOND_MODELS if stage == "respond" else self.models)
        if model and model in models:
            models = [model, *[m for m in models if m != model]]
        elif model:
            models.insert(0, model)
        last: Exception | None = None
        failed: set[tuple[str, str]] = set()
        bad_slots: set[str] = set()
        waited = False
        transport_failure: _TransportRetryExhausted | None = None
        while True:
            now = self._now()
            if time.perf_counter() >= deadline:
                break
            with self._lock:
                bad_slots.update(self._invalid_slots)
                cand = [(slot, m) for m in models for slot in self._slot_order
                        if (slot, m) not in self._dead and (slot, m) not in failed and slot not in bad_slots]
                breaker_available = [lane for lane in cand if self._breaker_open_until.get(lane, 0.0) <= now]
                if cand and not breaker_available:
                    raise TransportError("all configured model circuits are open")
                cand = breaker_available
                cooldowns = dict(self._cool)
                avail = [lane for lane in cand if cooldowns.get(lane, 0.0) <= now]
            if not avail:
                if not cand:
                    if transport_failure is not None:
                        raise TransportError(str(transport_failure)) from transport_failure
                    if bad_slots and len(bad_slots) == len(self._slot_order):
                        raise LLMError("authentication failed: check GROQ_API_KEY and GROQ_API_KEY_2")
                    raise LLMError(f"no usable model ({last})")
                wait = min(cooldowns[lane] for lane in cand) - now
                max_main_thread_wait = min(config.LLM_MAX_WAIT, 3.0)
                if waited or wait > max_main_thread_wait:
                    raise RateLimited(max(wait, 0.0), daily=wait > config.LLM_MAX_WAIT * 10)
                waited = True
                delay = min(wait + random.uniform(0.1, 0.6), 3.0)
                trace.llm_sleep(delay, cooldown=True)
                self._sleep(delay)  # bounded, jittered, once per customer turn
                continue
            if waited:  # after the single pause, spend ONE request on the model that recovered first
                with self._lock:
                    avail = sorted(avail, key=lambda lane: self._cool.get(lane, 0.0))[:1]
            for slot, model in avail:
                if slot in bad_slots:
                    continue
                if time.perf_counter() >= deadline:
                    break
                try:
                    params = dict(config.MODEL_PARAMS.get(model, {}))
                    effective_tokens = max_tokens if max_tokens is not None else params.get("max_tokens", config.LLM_MAX_TOKENS)
                    if "qwen" in model.lower():
                        effective_tokens = min(int(effective_tokens), 16384)
                    effort = ("none" if "qwen" in model.lower() else
                              reasoning_effort or params.get("reasoning_effort", config.REASONING_EFFORT))
                    remaining = max(0.1, deadline - time.perf_counter())
                    response = self._call_with_retries(slot, model, messages, tools, max_tokens=effective_tokens,
                                                       reasoning_effort=effort,
                                                       response_format=None if tools else params.get("response_format") or response_format,
                                                       timeout=remaining)
                    with self._lock:
                        self._breaker_failures[(slot, model)] = 0
                        self._breaker_open_until.pop((slot, model), None)
                    return response
                except _Limited as e:
                    trace.llm_rate_limit(model, e.wait, e.daily)
                    with self._lock:
                        self._cool[(slot, model)] = self._now() + e.wait
                    last = e
                    log.warning("Groq cooldown slot=%s model=%s wait=%.0fs%s", slot, model, e.wait,
                                " daily_limit" if e.daily else "")
                except _TransportRetryExhausted as e:
                    trace.llm_error(model, str(e)[:80])
                    failed.add((slot, model))
                    last = e
                    transport_failure = e
                    with self._lock:
                        failures = self._breaker_failures.get((slot, model), 0) + 1
                        self._breaker_failures[(slot, model)] = failures
                        if failures >= 3:
                            self._breaker_open_until[(slot, model)] = self._now() + 30.0
                            self._breaker_failures[(slot, model)] = 0
                except _AuthFailed as e:
                    bad_slots.add(slot)
                    with self._lock:
                        self._invalid_slots.add(slot)
                    last = e
                    log.error("Groq credential rejected for slot=%s; trying another configured key", slot)
                except _Dead as e:
                    trace.llm_error(model, f"unavailable ({e})")
                    with self._lock:
                        self._dead.add((slot, model))
                    last = e
                    transport_failure = None
                    log.error("Groq lane slot=%s model=%s unavailable (%s)", slot, model, e)
                except (_Retryable, _NextModel) as e:
                    trace.llm_error(model, str(e)[:80])
                    failed.add((slot, model))
                    last = e
                    transport_failure = None
                    log.warning("Groq lane slot=%s model=%s failed: %s", slot, model, e)
            if waited:  # the single post-pause attempt failed too: stop here, never loop on a limited provider
                if isinstance(last, _Limited):
                    raise RateLimited(max(last.wait, 0.0), last.daily)
                if isinstance(last, _TransportRetryExhausted):
                    raise TransportError(str(last)) from last
                raise LLMError(f"all models failed: {last}")
        raise TransportError("LLM turn latency budget exhausted")

    # ------------------------------------------------------------------
    def _call_with_retries(self, slot, model, messages, tools, *, max_tokens=None,
                           reasoning_effort=None, response_format=None, timeout=None) -> dict:
        err: Exception | None = None
        for attempt in range(config.LLM_RETRIES + 1):
            try:
                return self._call(model, messages, tools, slot=slot, max_tokens=max_tokens,
                                  reasoning_effort=reasoning_effort, response_format=response_format,
                                  timeout=timeout)
            except _Retryable as e:  # 5xx / network / empty / malformed tool call: worth one more try on this model
                err = e
                if attempt < config.LLM_RETRIES:
                    delay = 0.4 * (attempt + 1) + random.uniform(0, 0.3)
                    trace.llm_sleep(delay)
                    self._sleep(delay)
                elif isinstance(e, _TransportRetryable):
                    raise _TransportRetryExhausted(str(e)) from e
        raise _NextModel(str(err))

    def _call(self, model: str, messages: list[dict], tools: list[dict] | None, *, slot: str = "key1",
              max_tokens: int | None = None, reasoning_effort: str | None = None,
              response_format: dict | None = None, timeout: float | None = None) -> dict:
        kw: dict = dict(model=model, messages=messages, temperature=config.LLM_TEMPERATURE,
                        max_tokens=max_tokens or config.LLM_MAX_TOKENS)
        if timeout is not None:
            kw["timeout"] = max(0.1, float(timeout))
        if tools:
            kw.update(tools=tools, tool_choice="auto")
        effort = reasoning_effort or config.REASONING_EFFORT
        if "reasoning_effort" in config.MODEL_PARAMS.get(model, {}) and effort:
            kw["reasoning_effort"] = effort
        if response_format:
            kw["response_format"] = response_format
        trace.llm_request(model)
        try:
            resp = self._clients[slot].chat.completions.create(**kw)
        except Exception as e:  # noqa: BLE001 - classify by what the SDK exposes
            classified = self._classify(e)
            if classified is e:
                raise
            raise classified from e
        try:
            m = resp.choices[0].message
        except (AttributeError, IndexError, TypeError) as e:
            raise _Retryable("empty response") from e
        calls = [{"id": tc.id, "name": tc.function.name, "arguments": tc.function.arguments or "{}"}
                 for tc in getattr(m, "tool_calls", None) or []]
        content = clean_content(getattr(m, "content", None))
        if not calls and not content:
            raise _Retryable("model returned neither text nor a tool call")
        usage = getattr(resp, "usage", None)
        completion_tokens = getattr(usage, "completion_tokens", None) if usage is not None else None
        reasoning_tokens = None
        if usage is not None:
            details = getattr(usage, "completion_tokens_details", None)
            reasoning_tokens = getattr(details, "reasoning_tokens", None)
            trace.llm_tokens(getattr(usage, "prompt_tokens", None), completion_tokens, reasoning_tokens)
        trace.llm_response_metadata(getattr(resp.choices[0], "finish_reason", None),
                                    completion_tokens, reasoning_tokens)
        return {"content": content, "tool_calls": calls}

    @staticmethod
    def _classify(e: Exception) -> Exception:
        status = getattr(e, "status_code", None)
        text = str(e).lower()
        if status == 429:
            wait, daily = retry_after_of(e)
            if wait is None:
                wait = config.LLM_DAILY_COOLDOWN if daily else config.LLM_DEFAULT_COOLDOWN
            elif daily and wait < 60:
                wait = config.LLM_DAILY_COOLDOWN
            return _Limited(wait + 0.25, daily)
        if status == 404 or "model_not_found" in text or "decommissioned" in text or "does not exist" in text:
            return _Dead(f"HTTP {status}")
        if status == 400 and "tool_use_failed" in text:
            return _Retryable("malformed tool call")
        if status in (401, 403):
            return _AuthFailed(f"authentication failed ({status})")
        if status in (408, 409, 500, 502, 503, 504):
            return _TransportRetryable(f"transient error ({status}): {type(e).__name__}")
        if status is None and is_transport_exception(e):
            return _TransportRetryable(f"network/timeout error: {type(e).__name__}")
        if status == 400 and "reasoning_effort" in text:
            return _NextModel("reasoning_effort rejected")
        if status is None:
            return e
        # Provider error bodies are not logged: they can contain request metadata.
        return _NextModel(f"HTTP {status}")


def create_provider() -> GroqLLM:
    """Construct the configured OpenAI-compatible provider behind one chat interface."""
    provider = config.LLM_PROVIDER
    if provider == "groq":
        return GroqLLM()
    if provider == "openai-compatible":
        if not config.OPENAI_COMPATIBLE_BASE_URL:
            raise LLMError("OPENAI_COMPATIBLE_BASE_URL is required for this provider")
        key = config.get_secret("OPENAI_COMPATIBLE_API_KEY")
        if not key:
            raise LLMError("OPENAI_COMPATIBLE_API_KEY is not set")
        return GroqLLM(api_key=key, base_url=config.OPENAI_COMPATIBLE_BASE_URL)
    raise LLMError("LLM_PROVIDER must be groq or openai-compatible")


def is_transport_exception(exc: BaseException) -> bool:
    name = type(exc).__name__.lower()
    module = type(exc).__module__.lower()
    transport_names = {"timeouterror", "timeoutexception", "apitimeouterror", "apiconnectionerror",
                       "connecterror", "connecttimeout", "readtimeout", "write_timeout", "networkerror"}
    return (name in transport_names or "timeout" in name or "connection" in name or
            "network" in name or module.startswith(("httpx", "httpcore", "requests", "urllib3")))
