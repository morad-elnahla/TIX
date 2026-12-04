"""Small authenticated HTTP wrapper around the existing v2 sales agent."""
from __future__ import annotations

import hmac
import logging
import os
import threading
from contextlib import asynccontextmanager
from dataclasses import dataclass
from urllib.parse import urlsplit

from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, ConfigDict, Field
from starlette.concurrency import run_in_threadpool

import config
from agent.agent import SalesAgent
from agent.prompt_data import clean_model_reply
from tix.schemas import storefront_url
from agent.trial import DuplicateQuestion
from agent.state import Session

API_VERSION = "2.0.0"
log = logging.getLogger("tix.api")
MAX_API_SESSIONS = 4096
MAX_SESSION_ID_CHARS = 128


class ChatRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    session_id: str = Field(min_length=1, max_length=MAX_SESSION_ID_CHARS)
    # Trusted storefront backend supplies a verified stable account identifier.
    # Without account auth we can only enforce per session_id (not per human).
    user_id: str | None = Field(default=None, min_length=1, max_length=MAX_SESSION_ID_CHARS)
    request_id: str | None = Field(default=None, min_length=1, max_length=128)
    message: str = Field(min_length=1)


class ProductCard(BaseModel):
    id: int
    name: str
    price: float | None
    url: str | None
    image: str | None


class ChatResponse(BaseModel):
    reply: str
    cards: list[ProductCard]
    absent: bool


@dataclass
class SessionEntry:
    session: Session
    lock: threading.Lock


class SessionStore:
    """Bounded API session state; preserves the agent's counters and cache per session id."""

    def __init__(self, capacity: int = MAX_API_SESSIONS):
        self.capacity = capacity
        self._entries: dict[tuple[str, str], SessionEntry] = {}
        self._lock = threading.RLock()

    def get(self, session_id: str, user_id: str | None = None) -> SessionEntry:
        # Separate users can legitimately choose the same session_id. Never
        # share their shopping history, card references or search cache.
        key = (user_id if user_id is not None else "", session_id)
        with self._lock:
            entry = self._entries.get(key)
            if entry is not None:
                return entry
            if len(self._entries) >= self.capacity:
                raise HTTPException(status_code=503, detail="Session capacity reached")
            entry = SessionEntry(Session(), threading.Lock())
            self._entries[key] = entry
            return entry


def _http_url(value) -> str | None:
    if not isinstance(value, str) or not value.strip():
        return None
    candidate = value.strip()
    try:
        parsed = urlsplit(candidate)
    except ValueError:
        return None
    if parsed.scheme.lower() not in {"http", "https"} or not parsed.netloc:
        return None
    return candidate


def _card_payload(raw: dict) -> ProductCard | None:
    try:
        product_id = int(raw.get("id"))
    except (TypeError, ValueError):
        return None
    price = raw.get("price")
    if isinstance(price, bool) or not isinstance(price, (int, float)):
        price = None
    return ProductCard(
        id=product_id,
        name=clean_model_reply(raw.get("name", "")).strip()[:500],
        price=price,
        url=storefront_url(raw.get("url"), product_id),
        image=_http_url(raw.get("image")),
    )


def create_app(*, agent_factory=SalesAgent, api_key: str | None = None,
               allowed_origins: list[str] | None = None) -> FastAPI:
    """Create the API; factory arguments make offline endpoint tests straightforward."""
    resolved_origins = allowed_origins
    if resolved_origins is None:
        resolved_origins = [origin.strip() for origin in os.getenv("ALLOWED_ORIGINS", "").split(",")
                            if origin.strip()]

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        configured_key = api_key if api_key is not None else os.getenv("API_KEY", "").strip()
        if not configured_key:
            raise RuntimeError("API_KEY must be set before starting the API")
        agent = agent_factory()
        # Warm-up is outside request timing and readiness remains false until it finishes.
        warmup_ok = await run_in_threadpool(agent.warmup, True)
        app.state.api_key = configured_key
        app.state.agent = agent
        app.state.sessions = SessionStore()
        agent_ready = getattr(agent, "ready", True)
        if callable(agent_ready):
            agent_ready = agent_ready()
        app.state.ready = warmup_ok is not False and bool(agent_ready)
        if not app.state.ready:
            log.error("API startup incomplete: snapshot/index readiness checks failed")
        try:
            yield
        finally:
            app.state.ready = False

    app = FastAPI(title="TIX Sales Agent API", version=API_VERSION, lifespan=lifespan,
                  docs_url=None, redoc_url=None)
    app.state.ready = False
    app.state.api_key = ""
    app.state.agent = None
    app.state.sessions = SessionStore()
    app.add_middleware(
        CORSMiddleware,
        allow_origins=resolved_origins,
        allow_credentials=False,
        allow_methods=["GET", "POST"],
        allow_headers=["Content-Type", "X-API-Key"],
    )

    async def require_api_key(request: Request, x_api_key: str | None = Header(default=None, alias="X-API-Key")):
        if not request.app.state.ready:
            raise HTTPException(status_code=503, detail="Service is warming up")
        expected = request.app.state.api_key
        if not x_api_key or not hmac.compare_digest(x_api_key, expected):
            raise HTTPException(status_code=401, detail="Invalid API key")

    @app.get("/health", dependencies=[Depends(require_api_key)])
    async def health():
        if not app.state.ready:
            raise HTTPException(status_code=503, detail="Service is warming up")
        llm = getattr(app.state.agent, "llm", None)
        lanes = getattr(llm, "alive_lanes", 0)
        return {"status": "ready", "llm_lanes_alive": int(lanes)}

    @app.get("/version", dependencies=[Depends(require_api_key)])
    async def version():
        return {"version": API_VERSION, "pipeline": "v2"}

    @app.post("/admin/catalog/refresh", dependencies=[Depends(require_api_key)])
    async def refresh_catalog(request: Request, x_catalog_refresh_token: str | None = Header(default=None, alias="X-Catalog-Refresh-Token")):
        """Call from a trusted TIX backend after catalog writes, never from a browser.

        The response is returned only after the replacement vector index is ready.
        """
        expected = os.getenv("CATALOG_REFRESH_TOKEN", "").strip()
        if not expected or not x_catalog_refresh_token or not hmac.compare_digest(expected, x_catalog_refresh_token):
            raise HTTPException(status_code=403, detail="Catalog refresh not authorized")
        agent = request.app.state.agent
        catalog = getattr(getattr(agent, "tools", None), "catalog", None)
        orchestrator = getattr(agent, "_v2", None)
        if catalog is None or orchestrator is None:
            raise HTTPException(status_code=503, detail="Catalog refresh unavailable")

        def rebuild():
            before = catalog.version
            if not catalog.load():
                return False, before
            index = orchestrator.index.get(catalog.products, catalog.version, wait_initial=True)
            fresh = bool(index is not None and index.version == catalog.version)
            return fresh, catalog.version

        # Serializes refresh requests; concurrent webhooks must not trigger duplicate builds.
        if not hasattr(app.state, "refresh_lock"):
            app.state.refresh_lock = threading.Lock()
        def locked_rebuild():
            with app.state.refresh_lock:
                return rebuild()
        fresh, version = await run_in_threadpool(locked_rebuild)
        if not fresh:
            raise HTTPException(status_code=503, detail="Catalog/index refresh did not complete")
        return {"status": "ready", "catalog_version": version}

    @app.post("/chat", response_model=ChatResponse, dependencies=[Depends(require_api_key)])
    async def chat(body: ChatRequest, request: Request):
        message = body.message
        if len(message) > config.MAX_USER_MESSAGE_CHARS:
            raise HTTPException(status_code=413, detail="Message exceeds the 500 character limit")
        entry = request.app.state.sessions.get(body.session_id, body.user_id)

        def run_turn():
            with entry.lock:
                entry.session.trial_subject = ("api:user:" + body.user_id if body.user_id
                                               else "api:session:" + body.session_id)
                # Policy short-circuits may not enter the orchestrator, so clear any
                # previous structured absence value before delegating this turn.
                entry.session.v2_response_absent = None
                try:
                    kwargs = {"request_id": body.request_id} if body.request_id else {}
                    reply = request.app.state.agent.run(message, entry.session, **kwargs)
                except DuplicateQuestion:
                    raise HTTPException(status_code=409, detail="Question already submitted") from None
                assistant = next((turn for turn in reversed(entry.session.messages)
                                  if turn.get("role") == "assistant"), {})
                cards = [_card_payload(card) for card in assistant.get("products", [])
                         if isinstance(card, dict)]
                cards = [card for card in cards if card is not None]
                absent = entry.session.v2_response_absent
                if not isinstance(absent, bool):
                    absent = entry.session.search_outcome == "empty"
                return ChatResponse(reply=clean_model_reply(reply), cards=cards, absent=absent)

        return await run_in_threadpool(run_turn)

    return app


app = create_app()
