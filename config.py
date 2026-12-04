"""Central configuration. Every tunable lives here; override through environment variables / .env."""
from __future__ import annotations

import os

from dotenv import load_dotenv

load_dotenv()


def _bool(name: str, default: bool) -> bool:
    v = os.getenv(name)
    return default if v is None else v.strip().lower() in {"1", "true", "yes", "on"}


# ---- TIX API -------------------------------------------------------------
TIX_BASE_URL = os.getenv("TIX_BASE_URL", "https://admin.tix-eg.com").rstrip("/")
TIX_SITE_URL = os.getenv("TIX_SITE_URL", "https://tix-eg.com").rstrip("/")  # storefront, used for product links
TIX_MEDIA_BASE = os.getenv("TIX_MEDIA_BASE", "").rstrip("/")  # prefix for relative image/video paths (default: TIX_BASE_URL)
TIX_ACCESS_TOKEN = os.getenv("TIX_ACCESS_TOKEN", "")  # optional; the endpoints used here are public
TIX_LANG = os.getenv("TIX_LANG", "ar")  # sent as Accept-Language
TIX_TIMEOUT = float(os.getenv("TIX_TIMEOUT", "10"))
TIX_RETRIES = int(os.getenv("TIX_RETRIES", "2"))  # extra attempts for 429/5xx/timeouts
MAX_PAGES = int(os.getenv("MAX_PAGES", "3"))  # pages read from paged endpoints when the catalogue snapshot is missing
CURRENCY = "EGP"

# ---- Catalogue snapshot (a cached copy of GET /api/products, refreshed in the background) ----
CATALOG_TTL = int(os.getenv("CATALOG_TTL", "900"))  # seconds
CATALOG_MAX_PAGES = int(os.getenv("CATALOG_MAX_PAGES", "100"))
CATALOG_WORKERS = int(os.getenv("CATALOG_WORKERS", "4"))  # parallel page downloads (kept modest: a burst can trigger 429)
CATALOG_PAGE_RETRIES = int(os.getenv("CATALOG_PAGE_RETRIES", "2"))  # sequential retries of pages that failed in the parallel pass
CATALOG_PAGE_RETRY_DELAY = float(os.getenv("CATALOG_PAGE_RETRY_DELAY", "0.5"))  # seconds; multiplied by the attempt number (backoff)
CATALOG_RETRY_TTL = int(os.getenv("CATALOG_RETRY_TTL", "30"))  # seconds until an incomplete/failed refresh is tried again (instead of CATALOG_TTL)
LIVE_CATEGORY_TTL = int(os.getenv("LIVE_CATEGORY_TTL", "60"))  # seconds a live category listing is reused

# ---- UI ------------------------------------------------------------------
ASSISTANT_SIDE = "left" if os.getenv("ASSISTANT_SIDE", "right").strip().lower() == "left" else "right"  # screen edge of the floating assistant

# ---- Agent ---------------------------------------------------------------
EMBEDDER = os.getenv("EMBEDDER", "fastembed").strip().lower()
V2_RATE_LIMIT_CONFIDENCE = float(os.getenv("V2_RATE_LIMIT_CONFIDENCE", "0.693"))
# Calibrated against the reviewed cheapest-followup cassette: this retains the
# unseen hoodie matches and drops low-relative-score items before price sorting.
# Keep a broad but still relevant pool for price-sorted continuations.
V2_RELEVANCE_SCORE_RATIO = float(os.getenv("V2_RELEVANCE_SCORE_RATIO", "0.7"))
MAX_STEPS = int(os.getenv("AGENT_MAX_STEPS", "2"))  # keep the normal search -> answer flow fast; still allows one refinement
HISTORY_MESSAGES = int(os.getenv("HISTORY_MESSAGES", "10"))  # recent chat messages sent to the LLM
SEARCH_LIMIT = int(os.getenv("SEARCH_LIMIT", "8"))  # products returned to the LLM per search
MAX_CARDS = int(os.getenv("MAX_CARDS", "5"))  # product cards shown to the customer per answer
TOOL_RESULT_CHARS = int(os.getenv("TOOL_RESULT_CHARS", "5000"))  # hard cap on one tool result sent to the LLM
MAX_USER_MESSAGE_CHARS = 500
SESSION_MESSAGE_LIMIT = int(os.getenv("SESSION_MESSAGE_LIMIT", "20"))
SESSION_MESSAGE_WINDOW_S = int(os.getenv("SESSION_MESSAGE_WINDOW_S", "600"))
SESSION_DAILY_TOKEN_BUDGET = int(os.getenv("SESSION_DAILY_TOKEN_BUDGET", "0"))  # legacy optional per-session cap; disabled for the daily question policy
# Free customer allowance: exactly 10 successful questions per local day.
# No dependency on number of model calls or token use. 0 disables this policy.
TRIAL_DAILY_QUESTIONS = max(0, int(os.getenv("TRIAL_DAILY_QUESTIONS", "10")))
TRIAL_DAY_TIMEZONE = os.getenv("TRIAL_DAY_TIMEZONE", "Africa/Cairo").strip()
TRIAL_DB_PATH = os.getenv("TRIAL_DB_PATH", "~/.tix/trial_usage.sqlite3").strip()

# ---- Groq ----------------------------------------------------------------
# Stage model order is explicit. Each model is tried with key1 then key2 before
# moving to the next model, and cooldowns apply to each individual lane.
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "groq").strip().lower()
OPENAI_COMPATIBLE_BASE_URL = os.getenv("OPENAI_COMPATIBLE_BASE_URL", "").strip()
GROQ_BASE_URL = os.getenv("GROQ_BASE_URL", "https://api.groq.com/openai/v1")
QWEN_MODEL = os.getenv("QWEN_MODEL", "qwen/qwen3.8-27b").strip()

def _model_list(name: str, default: list[str], legacy_name: str | None = None) -> list[str]:
    value = os.getenv(name, "").strip()
    if not value and legacy_name:
        legacy = os.getenv(legacy_name, "").strip()
        if legacy:
            value = ",".join([legacy, *[model for model in default if model != legacy]])
    models = [item.strip() for item in (value.split(",") if value else default) if item.strip()]
    return list(dict.fromkeys(models))


UNDERSTAND_MODELS = _model_list(
    "UNDERSTAND_MODELS", ["openai/gpt-oss-20b", "openai/gpt-oss-120b"], "UNDERSTAND_MODEL")
RESPOND_MODELS = _model_list(
    "RESPOND_MODELS", ["openai/gpt-oss-120b", "openai/gpt-oss-20b", QWEN_MODEL], "RESPOND_MODEL")
if QWEN_MODEL in RESPOND_MODELS:
    RESPOND_MODELS = [model for model in RESPOND_MODELS if model != QWEN_MODEL] + [QWEN_MODEL]
# Compatibility names for diagnostics and integrations that refer to the primary lane.
UNDERSTAND_MODEL = UNDERSTAND_MODELS[0]
RESPOND_MODEL = RESPOND_MODELS[0]
GROQ_MODELS = list(dict.fromkeys([*UNDERSTAND_MODELS, *RESPOND_MODELS]))

def _reasoning_effort(name: str) -> str:
    value = os.getenv(name, "low").strip().lower()
    return value if value in {"low", "medium", "high"} else "low"


UNDERSTAND_REASONING_EFFORT = _reasoning_effort("UNDERSTAND_REASONING_EFFORT")
RESPOND_REASONING_EFFORT = _reasoning_effort("RESPOND_REASONING_EFFORT")
LLM_TIMEOUT = float(os.getenv("LLM_TIMEOUT", "20"))
LLM_RETRIES = int(os.getenv("LLM_RETRIES", "0"))  # fail fast; a later customer message can retry without blocking this one
LLM_MAX_WAIT = float(os.getenv("LLM_MAX_WAIT", "6"))  # longest we will pause inside one customer turn waiting for a rate limit
LLM_DEFAULT_COOLDOWN = float(os.getenv("LLM_DEFAULT_COOLDOWN", "10"))  # when a 429 says nothing about when to retry
LLM_DAILY_COOLDOWN = float(os.getenv("LLM_DAILY_COOLDOWN", "900"))  # a daily quota will not recover in seconds
LLM_TURN_LATENCY_BUDGET = float(os.getenv("LLM_TURN_LATENCY_BUDGET", "24"))
LLM_TEMPERATURE = float(os.getenv("LLM_TEMPERATURE", "0.2"))
LLM_MAX_TOKENS = int(os.getenv("LLM_MAX_TOKENS", "800"))  # enough for a short shopping reply; reasoning models spend part on hidden reasoning
REASONING_EFFORT = os.getenv("REASONING_EFFORT", "low")  # backward-compatible default

# Request parameters are selected per model and merged with stage-specific limits.
# Qwen is deliberately last in RESPOND_MODELS; it runs in instruct mode and accepts
# JSON Schema output on Groq. Its completion cap is below the provider's 16,384 limit.
MODEL_PARAMS = {
    "openai/gpt-oss-120b": {"reasoning_effort": "low", "max_tokens": 800,
                            "response_format": {"type": "json_object"}},
    "openai/gpt-oss-20b": {"reasoning_effort": "low", "max_tokens": 1000,
                           "response_format": {"type": "json_object"}},
    QWEN_MODEL: {"reasoning_effort": "none", "max_tokens": min(800, 16384),
                 "response_format": {"type": "json_schema", "json_schema": {
                     "name": "tix_response", "strict": False,
                     "schema": {"type": "object", "additionalProperties": True}}}},
}

def get_groq_key() -> str:
    key = os.getenv("GROQ_API_KEY", "").strip()
    if key:
        return key

    try:
        import streamlit as st
        return str(st.secrets.get("GROQ_API_KEY", "")).strip()
    except Exception:
        return ""


def get_groq_keys() -> dict[str, str]:
    """Return configured key slots without exposing their values to diagnostics."""
    slots = {}
    for slot, name in (("key1", "GROQ_API_KEY"), ("key2", "GROQ_API_KEY_2")):
        value = os.getenv(name, "").strip()
        if not value:
            try:
                import streamlit as st
                value = str(st.secrets.get(name, "")).strip()
            except Exception:
                value = ""
        if value:
            slots[slot] = value
    return slots


def get_secret(name: str) -> str:
    value = os.getenv(name, "").strip()
    if value:
        return value
    try:
        import streamlit as st
        return str(st.secrets.get(name, "")).strip()
    except Exception:
        return ""


TIX_ACCESS_TOKEN = get_secret("TIX_ACCESS_TOKEN")


# ---- Guards --------------------------------------------------------------
HIDE_TEST_PRODUCTS = _bool("HIDE_TEST_PRODUCTS", True)
TEST_PRODUCT_PATTERN = os.getenv("TEST_PRODUCT_PATTERN", r"(?<![a-z])(test|demo|dummy)(?![a-z])|تجريبي|تجربة")
USER_TEST_KEYWORDS = ("test", "demo", "تيست", "تجريبي")  # if the customer says one of these, test products are allowed
CATALOG_CACHE_TTL = int(os.getenv("CATALOG_CACHE_TTL", "3600"))  # categories/brands cache inside the client


# ---- Catalog classification ------------------------------------------------
# A "generic" leaf is an audience/department/misc shelf that cannot say what a product IS. These words are matched on
# stems, so "رجالي"/"الرجالي" are the same. A leaf is generic when ALL its words are in this list ("ملابس حريمي"); a leaf
# with any other word ("تيشرتات رجالي") is a specific type. Do NOT add shelves that mostly hold accessories (e.g. إكسسوارات):
# for those the conflict-rejection is exactly what keeps "camera bag" out of a search for cameras.
GENERIC_LEAF_WORDS = (
    "رجالي", "حريمي", "نسائي", "اطفال", "ولادي", "بناتي", "شبابي", "بيبي", "ملابس", "ازياء", "موضة",
    "متنوع", "منوعات", "عام", "اخرى", "اخري", "فاشون", "فاشن", "ستايل", "اوفر", "سايز",
    "men", "women", "kids", "boys", "girls", "baby", "clothing", "clothes", "fashion", "other", "misc", "general",
)
# Data-driven rule: a leaf holding >= GENERIC_MIN_PRODUCTS products is also generic when no single name word is shared
# by at least GENERIC_COHERENCE of them. Below that size there is not enough evidence, so the leaf stays "specific".
GENERIC_MIN_PRODUCTS = int(os.getenv("GENERIC_MIN_PRODUCTS", "5"))
GENERIC_COHERENCE = float(os.getenv("GENERIC_COHERENCE", "0.35"))

# Spelling/spacing variants that are ONE word for type matching: (canonical token, variants). Separators inside a
# variant (space, hyphen, none) are interchangeable, and a plural suffix / the article "ال" is tolerated. Extend as needed.
TYPE_SPELLING_GROUPS = (
    ("تيشرت", ("تي شيرت", "تي شرت", "t shirt")),
    ("حريمي", ("بناتي", "بنات", "حريمي", "حريم", "نسائي", "نساء", "women", "womens", "ladies")),
    ("شاحن", ("محول طاقة", "محولات طاقة", "adapter", "wall charger", "power adapter", "charger")),
)

# A type word found only after one of these words is a compatibility mention ("case FOR iPhone"), not the product's type.
COMPAT_MARKERS = ("for", "ل", "مناسب", "مناسبه", "يناسب", "compatible", "compatibility")
