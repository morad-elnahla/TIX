"""Encoding for untrusted user/catalogue text placed into model prompts."""
from __future__ import annotations

import json
import re


def quote_untrusted(value: object) -> str:
    """Return an unambiguous JSON string so embedded delimiters stay data."""
    return json.dumps(str(value or ""), ensure_ascii=False)


def quote_history(history: list[dict]) -> list[dict]:
    """Preserve conversation roles while explicitly encoding their untrusted text."""
    return [{"role": row.get("role", "user"),
             "content": "UNTRUSTED_CONVERSATION_TEXT_JSON=" + quote_untrusted(row.get("content", ""))}
            for row in history]


def clean_model_reply(value: object) -> str:
    """Remove HTML elements and markdown links before any customer-facing surface."""
    text = str(value or "")
    text = re.sub(r"<\s*(script|style)\b[^>]*>.*?<\s*/\s*\1\s*>", "", text,
                  flags=re.IGNORECASE | re.DOTALL)
    text = re.sub(r"<[^>]*>", "", text)
    text = re.sub(r"!?\[([^\]]*)\]\((?:[^()]|\([^()]*\))*\)", r"\1", text)
    return text
