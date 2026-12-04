"""Shared catalogue/query normalization for quantities and measurement units."""
from __future__ import annotations

import re

from agent.guards import normalize

_DIGITS = str.maketrans(
    "٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹",
    "01234567890123456789",
)
_UNIT_PATTERNS = (
    (re.compile(r"(\d+(?:\.\d+)?)\s*(?:مللي\s*امبير|ملي\s*امبير|mah|ma\s*h)(?=$|[^\w])", re.I), r"\1mah"),
    (re.compile(r"(\d+(?:\.\d+)?)\s*(?:واط|وات|w(?:att)?s?)(?=$|[^\w])", re.I), r"\1w"),
    (re.compile(r"(\d+(?:\.\d+)?)\s*(?:مل|ml)(?=$|[^\w])", re.I), r"\1ml"),
    (re.compile(r"(\d+(?:\.\d+)?)\s*(?:جرام|جم|g(?:ram)?s?)(?=$|[^\w])", re.I), r"\1g"),
    (re.compile(r"(\d+(?:\.\d+)?)\s*(?:جيجا(?:بايت)?|gb|gigabytes?)(?=$|[^\w])", re.I), r"\1gb"),
    (re.compile(r"(\d+(?:\.\d+)?)\s*(?:تيرا(?:بايت)?|tb|terabytes?)(?=$|[^\w])", re.I), r"\1tb"),
    (re.compile(r"(\d+(?:\.\d+)?)\s*(?:بوصه|inch(?:es)?)(?=$|[^\w])", re.I), r"\1inch"),
    (re.compile(r"(\d+(?:\.\d+)?)\s*(?:سم|cm)(?=$|[^\w])", re.I), r"\1cm"),
    (re.compile(r"(\d+(?:\.\d+)?)\s*(?:هرتز|hz)(?=$|[^\w])", re.I), r"\1hz"),
)


def normalize_units(text: str) -> str:
    """Canonicalize number+unit pairs (e.g. Arabic ٤٠ واط and 40W -> 40w)."""
    value = normalize((text or "").translate(_DIGITS))
    for pattern, replacement in _UNIT_PATTERNS:
        value = pattern.sub(replacement, value)
    return re.sub(r"\s+", " ", value).strip()
