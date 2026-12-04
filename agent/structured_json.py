"""Tolerant extraction of one balanced JSON object from model text."""
from __future__ import annotations

import json


def first_json_object(text: str) -> dict | None:
    """Extract and parse the first balanced object, ignoring code fences and surrounding prose."""
    source = text or ""
    start = source.find("{")
    if start < 0:
        return None
    depth = 0
    quoted = False
    escaped = False
    for index in range(start, len(source)):
        char = source[index]
        if quoted:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                quoted = False
            continue
        if char == '"':
            quoted = True
        elif char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                try:
                    value = json.loads(source[start:index + 1])
                except (ValueError, TypeError):
                    return None
                return value if isinstance(value, dict) else None
    return None


def is_truncated_json_object(text: str) -> bool:
    """True when a response begins an object but ends before its braces balance."""
    source = text or ""
    start = source.find("{")
    if start < 0:
        return False
    depth = 0
    quoted = escaped = False
    for char in source[start:]:
        if quoted:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                quoted = False
        elif char == '"':
            quoted = True
        elif char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                return False
    return depth > 0 or quoted
