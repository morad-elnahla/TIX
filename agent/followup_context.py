"""Deterministic conversational references and hard shopping constraints.

The LLM is allowed to interpret shopping language, but never to reinterpret a
card number or bypass an explicit catalogue price/department boundary.
"""
from __future__ import annotations

import math
import re
from dataclasses import replace

from agent.guards import normalize
from agent.understand import QuerySpec


_CLOTH_WORDS = (
    "لبس", "هدوم", "ملابس", "فاشون", "clothing", "apparel", "outfit",
    "هودي", "جاكيت", "سويت شيرت", "سويتر", "بلوفر", "ترينج", "طقم ملابس",
    "قميص", "فستان", "بلوزه", "بنطلون", "كارديجان", "معطف",
)
_FOOTWEAR = ("حذاء", "احذيه", "لوفر", "جزمه", "كوتشي", "شنطه", "شنط", "حقيبه", "صندل", "shoe", "bag", "sneaker", "loafer")
_APPAREL_NAME = (
    "هودي", "جاكيت", "سويت شيرت", "سويتشيرت", "سويتر", "بلوفر", "ترينج", "قميص", "فستان",
    "بلوزه", "بنطلون", "تيشيرت", "تي شيرت", "كارديجان", "معطف", "بالطو", "جيبه",
    "شيميز", "بيجامه", "عبايه", "تونيك", "skirt", "jacket", "dress", "hoodie", "sweatshirt",
)
_WINTER_SIGNALS = (
    "شتوي", "شتويه", "جاكيت", "هودي", "بلوفر", "سويتر", "سويت شيرت", "سويتشيرت",
    "ترينج", "كارديجان", "معطف", "بالطو", "صوف", "فرو", "كم طويل", "اكمام طويل",
    "denim", "جينز", "hoodie", "jacket", "sweatshirt", "sweater", "winter", "fleece",
)
_WOMEN = ("حريمي", "نسائي", "نسواني", "سيدات", "بناتي", "women", "ladies", "female")
_MEN = ("رجالي", "رجاله", "men", "male")
_KIDS = ("اطفال", "طفل", "ولادي", "بيبي", "kids", "baby", "boys", "girls")
_DETAILS = ("تفاصيل", "تفاصيله", "معلومات", "مواصفات", "احكي", "وريني", "اعرض", "tell me", "details", "product")
_ORDINAL_WORDS = {"الاول": 1, "الاولاني": 1, "التاني": 2, "الثاني": 2,
                  "الثالث": 3, "التالت": 3, "الرابع": 4, "الخامس": 5}
_PRICE_NUMBER = r"(?:\d{1,3}(?:[,\s]\d{3})+|\d+(?:\.\d+)?|الف|الالف|الفين|الالفين)"


def _number(value: str) -> float | None:
    value = normalize(value).replace(",", "").replace(" ", "")
    if value in {"الف", "الالف"}:
        return 1000.0
    if value in {"الفين", "الالفين"}:
        return 2000.0
    try:
        return float(value)
    except ValueError:
        return None


def stated_price_bounds(message: str) -> tuple[float | None, float | None] | None:
    """Read explicit ranges/comparisons only; do not infer values from card numbers."""
    t = normalize(message)
    n = _PRICE_NUMBER
    between = re.search(rf"\b(?:من|بين)\s+({n})\s*(?:ل\s*|الي\s*|و\s*|to\s*|-\s*)({n})\b", t)
    if between:
        low, high = _number(between.group(1)), _number(between.group(2))
        if low is not None and high is not None and low <= high:
            return low, high
    above = re.search(rf"(?:فوق|اكتر من|اكثر من|اعلي من|اغلي من|over|above|>)\s*({n})\b", t)
    if above:
        low = _number(above.group(1))
        return (math.nextafter(low, math.inf), None) if low is not None else None
    below = re.search(rf"(?:تحت|اقل من|ارخص من|under|below|<)\s*({n})\b", t)
    if below:
        high = _number(below.group(1))
        return (None, math.nextafter(high, -math.inf)) if high is not None else None
    return None


def _has_any(text: str, terms: tuple[str, ...]) -> bool:
    return any(term in text for term in terms)


def _has_audience(text: str, terms: tuple[str, ...]) -> bool:
    """English 'men' must not match 'women'; 'male' must not match 'female'."""
    return any(bool(re.search(rf"(?<![a-z]){re.escape(term)}(?![a-z])", text))
               if term.isascii() else term in text for term in terms)


def explicit_audience(message: str) -> str | None:
    t = normalize(message)
    if _has_audience(t, _WOMEN):
        return "women"
    if _has_audience(t, _MEN):
        return "men"
    if _has_audience(t, _KIDS):
        return "kids"
    return None


def is_apparel_request(spec: QuerySpec) -> bool:
    words = normalize(" ".join(spec.kinds))
    return _has_any(words, _CLOTH_WORDS) and not _has_any(words, _FOOTWEAR)


def product_fits_apparel(product, spec: QuerySpec) -> bool:
    """Protect broad clothing requests from footwear, bags and wrong genders.

    Use catalogue department when available; for products lacking taxonomy,
    demand a clothing head noun in their names. No product metadata is invented.
    """
    if not is_apparel_request(spec):
        return True
    path = normalize(product.path or "")
    name = normalize(product.name or "")
    if _has_any(path, ("احذيه", "الاحذيه", "حقائب", "شنط", "اكسسوارات", "accessories", "shoes", "bags")):
        return False
    if "طقم ملابس" in normalize(" ".join(spec.kinds)) and not _has_any(name, ("طقم", "ترينج", "بدله", "قطعتين", "set", "suit")):
        return False
    if _has_any(name, _FOOTWEAR) and not _has_any(name, ("طقم ملابس",)):
        return False
    if path and _has_any(path, ("الكترونيات", "عنايه", "تجميل", "العاب", "حلاقه", "electronics", "beauty")):
        return False
    if not ("ملابس" in path or "فاشون" in path or _has_any(name, _APPAREL_NAME)):
        return False
    aud = normalize(product.audience or "")
    identity = " ".join((name, path, aud))
    if spec.audience == "women" and _has_audience(identity, _MEN):
        return False
    if spec.audience == "men" and (_has_audience(identity, _WOMEN) or _has_audience(identity, _KIDS)):
        return False
    if spec.audience == "women" and _has_audience(identity, _KIDS) and not _has_audience(identity, _WOMEN):
        return False
    if spec.audience == "kids" and (_has_audience(identity, _MEN) or _has_audience(identity, ("حريمي", "نسائي", "سيدات"))):
        return False
    if _has_any(normalize(" ".join(spec.kinds)), ("شتوي", "شتويه", "winter")):
        # In a generic fashion shelf, a shirt or dress with long sleeves can be winter-suitable.
        if not _has_any(name + " " + normalize(product.short_description or ""), _WINTER_SIGNALS):
            return False
    return True


def refine_spec_from_context(message: str, spec: QuerySpec, previous: QuerySpec | None) -> QuerySpec:
    """Preserve a prior requested department when the next utterance changes only filters.

    This runs *after* understanding and before retrieval, to defend against
    an LLM spuriously treating a contextual follow-up as a new unrelated query.
    """
    bounds = stated_price_bounds(message)
    aud = explicit_audience(message)
    t = normalize(message)
    updates = {}
    if bounds is not None:
        updates.update(min_price=bounds[0], max_price=bounds[1])
    if aud:
        updates["audience"] = aud
    if previous is not None:
        same_budget = bool(re.search(r"(?:نفس|زي|بنفس)\s+(?:الميزانيه|السعر|الرنج|budget)", t))
        price_only = bool(bounds is not None and not _has_any(t, _CLOTH_WORDS + _FOOTWEAR) and
                          ("ميزانيه" in t or "السعر" in t or "خلي" in t or "من" in t or "فوق" in t))
        audience_only = bool(aud and not _has_any(t, _CLOTH_WORDS + _FOOTWEAR) and
                             (same_budget or "وريني" in t or "عايز" in t))
        if (same_budget and aud) or price_only or audience_only:
            # A changed budget or gender is a NEW result set, not "show the
            # next page". Using more used to exclude all previously shown
            # matches and caused false "out of stock" responses.
            updates["intent"] = "search"
            # Preserve previous item, but swap the gender in all old kind phrases.
            kinds = list(previous.kinds)
            if aud and aud != previous.audience:
                target = "حريمي" if aud == "women" else "رجالي" if aud == "men" else "اطفال"
                remove = _WOMEN + _MEN + _KIDS
                kinds = [re.sub(r"\s+", " ", " ".join(
                    [word for word in normalize(k).split() if word not in remove] + [target]
                )).strip() for k in kinds]
            if kinds:
                updates["kinds"] = kinds
            if same_budget:
                updates["min_price"] = previous.min_price
                updates["max_price"] = previous.max_price
            elif price_only:
                updates["audience"] = aud or previous.audience
        elif spec.intent == "more" and previous is not None:
            # A generic 'show more' may be correctly parsed with no kinds.
            if not spec.kinds:
                updates["kinds"] = list(previous.kinds)
    outfit_request = re.search(r"\bطقم\s+(?:هدوم|ملابس|لبس|بناتي|حريمي|رجالي)\b", t)
    if outfit_request:
        updates["intent"] = "search"
        prior_apparel = previous is not None and is_apparel_request(previous)
        winter = "شتوي" in t or (prior_apparel and "صيف" not in t and "شتوي" in " ".join(previous.kinds))
        updates["kinds"] = ["طقم ملابس شتوي" if winter else "طقم ملابس"]
        if bounds is None and prior_apparel:
            updates.update(min_price=previous.min_price, max_price=previous.max_price)
    return spec.model_copy(update=updates) if updates else spec


def asks_about_recommendation(message: str) -> bool:
    """Recognize a buying decision about a displayed item, not a new product search."""
    text = normalize(message)
    return bool(re.search(
        r"\b(?:[بت]?ترشح(?:هولي|هالي|يهولي|يهالي)|بتنصحني بيه|"
        r"(?:ب?ترشحلي|تنصحني ب)\s*(?:الطقم|المنتج|القطعه|الفستان|الجاكيت)\s+(?:ده|دي)|"
        r"(?:ممكن |ليه |لي |تنصحني )?اشتري(?:ه|ها))\b", text))


def requested_list_position(message: str, session) -> int | None:
    """User-facing ordinal numbers are positions in the latest displayed list, NOT product IDs."""
    t = normalize(message)
    detail = _has_any(t, _DETAILS) or asks_about_recommendation(message)
    number = re.search(r"(?:\bرقم\s*|\bnumber\s*|#\s*)(\d{1,2})\b", t)
    if number and (detail or (latest_list_ids(session) and number.group(0) == t.strip())):
        ordinal = int(number.group(1))
        return ordinal if 1 <= ordinal <= 20 else None
    if detail:
        for term, ordinal in _ORDINAL_WORDS.items():
            if re.search(rf"(?<!\w){re.escape(term)}(?!\w)", t):
                return ordinal
    # A corrective reference after an actual details request should retain
    # the numbered list, not search for a new product named 'الملابس'.
    if (getattr(session, "last_reference_ordinal", None) and
            ("اقصد" in t or "قصدي" in t) and
            _has_any(t, ("الملابس", "الهدوم", "اللبس", "القائمه", "القائمة"))):
        return session.last_reference_ordinal
    return None


def latest_list_ids(session) -> list[int]:
    if session.last_product_list_ids:
        return list(session.last_product_list_ids)
    for turn in reversed(session.messages):
        if turn.get("role") == "assistant":
            ids = [int(pid) for pid in turn.get("shown_ids", []) if str(pid).isdigit()]
            if ids:
                return ids
    return []
