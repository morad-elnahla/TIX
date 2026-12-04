"""Conservative product identity evidence, independent of any product category.

Ancestors, descriptions and compatibility mentions are retrieval signals, never
proof of product type. Synonyms/translations come from the model, not a SKU map.
"""
import functools
import re
from collections import Counter

import config
from agent.guards import normalize, tokens
from tix.catalog import _close, _expand, _hit, _variants, stem


def words(text):
    return [w for w in tokens(text) if len(w) >= 2]


def contains(phrase, text):
    want = words(phrase)
    available = _expand(set(words(text)))
    return bool(want) and all(_hit(available, _variants(w)) for w in want)


@functools.lru_cache(maxsize=131072)
def head_matches(phrase, text):
    want, actual = words(phrase), words(text)
    def word_match(w, a):
        return bool(_expand({a}) & _variants(w)) or any(_close(x, y) for x in _expand({a}) for y in _variants(w))
    return bool(want and actual) and len(actual) >= len(want) and all(
        word_match(w, a) for w, a in zip(want, actual))


def mixed(label):
    # Mixed shelves ("X and Y", "X وY") cannot establish what an item IS.
    return bool(re.search(r"\s(?:و|and\b)|[&/>]", normalize(label)))


# ---------------------------------------------------------------- type gate
@functools.lru_cache(maxsize=8)
def _spelling_rules(groups):
    rules = []
    for canon, variants in groups:
        pats = ([r"[\s\-]*".join(re.escape(x) for x in re.split(r"[\s\-]+", normalize(v).strip()) if x)
                 for v in variants])
        pats.sort(key=len, reverse=True)
        # not preceded by a letter; optional article; whole word with an optional plural suffix
        rules.append((re.compile(r"(?<![^\W_])(?:ال)?(?:" + "|".join(pats) + r")(?:ات|ين|ان|es|s)?(?![^\W_])"), canon))
    return tuple(rules)


def canon(text):
    """Normalized text with spelling/spacing variants collapsed to one token:
    'تي شيرت' = 'تيشرت' = 'تيشيرت' = 'T-Shirt' = 'tshirts' -> 'تيشرت' (see config.TYPE_SPELLING_GROUPS)."""
    text = normalize(text)
    for rule, token in _spelling_rules(tuple((c, tuple(v)) for c, v in config.TYPE_SPELLING_GROUPS)):
        text = rule.sub(token, text)
    return text


def leaf_of(product):
    return product.subsubcategory or product.subcategory or product.category


def _stems(text):
    return {stem(w) for w in words(canon(text))}


def _name_words(product):
    """Canonical name words with a leading brand removed (brands are not type evidence)."""
    name, brand = words(canon(product.name)), words(canon(product.brand))
    return name[len(brand):] if brand and name[:len(brand)] == brand else name


def generic_leaf_by_label(leaf):
    """Label-only rule: a mixed shelf, or one whose words are all audience/department words (config)."""
    if mixed(leaf):
        return True
    leaf_stems = {stem(w) for w in words(canon(leaf))}
    generic = _stems(" ".join(config.GENERIC_LEAF_WORDS))
    return bool(leaf_stems) and leaf_stems <= generic


def generic_leaves(products):
    """Find shelves without a dominant product kind, based on one head noun per product."""
    groups = {}
    for p in products:
        leaf = leaf_of(p)
        if leaf:
            groups.setdefault(normalize(leaf), []).append(p)
    skip = _stems("رجالي حريمي نسائي اطفال ولادي بناتي شبابي بيبي men women kids boys girls baby")
    out = set()
    for leaf, items in groups.items():
        if len(items) < config.GENERIC_MIN_PRODUCTS:
            continue
        seen = Counter()
        for p in items:
            head = next((stem(w) for w in _name_words(p)
                         if len(stem(w)) >= 3 and not any(c.isdigit() for c in w)
                         and stem(w) not in skip), "")
            if head:
                seen[head] += 1
        if max(seen.values(), default=0) / len(items) < config.GENERIC_COHERENCE:
            out.add(leaf)
    return frozenset(out)


def _modifier_in_leaf(leaf, aliases):
    """True when the shelf label mentions an alias only as a modifier, never as the head of a component:
    "حوامل الموبايل والايباد" (holders OF phones) -> alias موبايل is a compatibility target, so the shelf is not phones."""
    for part in re.split(r"\s(?:و|and\b)|[&/>]", canon(leaf)):
        w = words(part)
        if any(head_matches(canon(a), " ".join(w[i:])) for a in aliases for i in range(1, len(w))):
            return True
    return False


def _compatibility_target_leaf(leaf, aliases):
    """Reject a device/category word used as the target of a usage shelf (e.g. mobiles for photography)."""
    leaf_stems = _stems(leaf)
    purpose = _stems("تصوير photography photo camera")
    return bool(leaf_stems & purpose and any(head_matches(canon(a), canon(leaf)) for a in aliases))


def _name_matches(product, aliases, anywhere):
    if anywhere:
        # Words after a compatibility marker ("for", "لـ", "مناسب"...) never count as the product's type.
        markers = {normalize(m) for m in config.COMPAT_MARKERS}
        raw = tokens(canon(product.name))
        brand = words(canon(product.brand))
        cut = next((i for i, w in enumerate(raw) if w in markers), len(raw))
        name = [w for w in raw[:cut] if len(w) >= 2]
        if brand and name[:len(brand)] == brand:
            name = name[len(brand):]
        return any(head_matches(canon(a), " ".join(name[i:])) for a in aliases for i in range(len(name)))
    return any(head_matches(canon(a), " ".join(_name_words(product))) for a in aliases)


def _specific_name_head_matches(product, aliases):
    """Match the product-name head, including common descriptive compounds such as Power Adapter."""
    raw = tokens(canon(product.name))
    brand = words(canon(product.brand))
    if brand and raw[:len(brand)] == brand:
        raw = raw[len(brand):]
    markers = {normalize(m) for m in config.COMPAT_MARKERS}
    raw = raw[:next((i for i, word in enumerate(raw) if word in markers), len(raw))]
    name = [word for word in raw if len(word) >= 2]
    if any(head_matches(canon(alias), " ".join(name)) for alias in aliases):
        return True
    modifiers = {stem(w) for w in words(
        "power wall usb fast wireless electric طاقة كهرباء رجالي حريمي نسائي بناتي ولادي اطفال شبابي شتوي شتوية صيفي صيفية men women kids boys girls")}
    head = [w for w in name if stem(w) not in modifiers]
    return bool(head and any(head_matches(canon(alias), " ".join(head)) for alias in aliases))


def _name_head_is_accessory(product, aliases):
    """Do not treat a device followed by its accessory noun as the device itself."""
    name = _name_words(product)
    accessory = {"case", "bag", "cover", "charger", "cable", "stand", "holder", "grinder",
                 "كفر", "جراب", "شاحن", "حامل", "وصله", "وصلة", "مطحنة"}
    return bool(len(name) > 1 and stem(name[1]) in accessory
                and any(head_matches(canon(alias), name[0]) for alias in aliases))


@functools.lru_cache(maxsize=65536)
def _type_matches_cached(product, aliases, generic, allow_name_override):
    """Does the product's own identity match one of the requested type aliases?

    1. The deepest catalogue label (leaf = subsubcategory or subcategory or category) names the alias -> True.
    2. Otherwise the leaf decides how far the NAME may be trusted:
       * SPECIFIC leaf (it names a type, e.g. "كفرات", "موبايلات", "تيشرتات"): it conflicts with the alias, so reject.
         The shelf is the strongest evidence that a phone case is not a phone, whatever its name mentions.
       * GENERIC leaf (audience/department such as رجالي، حريمي، ملابس; a mixed shelf "X وY"; or a shelf whose
         products share no common name word) or no leaf at all: the shelf says nothing about the type, so decide
         from the name.
    A leaf is generic when (a) it is mixed, or all its words are in config.GENERIC_LEAF_WORDS, or (b) its normalized
    label is in `generic`, the set returned by generic_leaves(catalogue) (shelf with >= GENERIC_MIN_PRODUCTS items and
    no name word shared by GENERIC_COHERENCE of them). Without `generic`, only (a) applies.
       Exception: if the generic/mixed shelf label itself names the alias only as a modifier ("حوامل الموبايل
       والايباد" = holders OF phones) the shelf is a compatibility shelf, so the name is not consulted: reject.
    3. Name check (after brand removal and spelling normalization, so "تي شيرت" = "تيشرت" = "T-Shirt"):
       generic/mixed leaf -> the alias may appear ANYWHERE before a compatibility marker (for/لـ/مناسب/...);
       no leaf -> head word only, as before. A set ("طقم قميص وفستان") matches the alias "طقم" without its pieces.
    """
    leaf = leaf_of(product)
    if leaf and _compatibility_target_leaf(leaf, aliases):
        return False
    if leaf and not mixed(leaf) and any(head_matches(canon(a), canon(leaf)) for a in aliases):
        return True
    if not leaf:
        audience = _stems("حريمي نسائي بناتي رجالي ولادي اطفال شبابي men women ladies girls boys kids")
        if any(_stems(canon(a)) & audience for a in aliases):
            return _name_matches(product, aliases, anywhere=True)
        return _name_matches(product, aliases, anywhere=False)
    if not (generic_leaf_by_label(leaf) or normalize(leaf) in generic):
        if allow_name_override and _specific_name_head_matches(product, aliases):
            # Don't let a requested device word at the start of an accessory name
            # turn the accessory into that device (camera bag, phone case, etc.).
            if not _name_head_is_accessory(product, aliases):
                return True
        return False
    if _modifier_in_leaf(leaf, aliases):
        return False
    if _name_head_is_accessory(product, aliases):
        return False
    return _name_matches(product, aliases, anywhere=True)


def type_matches(product, aliases, generic=frozenset(), allow_name_override=False):
    """Cached wrapper: gating and fallback can ask about the same immutable product repeatedly."""
    return _type_matches_cached(product, tuple(aliases), frozenset(generic), bool(allow_name_override))


def infer_types(text, products):
    """Recognize real catalogue labels in user text, choosing the requested head
    before a compatibility suffix (e.g. 'cable for phone'). No phone-specific rule.
    Unrecognized translations are supplied through product_types in the tool call.
    """
    text = re.split(r"(?:سيبك من.*?(?:وريني|عايز)|instead|switch to)", normalize(text))[-1]
    user_words = words(text)
    labels = {label for p in products for label in (p.category, p.subcategory, p.subsubcategory)
              if label and not mixed(label)}
    matches = []
    for label in labels:
        if contains(label, text):
            for i, word in enumerate(user_words):
                if head_matches(words(label)[0], word):
                    matches.append((i, -len(words(label)), label))
                    break
    return [min(matches)[2]] if matches else []


def followup(text):
    return bool(re.search(r"^(?:وريني كمان|وريني تاني|وريلي كمان|هات كمان|طب\b|والارخص|ارخص|الارخص|فيه ارخص|فيه حاجه ارخص|اقل|كمان|cheaper\b|more\b|what about\b)", normalize(text)))


def choose_types(text, inferred, supplied):
    """A compatible device later in the sentence must not override its requested accessory."""
    user_words = words(text)
    def position(aliases):
        return min((i for a in aliases for i, word in enumerate(user_words)
                    if head_matches(words(a)[0], word)), default=len(user_words) + 1)
    if supplied and (not inferred or position(supplied) < position(inferred)):
        return supplied
    return inferred or supplied
