"""Conservative product identity evidence, independent of any product category.

Ancestors, descriptions and compatibility mentions are retrieval signals, never
proof of product type. Synonyms/translations come from the model, not a SKU map.
"""
import re

from agent.guards import normalize, tokens
from tix.catalog import _close, _expand, _hit, _variants


def words(text):
    return [w for w in tokens(text) if len(w) >= 2]


def contains(phrase, text):
    want = words(phrase)
    available = _expand(set(words(text)))
    return bool(want) and all(_hit(available, _variants(w)) for w in want)


def head_matches(phrase, text):
    want, actual = words(phrase), words(text)
    return bool(want and actual) and len(actual) >= len(want) and all(
        (bool(_expand({a}) & _variants(w)) or
         any(_close(x, y) for x in _expand({a}) for y in _variants(w))) for w, a in zip(want, actual))


def mixed(label):
    # Mixed shelves ("X and Y", "X وY") cannot establish what an item IS.
    return bool(re.search(r"\s(?:و|and\b)|[&/>]", normalize(label)))


def type_matches(product, aliases):
    leaf = product.subsubcategory or product.subcategory or product.category
    if not mixed(leaf) and any(head_matches(a, leaf) for a in aliases):
        return True
    # An explicit conflicting deepest category beats a name mentioning compatibility.
    if leaf and not mixed(leaf):
        return False
    name = words(product.name)
    brand = words(product.brand)
    if brand and name[:len(brand)] == brand:
        name = name[len(brand):]
    return any(head_matches(a, " ".join(name)) for a in aliases)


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
    return bool(re.search(r"^(?:طب\b|والارخص|ارخص|الارخص|فيه ارخص|فيه حاجه ارخص|اقل|كمان|cheaper\b|more\b|what about\b)", normalize(text)))


def choose_types(text, inferred, supplied):
    """A compatible device later in the sentence must not override its requested accessory."""
    user_words = words(text)
    def position(aliases):
        return min((i for a in aliases for i, word in enumerate(user_words)
                    if head_matches(words(a)[0], word)), default=len(user_words) + 1)
    if supplied and (not inferred or position(supplied) < position(inferred)):
        return supplied
    return inferred or supplied
