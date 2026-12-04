"""The agent's tools: thin, honest wrappers around the real TIX API (plus the cached catalogue snapshot).

Every tool returns a small JSON-able dict and NEVER raises: failures come back as {"error": ...} so the model can
explain them to the customer. Nothing here invents data; products the model may put on screen are exactly the ones
a tool has returned during this conversation (Session.seen)."""
from __future__ import annotations

import dataclasses
import logging
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import config
from agent import guards, relevance, render, trace
from agent.state import Session
from tix.catalog import Catalog
from tix.client import TixAPIError, TixClient
from tix.schemas import Product, clean_html, extract_items, extract_last_page, label, media_urls, parse_price, video_urls

log = logging.getLogger("tix.tools")

REASONS = ("no_results", "budget_filtered", "filtered_out", "all_results_shown", "api_incomplete", "api_timeout", "verifier_unavailable",
           "rate_limited", "invalid_arguments")

MIN_SCORE = 0.5  # a candidate must match at least half of a query's words

_BUDGET_CLAUSE = re.compile(
    r"(?P<op>فوق|اعلى\s+من|اكتر\s+من|اكثر\s+من|above|over|more\s+than|at\s+least|"
    r"تحت|اقل\s+من|less\s+than|below|under|up\s+to)\s*(?:ال\s*)?"
    r"(?:(?P<num>\d[\d,]*(?:\.\d+)?)(?!\d)(?:\s*(?P<unit>جنيه(?:ات)?|ج\.م|ج|egp|le|pounds?|الف|الاف|k|thousand))?|"
    r"(?P<implicit>الف|الاف|thousand))"
    r"(?!\s*(?:واط|وات|w\b|فولت|v\b|mah\b|gb\b|جيجا|tb\b|mp\b|hz\b|بوصه|inch\b|مل\b|ml\b|سم\b|cm\b|كجم\b|kg\b))",
    re.IGNORECASE,
)
_EXPLICIT_BUDGET_AMOUNT = re.compile(
    r"(?<!\w)(?P<num>\d[\d,]*(?:\.\d+)?)\s*(?P<unit>جنيه(?:ات)?|ج\.م|ج|egp|le|pounds?|الف|الاف|k|thousand)(?!\w)",
    re.IGNORECASE,
)
_TECH_UNIT_AFTER_NUMBER = re.compile(
    r"\s*(?:واط|وات|w\b|فولت|v\b|mah\b|gb\b|جيجا|tb\b|mp\b|hz\b|بوصه|inch\b|مل\b|ml\b|سم\b|cm\b|كجم\b|kg\b)",
    re.IGNORECASE,
)
_BUDGET_WORDS = re.compile(
    r"(?<![^\W_])(?:فوق|اعلى\s+من|اكتر\s+من|اكثر\s+من|above|over|more\s+than|at\s+least|"
    r"تحت|اقل\s+من|less\s+than|below|under|up\s+to|جنيه(?:ات)?|ج\.م|ج|egp|le|pounds?)(?![^\W_])",
    re.IGNORECASE,
)
_AUDIENCE_PATTERN = re.compile(r"(?<!\w)(?:بناتي|بنات|حريمي|حريم|نسائيه?|نساء|women(?:'s)?|ladies)(?!\w)", re.I)
_KIDS_CONTEXT = re.compile(r"(?:^|\s|ل|بال)(?:اطفال|طفل(?:ه|ة)?|طفله|بنوتة|بنوت?ه|سن|سنين|kids?|children|child)(?!\w)", re.I)
_SPEC_NUMBER_UNIT = re.compile(
    r"(?<!\w)\d+(?:[.,]\d+)?\s*(?:واط|وات|w\b|فولت|v\b|mah\b|gb\b|جيجا|tb\b|mp\b|hz\b|بوصه|inch\b|مل\b|ml\b|سم\b|cm\b|كجم\b|kg\b)",
    re.I,
)
_BUDGET_RELAX = re.compile(
    r"(?:مش\s*(?:لازم|ضروري)|م(?:ش|شّ)\s*لازم|بدون|من\s*غير).{0,35}(?:ميزاني|سعر|الف|الاف|جنيه|egp|le|budget|price)|"
    r"(?:مش\s*(?:لازم|ضروري)|بدون|من\s*غير)\s+(?:الميزاني|ميزاني|السعر|سعر|الالف|الف|budget|price)",
    re.I,
)


def _expand_audience_phrases(phrases: list[str], user_text: str, cap: int) -> list[str]:
    """Search women/girls catalogue spellings together unless the request explicitly means children."""
    out: list[str] = []
    kids = bool(_KIDS_CONTEXT.search(guards.normalize(user_text)))
    replacements = ("حريمي", "نسائي", "بناتي", "women", "ladies")
    originals = list(dict.fromkeys(phrases))
    out.extend(originals[:cap])
    for phrase in originals:
        if kids or not _AUDIENCE_PATTERN.search(guards.normalize(phrase)):
            continue
        base = guards.normalize(phrase)
        for replacement in replacements:
            variant = _AUDIENCE_PATTERN.sub(replacement, base, count=1)
            if variant not in out:
                out.append(variant)
            if len(out) >= cap:
                return out
    return out[:cap]


def _clean_query_budget(query: str) -> tuple[str, list[tuple[str, float]]]:
    """Remove budget language from a retrieval phrase and return any extracted bounds."""
    normalized = guards.normalize(query).replace("٬", ",").replace("،", ",")
    bounds: list[tuple[str, float]] = []
    spans: list[tuple[int, int]] = []

    def record(match, key: str, raw: str | None, unit: str | None, implicit: bool = False):
        amount = float((raw or "1000").replace(",", ""))
        if implicit or (unit and unit.lower() in {"الف", "الاف", "k", "thousand"}):
            amount *= 1000 if raw else 1
        bounds.append((key, amount))
        spans.append(match.span())

    for match in _BUDGET_CLAUSE.finditer(normalized):
        op = match.group("op")
        record(match, "min_price" if re.match(r"(?:فوق|اعلى|اكتر|اكثر|above|over|more|at\s+least)", op) else "max_price",
               match.group("num"), match.group("unit"), bool(match.group("implicit")))
    for match in _EXPLICIT_BUDGET_AMOUNT.finditer(normalized):
        if any(start <= match.start() < end for start, end in spans):
            continue
        if match.group("unit").lower() == "k" and re.search(
                r"(?<!\w)(?:4k|8k|inch|بوصه|شاشه|دقه|resolution|display|monitor)(?!\w)", normalized, re.I):
            continue
        if _TECH_UNIT_AFTER_NUMBER.match(normalized, match.end()):
            continue
        record(match, "max_price", match.group("num"), match.group("unit"))

    clean = normalized
    for start, end in sorted(spans, reverse=True):
        clean = clean[:start] + " " + clean[end:]
    clean = _BUDGET_WORDS.sub(" ", clean)
    clean = re.sub(r"(?<!\w)ب(?!\w)", " ", clean)
    clean = re.sub(r"\s+", " ", clean).strip(" ,.-")
    return clean, bounds

SCHEMAS = [
    {"type": "function", "function": {
        "name": "search_products",
        "description": "Search the real TIX catalogue (find, browse, check availability/prices, get recommendations). Returns real products "
                       "(id, name, brand, price, category path), which brands/price range match, and which categories the matches fall in, "
                       "so you can tell the product the customer means from look-alikes and re-search with `category`.",
        "parameters": {"type": "object", "properties": {
            "product_types": {"type": "array", "items": {"type": "string"}, "maxItems": 6,
                              "description": "Precise requested product KIND with common Arabic/English synonyms (e.g. charger: شاحن، محول طاقة، adapter، wall charger; cable: كابل، وصلة; hoodie: هودي، hoodie، سويت شيرت). Never compatible devices or parent departments. Keep unchanged on retries. Empty only for explicit broad browsing."},
            "continue_search": {"type": "boolean", "description": "True for a follow-up refining previous shopping intent; preserve type and unspecified filters."},
            "queries": {"type": "array", "items": {"type": "string"}, "maxItems": 4,
                        "description": "1-4 phrasings of the wanted product as the STORE might name it, Arabic and/or English. Omit to browse a category."},
            "category": {"type": "string", "description": "Restrict to a category/subcategory (words from a returned category path)."},
            "brand": {"type": "string", "description": "Only this brand (one spelling; retry another if nothing matches)."},
            "min_price": {"type": "number"}, "max_price": {"type": "number", "description": "EGP, e.g. 15 ألف -> 15000."},
            "sort": {"type": "string", "enum": ["relevance", "price_low", "price_high", "newest"]},
            "only_discounted": {"type": "boolean"},
            "limit": {"type": "integer", "minimum": 1, "maximum": 15}}, "required": ["product_types"]}}},
    {"type": "function", "function": {
        "name": "get_product_details",
        "description": "Real details of ONE product: description, features, stock, rating, return info, whether it has images/video.",
        "parameters": {"type": "object", "properties": {"product_id": {"type": "integer"}}, "required": ["product_id"]}}},
    {"type": "function", "function": {
        "name": "compare_products",
        "description": "Real details of 2-4 products side by side.",
        "parameters": {"type": "object", "properties": {
            "product_ids": {"type": "array", "items": {"type": "integer"}, "minItems": 2, "maxItems": 4}}, "required": ["product_ids"]}}},
    {"type": "function", "function": {
        "name": "list_categories",
        "description": "The store's real category tree with counts. For vague requests, or when a search found nothing.",
        "parameters": {"type": "object", "properties": {}}}},
]


def _err_kind(e: Exception) -> str:
    """Classify a store API failure: rate_limited (HTTP 429), timeout, or other."""
    if getattr(e, "status", None) == 429:
        return "rate_limited"
    return "timeout" if str(e).startswith("timeout") else "error"


def _reason_from_errs(errs: list[str]) -> str:
    """Why a search could not be completed reliably (store side): rate limit > timeout > incomplete data."""
    if "rate_limited" in errs:
        return "rate_limited"
    return "api_timeout" if "timeout" in errs else "api_incomplete"


def _ids(v) -> list[int]:
    out = []
    for x in v if isinstance(v, list) else [v]:
        n = guards.to_number(x)
        if n is not None and int(n) == n:
            out.append(int(n))
    return list(dict.fromkeys(out))


def _compact(p: Product) -> dict:
    d = {"id": p.id, "name": p.name[:90], "price": p.price}
    if p.brand:
        d["brand"] = p.brand
    if p.has_discount and p.price_before and p.price and p.price_before > p.price:
        d["was"] = p.price_before
    if p.path:
        d["path"] = p.path
    return d


class TixTools:
    def __init__(self, client: TixClient | None = None, catalog: Catalog | None = None):
        self.client = client or TixClient()
        self.catalog = catalog or Catalog(self.client)
        self._real_categories_cache: dict[tuple, list[str]] = {}
        self._real_category_snapshot_version = -1
        self._real_category_snapshot: dict[str, dict] = {}
        self._generic_snapshot_version = -1
        self._generic_leaf_cache = frozenset()
        self._derived_cache_lock = threading.RLock()

    def warmup(self, block: bool = False) -> None:
        if self.catalog.ensure(block=block):
            self._prepare_snapshot_features()

    def _prepare_snapshot_features(self) -> None:
        """Build immutable per-snapshot gates before a customer turn needs them."""
        with self._derived_cache_lock:
            version = self.catalog.version
            if self._generic_snapshot_version != version:
                self._generic_leaf_cache = relevance.generic_leaves(self.catalog.products)
                self._generic_snapshot_version = version
            if self._real_category_snapshot_version != version:
                by_leaf: dict[str, dict] = {}
                for product in self.catalog.products:
                    leaf = product.subsubcategory or product.subcategory or product.category
                    if not leaf:
                        continue
                    row = by_leaf.setdefault(leaf, {"count": 0, "strong": set(), "weak": set(), "tokens": set(), "parents": set()})
                    row["count"] += 1
                    strong, weak = self.catalog.words_of(product)
                    row["strong"].update(strong)
                    row["weak"].update(weak - row["strong"])
                    row["tokens"].update(relevance.words(f"{product.name} {product.brand} {product.path}"))
                    row["parents"].add(tuple(product.path.split(" > ")[:-1]))
                self._real_category_snapshot = by_leaf
                self._real_category_snapshot_version = version
                self._real_categories_cache.clear()

    @staticmethod
    def _timed_live(group: str, fn, *args, **kwargs):
        started = time.perf_counter()
        try:
            return fn(*args, **kwargs)
        finally:
            trace.live_group(group, round((time.perf_counter() - started) * 1000))

    # ------------------------------------------------------------------ dispatch
    def run(self, name: str, args: dict, session: Session) -> dict:
        if name == "search_products":
            # Even invalid/error/empty searches supersede earlier evidence.
            session.search_active, session.search_outcome = True, "error"
            session.search_partial = False
            session.search_verified = False
            session.search_more = False
            session.search_reply_names = set()
            session.more_unverified = False
            session.budget_was_cause = False
            session.search_reason = ""
            session.found, session.pending_cards, session.search_eligible = None, [], set()
        fn = {"search_products": self.search_products, "get_product_details": self.get_product_details,
              "compare_products": self.compare_products, "list_categories": self.list_categories}.get(name)
        if fn is None:
            return {"error": f"unknown tool {name}"}
        try:
            return fn(args if isinstance(args, dict) else {}, session)
        except TixAPIError as e:
            log.warning("tool %s: API error %s", name, e)
            if name == "search_products":
                session.search_reason = _reason_from_errs([_err_kind(e)])
            return {"error": "store_unavailable", "detail": "The TIX store could not be reached right now."}
        except Exception:  # noqa: BLE001 - a tool bug must not crash the conversation
            log.exception("tool %s failed", name)
            if name == "search_products":
                session.search_reason = "api_incomplete"
            return {"error": "tool_failed"}

    # ------------------------------------------------------------------ search
    def _api_search(self, queries: list[str], errs: list[str] | None = None) -> tuple[list[Product], bool]:
        """Live search endpoint, one call per phrasing in parallel. Returns (products, any_call_succeeded)."""
        def one(q):
            try:
                return [Product.from_raw(r) for r in extract_items(trace.api(self.client, "search", q))]
            except TixAPIError as e:
                if errs is not None:
                    errs.append(_err_kind(e))
                return None
        with ThreadPoolExecutor(max_workers=len(queries)) as ex:
            results = list(ex.map(trace.bind(one), queries))
        ok = all(r is not None for r in results)
        return [p for r in results if r for p in r if p.name], ok

    def _api_discounted(self, errs: list[str] | None = None) -> tuple[list[Product], bool]:
        out: list[Product] = []
        complete = False
        try:
            first = trace.api(self.client, "discounted", 1)
            complete = extract_last_page(first) <= config.MAX_PAGES
            out += [Product.from_raw(r) for r in extract_items(first)]
            for page in range(2, min(extract_last_page(first), config.MAX_PAGES) + 1):
                out += [Product.from_raw(r) for r in extract_items(trace.api(self.client, "discounted", page))]
        except TixAPIError as e:
            complete = False
            if errs is not None:
                errs.append(_err_kind(e))
        return [p for p in out if p.name], complete

    def search_products(self, a: dict, s: Session) -> dict:
        a = dict(a)
        inferred = relevance.infer_types(s.user_text, self.catalog.products)
        relax_budget = bool(_BUDGET_RELAX.search(guards.normalize(s.user_text)))
        if (a.get("continue_search") or relevance.followup(s.user_text)):
            current_types = a.get("product_types") if isinstance(a.get("product_types"), list) else []
            new_types = [*inferred, *(x for x in current_types if isinstance(x, str) and x.strip())]
            old_types = s.last_search.get("product_types", [])
            changed_type = bool(new_types and old_types and any(
                not any(relevance.head_matches(x, old) for old in old_types) for x in new_types))
            prior = {k: v for k, v in s.last_search.items()
                     if not ((changed_type and k == "category") or (relax_budget and k in {"min_price", "max_price"}))}
            a = {**prior, **a}
        if relax_budget:
            a.pop("min_price", None)
            a.pop("max_price", None)
        raw_queries = [q.strip() for q in (a.get("queries") or []) if isinstance(q, str) and q.strip()][:4]
        if not raw_queries and isinstance(a.get("query"), str) and a["query"].strip():  # tolerate a singular `query`
            raw_queries = [a["query"].strip()]
        raw_queries = _expand_audience_phrases(raw_queries, s.user_text, 4)
        queries, query_bounds = [], []
        for q in raw_queries:
            cleaned, bounds = _clean_query_budget(q)
            # A budget-only phrase may clean to nothing. Keep its original wording
            # for retrieval so model/spec numbers never disappear from the search.
            queries.append(cleaned or guards.normalize(q))
            query_bounds.extend(bounds)
        _, user_bounds = _clean_query_budget(s.user_text)
        query_bounds.extend(user_bounds)
        category, brand = str(a.get("category") or "").strip(), str(a.get("brand") or "").strip()
        lo, hi = guards.to_number(a.get("min_price")), guards.to_number(a.get("max_price"))
        lower = [v for key, v in user_bounds if key == "min_price"]
        upper = [v for key, v in user_bounds if key == "max_price"]
        if relax_budget:
            lo = hi = None
        elif lower or upper:
            # Explicit wording from the customer wins if the model inverted the
            # comparison when filling min_price/max_price.
            lo = max(lower) if lower else None
            hi = min(upper) if upper else None
        else:
            if lo is None:
                lower = [v for key, v in query_bounds if key == "min_price"]
                lo = max(lower) if lower else None
            if hi is None:
                upper = [v for key, v in query_bounds if key == "max_price"]
                hi = min(upper) if upper else None
        sort = a.get("sort") if a.get("sort") in ("price_low", "price_high", "newest") else None
        disc = bool(a.get("only_discounted"))
        limit = int(min(max(guards.to_number(a.get("limit")) or config.SEARCH_LIMIT, 1), 15))
        if not (queries or category or brand or disc or sort or a.get("product_types")):
            s.search_reason = "invalid_arguments"
            return {"error": "need_more_info", "hint": "Ask the customer what they are looking for."}

        catalog_started = time.perf_counter()
        cat_ok = self.catalog.ensure(block=True)
        trace.stage_elapsed("catalog_ensure", round((time.perf_counter() - catalog_started) * 1000))
        resolved_paths: dict[str, set[str]] = {}

        def paths_for(text: str) -> set[str]:
            if text not in resolved_paths:
                resolved_paths[text] = self.catalog.path_matches(text) if cat_ok else set()
            return resolved_paths[text]

        inferred = relevance.infer_types(s.user_text, self.catalog.products)
        inferred_category = inferred[0] if inferred else ""
        supplied_types = a.get("product_types", [])
        supplied_types = [x.strip() for x in supplied_types if isinstance(x, str) and x.strip()][:6] if isinstance(supplied_types, list) else []
        supplied_types = _expand_audience_phrases(supplied_types, s.user_text, 6)
        if not s.search_intent:
            inferred_department = bool(cat_ok and inferred and any(
                any(relevance.head_matches(inferred[0], part) for part in path.split(" > ")[:-1])
                for path in paths_for(inferred[0])))
            s.search_intent = (supplied_types if inferred_department and supplied_types else
                               relevance.choose_types(s.user_text, inferred, supplied_types))
            # Legacy callers may invent a child name. Keep its noun/query intent
            # through recovery instead of silently broadening to a department.
            if not s.search_intent and category and not paths_for(category) and any(
                    len(word) >= 3 or not word.isascii() for query in queries for word in relevance.words(query)):
                s.search_intent = queries
        types = s.search_intent
        self._prepare_snapshot_features()
        with self._derived_cache_lock:
            generic = self._generic_leaf_cache  # data-driven "unrelated shelf" labels for the type gate
        if not category and inferred_category:
            category = inferred_category
        # Product type synonyms also expand retrieval, so a real wall adapter filed
        # under "محول طاقة" is not lost before the type verifier sees it.
        if any(relevance.canon(t) == "شاحن" for t in types):
            for alias in ("محول طاقة", "power adapter", "wall charger"):
                if len(queries) >= 4:
                    break
                if alias not in queries:
                    queries.append(alias)
        # A supplied department/type that names a real ancestor is a useful browse
        # constraint, but cannot be used as a product leaf identity check.
        if not category:
            for candidate_type in supplied_types:
                matched = paths_for(candidate_type)
                ancestor = next((candidate_type for path in matched
                                 if any(relevance.head_matches(candidate_type, part) for part in path.split(" > ")[:-1])), "")
                has_leaf_match = any(relevance.head_matches(candidate_type, path.split(" > ")[-1])
                                     for path in matched)
                if not ancestor and not has_leaf_match and cat_ok:
                    # A broad seasonal label such as "ملابس شتوية" may not be
                    # present verbatim. If one of its concrete department words
                    # names a real ancestor, browse that department and let the
                    # verifier resolve the season/type.
                    for word in relevance.words(candidate_type):
                        partial_paths = paths_for(word)
                        if partial_paths and any(any(relevance.head_matches(word, part)
                                                     for part in path.split(" > ")[:-1])
                                                 for path in partial_paths):
                            ancestor = word
                            break
                if ancestor:
                    # A department names a real ancestor; browse it and let the
                    # semantic verifier decide which broad products fit. Keep any
                    # separate concrete product type the model supplied.
                    category = ancestor
                    types = [t for t in types if not (
                        relevance.contains(ancestor, t) or
                        (not paths_for(t) and not any(
                            relevance.type_matches(p, [t], generic) for p in self.catalog.products)))]
                    break
        trace.params(queries=queries, category=category, brand=brand, min_price=lo, max_price=hi, sort=sort,
                     only_discounted=disc or None, limit=limit, product_types=types, inferred_category=inferred_category)
        signature = (tuple(queries), category, brand, lo, hi, sort, bool(disc), tuple(types))
        same_search = signature == s.search_signature
        if not same_search:
            s.shown_ids.clear()
        page_request = bool(a.get("continue_search") or relevance.followup(s.user_text)) and same_search
        # Snapshot vs live: a COMPLETE snapshot makes an empty result trustworthy only if every live call also succeeded.
        # Without a complete snapshot the request is answered from the live API paths instead (/api/search, live category
        # listing, discounted/filter): the result is then reliable iff at least one live path ran and all of them were complete.
        snap_ok = cat_ok and self.catalog.reliable
        trace.snapshot(self.catalog, cat_ok)
        live_checks: list[bool] = []  # completeness of each live path this request used
        errs: list[str] = []  # store API failures seen by this search (feeds search_reason only)
        scored: dict = {}  # key -> (score, Product)
        weak: dict = {}    # key -> (score, Product): partial matches, only used when nothing better exists
        api_ok = False
        if queries:
            if cat_ok:
                for p in self.catalog.products:
                    sc = self.catalog.score(queries, p)
                    if sc >= MIN_SCORE:
                        scored[Catalog._key(p)] = (sc, p)
                    elif sc > 0:
                        weak[Catalog._key(p)] = (sc, p)
            snap_keys = set(scored)  # diagnostics: what the snapshot alone matched
            live, api_ok = self._timed_live("search", self._api_search, queries, errs)
            live_checks.append(api_ok)
            for p in live:
                k = Catalog._key(p)
                if k not in scored:
                    # Live identity/price wins; do not overwrite it with stale memory.
                    sc = self.catalog.score(queries, p)
                    if sc >= MIN_SCORE:
                        scored[k] = (sc, p)
                else:
                    sc = self.catalog.score(queries, p)
                    scored.pop(k)
                    if sc >= MIN_SCORE:
                        scored[k] = (sc, p)
            trace.retrieval(snap_keys, live, scored, Catalog._key)
        else:  # browsing: a category, a brand, discounts, or "what's new"
            pool: list[Product] = []
            if disc:
                pool, api_ok = self._timed_live("discounted", self._api_discounted, errs)
                live_checks.append(api_ok)
            if cat_ok:
                pool += self.catalog.products
            if not snap_ok and not (disc and api_ok) and not (category and cat_ok):
                live_pool, api_ok = self._timed_live("price_filter_browse", self._browse_without_snapshot, lo, hi, errs)
                live_checks.append(api_ok)
                pool += live_pool
            for p in pool:
                scored.setdefault(Catalog._key(p), (1.0, p))
        if not scored and not (cat_ok or api_ok):
            s.search_reason = _reason_from_errs(errs)
            return {"error": "store_unavailable", "detail": "The TIX store could not be reached right now."}

        # Enrich one category-less candidate before resolving category paths so a
        # detail response can turn an unknown path into a known in-category row.
        if not s.empty_path_detail_fetched:
            unknown = next((p for _, p in scored.values() if not p.path and p.id is not None), None)
            if unknown is not None:
                s.empty_path_detail_fetched = True
                detail_started = time.perf_counter()
                try:
                    detail = self._details(unknown.id, s)
                    cached = s.seen.get(unknown.id)
                    if detail and cached and cached.path:
                        self.catalog.cache_product(cached)
                        key = Catalog._key(cached)
                        scored[key] = (scored.get(key, (0.0, unknown))[0], cached)
                except Exception:  # taxonomy enrichment is optional; keep the row's path unknown on any failure
                    log.info("best-effort taxonomy detail failed for product %s", unknown.id)
                finally:
                    trace.stage_elapsed("detail_lookup", round((time.perf_counter() - detail_started) * 1000))

        paths: set[str] = set()
        live_ids: set = set()
        if category and cat_ok:
            paths = paths_for(category)
            if not paths and not snap_ok:
                # A partial snapshot cannot prove a category does not exist, and the live category path starts from it.
                s.search_reason = _reason_from_errs(errs)
                return {"error": "store_unavailable", "detail": "The TIX store could not be reached right now."}
            if not paths:
                trace.note(category_dropped=category, reason="unknown_category")
                category = ""
                paths = set()
            # The cached snapshot can be stale or partial, so a category is also read LIVE from the API: products the
            # snapshot lacks (new, or on a page that failed to download) are added if they fit the request's words.
            if paths:
                category_started = time.perf_counter()
                live_category, listing_ok = self._timed_live("category_listing", self._live_category_products, paths, errs)
                trace.stage_elapsed("category_lookup", round((time.perf_counter() - category_started) * 1000))
                live_checks.append(listing_ok)
                for p in live_category:
                    k = Catalog._key(p)
                    sc = self.catalog.score(queries, p) if queries else 1.0
                    scored.pop(k, None)
                    if sc >= MIN_SCORE:
                        scored[k] = (sc, p)
                        live_ids.add(k)
                trace.live_category(live_ids, self.catalog, Catalog._key)
        stages = {"matched": len(scored)}
        trace.stage(retrieved=len(scored))
        items = list(scored.values())
        items = [(sc, p) for sc, p in items if p in guards.hide_test_products([p], s.user_text)]
        pool_n = len(items)
        stages["after_test_filter"] = pool_n
        trace.stage(after_test_filter=pool_n)
        outside: dict[str, int] = {}
        if paths:
            outside_started = time.perf_counter()
            kept = []
            for sc, p in items:
                # Missing child taxonomy is uncertainty, never proof of membership.
                ok = not p.path or p.path in paths
                if ok:
                    kept.append((sc, p))
                else:
                    outside[p.path] = outside.get(p.path, 0) + 1
            items = kept
            trace.stage(outside_category=sum(outside.values()))
            trace.stage_elapsed("outside_category_scan", round((time.perf_counter() - outside_started) * 1000))
        # Every retrieval source must pass this same identity gate.
        override_keys = set()
        if types:
            overrides = sorted(((sc, p) for sc, p in items
                                if not relevance.type_matches(p, types, generic)
                                and relevance.type_matches(p, types, generic, allow_name_override=True)),
                               key=lambda t: -t[0])
            override_keys = {Catalog._key(p) for _, p in overrides[:5]}
        def relevant(p):
            type_ok = (not types or relevance.type_matches(p, types, generic)
                       or (Catalog._key(p) in override_keys and
                           relevance.type_matches(p, types, generic, allow_name_override=True)))
            return type_ok and (not paths or not p.path or p.path in paths)

        before_gate = items
        gate_rejected = [(sc, p) for sc, p in before_gate if not relevant(p)]
        items = [(sc, p) for sc, p in items if relevant(p)]
        trace.gate_diff(before_gate, items, types, generic, paths, Catalog._key)
        # A stale/incomplete snapshot or a weak live search can miss an in-budget item.
        # Only when the strict result is empty, retry through the store's price filter
        # and apply the same category/brand checks below; this avoids showing accessories.
        eligible_now = [(sc, p) for sc, p in items
                        if (not brand or guards.brand_matches(p, brand)) and guards.within_budget(p, lo, hi)]
        if not eligible_now and category and (lo is not None or hi is not None):
            fallback_started = time.perf_counter()
            scope_products = [p for p in self.catalog.products if not paths or p.path in paths]
            category_ids = {p.category_id for p in scope_products if p.category_id is not None}
            subcategory_ids = {p.subcategory_id for p in scope_products if p.subcategory_id is not None}
            category_id = next(iter(category_ids)) if len(category_ids) == 1 else None
            subcategory_id = next(iter(subcategory_ids)) if len(subcategory_ids) == 1 else None
            fallback, fallback_ok = self._timed_live(
                "price_filter_fallback", self._browse_without_snapshot, lo, hi, errs, category_id, subcategory_id)
            trace.stage_elapsed("price_fallback", round((time.perf_counter() - fallback_started) * 1000))
            if not snap_ok:
                live_checks.append(fallback_ok)
            # This fallback is best-effort when a complete snapshot already
            # establishes the search result; returned products still pass every gate.
            for p in fallback:
                scored.pop(Catalog._key(p), None)
                if not relevant(p):
                    trace.gate_reject(p, types, generic, paths, Catalog._key)
                    continue
                sc = self.catalog.score(queries, p) if queries else 1.0
                if queries and sc < MIN_SCORE:
                    continue
                scored[Catalog._key(p)] = (sc, p)
            items = [(sc, p) for sc, p in scored.values()
                     if p in guards.hide_test_products([p], s.user_text)
                     and relevant(p)
                     and (not brand or guards.brand_matches(p, brand))]
            if items:
                log.info("search fallback recovered %d products from price filter", len(items))
        # Historical products are context, not current availability evidence.
        stages["after_category"] = len(items)
        post_gate_count = len(items)
        trace.stage(after_type_gate=len(items), price_fallback_ran=bool(not eligible_now and category and (lo is not None or hi is not None)))
        if disc:
            items = [(sc, p) for sc, p in items if p.has_discount]
        by_brand = items
        if brand:
            items = [(sc, p) for sc, p in items if guards.brand_matches(p, brand)]
        by_budget = items
        items = [(sc, p) for sc, p in items if guards.within_budget(p, lo, hi)]
        stages["after_brand"], stages["after_budget"] = len(by_budget), len(items)
        trace.stage(after_brand=len(by_budget), after_budget=len(items), after_filters=len(items))
        log.info("search %s -> %s%s", {k: v for k, v in {"q": queries, "cat": category, "brand": brand, "min": lo, "max": hi,
                                                         "disc": disc or None, "sort": sort}.items() if v},
                 stages, f" live-added={len(live_ids)}" if live_ids else "")

        # dedupe, order
        uniq: dict = {}
        for sc, p in sorted(items, key=lambda t: -t[0]):
            uniq.setdefault(Catalog._key(p), (sc, p))
        items = list(uniq.values())
        found_before_page = len(items)
        if page_request and s.shown_ids:
            items = [(sc, p) for sc, p in items if p.id not in s.shown_ids]
        products = [p for _, p in items]
        for v in (lo, hi):
            if v is not None:
                s.allowed_prices.add(float(v))

        reliable = all(live_checks) and (snap_ok or bool(live_checks))
        absence_guard_hit = False
        if not products and reliable and snap_ok and not post_gate_count and queries:
            absence_started = time.perf_counter()
            matches = []
            for p in guards.hide_test_products(self.catalog.products, s.user_text):
                if not guards.within_budget(p, lo, hi):
                    continue
                normalized_name = guards.normalize(p.name)
                exact = any((q := guards.normalize(query)) and len(q) >= 4
                            and (q in normalized_name or normalized_name in q)
                            for query in queries)
                score = self.catalog.score(queries, p)
                if exact or score >= 0.8:
                    matches.append((1.0 if exact else score, p))
            matches.sort(key=lambda pair: (-pair[0], pair[1].price is None, pair[1].price or 0, pair[1].id or 0))
            items = matches[:5]
            products = [p for _, p in items]
            absence_guard_hit = bool(products)
            if absence_guard_hit:
                post_gate_count = len(products)
                trace.stage(absence_guard_candidates=len(products), absence_guard_ids=[p.id for p in products])
            trace.stage_elapsed("absence_guard_scan", round((time.perf_counter() - absence_started) * 1000))
        trace.note(reliable=reliable, live_checks=list(live_checks), api_error_kinds=list(errs), snapshot_reliable=snap_ok,
                   absence_guard_hit=absence_guard_hit)
        s.search_outcome = "matches" if products else ("empty" if reliable else "uncertain")
        s.search_partial = not reliable
        if products:
            s.search_reason = "" if reliable else _reason_from_errs(errs)  # partial cause, kept for the verifier step
        elif reliable:
            budget_cause = bool(post_gate_count and by_budget and not items)
            s.budget_was_cause = budget_cause
            s.search_reason = ("all_results_shown" if page_request and found_before_page and not products else
                               "budget_filtered" if budget_cause else
                               "no_results" if not post_gate_count else "filtered_out")
        else:
            s.search_reason = _reason_from_errs(errs)
        if not reliable:
            s.degraded = True
        category_valid = not category or bool(paths)
        if category_valid and (s.search_outcome == "matches" or (s.search_outcome == "empty" and reliable)):
            s.last_search = {k: v for k, v in {"queries": queries, "category": category, "brand": brand,
                             "min_price": lo, "max_price": hi, "sort": sort, "only_discounted": disc or None,
                             "product_types": types}.items() if v is not None and v != "" and v != []}
            s.search_signature = signature
        out: dict = {"total": len(products), "search_status": s.search_outcome, "partial": not reliable,
                     "budget_was_cause": bool(s.budget_was_cause),
                     "absence_guard_hit": bool(absence_guard_hit)}
        if not reliable:
            out["coverage_note"] = "Some sources failed or are incomplete. Do not claim store-wide absence or completeness."
        logging.getLogger("tix.search_audit").info("search outcome=%s reason=%s partial=%s candidates=%d accepted=%d type_constrained=%s",
                                                 s.search_outcome, s.search_reason or "-", not reliable, pool_n, len(products), bool(types))
        if outside:  # matches that the category filter excluded: the model must not claim "that's all we have" blindly
            out["outside_category"] = [{"path": k, "count": v} for k, v in sorted(outside.items(), key=lambda kv: -kv[1])[:4]]
        if cat_ok:
            alternatives_started = time.perf_counter()
            out["real_categories"] = self._real_categories(queries, types, category)
            trace.stage_elapsed("alternatives_real_categories", round((time.perf_counter() - alternatives_started) * 1000))
        if not products:
            out["products"] = []
            if gate_rejected:
                alternatives: dict[str, int] = {}
                for _, p in gate_rejected:
                    if p.path:
                        alternatives[p.path] = alternatives.get(p.path, 0) + 1
                if alternatives:
                    out["categories"] = [{"path": path, "count": n}
                                         for path, n in sorted(alternatives.items(), key=lambda item: -item[1])[:6]]
            # Never answer "nothing" from strict word matching alone: offer the weaker partial matches that pass every filter
            # (category, brand, budget, discounts) so the model can judge them by category path.
            near = [(sc, p) for sc, p in weak.values()
                    if p in guards.hide_test_products([p], s.user_text)
                    and relevant(p) and (not disc or p.has_discount)
                    and (not brand or guards.brand_matches(p, brand)) and guards.within_budget(p, lo, hi)]
            if near:
                near = [p for _, p in sorted(near, key=lambda t: -t[0])[:5]]
                out["near_matches"] = [_compact(p) for p in near]
            if category and cat_ok:  # tell the model what DOES exist there, so it can answer "no X, but we have Y" truthfully
                pool_cat = [p for p in guards.hide_test_products(self.catalog.products, s.user_text) if p.path in paths]
                cb: dict[str, int] = {}
                for p in pool_cat:
                    if p.brand:
                        cb[p.brand] = cb.get(p.brand, 0) + 1
                cp = [p.price for p in pool_cat if p.price is not None]
                if pool_cat:
                    out["in_category"] = {"products": len(pool_cat), "brands": dict(sorted(cb.items(), key=lambda kv: -kv[1])[:8]),
                                          **({"price_range": [min(cp), max(cp)]} if cp else {})}
            if by_budget and not items:  # matches exist but none inside the budget
                prices = sorted(p.price for _, p in by_budget if p.price is not None)
                out["note"] = (f"{len(by_budget)} matching products exist but none within the price range; "
                               f"cheapest {prices[0]:g}, most expensive {prices[-1]:g}.") if prices else "none within the price range"
                s.allowed_prices.update(prices[:1] + prices[-1:])
            elif brand and by_brand and not by_budget:  # the brand filter removed everything
                brands = sorted({p.brand for _, p in by_brand if p.brand})[:12]
                out["note"] = f"No matching product of brand '{brand}'. Brands that do match: {', '.join(brands) or 'none'}."
            elif not pool_n:
                out["note"] = "No verified matches in the checked results. Try other phrasings, or list_categories."
            else:
                out["note"] = "Nothing matches these filters together."
            if near:
                out["note"] += " near_matches lists weaker partial matches that fit every filter: judge them by name and category path."
            return out

        ordered = guards.sort_products(products, sort) if sort else self._diversify(items)
        shown = ordered[:limit]
        s.remember(shown)
        # what this turn found, so an LLM failure later in the turn cannot throw valid results away (see SalesAgent)
        s.search_eligible = {p.id for p in shown if p.id is not None}
        s.found = (ordered[:20], bool(types) or (not queries and bool(category or brand or disc or sort))
                   or len({p.path for p in products}) == 1)
        out["products"] = [_compact(p) for p in shown]
        brands: dict[str, int] = {}
        for p in products:
            if p.brand:
                brands[p.brand] = brands.get(p.brand, 0) + 1
        if brands:
            out["brands"] = dict(sorted(brands.items(), key=lambda kv: -kv[1])[:8])
        prices = [p.price for p in products if p.price is not None]
        if prices:
            out["price_range"] = [min(prices), max(prices)]
            s.allowed_prices.update({min(prices), max(prices)})
        by_path: dict[str, int] = {}
        for p in products:
            by_path[p.path or "—"] = by_path.get(p.path or "—", 0) + 1
        if len(by_path) > 1:
            out["categories"] = [{"path": k, "count": v} for k, v in sorted(by_path.items(), key=lambda kv: -kv[1])[:6]]
        if len(products) > len(shown):
            out["note"] = f"{len(products) - len(shown)} more matches not listed; narrow with category/brand/price."
        return out

    @staticmethod
    def _diversify(items: list[tuple[float, Product]]) -> list[Product]:
        """Round-robin over category paths (each ordered by score) so look-alike names in another category cannot
        crowd the right category out of the short list the model sees."""
        groups: dict[str, list[Product]] = {}
        order: list[str] = []
        for _, p in items:
            k = p.path or "—"
            if k not in groups:
                groups[k] = []
                order.append(k)
            groups[k].append(p)
        out: list[Product] = []
        while any(groups.values()):
            for k in order:
                if groups[k]:
                    out.append(groups[k].pop(0))
        return out

    def _real_categories(self, queries: list[str], types: list[str], category: str = "") -> list[str]:
        """Actual leaf labels with at least three products, ranked by relevance and category proximity."""
        key = (self.catalog.version, tuple(queries), tuple(types), category)
        with self._derived_cache_lock:
            cached = self._real_categories_cache.get(key)
        if cached is not None:
            return list(cached)
        self._prepare_snapshot_features()
        relevance_terms = list(queries) + list(types)
        requested_paths = self.catalog.path_matches(category) if category else set()
        requested_parents = {tuple(path.split(" > ")[:-1]) for path in requested_paths}
        query_tokens = set(relevance.words(" ".join(relevance_terms)))
        scores = {}
        for name, row in self._real_category_snapshot.items():
            # Alternatives are advisory labels. Exact normalized token overlap
            # keeps this ranking cheap; product retrieval still uses the full scorer.
            relevance_score = len(query_tokens & row["tokens"]) / max(len(query_tokens), 1)
            proximity = 0.2 if row["parents"] & requested_parents else 0.0
            scores[name] = relevance_score + proximity
        result = [name for name, row in sorted(self._real_category_snapshot.items(),
                  key=lambda kv: (-scores.get(kv[0], 0.0), -kv[1]["count"], kv[0])) if row["count"] >= 3][:8]
        with self._derived_cache_lock:
            if len(self._real_categories_cache) >= 128:
                self._real_categories_cache.clear()
            self._real_categories_cache[key] = result
        return list(result)

    def _live_category_products(self, paths: set[str], errs: list[str] | None = None) -> tuple[list[Product], bool]:
        """Live listing (GET /api/subcategory/{id}/products) of the subcategories behind `paths`. Missing names are filled from
        the snapshot so the products have a category path. Never raises: on API trouble the snapshot alone is used."""
        subs: dict[int, tuple[str, str]] = {}
        for p in self.catalog.products:
            if p.path in paths and p.subcategory_id is not None:
                subs.setdefault(p.subcategory_id, (p.category, p.subcategory))

        def fetch(sid: int):
            rows = []
            complete = True
            try:
                if isinstance(self.client, TixClient):
                    first = trace.api(self.client, "subcategory_products", sid, timeout=1.5)
                else:  # local fakes and custom clients may not expose a timeout parameter
                    first = trace.api(self.client, "subcategory_products", sid)
                complete = extract_last_page(first) <= 1
                rows += extract_items(first)
            except TixAPIError as e:
                complete = False
                if errs is not None:
                    errs.append(_err_kind(e))
                log.info("live listing of subcategory %s unavailable", sid)
            cat, sub = subs[sid]
            out = []
            for raw in rows:
                p = Product.from_raw(raw)
                if p.name:
                    out.append(dataclasses.replace(p, category=p.category or cat, subcategory=p.subcategory or sub))
            return out, complete

        sids = list(subs)[:2]
        if not sids:
            return [], True
        with ThreadPoolExecutor(max_workers=len(sids)) as ex:
            batches = list(ex.map(trace.bind(fetch), sids))
        return [p for batch, _ in batches for p in batch], len(subs) <= 2 and all(ok for _, ok in batches)

    def _browse_without_snapshot(self, lo, hi, errs: list[str] | None = None,
                                 category_id: int | None = None,
                                 subcategory_id: int | None = None) -> tuple[list[Product], bool]:
        out: list[Product] = []
        try:
            params = {"price_min": lo, "price_max": hi, "category": category_id,
                      "subcategory": subcategory_id}
            params = {k: v for k, v in params.items() if v is not None}
            first = trace.api(self.client, "filter", 1, **params)
            out += [Product.from_raw(r) for r in extract_items(first)]
            for page in range(2, min(extract_last_page(first), config.MAX_PAGES) + 1):
                out += [Product.from_raw(r) for r in extract_items(trace.api(self.client, "filter", page, **params))]
            return [p for p in out if p.name], extract_last_page(first) <= config.MAX_PAGES
        except TixAPIError as e:
            if errs is not None:
                errs.append(_err_kind(e))
            return [p for p in out if p.name], False

    # ------------------------------------------------------------------ details / compare
    def _details(self, pid: int, s: Session) -> dict | None:
        try:
            payload = trace.api(self.client, "product", pid)
        except TixAPIError as e:
            if e.status == 404:
                return None
            raise
        raw = payload.get("data") if isinstance(payload, dict) and isinstance(payload.get("data"), dict) else payload
        if not isinstance(raw, dict) or not raw.get("name"):
            return None
        p = Product.from_raw({**raw, "id": raw.get("id", pid)})
        s.remember([p])
        images, videos = media_urls(raw.get("images")) or list(p.images), video_urls(raw)
        s.media[pid] = {"images": images, "videos": videos}
        d = _compact(p)
        d["description"] = (clean_html(raw.get("short_description")) + " " + clean_html(raw.get("long_description") or raw.get("description")))[:500].strip()
        feats = [label(f) for f in (raw.get("features") or []) if label(f)][:8]
        if feats:
            d["features"] = feats
        if raw.get("quantity") is not None:
            q = parse_price(raw.get("quantity"))
            d["in_stock"] = bool(q and q > 0)
            d["quantity"] = int(q) if q is not None else None
        if label(raw.get("vendor")):
            d["vendor"] = label(raw["vendor"])
        for k in ("is_returnable", "max_order_quantity"):
            if raw.get(k) is not None:
                d[k] = raw[k]
        ratings = [parse_price(r.get("rating")) for r in raw.get("reviews") or [] if isinstance(r, dict)]
        ratings = [r for r in ratings if r is not None]
        if ratings:
            d["rating"] = round(sum(ratings) / len(ratings), 1)
            d["reviews_count"] = len(ratings)
        d["images"], d["has_video"] = len(images), bool(videos)
        return d

    def get_product_details(self, a: dict, s: Session) -> dict:
        ids = _ids(a.get("product_id"))
        if not ids:
            return {"error": "product_id_required"}
        d = self._details(ids[0], s)
        return d if d else {"error": "product_not_found"}

    def compare_products(self, a: dict, s: Session) -> dict:
        ids = _ids(a.get("product_ids"))[:4]
        if len(ids) < 2:
            return {"error": "need_two_or_more_product_ids"}
        with ThreadPoolExecutor(max_workers=len(ids)) as ex:
            futs = [ex.submit(self._details, i, s) for i in ids]
            rows, missing = [], []
            for i, f in zip(ids, futs):
                try:
                    d = f.result()
                except TixAPIError:
                    d = None
                (rows.append({**d, "description": d["description"][:200]}) if d else missing.append(i))
        out: dict = {"products": rows}
        if missing:
            out["unavailable_ids"] = missing
        return out

    # ------------------------------------------------------------------ categories
    def list_categories(self, a: dict, s: Session) -> dict:
        if self.catalog.ensure(block=True):
            return {"categories": self.catalog.tree()}
        payload = self.client.categories()
        names = [label(c.get("name")) if isinstance(c, dict) else str(c) for c in extract_items(payload)]
        return {"categories": [{"category": n} for n in names if n]}
