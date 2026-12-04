"""A cached copy of the real TIX catalogue (all pages of GET /api/products) plus cheap lexical matching and the
category tree. It is NOT a second product database: every field comes from the API, it is refreshed in the
background, and the live search endpoint is still queried on every search."""
from __future__ import annotations

from dataclasses import replace
from functools import lru_cache
import logging
import threading
from difflib import SequenceMatcher
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

import config
from agent.guards import normalize, tokens
from tix.schemas import Product, extract_items, extract_last_page, parse_price

log = logging.getLogger("tix.catalog")

_STOP = {"the", "and", "for", "with", "من", "في", "مع", "علي", "او", "عايز", "عندكم", "ال"}


_PREFIXES = ("وال", "بال", "كال", "فال", "لل", "ال")
_SUFFIXES = ("ات", "ان", "ين", "ون", "ية", "ها", "ه", "ي")
_ARABIC_TYPE_FORMS = {
    "هوديز": "هودي", "شواحن": "شاحن", "حقائب": "حقيبة", "أحذية": "حذاء", "احذية": "حذاء",
    "هودي": "هودي", "شاحن": "شاحن", "حقيبة": "حقيبة", "حذاء": "حذاء",
    "شتوية": "شتوي", "صيفية": "صيفي",
}


@lru_cache(maxsize=65536)
def stem(w: str) -> str:
    """Tiny, symmetric Arabic stemmer (article, plural/feminine endings): الموبايلات / موبايلات / موبايل -> موبايل. It is applied to BOTH
    the query word and the product's words, so morphology differences stop mattering without any dictionary. Words stay >= 3 letters."""
    if not w or not ("\u0600" <= w[0] <= "\u06ff"):
        return w[:-1] if w.isascii() and w.endswith("s") and len(w) > 4 else w
    if w in _ARABIC_TYPE_FORMS:
        return _ARABIC_TYPE_FORMS[w]
    for p in _PREFIXES:
        if w.startswith(p) and len(w) - len(p) >= 3:
            w = w[len(p):]
            break
    for suf in _SUFFIXES:
        if w.endswith(suf) and len(w) - len(suf) >= 3:
            w = w[: -len(suf)]
            break
    return _ARABIC_TYPE_FORMS.get(w, w)


def _variants(w: str) -> set[str]:
    """Forms of ONE query word to look for: itself, without the article, and its stem."""
    out = {w, stem(w)}
    if w.startswith("ال") and len(w) - 2 >= 4:  # "الحليب"->"حليب", but never "البان"->"بان" as a prefix match ("ألبان" is a root)
        out.add(w[2:])
    return {v for v in out if v}


def _expand(ws: set[str]) -> set[str]:
    """The words of a product/category plus their article-less forms and stems, so equality of stems is a plain set lookup."""
    out = set(ws)
    for w in ws:
        out.add(stem(w))
        if w.startswith("ال") and len(w) - 2 >= 4:
            out.add(w[2:])
    return out


@lru_cache(maxsize=65536)
def _close(a: str, b: str) -> bool:
    """Spelling variants / typos with no dictionary: تيشيرت~تيشرت, اسود~أسود, بنطلون~بنطلون. Long words only, high similarity."""
    if len(a) < 5 or len(b) < 5 or abs(len(a) - len(b)) > 2:
        return False
    m = SequenceMatcher(None, a, b)
    return m.real_quick_ratio() >= 0.86 and m.quick_ratio() >= 0.86 and m.ratio() >= 0.86


def _hit(words: set[str], variants: set[str]) -> bool:
    return _hit_cached(frozenset(words), frozenset(variants))


@lru_cache(maxsize=131072)
def _hit_cached(words: frozenset[str], variants: frozenset[str]) -> bool:
    if words & variants:
        return True
    by_length: dict[int, list[str]] = {}
    prefixes = set()
    for token in words:
        by_length.setdefault(len(token), []).append(token)
        if len(token) >= 4:
            prefixes.update(token[:size] for size in range(4, len(token) + 1))
    for variant in variants:
        if len(variant) >= 4:
            if variant in prefixes or any(variant[:size] in words for size in range(4, len(variant))):
                return True
        if len(variant) < 5:
            continue
        for size in range(max(5, len(variant) - 2), len(variant) + 3):
            if any(_close(variant, candidate) for candidate in by_length.get(size, ())):
                return True
    return False


class Catalog:
    def __init__(self, client, ttl: int | None = None, max_pages: int | None = None):
        self.client = client
        self.ttl = config.CATALOG_TTL if ttl is None else ttl
        self.max_pages = max_pages or config.CATALOG_MAX_PAGES
        self.products: list[Product] = []
        self.state = "idle"  # idle | ready | failed
        self._index: dict[Product, tuple[set[str], set[str]]] = {}
        self.truncated = False
        self._loaded_at = self._failed_at = 0.0
        self._retry_at = 0.0           # when set (> 0): an incomplete/failed refresh is retried at this time instead of after the TTL
        self._pages: dict[int, list] = {}
        self.failed: dict[int, str] = {}   # page -> last error, for pages of the SERVED snapshot that could not be downloaded
        self.last_page = 0
        self.expected_total: int | None = None
        self.refresh_error: str = ""   # why the last refresh did not replace the served snapshot ("" = last refresh was fine)
        self.refresh_failed: dict[int, str] = {}  # failed pages of that discarded refresh (diagnostics only)
        self._reliable = False
        self._version = 0
        self._path_matches_cache: dict[tuple[int, str], frozenset[str]] = {}
        self._path_matches_lock = threading.RLock()
        self._busy = False
        self._lock = threading.Lock()
        self._load_done = threading.Event()
        self._load_done.set()

    # ------------------------------------------------------------------ loading
    @property
    def missing(self) -> list[int]:
        """Pages of the served snapshot that could not be downloaded (it is then INCOMPLETE)."""
        return sorted(self.failed)

    @property
    def ready(self) -> bool:
        return self.state == "ready"

    @property
    def reliable(self) -> bool:
        """True only when the served snapshot is the WHOLE catalogue: every page loaded (and not cut by CATALOG_MAX_PAGES),
        or the API's reported total equals what was loaded. Only then may an empty search be read as "we do not have it"."""
        return self.ready and self._reliable

    @property
    def version(self) -> int:
        """Monotonic generation for caches derived from the currently served snapshot."""
        return self._version

    def ensure(self, block: bool = True) -> bool:
        """Make the snapshot available. Only the very first load blocks; stale or incomplete snapshots keep being served
        while a background refresh runs (an incomplete one is retried after CATALOG_RETRY_TTL, not after the full TTL)."""
        with self._lock:
            busy = self._busy
        if busy:
            if block:
                self._load_done.wait()
            return self.ready
        now = time.time()
        if self.state == "idle" or (self.state == "failed" and now - self._failed_at > 60):
            self.load() if block else self._spawn()
        elif self.state == "ready" and (now >= self._retry_at if self._retry_at else now - self._loaded_at > self.ttl):
            self._spawn()
        return self.ready

    def load(self) -> bool:
        with self._lock:
            if self._busy:
                wait_for_existing = True
            else:
                wait_for_existing = False
                self._busy = True
                self._load_done.clear()
        if wait_for_existing:
            self._load_done.wait()
            return self.ready and not self.refresh_error
        self._run()
        return self.ready and not self.refresh_error

    def _spawn(self) -> None:
        with self._lock:
            if self._busy:
                return
            self._busy = True
            self._load_done.clear()
        threading.Thread(target=self._run, daemon=True, name="tix-catalog").start()

    def _fetch_pages(self, pages: list[int], workers: int, out: dict[int, list], failed: dict[int, str]) -> None:
        """Download `pages` into `out`; a page that fails is recorded in `failed` (page -> error), never raised."""
        def one(n):
            try:
                return n, extract_items(self.client.products(n)), ""
            except Exception as e:  # noqa: BLE001 - one missing page must not discard the rest; it is retried afterwards
                log.warning("catalogue page %s failed: %s", n, e)
                return n, None, str(e) or type(e).__name__
        with ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
            for n, items, err in ex.map(one, pages):
                if items is not None:
                    out[n] = items
                    failed.pop(n, None)
                else:
                    failed[n] = err

    def _retry_failed(self, out: dict[int, list], failed: dict[int, str]) -> None:
        """Sequential retries (one request at a time: a burst of parallel requests is the usual cause of the losses) with a growing pause."""
        for attempt in range(1, max(0, config.CATALOG_PAGE_RETRIES) + 1):
            if not failed:
                return
            time.sleep(config.CATALOG_PAGE_RETRY_DELAY * attempt)
            self._fetch_pages(sorted(failed), 1, out, failed)

    def _run(self) -> None:
        """Build the NEW snapshot in local variables and swap it in only if it is not worse than the one being served."""
        try:
            now = time.time()
            failed: dict[int, str] = {}
            truncated, expected_total = self.truncated, self.expected_total
            if self.failed and self._pages and not self._reliable:  # served snapshot is incomplete: only fetch what is missing
                pages, last_page = dict(self._pages), self.last_page
                failed = dict(self.failed)
                self._fetch_pages(sorted(failed), 1, pages, failed)
                resumed = True
            else:
                first = self.client.products(1)  # no in-line retry: a cold-start outage must not stall the customer; ensure() retries later
                pages = {1: extract_items(first)}
                truncated = extract_last_page(first) > self.max_pages
                last_page = min(extract_last_page(first), self.max_pages)
                meta = (first.get("pagination") or first.get("meta") or {}) if isinstance(first, dict) else {}
                expected_total = int(meta["total"]) if str(meta.get("total", "")).isdigit() else None
                self._fetch_pages(list(range(2, last_page + 1)), config.CATALOG_WORKERS, pages, failed)
                resumed = False
            self._retry_failed(pages, failed)
            failed = {n: e for n, e in failed.items() if n not in pages}
            products, seen = [], set()
            for n in sorted(pages):
                for raw in pages[n]:
                    p = Product.from_raw(raw)
                    key = p.id if p.id is not None else p.name
                    if p.name and key not in seen:
                        seen.add(key)
                        quantity = parse_price(raw.get("quantity"))
                        if quantity is None or quantity > 0:
                            products.append(p)
            if not seen and expected_total != 0:
                raise ValueError("empty catalogue")
            complete = not failed and not truncated
            reliable = complete if expected_total is None else len(seen) == expected_total
            if self.ready and not reliable and (self._reliable or len(pages) < len(self._pages)):
                # Never replace a good snapshot (or a better partial one) with a worse one: keep serving it, retry soon.
                self.refresh_error = f"refresh incomplete: pages {sorted(failed)} failed; kept the previous snapshot"
                self.refresh_failed = dict(failed)
                self._retry_at = time.time() + config.CATALOG_RETRY_TTL
                log.warning("catalogue refresh INCOMPLETE (pages %s failed): keeping the previous %s snapshot (%d products), retry in %ss",
                            sorted(failed), "complete" if self._reliable else "partial", len(self.products), config.CATALOG_RETRY_TTL)
                return
            read_links = getattr(self.client, "storefront_links", None)
            if read_links and any(not p.detail_url for p in products):
                links = read_links()
                products = [replace(p, detail_url=links[p.id]) if not p.detail_url and p.id in links
                            else p for p in products]
            with self._lock:
                self._pages, self.failed, self.last_page = pages, failed, last_page
                self.truncated, self.expected_total = truncated, expected_total
                self._reliable = reliable
                if products != self.products:
                    self._index = {p: self._words(p) for p in products}
                    self.products = products
                    self._version += 1
                    with self._path_matches_lock:
                        self._path_matches_cache.clear()
                self.state = "ready"
                if not resumed:  # completing a partial snapshot does not make its older pages newer
                    self._loaded_at = now
                self.refresh_error, self.refresh_failed = "", {}
                self._retry_at = time.time() + config.CATALOG_RETRY_TTL if not reliable else 0.0
            if failed:
                log.warning("catalogue INCOMPLETE: pages %s missing (%d products loaded); retry in %ss", sorted(failed), len(products), config.CATALOG_RETRY_TTL)
            if expected_total and expected_total != len(seen):
                log.warning("catalogue has %d products but the API reports %d", len(seen), expected_total)
            log.info("catalogue loaded: %d products (%d pages, reliable=%s)", len(products), last_page, reliable)
        except Exception as e:  # noqa: BLE001
            log.warning("catalogue load failed: %s", e)
            if not self.products:
                self.state, self._failed_at = "failed", time.time()
            else:  # keep serving the old snapshot and try again soon
                self.refresh_error = f"refresh failed: {e}"
                self._retry_at = time.time() + config.CATALOG_RETRY_TTL
        finally:
            with self._lock:
                self._busy = False
                self._load_done.set()

    def status(self) -> dict:
        """One small accessor for logging/diagnostics (Fix 5): what the SERVED snapshot holds and whether it can be trusted."""
        return {"state": self.state, "products": len(self.products), "pages": self.last_page,
                "loaded_pages": len(self._pages), "failed_pages": [{"page": n, "error": e} for n, e in sorted(self.failed.items())],
                "missing_pages": self.missing, "reliable": self.reliable, "truncated": self.truncated,
                "api_reports_total": self.expected_total, "age_s": round(time.time() - self._loaded_at) if self._loaded_at else None,
                "refresh_error": self.refresh_error, "refresh_failed_pages": sorted(self.refresh_failed)}

    # ------------------------------------------------------------------ matching
    @staticmethod
    def _key(p: Product):
        return p.id if p.id is not None else p.name

    @staticmethod
    def _words(p: Product) -> tuple[set[str], set[str]]:
        strong = _expand(set(tokens(f"{p.name} {p.brand} {p.path}")))
        weak = _expand(set(tokens(f"{p.short_description} {p.keywords}"))) - strong
        return strong, weak

    def words_of(self, p: Product) -> tuple[set[str], set[str]]:
        return self._index.get(p) or self._words(p)

    def cache_product(self, product: Product) -> None:
        """Replace one snapshot row with fresher detail data, preserving catalogue order."""
        if product.id is None:
            return
        with self._lock:
            for i, old in enumerate(self.products):
                if old.id == product.id:
                    # Detail endpoints sometimes omit taxonomy. Keep any known fields.
                    merged = Product(**{**old.__dict__, **{k: v for k, v in product.__dict__.items()
                              if v not in (None, "", (), 0.0)}})
                    if merged == old:
                        return
                    self.products[i] = merged
                    self._index.pop(old, None)
                    self._index[merged] = self._words(merged)
                    self._version += 1
                    with self._path_matches_lock:
                        self._path_matches_cache.clear()
                    return

    def score(self, queries: list[str], p: Product) -> float:
        """0..1: best fraction of a query's words found in the product's name/brand/category path (full weight)
        or description/keywords (half weight). The LLM supplies several phrasings, so no synonym table is needed."""
        strong, weak = self.words_of(p)
        return self.score_words(queries, strong, weak)

    @staticmethod
    def score_words(queries: list[str], strong: set[str], weak: set[str]) -> float:
        """Score pre-indexed lexical evidence, used for cached category aggregates."""
        best = 0.0
        for q in queries:
            words = [w for w in tokens(q) if w not in _STOP and len(w) >= 2
                     and (not w.isascii() or len(w) >= 3)]
            if not words:
                continue
            got = 0.0
            for w in words:
                v = _variants(w)
                got += 1.0 if _hit(strong, v) else 0.5 if _hit(weak, v) else 0.0
            best = max(best, got / len(words))
        return best

    def path_matches(self, text: str) -> set[str]:
        """Match hierarchy components, never flatten a requested child into its parent.

        A path 'mixed shelf > phones' must actually have a phones component. A
        compatibility category ('holders for phones') is not the phone category.
        """
        key = (self._version, text or "")
        with self._path_matches_lock:
            cached = self._path_matches_cache.get(key)
        if cached is not None:
            return set(cached)
        from agent.relevance import contains, head_matches, mixed
        requested = [s.strip() for s in text.split(">") if s.strip()]
        if len(requested) > 1:
            out = set()
            for path in {p.path for p in self.products if p.path}:
                parts = path.split(" > ")
                if any(all(contains(a, b) and contains(b, a) for a, b in zip(requested, parts[i:]))
                       for i in range(len(parts) - len(requested) + 1)):
                    out.add(path)
            result = out
        else:
            want = [_variants(w) for w in tokens(text) if w not in _STOP and len(w) >= 2]
            if not want:
                result = set()
            else:
                result = set()
                for path in {p.path for p in self.products if p.path}:
                    parts = path.split(" > ")
                    if any((contains(text, part) and contains(part, text)) or
                           (not mixed(part) and head_matches(text, part)) for part in parts):
                        result.add(path)
        with self._path_matches_lock:
            if len(self._path_matches_cache) >= 4096:
                self._path_matches_cache.clear()
            self._path_matches_cache[key] = frozenset(result)
        return set(result)

    def tree(self, per_category: int = 10) -> list[dict]:
        """The real category tree with product counts (subcategories trimmed to the biggest ones)."""
        cats: dict[str, Counter] = {}
        for p in self.products:
            cats.setdefault(p.category or "—", Counter())[p.subcategory or ""] += 1
        rows = []
        for name, subs in sorted(cats.items(), key=lambda kv: -sum(kv[1].values())):
            top = [{"name": s, "count": n} for s, n in subs.most_common(per_category) if s]
            rows.append({"category": name, "count": sum(subs.values()), "subcategories": top})
        return rows
