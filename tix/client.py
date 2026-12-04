"""The only place that talks HTTP to TIX."""
from __future__ import annotations

import json
import logging
from pathlib import Path
import re
import xml.etree.ElementTree as ET
from urllib.parse import urlsplit
import random
import threading
import time
from collections import OrderedDict
from typing import Any

import requests

import config
from tix import endpoints as ep
from tix.schemas import storefront_url

log = logging.getLogger("tix.client")


class TixAPIError(Exception):
    def __init__(self, message: str, status: int | None = None):
        super().__init__(message)
        self.status = status


class TixClient:
    def __init__(self, base_url: str | None = None, token: str | None = None,
                 timeout: float | None = None, retries: int | None = None):
        self.base_url = (base_url or config.TIX_BASE_URL).rstrip("/")
        self.timeout = timeout or config.TIX_TIMEOUT
        self.retries = config.TIX_RETRIES if retries is None else retries
        self._http = requests.Session()
        self._http.headers.update({"Accept": "application/json", "Accept-Language": config.TIX_LANG})
        token = token if token is not None else config.TIX_ACCESS_TOKEN
        if token:
            self._http.headers["Authorization"] = f"Bearer {token}"
        # Shared catalog cache (categories/brands only: public data, never user data).
        self._cache: OrderedDict[str, tuple[float, Any]] = OrderedDict()
        self._cache_lock = threading.RLock()
        self._cache_maxsize = 128
        self._tl = threading.local()  # diagnostics only (agent/trace.py): details of this thread's latest get()
        self._breaker_lock = threading.Lock()
        self._breaker_failures = 0
        self._breaker_open_until = 0.0

    def storefront_links(self) -> dict[int, str]:
        """Read the storefront's published URLs once per snapshot, without API credentials."""
        try:
            response = requests.get(f"{config.TIX_SITE_URL}/sitemap.xml", timeout=self.timeout)
            response.raise_for_status()
            root = ET.fromstring(response.content)
            if root.tag.split("}")[-1] != "urlset":
                raise ET.ParseError("Expected a storefront URL set")
        except (requests.RequestException, ET.ParseError) as exc:
            log.warning("Storefront sitemap unavailable (%s)", type(exc).__name__)
            # Some hosting networks cannot fetch the public storefront. Use its
            # checked-in published links only for IDs still present in the live API.
            path = Path(__file__).resolve().parents[1] / "data" / "storefront-links.json"
            try:
                snapshot = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                return {}
            return {int(pid): url for pid, value in snapshot.items()
                    if pid.isdecimal() and (url := storefront_url(value, int(pid)))}
        links = {}
        for node in root.findall("{*}url/{*}loc"):
            candidate = (node.text or "").strip()
            try:
                match = re.match(r"^/product/([0-9]{1,18})(?:/|$)", urlsplit(candidate).path)
            except ValueError:
                continue
            if match:
                pid = int(match[1])
                url = storefront_url(candidate, pid)
                if url:
                    links[pid] = url
        return links

    def get(self, path: str, params: dict | None = None, cache: bool | float = False,
            request_timeout: float | None = None) -> Any:
        """GET + JSON. `cache` is False, True (CATALOG_CACHE_TTL) or a TTL in seconds. 429 and 5xx are retried with a short,
        jittered backoff (honouring Retry-After); other 4xx are not (they will not improve)."""
        params = {k: v for k, v in (params or {}).items() if v not in (None, "")}
        key = f"{path}?{sorted(params.items())}"
        ttl = config.CATALOG_CACHE_TTL if cache is True else float(cache or 0)
        t0, statuses = time.perf_counter(), []  # diagnostics: per-attempt outcomes ("pop_last_call")
        deadline = t0 + (request_timeout if request_timeout is not None else self.timeout)
        with self._breaker_lock:
            if time.monotonic() < self._breaker_open_until:
                raise TixAPIError("TIX API circuit breaker is open")
        if ttl:
            with self._cache_lock:
                entry = self._cache.get(key)
                if entry and time.time() - entry[0] < ttl:
                    self._cache.move_to_end(key)
                    self._record(path, t0, statuses, cache_hit=True)
                    return entry[1]
        last: Exception | None = None
        for attempt in range(self.retries + 1):
            delay = 0.4 * (attempt + 1) + random.uniform(0, 0.3)
            try:
                timeout = self.timeout
                if deadline is not None:
                    remaining = deadline - time.perf_counter()
                    if remaining <= 0:
                        break
                    timeout = min(timeout, remaining)
                r = self._http.get(self.base_url + path, params=params, timeout=timeout)
                statuses.append(r.status_code)
                if r.status_code != 200:
                    if r.status_code == 429:
                        try:
                            delay = min(float(r.headers.get("Retry-After", delay)), 5.0)
                        except (TypeError, ValueError):
                            pass
                    raise TixAPIError(f"HTTP {r.status_code} for {path}", r.status_code)
                try:
                    data = r.json()
                except ValueError as e:
                    raise TixAPIError(f"invalid JSON from {path}") from e
                if ttl:
                    with self._cache_lock:
                        self._cache[key] = (time.time(), data)
                        self._cache.move_to_end(key)
                        while len(self._cache) > self._cache_maxsize:
                            self._cache.popitem(last=False)
                self._record(path, t0, statuses)
                with self._breaker_lock:
                    self._breaker_failures = 0
                    self._breaker_open_until = 0.0
                return data
            except TixAPIError as e:
                last = e
                if e.status and e.status < 500 and e.status != 429:  # other 4xx will not improve on retry
                    break
            except requests.Timeout as e:
                statuses.append("timeout")
                last = TixAPIError(f"timeout calling {path}")
                last.__cause__ = e
            except requests.RequestException as e:
                statuses.append("network_error")
                last = TixAPIError(f"network error calling {path}: {type(e).__name__}")
                last.__cause__ = e
            if attempt < self.retries:
                if deadline is not None:
                    remaining = deadline - time.perf_counter()
                    if remaining <= 0:
                        break
                    delay = min(delay, remaining)
                time.sleep(delay)
        log.warning("TIX API failure: %s", last)
        self._record(path, t0, statuses, error=str(last))
        with self._breaker_lock:
            self._breaker_failures += 1
            if self._breaker_failures >= 5:
                self._breaker_open_until = time.monotonic() + 20.0
                self._breaker_failures = 0
        raise last  # type: ignore[misc]

    # ------------------------------------------------------------------ diagnostics (read-only; never affects a request)
    def _record(self, path: str, t0: float, statuses: list, cache_hit: bool = False, error: str = "") -> None:
        self._tl.last = {"path": path, "attempts": len(statuses), "statuses": list(statuses), "cache_hit": cache_hit,
                         "elapsed_ms": round((time.perf_counter() - t0) * 1000), "error": error}

    def pop_last_call(self) -> dict | None:
        """What the most recent get() made BY THIS THREAD did: attempts, each attempt's HTTP status / "timeout" /
        "network_error", total elapsed ms (including backoff pauses). Returned once, then cleared."""
        info, self._tl.last = getattr(self._tl, "last", None), None
        return info

    def products(self, page: int = 1): return self.get(ep.PRODUCTS, {"page": page})
    def product(self, pid: int): return self.get(ep.PRODUCT.format(id=pid))
    def search(self, q: str): return self.get(ep.SEARCH, {"q": q})
    def filter(self, page: int = 1, **params): return self.get(ep.FILTER, {**params, "page": page})
    def discounted(self, page: int = 1): return self.get(ep.DISCOUNTED, {"page": page})
    def offers(self): return self.get(ep.OFFERS)
    def offer_products(self, oid: int): return self.get(ep.OFFER_PRODUCTS.format(id=oid))
    def categories(self): return self.get(ep.CATEGORIES, cache=True)
    def subcategories(self): return self.get(ep.SUBCATEGORIES, cache=True)
    def category_subcategories(self, cid: int): return self.get(ep.CATEGORY_SUBCATEGORIES.format(id=cid), cache=True)
    def category_products(self, cid: int, page: int = 1): return self.get(ep.CATEGORY_PRODUCTS.format(id=cid), {"page": page})
    def subcategory_products(self, sid: int, page: int = 1, timeout: float | None = None):
        return self.get(ep.SUBCATEGORY_PRODUCTS.format(id=sid), {"page": page}, request_timeout=timeout)
    def brands(self): return self.get(ep.BRANDS, cache=True)
