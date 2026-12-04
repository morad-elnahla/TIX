"""Snapshot completeness: failed pages are tracked and retried, only a complete snapshot is "reliable", a worse refresh never
replaces a good snapshot, and an unreliable snapshot makes search_products use the live API instead of saying "uncertain"."""
import time

import pytest

_real_sleep = time.sleep  # the fixture below patches time.sleep globally (tix.catalog shares the module)

import config
from agent.state import Session
from agent.tools import TixTools
from tests.fakes import CATALOG, FakeClient, page
from tix.catalog import Catalog
from tix.client import TixAPIError


@pytest.fixture(autouse=True)
def _fast(monkeypatch):
    monkeypatch.setattr("tix.catalog.time.sleep", lambda *_: None)
    monkeypatch.setattr(config, "CATALOG_PAGE_RETRIES", 2)


class Paged(FakeClient):
    """Catalogue split in 3 pages. `fail` maps page -> number of failures left (None = fails forever)."""

    def __init__(self, fail_pages=None, **kw):
        super().__init__(**kw)
        self.fail_pages = dict(fail_pages or {})
        self.chunks = [CATALOG[:6], CATALOG[6:12], CATALOG[12:]]

    def products(self, n=1):
        self.calls.append(("products", n))
        if n in self.fail_pages:
            left = self.fail_pages[n]
            if left is None or left > 0:
                if left is not None:
                    self.fail_pages[n] = left - 1
                raise TixAPIError(f"HTTP 503 page {n}", 503)
        return {"data": self.chunks[n - 1], "meta": {"current_page": n, "last_page": 3, "total": len(CATALOG)}}


def _wait(cat):
    for _ in range(200):
        if not cat._busy:
            return
        _real_sleep(0.01)
    raise AssertionError("refresh did not finish")


def test_page_that_fails_once_succeeds_on_retry_and_snapshot_is_reliable():
    c = Paged({2: 1})
    cat = Catalog(c)
    assert cat.load()
    st = cat.status()
    assert cat.reliable and cat.missing == [] and len(cat.products) == len(CATALOG)
    assert st["reliable"] and st["loaded_pages"] == 3 and st["failed_pages"] == [] and st["age_s"] is not None
    assert [x for x in c.calls if x == ("products", 2)] == [("products", 2)] * 2   # parallel pass + one sequential retry


def test_page_failing_permanently_is_tracked_and_snapshot_is_unreliable():
    c = Paged({3: None})
    cat = Catalog(c)
    assert cat.load() and cat.state == "ready"
    st = cat.status()
    assert not cat.reliable and cat.missing == [3]
    assert st["failed_pages"][0]["page"] == 3 and "503" in st["failed_pages"][0]["error"] and st["loaded_pages"] == 2
    assert len([x for x in c.calls if x == ("products", 3)]) == 1 + config.CATALOG_PAGE_RETRIES  # initial + retries, then give up


def test_retries_are_configurable():
    c = Paged({3: None})
    config.CATALOG_PAGE_RETRIES = 0
    Catalog(c).load()
    assert len([x for x in c.calls if x == ("products", 3)]) == 1


def test_reliable_when_api_total_matches_even_if_listing_was_cut_by_max_pages():
    cat = Catalog(Paged(), max_pages=2)
    cat.load()
    assert cat.truncated and len(cat.products) == 12 and not cat.reliable  # cut, total (18) != loaded
    full = Catalog(Paged())
    full.load()
    assert full.reliable and not full.truncated


def test_failed_refresh_keeps_the_previous_complete_snapshot_and_retries_soon():
    c = Paged()
    cat = Catalog(c, ttl=900)
    cat.load()
    before = list(cat.products)
    assert cat.reliable
    c.fail_pages = {2: None}
    cat._loaded_at -= 901                      # stale -> background refresh
    cat.ensure(block=False)
    _wait(cat)
    assert cat.products == before and cat.reliable and cat.missing == [] and cat.state == "ready"   # old snapshot still served
    st = cat.status()
    assert st["refresh_failed_pages"] == [2] and "kept the previous snapshot" in st["refresh_error"]
    # short TTL: retried after CATALOG_RETRY_TTL, not after the full TTL
    assert cat._retry_at and cat._retry_at - time.time() <= config.CATALOG_RETRY_TTL + 1
    c.fail_pages = {}
    cat._loaded_at = time.time()               # NOT stale by the normal TTL
    cat._retry_at = time.time() - 1            # but the short retry is due
    c.calls.clear()
    cat.ensure(block=False)
    _wait(cat)
    assert c.calls and cat.reliable and cat.status()["refresh_error"] == "" and cat._retry_at == 0.0


def test_refresh_that_raises_keeps_the_old_snapshot():
    c = Paged()
    cat = Catalog(c)
    cat.load()
    before = list(cat.products)
    c.fail_pages = {1: None}                   # page 1 down: whole refresh fails
    cat._loaded_at -= cat.ttl + 1
    cat.ensure(block=False)
    _wait(cat)
    assert cat.products == before and cat.reliable and "refresh failed" in cat.status()["refresh_error"] and cat._retry_at


def test_incomplete_snapshot_is_completed_by_fetching_only_the_missing_pages():
    c = Paged({2: None})
    cat = Catalog(c)
    cat.load()
    assert not cat.reliable
    c.fail_pages, c.calls = {}, []
    cat._retry_at = time.time() - 1
    cat.ensure(block=False)
    _wait(cat)
    assert cat.reliable and c.calls == [("products", 2)] and len(cat.products) == len(CATALOG)










def test_refresh_reuses_unchanged_generation_then_replaces_removed_and_repriced_items():
    client = Paged()
    catalog = Catalog(client)
    assert catalog.load()
    initial = catalog.version
    assert catalog.load() and catalog.version == initial
    removed = client.chunks[0].pop()
    changed = dict(client.chunks[0][0], price_after=123)
    client.chunks[0][0] = changed
    client.chunks[0].append(dict(removed, id=987654))
    assert catalog.load() and catalog.version > initial
    prices = {p.id: p.price for p in catalog.products}
    assert removed["id"] not in prices and 987654 in prices
    assert prices[changed["id"]] == 123

def test_explicit_unavailability_and_confirmed_empty_catalog_remove_previous_products():
    client = Paged()
    catalog = Catalog(client)
    assert catalog.load()
    row = dict(client.chunks[0][0], quantity=0)
    client.chunks[0][0] = row
    assert catalog.load() and catalog.reliable
    assert row["id"] not in {p.id for p in catalog.products}
    client.products = lambda n: {"data": [], "pagination": {"total": 0, "last_page": 1}}
    assert catalog.load() and catalog.reliable and catalog.products == []
