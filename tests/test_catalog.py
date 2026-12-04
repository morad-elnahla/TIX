import time
import pytest

from tix.catalog import Catalog
from tix.schemas import Product
from tests.fakes import CATALOG, FakeClient, page


def loaded():
    c = Catalog(FakeClient())
    assert c.load()
    return c


def test_loads_all_pages_and_survives_a_failed_page():
    class Paged(FakeClient):
        def products(self, n=1):
            self.calls.append(("p", n))
            if n == 2:
                from tix.client import TixAPIError
                raise TixAPIError("x")
            return page(CATALOG[:5] if n == 1 else CATALOG[5:8], last=3)
    c = Catalog(Paged())
    assert c.load() and len(c.products) == 8


def test_failed_first_load_is_reported_and_retried_later():
    c = Catalog(FakeClient(fail=True))
    assert c.ensure() is False and c.state == "failed"


def test_stale_snapshot_keeps_serving_while_refreshing_in_background():
    c = Catalog(FakeClient(), ttl=0)
    c.load()
    before = len(c.products)
    time.sleep(0.01)
    assert c.ensure(block=False) is True and len(c.products) == before


def test_score_uses_name_brand_and_category_path_with_light_morphology():
    c = loaded()
    p = {x.id: x for x in c.products}
    assert c.score(["موبايلات"], p[20]) == 1.0           # plural query vs path "موبايلات"/"موبايل"
    assert c.score(["الساعات"], p[30]) == 1.0            # definite article
    assert c.score(["milk"], p[13]) == 1.0 and c.score(["milk"], p[10]) == 0.0  # lexical alone cannot tell milk from shampoo...
    assert c.score(["حليب"], p[10]) == 1.0               # ...which is why the model gets the category breakdown
    assert c.score(["غسالة"], p[20]) == 0.0


def test_tree_counts_come_from_real_products():
    t = {r["category"]: r for r in loaded().tree()}
    assert t["الإلكترونيات"]["count"] == 6 and t["ألبان وأجبان"]["subcategories"] == [{"name": "حليب", "count": 3}]


def test_product_media_parsing_is_tolerant():
    p = Product.from_raw({"id": 1, "name": "x", "price_after": 5, "images": [{"url": "a.jpg"}, "https://c/d.png"], "promo_video": {"url": "v.mp4"}})
    assert p.image.endswith("/a.jpg") and p.images[1] == "https://c/d.png" and p.videos[0].endswith("/v.mp4")
    assert Product.from_raw({"id": 2, "name": "y", "price_after": 1}).image == ""


def test_spelling_variants_match_without_a_dictionary():
    c = loaded()
    p = {x.id: x for x in c.products}
    # the catalogue spells تيشرت; customers (and models) also write تيشيرت / اسود for أسود
    assert c.score(["تيشيرت"], p[40]) == 1.0 and c.score(["اسود"], p[40]) >= 0.5
    assert c.path_matches("تيشيرتات") == {"ملابس رجالي > تيشرتات"}
    assert c.score(["حبيب"], p[10]) == 0.0  # short words are never fuzzed


def test_path_matches_cache_is_invalidated_after_snapshot_refresh():
    first = [{"id": 1, "name": "shirt", "price_after": 10,
              "category": {"id": 1, "name": "Clothing"},
              "subcategory": {"id": 2, "name": "Shirts"}}]
    client = FakeClient(first)
    catalog = Catalog(client)
    assert catalog.load()
    assert catalog.path_matches("Shirts") == {"Clothing > Shirts"}
    cached_version = catalog.version

    client.catalog = [{"id": 2, "name": "milk", "price_after": 5,
                       "category": {"id": 3, "name": "Food"},
                       "subcategory": {"id": 4, "name": "Milk"}}]
    assert catalog.load()

    assert catalog.version > cached_version
    assert catalog.path_matches("Shirts") == set()
    assert catalog.path_matches("Milk") == {"Food > Milk"}
    assert len(catalog._path_matches_cache) <= 4096


def test_albaan_is_not_reduced_to_a_prefix_that_matches_pants():
    from tix.catalog import _hit, _variants
    from agent.guards import tokens
    assert not _hit(set(tokens("بانطلون جينز")), _variants("البان"))
    assert _hit(set(tokens("ألبان وأجبان حليب")), _variants("البان"))


def test_tix_api_applies_a_per_call_deadline_to_the_http_timeout():
    from tix.client import TixClient
    class OKResponse:
        status_code = 200
        headers = {}
        def json(self):
            return {"ok": True}
    class TimedHTTP:
        timeout = None
        def get(self, *args, **kwargs):
            self.timeout = kwargs["timeout"]
            return OKResponse()
    client = TixClient(timeout=10, retries=0)
    fake = TimedHTTP()
    client._http = fake
    assert client.get("/api/test", request_timeout=0.2) == {"ok": True}
    assert 0 < fake.timeout <= 0.2


def test_tix_api_circuit_breaker_stops_repeating_failed_requests_after_threshold():
    import requests
    from tix.client import TixClient, TixAPIError
    class BrokenHTTP:
        calls = 0
        def get(self, *args, **kwargs):
            self.calls += 1
            raise requests.ConnectionError("offline")
    client = TixClient(retries=0)
    fake = BrokenHTTP()
    client._http = fake
    for _ in range(5):
        try:
            client.get("/api/test")
        except TixAPIError:
            pass
    with pytest.raises(TixAPIError, match="circuit breaker is open"):
        client.get("/api/test")
    assert fake.calls == 5


def test_catalog_matches_published_storefront_links_by_id(monkeypatch):
    from types import SimpleNamespace
    from tix.client import TixClient

    source = FakeClient([{"id": i, "name": f"item {i}", "price": 10} for i in range(1, 5)])
    source.catalog[1]["product_url"] = "/product/2/api-link"
    client = TixClient(token="")
    urls = ["/product/1/matched", "/product/2/alternate", "/products"]
    entries = [f"<url><loc>https://tix-eg.com{u}</loc></url>" for u in urls]
    entries.append("<url><loc>https://other.example/product/3/wrong</loc></url>")
    response = SimpleNamespace(content=("<urlset>" + "".join(entries) + "</urlset>").encode(),
                               raise_for_status=lambda: None)
    monkeypatch.setattr("tix.client.requests.get", lambda *args, **kwargs: response)
    source.storefront_links = client.storefront_links
    catalog = Catalog(source)
    assert catalog.load()
    assert [p.detail_url for p in catalog.products] == [
        "https://tix-eg.com/product/1/matched", "https://tix-eg.com/product/2/api-link", None, None]


def test_missing_card_links_use_matching_storefront_canonical_and_cache(monkeypatch):
    from tix.client import TixClient

    fetched = []
    class Page:
        status_code = 200

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def iter_content(self, size):
            # The storefront can stream page metadata after the initial HTML head.
            yield b'<html><head></head><body><link href="/product/644/daky" rel="canonical"></body>'

    def fetch(url, **kwargs):
        fetched.append(url)
        assert not kwargs["allow_redirects"]
        return Page()

    monkeypatch.setattr("tix.client.requests.get", fetch)
    client = TixClient(token="")
    cards = [{"id": 644}, {"id": 645}, {"id": 646, "url": "https://tix-eg.com/product/646"}]
    client.complete_card_links(cards)
    assert cards[0]["url"] == "https://tix-eg.com/product/644/daky"
    assert "url" not in cards[1]
    client.complete_card_links([{"id": 644}, {"id": 645}])
    assert sorted(fetched) == ["https://tix-eg.com/product/644", "https://tix-eg.com/product/645"]
