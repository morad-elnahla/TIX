"""Convert verified catalogue products into the card shape used by the clients."""
from __future__ import annotations

import re

from tix.schemas import Product, storefront_url

_UI_MESSAGES = {
    "ar": {"llm_down": "حصلت مشكلة بسيطة من عندي 🙏 ممكن تبعتلي رسالتك تاني؟", "currency": "جنيه"},
    "en": {"llm_down": "Something went wrong. Please try sending your message again.", "currency": "EGP"},
}


def detect_lang(text: str) -> str:
    return "ar" if re.search(r"[\u0600-\u06ff]", text or "") else "en"


def msg(lang: str, key: str) -> str:
    return _UI_MESSAGES.get(lang, _UI_MESSAGES["ar"])[key]


def fmt_price(value: float | None) -> str:
    return "—" if value is None else f"{value:,.2f}".rstrip("0").rstrip(".")


def product_url(product: Product) -> str | None:
    return storefront_url(product.detail_url, product.id)


def card(product: Product, media: dict | None = None) -> dict:
    """Build a product card using only catalogue fields and derived discount data."""
    media = media or {}
    discount = None
    if product.price and product.price_before and product.price_before > product.price:
        discount = round((product.price_before - product.price) / product.price_before * 100, 2)
    videos = list(media.get("videos") or product.videos)
    images = list(media.get("images") or product.images)
    return {
        "id": product.id,
        "name": product.name,
        "brand": product.brand,
        "price": product.price,
        "price_before": product.price_before if discount else None,
        "discount_pct": discount,
        "url": product_url(product),
        "image": images[0] if images else None,
        "video": videos[0] if videos else None,
    }
