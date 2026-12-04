"""Per-browser-session conversation state. Plain data, no logic."""
from __future__ import annotations

from dataclasses import dataclass, field
from collections import OrderedDict

import config
from tix.schemas import Product


@dataclass
class Session:
    trial_subject: str = ""                          # stable, server-established customer ID for free-trial accounting
    messages: list[dict] = field(default_factory=list)   # {"role","content"[, "products": [card, ...]]}: UI + LLM history
    seen: dict = field(default_factory=dict)             # id -> Product returned by any tool this session (the only ids that may be shown)
    shown: list[Product] = field(default_factory=list)   # products on screen after the last answer
    last_search: dict = field(default_factory=dict)      # arguments of the last product search (for "cheaper"/"more")
    media: dict = field(default_factory=dict)            # id -> {"images": [...], "videos": [...]} learned from product details
    allowed_prices: set = field(default_factory=set)     # every real price seen (+ budgets the model searched with)
    pending_cards: list[dict] = field(default_factory=list)  # cards the model asked to display in the current turn
    found: tuple | None = None                           # (products, unambiguous) of the latest search in the current turn
    user_text: str = ""                                  # the message being answered
    degraded: bool = False                              # current turn used a fallback / encountered a tool failure
    search_active: bool = False
    search_intent: list[str] = field(default_factory=list)
    search_eligible: set = field(default_factory=set)
    search_outcome: str = ""  # matches | empty | uncertain | error; latest search only
    search_reason: str = ""   # no_results | budget_filtered | filtered_out | uncertain/error cause ("" when it matched)
    search_partial: bool = False
    search_more: bool = False              # verified enough for the requested limit; more candidates remain unchecked
    search_verified: bool = False
    search_reply_names: set[str] = field(default_factory=set)  # product names in the latest model-visible search result
    empty_path_detail_fetched: bool = False
    shown_ids: set = field(default_factory=set)
    more_unverified: bool = False
    budget_was_cause: bool = False
    search_signature: tuple = ()
    search_real_categories: set[str] = field(default_factory=set)
    v2_query_spec: dict | None = None
    v2_shown_ids: set = field(default_factory=set)
    last_product_list_ids: list[int] = field(default_factory=list)  # numbered cards from the latest actual list
    last_reference_ordinal: int | None = None     # supports "قصدي رقم 2 في الملابس" after detail
    v2_search_seed: str = ""                       # semantic query, not last contextual utterance
    v2_response_absent: bool | None = None
    v2_response_match: str | None = None
    v2_judgments: list[dict] = field(default_factory=list)
    v2_stage_timings: dict[str, int] = field(default_factory=dict)
    v2_retrieved_candidates: list[dict] = field(default_factory=list)
    v2_rate_limited: bool = False
    v2_prompt_stats: dict = field(default_factory=dict)
    v2_fast_path: bool = False
    v2_error_type: str | None = None
    v2_error_category: str | None = None
    message_timestamps: list[float] = field(default_factory=list)
    daily_token_date: str = ""
    daily_token_count: int = 0
    reply_cache: OrderedDict[str, dict] = field(default_factory=OrderedDict)
    reply_cache_catalog_version: int = -1

    def history(self) -> list[dict]:
        """Recent text-only turns for the LLM (tool traffic of earlier turns is dropped on purpose)."""
        return [{"role": m["role"], "content": m["content"]} for m in self.messages[-config.HISTORY_MESSAGES:]]

    def remember(self, products: list[Product]) -> None:
        for p in products:
            key = p.id if p.id is not None else p.name
            self.seen[key] = p
            for v in (p.price, p.price_before):
                if v is not None:
                    self.allowed_prices.add(float(v))
        while len(self.seen) > 400:  # bounded memory
            self.seen.pop(next(iter(self.seen)))

    def reset(self) -> None:
        subject = self.trial_subject                 # new chat must NEVER grant a new trial
        self.__init__()
        self.trial_subject = subject
