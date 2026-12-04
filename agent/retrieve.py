"""Thin v2 retrieval helpers shared by the agent and offline evaluator."""
from __future__ import annotations

from tix.index import diversify_ranked
from tix.catalog import stem
from agent.guards import tokens


def retrieve_pool(index, raw_message: str, kinds: list[str] | tuple[str, ...], *,
                  limit: int = 60, **filters):
    """Return a relevance-ranked pool; filters are applied by CatalogIndex before scoring."""
    return index.retrieve_rrf(raw_message, kinds, limit=limit, **filters) if index else []


def response_candidates(ranked, limit: int = 20):
    """Select a diversified response window from an already-filtered relevance pool."""
    return diversify_ranked(ranked, limit=limit, max_per_leaf=5)


def relevance_window(ranked, *, sort_request: bool = False, limit: int | None = None):
    """Shared model candidate window: preserve relevance order before any price sort.

    Sort requests expose up to 40 relevance-ranked candidates to the judge; ordinary
    requests keep the existing diversified 20-candidate window.
    """
    if sort_request:
        return list(ranked[: min(40, limit or 40)])
    return response_candidates(ranked, limit=limit or 20)


def fallback_candidates(candidates, query_phrases, limit: int = 3, rank_scores=None):
    """Choose grounded fallback cards by query-term coverage, retaining RRF order for ties.

    A weak match yields one card; stronger coverage may yield up to three. Candidates
    with no lexical coverage of any requested kind are omitted. Fused RRF score breaks
    ties in coverage, preserving agreement across the retrieval queries.
    """
    phrases = [{stem(term) for term in tokens(str(phrase))} for phrase in query_phrases if str(phrase).strip()]
    phrases = [phrase for phrase in phrases if phrase]
    if not phrases:
        return []
    ranked = []
    for position, product in enumerate(candidates):
        product_terms = {stem(term) for term in tokens(
            " ".join([product.name, *getattr(product, "aliases", ())]))}
        coverage = max((len(phrase & product_terms) / len(phrase) for phrase in phrases), default=0.0)
        if coverage >= 0.5:
            rrf_score = float((rank_scores or {}).get(product.id, 0.0))
            ranked.append((coverage, rrf_score, position, product))
    if not ranked:
        return []
    ranked.sort(key=lambda row: (-row[0], -row[1], row[2]))
    maximum = ranked[0][0]
    count = (min(limit, 5) if maximum >= 0.9 else
             min(limit, 3) if maximum >= (2 / 3) else 1)
    return [product for _, _, _, product in ranked[:count]]


def price_sorted_window(ranked, limit: int = 20, descending: bool = False):
    """Sort the full relevance-filtered pool by known price, then take the response window."""
    rows = sorted(ranked, key=lambda row: (row[1].price is None,
                                           -(row[1].price or 0) if descending else (row[1].price or 0),
                                           row[1].id or 0))
    return rows[:limit]
