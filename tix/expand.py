"""Optional, resumable Groq-generated product aliases for the local search index.

This command is opt-in: it displays an estimate and requires --yes before creating an
API client or making any model requests. Existing entries are retained by product id
and source hash, and each completed batch is atomically saved.
"""
from __future__ import annotations

import argparse
import json
import logging
import random
import re
import sys
import time
from pathlib import Path

import config
from agent.llm import GroqLLM, LLMError, RateLimited
from agent.understand import _strip_fences
from tix.catalog import Catalog
from tix.client import TixClient
from tix.index import DEFAULT_EMBEDDING_MODEL, expansion_source_hash

ROOT = Path(__file__).resolve().parents[1]
EXPANSIONS = ROOT / "data" / "expansions.json"
REJECTIONS = ROOT / "data" / "expansion_rejections.jsonl"
BATCH_SIZE = 8
RETRY_BATCH_SIZE = 4
MAX_TOKENS = 3800


def _load(path: Path) -> dict:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
        return value if isinstance(value, dict) else {}
    except (OSError, ValueError, TypeError):
        return {}


def _save(path: Path, rows: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    temp.replace(path)


def _clean_aliases(aliases, brand: str) -> list[str]:
    if isinstance(aliases, str):
        aliases = aliases.split("|")
    if not isinstance(aliases, list):
        return []
    brand_words = set((brand or "").casefold().split())
    clean, seen = [], set()
    for alias in aliases:
        if not isinstance(alias, str) or not alias.strip():
            continue
        alias = alias.strip()
        key = " ".join(alias.casefold().split())
        if key in seen:
            continue
        terms = re.findall(r"[\w]+", key, flags=re.UNICODE)
        # Drop aliases carrying no search meaning beyond the brand or a model/number.
        if terms and all(term.isdigit() or re.fullmatch(r"[a-z]*\d+[a-z\d]*", term) or term in brand_words
                         for term in terms):
            continue
        seen.add(key)
        clean.append(alias)
        if len(clean) >= 6:
            break
    return clean


def _parse_batch_detailed(raw: str, allowed: set[int], brands: dict[int, str] | None = None):
    """Return accepted rows plus row/batch rejection details for a provider response."""
    text = _strip_fences(raw or "")
    try:
        payload = json.loads(text)
    except (ValueError, TypeError) as exc:
        pos = getattr(exc, "pos", len(text))
        truncated = (pos >= max(0, len(text) - 2) or "unterminated" in str(exc).lower()
                     or text.count("{") + text.count("[") > text.count("}") + text.count("]"))
        reason = "truncated JSON" if truncated else "invalid JSON"
        return {}, [{"id": None, "reason": reason, "text": text[:300]}], set(allowed)
    if isinstance(payload, dict):
        payload = payload.get("products", payload.get("items", []))
    if not isinstance(payload, list):
        return {}, [{"id": None, "reason": "invalid JSON", "text": text[:300]}], set(allowed)
    result = {}
    rejected = []
    seen_ids = set()
    for row in payload:
        if isinstance(row, list):
            if len(row) != 3:
                rejected.append({"id": row[0] if row else None, "reason": "alias validation",
                                 "text": json.dumps(row, ensure_ascii=False)[:300]})
                continue
            row = {"id": row[0], "kind": row[1], "aliases": row[2]}
        if not isinstance(row, dict):
            rejected.append({"id": None, "reason": "missing ids", "text": str(row)[:300]})
            continue
        try:
            pid = int(row.get("id"))
        except (TypeError, ValueError):
            rejected.append({"id": None, "reason": "missing ids", "text": json.dumps(row, ensure_ascii=False)[:300]})
            continue
        if pid not in allowed:
            rejected.append({"id": pid, "reason": "wrong ids", "text": json.dumps(row, ensure_ascii=False)[:300]})
            continue
        seen_ids.add(pid)
        clean = _clean_aliases(row.get("aliases", []), (brands or {}).get(pid, ""))
        if not clean:
            rejected.append({"id": pid, "reason": "alias validation",
                             "text": json.dumps(row, ensure_ascii=False)[:300]})
            continue
        audience = str(row.get("audience") or "").strip().lower()
        if audience not in {"men", "women", "kids"}:
            audience = ""
        result[pid] = {"aliases": clean, "kind": str(row.get("kind") or "").strip()[:80],
                       "audience": audience}
    missing = allowed - set(result)
    for pid in sorted(missing - seen_ids):
        rejected.append({"id": pid, "reason": "missing ids", "text": ""})
    return result, rejected, missing


def _parse_batch(raw: str, allowed: set[int], brands: dict[int, str] | None = None) -> dict[int, dict]:
    return _parse_batch_detailed(raw, allowed, brands)[0]


def _make_prompt(products) -> str:
    rows = [[p.id, p.name[:180], p.brand[:80], p.path[:180]] for p in products]
    return ("For each supplied catalogue product create compact search expansions. Return only a JSON array; "
            "each row must be [id, kind, aliases], where aliases is up to 6 short Arabic or English phrases "
            "joined by |. Preserve meaning; do not add facts or categories.\nProducts=" +
            json.dumps(rows, ensure_ascii=False, separators=(",", ":")))


def _synthetic_reply(products) -> str:
    return json.dumps([[p.id, "منتج", f"{p.name[:40]}|{p.name[:24]} عربي"] for p in products],
                      ensure_ascii=False, separators=(",", ":"))


def _redact(text: str) -> str:
    text = re.sub(r"gsk_[A-Za-z0-9_-]+", "[REDACTED]", str(text))
    key = config.get_groq_key()
    if key:
        text = text.replace(key, "[REDACTED]")
    return text[:300]


def _record_rejections(path: Path, case_id, records: list[dict]) -> None:
    if not records:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        for record in records:
            row = {"id": record.get("id"), "reason": record.get("reason"),
                   "text": _redact(record.get("text", ""))}
            if case_id is not None:
                row["batch"] = case_id
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def _expand_batches(targets, current: dict, llm, output_path: Path, rejection_path: Path,
                    pause: float = 0, sleep=time.sleep, *, max_tokens: int = MAX_TOKENS):
    """Expand in small batches, preserving valid rows and retrying missing ids once."""
    pending = set(current.get("__meta__", {}).get("pending_ids", []))
    target_ids = {p.id for p in targets}
    completed = sum(pid not in pending for pid in target_ids)
    consecutive_empty = 0
    last_reason = ""
    source = {p.id: p for p in targets}
    for offset in range(0, len(targets), BATCH_SIZE):
        batch = targets[offset:offset + BATCH_SIZE]
        accepted_this_batch: dict[int, dict] = {}
        batch_label = f"{offset + 1}-{offset + len(batch)}"
        work = [batch]
        try:
            for work_batch in work:
                prompt = _make_prompt(work_batch)
                reply = llm.chat([{"role": "user", "content": prompt}], None,
                                 max_tokens=max_tokens, reasoning_effort="low")
                brands = {p.id: p.brand for p in work_batch}
                accepted, rejected, missing = _parse_batch_detailed(
                    reply.get("content", ""), {p.id for p in work_batch}, brands)
                _record_rejections(rejection_path, batch_label, rejected)
                if rejected:
                    last_reason = rejected[-1]["reason"]
                accepted_this_batch.update(accepted)
                pending.difference_update(accepted)
                _commit_expansions(current, accepted, source)
                current.setdefault("__meta__", {})["pending_ids"] = sorted(pending)
                _save(output_path, current)
                retry_targets = [p for p in work_batch if p.id in missing]
                # Every rejected/missing product gets only one retry, split smaller.
                for retry_offset in range(0, len(retry_targets), RETRY_BATCH_SIZE):
                    retry_batch = retry_targets[retry_offset:retry_offset + RETRY_BATCH_SIZE]
                    retry_prompt = _make_prompt(retry_batch)
                    retry_reply = llm.chat([{"role": "user", "content": retry_prompt}], None,
                                           max_tokens=max_tokens, reasoning_effort="low")
                    retried, retry_rejected, _ = _parse_batch_detailed(
                        retry_reply.get("content", ""), {p.id for p in retry_batch},
                        {p.id: p.brand for p in retry_batch})
                    _record_rejections(rejection_path, batch_label, retry_rejected)
                    if retry_rejected:
                        last_reason = retry_rejected[-1]["reason"]
                    accepted_this_batch.update(retried)
                    pending.difference_update(retried)
                    _commit_expansions(current, retried, source)
                    current.setdefault("__meta__", {})["pending_ids"] = sorted(pending)
                    _save(output_path, current)
        except RateLimited as exc:
            current.setdefault("__meta__", {})["pending_ids"] = sorted(pending)
            _save(output_path, current)
            return {"paused": True, "stopped_early": False, "accepted": completed,
                    "last_reason": f"rate limited ({exc.retry_after:.0f}s)"}
        except LLMError as exc:
            current.setdefault("__meta__", {})["pending_ids"] = sorted(pending)
            _save(output_path, current)
            reason = _redact(str(exc)) or type(exc).__name__
            return {"paused": True, "stopped_early": False, "accepted": completed,
                    "last_reason": reason[:180]}
        completed += len(accepted_this_batch)
        print(f"saved {completed}/{len(targets)} products ({len(accepted_this_batch)}/{len(batch)} rows accepted)")
        if not accepted_this_batch:
            consecutive_empty += 1
        else:
            consecutive_empty = 0
        if consecutive_empty >= 3:
            print(f"Aborting after 3 consecutive batches with 0 accepted rows; last rejection: {last_reason or 'unknown'}")
            return {"paused": False, "stopped_early": True, "accepted": completed,
                    "last_reason": last_reason or "unknown"}
        if offset + BATCH_SIZE < len(targets) and pause > 0:
            sleep(pause)
    return {"paused": False, "stopped_early": False, "accepted": completed,
            "last_reason": last_reason}


def _commit_expansions(current: dict, accepted: dict[int, dict], source: dict[int, object]) -> None:
    for pid, expanded in accepted.items():
        current[str(pid)] = {"source_hash": expansion_source_hash(source[pid]), **expanded}


def _sample_aliases(products, entries: dict, count: int, seed: int | None = None) -> None:
    rng = random.Random(seed)
    rows = [p for p in products if p.id is not None and isinstance(entries.get(str(p.id)), dict)
            and entries[str(p.id)].get("aliases")]
    selected = rng.sample(rows, min(max(0, count), len(rows)))
    print(f"Alias review sample: {len(selected)} of {len(rows)} cached products")
    for p in selected:
        print(json.dumps({"id": p.id, "name": p.name, "aliases": entries[str(p.id)].get("aliases", [])},
                         ensure_ascii=False))


def _log_unrelated_aliases(products, entries: dict, threshold: float = .18) -> None:
    pairs = [(p, alias) for p in products if p.id is not None
             for alias in (entries.get(str(p.id), {}).get("aliases", []) if isinstance(entries.get(str(p.id)), dict) else [])]
    if not pairs:
        return
    try:
        if config.EMBEDDER == "fastembed":
            from fastembed import TextEmbedding
            model = TextEmbedding(model_name=DEFAULT_EMBEDDING_MODEL, threads=2)
            vectors = list(model.embed([f"passage: {p.name}" for p, _ in pairs] +
                                       [f"passage: {alias}" for _, alias in pairs]))
        else:
            from sentence_transformers import SentenceTransformer
            model = SentenceTransformer(DEFAULT_EMBEDDING_MODEL, device="cpu")
            vectors = model.encode([p.name for p, _ in pairs] + [alias for _, alias in pairs],
                                   normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False)
        half = len(pairs)
        import numpy as np
        left = np.asarray(vectors[:half], dtype=np.float32)
        right = np.asarray(vectors[half:], dtype=np.float32)
        left /= np.maximum(np.linalg.norm(left, axis=1, keepdims=True), 1e-12)
        right /= np.maximum(np.linalg.norm(right, axis=1, keepdims=True), 1e-12)
        for (product, alias), score in zip(pairs, (left * right).sum(axis=1)):
            if float(score) < threshold:
                logging.getLogger("tix.expand").warning(
                    "review unrelated alias id=%s similarity=%.3f alias=%r", product.id, score, alias)
    except Exception as exc:
        logging.getLogger("tix.expand").warning("offline alias similarity review unavailable (%s)", type(exc).__name__)


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="Build missing search aliases in resumable batches of 8")
    parser.add_argument("--pause", type=float, default=20, help="Seconds between model requests")
    parser.add_argument("--yes", action="store_true", help="Confirm estimated token use and provider requests")
    parser.add_argument("--output", type=Path, default=EXPANSIONS)
    parser.add_argument("--fixture", type=Path, help="Offline snapshot JSON (for testing only; no API expansion run)")
    parser.add_argument("--only-missing", action="store_true", help="Process only products whose hash is not already cached")
    parser.add_argument("--limit", type=int, help="Process at most N target products in this invocation")
    parser.add_argument("--sample", type=int, help="Print N random cached product names and aliases for human review")
    parser.add_argument("--seed", type=int, default=None, help="Optional repeatable sample seed")
    parser.add_argument("--dry-run", action="store_true", help="Print and parse a synthetic first-batch exchange; no provider call")
    parser.add_argument("--max-tokens", type=int, default=MAX_TOKENS,
                        help=f"Generation token budget (minimum {MAX_TOKENS})")
    parser.add_argument("--rejections", type=Path, default=REJECTIONS,
                        help="JSONL path for rejected batch/row diagnostics")
    args = parser.parse_args()
    if args.fixture:
        rows = json.loads(args.fixture.read_text(encoding="utf-8"))
        from tix.schemas import Product
        products = []
        for row in rows:
            parts = [x.strip() for x in row.get("category_path", "").split(">") if x.strip()]
            products.append(Product.from_raw({"id": row["id"], "name": row["name"], "price": row.get("price"),
                "brand": row.get("brand"), "category": parts[0] if parts else "",
                "subcategory": parts[1] if len(parts) > 1 else "", "subsubcategory": parts[2:]}))
    else:
        catalog = Catalog(TixClient())
        if not catalog.load():
            raise SystemExit("Could not load catalogue snapshot; no expansions requested.")
        products = catalog.products
    current = _load(args.output)
    meta = current.get("__meta__") if isinstance(current.get("__meta__"), dict) else {}
    pending_ids = {int(pid) for pid in meta.get("pending_ids", []) if str(pid).isdigit()}
    valid_ids = {p.id for p in products if p.id is not None and isinstance(current.get(str(p.id)), dict)
                 and current[str(p.id)].get("source_hash") == expansion_source_hash(p)}
    if pending_ids:
        targets = [p for p in products if p.id in pending_ids]
        print(f"Resuming {len(targets)} products left in the interrupted run.")
    elif args.only_missing:
        targets = [p for p in products if p.id is not None and p.id not in valid_ids]
    else:
        targets = [p for p in products if p.id is not None]
    if args.limit is not None:
        if args.limit < 1:
            raise SystemExit("--limit must be at least 1")
        targets = targets[:args.limit]
    max_tokens = max(MAX_TOKENS, args.max_tokens)
    first_batch = targets[:BATCH_SIZE]
    prompt = _make_prompt(first_batch)
    estimated_input_tokens = max(1, (len(prompt) + 3) // 4)
    estimated_tokens = estimated_input_tokens + max_tokens  # reserves room for hidden reasoning and visible JSON
    batches = (len(targets) + BATCH_SIZE - 1) // BATCH_SIZE
    print(f"products={len(products)} target={len(targets)} already_cached={len(valid_ids)} batches={batches} "
          f"estimated_input_tokens~{estimated_input_tokens} max_tokens={max_tokens} "
          f"reasoning_and_output_allowance={max_tokens} estimated_request_tokens~{estimated_tokens}")
    if args.dry_run:
        if not first_batch:
            print("Dry run: no target products; no prompt to build.")
            return
        print("Dry-run prompt (first batch):")
        print(prompt)
        synthetic = _synthetic_reply(first_batch)
        accepted, rejected, missing = _parse_batch_detailed(
            synthetic, {p.id for p in first_batch}, {p.id: p.brand for p in first_batch})
        print("Synthetic reply:")
        print(synthetic)
        print(f"Parser result: accepted={len(accepted)}/{len(first_batch)} missing={sorted(missing)} "
              f"rejections={len(rejected)}")
        if rejected:
            print("Parser rejection reasons:", ", ".join(row["reason"] for row in rejected))
        return
    if args.sample is not None:
        _sample_aliases(products, current, args.sample, args.seed)
        if not args.yes:
            print("Sample only; no provider call made.")
            return
    if not args.yes:
        print("Not started. Review the estimate, then rerun with --yes to allow Groq requests.")
        return
    if not targets:
        print("Expansion cache is current.")
        return
    current.setdefault("__meta__", {})
    current["__meta__"]["stub"] = False
    if not pending_ids:
        current["__meta__"]["pending_ids"] = [p.id for p in targets]
    else:
        available_ids = {p.id for p in products if p.id is not None}
        current["__meta__"]["pending_ids"] = sorted(pending_ids & available_ids)
    _save(args.output, current)
    cheap_model = config.GROQ_MODELS[-1] if config.GROQ_MODELS else "openai/gpt-oss-20b"
    llm = GroqLLM(models=[cheap_model])
    result = _expand_batches(targets, current, llm, args.output, args.rejections,
                             pause=args.pause, max_tokens=max_tokens)
    if result["paused"]:
        print(f"Paused with {len(current['__meta__'].get('pending_ids', []))} products pending; "
              f"reason={result['last_reason']}. Run again to resume.")
        return
    if not current["__meta__"]["pending_ids"]:
        current["__meta__"].pop("pending_ids", None)
        _save(args.output, current)
        _log_unrelated_aliases(products, current)
    if args.sample is not None:
        _sample_aliases(products, current, args.sample, args.seed)


if __name__ == "__main__":
    logging.basicConfig(level=logging.WARNING)
    main()
