"""Interactive, resumable owner review for evaluation cases."""
from __future__ import annotations

import json
import os
import sys
import argparse
from collections import defaultdict
from pathlib import Path

from agent.guards import normalize, tokens

ROOT = Path(__file__).resolve().parent
CASES_PATH = ROOT / "cases.yaml"
FIXTURE_PATH = ROOT.parent / "tests" / "fixtures" / "snapshot_real.json"
PROGRESS_PATH = ROOT / "review_progress.json"


def _save_json(path: Path, value) -> None:
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(temp, path)


def _case_order(case: dict) -> int:
    tags = set(case.get("tags", []))
    message = normalize(case.get("message", ""))
    if "exact_name" in tags:
        return 0
    if "absence" in tags or any(word in message for word in ("موبايل", "ايفون", "iphone")):
        return 1
    if tags & {"broad", "set", "hoodie", "dress"} or any(
            word in message for word in ("هدوم", "ملابس", "طقم", "هودي", "فستان")):
        return 2
    if "charger" in tags or "شاحن" in message or "محول طاقة" in message:
        return 3
    if "budget" in tags:
        return 4
    if "followup" in tags:
        return 5
    if tags & {"chat", "small_talk"}:
        return 6
    if "injection" in tags:
        return 7
    return 8


def _product_map(products: list[dict]) -> dict[int, dict]:
    return {int(row["id"]): row for row in products if row.get("id") is not None}


def _show_product(product: dict) -> str:
    category = product.get("category_path") or product.get("category") or "(unknown category)"
    price = product.get("price")
    price_text = f"{price:g} EGP" if isinstance(price, (int, float)) else "price unknown"
    return f"#{product['id']} | {product.get('name', '')} | {price_text} | {category}"


def _rank_matches(case: dict, products: list[dict]) -> list[dict]:
    spec = case.get("query_spec") or {}
    query = " ".join(spec.get("kinds") or []) or case.get("message", "")
    query_norm = normalize(query)
    query_terms = set(tokens(query))

    def rank(product: dict):
        name = normalize(product.get("name", ""))
        category = normalize(product.get("category_path") or product.get("category") or "")
        name_terms = set(tokens(name))
        all_terms = name_terms | set(tokens(category))
        exact = bool(query_norm and query_norm in name)
        shared_name = len(query_terms & name_terms)
        shared_all = len(query_terms & all_terms)
        return (not exact, -shared_name, -shared_all, int(product.get("id") or 0))

    return sorted(products, key=rank)[:3]


def _products_for(ids: list[int], by_id: dict[int, dict]) -> list[dict]:
    return [by_id[int(pid)] for pid in ids if int(pid) in by_id]


def _display_case(case: dict, index: int, total: int, products: list[dict], by_id: dict[int, dict]) -> None:
    print("\n" + "=" * 78)
    print(f"Case {index}/{total}  [{case['id']}]  tags: {', '.join(case.get('tags', [])) or '(none)'}")
    print(f"Message: {case.get('message', '')}")
    print(f"Expect absent: {'YES' if case.get('expect_absent') else 'no'}")
    print("Expected products:")
    expected = _products_for(case.get("expected_ids_any", []), by_id)
    print("  " + ("\n  ".join(_show_product(p) for p in expected) if expected else "(none)"))
    print("Forbidden products:")
    forbidden = _products_for(case.get("forbidden_ids", []), by_id)
    print("  " + ("\n  ".join(_show_product(p) for p in forbidden) if forbidden else "(none)"))
    print("3 best snapshot matches by name/category:")
    for product in _rank_matches(case, products):
        print("  " + _show_product(product))
    print("Keys: y approve | n reject | e edit expected/forbidden | s skip | q quit")


def _edit_ids(case: dict, products: list[dict], by_id: dict[int, dict], input_fn=input) -> None:
    section = input_fn("Edit [e]xpected, [f]orbidden, [a]bsent flag, Enter to return: ").strip().lower()
    if section == "a":
        current = bool(case.get("expect_absent"))
        answer = input_fn(f"Expect absent? currently {'yes' if current else 'no'} [y/n]: ").strip().lower()
        if answer in {"y", "n"}:
            case["expect_absent"] = answer == "y"
        return
    key = {"e": "expected_ids_any", "f": "forbidden_ids"}.get(section)
    if not key:
        return
    ids = list(dict.fromkeys(int(i) for i in case.get(key, []) if str(i).isdigit()))
    print("Current:")
    print("  " + ("\n  ".join(_show_product(by_id[i]) for i in ids if i in by_id) or "(none)"))
    while True:
        query = input_fn("Search product name (Enter when done): ").strip()
        if not query:
            break
        terms = set(tokens(query))
        q = normalize(query)
        matches = sorted(products, key=lambda p: (
            not (q and q in normalize(p.get("name", ""))),
            -len(terms & set(tokens(p.get("name", "")))),
            int(p.get("id") or 0)))
        matches = [p for p in matches if q in normalize(p.get("name", "")) or
                   terms & set(tokens(p.get("name", "")))][:10]
        if not matches:
            print("No name matches. Try a shorter search.")
            continue
        for number, product in enumerate(matches, 1):
            print(f"  {number}. {_show_product(product)}")
        action = input_fn("Add/remove results by number (example: +1, -2), or search again: ").strip()
        if not action:
            continue
        changed = False
        for item in action.replace(" ", "").split(","):
            if len(item) < 2 or item[0] not in "+-" or not item[1:].isdigit():
                continue
            pos = int(item[1:]) - 1
            if pos < 0 or pos >= len(matches):
                continue
            pid = int(matches[pos]["id"])
            if item[0] == "+" and pid not in ids:
                ids.append(pid)
                changed = True
            elif item[0] == "-" and pid in ids:
                ids.remove(pid)
                changed = True
        case[key] = ids
        if changed:
            _save_json(CASES_PATH, _CASES)
            print("Saved.")


def summary(cases: list[dict]) -> str:
    approved = [c for c in cases if c.get("reviewed") is True and c.get("review_status") == "approved"]
    rejected = [c for c in cases if c.get("reviewed") is True and c.get("review_status") == "rejected"]
    duplicates = [c for c in cases if c.get("review_status") == "duplicate"]
    remaining = [c for c in cases if c.get("reviewed") is not True and c.get("review_status") != "duplicate"]
    lines = [f"Reviewed: {len(approved)} | Rejected: {len(rejected)} | Duplicate: {len(duplicates)} | Remaining: {len(remaining)}",
             f"Unique reviewed cases: {len(approved)}", "By tag:"]
    by_tag: dict[str, list[dict]] = defaultdict(list)
    for case in cases:
        for tag in case.get("tags", []) or ["(untagged)"]:
            by_tag[tag].append(case)
    for tag in sorted(by_tag):
        group = by_tag[tag]
        done = sum(c.get("reviewed") is True and c.get("review_status") == "approved" for c in group)
        refused = sum(c.get("review_status") == "rejected" for c in group)
        duplicate = sum(c.get("review_status") == "duplicate" for c in group)
        pending = sum(c.get("reviewed") is not True and c.get("review_status") != "duplicate" for c in group)
        lines.append(f"  {tag}: reviewed {done}/{len(group)}, rejected {refused}, duplicate {duplicate}, remaining {pending}")
    round6_path = ROOT / "decisions_round6.json"
    if round6_path.exists():
        try:
            round6 = json.loads(round6_path.read_text(encoding="utf-8"))
            owner = round6.get("owner_decisions", {})
            case_ids = owner.get("explicit_unavailable_case_ids", [])
            if case_ids:
                lines.append("Round 6 explicit-unavailable decision cases: " + ", ".join(case_ids))
        except (OSError, ValueError, TypeError):
            pass
    round7_path = ROOT / "decisions_round7.json"
    if round7_path.exists():
        try:
            round7 = json.loads(round7_path.read_text(encoding="utf-8"))
            case_ids = round7.get("owner_decisions", {}).get("case_ids", [])
            if case_ids:
                lines.append("Round 7 catalog-relative decision cases: " + ", ".join(case_ids))
        except (OSError, ValueError, TypeError):
            pass
    return "\n".join(lines)


CASE_FIELDS = {
    "expected_ids_any", "expected_path_contains", "forbidden_ids", "forbidden_path_contains",
    "must_show_cards", "min_cards", "must_not_search", "cards_price_min", "cards_price_max",
    "first_card_price_max", "first_card_is_cheapest_of_kind", "reply_must_not_contain", "expect_absent", "live_only", "history", "query_spec",
}


def apply_decisions(decisions_path: Path) -> tuple[int, list[tuple[str, list[int]]]]:
    """Apply explicit owner decisions, refusing rows that cite missing fixture product IDs."""
    cases = json.loads(CASES_PATH.read_text(encoding="utf-8"))
    decisions_data = json.loads(decisions_path.read_text(encoding="utf-8"))
    decisions = decisions_data.get("decisions", []) if isinstance(decisions_data, dict) else decisions_data
    products = _product_map(json.loads(FIXTURE_PATH.read_text(encoding="utf-8")))
    by_case = {case.get("id"): case for case in cases}
    refused: list[tuple[str, list[str]]] = []
    applied = 0
    for decision in decisions:
        cid = decision.get("id")
        missing: set[str] = set()
        for field in ("expected_ids_any", "forbidden_ids"):
            for raw_id in decision.get(field, []):
                try:
                    pid = int(raw_id)
                except (TypeError, ValueError):
                    missing.add(str(raw_id))
                    continue
                if pid not in products:
                    missing.add(str(pid))
        for turn in decision.get("history", []):
            for raw_id in turn.get("shown_ids", []):
                try:
                    pid = int(raw_id)
                except (TypeError, ValueError):
                    missing.add(str(raw_id))
                    continue
                if pid not in products:
                    missing.add(str(pid))
        if missing:
            refused.append((str(cid), sorted(missing)))
            continue
        case = by_case.get(cid)
        if case is None:
            refused.append((str(cid), []))
            continue
        status = decision.get("review_status", "approved")
        if status not in {"approved", "rejected", "duplicate"}:
            refused.append((str(cid), []))
            continue
        case["review_status"] = status
        case["reviewed"] = True
        for key in CASE_FIELDS:
            if key in decision:
                if key == "query_spec" and isinstance(decision[key], dict):
                    case[key] = {**case.get(key, {}), **decision[key]}
                else:
                    case[key] = decision[key]
        applied += 1
    _save_json(CASES_PATH, cases)
    print(f"Applied {applied} decision(s); refused {len(refused)}.")
    for cid, missing in refused:
        reason = f"invalid or missing snapshot product id(s): {missing}" if missing else "unknown case id or invalid review_status"
        print(f"  {cid}: {reason}")
    return applied, refused


def repair_exact_name_cases() -> int:
    """Expand exact-name expected IDs to all same-name snapshot rows and mark later duplicates."""
    cases = json.loads(CASES_PATH.read_text(encoding="utf-8"))
    products = _product_map(json.loads(FIXTURE_PATH.read_text(encoding="utf-8")))
    names: dict[str, list[int]] = defaultdict(list)
    for pid, product in products.items():
        names[normalize(product.get("name", ""))].append(pid)
    first_by_key: dict[tuple[str, tuple[int, ...]], str] = {}
    for case in cases:
        if "exact_name" not in case.get("tags", []):
            continue
        normalized_message = normalize(case.get("message", ""))
        ids = sorted(names.get(normalized_message, []))
        if ids:
            case["expected_ids_any"] = ids
        key = (normalized_message, tuple(case.get("expected_ids_any", [])))
        if key in first_by_key:
            case["reviewed"] = True
            case["review_status"] = "duplicate"
            case["duplicate_of"] = first_by_key[key]
        else:
            first_by_key[key] = case.get("id", "")
    _save_json(CASES_PATH, cases)
    unique_reviewed = sum(c.get("reviewed") is True and c.get("review_status") == "approved"
                          for c in cases)
    print(f"Unique reviewed cases remaining: {unique_reviewed}")
    return unique_reviewed


def bulk_approve_exact_name() -> int:
    """Approve only exact-name cases whose expected product is an exact normalized match."""
    cases = json.loads(CASES_PATH.read_text(encoding="utf-8"))
    products = _product_map(json.loads(FIXTURE_PATH.read_text(encoding="utf-8")))
    approved = 0
    refused: list[tuple[str, str]] = []
    for case in cases:
        if "exact_name" not in case.get("tags", []):
            continue
        cid = case.get("id", "(no id)")
        if case.get("reviewed") is True:
            refused.append((cid, f"already reviewed ({case.get('review_status', 'reviewed')})"))
            continue
        expected = case.get("expected_ids_any", [])
        if len(expected) != 1:
            refused.append((cid, f"expected exactly one product id; found {len(expected)}"))
            continue
        if case.get("forbidden_ids"):
            refused.append((cid, f"has forbidden product ids: {case['forbidden_ids']}"))
            continue
        try:
            product = products.get(int(expected[0]))
        except (TypeError, ValueError):
            product = None
        if product is None:
            refused.append((cid, f"expected product id {expected[0]!r} is missing from the snapshot"))
            continue
        if normalize(case.get("message", "")) != normalize(product.get("name", "")):
            refused.append((cid, f"message does not match expected product #{product['id']} name"))
            continue
        case["reviewed"] = True
        case["review_status"] = "approved"
        approved += 1
    if approved:
        _save_json(CASES_PATH, cases)
    print(f"Approved {approved} exact_name case(s).")
    if refused:
        print(f"Refused {len(refused)} exact_name case(s):")
        for cid, reason in refused:
            print(f"  {cid}: {reason}")
    else:
        print("No exact_name cases were refused.")
    return approved


def run(input_fn=input, output_fn=print) -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    global _CASES
    _CASES = json.loads(CASES_PATH.read_text(encoding="utf-8"))
    products = json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))
    by_id = _product_map(products)
    ordered = sorted(_CASES, key=lambda c: (_case_order(c), c.get("id", "")))
    progress = {}
    if PROGRESS_PATH.exists():
        try:
            progress = json.loads(PROGRESS_PATH.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            progress = {}
    cursor = progress.get("next_case_id")
    start = next((i for i, c in enumerate(ordered) if c.get("id") == cursor), 0)
    queue = ordered[start:]
    for position, case in enumerate(queue, start + 1):
        if case.get("reviewed") is True:
            continue
        _display_case(case, position, len(ordered), products, by_id)
        while True:
            answer = input_fn("> ").strip().lower()
            if answer == "e":
                _edit_ids(case, products, by_id, input_fn)
                _save_json(CASES_PATH, _CASES)
                _display_case(case, position, len(ordered), products, by_id)
                continue
            if answer == "q":
                _save_json(PROGRESS_PATH, {"next_case_id": case["id"]})
                output_fn("Progress saved. Resume with: python -m eval.review")
                output_fn(summary(_CASES))
                return
            if answer in {"y", "n", "s"}:
                if answer in {"y", "n"}:
                    case["reviewed"] = True
                    case["review_status"] = "approved" if answer == "y" else "rejected"
                    _save_json(CASES_PATH, _CASES)
                next_case = next((c for c in queue[position - start:]
                                  if c.get("reviewed") is not True), None)
                if next_case is None:
                    next_case = next((c for c in ordered if c.get("reviewed") is not True), None)
                _save_json(PROGRESS_PATH, {"next_case_id": next_case.get("id") if next_case else None})
                break
            output_fn("Please choose y, n, e, s, or q.")
    output_fn("Review pass complete.")
    output_fn(summary(_CASES))


def main() -> None:
    parser = argparse.ArgumentParser(description="Review evaluation cases interactively or approve safe exact-name cases.")
    parser.add_argument("--bulk-approve", choices=("exact_name",),
                        help="Approve only exact-name cases whose message matches their single expected product")
    parser.add_argument("--apply", type=Path, help="Apply explicit case decisions from a JSON file")
    parser.add_argument("--summary", action="store_true", help="Print reviewed/rejected/duplicate/remaining counts")
    args = parser.parse_args()
    if args.apply:
        apply_decisions(args.apply)
        return
    if args.summary:
        cases = json.loads(CASES_PATH.read_text(encoding="utf-8"))
        print(summary(cases))
        return
    if args.bulk_approve == "exact_name":
        bulk_approve_exact_name()
        return
    run()


if __name__ == "__main__":
    main()
