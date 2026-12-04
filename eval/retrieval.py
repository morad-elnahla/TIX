"""Offline retrieval evaluation; never constructs or calls an LLM."""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
import threading
from pathlib import Path

import psutil
from agent.guards import normalize
from agent.retrieve import retrieve_pool, relevance_window
from tests.fakes import FakeClient
from tix.catalog import Catalog
from tix.index import CatalogIndex, DEFAULT_EMBEDDING_MODEL, _EXPANSIONS_PATH

ROOT = Path(__file__).resolve().parent
FIXTURE = ROOT.parent / "tests" / "fixtures" / "snapshot_real.json"
CASES = ROOT / "cases.yaml"
CASSETTES = ROOT / "cassettes"
COMPARE_MODELS = (DEFAULT_EMBEDDING_MODEL, "intfloat/multilingual-e5-small", "BAAI/bge-m3")


def _cases(cassette: str | None) -> list[dict]:
    cases = json.loads(CASES.read_text(encoding="utf-8"))
    cases = [c for c in cases if c.get("reviewed") is True and
             c.get("review_status", "approved") == "approved" and not c.get("live_only")]
    if not cassette:
        return cases
    files = sorted(CASSETTES.glob("understand_*.jsonl"))
    if cassette == "latest":
        cassette_path = files[-1] if files else None
    else:
        cassette_path = CASSETTES / cassette
        if not cassette_path.exists():
            cassette_path = CASSETTES / f"understand_{cassette}.jsonl"
    specs = {}
    if cassette_path and cassette_path.exists():
        for line in cassette_path.read_text(encoding="utf-8").splitlines():
            try:
                row = json.loads(line)
            except ValueError:
                continue
            if row.get("id") and isinstance(row.get("query_spec"), dict):
                specs[row["id"]] = row["query_spec"]
    for case in cases:
        case["_cassette_spec_used"] = False
        if case["id"] in specs:
            case["query_spec"] = specs[case["id"]]
            case["_cassette_spec_used"] = True
    fallback_ids = [c["id"] for c in cases if not c["_cassette_spec_used"]]
    captured_count = sum(c["_cassette_spec_used"] for c in cases)
    print(f"Cassette: {cassette_path.name if cassette_path else 'none'}; "
          f"used {captured_count} captured specs, "
          f"hand-written specs fill missing cases: {fallback_ids}")
    if captured_count < 60:
        print(f"DIRECTIONAL ONLY: {captured_count} captured specs is fewer than 60.")
    return cases


def _history_ids(case: dict) -> set[int]:
    return {int(pid) for turn in case.get("history", []) if turn.get("role") == "assistant"
            for pid in turn.get("shown_ids", []) if str(pid).isdigit()}


def _expansion_status(path: str | Path | None) -> tuple[str, str]:
    if path is None or path is False:
        return "missing", "(disabled)"
    source = Path(path)
    if not source.exists():
        return "missing", str(source)
    try:
        payload = json.loads(source.read_text(encoding="utf-8"))
        meta = payload.get("__meta__", {}) if isinstance(payload, dict) else {}
        valid_rows = any(str(key).isdigit() and isinstance(value, dict) and
                         isinstance(value.get("source_hash"), str) and isinstance(value.get("aliases"), list)
                         for key, value in payload.items()) if isinstance(payload, dict) else False
        status = "stub" if isinstance(meta, dict) and meta.get("stub") is True else (
            "real" if valid_rows else "unverified")
        return status, str(source)
    except (OSError, ValueError, TypeError):
        return "unverified", str(source)


def _cassette_gate(recall5: float | None, recall20: float | None, count: int,
                  expansion_status: str) -> str:
    if expansion_status == "stub":
        return "FAIL (stub expansions)"
    if expansion_status != "real":
        return "FAIL (expansions missing/unverified)"
    passed = count > 0 and recall5 is not None and recall20 is not None and recall5 >= .90 and recall20 >= .95
    return "PASS" if passed else "FAIL"


class _PeakRSS:
    def __init__(self):
        self.process = psutil.Process(os.getpid())
        self.peak = self.process.memory_info().rss
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self._sample, daemon=True)

    def _sample(self):
        while not self.stop.wait(.02):
            self.peak = max(self.peak, self.process.memory_info().rss)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *_):
        self.stop.set()
        self.thread.join()
        self.peak = max(self.peak, self.process.memory_info().rss)


def run(model: str = DEFAULT_EMBEDDING_MODEL, cassette: str | None = None,
        embedder: str | None = None, expansions_path: str | Path | bool = False) -> dict:
    cases = _cases(cassette)
    client = FakeClient.from_real_fixture(FIXTURE)
    catalog = Catalog(client)
    if not catalog.load():
        raise RuntimeError("fixture catalogue failed to load")
    memory_before = psutil.Process(os.getpid()).memory_info().rss
    build_started = time.perf_counter()
    active_expansion_path = (Path(expansions_path) if expansions_path not in (None, False)
                             else (_EXPANSIONS_PATH if expansions_path is None else None))
    expansion_status, expansion_label = _expansion_status(active_expansion_path)
    print(f"Expansion file: {expansion_label}; status={expansion_status}")
    with _PeakRSS() as rss:
        index = CatalogIndex.build_cached(catalog.products, catalog.version, embedding_model=model,
                                          embedder=embedder, expansions_path=expansions_path)
    build_ms = round((time.perf_counter() - build_started) * 1000, 2)
    process = psutil.Process(os.getpid())
    steady_rss_mb = round(process.memory_info().rss / (1024 * 1024), 2)
    peak_rss_mb = round(rss.peak / (1024 * 1024), 2)
    memory_mb = round((rss.peak - memory_before) / (1024 * 1024), 2)
    info = index.retriever_info()
    print("Retriever:", json.dumps(info, ensure_ascii=False))
    if not info["embedding_active"] and info.get("embedder") != "none":
        raise RuntimeError(f"embedding model is not active: {model}")

    warm_started = time.perf_counter()
    for query in ("tix warmup one", "tix warmup two", "tix warmup three"):
        index.retrieve_rrf(query, [query], limit=1)
    retrieval_warmup_ms = round((time.perf_counter() - warm_started) * 1000, 3)
    print(f"Retrieval query warm-up: {retrieval_warmup_ms:.1f} ms (3 dummy queries)")
    warmup_breakdown = {**index.build_stage_timings, "dummy_queries_ms": retrieval_warmup_ms}
    print("Warm-up breakdown:", json.dumps(warmup_breakdown, ensure_ascii=False))

    product_by_id = {p.id: p for p in catalog.products if p.id is not None}
    eligible = [c for c in cases if c.get("expected_ids_any") or c.get("expected_path_contains")]
    cassette_eligible = [c for c in eligible if c.get("_cassette_spec_used")]
    recall5 = recall20 = forbidden5 = forbidden20 = 0
    query_times = []
    stage_times: dict[str, list[float]] = {
        "query_embedding_ms": [], "per_query_scoring_ms": [], "fusion_ms": [],
        "diversify_ms": [], "followup_filter_sort_ms": [],
    }
    details = []
    cassette_query_times = []
    retrieval_cases = [c for c in cases if c in eligible or c.get("all_cards_discounted")]
    for case in retrieval_cases:
        spec = case.get("query_spec") or {}
        query = " ".join(str(k) for k in spec.get("kinds", []) if str(k).strip())
        raw_query = case.get("message", "")
        previous_user = [turn.get("content", "") for turn in case.get("history", [])
                         if turn.get("role") == "user"]
        if previous_user and any(turn.get("role") == "assistant" and turn.get("shown_ids")
                                 for turn in case.get("history", [])):
            raw_query = previous_user[-1]
        is_followup = bool(previous_user and any(turn.get("role") == "assistant" and turn.get("shown_ids")
                                                  for turn in case.get("history", [])))
        retrieval_kinds = ([raw_query] if is_followup else
                           [*spec.get("kinds", []), *([spec["audience"]]
                           if previous_user and spec.get("audience") else [])])
        cheapest_followup = is_followup and normalize(case.get("message", "")) in {
            normalize("الأرخص"), normalize("ارخص")}
        price_sort = cheapest_followup or spec.get("sort") in {
            "price_low", "price_asc", "cheapest", "price_high", "price_desc"}
        started = time.perf_counter()
        ranked = retrieve_pool(index, raw_query, retrieval_kinds, limit=40 if price_sort else 60,
                                    min_price=spec.get("min_price"), max_price=spec.get("max_price"),
                                    brand=spec.get("brand") or "",
                                    only_discounted=bool(spec.get("only_discounted", False)),
                                    audience=spec.get("audience") or "",
                                    hide_ids=_history_ids(case))
        retrieval_stages = getattr(index, "last_retrieval_stages", {})
        for key in ("query_embedding_ms", "per_query_scoring_ms", "fusion_ms"):
            stage_times[key].append(float(retrieval_stages.get(key, 0.0)))
        followup_started = time.perf_counter()
        diversify_started = time.perf_counter()
        ranked = relevance_window(ranked, sort_request=price_sort, limit=40 if price_sort else 20)
        stage_times["diversify_ms"].append((time.perf_counter() - diversify_started) * 1000)
        stage_times["followup_filter_sort_ms"].append((time.perf_counter() - followup_started) * 1000 -
                                                       stage_times["diversify_ms"][-1])
        query_times.append((time.perf_counter() - started) * 1000)
        if case.get("_cassette_spec_used"):
            cassette_query_times.append(query_times[-1])
        empty_discount_browse = not query and bool(spec.get("only_discounted"))
        if empty_discount_browse:
            # No query relevance exists for a catalogue-wide offers browse. Rank by the
            # real discount amount and label scores unavailable instead of fabricating 0.0.
            ranked = sorted(ranked, key=lambda row: (
                -((row[1].price_before or 0) - (row[1].price or 0)), row[1].price is None, row[1].price or 0))
        exact_key = normalize(case.get("message", ""))
        exact_products = [p for p in catalog.products if p.id is not None and
                          normalize(p.name) == exact_key] if exact_key else []
        if exact_products:
            exact_ids = {p.id for p in exact_products}
            ranked = [(1_000_000.0, p) for p in exact_products] + [row for row in ranked if row[1].id not in exact_ids]
            ranked = ranked[:20]
        ids = [p.id for _, p in ranked]
        expected_ids = {int(x) for x in case.get("expected_ids_any", [])}
        expected_paths = [normalize(x) for x in case.get("expected_path_contains", [])]

        def matches_expected(pid):
            if pid in expected_ids:
                return True
            product = product_by_id.get(pid)
            path = normalize(product.path) if product and product.path else ""
            return bool(path and any(part in path for part in expected_paths))

        hit5 = any(matches_expected(pid) for pid in ids[:5])
        hit20 = any(matches_expected(pid) for pid in ids)
        if case in eligible:
            recall5 += int(hit5)
            recall20 += int(hit20)
        forbidden_ids = {int(x) for x in case.get("forbidden_ids", [])}
        forbidden_paths = [normalize(x) for x in case.get("forbidden_path_contains", [])]
        def is_forbidden(pid):
            product = product_by_id.get(pid)
            return pid in forbidden_ids or bool(product and product.path and any(
                part in normalize(product.path) for part in forbidden_paths))
        bad5, bad20 = any(is_forbidden(pid) for pid in ids[:5]), any(is_forbidden(pid) for pid in ids)
        forbidden5 += int(bad5)
        forbidden20 += int(bad20)
        discounted_top5 = [bool(p.has_discount) for _, p in ranked[:5]]
        details.append({"id": case["id"], "message": case.get("message", ""), "query": query,
                        "cassette_spec_used": bool(case.get("_cassette_spec_used")),
                        "recall_at_5": hit5, "recall_at_20": hit20,
                        "forbidden_in_top5": bad5, "forbidden_in_top20": bad20,
                        "discounted_fraction_top5": (sum(discounted_top5) / len(discounted_top5)
                                                       if discounted_top5 else None),
                        "top20": [{"id": p.id, "name": p.name,
                                   "score": None if empty_discount_browse else round(float(score), 6)}
                                  for score, p in ranked]})
    n = len(eligible)
    cassette_n = len(cassette_eligible)
    cassette_hits5 = sum(next(row["recall_at_5"] for row in details if row["id"] == c["id"])
                         for c in cassette_eligible)
    cassette_hits20 = sum(next(row["recall_at_20"] for row in details if row["id"] == c["id"])
                          for c in cassette_eligible)
    followups = [row for row in details if row["id"] in {"hoodie-followup", "cheapest-followup"}]
    discounted_case = next((row for row in details if row["id"] == "seed-024"), None)
    cassette_gate = (cassette_hits5 / cassette_n >= .90 and cassette_hits20 / cassette_n >= .95
                     if cassette_n else False)
    gate = (_cassette_gate(cassette_hits5 / cassette_n if cassette_n else None,
                           cassette_hits20 / cassette_n if cassette_n else None,
                           cassette_n, expansion_status) if cassette else
            ("PASS" if n and recall20 / n >= .95 else "FAIL"))
    summary = {"model": model, "cases_with_expectations": n,
               "recall_at_5": recall5 / n if n else None,
               "recall_at_20": recall20 / n if n else None,
               "forbidden_in_top5_count_informational": forbidden5,
               "forbidden_in_top20_count_informational": forbidden20,
               "cassette_cases_with_expectations": cassette_n,
               "cassette_recall_at_5": cassette_hits5 / cassette_n if cassette_n else None,
               "cassette_recall_at_20": cassette_hits20 / cassette_n if cassette_n else None,
               "gate": gate, "expansions_status": expansion_status,
               "expansions_file": expansion_label,
               "index_build_ms": build_ms, "memory_delta_mb": memory_mb,
               "warmup_breakdown_ms": warmup_breakdown,
               "peak_rss_mb": peak_rss_mb, "steady_rss_mb": steady_rss_mb,
               "retrieval_warmup_ms": retrieval_warmup_ms,
               "query_latency_p50_ms": round(_percentile(query_times, .50), 3) if query_times else None,
               "query_latency_p95_ms": round(_percentile(query_times, .95), 3) if query_times else None,
               "cassette_retrieval_case_count": len(cassette_query_times),
               "cassette_query_latency_p50_ms": round(_percentile(cassette_query_times, .50), 3)
               if cassette_query_times else None,
               "cassette_query_latency_p95_ms": round(_percentile(cassette_query_times, .95), 3)
               if cassette_query_times else None,
               "retrieval_stage_p95_ms": {key: round(_percentile(values, .95), 3)
                                          for key, values in stage_times.items() if values},
               "discounted_top5_fraction_seed_024": discounted_case.get("discounted_fraction_top5") if discounted_case else None,
               "followups": followups, "retriever": info, "cases": details}
    report = {key: value for key, value in summary.items() if key != "cases"}
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print("METRICS_JSON " + json.dumps(report, ensure_ascii=False))
    failed = [row for row in details if not row["recall_at_20"] or row["forbidden_in_top5"]]
    if failed:
        print("Cases to inspect (forbidden counts are informational):")
        for row in failed:
            compact = {key: row[key] for key in ("id", "message", "query", "recall_at_5", "recall_at_20",
                                                   "forbidden_in_top5", "forbidden_in_top20")}
            compact["top5"] = [{key: candidate[key] for key in ("id", "name", "score")}
                                for candidate in row["top20"][:5]]
            print(json.dumps(compact, ensure_ascii=False))
    round11_ids = {"seed-005", "seed-007", "seed-012", "seed-013", "seed-014", "seed-015"}
    print("Round 11 focus cases (expected product names and retrieval rank):")
    for case in cases:
        if case["id"] not in round11_ids:
            continue
        detail = next((row for row in details if row["id"] == case["id"]), None)
        if detail is None:
            continue
        expected_ids = {int(pid) for pid in case.get("expected_ids_any", [])}
        ranks = {candidate["id"]: rank for rank, candidate in enumerate(detail["top20"], 1)}
        expected_products = [p for p in catalog.products if p.id in expected_ids]
        print(json.dumps({"id": case["id"], "message": case["message"],
                          "expected": [{"id": p.id, "name": p.name, "rank": ranks.get(p.id)}
                                       for p in expected_products],
                          "top5_names": [candidate["name"] for candidate in detail["top20"][:5]]},
                         ensure_ascii=False))
    return summary


def _percentile(values, q):
    if not values:
        return 0.0
    rows = sorted(values)
    return rows[min(len(rows) - 1, int((len(rows) - 1) * q + .999))]


def _percent(value):
    return "n/a" if value is None else f"{value * 100:.1f}%"


def _print_expansion_comparison(result: dict) -> None:
    baseline_path = ROOT / "baseline_retrieval_round12_no_expansions.json"
    without = None
    if result.get("expansions_status") == "missing":
        without = result
        try:
            baseline_path.write_text(json.dumps({
                "cassette_recall_at_5": result.get("cassette_recall_at_5"),
                "cassette_recall_at_20": result.get("cassette_recall_at_20"),
                "cassette_cases_with_expectations": result.get("cassette_cases_with_expectations"),
                "source": "Round 12, expansions disabled"
            }, ensure_ascii=False, indent=2), encoding="utf-8")
        except OSError:
            pass
    else:
        try:
            without = json.loads(baseline_path.read_text(encoding="utf-8"))
        except (OSError, ValueError, TypeError):
            without = None
    print("\nCassette expansion comparison:")
    print("| Config | Status | Recall@5 | Recall@20 | Captured cases |")
    print("|---|---|---:|---:|---:|")
    if without:
        print(f"| Without expansions | baseline | {_percent(without.get('cassette_recall_at_5'))} | "
              f"{_percent(without.get('cassette_recall_at_20'))} | {without.get('cassette_cases_with_expectations', 'n/a')} |")
    else:
        print("| Without expansions | unavailable | n/a | n/a | n/a |")
    if result.get("expansions_status") == "real":
        print(f"| Real expansions | {result.get('gate')} | {_percent(result.get('cassette_recall_at_5'))} | "
              f"{_percent(result.get('cassette_recall_at_20'))} | {result.get('cassette_cases_with_expectations', 'n/a')} |")
    elif result.get("expansions_status") == "stub":
        print("| Stub expansions | rejected for gate | n/a | n/a | n/a |")
    else:
        print("| Real expansions | file not present | n/a | n/a | n/a |")


def compare_models(cassette: str | None) -> int:
    rows = []
    for model in COMPARE_MODELS:
        timeout = 120 if model == "BAAI/bge-m3" else 240
        command = [sys.executable, "-m", "eval.retrieval", "--model", model]
        if cassette:
            command += ["--cassette", cassette]
        print(f"Comparing {model} (timeout {timeout}s)...", flush=True)
        try:
            proc = subprocess.run(command, capture_output=True, text=True, encoding="utf-8", timeout=timeout)
        except subprocess.TimeoutExpired:
            rows.append({"model": model, "status": "SKIPPED (index build exceeded 2 min)"})
            continue
        metric_line = next((line[len("METRICS_JSON "):] for line in proc.stdout.splitlines()
                            if line.startswith("METRICS_JSON ")), None)
        if proc.returncode or metric_line is None:
            error = next((line for line in proc.stdout.splitlines() if line.startswith("FAIL:")), "model load/evaluation failed")
            rows.append({"model": model, "status": "UNAVAILABLE", "detail": error[:240]})
            continue
        metrics = json.loads(metric_line)
        rows.append({key: metrics.get(key) for key in ("model", "recall_at_5", "recall_at_20",
                                                       "index_build_ms", "peak_rss_mb", "steady_rss_mb",
                                                       "query_latency_p95_ms")})
        rows[-1]["status"] = metrics["gate"]
    print("Model comparison (offline; no LLM)")
    print("| Model | Status | Recall@5 | Recall@20 | Index build ms | Memory delta MB | Query p95 ms |")
    print("|---|---|---:|---:|---:|---:|---:|")
    for row in rows:
        vals = [row.get("model"), row.get("status"), _percent(row.get("recall_at_5")),
                _percent(row.get("recall_at_20")), row.get("index_build_ms", "n/a"),
                row.get("memory_delta_mb", "n/a"), row.get("query_latency_p95_ms", "n/a")]
        print("| " + " | ".join(str(x) for x in vals) + " |")
    valid = [r for r in rows if r.get("status") == "PASS"]
    if valid:
        recommended = max(valid, key=lambda row: (row.get("recall_at_20", 0), row.get("recall_at_5", 0),
                                                   -row.get("query_latency_p95_ms", float("inf"))))
        print(f"Recommendation: {recommended['model']} (evaluation only; active model unchanged without approval).")
    print("Comparison details:", json.dumps(rows, ensure_ascii=False))
    return 0 if rows and rows[0].get("status") == "PASS" else 1


def compare_embedders(cassette: str | None) -> int:
    rows = []
    for embedder in ("fastembed", "minilm"):
        print(f"Measuring EMBEDDER={embedder} (same model; offline)", flush=True)
        command = [sys.executable, "-m", "eval.retrieval", "--embedder", embedder]
        if cassette:
            command += ["--cassette", cassette]
        try:
            proc = subprocess.run(command, capture_output=True, text=True, encoding="utf-8", timeout=300)
        except subprocess.TimeoutExpired:
            rows.append({"embedder": embedder, "status": "TIMEOUT"})
            continue
        line = next((text[len("METRICS_JSON "):] for text in proc.stdout.splitlines()
                     if text.startswith("METRICS_JSON ")), None)
        if proc.returncode or line is None:
            rows.append({"embedder": embedder, "status": "UNAVAILABLE"})
            continue
        metrics = json.loads(line)
        rows.append({"embedder": embedder, "status": metrics["gate"],
                     "recall_at_5": metrics["recall_at_5"], "recall_at_20": metrics["recall_at_20"],
                     "index_build_ms": metrics["index_build_ms"], "peak_rss_mb": metrics["peak_rss_mb"],
                     "steady_rss_mb": metrics["steady_rss_mb"],
                     "query_latency_p95_ms": metrics["query_latency_p95_ms"],
                     "cache": metrics["retriever"].get("embedding_cache")})
    print("| Embedder | Status | Recall@5 | Recall@20 | Index build ms | Peak RSS MB | Steady RSS MB | Query p95 ms |")
    print("|---|---|---:|---:|---:|---:|---:|---:|")
    for row in rows:
        vals = [row.get("embedder"), row.get("status"), _percent(row.get("recall_at_5")),
                _percent(row.get("recall_at_20")), row.get("index_build_ms", "n/a"),
                row.get("peak_rss_mb", "n/a"), row.get("steady_rss_mb", "n/a"),
                row.get("query_latency_p95_ms", "n/a")]
        print("| " + " | ".join(str(x) for x in vals) + " |")
    baseline = next((r for r in rows if r.get("embedder") == "fastembed"), None)
    for row in rows:
        if row.get("status") == "PASS" and baseline:
            row["within_one_point_of_fastembed"] = abs(row["recall_at_5"] - baseline["recall_at_5"]) <= .01 and \
                abs(row["recall_at_20"] - baseline["recall_at_20"]) <= .01
    print("Details:", json.dumps(rows, ensure_ascii=False))
    return 0 if baseline and baseline.get("status") == "PASS" else 1


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=DEFAULT_EMBEDDING_MODEL)
    parser.add_argument("--embedder", choices=("none", "fastembed", "minilm"), default=None)
    parser.add_argument("--cassette", default=None, help="Use the latest understand cassette, or a date/filename")
    parser.add_argument("--expansions", default=None, help="Optional hash-checked expansion JSON (offline tests supported)")
    parser.add_argument("--no-expansions", action="store_true", help="Disable expansion loading for a clean baseline")
    parser.add_argument("--compare-models", action="store_true")
    parser.add_argument("--compare-embedders", action="store_true")
    args = parser.parse_args()
    if args.compare_models:
        raise SystemExit(compare_models(args.cassette))
    if args.compare_embedders:
        raise SystemExit(compare_embedders(args.cassette))
    try:
        expansion_arg = False if args.no_expansions or not args.expansions else args.expansions
        result = run(args.model, args.cassette, args.embedder, expansion_arg)
    except Exception as exc:
        print(f"FAIL: {type(exc).__name__}: {exc}")
        raise SystemExit(1)
    if args.cassette:
        _print_expansion_comparison(result)
        print(f"Cassette-spec gate: {result.get('gate')} — recall@5 {_percent(result.get('cassette_recall_at_5'))}; "
              f"recall@20 {_percent(result.get('cassette_recall_at_20'))}")
    raise SystemExit(0 if result["gate"] == "PASS" else 1)


if __name__ == "__main__":
    main()
