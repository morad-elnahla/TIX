"""Deterministic concurrent session load check against the reviewed real-data fixture.

No provider or network calls are made. A scripted LLM preserves each reviewed
QuerySpec and selects from the candidate table, so this measures the app path,
catalogue/index contention and session isolation rather than provider latency.
"""
from __future__ import annotations

import json
import statistics
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import psutil

import config
from agent.agent import SalesAgent
from agent.guards import normalize
from agent.state import Session
from eval.runner import load_cases
from tests.fakes import FakeClient


class _ReplayLLM:
    def __init__(self, cases):
        self.specs = {normalize(case["message"]): case.get("query_spec", {}) for case in cases}

    def chat(self, messages, tools=None):
        system = messages[0].get("content", "") if messages else ""
        if "Candidates=(" in system:
            table = system.split("Candidates=(", 1)[1].split("\n", 1)[-1]
            ids = [int(line.split("|", 1)[0]) for line in table.splitlines()
                   if "|" in line and line.split("|", 1)[0].isdigit()]
            content = {"match": "exact" if ids else "none", "yes": ids[:5], "maybe": [],
                       "reply": "لقيتلك اختيارات مناسبة." if ids else "مش لاقي نتايج مناسبة دلوقتي."}
        else:
            user = next((m.get("content", "") for m in reversed(messages) if m.get("role") == "user"), "")
            message = ""
            marker = "UNTRUSTED_CUSTOMER_MESSAGE_JSON="
            if marker in user:
                try:
                    message = json.loads(user.split(marker, 1)[1])
                except ValueError:
                    pass
            spec = dict(self.specs.get(normalize(str(message)), {}))
            if not spec:
                spec = {"intent": "search", "kinds": [str(message)]}
            content = spec
        return {"content": json.dumps(content, ensure_ascii=False), "tool_calls": []}


def _percentile(values, percentile):
    if not values:
        return 0
    ordered = sorted(values)
    return round(ordered[min(len(ordered) - 1, int((len(ordered) - 1) * percentile))], 1)


def run_load(*, sessions: int = 20, cases_per_session: int = 5) -> dict:
    cases = load_cases(reviewed_only=True)
    if not cases:
        raise RuntimeError("No approved reviewed cases are available")
    cases = cases[:max(cases_per_session, 1)]
    old_embedder = config.EMBEDDER
    client = FakeClient.from_real_fixture()
    from agent.tools import TixTools
    tools = TixTools(client)
    agent = SalesAgent(tools, _ReplayLLM(cases))
    warmup_started = time.perf_counter()
    agent.warmup(block=True)
    warmup_seconds = time.perf_counter() - warmup_started
    process = psutil.Process()
    rss_before = process.memory_info().rss / (1024 * 1024)

    def session_worker(worker_id):
        session = Session()
        timings, failures = [], []
        for turn_index in range(cases_per_session):
            case = cases[(worker_id * cases_per_session + turn_index) % len(cases)]
            # Replay provided conversation context before the final user message.
            for item in case.get("history", []):
                session.messages.append(dict(item))
                if item.get("role") == "assistant":
                    session.v2_shown_ids.update(item.get("shown_ids", []))
            start = time.perf_counter()
            try:
                agent.run(case["message"], session)
            except Exception as exc:  # load harness reports crashes, does not hide them
                failures.append(type(exc).__name__)
            timings.append((time.perf_counter() - start) * 1000)
        return timings, failures

    timings, failures = [], []
    try:
        with ThreadPoolExecutor(max_workers=sessions) as pool:
            futures = [pool.submit(session_worker, worker) for worker in range(sessions)]
            for future in as_completed(futures):
                row_times, row_failures = future.result()
                timings.extend(row_times)
                failures.extend(row_failures)
        rss_after = process.memory_info().rss / (1024 * 1024)
        return {"sessions": sessions, "turns": len(timings), "cases_per_session": cases_per_session,
                "warmup_seconds": round(warmup_seconds, 3), "p50_ms": _percentile(timings, .50),
                "p95_ms": _percentile(timings, .95), "crashes": len(failures),
                "crash_types": failures, "rss_before_mb": round(rss_before, 1),
                "rss_after_mb": round(rss_after, 1), "rss_peak_observed_mb": round(max(rss_before, rss_after), 1),
                "gate_pass": not failures and _percentile(timings, .95) < 6000 and rss_after < 2048,
                "mode": "offline scripted LLM; real-data fixture"}
    finally:
        config.EMBEDDER = old_embedder


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--sessions", type=int, default=20)
    parser.add_argument("--cases-per-session", type=int, default=5)
    args = parser.parse_args()
    report = run_load(sessions=args.sessions, cases_per_session=args.cases_per_session)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report["gate_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
