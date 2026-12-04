"""Talk to the agent from the terminal and inspect its catalogue and readiness.

    python chat_cli.py                          # interactive
    python chat_cli.py --script scenarios.txt   # replay conversations (blank-line-separated "---"), one message per line
    python chat_cli.py --raw-media 1070         # print the raw image/video fields of a product (to confirm media field names)
    python chat_cli.py --catalog-check "Redmi A5"   # where does a product live: snapshot? live search? live category listing?
    OWNER_MODE=1 python chat_cli.py --owner     # store owner: after each message print the report of the last search ("Data gaps"
                                                # = what to paste to the TIX data team). Refuses to run without OWNER_MODE=1.

Needs GROQ_API_KEY (env or .env) and network access to the TIX API."""
from __future__ import annotations

import argparse
import json
import logging
import sys
import time

from agent import trace
from agent.agent import SalesAgent
from agent.state import Session


def catalog_check(term: str) -> None:
    """Find out WHY a product the store has might not be found: compares the cached snapshot with the live API."""
    from agent.guards import normalize
    from tix.catalog import Catalog
    from tix.client import TixClient
    from tix.schemas import Product, extract_items, extract_last_page
    client = TixClient()
    cat = Catalog(client)
    cat.load()
    print("snapshot:", json.dumps(cat.status(), ensure_ascii=False))
    if cat.missing:
        print("  !! INCOMPLETE snapshot: pages", cat.missing, "could not be downloaded (products on them are invisible to the cache)")
    want = normalize(term)
    hits = [p for p in cat.products if want in normalize(p.name)]
    print(f"in snapshot: {len(hits)} product(s) matching {term!r}")
    for p in hits:
        print(f"   id={p.id} price={p.price} path={p.path!r} sub_id={p.subcategory_id}")
    live = [Product.from_raw(r) for r in extract_items(client.search(term))]
    print(f"live /api/search?q={term}: {len(live)} -> {[(p.id, p.name[:40]) for p in live][:6]}")
    for sid in sorted({p.subcategory_id for p in hits if p.subcategory_id is not None}):
        rows, first = [], client.subcategory_products(sid)
        rows += extract_items(first)
        for pg in range(2, extract_last_page(first) + 1):
            rows += extract_items(client.subcategory_products(sid, pg))
        names = [Product.from_raw(r) for r in rows]
        print(f"live subcategory {sid}: {len(names)} products; contains {term!r}: {any(want in normalize(p.name) for p in names)}")
    if not hits:
        print("-> not in the snapshot. If live search or a live category listing has it, the snapshot is stale/incomplete.")


_last_reported = [None]


def owner_report() -> None:
    """Owner mode only (OWNER_MODE=1, --owner): the readable report of the latest search, once per search."""
    recs = trace.last_trace(1)
    if not recs or recs[-1].get("trace_id") == _last_reported[0]:
        print("\n[owner] no search was made for that message.")
        return
    _last_reported[0] = recs[-1].get("trace_id")
    print("\n" + trace.owner_report(recs[-1]))


def say(agent: SalesAgent, sess: Session, text: str, owner: bool = False) -> None:
    print(f"\n👤 {text}")
    reply = agent.run(text, sess)
    print(f"🤖 {reply}")
    for i, c in enumerate(sess.messages[-1].get("products", []), 1):
        extra = " 🎥" if c.get("video") else ""
        print(f"   [{i}] {c['name']} — {c['price']:g} EGP{extra}  {c['url']}")
    if owner:
        owner_report()


def _warmup_agent(agent: SalesAgent) -> None:
    started = time.perf_counter()
    print("Loading TIX catalogue and search index…", flush=True)
    agent.warmup(block=True)
    print(f"Ready in {time.perf_counter() - started:.2f}s.", flush=True)


def doctor() -> int:
    import psutil
    agent = SalesAgent()
    started = time.perf_counter()
    agent.warmup(block=True)
    warmup_s = time.perf_counter() - started
    index = agent._v2.index.get(agent.tools.catalog.products, agent.tools.catalog.version) if agent._v2 else None
    info = index.retriever_info() if index else {}
    print(json.dumps({"status": "ready" if index and info.get("embedding_active") else "degraded",
                      "warmup_seconds": round(warmup_s, 3),
                      "steady_rss_mb": round(psutil.Process().memory_info().rss / (1024 * 1024), 1),
                      "embedder": info.get("embedder", "unavailable"),
                      "embedding_model": info.get("embedding_model"),
                      "embedding_dimension": info.get("embedding_dimension"),
                      "warmup_breakdown_ms": getattr(agent._v2, "warmup_breakdown_ms", {}),
                      "embedding_cache": info.get("embedding_cache")}, ensure_ascii=False, indent=2))
    return 0 if index and info.get("embedding_active") else 1


def stats() -> int:
    from collections import Counter
    event_path = trace._EVENTS_PATH
    outcomes, errors, categories = Counter(), Counter(), Counter()
    turns = tokens_in = tokens_out = fallbacks = 0
    if event_path.exists():
        for line in event_path.read_text(encoding="utf-8").splitlines():
            try:
                row = json.loads(line)
            except ValueError:
                continue
            if row.get("event") != "agent_turn":
                continue
            turns += 1
            tokens_in += int(row.get("tokens_in", 0) or 0)
            tokens_out += int(row.get("tokens_out", 0) or 0)
            fallbacks += int(bool(row.get("fallback")))
            outcomes[str(row.get("outcome") or "chat")] += 1
            if row.get("error_type"):
                errors[str(row["error_type"])] += 1
            if row.get("error_category"):
                categories[str(row["error_category"])] += 1
    print(json.dumps({"turns": turns, "tokens_in": tokens_in, "tokens_out": tokens_out,
                      "fallback_turns": fallbacks, "outcomes": dict(outcomes),
                      "error_types": dict(errors), "error_categories": dict(categories),
                      "no_result_csv_dir": str(trace._NO_RESULTS_DIR)},
                     ensure_ascii=False, indent=2))
    return 0


def check_llm() -> int:
    """Make one tiny authenticated request for every configured key/model lane."""
    import config
    keys = config.get_groq_keys()
    if not keys:
        print("FAIL key1: no Groq key configured")
        return 1
    try:
        from openai import OpenAI
    except ImportError:
        print("FAIL: OpenAI SDK is not installed")
        return 1
    models = list(dict.fromkeys([*config.UNDERSTAND_MODELS, *config.RESPOND_MODELS]))
    failures = 0
    for slot in ("key1", "key2"):
        key = keys.get(slot)
        if not key:
            continue
        client = OpenAI(api_key=key, base_url=config.GROQ_BASE_URL,
                        timeout=config.LLM_TIMEOUT, max_retries=0)
        for model in models:
            params = dict(config.MODEL_PARAMS.get(model, {}))
            kwargs = {"model": model, "messages": [{"role": "user", "content": "Reply with OK."}],
                      "max_tokens": min(64, int(params.get("max_tokens", 64)))}
            if "reasoning_effort" in params:
                kwargs["reasoning_effort"] = params["reasoning_effort"]
            if params.get("response_format"):
                kwargs["response_format"] = params["response_format"]
            try:
                client.chat.completions.create(**kwargs)
                print(f"OK {slot} {model}")
            except Exception as exc:  # Never print provider response text or credentials.
                failures += 1
                status = getattr(exc, "status_code", None)
                print(f"FAIL {slot} {model} ({'HTTP ' + str(status) if status else type(exc).__name__})")
    return 1 if failures else 0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--script")
    ap.add_argument("--raw-media", type=int)
    ap.add_argument("--catalog-check", metavar="TEXT")
    ap.add_argument("--diagnostics", action="store_true", help="Log search outcome/counts; no additional customer text")
    ap.add_argument("--doctor", action="store_true", help="Warm the catalogue/index and report startup memory and embedder")
    ap.add_argument("--stats", action="store_true", help="Summarize local JSON turn metrics and no-result reports")
    ap.add_argument("--check-llm", action="store_true", help="Check each configured Groq key/model lane")
    ap.add_argument("--owner", action="store_true", help="Print the owner report (incl. Data gaps) after each message. Needs OWNER_MODE=1")
    args = ap.parse_args()
    if args.owner and not trace.owner_mode():
        sys.exit(f"Owner mode is off: set {trace.OWNER_ENV}=1 in the environment to use --owner.")
    logging.basicConfig(level=logging.WARNING, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    if args.diagnostics:
        logging.getLogger("tix.search_audit").setLevel(logging.INFO)
    if args.doctor:
        sys.exit(doctor())
    if args.stats:
        sys.exit(stats())
    if args.check_llm:
        sys.exit(check_llm())
    if args.catalog_check:
        return catalog_check(args.catalog_check)
    if args.raw_media:
        from tix.client import TixClient
        raw = TixClient().product(args.raw_media)
        raw = raw.get("data", raw) if isinstance(raw, dict) else raw
        print(json.dumps({k: v for k, v in raw.items() if "image" in k.lower() or "video" in k.lower() or "media" in k.lower()},
                         ensure_ascii=False, indent=2))
        return
    agent = SalesAgent()
    _warmup_agent(agent)
    if args.script:
        blocks = [b for b in open(args.script, encoding="utf-8").read().split("---") if b.strip()]
        for n, block in enumerate(blocks, 1):
            print(f"\n{'=' * 20} conversation {n} {'=' * 20}")
            sess = Session()
            for line in (l.strip() for l in block.splitlines()):
                if line and not line.startswith("#"):
                    say(agent, sess, line, args.owner)
        return
    sess = Session()
    print("TIX assistant (Ctrl+C to quit)")
    try:
        while True:
            text = input("\n👤 ").strip()
            if text:
                say(agent, sess, text, args.owner)
    except (KeyboardInterrupt, EOFError):
        sys.exit(0)


if __name__ == "__main__":
    main()
