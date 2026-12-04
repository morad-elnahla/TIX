# TIX Sales Agent HTTP API

The API serves the existing v2 agent over HTTP. It warms the catalogue and retrieval index before `/health` reports ready. Run one Uvicorn worker so an API session stays in one in-memory session store.

## Requirements

- Docker with at least **4 GB RAM** available to the container.
- Set `API_KEY` to a private random value. Requests to `/chat` must send it as `X-API-Key`.
- Set `ALLOWED_ORIGINS` to a comma-separated list of browser origins that may call the API. Leave it empty for non-browser clients.
- The default Groq provider needs `GROQ_API_KEY` to generate replies. Optional TIX credentials can be supplied with `TIX_ACCESS_TOKEN`.

Copy `.env.example` to `.env` and replace the API key placeholder locally. Keep `.env` private and out of source control.

## Start

```sh
docker compose up --build tix-api
```

Startup builds or loads the model/index before readiness. Check readiness with `GET http://localhost:8000/health`, sending the same `X-API-Key` header.

The Streamlit interface is optional:

```sh
docker compose --profile ui up --build tix-api tix-streamlit
```

## Chat request

Send an optional `request_id` (1–128 characters) per submission. Reuse it on retries. With daily quotas enabled, an in-flight or completed request for the same identity and Cairo day returns HTTP 409.

```sh
curl http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -H "X-API-Key: $API_KEY" \
  -d '{"session_id":"chat-1","user_id":"verified-customer-123","message":"عايز هودي رجالي"}'
```

The JSON response contains `reply`, `cards` (`id`, `name`, `price`, `url`, `image`), and `absent`. Reuse the same opaque `session_id` to retain conversation history. The `user_id` must be the **authenticated stable account identifier supplied by your trusted storefront backend**; it is shared across the customer's conversations for the ten-questions-per-day quota. With no `user_id` the quota applies only to the `session_id` and can be reset by changing it. Never give browser JavaScript the shared `X-API-Key` or let the browser choose a trusted `user_id` without authenticating it. Messages over 500 characters are rejected.

`TRIAL_DAILY_QUESTIONS=10` grants each authenticated user ten successful
questions per calendar day in `TRIAL_DAY_TIMEZONE=Africa/Cairo`, regardless of
the number of LLM calls or tokens used by an answer. The count is kept in the
persistent SQLite ledger at `TRIAL_DB_PATH`. At the 10th answer TIX
appends a short Arabic notice: `خلصت أسئلتك المجانية النهارده ... عندك 10 أسئلة جديدة بكرة`.
The 11th request returns 200 with `cards=[]`, and no model call. At local
midnight the quota renews automatically. A new `session_id` **never** resets a
verified account's daily count. The API trusts `user_id` only from a backend
that has authenticated its own customer; client-supplied arbitrary IDs are not
secure against quota evasion. Actual paid upgrades need a separate, verified
billing/entitlement integration.

`GET /version` returns the API and pipeline version. `/health` is an authenticated readiness check and returns HTTP 503 until warm-up completes.
