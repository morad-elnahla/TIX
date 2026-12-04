# TIX — AI Shopping Assistant

TIX helps shoppers explore the TIX Egypt catalog in Egyptian Arabic. Open the floating chat, choose a budget or offers shortcut, or type a question. Adjust the budget, switch from men's to women's clothing, or ask for details about the second product in the last list.

## How a turn works

1. Streamlit associates the conversation with a browser or signed-in identity. FastAPI accepts a stable customer ID from a trusted storefront backend. The agent reserves a daily question before running the shopping pipeline.
2. Greetings and numbered product references have deterministic paths. For shopping requests, the understanding stage extracts category, audience, budget and sort intent. The session carries those preferences and displayed product IDs into subsequent turns.
3. Hybrid retrieval combines lexical matching and multilingual embeddings. Filters and relevance checks narrow the catalog candidates. The response stage uses catalog facts, and the application renders the result cards.
4. Groq tries the primary key and then the optional backup within the configured model order. Rate-limited lanes cool down. Rejected credentials are skipped until the client restarts. Temporary provider failures release the reserved question.

## Catalog and product cards

The TIX API supplies product names, media and prices. The card builder computes the percentage reduction from the current and previous prices. An explicit product detail URL on the configured storefront makes the card, image and **عرض المنتج** action a same-tab link. An item with no eligible URL displays **غير متاح**. A catalog ID or slug alone is insufficient.

The catalog refreshes on demand after its TTL. A failed refresh retains the previous usable snapshot. Changed records invalidate the retrieval index, and unchanged records reuse it. A trusted backend can also request an API refresh after a catalog update. Stock and pricing depend on what the upstream endpoints expose and when the snapshot refreshes.

## Daily allowance

Each identity gets **10 successful questions per Cairo calendar day**. The remaining count appears below the composer. A greeting costs one question, as does a shopping request that uses several model calls. The eleventh question stops before retrieval or provider calls. New chat clears conversation context while keeping the same allowance.

SQLite stores daily usage and in-flight reservations. For an API retry, send the same optional `request_id` with the same customer identity. A duplicate accepted request returns HTTP 409. Streamlit's anonymous cookie survives ordinary refreshes and reconnects. Clearing cookies or using another browser or device can create a new allowance. For account-level enforcement, the storefront backend must authenticate the user and supply the stable `user_id`. Without it the API uses `session_id`.

## Local setup

Use Python 3.12 (the Docker and CI version). From the project root on Windows:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
if (!(Test-Path .env)) { Copy-Item .env.example .env }
streamlit run app.py
```

Copy the example only on first setup. On Linux or macOS, activate with `source .venv/bin/activate` and copy with `cp -n .env.example .env`. Configure the following variables in the local environment or deployment secret store before starting the relevant service.

| Setting | Purpose |
| --- | --- |
| `GROQ_API_KEY`, `GROQ_API_KEY_2` | Primary Groq credential and optional backup for model-assisted turns |
| `API_KEY` | Private server-to-server credential required by FastAPI |
| `TIX_BASE_URL`, `TIX_SITE_URL` | Catalog API origin and allowed storefront origin |
| `TIX_ACCESS_TOKEN` | Optional catalog credential |
| `CATALOG_REFRESH_TOKEN` | Additional secret for the catalog refresh endpoint |
| `ALLOWED_ORIGINS` | Comma-separated CORS origins for the API |
| `TRIAL_DB_PATH` | Persistent SQLite file, defaulting to `~/.tix/trial_usage.sqlite3` |
| `TRIAL_DAILY_QUESTIONS`, `TRIAL_DAY_TIMEZONE` | Shipped allowance of 10 and day boundary in Africa/Cairo |

## API and deployment

```sh
uvicorn api:app --host 127.0.0.1 --port 8000 --workers 1
```

Keep the API key on the trusted backend. Chat memory is process-local and resets on service restart. The default Compose service runs the API on port 8000. Enable the UI profile to serve Streamlit on port 8501 as well.

```sh
docker compose --profile ui up --build -d
```

Reuse the existing Compose project and its `tix-data` volume so both services see the same quota ledger. Back up the database before upgrades. The first build needs access to Python packages and the embedding model. Deployment and endpoint details are in the [runbook](docs/production-runbook.md) and [API guide](docs/API_CLIENT.md).

## Testing

```sh
python -m pytest -q
python -m eval.retrieval --cassette latest --expansions data/expansions.json
```

The suite includes simulated provider failures, Cairo quota boundaries, parallel reservations, chat rendering, catalog refresh and conversation follow-ups. Retrieval evaluation uses the checked-in cases, catalog fixture and expansion data.

## Project layout

| Path | Responsibility |
| --- | --- |
| `app.py`, `ui/` | Streamlit storefront, chat, browser identity and brand assets |
| `api.py`, `chat_cli.py` | HTTP and command-line entry points |
| `agent/` | Conversation state, provider selection, shopping pipeline and quota |
| `tix/` | Catalog client, parsing, snapshots and hybrid search index |
| `config.py`, `.env.example` | Configuration and credential placeholders |
| `tests/`, `eval/`, `data/expansions.json` | Regression tests, retrieval evaluation and catalog vocabulary |

## Author

Maintained by [Morad Elnahla](https://github.com/morad-elnahla).
