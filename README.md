<div align="center">

<img src="docs/assets/tix-banner.svg" width="100%" alt="TIX — AI Shopping Assistant">

[![Try Live Demo](https://img.shields.io/badge/Try%20Live%20Demo-D71935?style=for-the-badge&logo=streamlit&logoColor=white)](https://tix0sales0agent.streamlit.app/)

**A shopping conversation in Egyptian Arabic, grounded in the TIX Egypt catalog.**

[![Python 3.12](https://img.shields.io/badge/Python-3.12-222222?logo=python&logoColor=white)](requirements.txt)
[![Streamlit](https://img.shields.io/badge/UI-Streamlit-D71935?logo=streamlit&logoColor=white)](app.py)
[![FastAPI](https://img.shields.io/badge/API-FastAPI-222222?logo=fastapi&logoColor=white)](api.py)
[![Groq](https://img.shields.io/badge/Inference-Groq-D71935)](agent/llm.py)
[![SQLite](https://img.shields.io/badge/Quota-SQLite-222222?logo=sqlite&logoColor=white)](agent/trial.py)

[Quick start](#start) · [Features](#features) · [Architecture](#architecture) · [Deployment](#deploy) · [Testing](#testing) · [بالعربي](#arabic)

</div>

---

<a name="features"></a>

## ✨ What shoppers can do

| Try asking | How TIX handles it |
|---|---|
| **إزيك يا TIX؟** | Answers the greeting directly, without calling Groq or searching the catalog. |
| **عايز لبس شتوي رجالي فوق 1000 جنيه** | Filters men's winter clothing to prices strictly above EGP 1,000. |
| **طب وريني الحريمي بنفس الميزانية** | Switches the audience and carries forward the winter category and price constraint. |
| **هات تفاصيل المنتج التاني** | Looks up the second item from the last displayed list by its catalog ID. |

The welcome screen has shortcuts for offers, new arrivals and products under a budget. Shoppers can type a follow-up in the same conversation. Each product card shows the image and price supplied by TIX, with the previous price and calculated discount when available.

<a name="architecture"></a>

## 🧭 How a message becomes an answer

```mermaid
flowchart TD
    UI[Streamlit chat] --> Agent[Shopping agent]
    API[FastAPI] --> Agent
    Agent --> Quota{Daily question available?}
    Quota -->|No| Limit[Show daily limit]
    Quota -->|Yes| Route{What did the shopper ask?}
    Route -->|Greeting| Direct[Direct reply]
    Route -->|Numbered item| Item[Resolve last displayed list]
    Route -->|Shopping request| Intent[Extract or refine shopping filters]
    Catalog[TIX catalog API] --> Snapshot[Cached catalog snapshot]
    Snapshot --> Item
    Snapshot --> Index[Lexical and multilingual embedding index]
    Intent --> Retrieve[Retrieve and filter candidates]
    Index --> Retrieve
    Retrieve --> Reply[Compose reply with catalog facts and cards]
```

**Provider failover.** For each configured model, the agent tries the primary Groq key and then the optional backup. Rate-limited model/key pairs enter cooldown. The client skips rejected credentials until restart. Temporary provider failures release the reserved question.

**Catalog freshness.** After the cache TTL expires, shopping activity triggers a refresh. Changed records update the index, and unchanged records reuse it. A failed refresh keeps the previous usable snapshot. The trusted storefront backend can also request a refresh after a catalog change.

> [!NOTE]
> **عرض المنتج** opens the detail page using the API link or a link published for the same product ID in the official storefront sitemap. If the sitemap is unreachable, the app can use a previously published link for the same live catalog ID. For a displayed product missing from these sources, TIX checks the storefront page for a canonical URL matching the catalog ID. If the page also lacks a verified link, the card shows **رابط المنتج غير متاح**. Standalone chat opens the link in the same tab. Embedded chat opens a new tab so the storefront can load outside Streamlit’s frame. Prices and stock reflect the latest usable catalog snapshot.

## 🎟️ Daily questions and identity

Each identity gets **10 successful questions per day**, renewed at **midnight in Africa/Cairo**. A greeting uses one question. A shopping request that requires multiple model calls also uses one. The counter below the input shows what remains, and the eleventh request stops before retrieval or inference.

| Entry point | What persists |
|---|---|
| Streamlit chat | A signed-in identity or an anonymous browser cookie retains the allowance across refreshes and new chats. Clearing cookies or changing browsers can create a new anonymous identity. |
| FastAPI | The trusted backend supplies an authenticated `user_id` to share the allowance across chats. With no user ID, the allowance follows `session_id`. |
| SQLite ledger | Usage and in-flight reservations persist on disk. Reusing the same optional `request_id` for an accepted API submission returns HTTP 409 for that identity and day. |

<a name="start"></a>

## 🚀 Quick start

Use **Python 3.12**, the version used by Docker and CI. Run these commands from the repository root.

**Windows · PowerShell**

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
if (!(Test-Path .env)) { Copy-Item .env.example .env }
```

<details>
<summary>macOS and Linux setup</summary>

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
test -e .env || cp .env.example .env
```

</details>

Set `GROQ_API_KEY` in your local `.env` for model-assisted shopping turns. Start the chat and open [localhost:8501](http://localhost:8501).

```sh
streamlit run app.py
```

## ⚙️ Configuration

Use the [environment template](.env.example) for local setup. Store production credentials in the deployment secret store.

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

<a name="deploy"></a>

## 📦 API and deployment

```sh
uvicorn api:app --host 127.0.0.1 --port 8000 --workers 1
```

Keep the API key on the trusted backend. Chat memory is process-local and resets on service restart. The default Compose service runs the API on port 8000. Enable the UI profile to serve Streamlit on port 8501 as well.

```sh
docker compose --profile ui up --build -d
```

Reuse the existing Compose project and its `tix-data` volume so both services see the same quota ledger. Back up the database before upgrades. The first build needs access to Python packages and the embedding model. Deployment and endpoint details are in the [runbook](docs/production-runbook.md) and [API guide](docs/API_CLIENT.md).

<a name="testing"></a>

## 🧪 Testing

```sh
python -m pytest -q
python -m eval.retrieval --cassette latest --expansions data/expansions.json
```

The suite includes simulated provider failures, Cairo quota boundaries, parallel reservations, chat rendering, catalog refresh and conversation follow-ups. Retrieval evaluation uses the checked-in cases, catalog fixture and expansion data.

The December 2026 release passed 210 tests. Its offline retrieval evaluation scored 99.0% recall@5 and 100.0% recall@20 across 104 captured cases. [Release revision](https://github.com/morad-elnahla/TIX/commit/da1cacc71a2ce0e6b16f71b92247a5ca9d952e6c) · [CI runs](https://github.com/morad-elnahla/TIX/actions/workflows/ci.yml)

## 📚 Project guide

```text
app.py                  Streamlit entry point
ui/                     Chat widget, product cards, identity and brand assets
api.py                  Authenticated FastAPI endpoints
chat_cli.py             Command-line client and diagnostics
agent/                  Conversation memory, Groq failover and daily quota
tix/                    TIX API client, catalog snapshots and hybrid index
config.py               Runtime configuration
data/expansions.json    Product vocabulary used during retrieval
tests/                  Application regression suite
eval/                   Retrieval cases, cassettes and evaluation tools
```

[API integration guide](docs/API_CLIENT.md) · [Production runbook](docs/production-runbook.md) · [Changelog](CHANGELOG.md)

<a name="arabic"></a>

## 🇪🇬 TIX بالمصري

<div dir="rtl">

اسأل عن اللي بتدور عليه بالطريقة اللي بتتكلم بيها. جرّب «عايز لبس شتوي رجالي فوق ١٠٠٠ جنيه»، وبعدها قول «طب وريني الحريمي بنفس الميزانية». ولو عجبك تاني منتج في القائمة، اكتب «هات تفاصيل المنتج التاني».

ليك ١٠ أسئلة كل يوم، والعداد بيتجدد الساعة ١٢ بالليل بتوقيت القاهرة. هتلاقي عدد الأسئلة الباقية تحت خانة الكتابة. لما رابط المنتج يكون متاح من المتجر، اضغط على الصورة أو «عرض المنتج» عشان تفتح صفحته.

</div>

---

<div align="center">

Maintained by <a href="https://github.com/morad-elnahla">Morad Elnahla</a> · <a href="#start">Quick start ↑</a>

</div>
