# Production runbook

## Deploy

1. Store `GROQ_API_KEY` (or the configured OpenAI-compatible provider key) in the deployment platform's secret store. Configure the optional backup in `GROQ_API_KEY_2`.
2. Build and start with `docker compose up --build -d`. The container runs as the unprivileged `tix` user. It serves FastAPI on port 8000. Use the ui profile to start Streamlit on port 8501.
3. Wait for the health check. The container probes the authenticated /health endpoint after catalog and index warm-up. The health check has a 120-second startup allowance.
4. Before release, run CI and the reviewed offline retrieval gate. The owner runs the final live full evaluation and approves its report separately.

Streamlit initializes the hybrid search index on the first shopping request. Opening the widget or sending a greeting leaves the embedding model unloaded. Allow for a cold start on the first product search. The API service still warms the index before readiness.

## Rotate provider or TIX credentials

Replace the credential in the platform environment/secrets store, then restart the service so the clients are reconstructed. For Streamlit deployments use `st.secrets`. For Docker Compose use the process environment or an untracked local `.env`; never copy credentials into `.env.example`, logs, tickets, or the image. Check logs for status/error categories only; authorization headers are not logged.

## Refresh the catalogue and index

The catalogue refreshes in the background and serves the last complete snapshot while a refresh is in progress. Restarting the service also rebuilds/loads the snapshot index. Keep `/app/data` and `/home/tix/.cache/tix-sales-agent` mounted so catalogue metadata and embedding vectors survive restarts. To regenerate product expansions, review the estimate first, then run `python -m tix.expand --pause 20 --yes`; stop on a rate-limit response and resume later. Inspect a small sample with `python -m tix.expand --sample 10`.

## Read logs and metrics

Application logs are JSON event records with request IDs, per-stage time, model names, token use, error category and fallback/outcome flags. General JSON logs omit the customer message. Owner-only low-confidence/no-result text is written to `data/owner-reports/no_result_queries_YYYY-MM-DD.csv` and older daily files are removed after 14 days. Run `python chat_cli.py --stats` to summarize local turn counts, tokens, outcomes, fallbacks and error taxonomy. Do not enable HTTP debug logging; request headers may contain credentials.

## Roll back

Redeploy the previous immutable image tag and keep the data/embedding volumes. After service readiness, verify a safe search and inspect `python chat_cli.py --stats`. Do not delete volumes during rollback.

## Deployment gates

- `python -m pytest -q`
- `python -m eval.retrieval --cassette latest --expansions data/expansions.json`
- `python chat_cli.py --doctor`
- `python -m eval.load_test --sessions 20`
- Owner-run final live full evaluation

Stop deployment when any automated gate fails. Do not use synthetic aliases as evidence for the real-expansion retrieval gate.
