FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HOME=/home/tix \
    HF_HOME=/opt/model-cache \
    FASTEMBED_CACHE_PATH=/opt/model-cache \
    TIX_EMBEDDING_MODEL_CACHE=/opt/model-cache

RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 ca-certificates \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --create-home --uid 10001 --shell /usr/sbin/nologin tix \
    && mkdir -p /app /opt/model-cache /home/tix/.cache/tix-sales-agent /app/data \
    && chown -R tix:tix /app /opt/model-cache /home/tix/.cache /home/tix

WORKDIR /app
COPY requirements.txt ./requirements.txt
RUN python -m pip install --no-cache-dir -r requirements.txt

ARG EMBEDDING_MODEL=sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2
RUN python -c "from fastembed import TextEmbedding; model=TextEmbedding(model_name='${EMBEDDING_MODEL}', threads=2); list(model.embed(['tix startup warmup']))"

COPY --chown=tix:tix . .
USER tix
EXPOSE 8000 8501
HEALTHCHECK --interval=30s --timeout=5s --start-period=120s --retries=3 CMD ["python", "-c", "import os, urllib.request; req=urllib.request.Request('http://127.0.0.1:8000/health', headers={'X-API-Key':os.environ['API_KEY']}); urllib.request.urlopen(req, timeout=3)"]
CMD ["uvicorn", "api:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
