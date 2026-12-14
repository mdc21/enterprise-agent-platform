# Hardened non-root container image for Enterprise Agent Eval Platform (Phase 4 Wave B — B5)
FROM python:3.11.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    EVAL_STORE_DIR=/data/eval_store \
    EVAL_OUTBOX_DIR=/data/eval_outbox

# Create dedicated non-root user & writable data directories
RUN groupadd --gid 10001 appuser \
    && useradd --uid 10001 --gid 10001 --create-home --shell /usr/sbin/nologin appuser \
    && mkdir -p /app /data/eval_store /data/eval_outbox \
    && chown -R 10001:10001 /app /data

WORKDIR /app

COPY pyproject.toml README.md ./
COPY packages/ ./packages/
COPY agents/ ./agents/
COPY interface/ ./interface/

RUN pip install --no-cache-dir "./packages/eval_framework[postgres,otel,redis]" "." \
    && chown -R 10001:10001 /app

USER 10001:10001

EXPOSE 8000

HEALTHCHECK --interval=15s --timeout=5s --start-period=15s --retries=3 \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/api/health', timeout=3)"]

CMD ["uvicorn", "interface.api:app", "--host", "0.0.0.0", "--port", "8000"]
