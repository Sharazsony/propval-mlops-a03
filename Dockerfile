# PropVal Analytics — multi-stage build.
#
# Stage 1 "api"    : lean, non-root FastAPI image (Milestone 2 / EC2 target).
#                    Build with: docker build --target api -t propval-api:1.0 .
# Final stage      : Astro runtime image used by `astro dev start` / `astro dev parse`.

# --------------------------------------------------------------------------
# Stage 1 — lean FastAPI serving image
# --------------------------------------------------------------------------
FROM python:3.12.8-slim AS api

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /srv

# Install pinned API dependencies first for better layer caching.
COPY requirements-api.txt ./requirements-api.txt
RUN pip install --no-cache-dir -r requirements-api.txt

# Application code and champion artifacts (model + metrics).
COPY app/ ./app/
COPY artifacts/champion/ ./artifacts/champion/

# Run as a non-root user; /srv/artifacts stays writable for the audit log
# and hot reload.
RUN useradd --create-home --uid 1000 apiuser \
    && chown -R apiuser:apiuser /srv
USER apiuser

ENV MODEL_PATH=/srv/artifacts/champion/model.joblib \
    METADATA_PATH=/srv/artifacts/champion/metrics.json \
    BATCH_STATS_PATH=/srv/artifacts/batch_stats.json \
    PREDICTION_LOG_PATH=/srv/artifacts/prediction_log.jsonl \
    INFERENCE_MODE=local

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/health').status == 200 else 1)"

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]

# --------------------------------------------------------------------------
# Stage 2 (final) — Astro runtime with pinned dependencies and project files.
# The host data/ and artifacts/ folders are additionally mounted over
# /usr/local/airflow/data and /usr/local/airflow/artifacts at runtime via
# docker-compose.override.yml so promotion writes reach the host.
# --------------------------------------------------------------------------
FROM astrocrpublic.azurecr.io/runtime:3.4-1

USER root

COPY --chown=astro:astro requirements.txt /usr/local/airflow/requirements.txt
COPY --chown=astro:astro packages.txt /usr/local/airflow/packages.txt
COPY --chown=astro:astro dags/ /usr/local/airflow/dags/
COPY --chown=astro:astro include/ /usr/local/airflow/include/
COPY --chown=astro:astro data/ /usr/local/airflow/data/
COPY --chown=astro:astro artifacts/ /usr/local/airflow/artifacts/

USER astro
