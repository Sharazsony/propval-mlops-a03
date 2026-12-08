"""
PropVal Analytics — FastAPI inference service.

Serves the Airflow-promoted champion model from artifacts/champion/ with
batch inference, background audit logging, live serving stats, hot model
reload, and an optional SageMaker pass-through mode used on EC2 in
Milestone 3.
"""

from __future__ import annotations

import json
import logging
import os
import threading
import time
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from fastapi import BackgroundTasks, FastAPI, HTTPException

try:  # allow running both as "app.main" and "python -m app.main"
    from app.schemas import BatchRequest, PropertyFeatures
except ImportError:
    from schemas import BatchRequest, PropertyFeatures

# Load .env if present (never committed).
try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:
    pass

# --------------------------------------------------------------------------
# Configuration (see .env.example)
# --------------------------------------------------------------------------
MODEL_PATH = Path(os.getenv("MODEL_PATH", "artifacts/champion/model.joblib"))
METADATA_PATH = Path(os.getenv("METADATA_PATH", "artifacts/champion/metrics.json"))
BATCH_STATS_PATH = Path(os.getenv("BATCH_STATS_PATH", "artifacts/batch_stats.json"))
PREDICTION_LOG_PATH = Path(os.getenv("PREDICTION_LOG_PATH", "artifacts/prediction_log.jsonl"))
INFERENCE_MODE = os.getenv("INFERENCE_MODE", "local").strip().lower()
SAGEMAKER_ENDPOINT_NAME = os.getenv("SAGEMAKER_ENDPOINT_NAME", "")
AWS_REGION = os.getenv("AWS_REGION", "ap-southeast-2")

FEATURE_ORDER = [
    "MedInc",
    "HouseAge",
    "AveRooms",
    "AveBedrms",
    "Population",
    "AveOccup",
    "Latitude",
    "Longitude",
]

logger = logging.getLogger("propval.api")
logging.basicConfig(level=logging.INFO)

# --------------------------------------------------------------------------
# In-memory serving state
# --------------------------------------------------------------------------
STATE: dict[str, Any] = {
    "model": None,
    "metrics": None,
    "started_at": None,
}
STATE_LOCK = threading.Lock()


def load_champion() -> None:
    """Load model + metrics from disk; raise on missing artifacts (fail fast)."""
    if not MODEL_PATH.exists():
        logger.error("Champion model artifact not found at %s", MODEL_PATH)
        raise FileNotFoundError(f"Model artifact missing: {MODEL_PATH}")
    if not METADATA_PATH.exists():
        logger.error("Champion metrics artifact not found at %s", METADATA_PATH)
        raise FileNotFoundError(f"Metrics artifact missing: {METADATA_PATH}")

    with STATE_LOCK:
        STATE["model"] = joblib.load(MODEL_PATH)
        STATE["metrics"] = json.loads(METADATA_PATH.read_text())
    logger.info(
        "Loaded champion v%s (%s) from %s",
        STATE["metrics"]["model_version"],
        STATE["metrics"]["model_family"],
        MODEL_PATH,
    )


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Startup: load the champion once, fail fast on missing artifacts."""
    load_champion()
    STATE["started_at"] = datetime.now(timezone.utc).isoformat()
    logger.info("PropVal API startup complete (inference_mode=%s)", INFERENCE_MODE)
    yield
    logger.info("PropVal API shutting down.")


app = FastAPI(
    title="PropVal Analytics API",
    description="Residential valuation service for California census block groups.",
    version="1.0.0",
    lifespan=lifespan,
)


# --------------------------------------------------------------------------
# SageMaker pass-through (Milestone 3, INFERENCE_MODE=sagemaker)
# --------------------------------------------------------------------------
def _sagemaker_client():
    import boto3

    return boto3.client("sagemaker-runtime", region_name=AWS_REGION)


def _predict_sagemaker(record: PropertyFeatures) -> float:
    """Forward one record to the SageMaker Serverless endpoint."""
    body = {"instances": [record.model_dump()]}
    response = _sagemaker_client().invoke_endpoint(
        EndpointName=SAGEMAKER_ENDPOINT_NAME,
        ContentType="application/json",
        Accept="application/json",
        Body=json.dumps(body),
    )
    payload = json.loads(response["Body"].read())
    return float(payload["predictions"][0])


def _predict_local(records: list[PropertyFeatures]) -> list[float]:
    """Batch predict with the in-memory champion pipeline."""
    frame = pd.DataFrame([r.model_dump() for r in records])[FEATURE_ORDER]
    preds = STATE["model"].predict(frame)
    return [float(p) for p in preds]


def _predict_one(record: PropertyFeatures) -> float:
    if INFERENCE_MODE == "sagemaker":
        return _predict_sagemaker(record)
    return _predict_local([record])[0]


# --------------------------------------------------------------------------
# Background audit logging
# --------------------------------------------------------------------------
def append_prediction_log(entry: dict) -> None:
    """Append one JSON line to the audit log (runs after the response is sent)."""
    try:
        PREDICTION_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
        with PREDICTION_LOG_PATH.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry) + "\n")
    except Exception:  # never break serving because of logging
        logger.exception("Failed to append prediction audit log entry")


def read_prediction_log() -> list[dict]:
    """Read the full audit log, skipping malformed lines."""
    if not PREDICTION_LOG_PATH.exists():
        return []
    entries = []
    for line in PREDICTION_LOG_PATH.read_text().splitlines():
        line = line.strip()
        if line:
            try:
                entries.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return entries


# --------------------------------------------------------------------------
# Endpoints
# --------------------------------------------------------------------------
@app.get("/health")
def health():
    """Service readiness and active model version."""
    return {
        "status": "ok",
        "model_loaded": STATE["model"] is not None,
        "model_version": STATE["metrics"]["model_version"],
    }


@app.post("/predict")
def predict(record: PropertyFeatures, background_tasks: BackgroundTasks):
    """Single property valuation (exact contract response format)."""
    t0 = time.perf_counter()
    value = _predict_one(record)
    latency_ms = round((time.perf_counter() - t0) * 1000, 2)

    model_version = STATE["metrics"]["model_version"]
    background_tasks.add_task(
        append_prediction_log,
        {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "model_version": model_version,
            "latency_ms": latency_ms,
            "predicted_value": round(value, 6),
            "kind": "single",
        },
    )
    return {
        "predicted_median_value": round(value, 4),
        "model_version": model_version,
        "latency_ms": latency_ms,
        "inference_source": "sagemaker" if INFERENCE_MODE == "sagemaker" else "local",
    }


@app.post("/predict/batch")
def predict_batch(payload: BatchRequest, background_tasks: BackgroundTasks):
    """1-50 record batch with summary statistics."""
    t0 = time.perf_counter()
    if INFERENCE_MODE == "sagemaker":
        values = [_predict_sagemaker(r) for r in payload.records]
    else:
        values = _predict_local(payload.records)
    latency_ms = round((time.perf_counter() - t0) * 1000, 2)

    model_version = STATE["metrics"]["model_version"]
    background_tasks.add_task(
        append_prediction_log,
        {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "model_version": model_version,
            "latency_ms": latency_ms,
            "batch_size": len(payload.records),
            "kind": "batch",
        },
    )
    return {
        "predictions": [round(v, 4) for v in values],
        "batch_summary": {
            "count": len(values),
            "mean": round(sum(values) / len(values), 4),
            "min": round(min(values), 4),
            "max": round(max(values), 4),
        },
        "model_version": model_version,
        "latency_ms": latency_ms,
        "inference_source": "sagemaker" if INFERENCE_MODE == "sagemaker" else "local",
    }


@app.get("/model/info")
def model_info():
    """Champion metadata and held-out evaluation metrics."""
    m = STATE["metrics"]
    return {
        "model_version": m["model_version"],
        "model_family": m["model_family"],
        "feature_names": m["feature_names"],
        "eval_rows": m.get("eval_rows"),
        "rmse": m["rmse"],
        "mae": m["mae"],
        "r2": m["r2"],
        "promoted_at": m.get("promoted_at"),
        "trained_at": m.get("trained_at"),
    }


@app.get("/stats")
def stats():
    """Live serving counters (from the audit log) + latest Airflow batch summary."""
    entries = read_prediction_log()

    total_predictions = 0
    total_predictions += sum(1 for e in entries if e.get("kind") == "single")
    total_predictions += sum(
        e.get("batch_size", 0) for e in entries if e.get("kind") == "batch"
    )
    latencies = [e["latency_ms"] for e in entries if "latency_ms" in e]
    mean_latency = round(sum(latencies) / len(latencies), 2) if latencies else 0.0

    batch_stats = None
    if BATCH_STATS_PATH.exists():
        try:
            batch_stats = json.loads(BATCH_STATS_PATH.read_text())
        except json.JSONDecodeError:
            logger.warning("Could not parse %s", BATCH_STATS_PATH)

    return {
        "total_predictions": total_predictions,
        "mean_response_latency_ms": mean_latency,
        "request_count_in_log": len(entries),
        "serving_since": STATE.get("started_at"),
        "batch_scoring_summary": batch_stats,
    }


@app.post("/model/reload")
def model_reload():
    """Hot-reload champion artifacts without restarting the server."""
    previous_version = STATE["metrics"]["model_version"] if STATE["metrics"] else None
    try:
        load_champion()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=500, detail=str(exc))
    new_version = STATE["metrics"]["model_version"]
    logger.info("Reloaded champion: %s -> %s", previous_version, new_version)
    return {
        "status": "reloaded",
        "previous_model_version": previous_version,
        "new_model_version": new_version,
        "model_family": STATE["metrics"]["model_family"],
    }


# --------------------------------------------------------------------------
# Local entry point
# --------------------------------------------------------------------------
if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "app.main:app",
        host=os.getenv("API_HOST", "0.0.0.0"),
        port=int(os.getenv("API_PORT", "8000")),
    )
