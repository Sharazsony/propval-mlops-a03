"""
DAG 2 — Scheduled Batch Inference and Monitoring Summary.

Runs every six hours (cron "0 */6 * * *"), independently of the retraining
DAG. It guards on the champion artifacts and incoming scoring data, scores
every incoming record with the active champion, then fans out into two
parallel post-processing tasks: saving timestamped predictions and writing
the monitoring summary that the FastAPI /stats endpoint consumes.
"""

from __future__ import annotations

import json
import os
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

import joblib
import pandas as pd
from airflow.sdk import dag, task
from pendulum import datetime as pendulum_datetime

# Make include/ importable no matter where the DAG file is executed from.
for _p in {"/usr/local/airflow", str(Path(__file__).resolve().parents[1])}:
    if _p not in sys.path:
        sys.path.insert(0, _p)

from include.ml.preprocess import FEATURE_COLUMNS, validate_dataframe  # noqa: E402

DATA_DIR = Path(os.environ.get("PROVAL_DATA_DIR", "/usr/local/airflow/data"))
ARTIFACTS_DIR = Path(os.environ.get("PROVAL_ARTIFACTS_DIR", "/usr/local/airflow/artifacts"))

CHAMPION_MODEL = ARTIFACTS_DIR / "champion" / "model.joblib"
CHAMPION_METRICS = ARTIFACTS_DIR / "champion" / "metrics.json"
INCOMING_CSV = DATA_DIR / "incoming_scoring.csv"


@dag(
    dag_id="batch_scoring_pipeline",
    schedule="0 */6 * * *",
    start_date=pendulum_datetime(2025, 1, 1, tz="UTC"),
    catchup=False,
    default_args={
        "owner": "propval",
        "retries": 2,
        "retry_delay": 30,
    },
    tags=["batch-scoring", "monitoring"],
    doc_md=__doc__,
)
def batch_scoring_pipeline():
    # ------------------------------------------------------------------
    # 1. Pre-flight guard
    # ------------------------------------------------------------------
    @task
    def check_inputs_and_model() -> int:
        """Confirm champion artifacts and incoming data exist and pass schema checks."""
        for required in (CHAMPION_MODEL, CHAMPION_METRICS, INCOMING_CSV):
            if not required.exists():
                raise FileNotFoundError(f"Required input missing: {required}")

        df = pd.read_csv(INCOMING_CSV)
        # incoming_scoring.csv has no target column.
        validate_dataframe(df, require_target=False)
        if list(df.columns) != FEATURE_COLUMNS:
            raise ValueError(
                f"Column order mismatch in incoming_scoring.csv: {list(df.columns)}"
            )

        metrics = json.loads(CHAMPION_METRICS.read_text())
        print(
            f"Pre-flight OK: {len(df):,} incoming rows, champion "
            f"v{metrics['model_version']} loaded from {CHAMPION_MODEL}"
        )
        return len(df)

    # ------------------------------------------------------------------
    # 2. Batch inference
    # ------------------------------------------------------------------
    @task
    def run_batch_inference(n_rows: int, **context) -> dict:
        """Load the active champion and score every incoming row."""
        model = joblib.load(CHAMPION_MODEL)
        metrics = json.loads(CHAMPION_METRICS.read_text())

        df = pd.read_csv(INCOMING_CSV)
        preds = model.predict(df[FEATURE_COLUMNS])

        # Persist a temporary scored frame for the two downstream tasks and
        # only pass its path (plus a small summary) through XCom.
        run_id = re.sub(r"[^A-Za-z0-9_.-]+", "_", context["run_id"])[:120]
        tmp_path = ARTIFACTS_DIR / "predictions" / f"_tmp_{run_id}.csv"
        tmp_path.parent.mkdir(parents=True, exist_ok=True)
        scored = df.copy()
        scored["predicted_median_value"] = preds
        scored.to_csv(tmp_path, index=False)

        print(
            f"Scored {len(scored):,} rows with champion v{metrics['model_version']}"
        )
        return {
            "tmp_scored_path": str(tmp_path),
            "model_version": metrics["model_version"],
            "record_count": int(len(scored)),
            "run_id": run_id,
        }

    # ------------------------------------------------------------------
    # 3. Parallel post-processing (fan-out)
    # ------------------------------------------------------------------
    @task
    def save_batch_predictions(inference: dict) -> str:
        """Write the timestamped predictions file artifacts/predictions/batch_<run_id>.csv."""
        src = pd.read_csv(inference["tmp_scored_path"])
        out_path = (
            ARTIFACTS_DIR / "predictions" / f"batch_{inference['run_id']}.csv"
        )
        src.to_csv(out_path, index=False)

        print(f"Saved {len(src):,} predictions -> {out_path}")
        return str(out_path)

    @task
    def compute_monitoring_stats(inference: dict) -> dict:
        """Compute monitoring summary and write artifacts/batch_stats.json."""
        scored = pd.read_csv(inference["tmp_scored_path"])
        preds = scored["predicted_median_value"]

        extremes = int(((preds < 0.5) | (preds > 5.0)).sum())
        stats = {
            "record_count": int(len(preds)),
            "mean_prediction": round(float(preds.mean()), 4),
            "min_prediction": round(float(preds.min()), 4),
            "max_prediction": round(float(preds.max()), 4),
            "extreme_prediction_count": extremes,
            "model_version": inference["model_version"],
            "generated_at": datetime.now(timezone.utc).isoformat(),
        }

        out_path = ARTIFACTS_DIR / "batch_stats.json"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(stats, indent=2))
        print(f"Monitoring stats written -> {out_path}: {stats}")
        return stats

    # Wire up: guard -> inference -> fan-out to the two post-processing tasks.
    n_rows = check_inputs_and_model()
    inference = run_batch_inference(n_rows)

    saved = save_batch_predictions(inference)
    monitored = compute_monitoring_stats(inference)

    # Data dependencies already create the fan-out (inference -> saved, monitored);
    # the variables are kept so the dependency graph is explicit in the code.


batch_scoring_pipeline()
