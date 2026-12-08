"""
DAG 1 — Automated Retraining and Champion-Challenger Promotion.

Daily pipeline that merges the baseline training data with the newly arrived
market batch, trains two challenger models in parallel (RandomForest and
HistGradientBoosting), evaluates both on the fixed holdout set, and promotes
the best challenger only when it beats the current champion by a clear margin.

Paths point at the Astro container layout (/usr/local/airflow/...). The host
repository folders data/ and artifacts/ are mounted over these paths via
docker-compose.override.yml, so the FastAPI service on the host always sees
the freshly promoted champion.
"""

from __future__ import annotations

import json
import joblib
import os
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from airflow.sdk import dag, task, TriggerRule
from pendulum import datetime as pendulum_datetime
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Make include/ importable no matter where the DAG file is executed from.
for _p in {"/usr/local/airflow", str(Path(__file__).resolve().parents[1])}:
    if _p not in sys.path:
        sys.path.insert(0, _p)

from include.ml.preprocess import (  # noqa: E402
    FEATURE_COLUMNS,
    TARGET_COLUMN,
    split_features_target,
    validate_dataframe,
)
from include.ml.train import build_model_pipeline  # noqa: E402

DATA_DIR = Path(os.environ.get("PROVAL_DATA_DIR", "/usr/local/airflow/data"))
ARTIFACTS_DIR = Path(os.environ.get("PROVAL_ARTIFACTS_DIR", "/usr/local/airflow/artifacts"))

CHAMPION_DIR = ARTIFACTS_DIR / "champion"
ARCHIVE_DIR = ARTIFACTS_DIR / "archive"
CHALLENGER_DIR = ARTIFACTS_DIR / "challenger"


@dag(
    dag_id="retrain_and_promote_pipeline",
    schedule="@daily",
    start_date=pendulum_datetime(2025, 1, 1, tz="UTC"),
    catchup=False,
    default_args={
        "owner": "propval",
        "retries": 2,
        "retry_delay": 30,
    },
    tags=["retraining", "promotion"],
    doc_md=__doc__,
)
def retrain_and_promote_pipeline():
    # ------------------------------------------------------------------
    # 1. Data ingestion and validation
    # ------------------------------------------------------------------
    @task
    def merge_and_validate() -> str:
        """Merge baseline + new batch, validate the schema, persist combined table."""
        baseline = pd.read_csv(DATA_DIR / "baseline_train.csv")
        new_batch = pd.read_csv(DATA_DIR / "new_batch.csv")

        combined = pd.concat([baseline, new_batch], ignore_index=True)
        # Full schema + null + domain-range validation before training.
        validate_dataframe(combined, require_target=True)

        out_path = DATA_DIR / "combined_train.csv"
        combined.to_csv(out_path, index=False)
        print(
            f"Validated combined training table: {len(combined):,} rows "
            f"({len(baseline):,} baseline + {len(new_batch):,} new) -> {out_path}"
        )
        return str(out_path)

    # ------------------------------------------------------------------
    # 2. Parallel candidate training
    # ------------------------------------------------------------------
    @task
    def train_model_a(combined_path: str, **context) -> dict:
        """Model A: RandomForestRegressor pipeline (random_state=42)."""
        import time
        stamp = str(int(time.time() * 1000))
        model = build_model_pipeline("random_forest", random_state=42)
        df = pd.read_csv(combined_path)
        X, y = split_features_target(df)
        model.fit(X, y)

        model_path = CHALLENGER_DIR / f"model_a_rf_{stamp}.joblib"
        model_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(model, model_path)
        return {
            "model_path": str(model_path),
            "model_family": "RandomForestRegressor",
            "train_rows": len(df),
        }

    @task
    def train_model_b(combined_path: str, **context) -> dict:
        """Model B: HistGradientBoostingRegressor pipeline (random_state=42)."""
        import time
        stamp = str(int(time.time() * 1000))
        model = build_model_pipeline("hist_gb", random_state=42)
        df = pd.read_csv(combined_path)
        X, y = split_features_target(df)
        model.fit(X, y)

        model_path = CHALLENGER_DIR / f"model_b_hgb_{stamp}.joblib"
        model_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(model, model_path)
        return {
            "model_path": str(model_path),
            "model_family": "HistGradientBoostingRegressor",
            "train_rows": len(df),
        }

    # ------------------------------------------------------------------
    # 3. Candidate evaluation on the fixed holdout set
    # ------------------------------------------------------------------
    @task
    def evaluate_candidate(candidate: dict) -> dict:
        """Score one candidate on eval_holdout.csv; return a lightweight XCom summary."""
        model = joblib.load(candidate["model_path"])
        eval_df = pd.read_csv(DATA_DIR / "eval_holdout.csv")
        X_eval, y_eval = split_features_target(eval_df)

        preds = model.predict(X_eval)
        summary = {
            **candidate,
            "rmse": round(float(np.sqrt(mean_squared_error(y_eval, preds))), 4),
            "mae": round(float(mean_absolute_error(y_eval, preds)), 4),
            "r2": round(float(r2_score(y_eval, preds)), 4),
            "eval_rows": len(eval_df),
        }
        print(
            f"Candidate {candidate['model_family']} -> "
            f"RMSE {summary['rmse']} | MAE {summary['mae']} | R2 {summary['r2']}"
        )
        return summary

    # ------------------------------------------------------------------
    # 4. Best challenger selection
    # ------------------------------------------------------------------
    @task
    def select_best_challenger(eval_a: dict, eval_b: dict) -> dict:
        """Pick the challenger with the higher held-out R2."""
        best = eval_a if eval_a["r2"] >= eval_b["r2"] else eval_b
        print(
            f"Best challenger: {best['model_family']} "
            f"(R2 {best['r2']} vs "
            f"{(eval_b if best is eval_a else eval_a)['r2']})"
        )
        return best

    # ------------------------------------------------------------------
    # 5. Champion-vs-challenger branching
    # ------------------------------------------------------------------
    @task.branch
    def decide_promotion(best: dict) -> str:
        """Promote only if best challenger reaches R2 >= 0.78 and dR2 >= 0.005."""
        champion_metrics = json.loads((CHAMPION_DIR / "metrics.json").read_text())
        champion_r2 = float(champion_metrics["r2"])

        delta = best["r2"] - champion_r2
        print(
            f"Champion v{champion_metrics['model_version']} R2={champion_r2} vs "
            f"challenger {best['model_family']} R2={best['r2']} (dR2={delta:+.4f})"
        )

        if best["r2"] >= 0.78 and delta >= 0.005:
            print("Decision: promote challenger.")
            return "promote_challenger"
        print(
            "Decision: keep current champion "
            "(R2 threshold 0.78 not met or improvement below +0.005)."
        )
        return "keep_current_champion"

    @task
    def promote_challenger(best: dict) -> dict:
        """Archive the old champion and install the winning challenger."""
        champion_metrics = json.loads((CHAMPION_DIR / "metrics.json").read_text())
        old_version = champion_metrics["model_version"]

        # Archive the current champion under artifacts/archive/v<old>/.
        archive_path = ARCHIVE_DIR / f"v{old_version}"
        archive_path.mkdir(parents=True, exist_ok=True)
        if (CHAMPION_DIR / "model.joblib").exists():
            shutil.copy2(
                CHAMPION_DIR / "model.joblib", archive_path / "model.joblib"
            )
        shutil.copy2(
            CHAMPION_DIR / "metrics.json", archive_path / "metrics.json"
        )

        # Install the challenger as the new champion with an incremented version.
        new_version = f"{int(old_version.split('.')[0]) + 1}.0.0"
        dest_model = CHAMPION_DIR / "model.joblib"
        # Read source and write directly to avoid permission issues with Docker volume mounts.
        with open(best["model_path"], "rb") as src:
            with open(dest_model, "wb") as dst:
                dst.write(src.read())

        now = datetime.now(timezone.utc).isoformat()
        new_metrics = {
            "model_version": new_version,
            "model_family": best["model_family"],
            "feature_names": FEATURE_COLUMNS,
            "eval_rows": best["eval_rows"],
            "rmse": best["rmse"],
            "mae": best["mae"],
            "r2": best["r2"],
            "random_state": 42,
            "trained_at": now,
            "promoted_at": now,
        }
        (CHAMPION_DIR / "metrics.json").write_text(json.dumps(new_metrics, indent=2))

        # The promoted model was trained inside this run; keep only what we need.
        print(
            f"Promoted {best['model_family']} as v{new_version} "
            f"(R2 {best['r2']}, previous v{old_version} archived at {archive_path})"
        )
        return {"action": "promoted", "model_version": new_version, **best}

    @task
    def keep_current_champion(best: dict) -> dict:
        """Log the comparison and leave artifacts/champion/ untouched."""
        champion_metrics = json.loads((CHAMPION_DIR / "metrics.json").read_text())
        print(
            "Keeping current champion "
            f"v{champion_metrics['model_version']} ({champion_metrics['model_family']}, "
            f"R2 {champion_metrics['r2']}). Challenger "
            f"{best['model_family']} (R2 {best['r2']}) did not clear both promotion "
            "gates: R2 >= 0.78 AND dR2 >= +0.005 over the champion."
        )
        return {
            "action": "kept",
            "model_version": champion_metrics["model_version"],
        }

    # ------------------------------------------------------------------
    # 6. Join task — runs regardless of which branch was taken
    # ------------------------------------------------------------------
    @task(trigger_rule=TriggerRule.NONE_FAILED_MIN_ONE_SUCCESS)
    def log_pipeline_summary(best: dict) -> None:
        """Final summary line; executes after either branch outcome.

        The branch task that was skipped never wrote an XCom, so pull both
        outcomes with plain xcom_pull (which returns None for missing XComs)
        instead of resolving them as XComArgs.
        """
        from airflow.sdk import get_current_context

        ti = get_current_context()["ti"]
        promote = ti.xcom_pull(task_ids="promote_challenger")
        keep = ti.xcom_pull(task_ids="keep_current_champion")
        outcome = promote or keep
        print("=" * 60)
        print("RETRAINING PIPELINE SUMMARY")
        print(f"  best challenger      : {best['model_family']} (R2 {best['r2']})")
        print(f"  outcome              : {outcome['action']}")
        print(f"  active model_version : {outcome['model_version']}")
        print("=" * 60)

    merged_path = merge_and_validate()
    cand_a = train_model_a(merged_path)
    cand_b = train_model_b(merged_path)
    eval_a = evaluate_candidate(cand_a)
    eval_b = evaluate_candidate(cand_b)
    best = select_best_challenger(eval_a, eval_b)

    branch = decide_promotion(best)
    promoted = promote_challenger(best)
    kept = keep_current_champion(best)

    branch >> [promoted, kept]

    summary = log_pipeline_summary(best)
    [promoted, kept] >> summary


retrain_and_promote_pipeline()
