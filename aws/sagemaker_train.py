"""SageMaker scikit-learn script-mode entry point for PropVal.

SageMaker runs this file for training with SM_CHANNEL_TRAIN and SM_MODEL_DIR
set. The same file is packaged into the model tarball, so SageMaker re-imports
it for inference and calls model_fn / input_fn / predict_fn / output_fn.
"""

from __future__ import annotations

import json
import os
from io import StringIO
from typing import Any, Dict, List, Sequence

import joblib
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

FEATURE_COLUMNS = [
    "MedInc",
    "HouseAge",
    "AveRooms",
    "AveBedrms",
    "Population",
    "AveOccup",
    "Latitude",
    "Longitude",
]
TARGET_COLUMN = "MedHouseVal"
MODEL_FILENAME = "model.joblib"


def build_pipeline(random_state: int = 42) -> Pipeline:
    """Winning local pipeline: impute, scale, then gradient boosting."""
    return Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            (
                "model",
                HistGradientBoostingRegressor(
                    max_iter=200,
                    learning_rate=0.08,
                    max_depth=8,
                    l2_regularization=0.1,
                    random_state=random_state,
                ),
            ),
        ]
    )


def _find_training_csvs(channel_dir: str) -> List[str]:
    files = [
        os.path.join(channel_dir, name)
        for name in sorted(os.listdir(channel_dir))
        if name.lower().endswith(".csv")
    ]
    if not files:
        raise FileNotFoundError(f"No CSV files found in training channel: {channel_dir}")
    return files


def train() -> None:
    """Train the pipeline from SM_CHANNEL_TRAIN and save it to SM_MODEL_DIR."""
    channel_dir = os.environ.get("SM_CHANNEL_TRAIN", "data")
    model_dir = os.environ.get("SM_MODEL_DIR", "model")
    os.makedirs(model_dir, exist_ok=True)

    frames = [pd.read_csv(path) for path in _find_training_csvs(channel_dir)]
    data = pd.concat(frames, ignore_index=True)

    missing = [col for col in FEATURE_COLUMNS + [TARGET_COLUMN] if col not in data.columns]
    if missing:
        raise ValueError(f"Training data is missing columns: {missing}")
    if data[FEATURE_COLUMNS + [TARGET_COLUMN]].isnull().any().any():
        raise ValueError("Training data contains null values")

    pipeline = build_pipeline(random_state=42)
    pipeline.fit(data[FEATURE_COLUMNS], data[TARGET_COLUMN])

    output_path = os.path.join(model_dir, MODEL_FILENAME)
    joblib.dump(pipeline, output_path)
    print(f"Trained HistGradientBoosting pipeline on {len(data):,} rows -> {output_path}")


def model_fn(model_dir: str) -> Pipeline:
    """Load the serialized pipeline from the model directory."""
    return joblib.load(os.path.join(model_dir, MODEL_FILENAME))


def input_fn(request_body: str | bytes, content_type: str = "application/json") -> pd.DataFrame:
    """Parse application/json instances/records or CSV into an ordered frame."""
    mime = (content_type or "application/json").split(";")[0].strip().lower()

    if mime == "text/csv":
        if isinstance(request_body, bytes):
            request_body = request_body.decode("utf-8")
        frame = pd.read_csv(StringIO(request_body))
        return frame[FEATURE_COLUMNS]

    if mime != "application/json":
        raise ValueError(f"Unsupported content type: {content_type}")

    if isinstance(request_body, bytes):
        request_body = request_body.decode("utf-8")
    payload: Any = json.loads(request_body)

    if isinstance(payload, dict):
        if "instances" in payload:
            rows = payload["instances"]
        elif "records" in payload:
            rows = payload["records"]
        else:
            rows = [payload]
    elif isinstance(payload, list):
        rows = payload
    else:
        raise ValueError("JSON body must be an object or a list of records")

    if not isinstance(rows, list) or not rows:
        raise ValueError("No records found in request body")

    clean_rows: List[Dict[str, float]] = []
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Each record must be a JSON object")
        missing = [name for name in FEATURE_COLUMNS if name not in row]
        if missing:
            raise ValueError(f"Record is missing features: {missing}")
        clean_rows.append({name: float(row[name]) for name in FEATURE_COLUMNS})

    return pd.DataFrame(clean_rows, columns=FEATURE_COLUMNS)


def predict_fn(input_data: pd.DataFrame, model: Pipeline) -> Sequence[float]:
    """Return model predictions for the parsed input frame."""
    return model.predict(input_data)


def output_fn(prediction: Sequence[float], accept: str = "application/json") -> str:
    """Return predictions as {"predictions": [...]} JSON."""
    return json.dumps({"predictions": [float(value) for value in prediction]})


if __name__ == "__main__":
    train()
