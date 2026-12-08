"""Train the PropVal model on a SageMaker notebook instance and deploy it.

Run this from the cloned repository root on the notebook instance:

    cd ~/SageMaker/propval-mlops-a03 && source activate python3 \
        && pip install -q "numpy<2" "scikit-learn==1.2.1" "sagemaker>=2.200,<3" \
        && python aws/notebook_train_and_deploy.py

The script rebuilds the deterministic 60/20/10/10 split, trains the winning
HistGradientBoosting pipeline, writes model.tar.gz to the default SageMaker
session bucket, deploys it as a serverless endpoint, and invokes it once.
"""

from __future__ import annotations

import argparse
import json
import sys
import tarfile
import tempfile
import time
from pathlib import Path

import boto3
import joblib
import numpy as np
import pandas as pd
import sagemaker
from sagemaker.serverless import ServerlessInferenceConfig
from sagemaker.sklearn.model import SKLearnModel
from sklearn.datasets import fetch_california_housing
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

# Reuse the feature list, model filename and serving hooks from the script that
# SageMaker packages into the endpoint. Importing the module is safe because it
# only trains under its own __main__ guard.
from sagemaker_train import (
    FEATURE_COLUMNS,
    MODEL_FILENAME,
    TARGET_COLUMN,
    input_fn,
    model_fn,
    output_fn,
    predict_fn,
)

EXPECTED_SKLEARN = "1.2.1"
S3_PREFIX = "propval-a03/model"
SAMPLE_RECORD = {
    "MedInc": 8.3252,
    "HouseAge": 41.0,
    "AveRooms": 6.9841,
    "AveBedrms": 1.0238,
    "Population": 322.0,
    "AveOccup": 2.5556,
    "Latitude": 37.88,
    "Longitude": -122.23,
}


def ensure_sklearn_version() -> None:
    """The sklearn 1.2-1 serving container ships scikit-learn 1.2.1."""
    import sklearn

    if sklearn.__version__ != EXPECTED_SKLEARN:
        sys.exit(
            "This notebook must pickle the model with scikit-learn "
            f"{EXPECTED_SKLEARN} so the SageMaker sklearn 1.2-1 container can "
            f"load it (found {sklearn.__version__}).\n"
            "Run this first, then try again:\n"
            '  source activate python3 && pip install -q "numpy<2" "scikit-learn==1.2.1" '
            '"sagemaker>=2.200,<3"'
        )


def split_dataset(seed: int = 42) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Rebuild the same 60/20/10/10 split as include/ml/load_data.py."""
    dataset = fetch_california_housing(as_frame=True)
    df = dataset.frame.copy()

    rng = np.random.default_rng(seed)
    shuffled_index = rng.permutation(len(df))
    df = df.iloc[shuffled_index].reset_index(drop=True)

    n = len(df)
    n_base = int(n * 0.60)
    n_new = int(n * 0.20)
    n_eval = int(n * 0.10)

    baseline = df.iloc[:n_base]
    new_batch = df.iloc[n_base : n_base + n_new]
    eval_holdout = df.iloc[n_base + n_new : n_base + n_new + n_eval]

    train_df = pd.concat([baseline, new_batch], ignore_index=True)
    return train_df, eval_holdout


def build_pipeline(random_state: int = 42) -> Pipeline:
    """Winning local pipeline from include/ml/train.py (hist_gb)."""
    return Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            (
                "model",
                HistGradientBoostingRegressor(
                    max_iter=300,
                    learning_rate=0.06,
                    max_depth=None,
                    l2_regularization=0.1,
                    random_state=random_state,
                ),
            ),
        ]
    )


def evaluate(model: Pipeline, eval_holdout: pd.DataFrame) -> None:
    """Print RMSE, MAE and R2 on the fixed evaluation split."""
    X_eval = eval_holdout[FEATURE_COLUMNS]
    y_eval = eval_holdout[TARGET_COLUMN]
    predictions = model.predict(X_eval)

    rmse = float(np.sqrt(mean_squared_error(y_eval, predictions)))
    mae = float(mean_absolute_error(y_eval, predictions))
    r2 = float(r2_score(y_eval, predictions))

    print("Evaluation on eval_holdout:")
    print(f"  RMSE: {rmse:.4f}")
    print(f"  MAE : {mae:.4f}")
    print(f"  R2  : {r2:.4f}")


def verify_serving_functions(model_dir: Path) -> None:
    """Load the saved model through the serving hooks used by the endpoint."""
    loaded_model = model_fn(str(model_dir))
    payload = json.dumps({"instances": [SAMPLE_RECORD]}).encode("utf-8")
    frame = input_fn(payload, "application/json")
    predictions = predict_fn(frame, loaded_model)
    body = output_fn(predictions, "application/json")
    print(f"Serving self-check: {body}")


def build_model_tarball(model: Pipeline) -> tuple[Path, Path]:
    """Write model.joblib, verify it loads, then pack model.tar.gz."""
    model_dir = Path(tempfile.mkdtemp(prefix="propval-model-"))
    joblib.dump(model, model_dir / MODEL_FILENAME)

    verify_serving_functions(model_dir)

    tar_path = model_dir / "model.tar.gz"
    with tarfile.open(tar_path, "w:gz") as tar:
        tar.add(model_dir / MODEL_FILENAME, arcname=MODEL_FILENAME)
    return model_dir, tar_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train and deploy the PropVal model from a SageMaker notebook."
    )
    parser.add_argument(
        "--endpoint-name",
        default="propval-housing-serverless",
        help="Serverless endpoint name (default: propval-housing-serverless).",
    )
    parser.add_argument(
        "--region",
        default=None,
        help="AWS region (default: the notebook instance region).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    ensure_sklearn_version()

    boto_session = (
        boto3.Session(region_name=args.region) if args.region else boto3.Session()
    )
    sagemaker_session = sagemaker.Session(boto_session=boto_session)

    train_df, eval_holdout = split_dataset(seed=42)
    print(f"Training rows: {len(train_df):,} | eval rows: {len(eval_holdout):,}")

    model = build_pipeline(random_state=42)
    model.fit(train_df[FEATURE_COLUMNS], train_df[TARGET_COLUMN])
    evaluate(model, eval_holdout)

    _, tar_path = build_model_tarball(model)

    bucket = sagemaker_session.default_bucket()
    model_uri = sagemaker_session.upload_data(
        path=str(tar_path), bucket=bucket, key_prefix=S3_PREFIX
    )
    print(f"Model tarball uploaded to: {model_uri}")

    sklearn_model = SKLearnModel(
        model_data=model_uri,
        role=sagemaker.get_execution_role(),
        entry_point="sagemaker_train.py",
        source_dir="aws",
        framework_version="1.2-1",
        py_version="py3",
        sagemaker_session=sagemaker_session,
    )
    serverless_config = ServerlessInferenceConfig(
        memory_size_in_bytes=2048,
        max_concurrency=2,
    )

    print(f"Deploying serverless endpoint: {args.endpoint_name}")
    predictor = sklearn_model.deploy(
        serverless_inference_config=serverless_config,
        endpoint_name=args.endpoint_name,
        wait=True,
    )

    endpoint_name = predictor.endpoint_name
    endpoint_status = sagemaker_session.sagemaker_client.describe_endpoint(
        EndpointName=endpoint_name
    )["EndpointStatus"]
    print(f"Endpoint name  : {endpoint_name}")
    print(f"Endpoint status: {endpoint_status}")

    invoke_client = boto_session.client("sagemaker-runtime")
    payload = json.dumps({"instances": [SAMPLE_RECORD]})
    start = time.perf_counter()
    response = invoke_client.invoke_endpoint(
        EndpointName=endpoint_name,
        ContentType="application/json",
        Accept="application/json",
        Body=payload,
    )
    latency_ms = (time.perf_counter() - start) * 1000.0
    predictions = json.loads(response["Body"].read().decode("utf-8"))

    print(f"Invocation latency: {latency_ms:.2f} ms")
    print(f"Prediction        : {predictions}")


if __name__ == "__main__":
    main()
