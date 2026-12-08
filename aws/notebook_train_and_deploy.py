"""Train the PropVal model on a SageMaker notebook instance and deploy it.

Run this from the cloned repository root on the notebook instance:

    cd ~/SageMaker/propval-mlops-a03 && git pull && source activate python3 \
        && pip install -q "numpy<2" "scikit-learn==1.2.1" "sagemaker>=2.200,<3" \
        && python aws/notebook_train_and_deploy.py \
            --s3-data s3://sagemaker-ap-southeast-2-372811096748/propval-a03/data/

The script loads the existing deterministic 60/20/10/10 split CSVs (the same
files the Airflow DAG uses), trains the winning HistGradientBoosting pipeline,
writes model.tar.gz to the default SageMaker session bucket, deploys it as a
serverless endpoint, and invokes it once.

No dataset download is attempted: sklearn 1.2.1's fetch_california_housing
points at a dead figshare URL that now returns HTTP 403, so the split CSVs are
read from --data-dir, optionally synced from S3 first via --s3-data.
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


SPLIT_FILES = ("baseline_train.csv", "new_batch.csv", "eval_holdout.csv")


def download_splits_from_s3(s3_data: str, data_dir: Path, boto_session) -> None:
    """Download the three split CSVs from an S3 prefix into data_dir."""
    s3 = boto_session.client("s3")
    prefix = s3_data[len("s3://") :].strip("/")
    bucket, _, key_prefix = prefix.partition("/")
    if not bucket or not key_prefix:
        sys.exit(f"Invalid --s3-data URI: {s3_data!r}")

    data_dir.mkdir(parents=True, exist_ok=True)
    for name in SPLIT_FILES:
        uri = f"s3://{bucket}/{key_prefix.rstrip('/')}/{name}"
        print(f"Downloading {uri}")
        s3.download_file(bucket, f"{key_prefix.rstrip('/')}/{name}", str(data_dir / name))
        print(f"S3 data used: {uri}")


def load_splits(
    data_dir: Path, s3_data: str = "", boto_session=None
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load the existing 60/20/10/10 split (same files the Airflow DAG uses).

    The California housing dataset is NOT downloaded: sklearn 1.2.1's
    fetch_california_housing uses a dead figshare URL (HTTP 403). If
    --s3-data is given, the three split CSVs are first downloaded from that
    S3 prefix into --data-dir.
    """
    if s3_data:
        if not s3_data.startswith("s3://"):
            sys.exit(f"--s3-data must be an s3:// URI, got: {s3_data!r}")
        download_splits_from_s3(s3_data, data_dir, boto_session or boto3.Session())

    missing = [name for name in SPLIT_FILES if not (data_dir / name).is_file()]
    if missing:
        sys.exit(
            f"Missing split file(s) {missing} in {data_dir}/.\n"
            "The notebook no longer downloads the California housing dataset "
            "(sklearn 1.2.1 fetch_california_housing fails with HTTP 403 on "
            "the retired figshare URL).\n"
            "Fix: upload baseline_train.csv, new_batch.csv and "
            "eval_holdout.csv to S3 and pass --s3-data, or generate them "
            "locally with:\n"
            "  python include/ml/load_data.py --output-dir data --seed 42\n"
            "then copy them into the notebook and use --data-dir."
        )

    baseline = pd.read_csv(data_dir / "baseline_train.csv")
    new_batch = pd.read_csv(data_dir / "new_batch.csv")
    eval_holdout = pd.read_csv(data_dir / "eval_holdout.csv")

    required = set(FEATURE_COLUMNS) | {TARGET_COLUMN}
    for split_name, frame in (
        ("baseline_train", baseline),
        ("new_batch", new_batch),
        ("eval_holdout", eval_holdout),
    ):
        absent = required - set(frame.columns)
        if absent:
            sys.exit(
                f"{split_name} is missing expected columns {sorted(absent)}; "
                f"found {list(frame.columns)}"
            )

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
    parser.add_argument(
        "--data-dir",
        default="data",
        help=(
            "Local directory holding baseline_train.csv, new_batch.csv and "
            "eval_holdout.csv (default: data)."
        ),
    )
    parser.add_argument(
        "--s3-data",
        default="",
        help=(
            "Optional s3:// prefix holding the three split CSVs; they are "
            "downloaded into --data-dir before training "
            "(e.g. s3://sagemaker-ap-southeast-2-372811096748/propval-a03/data/)."
        ),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    ensure_sklearn_version()

    boto_session = (
        boto3.Session(region_name=args.region) if args.region else boto3.Session()
    )
    sagemaker_session = sagemaker.Session(boto_session=boto_session)

    train_df, eval_holdout = load_splits(
        data_dir=Path(args.data_dir),
        s3_data=args.s3_data,
        boto_session=boto_session,
    )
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
