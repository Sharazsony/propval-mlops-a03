"""Run a short SageMaker training job and deploy a serverless endpoint.

Merges data/baseline_train.csv with data/new_batch.csv, uploads the combined
training file to the default SageMaker session bucket, trains the script in
aws/sagemaker_train.py with the sklearn 1.2-1 framework, and deploys the
resulting model as a serverless endpoint.

Usage:
    python aws/run_sagemaker_job.py --role-arn arn:aws:iam::123456789012:role/propval-sagemaker
"""

from __future__ import annotations

import argparse
import os
import tempfile
from pathlib import Path

import boto3
import pandas as pd
from sagemaker import Session
from sagemaker.serverless import ServerlessInferenceConfig
from sagemaker.sklearn.estimator import SKLearn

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
REPO_ROOT = Path(__file__).resolve().parents[1]


def build_training_file() -> str:
    """Merge the baseline and new-batch splits into one temporary CSV."""
    baseline_path = REPO_ROOT / "data" / "baseline_train.csv"
    new_batch_path = REPO_ROOT / "data" / "new_batch.csv"

    for path in (baseline_path, new_batch_path):
        if not path.exists():
            raise FileNotFoundError(
                f"Training split not found: {path}. Run include/ml/load_data.py first."
            )

    baseline = pd.read_csv(baseline_path)
    new_batch = pd.read_csv(new_batch_path)
    merged = pd.concat([baseline, new_batch], ignore_index=True)

    missing = [col for col in FEATURE_COLUMNS + [TARGET_COLUMN] if col not in merged.columns]
    if missing:
        raise ValueError(f"Merged training data is missing columns: {missing}")

    temp_dir = tempfile.mkdtemp(prefix="propval-train-")
    train_path = os.path.join(temp_dir, "train.csv")
    merged.to_csv(train_path, index=False)
    print(f"Merged {len(merged):,} rows into {train_path}")
    return train_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and deploy the PropVal model on SageMaker.")
    parser.add_argument("--role-arn", required=True, help="SageMaker execution role ARN.")
    parser.add_argument("--region", default="ap-southeast-2", help="AWS region (default: ap-southeast-2).")
    parser.add_argument(
        "--instance-type",
        default="ml.m5.xlarge",
        help="Training instance type (default: ml.m5.xlarge).",
    )
    parser.add_argument(
        "--endpoint-name",
        default="propval-housing-serverless",
        help="Serverless endpoint name (default: propval-housing-serverless).",
    )
    parser.add_argument("--job-name", default=None, help="Optional training job name.")
    args = parser.parse_args()

    boto_session = boto3.Session(region_name=args.region)
    sagemaker_session = Session(boto_session=boto_session)
    bucket = sagemaker_session.default_bucket()

    train_path = build_training_file()
    train_uri = sagemaker_session.upload_data(
        path=train_path,
        bucket=bucket,
        key_prefix="propval/training",
    )
    print(f"Uploaded training data to {train_uri}")

    estimator = SKLearn(
        entry_point="sagemaker_train.py",
        source_dir=str(REPO_ROOT / "aws"),
        role=args.role_arn,
        instance_type=args.instance_type,
        instance_count=1,
        framework_version="1.2-1",
        py_version="py3",
        sagemaker_session=sagemaker_session,
        output_path=f"s3://{bucket}/propval/output",
        max_run=1800,
        disable_profiler=True,
        debugger_hook_config=False,
    )

    estimator.fit({"train": train_uri}, job_name=args.job_name, wait=True)
    print(f"Training job finished: {estimator.latest_training_job.name}")

    serverless_config = ServerlessInferenceConfig(
        memory_size_in_bytes=2048,
        max_concurrency=2,
    )
    predictor = estimator.deploy(
        serverless_inference_config=serverless_config,
        endpoint_name=args.endpoint_name,
        wait=True,
    )

    print(f"Serverless endpoint is ready: {predictor.endpoint_name}")
    print(f"Model artifact: {estimator.model_data}")


if __name__ == "__main__":
    main()
