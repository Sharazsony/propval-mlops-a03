"""Invoke the deployed SageMaker serverless endpoint with one sample record.

Usage:
    python aws/invoke_endpoint.py --endpoint-name propval-housing-serverless --region ap-southeast-2
"""

from __future__ import annotations

import argparse
import json
import time

import boto3
from botocore.exceptions import BotoCoreError, ClientError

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


def main() -> None:
    parser = argparse.ArgumentParser(description="Invoke the PropVal SageMaker endpoint.")
    parser.add_argument(
        "--endpoint-name",
        default="propval-housing-serverless",
        help="SageMaker endpoint name (default: propval-housing-serverless).",
    )
    parser.add_argument("--region", default="ap-southeast-2", help="AWS region (default: ap-southeast-2).")
    args = parser.parse_args()

    runtime = boto3.client("sagemaker-runtime", region_name=args.region)
    body = json.dumps({"instances": [SAMPLE_RECORD]})

    started = time.perf_counter()
    try:
        response = runtime.invoke_endpoint(
            EndpointName=args.endpoint_name,
            ContentType="application/json",
            Accept="application/json",
            Body=body,
        )
        raw = response["Body"].read().decode("utf-8")
    except (ClientError, BotoCoreError) as exc:
        print(f"Invocation failed: {exc}")
        raise SystemExit(1) from exc
    latency_ms = (time.perf_counter() - started) * 1000

    print(f"Endpoint : {args.endpoint_name}")
    print(f"Latency  : {latency_ms:.2f} ms")
    print(f"Raw body : {raw}")
    try:
        parsed = json.loads(raw)
        predictions = parsed.get("predictions", parsed)
        print(f"Prediction: {predictions}")
    except ValueError:
        print("Prediction: could not parse response as JSON")


if __name__ == "__main__":
    main()
