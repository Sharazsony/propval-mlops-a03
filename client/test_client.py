"""PropVal Analytics - automated API verification client.

Runs every required check against a running FastAPI instance and prints a
single PASS/FAIL table. Exit code is 1 when any check fails.

Usage:
    python client/test_client.py
    python client/test_client.py --base-url http://54.12.34.56:8000
"""

from __future__ import annotations

import argparse
import sys
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

import requests

FEATURE_NAMES = [
    "MedInc",
    "HouseAge",
    "AveRooms",
    "AveBedrms",
    "Population",
    "AveOccup",
    "Latitude",
    "Longitude",
]

VALID_PAYLOADS: List[Dict[str, float]] = [
    {
        "MedInc": 8.3252,
        "HouseAge": 41.0,
        "AveRooms": 6.9841,
        "AveBedrms": 1.0238,
        "Population": 322.0,
        "AveOccup": 2.5556,
        "Latitude": 37.88,
        "Longitude": -122.23,
    },
    {
        "MedInc": 5.6431,
        "HouseAge": 25.0,
        "AveRooms": 5.8167,
        "AveBedrms": 1.0517,
        "Population": 1129.0,
        "AveOccup": 2.1848,
        "Latitude": 34.19,
        "Longitude": -118.51,
    },
    {
        "MedInc": 3.8462,
        "HouseAge": 18.0,
        "AveRooms": 4.6875,
        "AveBedrms": 1.0298,
        "Population": 621.0,
        "AveOccup": 2.7982,
        "Latitude": 32.72,
        "Longitude": -117.14,
    },
]

INVALID_PAYLOAD = dict(VALID_PAYLOADS[0], MedInc=-2.0)


def check_keys(payload: Dict[str, Any], required: List[str]) -> str:
    missing = [key for key in required if key not in payload]
    return "missing keys: " + ", ".join(missing) if missing else ""


def expect_prediction(payload: Dict[str, Any]) -> str:
    problem = check_keys(payload, ["predicted_median_value", "model_version", "latency_ms"])
    if problem:
        return problem
    if not isinstance(payload["predicted_median_value"], (int, float)):
        return "predicted_median_value is not numeric"
    return ""


def expect_health(payload: Dict[str, Any]) -> str:
    problem = check_keys(payload, ["status", "model_loaded", "model_version"])
    if problem:
        return problem
    if payload.get("model_loaded") is not True:
        return "model_loaded is not true"
    return ""


def expect_model_info(payload: Dict[str, Any]) -> str:
    problem = check_keys(payload, ["model_version", "model_family", "feature_names", "rmse", "mae", "r2"])
    return problem


def expect_batch(payload: Dict[str, Any]) -> str:
    predictions = payload.get("predictions")
    if predictions is None:
        predictions = payload.get("results")
    if not isinstance(predictions, list):
        return "predictions list is missing"
    if len(predictions) < 3:
        return f"expected at least 3 predictions, got {len(predictions)}"
    return ""


def expect_stats(payload: Dict[str, Any]) -> str:
    has_total = "total_predictions" in payload or "total_predictions_served" in payload
    if not has_total:
        return "total predictions counter is missing"
    return ""


def expect_reload(payload: Dict[str, Any]) -> str:
    has_new = "new_model_version" in payload or "model_version" in payload
    if not has_new:
        return "reloaded model version is missing"
    return ""


def run_check(
    session: requests.Session,
    name: str,
    method: str,
    path: str,
    expected_status: int,
    json_body: Optional[Dict[str, Any]] = None,
    validator: Optional[Callable[[Dict[str, Any]], str]] = None,
) -> Dict[str, Any]:
    url = f"{session.base_url}{path}"
    started = time.perf_counter()
    status_text = "ERR"
    detail = ""
    try:
        response = session.request(method, url, json=json_body, timeout=30)
        latency_ms = (time.perf_counter() - started) * 1000
        status_text = str(response.status_code)

        try:
            body = response.json()
        except ValueError:
            body = {}

        if response.status_code != expected_status:
            detail = f"expected {expected_status}, got {response.status_code}"
            if isinstance(body, dict) and body.get("detail"):
                detail += f" ({str(body['detail'])[:120]})"
        elif validator is not None and isinstance(body, dict):
            detail = validator(body)
    except requests.exceptions.RequestException as exc:
        latency_ms = (time.perf_counter() - started) * 1000
        detail = f"request error: {exc}"

    passed = status_text == str(expected_status) and not detail
    return {
        "name": name,
        "method": method,
        "path": path,
        "status": status_text,
        "expected": f"{expected_status}",
        "latency": latency_ms,
        "passed": passed,
        "detail": detail,
    }


def print_table(results: List[Dict[str, Any]]) -> None:
    header = (
        f"{'Check':<34} {'Method':<7} {'Endpoint':<18} "
        f"{'Status':>7} {'Want':>5} {'Latency(ms)':>12} {'Result':>7}"
    )
    print(header)
    print("-" * len(header))
    for item in results:
        latency = f"{item['latency']:.2f}"
        print(
            f"{item['name']:<34} {item['method']:<7} {item['path']:<18} "
            f"{item['status']:>7} {item['expected']:>5} {latency:>12} "
            f"{'PASS' if item['passed'] else 'FAIL':>7}"
        )
        if item["detail"]:
            print(f"    -> {item['detail']}")
    print("-" * len(header))


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify the PropVal FastAPI service.")
    parser.add_argument(
        "--base-url",
        default="http://127.0.0.1:8000",
        help="FastAPI base URL (default: http://127.0.0.1:8000).",
    )
    args = parser.parse_args()

    session = requests.Session()
    session.base_url = args.base_url.rstrip("/")  # type: ignore[attr-defined]

    results: List[Dict[str, Any]] = []
    results.append(run_check(session, "Health check", "GET", "/health", 200, validator=expect_health))
    results.append(run_check(session, "Model metadata", "GET", "/model/info", 200, validator=expect_model_info))

    for index, payload in enumerate(VALID_PAYLOADS, start=1):
        results.append(
            run_check(
                session,
                f"Valid prediction #{index}",
                "POST",
                "/predict",
                200,
                json_body=payload,
                validator=expect_prediction,
            )
        )

    results.append(
        run_check(
            session,
            "Invalid prediction (422)",
            "POST",
            "/predict",
            422,
            json_body=INVALID_PAYLOAD,
        )
    )

    batch_records = VALID_PAYLOADS
    results.append(
        run_check(
            session,
            f"Batch prediction ({len(batch_records)} records)",
            "POST",
            "/predict/batch",
            200,
            json_body={"records": batch_records},
            validator=expect_batch,
        )
    )

    results.append(run_check(session, "Serving stats", "GET", "/stats", 200, validator=expect_stats))
    results.append(run_check(session, "Reload champion", "POST", "/model/reload", 200, json_body={}, validator=expect_reload))

    print(f"\nTarget: {session.base_url}\n")
    print_table(results)

    passed = sum(1 for item in results if item["passed"])
    failed = len(results) - passed
    print(f"Total: {len(results)} checks | Passed: {passed} | Failed: {failed}")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
