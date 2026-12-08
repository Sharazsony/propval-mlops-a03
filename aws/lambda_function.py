"""AWS Lambda proxy for the PropVal FastAPI service on EC2.

Uses only the Python 3.12 standard library so the function can be deployed
without a dependency layer. It works behind a Lambda Function URL and also
accepts a plain dict when invoked directly from the console.

Flow:
    Function URL / direct event -> validate 8 feature keys ->
    POST <EC2_API_URL>/predict -> return upstream JSON + proxy latency.
"""

from __future__ import annotations

import base64
import json
import os
import time
import urllib.error
import urllib.request
from typing import Any, Dict, List, Tuple

FEATURE_KEYS: List[str] = [
    "MedInc",
    "HouseAge",
    "AveRooms",
    "AveBedrms",
    "Population",
    "AveOccup",
    "Latitude",
    "Longitude",
]

REQUEST_TIMEOUT_SECONDS = 20


def _json_response(status_code: int, payload: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "statusCode": status_code,
        "headers": {
            "Content-Type": "application/json",
            "Access-Control-Allow-Origin": "*",
        },
        "body": json.dumps(payload),
        "isBase64Encoded": False,
    }


def _read_event_body(event: Dict[str, Any]) -> Tuple[Dict[str, Any] | None, str]:
    """Return (parsed payload, error message) for Function URL or direct events."""
    body: Any = event.get("body") if isinstance(event, dict) else event

    if isinstance(body, dict):
        return body, ""
    if body is None:
        return None, "Request body is empty"

    if isinstance(body, bytes):
        body = body.decode("utf-8")
    if not isinstance(body, str):
        return None, "Request body must be a JSON object"

    if event.get("isBase64Encoded"):
        try:
            body = base64.b64decode(body).decode("utf-8")
        except (ValueError, UnicodeDecodeError):
            return None, "Request body is not valid base64"

    try:
        parsed = json.loads(body)
    except ValueError:
        return None, "Request body is not valid JSON"
    if not isinstance(parsed, dict):
        return None, "Request body must be a JSON object"
    return parsed, ""


def _validate_payload(payload: Dict[str, Any]) -> str:
    missing = [key for key in FEATURE_KEYS if key not in payload]
    if missing:
        return "Missing required feature keys: " + ", ".join(missing)

    not_numeric = []
    for key in FEATURE_KEYS:
        value = payload[key]
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            not_numeric.append(key)
    if not_numeric:
        return "Feature values must be numeric: " + ", ".join(not_numeric)
    return ""


def lambda_handler(event: Dict[str, Any], context: Any = None) -> Dict[str, Any]:
    """Validate the request, forward it to EC2, and return the combined result."""
    payload, body_error = _read_event_body(event)
    if body_error:
        print(f"[proxy] validation failed: {body_error}")
        return _json_response(400, {"error": body_error})

    assert payload is not None
    validation_error = _validate_payload(payload)
    if validation_error:
        print(f"[proxy] validation failed: {validation_error}")
        return _json_response(400, {"error": validation_error})

    base_url = os.environ.get("EC2_API_URL", "").rstrip("/")
    if not base_url:
        message = "EC2_API_URL environment variable is not configured"
        print(f"[proxy] {message}")
        return _json_response(500, {"error": message})

    target_url = f"{base_url}/predict"
    request = urllib.request.Request(
        target_url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", "Accept": "application/json"},
        method="POST",
    )

    started = time.perf_counter()
    try:
        with urllib.request.urlopen(request, timeout=REQUEST_TIMEOUT_SECONDS) as response:
            status_code = getattr(response, "status", 200)
            raw_body = response.read()
    except urllib.error.HTTPError as exc:
        status_code = exc.code
        raw_body = exc.read()
    except urllib.error.URLError as exc:
        latency_ms = (time.perf_counter() - started) * 1000
        message = f"Could not reach the EC2 API: {exc.reason}"
        print(f"[proxy] status=502 latency_ms={latency_ms:.2f} error={message}")
        return _json_response(502, {"error": message})
    except TimeoutError:
        latency_ms = (time.perf_counter() - started) * 1000
        print(f"[proxy] status=504 latency_ms={latency_ms:.2f} error=timeout")
        return _json_response(504, {"error": "The EC2 API request timed out"})

    latency_ms = (time.perf_counter() - started) * 1000
    print(f"[proxy] status={status_code} latency_ms={latency_ms:.2f}")

    try:
        upstream = json.loads(raw_body.decode("utf-8"))
    except (ValueError, UnicodeDecodeError):
        upstream = {"raw_response": raw_body.decode("utf-8", errors="replace")}

    if isinstance(upstream, dict):
        combined: Dict[str, Any] = dict(upstream)
    else:
        combined = {"upstream_response": upstream}
    combined["lambda_status_code"] = status_code
    combined["lambda_latency_ms"] = round(latency_ms, 2)

    return _json_response(status_code, combined)
