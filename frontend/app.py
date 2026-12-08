"""PropVal Analytics - slim Streamlit card.

This page only talks to the FastAPI service over HTTP. It never imports
joblib and never loads a model file, so the same card works locally or
against the EC2 deployment by changing API_BASE_URL.
"""

from __future__ import annotations

import os
import time
from typing import Any, Dict

import requests
import streamlit as st

API_BASE_URL = os.getenv("API_BASE_URL", "http://127.0.0.1:8000").rstrip("/")
REQUEST_TIMEOUT = 15

FEATURE_FIELDS = [
    ("MedInc", "Median income", 8.3252, 0.0001, 50.0, 0.0001),
    ("HouseAge", "House age (years)", 41.0, 0.0, 100.0, 1.0),
    ("AveRooms", "Average rooms", 6.9841, 0.1, 50.0, 0.0001),
    ("AveBedrms", "Average bedrooms", 1.0238, 0.1, 20.0, 0.0001),
    ("Population", "Population", 322.0, 1.0, 50000.0, 1.0),
    ("AveOccup", "Average occupants", 2.5556, 0.1, 50.0, 0.0001),
    ("Latitude", "Latitude", 37.88, 32.0, 42.5, 0.0001),
    ("Longitude", "Longitude", -122.23, -125.0, -114.0, 0.0001),
]


def api_get(path: str) -> requests.Response:
    return requests.get(f"{API_BASE_URL}{path}", timeout=REQUEST_TIMEOUT)


def api_post(path: str, payload: Dict[str, Any] | None = None) -> requests.Response:
    return requests.post(
        f"{API_BASE_URL}{path}", json=payload or {}, timeout=REQUEST_TIMEOUT
    )


def describe_http_error(response: requests.Response) -> str:
    """Turn a FastAPI error response into a short readable message."""
    try:
        body = response.json()
    except ValueError:
        return f"HTTP {response.status_code}: {response.text[:400]}"

    detail = body.get("detail") if isinstance(body, dict) else body
    if isinstance(detail, list):
        lines = []
        for item in detail:
            if isinstance(item, dict):
                location = " -> ".join(str(part) for part in item.get("loc", []))
                message = item.get("msg", "invalid value")
                lines.append(f"{location}: {message}" if location else message)
            else:
                lines.append(str(item))
        return "\n".join(lines) or f"HTTP {response.status_code}"
    if isinstance(detail, dict):
        return str(detail.get("message") or detail)
    return str(detail or f"HTTP {response.status_code}")


def safe_json(response: requests.Response) -> Dict[str, Any]:
    try:
        body = response.json()
    except ValueError:
        return {}
    return body if isinstance(body, dict) else {"data": body}


def show_inputs() -> Dict[str, float]:
    """Render the eight numeric inputs and return them as an ordered dict."""
    values: Dict[str, float] = {}
    left, right = st.columns(2)
    for index, (name, label, default, minimum, maximum, step) in enumerate(
        FEATURE_FIELDS
    ):
        column = left if index % 2 == 0 else right
        values[name] = column.number_input(
            label,
            min_value=float(minimum),
            max_value=float(maximum),
            value=float(default),
            step=float(step),
            format="%.4f",
            key=f"field_{name}",
        )
    return values


def render_stats_card() -> None:
    """Show GET /model/info and GET /stats in one compact card."""
    st.subheader("Model & Batch Stats")
    try:
        info_response = api_get("/model/info")
        stats_response = api_get("/stats")
    except requests.exceptions.RequestException as exc:
        st.warning(f"Could not reach the API at {API_BASE_URL}: {exc}")
        return

    if info_response.status_code != 200:
        st.error(f"/model/info failed: {describe_http_error(info_response)}")
    else:
        info = safe_json(info_response)
        row = st.columns(4)
        row[0].metric("Model version", str(info.get("model_version", "-")))
        row[1].metric("Model family", str(info.get("model_family", "-")))
        row[2].metric("Held-out R2", str(info.get("r2", "-")))
        row[3].metric("Held-out RMSE", str(info.get("rmse", "-")))
        with st.expander("Full model metadata"):
            st.json(info)

    if stats_response.status_code != 200:
        st.error(f"/stats failed: {describe_http_error(stats_response)}")
        return

    stats = safe_json(stats_response)
    total_predictions = stats.get(
        "total_predictions", stats.get("total_predictions_served", "-")
    )
    mean_latency = stats.get(
        "mean_latency_ms", stats.get("average_latency_ms", "-")
    )
    row = st.columns(3)
    row[0].metric("Predictions served", str(total_predictions))
    row[1].metric("Mean latency (ms)", str(mean_latency))

    batch = stats.get("batch_stats")
    if not isinstance(batch, dict):
        batch = stats.get("latest_batch")
    if isinstance(batch, dict):
        row[2].metric("Last batch records", str(batch.get("record_count", "-")))
        st.caption(
            "Latest Airflow batch summary: "
            f"mean {batch.get('mean_prediction', '-')}, "
            f"min {batch.get('min_prediction', '-')}, "
            f"max {batch.get('max_prediction', '-')}, "
            f"model {batch.get('model_version', '-')}"
        )
    else:
        row[2].metric("Last batch records", str(stats.get("record_count", "-")))

    with st.expander("Full serving stats"):
        st.json(stats)


def main() -> None:
    st.set_page_config(page_title="PropVal Analytics", layout="centered")

    st.title("PropVal Analytics")
    st.caption(
        "California median house value estimator. All inference requests go to "
        f"the FastAPI service at `{API_BASE_URL}`."
    )

    with st.container(border=True):
        st.subheader("Property Valuation")
        features = show_inputs()
        predict_clicked = st.button(
            "Predict", type="primary", use_container_width=True, key="predict"
        )

        if predict_clicked:
            started = time.perf_counter()
            try:
                response = api_post("/predict", features)
            except requests.exceptions.RequestException as exc:
                st.error(f"Prediction request failed: {exc}")
            else:
                if response.status_code == 422:
                    st.error("Input rejected by the API (HTTP 422)")
                    st.code(describe_http_error(response), language="text")
                elif response.status_code != 200:
                    st.error(
                        f"Prediction failed (HTTP {response.status_code}): "
                        f"{describe_http_error(response)}"
                    )
                else:
                    result = safe_json(response)
                    value = result.get("predicted_median_value", "-")
                    st.success(f"Predicted median value: {value}")
                    row = st.columns(3)
                    row[0].metric("Predicted value", str(value))
                    row[1].metric("Model version", str(result.get("model_version", "-")))
                    row[2].metric("Latency (ms)", str(result.get("latency_ms", "-")))
                    st.caption(
                        "Inference source: "
                        f"{result.get('inference_source', 'unknown')}"
                    )
                    st.caption(
                        "Measured from the browser side: "
                        f"{round((time.perf_counter() - started) * 1000, 2)} ms"
                    )

    st.divider()
    render_stats_card()

    st.divider()
    with st.container(border=True):
        st.subheader("Champion Model")
        st.write(
            "Reload artifacts/champion/model.joblib and metrics.json from disk "
            "without restarting the API."
        )
        if st.button("Reload Champion Model", use_container_width=True):
            try:
                response = api_post("/model/reload")
            except requests.exceptions.RequestException as exc:
                st.error(f"Reload request failed: {exc}")
            else:
                if response.status_code != 200:
                    st.error(
                        f"Reload failed (HTTP {response.status_code}): "
                        f"{describe_http_error(response)}"
                    )
                else:
                    result = safe_json(response)
                    previous = result.get("previous_model_version", "-")
                    current = result.get("new_model_version", result.get("model_version", "-"))
                    st.success(
                        f"Champion reloaded: {previous} -> {current}"
                    )
                    st.json(result)


if __name__ == "__main__":
    main()
