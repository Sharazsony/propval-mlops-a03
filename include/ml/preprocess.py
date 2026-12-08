"""
PropVal Analytics — Starter Data Validation & Preprocessing Module
==================================================================
Provides schema validation, null checks, and the shared scikit-learn
preprocessing transformer so preprocessing always travels inside the
serialized model Pipeline.
"""

from __future__ import annotations

from typing import Tuple

import pandas as pd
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


def validate_dataframe(df: pd.DataFrame, require_target: bool = True) -> None:
    """Validate column schema, non-empty shape, null values, and numeric dtypes."""
    if df.empty:
        raise ValueError("Input DataFrame is empty.")

    expected = FEATURE_COLUMNS + ([TARGET_COLUMN] if require_target else [])
    missing = [col for col in expected if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    null_counts = df[expected].isnull().sum()
    cols_with_nulls = null_counts[null_counts > 0].to_dict()
    if cols_with_nulls:
        raise ValueError(f"Null values detected in columns: {cols_with_nulls}")

    non_numeric = [
        col for col in expected if not pd.api.types.is_numeric_dtype(df[col])
    ]
    if non_numeric:
        raise ValueError(f"Non-numeric columns detected: {non_numeric}")

    # Domain-range assertions: California Housing features must stay within
    # physically sensible bounds for census block groups.
    feature_bounds = {
        "MedInc": (0.0, 20.0),       # median income, strictly positive (checked below)
        "HouseAge": (0.0, 60.0),
        "AveRooms": (0.0, 150.0),
        "AveBedrms": (0.0, 35.0),
        "Population": (0.0, 40000.0),
        "AveOccup": (0.0, 1500.0),
        "Latitude": (32.0, 42.5),    # California spans roughly 32.5 - 42.0 N
        "Longitude": (-125.0, -114.0),
    }
    for col, (low, high) in feature_bounds.items():
        out_of_range = df[(df[col] < low) | (df[col] > high)]
        if not out_of_range.empty:
            raise ValueError(
                f"Column '{col}' has {len(out_of_range)} values outside the "
                f"expected range [{low}, {high}]."
            )

    strictly_positive = ["MedInc", "AveRooms", "Population", "AveOccup", "AveBedrms"]
    non_positive = [c for c in strictly_positive if (df[c] <= 0).any()]
    if non_positive:
        raise ValueError(f"Columns must be strictly positive but contain zeros: {non_positive}")

    if require_target and not ((df[TARGET_COLUMN] > 0) & (df[TARGET_COLUMN] < 10)).all():
        raise ValueError("Target 'MedHouseVal' must lie in (0, 10) (hundreds of thousands of dollars).")


def split_features_target(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
    """Validate a labeled DataFrame and return ordered (X, y)."""
    validate_dataframe(df, require_target=True)
    X = df[FEATURE_COLUMNS].copy()
    y = df[TARGET_COLUMN].copy()
    return X, y


def build_preprocessor() -> Pipeline:
    """Return a reusable scikit-learn preprocessing pipeline for numeric features."""
    return Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )