"""
Pydantic v2 request schemas for the PropVal FastAPI service.

Bounds mirror the domain-range checks in include/ml/preprocess.py so
malformed or out-of-range records are rejected with HTTP 422 before they
ever reach the model.
"""

from __future__ import annotations

from pydantic import BaseModel, Field, field_validator

# California census block group feature bounds.
FEATURE_BOUNDS = {
    "MedInc": (0.0, 20.0),
    "HouseAge": (0.0, 60.0),
    "AveRooms": (0.0, 150.0),
    "AveBedrms": (0.0, 35.0),
    "Population": (0.0, 40000.0),
    "AveOccup": (0.0, 1500.0),
    "Latitude": (32.0, 42.5),
    "Longitude": (-125.0, -114.0),
}


class PropertyFeatures(BaseModel):
    """One California Housing property record (all 8 features required)."""

    MedInc: float = Field(..., gt=0, le=20, description="Median income (tens of thousands USD)")
    HouseAge: float = Field(..., ge=0, le=60, description="Median house age in years")
    AveRooms: float = Field(..., gt=0, le=150, description="Average rooms per household")
    AveBedrms: float = Field(..., gt=0, le=35, description="Average bedrooms per household")
    Population: float = Field(..., gt=0, le=40000, description="Block group population")
    AveOccup: float = Field(..., gt=0, le=1500, description="Average household occupancy")
    Latitude: float = Field(..., ge=32.0, le=42.5, description="California latitude")
    Longitude: float = Field(..., ge=-125.0, le=-114.0, description="California longitude")

    model_config = {
        "json_schema_extra": {
            "example": {
                "MedInc": 8.3252,
                "HouseAge": 41.0,
                "AveRooms": 6.9841,
                "AveBedrms": 1.0238,
                "Population": 322.0,
                "AveOccup": 2.5556,
                "Latitude": 37.88,
                "Longitude": -122.23,
            }
        }
    }

    @field_validator("*", mode="before")
    @classmethod
    def _reject_bool_strings(cls, v):
        # Guard against obviously non-numeric payloads early.
        if isinstance(v, bool):
            raise ValueError("expected a number, got a boolean")
        return v

    def as_model_frame_row(self) -> dict:
        """Return the record in the exact feature order the pipeline expects."""
        return {
            "MedInc": self.MedInc,
            "HouseAge": self.HouseAge,
            "AveRooms": self.AveRooms,
            "AveBedrms": self.AveBedrms,
            "Population": self.Population,
            "AveOccup": self.AveOccup,
            "Latitude": self.Latitude,
            "Longitude": self.Longitude,
        }


class BatchRequest(BaseModel):
    """Batch payload: 1 to 50 property records."""

    records: list[PropertyFeatures] = Field(..., min_length=1, max_length=50)


class PredictResponse(BaseModel):
    """Exact /predict response format from the service contract."""

    predicted_median_value: float
    model_version: str
    latency_ms: float
    inference_source: str
