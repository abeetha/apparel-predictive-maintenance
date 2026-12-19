"""Local seven-day scoring API. Load the saved artifacts once per worker."""

import json
from pathlib import Path
from typing import Literal

import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, ConfigDict, Field

MODELS = Path(__file__).resolve().parents[2] / "models"
pipeline = joblib.load(MODELS / "predictive_maintenance_model.joblib")
model_name = type(pipeline.named_steps["classifier"]).__name__
metrics = json.loads((MODELS / "training_metrics.json").read_text(encoding="utf-8"))
importance = json.loads((MODELS / "feature_importance.json").read_text(encoding="utf-8"))
machine_types = pipeline.named_steps["preprocess"].named_transformers_["type"].categories_[0].tolist()

app = FastAPI(title="Apparel Predictive Maintenance", description=(
    "Educational prototype trained on synthetic data. Scores are uncalibrated. "
    "Do not use for operational safety decisions."
))


class Machine(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False,
                              json_schema_extra={"examples": [metrics["sample_prediction"]["features"]]})
    machine_type: Literal[*machine_types]
    machine_age_years: float = Field(ge=0)
    running_hours: float = Field(ge=0)
    daily_operating_hours: float = Field(ge=0, le=24)
    temperature_celsius: float
    vibration_mm_s: float = Field(ge=0)
    motor_current_amps: float = Field(ge=0)
    days_since_last_maintenance: int = Field(ge=0)
    previous_failure_count: int = Field(ge=0)


class Prediction(BaseModel):
    predicted_class: Literal[0, 1]
    failure_score: float = Field(ge=0, le=1, description="Uncalibrated class 1 score")
    prediction_message: str
    model_name: str


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": True}


@app.get("/model-info")
def model_info():
    return {
        "model_name": model_name,
        "features": pipeline.feature_names_in_.tolist(),
        "machine_types": machine_types,
        "horizon_days": 7,
        "threshold": metrics["threshold"],
        "synthetic_data": True,
        "calibrated": False,
        "performance": metrics["test"],
        "importance": importance,
        "sample": metrics["sample_prediction"]["features"],
    }


@app.post("/predict")
def predict(machine: Machine) -> Prediction:
    row = pd.DataFrame([machine.model_dump()], columns=pipeline.feature_names_in_)
    scores = pipeline.predict_proba(row)[0]
    label = int(pipeline.classes_[scores.argmax()])
    return Prediction(
        predicted_class=label,
        failure_score=float(scores[1]),
        prediction_message=("Failure predicted" if label else "No failure predicted")
                           + " within seven days.",
        model_name=model_name,
    )
