from __future__ import annotations

from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parent.parent
PIPELINE_PATH = ROOT / "best_pipeline.pkl"
LABEL_ENCODER_PATH = ROOT / "label_encoder.pkl"

FEATURE_ORDER = [
    "internal1",
    "internal2",
    "internal3",
    "assignment",
    "attendance",
    "study_level",
    "internal_avg",
]

_pipeline = None
_label_encoder = None


def _load_artifacts():
    global _pipeline, _label_encoder
    if _pipeline is None:
        if not PIPELINE_PATH.is_file():
            raise RuntimeError(f"Missing model file: {PIPELINE_PATH}")
        _pipeline = joblib.load(PIPELINE_PATH)
    if _label_encoder is None:
        if not LABEL_ENCODER_PATH.is_file():
            raise RuntimeError(f"Missing label encoder: {LABEL_ENCODER_PATH}")
        _label_encoder = joblib.load(LABEL_ENCODER_PATH)
    return _pipeline, _label_encoder


class PredictRequest(BaseModel):
    internal1: int = Field(..., ge=0, description="Internal assessment 1 (ia1)")
    internal2: int = Field(..., ge=0, description="Internal assessment 2 (ia2)")
    internal3: int = Field(..., ge=0, description="Internal assessment 3 (ia3)")
    assignment: int = Field(..., ge=0)
    attendance: int = Field(..., ge=0, le=100)
    study_level: str = Field(..., description='One of: "low", "medium", "high"')

    model_config = {
        "json_schema_extra": {
            "examples": [
                {
                    "internal1": 7,
                    "internal2": 15,
                    "internal3": 0,
                    "assignment": 10,
                    "attendance": 43,
                    "study_level": "low",
                }
            ]
        }
    }


class PredictResponse(BaseModel):
    result: str
    internal_avg: float
    probability_fail: float | None = None
    probability_pass: float | None = None


app = FastAPI(
    title="Student result predictor",
    description="Predicts Pass/Fail from internals, assignment, attendance, and study level.",
    version="1.0.0",
)


@app.on_event("startup")
def startup():
    _load_artifacts()


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict", response_model=PredictResponse)
def predict(body: PredictRequest):
    allowed = {"low", "medium", "high"}
    level = body.study_level.strip().lower()
    if level not in allowed:
        raise HTTPException(
            status_code=422,
            detail=f'study_level must be one of {sorted(allowed)}',
        )

    internal_avg = (body.internal1 + body.internal2 + body.internal3) / 3.0

    row = pd.DataFrame(
        [
            {
                "internal1": body.internal1,
                "internal2": body.internal2,
                "internal3": body.internal3,
                "assignment": body.assignment,
                "attendance": body.attendance,
                "study_level": level,
                "internal_avg": internal_avg,
            }
        ],
        columns=FEATURE_ORDER,
    )

    pipeline, le = _load_artifacts()
    try:
        pred_idx = pipeline.predict(row)
        proba = None
        if hasattr(pipeline, "predict_proba"):
            proba = pipeline.predict_proba(row)[0]
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction failed: {e}") from e

    result_label = le.inverse_transform(pred_idx)[0]
    out = PredictResponse(
        result=str(result_label),
        internal_avg=round(internal_avg, 6),
    )
    if proba is not None and len(le.classes_) == len(proba):
        order = {c: i for i, c in enumerate(le.classes_)}
        out.probability_fail = float(proba[order["Fail"]])
        out.probability_pass = float(proba[order["Pass"]])
    return out


@app.get("/")
def root():
    return {"docs": "/docs", "health": "/health", "predict": "POST /predict"}
