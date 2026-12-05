from __future__ import annotations

import json
import os
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Literal

import joblib
import pandas as pd
from fastapi import FastAPI, Query
from fastapi.middleware.cors import CORSMiddleware

from backend.app.samples import SAMPLE_SESSIONS
from backend.app.schemas import PredictRequest, PredictResponse
from backend.ml.explain import explain_session

ARTIFACTS_DIR = Path(__file__).resolve().parents[1] / "artifacts"

state: dict[str, Any] = {}


def _load_json(filename: str) -> Any:
    return json.loads((ARTIFACTS_DIR / filename).read_text(encoding="utf-8"))


@asynccontextmanager
async def lifespan(_app: FastAPI):
    state["pipeline"] = joblib.load(ARTIFACTS_DIR / "model_pipeline.joblib")
    state["metrics"] = _load_json("metrics.json")
    state["misclassified"] = _load_json("misclassified.json")
    state["holdout_predictions"] = _load_json("holdout_predictions.json")
    state["reproducibility"] = _load_json("reproducibility.json")
    training_summary = _load_json("training_summary.json")
    state["tier_definitions"] = training_summary.get("tier_definitions", {})

    # Warm-up pass so the first live /api/predict request stays <10 ms
    warmup_df = pd.DataFrame([SAMPLE_SESSIONS[0]["features"]])
    explain_session(
        state["pipeline"],
        warmup_df,
        threshold=float(state["pipeline"].threshold_),
    )
    yield
    state.clear()


app = FastAPI(
    title="Online Store Session Explorer API",
    version="1.0.0",
    lifespan=lifespan,
)

allowed_origins = [
    origin.strip()
    for origin in os.getenv(
        "ALLOWED_ORIGINS",
        "http://localhost:5173,http://127.0.0.1:5173",
    ).split(",")
    if origin.strip()
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _classify_risk_band(prob: float, threshold: float) -> Literal["Low", "Medium", "High"]:
    if prob < threshold * 0.65:
        return "Low"
    if prob < max(threshold * 1.6, 0.35):
        return "Medium"
    return "High"


@app.get("/api/health")
def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "model_loaded": "pipeline" in state,
        "selected_model": state["metrics"]["selected_model_name"],
        "default_threshold": state["metrics"]["holdout"]["threshold"],
    }


@app.post("/api/predict", response_model=PredictResponse)
def predict(req: PredictRequest) -> PredictResponse:
    t0 = time.perf_counter()
    pipeline = state["pipeline"]
    input_df = pd.DataFrame([req.session.model_dump()])

    explanation = explain_session(pipeline, input_df, threshold=req.threshold)
    prob = float(explanation["probability"])
    latency_ms = round((time.perf_counter() - t0) * 1000, 2)

    return PredictResponse(
        purchase_likelihood=prob,
        predicted_purchase=bool(explanation["predicted_label"]),
        threshold_used=float(explanation["threshold"]),
        risk_band=_classify_risk_band(prob, req.threshold),
        top_drivers=explanation["top_drivers"],
        counterfactual_hint=explanation["counterfactual_hint"],
        latency_ms=latency_ms,
    )


@app.get("/api/samples")
def get_samples() -> dict[str, Any]:
    return {"samples": SAMPLE_SESSIONS}


@app.get("/api/misclassified")
def get_misclassified(
    error_type: Literal["ALL", "FP", "FN"] = Query(default="ALL"),
) -> dict[str, Any]:
    data = state["misclassified"]
    examples = data["examples"]
    if error_type != "ALL":
        examples = [ex for ex in examples if ex["error_type"] == error_type]
    return {
        "threshold": data["threshold"],
        "total_false_positives": data["total_false_positives"],
        "total_false_negatives": data["total_false_negatives"],
        "exported_count": len(examples),
        "examples": examples,
    }


@app.get("/api/model-info")
def get_model_info() -> dict[str, Any]:
    return {
        **state["metrics"],
        "tier_definitions": state["tier_definitions"],
        "reproducibility": state["reproducibility"],
    }


@app.get("/api/holdout-predictions")
def get_holdout_predictions() -> dict[str, Any]:
    preds = state["holdout_predictions"]
    return {
        "count": len(preds),
        "default_threshold": state["metrics"]["holdout"]["threshold"],
        "predictions": preds,
    }