"""
FraudShield — FastAPI Inference Server

Endpoints:
  POST /predict  — Score a single transaction for fraud
  GET  /health   — Service health check with model version

The model artifact (models/fraud_model.joblib) is loaded once at startup
via the FastAPI lifespan context manager.
"""

from __future__ import annotations

import logging
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from fastapi import FastAPI, HTTPException

from api.schema import HealthResponse, PredictionResponse, Transaction

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

MODEL_PATH: Path = Path("models/fraud_model.joblib")
HIGH_RISK_THRESHOLD: float = 0.8

logger = logging.getLogger("fraudshield")
logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(name)s  %(message)s")

# Module-level state — populated by the lifespan handler
_model_state: dict[str, Any] = {}


# ---------------------------------------------------------------------------
# Lifespan — load model once at startup, release on shutdown
# ---------------------------------------------------------------------------


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    """Load the fraud detection model on startup."""
    if MODEL_PATH.exists():
        logger.info("Loading model artifact from %s ...", MODEL_PATH)
        artifact: dict[str, Any] = joblib.load(MODEL_PATH)
        _model_state["model"] = artifact["model"]
        _model_state["threshold"] = artifact["threshold"]
        _model_state["feature_names"] = artifact["feature_names"]
        _model_state["version"] = artifact["version"]
        logger.info(
            "Model loaded — version=%s, threshold=%.4f, features=%d",
            artifact["version"],
            artifact["threshold"],
            len(artifact["feature_names"]),
        )
    else:
        logger.warning(
            "Model file not found at %s — /predict will return 503", MODEL_PATH
        )

    yield  # Application runs here

    _model_state.clear()
    logger.info("Model state cleared on shutdown.")


# ---------------------------------------------------------------------------
# App
# ---------------------------------------------------------------------------

app = FastAPI(
    title="FraudShield",
    description="Credit card fraud detection API",
    version="1.0.0",
    lifespan=lifespan,
)


def _classify_risk(probability: float, threshold: float) -> str:
    """Map a fraud probability to a risk level.

    Rules:
      LOW    — probability < threshold
      MEDIUM — threshold <= probability <= 0.8
      HIGH   — probability > 0.8
    """
    if probability < threshold:
        return "LOW"
    if probability > HIGH_RISK_THRESHOLD:
        return "HIGH"
    return "MEDIUM"


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------


@app.post(
    "/predict",
    response_model=PredictionResponse,
    summary="Score a transaction for fraud",
    responses={
        422: {"description": "Invalid input (e.g. wrong number of V-features)"},
        503: {"description": "Model not loaded"},
    },
)
async def predict(transaction: Transaction) -> PredictionResponse:
    """Run fraud inference on a single transaction.

    The input feature vector is assembled as:
      [V1, V2, ..., V28, Amount_log, hour_sin, hour_cos]
    matching the order used during training.
    """
    if "model" not in _model_state:
        raise HTTPException(
            status_code=503,
            detail="Model not loaded. Ensure models/fraud_model.joblib exists.",
        )

    # Build feature array in the same column order as training:
    # V1-V28, Amount_log, hour_sin, hour_cos
    features: np.ndarray = np.array(
        transaction.v_features
        + [transaction.amount_log, transaction.hour_sin, transaction.hour_cos],
        dtype=np.float64,
    ).reshape(1, -1)

    model = _model_state["model"]
    threshold: float = _model_state["threshold"]

    # Predict probability for the positive (fraud) class
    fraud_prob: float = float(model.predict_proba(features)[0, 1])
    is_fraud: bool = fraud_prob >= threshold
    risk_level: str = _classify_risk(fraud_prob, threshold)

    return PredictionResponse(
        fraud_probability=round(fraud_prob, 6),
        is_fraud=is_fraud,
        risk_level=risk_level,
    )


@app.get(
    "/health",
    response_model=HealthResponse,
    summary="Service health check",
)
async def health() -> HealthResponse:
    """Return service status and loaded model version."""
    if "model" not in _model_state:
        raise HTTPException(
            status_code=503,
            detail="Model not loaded. Ensure models/fraud_model.joblib exists.",
        )

    return HealthResponse(
        status="healthy",
        model_version=_model_state["version"],
    )
