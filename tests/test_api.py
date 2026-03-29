"""
FraudShield — API Tests

Uses pytest + FastAPI TestClient with a mocked model artifact so tests
run without a real .joblib file on disk.

Test cases:
  1. Valid legitimate transaction   -> is_fraud=False, risk_level="LOW"
  2. Valid fraud-like transaction    -> is_fraud=True, risk_level="HIGH"
  3. Malformed input (wrong length)  -> 422 Unprocessable Entity
  4. Health check                    -> status="healthy", model_version present
"""

from __future__ import annotations

from unittest.mock import MagicMock

import numpy as np
import pytest
from fastapi.testclient import TestClient

from api.main import _model_state, app


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture(autouse=True)
def _mock_model() -> None:
    """Inject a fake model into the app's module-level state.

    The mock model's predict_proba returns controllable probabilities:
      - If the first V-feature (V1) < 0 → high fraud probability (0.95)
      - Otherwise → low fraud probability (0.01)

    This lets us test both legit and fraud paths without a real model.
    """
    mock = MagicMock()

    def fake_predict_proba(X: np.ndarray) -> np.ndarray:
        """Return [[1-p, p]] where p depends on the first feature (V1)."""
        v1: float = float(X[0, 0])
        if v1 < 0:
            # Fraud-like: high probability
            fraud_prob = 0.95
        else:
            # Legit: low probability
            fraud_prob = 0.01
        return np.array([[1.0 - fraud_prob, fraud_prob]])

    mock.predict_proba = fake_predict_proba

    _model_state["model"] = mock
    _model_state["threshold"] = 0.5
    _model_state["feature_names"] = [f"V{i}" for i in range(1, 29)] + [
        "Amount_log",
        "hour_sin",
        "hour_cos",
    ]
    _model_state["version"] = "1.0.0-test"

    yield

    _model_state.clear()


@pytest.fixture()
def client() -> TestClient:
    """Create a TestClient for the FastAPI app."""
    return TestClient(app)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _legit_payload() -> dict:
    """Build a valid transaction payload that should be classified as legit.

    V1 is positive (1.0), so the mock model returns low fraud probability.
    """
    return {
        "amount_log": 4.02,
        "hour_sin": 0.5,
        "hour_cos": 0.866,
        "v_features": [1.0] + [0.0] * 27,  # V1 = 1.0 (positive → legit)
    }


def _fraud_payload() -> dict:
    """Build a valid transaction payload that should be classified as fraud.

    V1 is negative (-5.0), so the mock model returns high fraud probability.
    """
    return {
        "amount_log": 6.5,
        "hour_sin": -0.25,
        "hour_cos": 0.97,
        "v_features": [-5.0] + [0.0] * 27,  # V1 = -5.0 (negative → fraud)
    }


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


class TestPredict:
    """Tests for POST /predict."""

    def test_valid_legit_transaction(self, client: TestClient) -> None:
        """A legitimate transaction should return is_fraud=False, risk_level=LOW."""
        response = client.post("/predict", json=_legit_payload())
        assert response.status_code == 200

        data = response.json()
        assert data["is_fraud"] is False
        assert data["risk_level"] == "LOW"
        assert 0.0 <= data["fraud_probability"] <= 1.0
        # Mock returns 0.01 for legit — should be below threshold (0.5)
        assert data["fraud_probability"] < 0.5

    def test_valid_fraud_transaction(self, client: TestClient) -> None:
        """A fraud-like transaction should return is_fraud=True, risk_level=HIGH."""
        response = client.post("/predict", json=_fraud_payload())
        assert response.status_code == 200

        data = response.json()
        assert data["is_fraud"] is True
        assert data["risk_level"] == "HIGH"
        assert 0.0 <= data["fraud_probability"] <= 1.0
        # Mock returns 0.95 for fraud — should be above threshold (0.5)
        assert data["fraud_probability"] > 0.8

    def test_malformed_input_wrong_length(self, client: TestClient) -> None:
        """v_features with wrong length should return 422."""
        payload = _legit_payload()
        payload["v_features"] = [0.0] * 10  # Only 10 instead of 28

        response = client.post("/predict", json=payload)
        assert response.status_code == 422

    def test_malformed_input_missing_field(self, client: TestClient) -> None:
        """Missing a required field should return 422."""
        payload = _legit_payload()
        del payload["amount_log"]

        response = client.post("/predict", json=payload)
        assert response.status_code == 422


class TestHealth:
    """Tests for GET /health."""

    def test_health_check(self, client: TestClient) -> None:
        """Health endpoint should return healthy status and model version."""
        response = client.get("/health")
        assert response.status_code == 200

        data = response.json()
        assert data["status"] == "healthy"
        assert data["model_version"] == "1.0.0-test"


class TestModelNotLoaded:
    """Tests for behavior when the model is not loaded."""

    def test_predict_503_when_no_model(self, client: TestClient) -> None:
        """POST /predict should return 503 when no model is loaded."""
        # Clear the model state to simulate no model loaded
        _model_state.clear()

        response = client.post("/predict", json=_legit_payload())
        assert response.status_code == 503

    def test_health_503_when_no_model(self, client: TestClient) -> None:
        """GET /health should return 503 when no model is loaded."""
        _model_state.clear()

        response = client.get("/health")
        assert response.status_code == 503
