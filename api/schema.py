"""
FraudShield — API Schemas (Pydantic v2)

Defines request/response models for the prediction API:
  - Transaction:          Input features for a single transaction
  - PredictionResponse:   Model output with probability, label, and risk level
  - HealthResponse:       Service health check response
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, field_validator


class Transaction(BaseModel):
    """Input schema for a single credit card transaction.

    Attributes
    ----------
    amount_log : float
        Log-transformed transaction amount (log1p of raw amount).
    hour_sin : float
        Sine component of cyclical hour encoding.
    hour_cos : float
        Cosine component of cyclical hour encoding.
    v_features : list[float]
        PCA-transformed features V1 through V28 (exactly 28 values).
    """

    amount_log: float = Field(
        ...,
        description="Log-transformed transaction amount: np.log1p(amount)",
        examples=[4.02],
    )
    hour_sin: float = Field(
        ...,
        description="Sine of cyclical hour: sin(2*pi*hour/24)",
        examples=[0.5],
    )
    hour_cos: float = Field(
        ...,
        description="Cosine of cyclical hour: cos(2*pi*hour/24)",
        examples=[0.866],
    )
    v_features: list[float] = Field(
        ...,
        description="PCA features V1-V28 (must be exactly 28 values)",
        min_length=28,
        max_length=28,
        examples=[
            [
                -1.36,
                -0.07,
                2.54,
                1.38,
                -0.34,
                0.46,
                0.24,
                0.10,
                0.36,
                0.09,
                -0.55,
                -0.62,
                -0.99,
                -0.31,
                1.47,
                -0.47,
                0.21,
                0.03,
                0.40,
                0.25,
                -0.02,
                0.28,
                -0.11,
                0.07,
                0.13,
                -0.19,
                0.13,
                -0.02,
            ]
        ],
    )

    @field_validator("v_features")
    @classmethod
    def validate_v_features_length(cls, v: list[float]) -> list[float]:
        """Ensure exactly 28 PCA features are provided."""
        if len(v) != 28:
            raise ValueError(f"v_features must contain exactly 28 values, got {len(v)}")
        return v


class PredictionResponse(BaseModel):
    """Output schema for a fraud prediction.

    Attributes
    ----------
    fraud_probability : float
        Model's predicted probability that the transaction is fraudulent (0-1).
    is_fraud : bool
        Binary label after applying the optimal threshold.
    risk_level : Literal["LOW", "MEDIUM", "HIGH"]
        Categorical risk assessment:
          - LOW:    probability < threshold
          - MEDIUM: threshold <= probability <= 0.8
          - HIGH:   probability > 0.8
    """

    fraud_probability: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description="Predicted fraud probability (0 to 1)",
        examples=[0.03],
    )
    is_fraud: bool = Field(
        ...,
        description="Whether the transaction is classified as fraud",
        examples=[False],
    )
    risk_level: Literal["LOW", "MEDIUM", "HIGH"] = Field(
        ...,
        description="Risk category: LOW, MEDIUM, or HIGH",
        examples=["LOW"],
    )


class HealthResponse(BaseModel):
    """Output schema for the health check endpoint.

    Attributes
    ----------
    status : str
        Service health status (e.g. "healthy").
    model_version : str
        Semantic version of the loaded model artifact.
    """

    status: str = Field(
        ...,
        description="Service health status",
        examples=["healthy"],
    )
    model_version: str = Field(
        ...,
        description="Loaded model version",
        examples=["1.0.0"],
    )
