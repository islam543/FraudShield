"""
FraudShield — Data Preprocessing Module

Transforms raw credit card transaction data into model-ready features:
  - Log-transform Amount to reduce skew
  - Cyclical encoding of transaction hour (sin/cos)
  - Drops raw Time and Amount columns

Dataset: Kaggle Credit Card Fraud Detection
  284,807 transactions | 0.17% fraud | Features V1-V28 (PCA) + Time + Amount + Class
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def preprocess(df: pd.DataFrame) -> pd.DataFrame:
    """Clean and feature-engineer the raw credit card fraud dataset.

    Parameters
    ----------
    df : pd.DataFrame
        Raw dataframe with columns: Time, Amount, V1-V28, and optionally Class.

    Returns
    -------
    pd.DataFrame
        Cleaned dataframe with columns:
        V1-V28, Amount_log, hour_sin, hour_cos, and Class (if present).
    """
    data: pd.DataFrame = df.copy()

    # --- Log-transform Amount to compress the heavy right tail ---------------
    # log1p handles Amount == 0 gracefully (log1p(0) = 0)
    data["Amount_log"] = np.log1p(data["Amount"])

    # --- Cyclical encoding of transaction hour -------------------------------
    # Time is seconds elapsed from the first transaction in the dataset.
    # Convert to hour-of-day (0-23.99) using modulo 86400 (seconds per day).
    seconds_per_day: int = 86_400
    hours_per_day: int = 24
    hour: pd.Series = (data["Time"] % seconds_per_day) / 3_600

    # Encode as sin/cos so hour 23 and hour 0 are close in feature space.
    data["hour_sin"] = np.sin(2 * np.pi * hour / hours_per_day)
    data["hour_cos"] = np.cos(2 * np.pi * hour / hours_per_day)

    # --- Drop raw columns that have been replaced ----------------------------
    data = data.drop(columns=["Time", "Amount"])

    # --- Reorder columns for clarity -----------------------------------------
    # Put V1-V28 first, then engineered features, then target (if present).
    v_cols: list[str] = [f"V{i}" for i in range(1, 29)]
    engineered: list[str] = ["Amount_log", "hour_sin", "hour_cos"]
    target: list[str] = ["Class"] if "Class" in data.columns else []
    ordered_cols: list[str] = v_cols + engineered + target
    data = data[ordered_cols]

    return data


# ---------------------------------------------------------------------------
# CLI entry point — allows running `python -m src.preprocess` standalone
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import argparse
    from pathlib import Path

    parser = argparse.ArgumentParser(description="Preprocess credit card fraud data")
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("data/creditcard.csv"),
        help="Path to raw CSV (default: data/creditcard.csv)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/creditcard_processed.csv"),
        help="Path to save cleaned CSV (default: data/creditcard_processed.csv)",
    )
    args = parser.parse_args()

    print(f"Loading raw data from {args.input} ...")
    raw_df: pd.DataFrame = pd.read_csv(args.input)
    print(f"  Raw shape: {raw_df.shape}")

    cleaned_df: pd.DataFrame = preprocess(raw_df)
    print(f"  Cleaned shape: {cleaned_df.shape}")
    print(f"  Columns: {list(cleaned_df.columns)}")

    cleaned_df.to_csv(args.output, index=False)
    print(f"Saved processed data to {args.output}")
