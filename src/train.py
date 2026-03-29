"""
FraudShield — Model Training & Comparison Pipeline

Trains 4 classifiers with 3 class-imbalance strategies each (12 total combos):
  Models:      Logistic Regression, Random Forest, XGBoost, LightGBM
  Strategies:  class_weight / scale_pos_weight, SMOTE, random undersampling

Evaluation metrics (on held-out test set):
  ROC-AUC, PR-AUC, F1 (fraud class), Precision (fraud), Recall (fraud)

Outputs:
  - Formatted comparison table to stdout
  - Pickled results dict to models/training_results.joblib
"""

from __future__ import annotations

import argparse
import warnings
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.under_sampling import RandomUnderSampler
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from tabulate import tabulate
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier

from src.preprocess import preprocess

# Suppress convergence / verbosity noise during training
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

SEED: int = 42


# ---------------------------------------------------------------------------
# Model factories — each returns (model_name, model_instance)
# ---------------------------------------------------------------------------


def _logistic_regression_weighted() -> tuple[str, Any]:
    """Logistic Regression with class_weight='balanced'."""
    return (
        "LogReg",
        LogisticRegression(
            class_weight="balanced",
            max_iter=1000,
            solver="lbfgs",
            random_state=SEED,
        ),
    )


def _random_forest_weighted() -> tuple[str, Any]:
    """Random Forest with class_weight='balanced'."""
    return (
        "RandomForest",
        RandomForestClassifier(
            n_estimators=200,
            class_weight="balanced",
            n_jobs=-1,
            random_state=SEED,
        ),
    )


def _xgboost_weighted(scale_pos: float) -> tuple[str, Any]:
    """XGBoost with scale_pos_weight for imbalance."""
    return (
        "XGBoost",
        XGBClassifier(
            n_estimators=200,
            scale_pos_weight=scale_pos,
            use_label_encoder=False,
            eval_metric="logloss",
            n_jobs=-1,
            random_state=SEED,
            verbosity=0,
        ),
    )


def _lightgbm_weighted(scale_pos: float) -> tuple[str, Any]:
    """LightGBM with scale_pos_weight for imbalance."""
    return (
        "LightGBM",
        LGBMClassifier(
            n_estimators=200,
            scale_pos_weight=scale_pos,
            n_jobs=-1,
            random_state=SEED,
            verbose=-1,
        ),
    )


def _logistic_regression_plain() -> tuple[str, Any]:
    return (
        "LogReg",
        LogisticRegression(max_iter=1000, solver="lbfgs", random_state=SEED),
    )


def _random_forest_plain() -> tuple[str, Any]:
    return (
        "RandomForest",
        RandomForestClassifier(n_estimators=200, n_jobs=-1, random_state=SEED),
    )


def _xgboost_plain() -> tuple[str, Any]:
    return (
        "XGBoost",
        XGBClassifier(
            n_estimators=200,
            use_label_encoder=False,
            eval_metric="logloss",
            n_jobs=-1,
            random_state=SEED,
            verbosity=0,
        ),
    )


def _lightgbm_plain() -> tuple[str, Any]:
    return (
        "LightGBM",
        LGBMClassifier(n_estimators=200, n_jobs=-1, random_state=SEED, verbose=-1),
    )


# ---------------------------------------------------------------------------
# Evaluation helper
# ---------------------------------------------------------------------------


def evaluate_model(
    model: Any,
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> dict[str, float]:
    """Compute all metrics for a trained model on the test set.

    Returns dict with keys: roc_auc, pr_auc, f1, precision, recall.
    """
    y_prob: np.ndarray = model.predict_proba(X_test)[:, 1]
    y_pred: np.ndarray = model.predict(X_test)

    return {
        "roc_auc": roc_auc_score(y_test, y_prob),
        "pr_auc": average_precision_score(y_test, y_prob),
        "f1": f1_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred),
        "recall": recall_score(y_test, y_pred),
    }


# ---------------------------------------------------------------------------
# Main training pipeline
# ---------------------------------------------------------------------------


def run_training(data_path: Path) -> dict[str, Any]:
    """Execute the full training pipeline and return all results.

    Parameters
    ----------
    data_path : Path
        Path to the raw creditcard.csv file.

    Returns
    -------
    dict with keys:
        results     — list of per-combo result dicts
        best        — dict with best combo info
        X_test      — test features (DataFrame)
        y_test      — test labels (Series)
        feature_names — list of feature column names
    """
    # --- Load and preprocess -------------------------------------------------
    print("=" * 70)
    print("FraudShield — Training Pipeline")
    print("=" * 70)

    raw_df: pd.DataFrame = pd.read_csv(data_path)
    print(f"\nLoaded {len(raw_df):,} rows from {data_path}")

    df: pd.DataFrame = preprocess(raw_df)
    print(f"After preprocessing: {df.shape[1]} features")

    # --- Split features / target ---------------------------------------------
    X: pd.DataFrame = df.drop(columns=["Class"])
    y: pd.Series = df["Class"]
    feature_names: list[str] = list(X.columns)

    fraud_count: int = int(y.sum())
    legit_count: int = len(y) - fraud_count
    scale_pos_weight: float = legit_count / fraud_count
    print(f"Class distribution: {legit_count:,} legit | {fraud_count:,} fraud")
    print(f"scale_pos_weight = {scale_pos_weight:.1f}")

    # --- Stratified 70 / 15 / 15 split --------------------------------------
    # First split: 70% train, 30% temp
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.30, stratify=y, random_state=SEED
    )
    # Second split: 50/50 of the 30% temp → 15% val, 15% test
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.50, stratify=y_temp, random_state=SEED
    )

    print(f"\nSplit sizes:")
    print(f"  Train: {len(X_train):>7,}  (fraud: {int(y_train.sum()):,})")
    print(f"  Val:   {len(X_val):>7,}  (fraud: {int(y_val.sum()):,})")
    print(f"  Test:  {len(X_test):>7,}  (fraud: {int(y_test.sum()):,})")

    # --- Prepare resampled training sets -------------------------------------
    smote = SMOTE(random_state=SEED)
    X_train_smote, y_train_smote = smote.fit_resample(X_train, y_train)

    undersample = RandomUnderSampler(random_state=SEED)
    X_train_under, y_train_under = undersample.fit_resample(X_train, y_train)

    print(f"\n  SMOTE train size:        {len(X_train_smote):,}")
    print(f"  Undersampled train size: {len(X_train_under):,}")

    # --- Define all 12 combinations ------------------------------------------
    combos: list[dict[str, Any]] = []

    # Strategy 1: class_weight / scale_pos_weight
    for name, model in [
        _logistic_regression_weighted(),
        _random_forest_weighted(),
        _xgboost_weighted(scale_pos_weight),
        _lightgbm_weighted(scale_pos_weight),
    ]:
        combos.append(
            {
                "model_name": name,
                "strategy": "class_weight",
                "model": model,
                "X_fit": X_train,
                "y_fit": y_train,
            }
        )

    # Strategy 2: SMOTE (applied to plain models)
    for name, model in [
        _logistic_regression_plain(),
        _random_forest_plain(),
        _xgboost_plain(),
        _lightgbm_plain(),
    ]:
        combos.append(
            {
                "model_name": name,
                "strategy": "SMOTE",
                "model": model,
                "X_fit": X_train_smote,
                "y_fit": y_train_smote,
            }
        )

    # Strategy 3: Random undersampling (applied to plain models)
    for name, model in [
        _logistic_regression_plain(),
        _random_forest_plain(),
        _xgboost_plain(),
        _lightgbm_plain(),
    ]:
        combos.append(
            {
                "model_name": name,
                "strategy": "undersample",
                "model": model,
                "X_fit": X_train_under,
                "y_fit": y_train_under,
            }
        )

    # --- Train & evaluate each combo -----------------------------------------
    results: list[dict[str, Any]] = []
    print(f"\nTraining {len(combos)} model x strategy combinations ...")

    for i, combo in enumerate(combos, 1):
        tag: str = f"{combo['model_name']}+{combo['strategy']}"
        print(f"  [{i:>2}/{len(combos)}] {tag:<30}", end="", flush=True)

        combo["model"].fit(combo["X_fit"], combo["y_fit"])
        metrics: dict[str, float] = evaluate_model(combo["model"], X_test, y_test)

        result: dict[str, Any] = {
            "model_name": combo["model_name"],
            "strategy": combo["strategy"],
            "trained_model": combo["model"],
            **metrics,
        }
        results.append(result)
        print(
            f"  PR-AUC={metrics['pr_auc']:.4f}  "
            f"F1={metrics['f1']:.4f}  "
            f"Recall={metrics['recall']:.4f}"
        )

    # --- Print comparison table ----------------------------------------------
    table_data: list[list[Any]] = []
    for r in results:
        table_data.append(
            [
                r["model_name"],
                r["strategy"],
                f"{r['roc_auc']:.4f}",
                f"{r['pr_auc']:.4f}",
                f"{r['f1']:.4f}",
                f"{r['precision']:.4f}",
                f"{r['recall']:.4f}",
            ]
        )

    headers: list[str] = [
        "Model",
        "Strategy",
        "ROC-AUC",
        "PR-AUC",
        "F1",
        "Precision",
        "Recall",
    ]
    print("\n" + "=" * 70)
    print("MODEL COMPARISON (Test Set)")
    print("=" * 70)
    print(tabulate(table_data, headers=headers, tablefmt="grid"))

    # --- Identify the best combo by PR-AUC -----------------------------------
    best_result: dict[str, Any] = max(results, key=lambda r: r["pr_auc"])
    print(
        f"\nBest combo: {best_result['model_name']}+{best_result['strategy']}"
        f"  (PR-AUC = {best_result['pr_auc']:.4f})"
    )

    return {
        "results": results,
        "best": best_result,
        "X_train": X_train,
        "y_train": y_train,
        "X_val": X_val,
        "y_val": y_val,
        "X_test": X_test,
        "y_test": y_test,
        "feature_names": feature_names,
        "scale_pos_weight": scale_pos_weight,
    }


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train FraudShield models")
    parser.add_argument(
        "--data",
        type=Path,
        default=Path("data/creditcard.csv"),
        help="Path to raw creditcard.csv (default: data/creditcard.csv)",
    )
    parser.add_argument(
        "--save-results",
        type=Path,
        default=Path("models/training_results.joblib"),
        help="Where to save the results dict (default: models/training_results.joblib)",
    )
    args = parser.parse_args()

    output: dict[str, Any] = run_training(args.data)

    # Save results (excluding large DataFrames for portability)
    save_payload: dict[str, Any] = {
        "results": [
            {k: v for k, v in r.items() if k != "trained_model"}
            for r in output["results"]
        ],
        "best_model_name": output["best"]["model_name"],
        "best_strategy": output["best"]["strategy"],
        "best_model": output["best"]["trained_model"],
        "feature_names": output["feature_names"],
        "scale_pos_weight": output["scale_pos_weight"],
    }

    args.save_results.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(save_payload, args.save_results)
    print(f"\nResults saved to {args.save_results}")
