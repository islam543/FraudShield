"""
FraudShield — Final Model Training with Hyperparameter Tuning

Takes the winning model type from the comparison pipeline, runs
RandomizedSearchCV (20 iterations, 5-fold stratified CV, scoring=average_precision),
then saves the production artifact:

    {
        "model":         <fitted estimator>,
        "threshold":     <optimal F1 threshold>,
        "feature_names": [...],
        "version":       "1.0.0",
    }
"""

from __future__ import annotations

import argparse
import warnings
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier

from src.evaluate import find_optimal_threshold, run_evaluation
from src.train import run_training

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

SEED: int = 42
MODEL_VERSION: str = "1.0.0"

# ---------------------------------------------------------------------------
# Hyperparameter search spaces
# ---------------------------------------------------------------------------

XGBOOST_PARAM_DIST: dict[str, Any] = {
    "n_estimators": [100, 200, 300, 500],
    "max_depth": [3, 4, 5, 6, 7, 8],
    "learning_rate": [0.01, 0.03, 0.05, 0.1, 0.2],
    "subsample": [0.6, 0.7, 0.8, 0.9, 1.0],
    "colsample_bytree": [0.6, 0.7, 0.8, 0.9, 1.0],
    "min_child_weight": [1, 3, 5, 7],
    "gamma": [0, 0.1, 0.2, 0.3],
    "reg_alpha": [0, 0.01, 0.1, 1.0],
    "reg_lambda": [0.5, 1.0, 1.5, 2.0],
}

LIGHTGBM_PARAM_DIST: dict[str, Any] = {
    "n_estimators": [100, 200, 300, 500],
    "max_depth": [3, 4, 5, 6, 7, 8, -1],
    "learning_rate": [0.01, 0.03, 0.05, 0.1, 0.2],
    "subsample": [0.6, 0.7, 0.8, 0.9, 1.0],
    "colsample_bytree": [0.6, 0.7, 0.8, 0.9, 1.0],
    "min_child_samples": [5, 10, 20, 30, 50],
    "num_leaves": [15, 31, 50, 63, 80, 100],
    "reg_alpha": [0, 0.01, 0.1, 1.0],
    "reg_lambda": [0, 0.01, 0.1, 1.0],
}


def _build_base_model(
    model_name: str,
    scale_pos_weight: float,
) -> tuple[Any, dict[str, Any]]:
    """Create the base estimator and matching param distribution.

    Parameters
    ----------
    model_name : str
        Either "XGBoost" or "LightGBM".
    scale_pos_weight : float
        Ratio of negative to positive samples for imbalance handling.

    Returns
    -------
    (estimator, param_dist)
    """
    if model_name == "XGBoost":
        model = XGBClassifier(
            scale_pos_weight=scale_pos_weight,
            use_label_encoder=False,
            eval_metric="logloss",
            n_jobs=-1,
            random_state=SEED,
            verbosity=0,
        )
        return model, XGBOOST_PARAM_DIST

    if model_name == "LightGBM":
        model = LGBMClassifier(
            scale_pos_weight=scale_pos_weight,
            n_jobs=-1,
            random_state=SEED,
            verbose=-1,
        )
        return model, LIGHTGBM_PARAM_DIST

    raise ValueError(
        f"Unsupported model type '{model_name}'. Expected 'XGBoost' or 'LightGBM'."
    )


# ---------------------------------------------------------------------------
# Main final-training pipeline
# ---------------------------------------------------------------------------


def train_final_model(data_path: Path, output_path: Path) -> dict[str, Any]:
    """Run the full pipeline: train comparison -> tune winner -> save artifact.

    Parameters
    ----------
    data_path : Path
        Path to raw creditcard.csv.
    output_path : Path
        Where to save the final joblib artifact.

    Returns
    -------
    dict — the saved artifact dict
    """
    # --- Step 1: Run training comparison to find the winner ------------------
    training_output: dict[str, Any] = run_training(data_path)

    best_name: str = training_output["best"]["model_name"]
    best_strategy: str = training_output["best"]["strategy"]
    X_train: pd.DataFrame = training_output["X_train"]
    y_train: pd.Series = training_output["y_train"]
    X_test: pd.DataFrame = training_output["X_test"]
    y_test: pd.Series = training_output["y_test"]
    feature_names: list[str] = training_output["feature_names"]
    scale_pos_weight: float = training_output["scale_pos_weight"]

    print("\n" + "=" * 70)
    print(f"HYPERPARAMETER TUNING — {best_name}")
    print("=" * 70)

    # If the winner is LogReg or RF, fall back to LightGBM for tuning
    # (as specified: final model should be LightGBM or XGBoost)
    if best_name not in ("XGBoost", "LightGBM"):
        print(f"  Winner was {best_name}, but final model must be XGBoost or LightGBM.")
        # Pick whichever of XGB/LGBM scored higher in the comparison
        xgb_results = [
            r for r in training_output["results"] if r["model_name"] == "XGBoost"
        ]
        lgbm_results = [
            r for r in training_output["results"] if r["model_name"] == "LightGBM"
        ]
        best_xgb = max(xgb_results, key=lambda r: r["pr_auc"])["pr_auc"]
        best_lgbm = max(lgbm_results, key=lambda r: r["pr_auc"])["pr_auc"]
        best_name = "LightGBM" if best_lgbm >= best_xgb else "XGBoost"
        print(
            f"  Falling back to {best_name} (XGB PR-AUC={best_xgb:.4f}, "
            f"LGBM PR-AUC={best_lgbm:.4f})"
        )

    # --- Step 2: RandomizedSearchCV ------------------------------------------
    base_model, param_dist = _build_base_model(best_name, scale_pos_weight)

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

    search = RandomizedSearchCV(
        estimator=base_model,
        param_distributions=param_dist,
        n_iter=20,
        scoring="average_precision",
        cv=cv,
        random_state=SEED,
        n_jobs=-1,
        verbose=1,
        refit=True,
    )

    print(f"\nRunning RandomizedSearchCV (20 iter, 5-fold) on {best_name} ...")
    search.fit(X_train, y_train)

    print(f"\n  Best CV average_precision: {search.best_score_:.4f}")
    print(f"  Best params: {search.best_params_}")

    final_model = search.best_estimator_

    # --- Step 3: Find optimal threshold on the test set ----------------------
    y_prob: np.ndarray = final_model.predict_proba(X_test)[:, 1]
    best_threshold, best_f1 = find_optimal_threshold(y_test.values, y_prob)
    print(f"\n  Optimal threshold: {best_threshold:.4f}  (F1 = {best_f1:.4f})")

    # --- Step 4: Run full evaluation & save plots ----------------------------
    print("\nRunning full evaluation on tuned model ...")
    run_evaluation(final_model, X_test, y_test, output_dir=Path("plots"))

    # --- Step 5: Save the production artifact --------------------------------
    artifact: dict[str, Any] = {
        "model": final_model,
        "threshold": best_threshold,
        "feature_names": feature_names,
        "version": MODEL_VERSION,
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifact, output_path)
    print(f"\nFinal artifact saved to {output_path}")
    print(f"  Model type:     {best_name}")
    print(f"  Threshold:      {best_threshold:.4f}")
    print(f"  Features:       {len(feature_names)}")
    print(f"  Version:        {MODEL_VERSION}")

    return artifact


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Train & tune the final FraudShield model"
    )
    parser.add_argument(
        "--data",
        type=Path,
        default=Path("data/creditcard.csv"),
        help="Path to raw creditcard.csv (default: data/creditcard.csv)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("models/fraud_model.joblib"),
        help="Where to save the final model artifact (default: models/fraud_model.joblib)",
    )
    args = parser.parse_args()

    train_final_model(args.data, args.output)
