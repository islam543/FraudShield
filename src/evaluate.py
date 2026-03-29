"""
FraudShield — Model Evaluation & Visualization

Produces four diagnostic plots and finds the optimal classification threshold:
  1. Precision-Recall curve (with optimal F1 threshold marked)
  2. ROC curve
  3. Confusion matrix heatmap (at optimal threshold)
  4. SHAP summary plot (feature importance via TreeExplainer)

The optimal threshold is chosen to maximize F1 on the test set.
"""

from __future__ import annotations

import argparse
import warnings
from pathlib import Path
from typing import Any

import joblib
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import shap
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    PrecisionRecallDisplay,
    RocCurveDisplay,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
)

# Use non-interactive backend so plots save without a display
matplotlib.use("Agg")
warnings.filterwarnings("ignore", category=UserWarning)

PLOTS_DIR: Path = Path("plots")


# ---------------------------------------------------------------------------
# Threshold optimization
# ---------------------------------------------------------------------------


def find_optimal_threshold(
    y_true: np.ndarray,
    y_prob: np.ndarray,
) -> tuple[float, float]:
    """Find the probability threshold that maximizes the F1 score.

    Uses the Precision-Recall curve to sweep thresholds efficiently.

    Parameters
    ----------
    y_true : array-like
        True binary labels.
    y_prob : array-like
        Predicted probabilities for the positive class.

    Returns
    -------
    tuple of (best_threshold, best_f1)
    """
    precision: np.ndarray
    recall: np.ndarray
    thresholds: np.ndarray
    precision, recall, thresholds = precision_recall_curve(y_true, y_prob)

    # precision_recall_curve returns len(thresholds) = len(precision) - 1
    # Compute F1 for each threshold
    # Avoid division by zero where precision + recall == 0
    numerator: np.ndarray = 2 * precision[:-1] * recall[:-1]
    denominator: np.ndarray = precision[:-1] + recall[:-1]
    f1_scores: np.ndarray = np.divide(
        numerator, denominator, out=np.zeros_like(numerator), where=denominator > 0
    )

    best_idx: int = int(np.argmax(f1_scores))
    best_threshold: float = float(thresholds[best_idx])
    best_f1: float = float(f1_scores[best_idx])

    return best_threshold, best_f1


# ---------------------------------------------------------------------------
# Plot generators
# ---------------------------------------------------------------------------


def plot_precision_recall_curve(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float,
    save_path: Path,
) -> None:
    """Plot and save the Precision-Recall curve with the optimal threshold marked."""
    fig, ax = plt.subplots(figsize=(8, 6))
    PrecisionRecallDisplay.from_predictions(y_true, y_prob, ax=ax, name="Model")

    # Mark the optimal threshold point
    precision, recall, thresholds = precision_recall_curve(y_true, y_prob)
    idx = int(np.argmin(np.abs(thresholds - threshold)))
    ax.scatter(
        recall[idx],
        precision[idx],
        marker="o",
        color="red",
        s=100,
        zorder=5,
        label=f"Optimal threshold = {threshold:.4f}",
    )

    ax.set_title("Precision-Recall Curve", fontsize=14)
    ax.legend(loc="lower left")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    print(f"  Saved PR curve       -> {save_path}")


def plot_roc_curve(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    save_path: Path,
) -> None:
    """Plot and save the ROC curve."""
    fig, ax = plt.subplots(figsize=(8, 6))
    RocCurveDisplay.from_predictions(y_true, y_prob, ax=ax, name="Model")
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", alpha=0.5, label="Random")
    ax.set_title("ROC Curve", fontsize=14)
    ax.legend(loc="lower right")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    print(f"  Saved ROC curve      -> {save_path}")


def plot_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    save_path: Path,
) -> None:
    """Plot and save a confusion matrix heatmap."""
    cm: np.ndarray = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(7, 6))
    sns.heatmap(
        cm,
        annot=True,
        fmt=",d",
        cmap="Blues",
        xticklabels=["Legit", "Fraud"],
        yticklabels=["Legit", "Fraud"],
        ax=ax,
    )
    ax.set_xlabel("Predicted", fontsize=12)
    ax.set_ylabel("Actual", fontsize=12)
    ax.set_title("Confusion Matrix (Optimal Threshold)", fontsize=14)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    print(f"  Saved confusion mat  -> {save_path}")


def plot_shap_summary(
    model: Any,
    X_sample: pd.DataFrame,
    save_path: Path,
) -> None:
    """Generate and save a SHAP summary plot using TreeExplainer.

    Parameters
    ----------
    model : tree-based model
        Must support shap.TreeExplainer (XGBoost, LightGBM, RandomForest).
    X_sample : pd.DataFrame
        A sample of test data (typically 500-1000 rows for speed).
    save_path : Path
        Where to save the plot.
    """
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_sample)

    # For binary classifiers, shap_values may be a list [class_0, class_1]
    # or a single array. We want the positive-class (fraud) explanations.
    if isinstance(shap_values, list):
        shap_values = shap_values[1]

    fig = plt.figure(figsize=(10, 8))
    shap.summary_plot(shap_values, X_sample, show=False)
    plt.title("SHAP Feature Importance (Fraud Class)", fontsize=14)
    plt.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved SHAP summary   -> {save_path}")


# ---------------------------------------------------------------------------
# Main evaluation pipeline
# ---------------------------------------------------------------------------


def run_evaluation(
    model: Any,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    output_dir: Path = PLOTS_DIR,
) -> float:
    """Run full evaluation: find threshold, generate all plots.

    Parameters
    ----------
    model : trained classifier
        Must have predict_proba method.
    X_test : pd.DataFrame
        Test features.
    y_test : pd.Series
        Test labels.
    output_dir : Path
        Directory to save plots.

    Returns
    -------
    float
        The optimal classification threshold.
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    y_true: np.ndarray = y_test.values
    y_prob: np.ndarray = model.predict_proba(X_test)[:, 1]

    # --- Find optimal threshold ----------------------------------------------
    best_threshold, best_f1 = find_optimal_threshold(y_true, y_prob)
    print(f"\nOptimal threshold: {best_threshold:.4f}  (F1 = {best_f1:.4f})")

    # --- Generate predictions at optimal threshold ---------------------------
    y_pred: np.ndarray = (y_prob >= best_threshold).astype(int)

    # --- Generate all plots --------------------------------------------------
    print("\nGenerating plots ...")

    plot_precision_recall_curve(
        y_true,
        y_prob,
        best_threshold,
        save_path=output_dir / "precision_recall_curve.png",
    )
    plot_roc_curve(
        y_true,
        y_prob,
        save_path=output_dir / "roc_curve.png",
    )
    plot_confusion_matrix(
        y_true,
        y_pred,
        save_path=output_dir / "confusion_matrix.png",
    )

    # SHAP summary — use a sample for performance (max 1000 rows)
    sample_size: int = min(1000, len(X_test))
    X_shap_sample: pd.DataFrame = X_test.sample(n=sample_size, random_state=42)
    plot_shap_summary(
        model,
        X_shap_sample,
        save_path=output_dir / "shap_summary.png",
    )

    return best_threshold


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate best FraudShield model")
    parser.add_argument(
        "--data",
        type=Path,
        default=Path("data/creditcard.csv"),
        help="Path to raw creditcard.csv (default: data/creditcard.csv)",
    )
    parser.add_argument(
        "--plots-dir",
        type=Path,
        default=PLOTS_DIR,
        help="Directory to save plots (default: plots/)",
    )
    args = parser.parse_args()

    # Run training to get the best model and test data
    from src.train import run_training

    training_output: dict[str, Any] = run_training(args.data)
    best_model = training_output["best"]["trained_model"]
    X_test: pd.DataFrame = training_output["X_test"]
    y_test: pd.Series = training_output["y_test"]

    threshold: float = run_evaluation(best_model, X_test, y_test, args.plots_dir)
    print(f"\nDone. Use threshold = {threshold:.4f} for production inference.")
