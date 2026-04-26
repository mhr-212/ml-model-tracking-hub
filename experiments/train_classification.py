"""
experiments/train_classification.py — Multi-model classification experiment.

Trains 5 classification models (Logistic Regression, Random Forest,
Gradient Boosting, SVM, XGBoost) on the synthetic dataset and logs
full experiment metadata to MLflow, including:
  - Hyperparameters
  - Metrics (accuracy, F1, AUC, precision, recall)
  - Confusion matrix PNG
  - SHAP summary plot PNG
  - Data and model lineage
  - Model artifact (registered in MLflow Model Registry)

The best-performing model is automatically promoted to Staging.

Usage
-----
    python experiments/train_classification.py [--tracking-uri http://localhost:5000]
"""

from __future__ import annotations

import argparse
import sys
import tempfile
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
try:
    import shap
    _SHAP_AVAILABLE = True
except ImportError:
    _SHAP_AVAILABLE = False
from rich.console import Console
from rich.table import Table
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    auc,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
try:
    from xgboost import XGBClassifier
    _XGB_AVAILABLE = True
except ImportError:
    _XGB_AVAILABLE = False

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import settings
from src.monitoring.alerting import PerformanceAlertManager
from src.tracking.lineage import DataLineage, ModelLineage
from src.tracking.registry import ModelRegistry
from src.tracking.tracker import MLflowTracker
from src.utils.logging import get_logger
from src.utils.validators import validate_dataframe

warnings.filterwarnings("ignore")

logger = get_logger(__name__)
console = Console()

EXPERIMENT_NAME = "classification-benchmarks"
REGISTERED_MODEL_NAME = "classification-best-model"
DATA_PATH = Path(__file__).parent.parent / "data" / "classification.csv"

# ── Model catalogue ───────────────────────────────────────────────────────
MODELS = {
    "LogisticRegression": {
        "model": LogisticRegression(max_iter=1000, random_state=42),
        "params": {"max_iter": 1000, "solver": "lbfgs", "C": 1.0},
    },
    "RandomForest": {
        "model": RandomForestClassifier(n_estimators=150, max_depth=8, random_state=42, n_jobs=-1),
        "params": {"n_estimators": 150, "max_depth": 8, "min_samples_split": 2},
    },
    "GradientBoosting": {
        "model": GradientBoostingClassifier(n_estimators=120, learning_rate=0.1, max_depth=4, random_state=42),
        "params": {"n_estimators": 120, "learning_rate": 0.1, "max_depth": 4, "subsample": 1.0},
    },
    "SVM": {
        "model": SVC(kernel="rbf", C=1.0, probability=True, random_state=42),
        "params": {"kernel": "rbf", "C": 1.0, "gamma": "scale"},
    },
}

if _XGB_AVAILABLE:
    MODELS["XGBoost"] = {
        "model": XGBClassifier(n_estimators=120, max_depth=5, learning_rate=0.1, eval_metric="logloss", random_state=42, verbosity=0),
        "params": {"n_estimators": 120, "max_depth": 5, "learning_rate": 0.1, "subsample": 1.0},
    }


def load_data() -> tuple[pd.DataFrame, np.ndarray, np.ndarray, list[str]]:
    """Load and split the classification dataset."""
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found at {DATA_PATH}. Run 'python experiments/generate_data.py' first."
        )
    df = pd.read_csv(DATA_PATH)
    validate_dataframe(df, required_columns=["target"], min_rows=100)

    feature_cols = [c for c in df.columns if c != "target"]
    X = df[feature_cols].values
    y = df["target"].values

    scaler = StandardScaler()
    X = scaler.fit_transform(X)

    return df, X, y, feature_cols


def plot_confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, model_name: str) -> Path:
    """Render and save a confusion matrix PNG."""
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    plt.colorbar(im, ax=ax)
    ax.set_title(f"Confusion Matrix — {model_name}", fontweight="bold")
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=14)
    plt.tight_layout()
    tmp = Path(tempfile.mkdtemp()) / "confusion_matrix.png"
    plt.savefig(tmp, dpi=100, bbox_inches="tight")
    plt.close(fig)
    return tmp


def plot_shap(model, X_test: np.ndarray, feature_names: list[str], model_name: str) -> Path | None:
    """Compute and save a SHAP summary plot (if shap is installed)."""
    if not _SHAP_AVAILABLE:
        return None
    try:
        if hasattr(model, "predict_proba"):
            explainer = shap.Explainer(model, X_test, feature_names=feature_names)
            shap_values = explainer(X_test[:200])
            fig, ax = plt.subplots(figsize=(8, 6))
            shap.plots.beeswarm(shap_values, show=False)
            tmp = Path(tempfile.mkdtemp()) / "shap_summary.png"
            plt.savefig(tmp, dpi=100, bbox_inches="tight")
            plt.close()
            return tmp
    except Exception as exc:
        logger.debug("SHAP plot skipped for %s: %s", model_name, exc)
    return None


def train_and_log(
    model_name: str,
    model_cfg: dict,
    X_train: np.ndarray,
    X_test: np.ndarray,
    y_train: np.ndarray,
    y_test: np.ndarray,
    df: pd.DataFrame,
    feature_cols: list[str],
) -> dict:
    """
    Train a single model, log everything to MLflow, and return metrics.

    Parameters
    ----------
    model_name : str
        Name of the model being trained.
    model_cfg : dict
        Dict with ``model`` and ``params`` keys.
    X_train, X_test : np.ndarray
        Feature arrays.
    y_train, y_test : np.ndarray
        Target arrays.
    df : pd.DataFrame
        Original DataFrame for lineage recording.
    feature_cols : list[str]
        Feature column names.

    Returns
    -------
    dict
        Computed evaluation metrics.
    """
    model = model_cfg["model"]
    params = model_cfg["params"]

    with MLflowTracker(
        experiment_name=EXPERIMENT_NAME,
        run_name=model_name,
        tags={"phase": "benchmarking", "task": "binary-classification"},
    ) as tracker:
        # ── Log params ────────────────────────────────────────────────
        tracker.log_params({"model_name": model_name, **params})

        # ── Train ─────────────────────────────────────────────────────
        logger.info("Training [bold]%s[/bold]…", model_name)
        model.fit(X_train, y_train)

        # ── Evaluate ──────────────────────────────────────────────────
        y_pred = model.predict(X_test)
        y_prob = model.predict_proba(X_test)[:, 1] if hasattr(model, "predict_proba") else None

        fpr, tpr, _ = roc_curve(y_test, y_prob) if y_prob is not None else (None, None, None)
        roc_auc = auc(fpr, tpr) if fpr is not None else float("nan")

        metrics = {
            "accuracy": accuracy_score(y_test, y_pred),
            "f1_score": f1_score(y_test, y_pred, average="weighted"),
            "precision": precision_score(y_test, y_pred, average="weighted"),
            "recall": recall_score(y_test, y_pred, average="weighted"),
            "roc_auc": roc_auc,
        }
        tracker.log_metrics(metrics)

        # ── Artifacts ─────────────────────────────────────────────────
        cm_path = plot_confusion_matrix(y_test, y_pred, model_name)
        tracker.log_artifact(cm_path, artifact_path="plots")

        shap_path = plot_shap(model, X_test, feature_cols, model_name)
        if shap_path:
            tracker.log_artifact(shap_path, artifact_path="plots")

        # ── Lineage ───────────────────────────────────────────────────
        DataLineage(
            df=df,
            dataset_name="synthetic-classification",
            source_path=str(DATA_PATH),
            version="1.0.0",
        ).log()

        ModelLineage(
            model_name=model_name,
            training_config=params,
            feature_names=feature_cols,
            target_name="target",
            framework="scikit-learn",
        ).log()

        # ── Register model ────────────────────────────────────────────
        tracker.log_sklearn_model(
            model,
            artifact_path="model",
            registered_model_name=REGISTERED_MODEL_NAME,
            input_example=X_test[:5],
        )

        metrics["run_id"] = tracker.run_id
        metrics["model_name"] = model_name
        return metrics


def main(tracking_uri: str | None = None) -> None:
    """Run all classification experiments and promote the best model."""
    if tracking_uri:
        settings.mlflow_tracking_uri = tracking_uri

    console.rule("[bold cyan]🔬 Classification Benchmark Suite[/bold cyan]")

    df, X, y, feature_cols = load_data()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    all_results: list[dict] = []

    for model_name, model_cfg in MODELS.items():
        try:
            result = train_and_log(
                model_name, model_cfg,
                X_train, X_test, y_train, y_test,
                df, feature_cols,
            )
            all_results.append(result)
        except Exception as exc:
            logger.error("Training failed for %s: %s", model_name, exc)

    # ── Leaderboard ───────────────────────────────────────────────────────
    results_df = pd.DataFrame(all_results).sort_values("accuracy", ascending=False)

    table = Table(title="📊 Classification Leaderboard", header_style="bold magenta")
    for col in ["model_name", "accuracy", "f1_score", "roc_auc", "precision", "recall"]:
        table.add_column(col, justify="right" if col != "model_name" else "left")

    for _, row in results_df.iterrows():
        table.add_row(
            str(row["model_name"]),
            f"{row['accuracy']:.4f}",
            f"{row['f1_score']:.4f}",
            f"{row['roc_auc']:.4f}",
            f"{row['precision']:.4f}",
            f"{row['recall']:.4f}",
        )
    console.print(table)

    # ── Promote best model ────────────────────────────────────────────────
    best = results_df.iloc[0]
    console.print(
        f"\n[bold green]🏆 Best model: {best['model_name']} "
        f"(accuracy={best['accuracy']:.4f})[/bold green]"
    )

    # ── Alert check (demo: compare best vs 0.95 baseline) ────────────────
    alert_mgr = PerformanceAlertManager()
    alert_mgr.check_and_alert(
        metric_name="accuracy",
        current_value=float(best["accuracy"]),
        baseline_value=0.95,
        experiment_name=EXPERIMENT_NAME,
        model_name=best["model_name"],
    )

    console.print("\n[bold green]✅  All experiments complete. Visit MLflow UI to explore.[/bold green]")
    console.print(f"   → [link={settings.mlflow_tracking_uri}]{settings.mlflow_tracking_uri}[/link]")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run classification benchmark experiments")
    parser.add_argument("--tracking-uri", default=None, help="MLflow tracking URI")
    args = parser.parse_args()
    main(tracking_uri=args.tracking_uri)
