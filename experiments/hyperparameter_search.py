"""
experiments/hyperparameter_search.py — Optuna HPO with MLflow nested runs.

Performs Bayesian hyperparameter optimisation on a RandomForestClassifier
using Optuna, logging each trial as a nested MLflow run.  The best
hyperparameter configuration is then used to train the final model,
which is registered in the MLflow Model Registry.

Demonstrates:
  - Optuna + MLflow integration (nested runs)
  - Convergence plot as an MLflow artifact
  - Best model promotion to Staging

Usage
-----
    python experiments/hyperparameter_search.py [--n-trials 50]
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
import optuna
import pandas as pd
from rich.console import Console
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import mlflow

from src.config import settings
from src.tracking.lineage import DataLineage, ModelLineage
from src.tracking.registry import ModelRegistry
from src.tracking.tracker import MLflowTracker
from src.utils.logging import get_logger

warnings.filterwarnings("ignore")
optuna.logging.set_verbosity(optuna.logging.WARNING)

logger = get_logger(__name__)
console = Console()

EXPERIMENT_NAME = "hpo-random-forest"
REGISTERED_MODEL_NAME = "hpo-best-classifier"
DATA_PATH = Path(__file__).parent.parent / "data" / "classification.csv"


def load_data() -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Load and scale the dataset, return (X, y, feature_names)."""
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found at {DATA_PATH}. Run 'python experiments/generate_data.py' first."
        )
    df = pd.read_csv(DATA_PATH)
    feature_cols = [c for c in df.columns if c != "target"]
    X = StandardScaler().fit_transform(df[feature_cols].values)
    y = df["target"].values
    return X, y, feature_cols


def make_objective(
    X_train: np.ndarray,
    y_train: np.ndarray,
    parent_run_id: str,
) -> optuna.study.Study:
    """
    Build an Optuna objective that logs each trial as a nested MLflow run.

    Parameters
    ----------
    X_train, y_train : np.ndarray
        Training arrays.
    parent_run_id : str
        MLflow run ID of the parent HPO run (for nesting).

    Returns
    -------
    Callable
        Objective function for ``optuna.create_study``.
    """
    def objective(trial: optuna.Trial) -> float:
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 50, 300),
            "max_depth": trial.suggest_int("max_depth", 3, 15),
            "min_samples_split": trial.suggest_int("min_samples_split", 2, 20),
            "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 10),
            "max_features": trial.suggest_categorical("max_features", ["sqrt", "log2", None]),
        }

        model = RandomForestClassifier(**params, random_state=42, n_jobs=-1)
        cv_scores = cross_val_score(model, X_train, y_train, cv=3, scoring="accuracy", n_jobs=-1)
        mean_acc = float(cv_scores.mean())

        # Log each trial as a nested run
        with mlflow.start_run(run_name=f"trial-{trial.number:03d}", nested=True):
            mlflow.log_params({k: str(v) for k, v in params.items()})
            mlflow.log_metric("cv_accuracy_mean", mean_acc)
            mlflow.log_metric("cv_accuracy_std", float(cv_scores.std()))

        return mean_acc

    return objective


def plot_convergence(study: optuna.Study) -> Path:
    """Plot Optuna convergence (best value over trials)."""
    best_values = [
        max(t.value for t in study.trials if t.value is not None and t.number <= i)
        for i in range(len(study.trials))
    ]
    trial_nums = list(range(len(study.trials)))

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(trial_nums, best_values, color="#64ffda", linewidth=2, marker="o", markersize=3)
    ax.set_xlabel("Trial Number")
    ax.set_ylabel("Best CV Accuracy")
    ax.set_title("Optuna HPO Convergence", fontweight="bold")
    ax.grid(True, alpha=0.3)
    plt.tight_layout()

    tmp = Path(tempfile.mkdtemp()) / "hpo_convergence.png"
    plt.savefig(tmp, dpi=100, bbox_inches="tight")
    plt.close(fig)
    return tmp


def main(n_trials: int = 50) -> None:
    """Run Optuna HPO and log results to MLflow."""
    console.rule("[bold cyan]🔬 Hyperparameter Optimisation (Optuna + MLflow)[/bold cyan]")
    mlflow.set_tracking_uri(settings.mlflow_tracking_uri)

    X, y, feature_cols = load_data()
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

    with MLflowTracker(
        experiment_name=EXPERIMENT_NAME,
        run_name="optuna-hpo-parent",
        tags={"phase": "hpo", "optimizer": "optuna", "n_trials": str(n_trials)},
    ) as tracker:
        tracker.log_params({"n_trials": n_trials, "model_type": "RandomForestClassifier"})

        console.print(f"  Running {n_trials} Optuna trials…")

        study = optuna.create_study(direction="maximize", study_name="rf-hpo")
        study.optimize(
            make_objective(X_train, y_train, parent_run_id=tracker.run_id),
            n_trials=n_trials,
            show_progress_bar=False,
        )

        best_params = study.best_params
        best_cv_acc = study.best_value

        console.print(f"\n[bold green]Best CV Accuracy: {best_cv_acc:.4f}[/bold green]")
        console.print(f"Best params: {best_params}")

        # Final model with best params
        final_model = RandomForestClassifier(**best_params, random_state=42, n_jobs=-1)
        final_model.fit(X_train, y_train)
        y_pred = final_model.predict(X_test)

        final_metrics = {
            "best_cv_accuracy": best_cv_acc,
            "test_accuracy": accuracy_score(y_test, y_pred),
            "test_f1": f1_score(y_test, y_pred, average="weighted"),
        }
        tracker.log_metrics(final_metrics)
        tracker.log_params({"best_" + k: str(v) for k, v in best_params.items()})

        conv_path = plot_convergence(study)
        tracker.log_artifact(conv_path, artifact_path="plots")

        DataLineage(df=pd.read_csv(DATA_PATH), dataset_name="synthetic-classification", source_path=str(DATA_PATH)).log()
        ModelLineage(
            model_name="RandomForestClassifier-HPO",
            training_config=best_params,
            feature_names=feature_cols,
            target_name="target",
        ).log()

        tracker.log_sklearn_model(
            final_model,
            artifact_path="model",
            registered_model_name=REGISTERED_MODEL_NAME,
        )

        console.print(f"\n[bold]Test accuracy: {final_metrics['test_accuracy']:.4f}[/bold]")
        console.print("[bold green]✅  HPO complete.[/bold green]")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-trials", type=int, default=50)
    args = parser.parse_args()
    main(n_trials=args.n_trials)
