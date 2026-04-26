"""
experiments/train_regression.py — Multi-model regression experiment.

Trains 4 regression models (Ridge, Lasso, Random Forest, Gradient Boosting)
and logs full experiment metadata to MLflow, including metrics (MAE, MSE,
RMSE, R²), a residual plot, and data/model lineage.

Usage
-----
    python experiments/train_regression.py
"""

from __future__ import annotations

import sys
import tempfile
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from rich.console import Console
from rich.table import Table
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Lasso, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import settings
from src.tracking.lineage import DataLineage, ModelLineage
from src.tracking.tracker import MLflowTracker
from src.utils.logging import get_logger
from src.utils.validators import validate_dataframe

warnings.filterwarnings("ignore")

logger = get_logger(__name__)
console = Console()

EXPERIMENT_NAME = "regression-benchmarks"
DATA_PATH = Path(__file__).parent.parent / "data" / "regression.csv"

MODELS = {
    "Ridge": {
        "model": Ridge(alpha=1.0),
        "params": {"alpha": 1.0, "solver": "auto"},
    },
    "Lasso": {
        "model": Lasso(alpha=0.01, max_iter=2000),
        "params": {"alpha": 0.01, "max_iter": 2000},
    },
    "RandomForest": {
        "model": RandomForestRegressor(n_estimators=100, max_depth=8, random_state=42, n_jobs=-1),
        "params": {"n_estimators": 100, "max_depth": 8},
    },
    "GradientBoosting": {
        "model": GradientBoostingRegressor(n_estimators=100, learning_rate=0.1, max_depth=4, random_state=42),
        "params": {"n_estimators": 100, "learning_rate": 0.1, "max_depth": 4},
    },
}


def plot_residuals(y_true: np.ndarray, y_pred: np.ndarray, model_name: str) -> Path:
    """Generate and save a residual scatter plot."""
    residuals = y_true - y_pred
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle(f"Residual Analysis — {model_name}", fontweight="bold")

    axes[0].scatter(y_pred, residuals, alpha=0.4, s=12, color="#64ffda")
    axes[0].axhline(y=0, color="red", linewidth=1.5, linestyle="--")
    axes[0].set_xlabel("Predicted values")
    axes[0].set_ylabel("Residuals")
    axes[0].set_title("Residuals vs Predicted")

    axes[1].hist(residuals, bins=40, color="#ccd6f6", edgecolor="none", alpha=0.8)
    axes[1].set_xlabel("Residual")
    axes[1].set_ylabel("Frequency")
    axes[1].set_title("Residual Distribution")

    plt.tight_layout()
    tmp = Path(tempfile.mkdtemp()) / "residuals.png"
    plt.savefig(tmp, dpi=100, bbox_inches="tight")
    plt.close(fig)
    return tmp


def main() -> None:
    """Run all regression experiments."""
    console.rule("[bold cyan]📈 Regression Benchmark Suite[/bold cyan]")

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found at {DATA_PATH}. Run 'python experiments/generate_data.py' first."
        )

    df = pd.read_csv(DATA_PATH)
    validate_dataframe(df, required_columns=["target"], min_rows=100)

    feature_cols = [c for c in df.columns if c != "target"]
    X = StandardScaler().fit_transform(df[feature_cols].values)
    y = df["target"].values

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    all_results: list[dict] = []

    for model_name, cfg in MODELS.items():
        with MLflowTracker(
            experiment_name=EXPERIMENT_NAME,
            run_name=model_name,
            tags={"phase": "benchmarking", "task": "regression"},
        ) as tracker:
            tracker.log_params({"model_name": model_name, **cfg["params"]})

            logger.info("Training [bold]%s[/bold]…", model_name)
            cfg["model"].fit(X_train, y_train)
            y_pred = cfg["model"].predict(X_test)

            mse = mean_squared_error(y_test, y_pred)
            metrics = {
                "mae": mean_absolute_error(y_test, y_pred),
                "mse": mse,
                "rmse": float(np.sqrt(mse)),
                "r2_score": r2_score(y_test, y_pred),
            }
            tracker.log_metrics(metrics)

            residual_path = plot_residuals(y_test, y_pred, model_name)
            tracker.log_artifact(residual_path, artifact_path="plots")

            DataLineage(df=df, dataset_name="synthetic-regression", source_path=str(DATA_PATH)).log()
            ModelLineage(
                model_name=model_name,
                training_config=cfg["params"],
                feature_names=feature_cols,
                target_name="target",
            ).log()

            tracker.log_sklearn_model(cfg["model"], artifact_path="model")
            metrics.update({"model_name": model_name, "run_id": tracker.run_id})
            all_results.append(metrics)

    # Leaderboard
    results_df = pd.DataFrame(all_results).sort_values("r2_score", ascending=False)
    table = Table(title="📊 Regression Leaderboard", header_style="bold magenta")
    for col in ["model_name", "r2_score", "rmse", "mae", "mse"]:
        table.add_column(col, justify="right" if col != "model_name" else "left")
    for _, row in results_df.iterrows():
        table.add_row(row["model_name"], f"{row['r2_score']:.4f}", f"{row['rmse']:.4f}", f"{row['mae']:.4f}", f"{row['mse']:.4f}")
    console.print(table)
    console.print("\n[bold green]✅  Regression experiments complete.[/bold green]")


if __name__ == "__main__":
    main()
