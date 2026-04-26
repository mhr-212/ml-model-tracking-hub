"""
tests/conftest.py — Shared pytest fixtures for the test suite.

Fixtures
--------
tmp_tracking_uri : str
    A SQLite-backed MLflow tracking URI in a temp directory.
    Auto-configured before each test, torn down after.
sample_df : pd.DataFrame
    A small synthetic binary classification DataFrame for testing.
sample_metrics : dict[str, float]
    A sample metrics dictionary.
sample_params : dict[str, Any]
    A sample hyperparameters dictionary.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Generator

import mlflow
import pandas as pd
import pytest
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


@pytest.fixture(autouse=True)
def reset_mlflow(tmp_path: Path) -> Generator[None, None, None]:
    """
    Configure MLflow to use a temporary SQLite database for each test.

    Uses sqlite:/// which is supported on all platforms in MLflow 3.x.
    The file:// scheme was dropped for local tracking on Windows in MLflow 3.
    """
    db_path = tmp_path / "mlflow.db"
    tracking_uri = f"sqlite:///{db_path}"
    mlflow.set_tracking_uri(tracking_uri)
    yield
    mlflow.end_run()


@pytest.fixture
def tmp_tracking_uri(tmp_path: Path) -> str:
    """Return the temporary MLflow tracking URI (SQLite-backed)."""
    db_path = tmp_path / "mlflow.db"
    return f"sqlite:///{db_path}"


@pytest.fixture
def sample_df() -> pd.DataFrame:
    """Return a 200-row binary classification DataFrame."""
    X, y = make_classification(
        n_samples=200,
        n_features=10,
        n_informative=5,
        random_state=42,
    )
    df = pd.DataFrame(X, columns=[f"feature_{i:02d}" for i in range(10)])
    df["target"] = y
    return df


@pytest.fixture
def sample_metrics() -> dict[str, float]:
    return {
        "accuracy": 0.9500,
        "f1_score": 0.9480,
        "precision": 0.9490,
        "recall": 0.9470,
        "roc_auc": 0.9800,
    }


@pytest.fixture
def sample_params() -> dict[str, Any]:
    return {
        "n_estimators": 100,
        "max_depth": 5,
        "learning_rate": 0.1,
        "subsample": 0.8,
    }


@pytest.fixture
def fitted_lr_model(sample_df: pd.DataFrame):
    """Return a fitted LogisticRegression model on the sample data."""
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import StandardScaler

    feature_cols = [c for c in sample_df.columns if c != "target"]
    X = StandardScaler().fit_transform(sample_df[feature_cols].values)
    y = sample_df["target"].values
    X_train, _, y_train, _ = train_test_split(X, y, test_size=0.2, random_state=42)
    model = LogisticRegression(max_iter=500, random_state=42)
    model.fit(X_train, y_train)
    return model
