"""
tests/integration/test_full_pipeline.py — End-to-end integration test.

Exercises the complete workflow:
  1. Generate synthetic data
  2. Train a model with MLflowTracker
  3. Log metrics, params, lineage, and model artifact
  4. Query the run back from MLflow
  5. Assert all values are correctly stored

All operations use a temp-dir SQLite-backed MLflow store
(no real server required, compatible with MLflow 3.x on Windows).
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import mlflow
import numpy as np
import pandas as pd
import pytest
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from src.monitoring.alerting import PerformanceAlertManager
from src.tracking.lineage import DataLineage, ModelLineage
from src.tracking.tracker import MLflowTracker


@pytest.mark.integration
class TestFullPipeline:
    """Integration tests for the complete tracking pipeline."""

    def _build_dataset(self) -> tuple[pd.DataFrame, np.ndarray, np.ndarray, list[str]]:
        """Generate a small synthetic dataset for the integration test."""
        X_raw, y = make_classification(n_samples=300, n_features=8, random_state=0)
        feature_cols = [f"f{i}" for i in range(8)]
        df = pd.DataFrame(X_raw, columns=feature_cols)
        df["target"] = y
        X = StandardScaler().fit_transform(X_raw)
        return df, X, y, feature_cols

    def test_full_training_run_is_logged(self, tmp_tracking_uri: str) -> None:
        """Full training run should be retrievable with all logged data."""
        df, X, y, feature_cols = self._build_dataset()
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)

        model = LogisticRegression(max_iter=500, random_state=42)
        run_id: str | None = None

        with MLflowTracker(
            experiment_name="integration-test",
            run_name="lr-integration-run",
            tracking_uri=tmp_tracking_uri,
            tags={"env": "test", "framework": "sklearn"},
        ) as tracker:
            run_id = tracker.run_id

            tracker.log_params({
                "model": "LogisticRegression",
                "max_iter": 500,
                "C": 1.0,
            })

            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)

            metrics = {
                "accuracy": accuracy_score(y_test, y_pred),
                "f1_score": f1_score(y_test, y_pred, average="weighted"),
            }
            tracker.log_metrics(metrics)

            DataLineage(df=df, dataset_name="integration-dataset").log()
            ModelLineage(
                model_name="LogisticRegression",
                training_config={"max_iter": 500, "C": 1.0},
                feature_names=feature_cols,
                target_name="target",
            ).log()

            tracker.log_sklearn_model(model, artifact_path="model")

        # ── Assertions ─────────────────────────────────────────────────────
        assert run_id is not None
        mlflow.set_tracking_uri(tmp_tracking_uri)
        run = mlflow.get_run(run_id)

        # Status
        assert run.info.status == "FINISHED"

        # Params
        assert run.data.params["model"] == "LogisticRegression"
        assert run.data.params["max_iter"] == "500"

        # Metrics
        assert "accuracy" in run.data.metrics
        assert 0.0 <= run.data.metrics["accuracy"] <= 1.0
        assert "f1_score" in run.data.metrics

        # Tags
        assert run.data.tags.get("env") == "test"
        assert "python_version" in run.data.tags

    def test_alert_manager_does_not_fire_on_good_model(self) -> None:
        """A well-performing model should not trigger an alert."""
        mgr = PerformanceAlertManager(webhook_url=None, threshold=0.05)
        fired = mgr.check_and_alert(
            "accuracy",
            current_value=0.95,
            baseline_value=0.96,
            experiment_name="integration-test",
        )
        assert not fired

    def test_alert_manager_fires_on_degraded_model(self) -> None:
        """A degraded model should trigger an alert."""
        mgr = PerformanceAlertManager(webhook_url=None, threshold=0.05)
        fired = mgr.check_and_alert(
            "accuracy",
            current_value=0.75,
            baseline_value=0.96,
        )
        assert fired
        assert len(mgr.alert_history) == 1
        assert mgr.alert_history[0]["alert_fired"] is True
