"""
tests/test_tracker.py — Unit tests for MLflowTracker.

Tests cover the context manager protocol, param/metric logging,
artifact upload, auto-tagging, and failure handling.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import mlflow
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.tracking.tracker import MLflowTracker
from src.utils.validators import ValidationError


class TestMLflowTrackerContextManager:
    """Tests for the context manager lifecycle."""

    def test_context_manager_starts_and_ends_run(self, tmp_tracking_uri: str) -> None:
        """Run should be FINISHED after exiting context."""
        with MLflowTracker(tracking_uri=tmp_tracking_uri) as tracker:
            assert tracker.run_id is not None
            run = mlflow.get_run(tracker.run_id)
            assert run.info.status == "RUNNING"

        # After context exit, run should be FINISHED
        run = mlflow.get_run(tracker.run_id)
        assert run.info.status == "FINISHED"

    def test_context_manager_marks_run_failed_on_exception(self, tmp_tracking_uri: str) -> None:
        """Exceptions inside the context should mark the run as FAILED."""
        run_id: str | None = None
        with pytest.raises(ValueError):
            with MLflowTracker(tracking_uri=tmp_tracking_uri) as tracker:
                run_id = tracker.run_id
                raise ValueError("Simulated training failure")

        assert run_id is not None
        run = mlflow.get_run(run_id)
        assert run.info.status == "FAILED"

    def test_run_is_named_correctly(self, tmp_tracking_uri: str) -> None:
        """Run should carry the provided run_name tag."""
        with MLflowTracker(
            run_name="test-run-name",
            tracking_uri=tmp_tracking_uri,
        ) as tracker:
            run = mlflow.get_run(tracker.run_id)
            assert run.data.tags.get("mlflow.runName") == "test-run-name"


class TestMLflowTrackerLogging:
    """Tests for parameter and metric logging."""

    def test_log_params_stores_values(self, tmp_tracking_uri: str, sample_params: dict) -> None:
        """Logged params should be retrievable from the MLflow run."""
        with MLflowTracker(tracking_uri=tmp_tracking_uri) as tracker:
            tracker.log_params(sample_params)
            run = mlflow.get_run(tracker.run_id)
            assert run.data.params["n_estimators"] == "100"
            assert run.data.params["max_depth"] == "5"

    def test_log_metrics_stores_values(self, tmp_tracking_uri: str, sample_metrics: dict) -> None:
        """Logged metrics should be retrievable from the MLflow run."""
        with MLflowTracker(tracking_uri=tmp_tracking_uri) as tracker:
            tracker.log_metrics(sample_metrics)
            run = mlflow.get_run(tracker.run_id)
            assert abs(run.data.metrics["accuracy"] - 0.9500) < 1e-6

    def test_log_metrics_with_step(self, tmp_tracking_uri: str) -> None:
        """Step argument should be passed through correctly."""
        with MLflowTracker(tracking_uri=tmp_tracking_uri) as tracker:
            for step, val in enumerate([0.7, 0.8, 0.9, 0.95]):
                tracker.log_metrics({"accuracy": val}, step=step)
            client = mlflow.tracking.MlflowClient()
            history = client.get_metric_history(tracker.run_id, "accuracy")
            assert len(history) == 4
            assert history[-1].value == pytest.approx(0.95)

    def test_log_params_raises_on_empty_key(self, tmp_tracking_uri: str) -> None:
        """Empty param key should raise ValidationError."""
        with MLflowTracker(tracking_uri=tmp_tracking_uri) as _:
            with pytest.raises(ValidationError):
                from src.utils.validators import validate_params
                validate_params({"": "value"})

    def test_log_metrics_raises_on_non_numeric(self, tmp_tracking_uri: str) -> None:
        """Non-numeric metric value should raise ValidationError."""
        with MLflowTracker(tracking_uri=tmp_tracking_uri) as _:
            with pytest.raises(ValidationError):
                from src.utils.validators import validate_metrics
                validate_metrics({"accuracy": "not-a-float"})


class TestMLflowTrackerAutoTags:
    """Tests for automatic environment tagging."""

    def test_auto_tags_include_python_version(self, tmp_tracking_uri: str) -> None:
        """Run should have python_version tag."""
        with MLflowTracker(tracking_uri=tmp_tracking_uri) as tracker:
            run = mlflow.get_run(tracker.run_id)
            assert "python_version" in run.data.tags

    def test_auto_tags_include_hostname(self, tmp_tracking_uri: str) -> None:
        """Run should have hostname tag."""
        with MLflowTracker(tracking_uri=tmp_tracking_uri) as tracker:
            run = mlflow.get_run(tracker.run_id)
            assert "hostname" in run.data.tags

    def test_custom_tags_are_applied(self, tmp_tracking_uri: str) -> None:
        """User-supplied tags should appear on the run."""
        custom_tags = {"team": "nlp", "env": "staging"}
        with MLflowTracker(
            tags=custom_tags,
            tracking_uri=tmp_tracking_uri,
        ) as tracker:
            run = mlflow.get_run(tracker.run_id)
            assert run.data.tags.get("team") == "nlp"
            assert run.data.tags.get("env") == "staging"


class TestMLflowTrackerModelLogging:
    """Tests for model logging and artifact upload."""

    def test_log_sklearn_model(
        self, tmp_tracking_uri: str, fitted_lr_model: Any
    ) -> None:
        """Logged sklearn model should produce a non-null model URI."""
        with MLflowTracker(tracking_uri=tmp_tracking_uri) as tracker:
            info = tracker.log_sklearn_model(fitted_lr_model, artifact_path="model")
            # MLflow 3.x uses model_uri; fallback to artifact_uri for older versions
            model_uri = getattr(info, "model_uri", None) or getattr(info, "artifact_uri", None)
            assert model_uri is not None
            assert "model" in model_uri

    def test_log_artifact_file(self, tmp_tracking_uri: str, tmp_path: Path) -> None:
        """Uploading a local file artifact should succeed."""
        artifact_file = tmp_path / "test_artifact.txt"
        artifact_file.write_text("hello artifact")
        with MLflowTracker(tracking_uri=tmp_tracking_uri) as tracker:
            tracker.log_artifact(artifact_file)
