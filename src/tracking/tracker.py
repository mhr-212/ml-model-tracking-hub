"""
src/tracking/tracker.py — MLflowTracker — core tracking abstraction.

Wraps the low-level MLflow Python client in a context-manager-friendly
class that adds auto-tagging, structured error handling, per-run file
logging, and helper methods for common patterns.

Example
-------
>>> from src.tracking.tracker import MLflowTracker
>>> with MLflowTracker(experiment_name="fraud-detection") as tracker:
...     tracker.log_params({"n_estimators": 100, "max_depth": 5})
...     tracker.log_metrics({"accuracy": 0.98, "f1_score": 0.97})
...     tracker.log_sklearn_model(model, artifact_path="model")
"""

from __future__ import annotations

import platform
import socket
import subprocess
import sys
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Generator

import mlflow
import mlflow.sklearn
from mlflow.exceptions import MlflowException
from mlflow.tracking import MlflowClient

from src.config import settings
from src.utils.logging import get_logger
from src.utils.validators import validate_artifact_path, validate_metrics, validate_params


class MLflowTracker:
    """
    High-level MLflow tracking client with auto-tagging and structured
    error handling.

    Supports both explicit lifecycle management (``start()`` / ``end()``)
    and the preferred context-manager pattern (``with MLflowTracker(...)``).

    Parameters
    ----------
    experiment_name : str | None
        Name of the experiment.  Defaults to ``settings.mlflow_experiment_name``.
    tracking_uri : str | None
        MLflow tracking server URI.  Defaults to ``settings.mlflow_tracking_uri``.
    run_name : str | None
        Human-readable name for this run.
    tags : dict[str, str] | None
        Additional tags to attach to the run.

    Attributes
    ----------
    run_id : str | None
        Active run identifier, set after ``start()`` is called.
    client : MlflowClient
        Low-level MLflow client for advanced operations.
    """

    def __init__(
        self,
        experiment_name: str | None = None,
        tracking_uri: str | None = None,
        run_name: str | None = None,
        tags: dict[str, str] | None = None,
    ) -> None:
        self._experiment_name = experiment_name or settings.mlflow_experiment_name
        self._tracking_uri = tracking_uri or settings.mlflow_tracking_uri
        self._run_name = run_name
        self._extra_tags = tags or {}
        self.run_id: str | None = None
        self._active_run: mlflow.ActiveRun | None = None

        mlflow.set_tracking_uri(self._tracking_uri)
        self.client = MlflowClient(tracking_uri=self._tracking_uri)
        self._logger = get_logger(__name__)

    # ── Lifecycle ─────────────────────────────────────────────────────────
    def start(self) -> "MLflowTracker":
        """
        Start a new MLflow run and return self for chaining.

        Returns
        -------
        MLflowTracker
            Self, to allow ``tracker.start().log_params(...)`` chains.

        Raises
        ------
        MlflowException
            If the MLflow server is unreachable or experiment creation fails.
        """
        try:
            mlflow.set_experiment(self._experiment_name)
            self._active_run = mlflow.start_run(
                run_name=self._run_name,
                tags=self._build_auto_tags(),
            )
            self.run_id = self._active_run.info.run_id
            # Reinitialise logger with run_id for per-run log file
            self._logger = get_logger(__name__, run_id=self.run_id)
            self._logger.info(
                "[bold green]Run started[/bold green] — ID: %s  Experiment: %s",
                self.run_id,
                self._experiment_name,
            )
        except MlflowException as exc:
            self._logger.error("Failed to start MLflow run: %s", exc)
            raise
        return self

    def end(self, status: str = "FINISHED") -> None:
        """
        End the active run.

        Parameters
        ----------
        status : str
            Final run status — one of FINISHED | FAILED | KILLED.
        """
        if self._active_run:
            mlflow.end_run(status=status)
            self._logger.info(
                "[bold blue]Run ended[/bold blue] — ID: %s  Status: %s",
                self.run_id,
                status,
            )
            self._active_run = None

    # ── Context manager ───────────────────────────────────────────────────
    def __enter__(self) -> "MLflowTracker":
        return self.start()

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        status = "FAILED" if exc_type else "FINISHED"
        if exc_type:
            self._logger.error("Run failed with exception: %s — %s", exc_type.__name__, exc_val)
        self.end(status=status)

    # ── Logging methods ───────────────────────────────────────────────────
    def log_params(self, params: dict[str, Any]) -> None:
        """
        Log hyperparameters to the active run.

        Parameters
        ----------
        params : dict[str, Any]
            Hyperparameter name-value pairs.  Values are coerced to str.

        Raises
        ------
        ValidationError
            If params dictionary fails validation.
        MlflowException
            On MLflow server errors.
        """
        clean = validate_params(params)
        try:
            mlflow.log_params(clean)
            self._logger.debug("Logged %d params", len(clean))
        except MlflowException as exc:
            self._logger.error("Failed to log params: %s", exc)
            raise

    def log_metrics(self, metrics: dict[str, Any], step: int | None = None) -> None:
        """
        Log evaluation metrics to the active run.

        Parameters
        ----------
        metrics : dict[str, Any]
            Metric name-value pairs.  Values are coerced to float.
        step : int | None
            Optional step counter (e.g., epoch number).

        Raises
        ------
        ValidationError
            If any metric value is not numeric.
        MlflowException
            On MLflow server errors.
        """
        clean = validate_metrics(metrics)
        try:
            mlflow.log_metrics(clean, step=step)
            self._logger.info("Metrics — %s", "  ".join(f"{k}: {v:.4f}" for k, v in clean.items()))
        except MlflowException as exc:
            self._logger.error("Failed to log metrics: %s", exc)
            raise

    def log_artifact(self, local_path: str | Path, artifact_path: str | None = None) -> None:
        """
        Upload a local file or directory to the artifact store.

        Parameters
        ----------
        local_path : str | Path
            Local filesystem path to the artifact.
        artifact_path : str | None
            Sub-directory in the artifact store to upload to.

        Raises
        ------
        ValidationError
            If the path does not exist.
        """
        validated = validate_artifact_path(local_path)
        mlflow.log_artifact(str(validated), artifact_path=artifact_path)
        self._logger.debug("Uploaded artifact: %s", validated)

    def log_sklearn_model(
        self,
        model: Any,
        artifact_path: str = "model",
        registered_model_name: str | None = None,
        input_example: Any = None,
    ) -> mlflow.models.model.ModelInfo:
        """
        Log a scikit-learn model and optionally register it.

        Parameters
        ----------
        model : Any
            A fitted scikit-learn estimator.
        artifact_path : str
            Artifact directory name inside the run.
        registered_model_name : str | None
            If provided, registers the model in the MLflow Model Registry.
        input_example : Any
            Optional sample input for schema inference.

        Returns
        -------
        mlflow.models.model.ModelInfo
            Model info object with run_id and artifact_uri.
        """
        info = mlflow.sklearn.log_model(
            sk_model=model,
            artifact_path=artifact_path,
            registered_model_name=registered_model_name,
            input_example=input_example,
        )
        # MLflow 3.x renamed artifact_uri → model_uri; fallback for older versions
        model_uri = getattr(info, "model_uri", None) or getattr(info, "artifact_uri", "unknown")
        self._logger.info(
            "[bold]Model logged[/bold] — model_uri: %s", model_uri
        )
        return info

    def set_tag(self, key: str, value: str) -> None:
        """Set a single tag on the active run."""
        mlflow.set_tag(key, value)

    def set_tags(self, tags: dict[str, str]) -> None:
        """Set multiple tags on the active run."""
        mlflow.set_tags(tags)

    # ── Private helpers ───────────────────────────────────────────────────
    def _build_auto_tags(self) -> dict[str, str]:
        """Build a dictionary of environment-level auto-tags."""
        tags: dict[str, str] = {
            "mlflow.runName": self._run_name or "unnamed",
            "python_version": sys.version.split()[0],
            "platform": platform.platform(),
            "hostname": socket.gethostname(),
            "started_at": datetime.now(timezone.utc).isoformat(),
        }

        # Attempt to capture git commit hash
        try:
            commit = subprocess.check_output(
                ["git", "rev-parse", "--short", "HEAD"],
                stderr=subprocess.DEVNULL,
                text=True,
            ).strip()
            tags["git_commit"] = commit
        except (subprocess.CalledProcessError, FileNotFoundError):
            tags["git_commit"] = "unknown"

        tags.update(self._extra_tags)
        return tags
