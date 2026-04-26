"""
src/tracking/registry.py — Model Registry management helpers.

Provides a high-level ``ModelRegistry`` class that wraps the MLflow
Model Registry API to simplify model promotion, comparison, and
lifecycle management.

Example
-------
>>> from src.tracking.registry import ModelRegistry
>>> registry = ModelRegistry(model_name="fraud-detector")
>>> registry.promote_to_staging(version=1)
>>> registry.promote_to_production(version=1)
>>> registry.compare_runs(experiment_name="fraud-detection", metric="accuracy", top_n=5)
"""

from __future__ import annotations

from typing import Any

import mlflow
import pandas as pd
from mlflow.exceptions import MlflowException
from mlflow.tracking import MlflowClient

from src.config import settings
from src.utils.logging import get_logger

logger = get_logger(__name__)

# Stage constants matching MLflow API
_STAGING = "Staging"
_PRODUCTION = "Production"
_ARCHIVED = "Archived"
_NONE = "None"


class ModelRegistry:
    """
    High-level wrapper for the MLflow Model Registry.

    Manages the full model lifecycle:  None → Staging → Production → Archived.

    Parameters
    ----------
    model_name : str
        Registered model name in the MLflow registry.
    tracking_uri : str | None
        MLflow server URI.  Defaults to ``settings.mlflow_tracking_uri``.
    """

    def __init__(
        self,
        model_name: str,
        tracking_uri: str | None = None,
    ) -> None:
        self.model_name = model_name
        self._uri = tracking_uri or settings.mlflow_tracking_uri
        self.client = MlflowClient(tracking_uri=self._uri)
        mlflow.set_tracking_uri(self._uri)
        self._ensure_registered_model()

    # ── Model lifecycle ───────────────────────────────────────────────────
    def promote_to_staging(self, version: int | str) -> None:
        """
        Transition a model version to the Staging stage.

        Parameters
        ----------
        version : int | str
            Model version number to promote.
        """
        self._transition(version, _STAGING)
        logger.info("Model '%s' v%s → [yellow]Staging[/yellow]", self.model_name, version)

    def promote_to_production(
        self,
        version: int | str,
        archive_existing: bool = True,
    ) -> None:
        """
        Transition a model version to Production.

        Parameters
        ----------
        version : int | str
            Model version number to promote.
        archive_existing : bool
            If True, any currently-Production versions are archived first.
        """
        if archive_existing:
            self._archive_current_production()
        self._transition(version, _PRODUCTION)
        logger.info("Model '%s' v%s → [bold green]Production[/bold green]", self.model_name, version)

    def archive(self, version: int | str) -> None:
        """Move a model version to Archived."""
        self._transition(version, _ARCHIVED)
        logger.info("Model '%s' v%s → Archived", self.model_name, version)

    # ── Querying ──────────────────────────────────────────────────────────
    def get_production_model(self) -> Any:
        """
        Load the latest Production model using ``mlflow.pyfunc``.

        Returns
        -------
        mlflow.pyfunc.PyFuncModel
            Loaded production model.

        Raises
        ------
        ValueError
            If no production model is found.
        """
        versions = self.client.get_latest_versions(self.model_name, stages=[_PRODUCTION])
        if not versions:
            raise ValueError(f"No production model found for '{self.model_name}'")
        uri = f"models:/{self.model_name}/Production"
        logger.info("Loading production model from: %s", uri)
        return mlflow.pyfunc.load_model(uri)

    def list_versions(self) -> pd.DataFrame:
        """
        List all registered versions of this model.

        Returns
        -------
        pd.DataFrame
            DataFrame with columns: version, stage, run_id, creation_time, status.
        """
        versions = self.client.search_model_versions(f"name='{self.model_name}'")
        rows = [
            {
                "version": int(v.version),
                "stage": v.current_stage,
                "run_id": v.run_id,
                "creation_time": pd.to_datetime(v.creation_timestamp, unit="ms"),
                "status": v.status,
            }
            for v in versions
        ]
        return pd.DataFrame(rows).sort_values("version", ascending=False)

    def compare_runs(
        self,
        experiment_name: str,
        metric: str = "accuracy",
        top_n: int = 10,
    ) -> pd.DataFrame:
        """
        Fetch and rank the top N runs in an experiment by a given metric.

        Parameters
        ----------
        experiment_name : str
            MLflow experiment name to query.
        metric : str
            Metric column to rank by (higher = better assumed).
        top_n : int
            Number of runs to return.

        Returns
        -------
        pd.DataFrame
            Ranked run summary with run_id, run_name, status, params, and metrics.

        Raises
        ------
        ValueError
            If the experiment does not exist.
        """
        experiment = self.client.get_experiment_by_name(experiment_name)
        if experiment is None:
            raise ValueError(f"Experiment '{experiment_name}' not found")

        runs = mlflow.search_runs(
            experiment_ids=[experiment.experiment_id],
            order_by=[f"metrics.{metric} DESC"],
            max_results=top_n,
        )

        if runs.empty:
            logger.warning("No runs found in experiment '%s'", experiment_name)
            return runs

        col_metric = f"metrics.{metric}"
        cols = ["run_id", "tags.mlflow.runName", "status", col_metric]
        available = [c for c in cols if c in runs.columns]
        return runs[available].rename(columns={col_metric: metric, "tags.mlflow.runName": "run_name"})

    # ── Private helpers ───────────────────────────────────────────────────
    def _ensure_registered_model(self) -> None:
        """Create the registered model entry if it doesn't already exist."""
        try:
            self.client.create_registered_model(
                name=self.model_name,
                description=f"Auto-registered by ModelRegistry for '{self.model_name}'",
            )
            logger.debug("Registered model created: %s", self.model_name)
        except MlflowException as exc:
            if "already exists" in str(exc).lower() or "RESOURCE_ALREADY_EXISTS" in str(exc):
                logger.debug("Registered model already exists: %s", self.model_name)
            else:
                raise

    def _transition(self, version: int | str, stage: str) -> None:
        self.client.transition_model_version_stage(
            name=self.model_name,
            version=str(version),
            stage=stage,
            archive_existing_versions=False,
        )

    def _archive_current_production(self) -> None:
        """Archive all current Production versions."""
        production_versions = self.client.get_latest_versions(
            self.model_name, stages=[_PRODUCTION]
        )
        for v in production_versions:
            self._transition(v.version, _ARCHIVED)
            logger.debug("Archived v%s before production promotion", v.version)
