"""
src/tracking/lineage.py — Data and model lineage recording.

Records provenance information for datasets and models so that
any trained model can be traced back to the exact data version
and preprocessing configuration that produced it.

Lineage metadata is logged as MLflow artifacts (JSON files) so
they are stored alongside the model and can be retrieved later.

Example
-------
>>> from src.tracking.lineage import DataLineage
>>> lin = DataLineage(df, dataset_name="breast_cancer_v2", source_path="data/raw.csv")
>>> lin.log()          # logs lineage.json to the active MLflow run
"""

from __future__ import annotations

import hashlib
import json
import socket
import sys
import tempfile
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import mlflow
import pandas as pd

from src.utils.logging import get_logger

logger = get_logger(__name__)


@dataclass
class DataLineage:
    """
    Captures provenance information for a dataset used in a training run.

    Parameters
    ----------
    df : pd.DataFrame
        The dataset being tracked.
    dataset_name : str
        Human-readable dataset identifier.
    source_path : str | None
        Filesystem path or URL where the raw data originates.
    version : str | None
        Optional semantic version or data snapshot tag.
    description : str | None
        Free-text description of the dataset.

    Attributes
    ----------
    num_rows : int
        Number of rows in the dataset.
    num_cols : int
        Number of columns in the dataset.
    column_names : list[str]
        Column names.
    dtypes : dict[str, str]
        Column dtype mapping.
    data_hash : str
        SHA-256 hash of the flattened content (first 100 k rows)
        for fast change detection.
    recorded_at : str
        ISO-8601 UTC timestamp of when lineage was captured.
    """

    df: pd.DataFrame
    dataset_name: str
    source_path: str | None = None
    version: str | None = None
    description: str | None = None

    # Computed fields (populated in __post_init__)
    num_rows: int = field(init=False)
    num_cols: int = field(init=False)
    column_names: list[str] = field(init=False)
    dtypes: dict[str, str] = field(init=False)
    data_hash: str = field(init=False)
    recorded_at: str = field(init=False)
    null_counts: dict[str, int] = field(init=False)

    def __post_init__(self) -> None:
        self.num_rows = len(self.df)
        self.num_cols = len(self.df.columns)
        self.column_names = self.df.columns.tolist()
        self.dtypes = {col: str(dtype) for col, dtype in self.df.dtypes.items()}
        self.null_counts = self.df.isnull().sum().to_dict()
        self.data_hash = self._hash_dataframe()
        self.recorded_at = datetime.now(timezone.utc).isoformat()

    def _hash_dataframe(self) -> str:
        """Compute a SHA-256 hash of the DataFrame content."""
        sample = self.df.head(100_000)
        content = (
            sample.to_csv(index=False).encode("utf-8")
        )
        return hashlib.sha256(content).hexdigest()

    def to_dict(self) -> dict[str, Any]:
        """Serialise lineage metadata to a plain dictionary (no df)."""
        return {
            "dataset_name": self.dataset_name,
            "source_path": self.source_path,
            "version": self.version,
            "description": self.description,
            "num_rows": self.num_rows,
            "num_cols": self.num_cols,
            "column_names": self.column_names,
            "dtypes": self.dtypes,
            "null_counts": {k: int(v) for k, v in self.null_counts.items()},
            "data_hash": self.data_hash,
            "recorded_at": self.recorded_at,
        }

    def log(self, artifact_path: str = "lineage") -> None:
        """
        Write lineage metadata to the active MLflow run as a JSON artifact.

        Parameters
        ----------
        artifact_path : str
            Sub-directory inside the run's artifact store.
        """
        _log_json_artifact(
            data=self.to_dict(),
            filename="data_lineage.json",
            artifact_path=artifact_path,
        )
        logger.debug("Data lineage logged — hash: %s…", self.data_hash[:12])

        # Also log key stats as MLflow params for easy querying
        mlflow.log_params({
            "lineage.dataset_name": self.dataset_name,
            "lineage.data_hash": self.data_hash[:16],
            "lineage.num_rows": str(self.num_rows),
            "lineage.num_cols": str(self.num_cols),
        })


@dataclass
class ModelLineage:
    """
    Captures provenance information for a trained model.

    Parameters
    ----------
    model_name : str
        Name of the model (e.g. "RandomForestClassifier").
    parent_run_id : str | None
        MLflow run ID of a parent/baseline run this model improves on.
    training_config : dict[str, Any]
        Full hyperparameter set used for training.
    feature_names : list[str]
        Ordered list of feature column names used for training.
    target_name : str
        Name of the target column.
    framework : str
        ML framework (e.g. "scikit-learn", "xgboost").
    framework_version : str | None
        Framework version string.

    Attributes
    ----------
    recorded_at : str
        ISO-8601 UTC timestamp.
    python_version : str
        Python interpreter version.
    hostname : str
        Machine hostname.
    """

    model_name: str
    training_config: dict[str, Any]
    feature_names: list[str]
    target_name: str
    framework: str = "scikit-learn"
    framework_version: str | None = None
    parent_run_id: str | None = None

    # Computed fields
    recorded_at: str = field(init=False)
    python_version: str = field(init=False)
    hostname: str = field(init=False)

    def __post_init__(self) -> None:
        self.recorded_at = datetime.now(timezone.utc).isoformat()
        self.python_version = sys.version.split()[0]
        self.hostname = socket.gethostname()

    def to_dict(self) -> dict[str, Any]:
        """Serialise to a plain dictionary."""
        return {
            "model_name": self.model_name,
            "parent_run_id": self.parent_run_id,
            "training_config": {k: str(v) for k, v in self.training_config.items()},
            "feature_names": self.feature_names,
            "target_name": self.target_name,
            "num_features": len(self.feature_names),
            "framework": self.framework,
            "framework_version": self.framework_version,
            "python_version": self.python_version,
            "hostname": self.hostname,
            "recorded_at": self.recorded_at,
        }

    def log(self, artifact_path: str = "lineage") -> None:
        """
        Write model lineage metadata to the active MLflow run.

        Parameters
        ----------
        artifact_path : str
            Sub-directory inside the run's artifact store.
        """
        _log_json_artifact(
            data=self.to_dict(),
            filename="model_lineage.json",
            artifact_path=artifact_path,
        )
        logger.debug("Model lineage logged — model: %s", self.model_name)

        if self.parent_run_id:
            mlflow.set_tag("lineage.parent_run_id", self.parent_run_id)
        mlflow.log_params({
            "lineage.model_name": self.model_name,
            "lineage.framework": self.framework,
            "lineage.num_features": str(len(self.feature_names)),
        })


# ── Internal helpers ──────────────────────────────────────────────────────

def _log_json_artifact(
    data: dict[str, Any],
    filename: str,
    artifact_path: str,
) -> None:
    """Serialise data to JSON and upload it as an MLflow artifact."""
    with tempfile.TemporaryDirectory() as tmp:
        fp = Path(tmp) / filename
        fp.write_text(json.dumps(data, indent=2, default=str), encoding="utf-8")
        mlflow.log_artifact(str(fp), artifact_path=artifact_path)
