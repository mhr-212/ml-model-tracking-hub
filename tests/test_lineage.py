"""
tests/test_lineage.py — Unit tests for DataLineage and ModelLineage.
"""

from __future__ import annotations

import sys
from pathlib import Path

import mlflow
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.tracking.lineage import DataLineage, ModelLineage


class TestDataLineage:
    """Tests for DataLineage dataclass."""

    def test_computes_row_col_counts(self, sample_df: pd.DataFrame) -> None:
        lin = DataLineage(df=sample_df, dataset_name="test-dataset")
        assert lin.num_rows == len(sample_df)
        assert lin.num_cols == len(sample_df.columns)

    def test_computes_sha256_hash(self, sample_df: pd.DataFrame) -> None:
        lin = DataLineage(df=sample_df, dataset_name="test-dataset")
        assert len(lin.data_hash) == 64  # SHA-256 hex digest is 64 chars

    def test_same_data_produces_same_hash(self, sample_df: pd.DataFrame) -> None:
        lin1 = DataLineage(df=sample_df, dataset_name="d1")
        lin2 = DataLineage(df=sample_df.copy(), dataset_name="d2")
        assert lin1.data_hash == lin2.data_hash

    def test_different_data_produces_different_hash(self, sample_df: pd.DataFrame) -> None:
        df_modified = sample_df.copy()
        df_modified.iloc[0, 0] = df_modified.iloc[0, 0] + 999.0
        lin1 = DataLineage(df=sample_df, dataset_name="d1")
        lin2 = DataLineage(df=df_modified, dataset_name="d2")
        assert lin1.data_hash != lin2.data_hash

    def test_to_dict_has_required_keys(self, sample_df: pd.DataFrame) -> None:
        lin = DataLineage(df=sample_df, dataset_name="test-dataset", source_path="data/test.csv")
        d = lin.to_dict()
        required_keys = {"dataset_name", "num_rows", "num_cols", "data_hash", "recorded_at", "column_names"}
        assert required_keys.issubset(d.keys())

    def test_log_writes_artifact(self, sample_df: pd.DataFrame, tmp_tracking_uri: str) -> None:
        """Calling log() inside a run should succeed without raising."""
        mlflow.set_tracking_uri(tmp_tracking_uri)
        mlflow.set_experiment("lineage-test")
        with mlflow.start_run():
            lin = DataLineage(df=sample_df, dataset_name="test")
            lin.log()  # should not raise


class TestModelLineage:
    """Tests for ModelLineage dataclass."""

    def test_to_dict_has_required_keys(self) -> None:
        lin = ModelLineage(
            model_name="RandomForest",
            training_config={"n_estimators": 100},
            feature_names=["f1", "f2"],
            target_name="target",
        )
        d = lin.to_dict()
        required = {"model_name", "training_config", "feature_names", "num_features", "recorded_at"}
        assert required.issubset(d.keys())

    def test_num_features_matches_feature_names(self) -> None:
        features = ["a", "b", "c", "d"]
        lin = ModelLineage(
            model_name="LR",
            training_config={},
            feature_names=features,
            target_name="y",
        )
        assert lin.to_dict()["num_features"] == 4

    def test_log_writes_artifact(self, tmp_tracking_uri: str) -> None:
        """Calling log() inside a run should succeed without raising."""
        mlflow.set_tracking_uri(tmp_tracking_uri)
        mlflow.set_experiment("lineage-test")
        with mlflow.start_run():
            lin = ModelLineage(
                model_name="TestModel",
                training_config={"lr": 0.01},
                feature_names=["x1", "x2"],
                target_name="y",
            )
            lin.log()
