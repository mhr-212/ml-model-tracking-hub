"""
tests/test_validators.py — Unit tests for input validation helpers.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.utils.validators import (
    ValidationError,
    validate_artifact_path,
    validate_dataframe,
    validate_metrics,
    validate_params,
)


class TestValidateDataframe:
    def test_valid_df_passes(self, sample_df: pd.DataFrame) -> None:
        validate_dataframe(sample_df, required_columns=["target"], min_rows=10)

    def test_non_dataframe_raises_type_error(self) -> None:
        with pytest.raises(TypeError):
            validate_dataframe([1, 2, 3])  # type: ignore[arg-type]

    def test_missing_required_column_raises(self, sample_df: pd.DataFrame) -> None:
        with pytest.raises(ValidationError, match="missing required columns"):
            validate_dataframe(sample_df, required_columns=["nonexistent_col"])

    def test_too_few_rows_raises(self) -> None:
        tiny_df = pd.DataFrame({"a": [1], "b": [2]})
        with pytest.raises(ValidationError, match="minimum required"):
            validate_dataframe(tiny_df, min_rows=100)

    def test_null_values_raise_by_default(self, sample_df: pd.DataFrame) -> None:
        df_with_nulls = sample_df.copy()
        df_with_nulls.iloc[0, 0] = None
        with pytest.raises(ValidationError, match="null values"):
            validate_dataframe(df_with_nulls, allow_nulls=False)

    def test_null_values_allowed_when_flag_set(self, sample_df: pd.DataFrame) -> None:
        df_with_nulls = sample_df.copy()
        df_with_nulls.iloc[0, 0] = None
        # Should not raise
        validate_dataframe(df_with_nulls, allow_nulls=True)


class TestValidateMetrics:
    def test_valid_metrics_pass(self) -> None:
        result = validate_metrics({"accuracy": 0.95, "f1": 0.93})
        assert result == {"accuracy": 0.95, "f1": 0.93}

    def test_string_numeric_coerced(self) -> None:
        result = validate_metrics({"accuracy": "0.95"})
        assert result["accuracy"] == pytest.approx(0.95)

    def test_non_numeric_raises(self) -> None:
        with pytest.raises(ValidationError, match="non-numeric"):
            validate_metrics({"accuracy": "excellent"})

    def test_empty_dict_raises(self) -> None:
        with pytest.raises(ValidationError):
            validate_metrics({})

    def test_empty_key_raises(self) -> None:
        with pytest.raises(ValidationError):
            validate_metrics({"": 0.95})


class TestValidateParams:
    def test_valid_params_coerced_to_strings(self) -> None:
        result = validate_params({"n_estimators": 100, "learning_rate": 0.01})
        assert result["n_estimators"] == "100"
        assert result["learning_rate"] == "0.01"

    def test_empty_dict_raises(self) -> None:
        with pytest.raises(ValidationError):
            validate_params({})


class TestValidateArtifactPath:
    def test_existing_path_returns_resolved(self, tmp_path: Path) -> None:
        artifact = tmp_path / "model.pkl"
        artifact.write_bytes(b"fake model")
        result = validate_artifact_path(artifact)
        assert result == artifact.resolve()

    def test_missing_path_raises(self) -> None:
        with pytest.raises(ValidationError, match="does not exist"):
            validate_artifact_path("/nonexistent/path/to/model.pkl")
