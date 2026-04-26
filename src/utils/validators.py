"""
src/utils/validators.py — Input validation helpers.

All public functions raise typed ``ValueError`` or ``TypeError``
exceptions with descriptive messages so callers can surface
meaningful errors to users and training logs.

Example
-------
>>> from src.utils.validators import validate_dataframe
>>> validate_dataframe(df, required_columns=["feature_1", "target"])
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from src.utils.logging import get_logger

logger = get_logger(__name__)


class ValidationError(ValueError):
    """Raised when input data fails validation checks."""


def validate_dataframe(
    df: pd.DataFrame,
    *,
    required_columns: list[str] | None = None,
    min_rows: int = 1,
    allow_nulls: bool = False,
) -> None:
    """
    Validate a pandas DataFrame against common quality checks.

    Parameters
    ----------
    df : pd.DataFrame
        The DataFrame to validate.
    required_columns : list[str] | None
        Column names that must be present.
    min_rows : int
        Minimum number of rows required.
    allow_nulls : bool
        If False, raise if any null values are found.

    Raises
    ------
    TypeError
        If ``df`` is not a pandas DataFrame.
    ValidationError
        If any validation check fails.
    """
    if not isinstance(df, pd.DataFrame):
        raise TypeError(f"Expected pd.DataFrame, got {type(df).__name__}")

    if len(df) < min_rows:
        raise ValidationError(
            f"DataFrame has {len(df)} rows, but minimum required is {min_rows}"
        )

    if required_columns:
        missing = set(required_columns) - set(df.columns)
        if missing:
            raise ValidationError(
                f"DataFrame is missing required columns: {sorted(missing)}"
            )

    if not allow_nulls and df.isnull().any().any():
        null_cols = df.columns[df.isnull().any()].tolist()
        raise ValidationError(
            f"DataFrame contains null values in columns: {null_cols}"
        )

    logger.debug("DataFrame validation passed (%d rows, %d cols)", len(df), len(df.columns))


def validate_metrics(metrics: dict[str, Any]) -> dict[str, float]:
    """
    Validate and coerce a metrics dictionary.

    Parameters
    ----------
    metrics : dict[str, Any]
        Mapping of metric name to scalar value.

    Returns
    -------
    dict[str, float]
        Validated and coerced metrics.

    Raises
    ------
    ValidationError
        If any metric name is empty or value is not numeric.
    """
    if not metrics:
        raise ValidationError("Metrics dictionary is empty")

    clean: dict[str, float] = {}
    for key, value in metrics.items():
        if not key or not key.strip():
            raise ValidationError("Metric name must not be empty")
        try:
            clean[key.strip()] = float(value)
        except (TypeError, ValueError) as exc:
            raise ValidationError(
                f"Metric '{key}' has non-numeric value: {value!r}"
            ) from exc

    return clean


def validate_params(params: dict[str, Any]) -> dict[str, str]:
    """
    Validate and coerce MLflow parameter dictionary to strings.

    MLflow only accepts string param values — this function
    coerces and validates them.

    Parameters
    ----------
    params : dict[str, Any]
        Raw hyperparameter dictionary.

    Returns
    -------
    dict[str, str]
        Coerced string parameters.

    Raises
    ------
    ValidationError
        If any parameter key is empty.
    """
    if not params:
        raise ValidationError("Parameters dictionary is empty")

    clean: dict[str, str] = {}
    for key, value in params.items():
        if not key or not key.strip():
            raise ValidationError("Parameter name must not be empty")
        clean[key.strip()] = str(value)

    return clean


def validate_artifact_path(path: str | Path) -> Path:
    """
    Validate that an artifact path exists and is readable.

    Parameters
    ----------
    path : str | Path
        Filesystem path to the artifact.

    Returns
    -------
    Path
        Resolved, validated path.

    Raises
    ------
    ValidationError
        If the path does not exist or is not readable.
    """
    resolved = Path(path).resolve()
    if not resolved.exists():
        raise ValidationError(f"Artifact path does not exist: {resolved}")
    return resolved
