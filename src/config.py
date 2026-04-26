"""
src/config.py — Application configuration.

Uses Pydantic v2 BaseSettings to load all runtime configuration
from environment variables or a .env file.  All settings objects
are read-only after construction.

Example
-------
>>> from src.config import settings
>>> print(settings.mlflow_tracking_uri)
http://localhost:5000
"""

from __future__ import annotations

from functools import lru_cache
from typing import Literal

from pydantic import AnyHttpUrl, Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """
    Central application settings.

    Attributes
    ----------
    mlflow_tracking_uri : str
        URI of the MLflow tracking server.
    mlflow_experiment_name : str
        Default experiment name for runs.
    postgres_host : str
        PostgreSQL host.
    postgres_port : int
        PostgreSQL port.
    postgres_db : str
        PostgreSQL database name.
    postgres_user : str
        PostgreSQL username.
    postgres_password : str
        PostgreSQL password (never logged).
    mlflow_artifact_root : str
        Root path / URI for artifact storage.
    alert_webhook_url : str | None
        Slack / Teams webhook URL for alerts.
    alert_metrics : list[str]
        Metric names monitored for performance drops.
    alert_threshold : float
        Fractional drop that triggers an alert (e.g. 0.05 = 5 %).
    dashboard_port : int
        Port for the Streamlit dashboard.
    dashboard_refresh_interval : int
        Auto-refresh interval in seconds.
    log_level : str
        Logging level (DEBUG / INFO / WARNING / ERROR).
    log_dir : str
        Directory for per-run log files.
    """

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # ── MLflow ────────────────────────────────────────────────
    mlflow_tracking_uri: str = Field(
        default="http://localhost:5000",
        description="MLflow tracking server URI",
    )
    mlflow_experiment_name: str = Field(
        default="ml-model-tracking",
        description="Default experiment name",
    )

    # ── PostgreSQL ────────────────────────────────────────────
    postgres_host: str = Field(default="localhost")
    postgres_port: int = Field(default=5432, ge=1, le=65535)
    postgres_db: str = Field(default="mlflow")
    postgres_user: str = Field(default="mlflow_user")
    postgres_password: str = Field(default="mlflow_secret")

    # ── Artifact storage ──────────────────────────────────────
    mlflow_artifact_root: str = Field(
        default="./mlruns/artifacts",
        description="Local path or S3/GCS URI for artifact storage",
    )

    # ── Alerting ──────────────────────────────────────────────
    alert_webhook_url: str | None = Field(
        default=None,
        description="Slack/Teams webhook URL for performance alerts",
    )
    alert_metrics: list[str] = Field(
        default=["accuracy", "f1_score", "r2_score"],
        description="Metrics to watch for performance drops",
    )
    alert_threshold: float = Field(
        default=0.05,
        ge=0.0,
        le=1.0,
        description="Fractional metric drop threshold that triggers an alert",
    )

    # ── Dashboard ─────────────────────────────────────────────
    dashboard_port: int = Field(default=8501, ge=1024, le=65535)
    dashboard_refresh_interval: int = Field(
        default=30,
        ge=5,
        description="Auto-refresh interval in seconds",
    )

    # ── Logging ───────────────────────────────────────────────
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"
    log_dir: str = Field(default="logs")

    # ── Computed properties ───────────────────────────────────
    @property
    def database_url(self) -> str:
        """Construct SQLAlchemy-compatible PostgreSQL URL."""
        return (
            f"postgresql://{self.postgres_user}:{self.postgres_password}"
            f"@{self.postgres_host}:{self.postgres_port}/{self.postgres_db}"
        )

    @field_validator("alert_threshold")
    @classmethod
    def _validate_threshold(cls, v: float) -> float:
        if not 0.0 <= v <= 1.0:
            raise ValueError("alert_threshold must be between 0.0 and 1.0")
        return v


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """
    Return the cached application settings singleton.

    Using lru_cache ensures the .env file is only parsed once
    per process, which is important for performance in high-
    throughput training loops.

    Returns
    -------
    Settings
        Parsed and validated application settings.
    """
    return Settings()


# Module-level singleton for convenience imports
settings: Settings = get_settings()
