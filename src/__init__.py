"""
ml_model_tracking — Core library package.

Provides production-grade utilities for ML experiment tracking,
model lineage recording, model registry management, performance
alerting, and operational dashboards.

Modules
-------
src.config            — Application settings via Pydantic v2
src.tracking.tracker  — MLflowTracker context-manager class
src.tracking.lineage  — Data and model lineage recording
src.tracking.registry — Model Registry promotion helpers
src.monitoring.alerting  — Webhook-based performance alerts
src.monitoring.dashboard — Streamlit metrics dashboard
src.utils.logging     — Rich-based structured logger
src.utils.validators  — Input validation helpers
"""

__version__ = "1.0.0"
__author__ = "Muhammad Haroon Rasheed"
__email__ = "mhr@mlops.local"
