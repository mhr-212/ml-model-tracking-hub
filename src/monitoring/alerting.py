"""
src/monitoring/alerting.py — Webhook-based performance alert manager.

Compares the current run's metric against a baseline run (e.g. the
current production model) and fires an alert webhook if a significant
performance drop is detected.

Supports Slack, Microsoft Teams, and any custom JSON-accepting webhook.

Example
-------
>>> from src.monitoring.alerting import PerformanceAlertManager
>>> alert = PerformanceAlertManager(webhook_url="https://hooks.slack.com/...")
>>> alert.check_and_alert(
...     metric_name="accuracy",
...     current_value=0.91,
...     baseline_value=0.98,  # e.g. production model's accuracy
... )
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from enum import Enum
from typing import Any

import httpx

from src.config import settings
from src.utils.logging import get_logger

logger = get_logger(__name__)


class AlertSeverity(str, Enum):
    """Alert severity levels mapped to Slack attachment colours."""

    INFO = "good"       # green
    WARNING = "warning"  # yellow
    CRITICAL = "danger"  # red


class PerformanceAlertManager:
    """
    Monitors metric values and sends webhook notifications on degradation.

    The manager computes the fractional change between ``current_value``
    and ``baseline_value`` and fires an alert if the drop exceeds
    ``threshold``.

    Parameters
    ----------
    webhook_url : str | None
        Slack / Teams / custom webhook URL.
        Falls back to ``settings.alert_webhook_url`` if not provided.
    threshold : float | None
        Fractional performance drop that triggers an alert.
        Falls back to ``settings.alert_threshold`` if not provided.
    timeout : float
        HTTP request timeout in seconds.

    Notes
    -----
    The manager uses ``httpx`` (sync) by default for simplicity.
    The webhook payload is compatible with both Slack *incoming webhooks*
    and Microsoft Teams *connector cards*.
    """

    def __init__(
        self,
        webhook_url: str | None = None,
        threshold: float | None = None,
        timeout: float = 10.0,
    ) -> None:
        self.webhook_url = webhook_url or settings.alert_webhook_url
        self.threshold = threshold if threshold is not None else settings.alert_threshold
        self.timeout = timeout
        self._alert_history: list[dict[str, Any]] = []

    # ── Public API ────────────────────────────────────────────────────────
    def check_and_alert(
        self,
        metric_name: str,
        current_value: float,
        baseline_value: float,
        run_id: str | None = None,
        experiment_name: str | None = None,
        model_name: str | None = None,
    ) -> bool:
        """
        Check a metric value against its baseline and alert if degraded.

        Parameters
        ----------
        metric_name : str
            Name of the metric being monitored (e.g. "accuracy").
        current_value : float
            Value from the current/candidate run.
        baseline_value : float
            Value from the baseline/production run.
        run_id : str | None
            Current MLflow run ID for context.
        experiment_name : str | None
            Experiment name for context.
        model_name : str | None
            Model name for context.

        Returns
        -------
        bool
            True if an alert was fired, False otherwise.

        Raises
        ------
        ZeroDivisionError
            If ``baseline_value`` is exactly 0.
        """
        if baseline_value == 0.0:
            raise ValueError("baseline_value must be non-zero for relative comparison")

        drop = (baseline_value - current_value) / abs(baseline_value)
        fired = drop >= self.threshold

        event: dict[str, Any] = {
            "metric_name": metric_name,
            "current_value": current_value,
            "baseline_value": baseline_value,
            "drop_fraction": round(drop, 6),
            "threshold": self.threshold,
            "alert_fired": fired,
            "run_id": run_id,
            "experiment_name": experiment_name,
            "model_name": model_name,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }
        self._alert_history.append(event)

        if fired:
            severity = (
                AlertSeverity.CRITICAL if drop >= self.threshold * 2 else AlertSeverity.WARNING
            )
            logger.warning(
                "[bold red]🚨 Performance alert[/bold red] — %s dropped %.2f%% "
                "(%.4f → %.4f, threshold: %.2f%%)",
                metric_name,
                drop * 100,
                baseline_value,
                current_value,
                self.threshold * 100,
            )
            self._send_webhook(event, severity)
        else:
            logger.info(
                "✅ %s OK — %.4f (baseline: %.4f, drop: %.2f%%)",
                metric_name,
                current_value,
                baseline_value,
                drop * 100,
            )

        return fired

    def check_multiple(
        self,
        metrics: dict[str, tuple[float, float]],
        **context: Any,
    ) -> dict[str, bool]:
        """
        Check multiple metrics at once.

        Parameters
        ----------
        metrics : dict[str, tuple[float, float]]
            Mapping of ``metric_name → (current_value, baseline_value)``.
        **context : Any
            Extra keyword arguments forwarded to ``check_and_alert``.

        Returns
        -------
        dict[str, bool]
            Mapping of metric name to whether an alert was fired.
        """
        return {
            name: self.check_and_alert(name, current, baseline, **context)
            for name, (current, baseline) in metrics.items()
        }

    @property
    def alert_history(self) -> list[dict[str, Any]]:
        """Return a copy of the fired alert history."""
        return list(self._alert_history)

    # ── Internal ──────────────────────────────────────────────────────────
    def _send_webhook(
        self,
        event: dict[str, Any],
        severity: AlertSeverity,
    ) -> None:
        """
        POST a formatted alert payload to the configured webhook URL.

        The payload is structured as a Slack-compatible message so it
        works with both Slack incoming webhooks and any JSON-accepting
        endpoint.
        """
        if not self.webhook_url:
            logger.warning("No webhook URL configured — alert not sent")
            return

        payload = self._build_payload(event, severity)

        try:
            response = httpx.post(
                self.webhook_url,
                json=payload,
                timeout=self.timeout,
            )
            response.raise_for_status()
            logger.info("Alert webhook delivered — HTTP %s", response.status_code)
        except httpx.HTTPStatusError as exc:
            logger.error("Webhook HTTP error: %s — %s", exc.response.status_code, exc.response.text)
        except httpx.RequestError as exc:
            logger.error("Webhook request failed: %s", exc)

    @staticmethod
    def _build_payload(event: dict[str, Any], severity: AlertSeverity) -> dict[str, Any]:
        """Build a Slack-compatible webhook payload."""
        drop_pct = event["drop_fraction"] * 100
        metric = event["metric_name"]
        return {
            "username": "MLOps Alert Bot",
            "icon_emoji": ":warning:",
            "attachments": [
                {
                    "color": severity.value,
                    "title": f"🚨 Performance Degradation Detected — {metric}",
                    "text": (
                        f"*Metric:* `{metric}`\n"
                        f"*Current:* `{event['current_value']:.4f}`\n"
                        f"*Baseline:* `{event['baseline_value']:.4f}`\n"
                        f"*Drop:* `{drop_pct:.2f}%` (threshold: {event['threshold']*100:.2f}%)\n"
                        f"*Run ID:* `{event.get('run_id', 'N/A')}`\n"
                        f"*Experiment:* `{event.get('experiment_name', 'N/A')}`\n"
                        f"*Model:* `{event.get('model_name', 'N/A')}`\n"
                        f"*Time:* `{event['timestamp']}`"
                    ),
                    "footer": "ML Model Performance Tracking",
                    "ts": int(datetime.now(timezone.utc).timestamp()),
                }
            ],
        }
