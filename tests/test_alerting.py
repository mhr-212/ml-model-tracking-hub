"""
tests/test_alerting.py — Unit tests for PerformanceAlertManager.

Uses pytest-mock / unittest.mock to avoid real HTTP requests.
"""

from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.monitoring.alerting import AlertSeverity, PerformanceAlertManager


class TestPerformanceAlertManagerThreshold:
    """Tests for threshold detection logic."""

    def test_no_alert_when_metric_within_threshold(self) -> None:
        mgr = PerformanceAlertManager(threshold=0.05)
        fired = mgr.check_and_alert("accuracy", current_value=0.96, baseline_value=0.97)
        assert not fired  # 0.97 → 0.96 is ~1% drop, below 5%

    def test_alert_fired_when_metric_drops(self) -> None:
        mgr = PerformanceAlertManager(webhook_url=None, threshold=0.05)
        fired = mgr.check_and_alert("accuracy", current_value=0.85, baseline_value=0.97)
        assert fired  # ~12.4% drop, above 5%

    def test_no_alert_when_metric_improved(self) -> None:
        mgr = PerformanceAlertManager(threshold=0.05)
        fired = mgr.check_and_alert("accuracy", current_value=0.99, baseline_value=0.95)
        assert not fired  # improvement, not a drop

    def test_raises_on_zero_baseline(self) -> None:
        mgr = PerformanceAlertManager(threshold=0.05)
        with pytest.raises(ValueError, match="non-zero"):
            mgr.check_and_alert("accuracy", current_value=0.9, baseline_value=0.0)


class TestPerformanceAlertManagerWebhook:
    """Tests for webhook dispatch."""

    @patch("src.monitoring.alerting.httpx.post")
    def test_webhook_called_on_alert(self, mock_post: MagicMock) -> None:
        """When a drop is detected, httpx.post should be called once."""
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_post.return_value = mock_response

        mgr = PerformanceAlertManager(
            webhook_url="https://hooks.slack.com/fake",
            threshold=0.05,
        )
        mgr.check_and_alert("accuracy", current_value=0.80, baseline_value=0.97)

        mock_post.assert_called_once()
        call_kwargs = mock_post.call_args.kwargs
        assert call_kwargs["json"]["attachments"][0]["color"] == AlertSeverity.CRITICAL.value

    @patch("src.monitoring.alerting.httpx.post")
    def test_webhook_not_called_when_no_drop(self, mock_post: MagicMock) -> None:
        """When metric is within threshold, no HTTP call should be made."""
        mgr = PerformanceAlertManager(
            webhook_url="https://hooks.slack.com/fake",
            threshold=0.05,
        )
        mgr.check_and_alert("accuracy", current_value=0.97, baseline_value=0.97)
        mock_post.assert_not_called()

    def test_webhook_skipped_when_url_is_none(self) -> None:
        """When webhook_url is None, no exception should be raised on alert."""
        mgr = PerformanceAlertManager(webhook_url=None, threshold=0.05)
        # Should not raise even though there's a significant drop and no URL
        mgr.check_and_alert("accuracy", current_value=0.70, baseline_value=0.97)


class TestPerformanceAlertManagerHistory:
    """Tests for alert history recording."""

    def test_all_checks_recorded_in_history(self) -> None:
        mgr = PerformanceAlertManager(threshold=0.05)
        mgr.check_and_alert("accuracy", current_value=0.97, baseline_value=0.97)
        mgr.check_and_alert("f1_score", current_value=0.70, baseline_value=0.97)
        assert len(mgr.alert_history) == 2

    def test_history_contains_correct_metric_names(self) -> None:
        mgr = PerformanceAlertManager(threshold=0.05)
        mgr.check_and_alert("accuracy", current_value=0.97, baseline_value=0.97)
        assert mgr.alert_history[0]["metric_name"] == "accuracy"

    def test_check_multiple_returns_mapping(self) -> None:
        mgr = PerformanceAlertManager(threshold=0.05)
        result = mgr.check_multiple({
            "accuracy": (0.97, 0.97),   # no drop
            "f1_score": (0.70, 0.97),   # big drop
        })
        assert result["accuracy"] is False
        assert result["f1_score"] is True
