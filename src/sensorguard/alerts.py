
"""Smart alert generation, history management, and filtering."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any


SEVERITY_ORDER = {
    "info": 0,
    "warning": 1,
    "critical": 2,
}


def build_alert_record(
    alert_summary: dict[str, Any],
    health_result: dict[str, Any],
    run_id: str,
    sample_index: int,
) -> dict[str, Any]:
    """Create a structured alert record from existing model outputs."""

    if sample_index < 0:
        raise ValueError("Sample index cannot be negative.")

    severity = str(alert_summary.get("severity", "normal")).lower()

    severity_map = {
        "normal": "info",
        "info": "info",
        "warning": "warning",
        "critical": "critical",
    }

    severity = severity_map.get(severity, "info")

    health_status = str(health_result.get("status", "Unknown")).lower()

    if health_status == "severe":
        severity = "critical"
    elif health_status == "critical" and severity == "info":
        severity = "warning"

    fault_type = str(alert_summary.get("fault_type", "healthy"))
    sensor = str(alert_summary.get("primary_sensor", "none"))

    event_key = (
        f"{run_id}:{sample_index}:{fault_type}:{sensor}"
    )

    return {
        "event_key": event_key,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "run_id": str(run_id),
        "sample_index": int(sample_index),
        "severity": severity,
        "fault_type": fault_type,
        "sensor": sensor,
        "anomaly_score": float(
            alert_summary.get("anomaly_score", 0.0)
        ),
        "threshold": float(
            alert_summary.get("threshold", 0.0)
        ),
        "health_score": float(
            health_result.get("health_score", 0.0)
        ),
        "health_status": str(
            health_result.get("status", "Unknown")
        ),
        "message": str(alert_summary.get("message", "")),
        "recommended_action": str(
            alert_summary.get("recommended_action", "")
        ),
    }


def add_alert_to_history(
    history: list[dict[str, Any]],
    alert: dict[str, Any],
    max_entries: int = 500,
) -> list[dict[str, Any]]:
    """Add an alert once and retain only the newest records."""

    if max_entries < 1:
        raise ValueError("max_entries must be at least 1.")

    existing_keys = {
        item.get("event_key")
        for item in history
    }

    updated_history = list(history)

    if alert.get("event_key") not in existing_keys:
        updated_history.append(dict(alert))

    return updated_history[-max_entries:]


def filter_alert_history(
    history: list[dict[str, Any]],
    severity: str = "all",
    fault_type: str = "all",
) -> list[dict[str, Any]]:
    """Filter alert records by severity and fault type."""

    severity = severity.lower()
    fault_type = fault_type.lower()

    if severity != "all" and severity not in SEVERITY_ORDER:
        raise ValueError("Unknown severity filter.")

    filtered = []

    for alert in history:
        alert_severity = str(
            alert.get("severity", "info")
        ).lower()

        alert_fault = str(
            alert.get("fault_type", "healthy")
        ).lower()

        if severity != "all" and alert_severity != severity:
            continue

        if fault_type != "all" and alert_fault != fault_type:
            continue

        filtered.append(alert)

    return filtered
