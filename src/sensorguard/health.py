
from __future__ import annotations

import numpy as np


def calculate_health_score(
    anomaly_scores: np.ndarray,
    fault_predictions: np.ndarray | None = None,
    weights: dict[str, float] | None = None,
    anomaly_threshold: float = 0.5,
) -> dict[str, object]:
    """
    Estimate machine health from anomaly scores and fault predictions.

    Higher risk means lower machine health.
    """

    anomaly_scores = np.asarray(anomaly_scores, dtype=float)

    if anomaly_scores.size == 0:
        raise ValueError("Anomaly scores cannot be empty.")

    if not np.isfinite(anomaly_scores).all():
        raise ValueError("Anomaly scores must contain finite values.")

    if not np.isfinite(anomaly_threshold) or anomaly_threshold <= 0:
        raise ValueError("Anomaly threshold must be positive and finite.")

    anomaly_risks = np.clip(
        anomaly_scores / (2.0 * anomaly_threshold),
        0.0,
        1.0,
    )

    anomaly_risk = float(np.mean(anomaly_risks))

    weights = weights or {
        "anomaly": 0.70,
        "fault": 0.30,
    }

    anomaly_weight = float(weights["anomaly"])
    fault_weight = float(weights["fault"])

    if (
        not np.isfinite(anomaly_weight)
        or not np.isfinite(fault_weight)
        or anomaly_weight < 0
        or fault_weight < 0
        or anomaly_weight + fault_weight <= 0
    ):
        raise ValueError("Weights must be non-negative and not both zero.")

    if fault_predictions is None:
        fault_risk = 0.0
        anomaly_weight = 1.0
        fault_weight = 0.0
    else:
        fault_predictions = np.asarray(fault_predictions)

        if fault_predictions.size == 0:
            raise ValueError("Fault predictions cannot be empty.")

        if fault_predictions.size != anomaly_scores.size:
            raise ValueError(
                "Fault predictions and anomaly scores must have equal lengths."
            )

        fault_risk = float(np.mean(fault_predictions != "healthy"))

    total_weight = anomaly_weight + fault_weight
    anomaly_weight /= total_weight
    fault_weight /= total_weight

    total_risk = (
        anomaly_weight * anomaly_risk
        + fault_weight * fault_risk
    )

    health_score = round((1.0 - total_risk) * 100, 2)

    if health_score >= 85:
        status = "Healthy"
    elif health_score >= 70:
        status = "Warning"
    elif health_score >= 40:
        status = "Critical"
    else:
        status = "Severe"

    return {
        "health_score": health_score,
        "status": status,
        "anomaly_risk": round(anomaly_risk, 4),
        "fault_risk": round(fault_risk, 4),
    }
