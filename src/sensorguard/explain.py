"""Per-sensor attribution, SHAP explanations, and actionable maintenance guidance."""

from __future__ import annotations

import numpy as np
import pandas as pd
import shap

from sensorguard import SENSOR_COLUMNS
from sensorguard.features import BaselineStats

FAULT_RECOMMENDATIONS: dict[str, dict[str, str]] = {
    "healthy": {
        "title": "Healthy Telemetry",
        "severity": "normal",
        "action": "All monitored sensors are operating within expected baseline ranges. Continue routine logging.",
    },
    "spike": {
        "title": "Transient Spike / Glitch",
        "severity": "warning",
        "action": "Check for electromagnetic interference, loose connectors, or power-supply transients before triggering shutdown.",
    },
    "drift": {
        "title": "Progressive Sensor Drift",
        "severity": "warning",
        "action": "Schedule sensor recalibration and verify thermal aging or fouling against a reference probe.",
    },
    "stuck_at": {
        "title": "Frozen / Stuck-At Reading",
        "severity": "critical",
        "action": "Inspect ADC/fieldbus polling, check for a frozen sensor bus or clogged sensing line, and replace probe if unresponsive.",
    },
    "bias": {
        "title": "Constant Bias / Offset Shift",
        "severity": "warning",
        "action": "Verify zero-point offset, check recent maintenance/re-mounting changes, and re-zero calibration parameters.",
    },
    "noise": {
        "title": "High-Variance Noise Burst",
        "severity": "warning",
        "action": "Inspect shielding, grounding, loose mounting brackets, or intermittent cable faults.",
    },
    "dropout": {
        "title": "Signal Dropout / Open Circuit",
        "severity": "critical",
        "action": "Check power supply, cable continuity, and terminal block connection immediately; isolate channel from control loops.",
    },
    "process_anomaly": {
        "title": "Multivariate Process Anomaly",
        "severity": "warning",
        "action": "No isolated sensor-hardware fault signature matched; inspect upstream valves, pump load, and coupled physical channels.",
    },
}


def attribute_sensors(
    features_df: pd.DataFrame,
    row_idx: int = -1,
    sensor_cols: list[str] | None = None,
) -> list[dict[str, float | str]]:
    """Rank sensors by composite fault contribution score summing to 100%."""
    cols = sensor_cols or SENSOR_COLUMNS
    row = features_df.iloc[row_idx]

    raw_scores: dict[str, float] = {}
    for col in cols:
        tag = col.replace(" ", "_")
        abs_z = float(row.get(f"{tag}__abs_z", 0.0))
        med_std = float(row.get(f"{tag}__med_std", 0.0))
        diff_z = float(row.get(f"{tag}__raw_diff_z", 0.0))
        flat = float(row.get(f"{tag}__flatline", 0.0))
        slope = abs(float(row.get(f"{tag}__slope", 0.0)))

        # Combine amplitude deviation, volatility jump, sudden diff, slope drift, and flatline run
        comp = abs_z + 0.55 * med_std + 0.40 * min(diff_z, 12.0) + 0.35 * slope + 0.30 * min(flat, 15.0)
        raw_scores[col] = max(comp, 0.01)

    total = sum(raw_scores.values())
    ranked = sorted(raw_scores.items(), key=lambda kv: kv[1], reverse=True)
    return [
        {
            "sensor": name,
            "score": round(val, 3),
            "contribution_pct": round(100.0 * val / total, 1),
        }
        for name, val in ranked
    ]


def explain_lgbm_row(
    lgbm_model: object,
    X_row: pd.DataFrame,
    top_k: int = 6,
) -> list[dict[str, float | str]]:
    """Return top SHAP feature contributions pushing the anomaly probability up or down."""
    explainer = shap.TreeExplainer(lgbm_model)
    shap_vals = explainer.shap_values(X_row)
    # Handle binary output shapes across LightGBM/SHAP versions
    if isinstance(shap_vals, list):
        arr = np.asarray(shap_vals[-1])[0]
    else:
        arr = np.asarray(shap_vals)
        if arr.ndim == 3:
            arr = arr[0, :, -1]
        else:
            arr = arr[0]

    cols = list(X_row.columns)
    row_vals = X_row.iloc[0].to_numpy(dtype=float)
    order = np.argsort(np.abs(arr))[::-1][:top_k]

    return [
        {
            "feature": cols[i],
            "value": round(float(row_vals[i]), 3),
            "shap_impact": round(float(arr[i]), 4),
            "direction": "increases_risk" if arr[i] >= 0 else "decreases_risk",
        }
        for i in order
    ]


def build_alert_summary(
    anomaly_prob: float,
    threshold: float,
    top_sensor: str,
    fault_type: str,
    baseline: BaselineStats,
    latest_values: dict[str, float],
) -> dict[str, object]:
    """Build a concise, human-readable alert payload for dashboard and API responses."""
    is_anomaly = anomaly_prob >= threshold
    effective_fault = fault_type
    if is_anomaly and fault_type == "healthy":
        effective_fault = "process_anomaly"
    rec = FAULT_RECOMMENDATIONS.get(
        effective_fault if is_anomaly else "healthy",
        FAULT_RECOMMENDATIONS["healthy"],
    )

    val = latest_values.get(top_sensor, 0.0)
    med = baseline.medians.get(top_sensor, 0.0)
    scale = baseline.scales.get(top_sensor, 1.0)
    z = (val - med) / max(scale, 1e-6)

    if not is_anomaly:
        message = f"System operating normally (risk {anomaly_prob:.1%}, threshold {threshold:.1%})."
    else:
        message = (
            f"Detected likely {rec['title']} driven by {top_sensor} "
            f"(reading {val:.3f} vs baseline {med:.3f}, z={z:+.1f})."
        )

    return {
        "is_anomaly": bool(is_anomaly),
        "anomaly_score": round(float(anomaly_prob), 4),
        "threshold": round(float(threshold), 4),
        "severity": rec["severity"],
        "fault_type": effective_fault if is_anomaly else "healthy",
        "fault_title": rec["title"],
        "primary_sensor": top_sensor if is_anomaly else "none",
        "message": message,
        "recommended_action": rec["action"],
    }
