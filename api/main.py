"""FastAPI service for real-time SensorGuard AI fault detection, diagnosis, and SHAP explanation."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from sensorguard import FAULT_CLASSES, SENSOR_COLUMNS  # noqa: E402
from sensorguard.data import CALIBRATION_ROWS, DEFAULT_DATA_DIR, load_skab_runs  # noqa: E402
from sensorguard.explain import attribute_sensors, build_alert_summary, explain_lgbm_row  # noqa: E402
from sensorguard.fault_injector import inject_fault  # noqa: E402
from sensorguard.features import (  # noqa: E402
    build_channel_signature_features,
    build_features,
    compute_baseline_stats,
)
from sensorguard.models import DetectorBundle  # noqa: E402

BUNDLE_PATH = ROOT / "artifacts" / "bundle.joblib"
METRICS_PATH = ROOT / "reports" / "metrics.json"

app = FastAPI(
    title="SensorGuard AI API",
    version="0.1.0",
    description="Multivariate sensor fault detection, channel attribution, 7-class fault diagnosis, and SHAP explanations.",
)

_bundle_cache: DetectorBundle | None = None


def get_bundle() -> DetectorBundle:
    global _bundle_cache
    if _bundle_cache is None:
        if not BUNDLE_PATH.exists():
            raise HTTPException(
                status_code=503,
                detail=f"Model bundle not found at {BUNDLE_PATH}. Run `python scripts/train.py` first.",
            )
        _bundle_cache = DetectorBundle.load(BUNDLE_PATH)
    return _bundle_cache


class FaultInjectionSpec(BaseModel):
    channel: str = Field(..., description="Target sensor channel name.")
    fault_type: Literal["healthy", "spike", "drift", "stuck_at", "bias", "noise", "dropout"]
    start_idx: int = Field(default=300, ge=0)
    duration: int = Field(default=80, ge=1)
    severity: float = Field(default=1.2, gt=0.1, le=5.0)
    seed: int = 42


class AnalyzeRequest(BaseModel):
    records: list[dict[str, float]] = Field(
        ...,
        min_length=20,
        description="Chronological list of sensor readings containing the 8 SKAB sensor keys.",
    )
    model_name: Literal["lgbm", "isoforest", "zscore"] = "lgbm"
    calibration_rows: int = Field(default=CALIBRATION_ROWS, ge=10, le=500)
    include_shap: bool = True
    inject: FaultInjectionSpec | None = None


def _score_dataframe(
    df: pd.DataFrame,
    model_name: str,
    calibration_rows: int,
    include_shap: bool,
    inject: FaultInjectionSpec | None = None,
) -> dict[str, object]:
    bundle = get_bundle()
    missing_cols = [c for c in SENSOR_COLUMNS if c not in df.columns]
    if missing_cols:
        raise HTTPException(status_code=422, detail=f"Missing required sensor columns: {missing_cols}")

    calib_n = min(calibration_rows, max(len(df) // 3, 15))
    work_df = df[SENSOR_COLUMNS].astype(float).reset_index(drop=True)
    fault_mask = np.zeros(len(work_df), dtype=int)

    if inject is not None and inject.fault_type != "healthy":
        if inject.channel not in SENSOR_COLUMNS:
            raise HTTPException(status_code=422, detail=f"Unknown sensor channel: {inject.channel}")
        work_df, fault_mask = inject_fault(
            work_df,
            channel=inject.channel,
            fault_type=inject.fault_type,
            start_idx=inject.start_idx,
            duration=inject.duration,
            severity=inject.severity,
            seed=inject.seed,
            baseline_rows=calib_n,
        )

    baseline = compute_baseline_stats(work_df, calibration_rows=calib_n)
    X = build_features(work_df, baseline=baseline, calibration_rows=calib_n)

    if model_name == "lgbm":
        scores = bundle.lgbm.score(X)
    elif model_name == "isoforest":
        scores = bundle.isoforest.score(X)
    else:
        scores = bundle.zscore.score(X)

    threshold = float(bundle.thresholds[model_name])

    # Pick the peak-risk timestamp after the calibration prefix for attribution/diagnosis
    eval_scores = scores[calib_n:] if len(scores) > calib_n else scores
    peak_offset = int(np.argmax(eval_scores))
    focus_idx = (calib_n + peak_offset) if len(scores) > calib_n else peak_offset

    # If the final sample is currently above threshold, inspect the latest sample; otherwise peak
    if scores[-1] >= threshold:
        focus_idx = len(scores) - 1

    attribution = attribute_sensors(X, row_idx=focus_idx)
    top_sensor = str(attribution[0]["sensor"])

    sig_df = build_channel_signature_features(work_df, top_sensor, baseline)
    fault_label, fault_probs = bundle.fault_clf.predict_label(sig_df.iloc[[focus_idx]])

    latest_values = {c: round(float(work_df.iloc[focus_idx][c]), 4) for c in SENSOR_COLUMNS}
    alert = build_alert_summary(
        anomaly_prob=float(scores[focus_idx]),
        threshold=threshold,
        top_sensor=top_sensor,
        fault_type=fault_label,
        baseline=baseline,
        latest_values=latest_values,
    )

    shap_drivers = []
    if include_shap and model_name == "lgbm" and bundle.lgbm.model is not None:
        shap_drivers = explain_lgbm_row(bundle.lgbm.model, X.iloc[[focus_idx]], top_k=6)

    anomalous_indices = np.where(scores[calib_n:] >= threshold)[0] + calib_n if len(scores) > calib_n else np.where(scores >= threshold)[0]

    return {
        "model": model_name,
        "samples_analyzed": len(work_df),
        "calibration_rows": calib_n,
        "focus_index": focus_idx,
        "anomalous_count": int(len(anomalous_indices)),
        "injected_fault_points": int(fault_mask.sum()),
        "alert": alert,
        "sensor_attribution": attribution,
        "fault_diagnosis": {
            "predicted_type": fault_label,
            "probabilities": fault_probs,
            "classes": FAULT_CLASSES,
        },
        "shap_top_features": shap_drivers,
        "scores_tail": [round(float(v), 4) for v in scores[-min(50, len(scores)) :]],
    }


@app.get("/health")
def health() -> dict[str, object]:
    bundle_loaded = BUNDLE_PATH.exists()
    meta = get_bundle().metadata if bundle_loaded else {}
    thresholds = get_bundle().thresholds if bundle_loaded else {}
    return {
        "status": "ok",
        "bundle_ready": bundle_loaded,
        "thresholds": thresholds,
        "sensors": SENSOR_COLUMNS,
        "metadata": meta,
    }


@app.get("/metrics")
def metrics() -> dict[str, object]:
    if not METRICS_PATH.exists():
        raise HTTPException(status_code=404, detail="metrics.json not found. Run scripts/train.py first.")
    return json.loads(METRICS_PATH.read_text(encoding="utf-8"))


@app.get("/runs")
def list_runs() -> dict[str, object]:
    if not DEFAULT_DATA_DIR.exists():
        raise HTTPException(status_code=404, detail="SKAB dataset not downloaded.")
    bundle = get_bundle()
    test_set = set(bundle.metadata.get("test_runs", []))
    runs = load_skab_runs(DEFAULT_DATA_DIR, include_anomaly_free=True)
    return {
        "runs": [
            {
                "run_id": r.run_id,
                "category": r.category,
                "rows": len(r.df),
                "has_labels": r.has_labels,
                "is_held_out_test": r.run_id in test_set,
            }
            for r in runs
        ]
    }


@app.post("/analyze")
def analyze(req: AnalyzeRequest) -> dict[str, object]:
    df = pd.DataFrame(req.records)
    return _score_dataframe(
        df=df,
        model_name=req.model_name,
        calibration_rows=req.calibration_rows,
        include_shap=req.include_shap,
        inject=req.inject,
    )


@app.post("/analyze/run/{category}/{run_name}")
def analyze_run(
    category: str,
    run_name: str,
    model_name: Literal["lgbm", "isoforest", "zscore"] = "lgbm",
    inject: FaultInjectionSpec | None = None,
) -> dict[str, object]:
    if not DEFAULT_DATA_DIR.exists():
        raise HTTPException(status_code=404, detail="SKAB dataset not downloaded.")
    target_id = f"{category}/{run_name}"
    runs = load_skab_runs(DEFAULT_DATA_DIR, include_anomaly_free=True)
    match = next((r for r in runs if r.run_id == target_id), None)
    if match is None:
        raise HTTPException(status_code=404, detail=f"Run '{target_id}' not found.")
    result = _score_dataframe(
        df=match.df,
        model_name=model_name,
        calibration_rows=CALIBRATION_ROWS,
        include_shap=True,
        inject=inject,
    )
    result["run_id"] = target_id
    return result
