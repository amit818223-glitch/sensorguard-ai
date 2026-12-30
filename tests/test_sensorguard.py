"""Automated unit tests for SensorGuard AI ML invariants and FastAPI endpoints."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from sensorguard import FAULT_CLASSES, SENSOR_COLUMNS
from sensorguard.data import (
    RunRecord,
    assign_duplicate_groups,
    split_runs_grouped,
    verify_no_split_leakage,
)
from sensorguard.evaluate import evaluate_predictions
from sensorguard.fault_injector import inject_fault
from sensorguard.features import (
    assert_no_forbidden_features,
    build_features,
    compute_baseline_stats,
)


def _make_synthetic_run_df(n: int = 400, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    data = {col: rng.normal(loc=10.0 * (i + 1), scale=1.0, size=n) for i, col in enumerate(SENSOR_COLUMNS)}
    data["datetime"] = pd.date_range("2020-01-01", periods=n, freq="s")
    data["anomaly"] = np.zeros(n, dtype=int)
    data["anomaly"][280:] = 1
    return pd.DataFrame(data)


def test_no_forbidden_features_in_feature_matrix() -> None:
    df = _make_synthetic_run_df(250, seed=1)
    base = compute_baseline_stats(df, calibration_rows=100)
    feats = build_features(df, baseline=base, calibration_rows=100)
    assert_no_forbidden_features(list(feats.columns))
    assert not feats.isna().any().any()
    assert np.isfinite(feats.to_numpy()).all()


def test_strict_causality_no_future_leakage() -> None:
    """Perturbing future sensor readings must NOT change any earlier feature row."""
    df_orig = _make_synthetic_run_df(300, seed=2)
    df_mod = df_orig.copy()
    cutoff = 200
    df_mod.loc[cutoff:, SENSOR_COLUMNS] += 500.0

    base_orig = compute_baseline_stats(df_orig, calibration_rows=100)
    base_mod = compute_baseline_stats(df_mod, calibration_rows=100)

    X_orig = build_features(df_orig, baseline=base_orig, calibration_rows=100)
    X_mod = build_features(df_mod, baseline=base_mod, calibration_rows=100)

    np.testing.assert_allclose(
        X_orig.iloc[:cutoff].to_numpy(),
        X_mod.iloc[:cutoff].to_numpy(),
        atol=1e-6,
    )


def test_duplicate_runs_stay_in_same_split() -> None:
    df_a = _make_synthetic_run_df(320, seed=10)
    df_b = df_a.copy()  # Exact duplicate sensor rows
    runs = [
        RunRecord(run_id="other/1", category="other", df=df_a, has_labels=True),
        RunRecord(run_id="other/2", category="other", df=df_b, has_labels=True),
    ]
    for i in range(3, 10):
        runs.append(
            RunRecord(
                run_id=f"other/{i}",
                category="other",
                df=_make_synthetic_run_df(320, seed=100 + i),
                has_labels=True,
            )
        )
    assign_duplicate_groups(runs)
    assert runs[0].duplicate_group == runs[1].duplicate_group

    splits = split_runs_grouped(runs, seed=7)
    verify_no_split_leakage(splits)


@pytest.mark.parametrize("fault_type", [c for c in FAULT_CLASSES if c != "healthy"])
def test_fault_injector_modifies_target_channel_only(fault_type: str) -> None:
    df = _make_synthetic_run_df(300, seed=3)
    target = "Pressure"
    corrupted, mask = inject_fault(
        df, channel=target, fault_type=fault_type, start_idx=180, duration=60, severity=1.5, seed=9
    )
    assert mask.sum() > 0
    for col in SENSOR_COLUMNS:
        if col != target:
            np.testing.assert_array_equal(corrupted[col].to_numpy(), df[col].to_numpy())
    if fault_type == "dropout":
        assert np.all(corrupted.loc[mask == 1, target] == 0.0)
    if fault_type == "stuck_at":
        vals = corrupted.loc[mask == 1, target].to_numpy()
        assert np.all(vals == vals[0])


def test_event_level_metrics_semantics() -> None:
    y = np.array([0] * 100 + [1] * 40 + [0] * 60)
    scores = np.zeros(200, dtype=float)
    scores[105:135] = 0.9  # triggers 5s after onset
    metrics = evaluate_predictions([y], [scores], threshold=0.5, debounce_samples=3, holdoff_samples=20)
    assert metrics["event"]["detected_events"] == 1
    assert metrics["event"]["detection_rate"] == 1.0
    # Debounce=3 means first alert lands at index 107 => delay 7s
    assert metrics["event"]["median_delay_sec"] == 7.0
    assert metrics["event"]["false_alarms_per_hour"] == 0.0


def test_api_health_and_analyze_endpoint() -> None:
    from api.main import BUNDLE_PATH, app

    if not BUNDLE_PATH.exists():
        pytest.skip("Trained bundle not present yet.")

    client = TestClient(app)
    r_health = client.get("/health")
    assert r_health.status_code == 200
    assert r_health.json()["bundle_ready"] is True

    df = _make_synthetic_run_df(260, seed=42)
    records = df[SENSOR_COLUMNS].to_dict(orient="records")
    payload = {
        "records": records,
        "model_name": "lgbm",
        "calibration_rows": 100,
        "include_shap": True,
        "inject": {
            "channel": "Pressure",
            "fault_type": "dropout",
            "start_idx": 180,
            "duration": 50,
            "severity": 1.5,
        },
    }
    r_an = client.post("/analyze", json=payload)
    assert r_an.status_code == 200
    body = r_an.json()
    assert body["alert"]["is_anomaly"] is True
    assert body["sensor_attribution"][0]["sensor"] == "Pressure"
    assert len(body["shap_top_features"]) > 0
