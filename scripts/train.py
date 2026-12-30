"""End-to-end training, grouped benchmarking, and artifact export for SensorGuard AI."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix, f1_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sensorguard import FAULT_CLASSES, SENSOR_COLUMNS  # noqa: E402
from sensorguard.data import (  # noqa: E402
    CALIBRATION_ROWS,
    dataset_audit,
    load_skab_runs,
    split_runs_grouped,
    verify_no_split_leakage,
)
from sensorguard.evaluate import evaluate_predictions, find_best_f1_threshold  # noqa: E402
from sensorguard.fault_injector import build_fault_diagnosis_dataset  # noqa: E402
from sensorguard.features import build_features, compute_baseline_stats  # noqa: E402
from sensorguard.models import (  # noqa: E402
    DetectorBundle,
    FaultTypeClassifier,
    IsolationForestDetector,
    LightGBMAnomalyDetector,
    RollingZScoreDetector,
)


def _featurize_runs(runs: list, calibration_rows: int = CALIBRATION_ROWS):
    """Build causal feature matrices & label arrays strictly per-run."""
    feat_list: list[pd.DataFrame] = []
    label_list: list[np.ndarray] = []
    for r in runs:
        base = compute_baseline_stats(r.df, calibration_rows=calibration_rows)
        X_r = build_features(r.df, baseline=base, calibration_rows=calibration_rows)
        y_r = r.df["anomaly"].to_numpy(dtype=int)
        feat_list.append(X_r)
        label_list.append(y_r)
    return feat_list, label_list


def _slice_after_calibration(feat_list, label_list, start: int = CALIBRATION_ROWS):
    """Evaluate strictly outside each run's healthy calibration prefix."""
    return [X.iloc[start:].reset_index(drop=True) for X in feat_list], [y[start:] for y in label_list]


def main() -> None:
    print("=== SensorGuard AI Training Pipeline ===")
    data_dir = ROOT / "data" / "raw" / "skab"
    runs = load_skab_runs(data_dir=data_dir, include_anomaly_free=True)
    audit = dataset_audit(runs)
    print(json.dumps(audit, indent=2))

    # Strict duplicate-cluster-aware grouped split
    splits = split_runs_grouped(runs, train_frac=0.60, val_frac=0.20, seed=42)
    verify_no_split_leakage(splits)

    split_manifest = {
        k: [r.run_id for r in v] for k, v in splits.items()
    }
    print(
        f"Grouped split -> train={len(splits['train'])} runs, "
        f"val={len(splits['val'])} runs, test={len(splits['test'])} runs, "
        f"excluded={len(splits['excluded'])} runs"
    )

    # Extract causal features per run
    tr_X_full, tr_y_full = _featurize_runs(splits["train"])
    va_X_full, va_y_full = _featurize_runs(splits["val"])
    te_X_full, te_y_full = _featurize_runs(splits["test"])

    # Score/evaluate strictly after calibration prefix so calibration rows don't bias metrics
    tr_X_eval, tr_y_eval = _slice_after_calibration(tr_X_full, tr_y_full)
    va_X_eval, va_y_eval = _slice_after_calibration(va_X_full, va_y_full)
    te_X_eval, te_y_eval = _slice_after_calibration(te_X_full, te_y_full)

    X_train_all = pd.concat(tr_X_full, ignore_index=True)
    y_train_all = np.concatenate(tr_y_full)
    # Healthy-only rows from training runs + anomaly-free reference for unsupervised IF
    healthy_frames = [X.iloc[y == 0] for X, y in zip(tr_X_full, tr_y_full)]
    af_runs = [r for r in runs if not r.has_labels]
    for r in af_runs:
        base = compute_baseline_stats(r.df, calibration_rows=CALIBRATION_ROWS)
        healthy_frames.append(build_features(r.df, baseline=base, calibration_rows=CALIBRATION_ROWS))
    X_train_healthy = pd.concat(healthy_frames, ignore_index=True)

    X_val_all = pd.concat(va_X_eval, ignore_index=True)
    y_val_all = np.concatenate(va_y_eval)

    # 1) Rolling Z-Score baseline
    zscore_det = RollingZScoreDetector().fit(X_train_all)
    z_val_scores = [zscore_det.score(X) for X in va_X_eval]
    z_te_scores = [zscore_det.score(X) for X in te_X_eval]
    z_thr = find_best_f1_threshold(y_val_all, np.concatenate(z_val_scores))
    z_metrics = evaluate_predictions(te_y_eval, z_te_scores, threshold=z_thr)

    # 2) Unsupervised Isolation Forest (fit strictly on healthy rows)
    iso_det = IsolationForestDetector(n_estimators=250, contamination=0.02, random_state=42).fit(X_train_healthy)
    iso_val_scores = [iso_det.score(X) for X in va_X_eval]
    iso_te_scores = [iso_det.score(X) for X in te_X_eval]
    iso_thr = find_best_f1_threshold(y_val_all, np.concatenate(iso_val_scores))
    iso_metrics = evaluate_predictions(te_y_eval, iso_te_scores, threshold=iso_thr)

    # 3) Supervised LightGBM (trained on full train runs, early stopping on val runs)
    lgbm_det = LightGBMAnomalyDetector(random_state=42).fit(
        X_train_all, y_train_all, X_val=X_val_all, y_val=y_val_all
    )
    lgbm_val_scores = [lgbm_det.score(X) for X in va_X_eval]
    lgbm_te_scores = [lgbm_det.score(X) for X in te_X_eval]
    lgbm_thr = find_best_f1_threshold(y_val_all, np.concatenate(lgbm_val_scores))
    lgbm_metrics = evaluate_predictions(te_y_eval, lgbm_te_scores, threshold=lgbm_thr)

    # Save anomaly model comparison table
    comparison_rows = []
    for name, m in [
        ("Rolling Z-Score (Baseline)", z_metrics),
        ("Isolation Forest (Unsupervised)", iso_metrics),
        ("LightGBM (Supervised Causal)", lgbm_metrics),
    ]:
        comparison_rows.append(
            {
                "model": name,
                "threshold": m["threshold"],
                "pr_auc": m["point"]["pr_auc"],
                "roc_auc": m["point"]["roc_auc"],
                "f1": m["point"]["f1"],
                "precision": m["point"]["precision"],
                "recall": m["point"]["recall"],
                "event_detection_rate": m["event"]["detection_rate"],
                "median_delay_sec": m["event"]["median_delay_sec"],
                "false_alarms_per_hour": m["event"]["false_alarms_per_hour"],
            }
        )
    comp_df = pd.DataFrame(comparison_rows)
    print("\n=== Held-Out Test Set Benchmark (Grouped Experiment Split) ===")
    print(comp_df.to_string(index=False))

    # 4) 7-Class Fault-Type Diagnostician (injected faults on real healthy SKAB segments)
    tr_healthy_dfs = [r.df.loc[r.df["anomaly"] == 0, SENSOR_COLUMNS].reset_index(drop=True) for r in splits["train"]]
    va_healthy_dfs = [r.df.loc[r.df["anomaly"] == 0, SENSOR_COLUMNS].reset_index(drop=True) for r in splits["val"]]
    te_healthy_dfs = [r.df.loc[r.df["anomaly"] == 0, SENSOR_COLUMNS].reset_index(drop=True) for r in splits["test"]]
    # Add chunked windows from anomaly-free file strictly to train
    for r in af_runs:
        adf = r.df[SENSOR_COLUMNS].reset_index(drop=True)
        for start in range(0, len(adf) - 500, 600):
            tr_healthy_dfs.append(adf.iloc[start : start + 500].reset_index(drop=True))

    print("\nBuilding fault-signature diagnosis datasets from real healthy segments...")
    Xf_tr, yf_tr = build_fault_diagnosis_dataset(tr_healthy_dfs, samples_per_class_per_channel=6, seed=42)
    Xf_va, yf_va = build_fault_diagnosis_dataset(va_healthy_dfs, samples_per_class_per_channel=3, seed=101)
    Xf_te, yf_te = build_fault_diagnosis_dataset(te_healthy_dfs, samples_per_class_per_channel=3, seed=202)

    fault_clf = FaultTypeClassifier(random_state=42).fit(Xf_tr, yf_tr, X_val=Xf_va, y_val=yf_va)
    yf_pred = np.argmax(fault_clf.predict_proba(Xf_te), axis=1)
    fault_macro_f1 = float(f1_score(yf_te, yf_pred, average="macro"))
    fault_report = classification_report(yf_te, yf_pred, target_names=FAULT_CLASSES, output_dict=True, zero_division=0)
    fault_cm = confusion_matrix(yf_te, yf_pred).tolist()
    print(f"\n=== 7-Class Fault-Type Diagnosis (Held-Out Runs) | Macro F1 = {fault_macro_f1:.4f} ===")
    print(classification_report(yf_te, yf_pred, target_names=FAULT_CLASSES, zero_division=0))

    # Top LightGBM feature importances
    importances = sorted(
        zip(lgbm_det.feature_names, lgbm_det.model.feature_importances_.tolist()),
        key=lambda kv: kv[1],
        reverse=True,
    )[:15]

    # Save artifacts & reports
    artifacts_dir = ROOT / "artifacts"
    reports_dir = ROOT / "reports"
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    bundle = DetectorBundle(
        zscore=zscore_det,
        isoforest=iso_det,
        lgbm=lgbm_det,
        fault_clf=fault_clf,
        thresholds={
            "zscore": round(z_thr, 4),
            "isoforest": round(iso_thr, 4),
            "lgbm": round(lgbm_thr, 4),
        },
        feature_names=list(lgbm_det.feature_names),
        fault_feature_names=list(fault_clf.feature_names),
        metadata={
            "calibration_rows": CALIBRATION_ROWS,
            "sensor_columns": SENSOR_COLUMNS,
            "fault_classes": FAULT_CLASSES,
            "test_runs": split_manifest["test"],
            "train_runs_count": len(splits["train"]),
            "val_runs_count": len(splits["val"]),
            "test_runs_count": len(splits["test"]),
        },
    )
    bundle.save(artifacts_dir / "bundle.joblib")

    comp_df.to_csv(reports_dir / "model_comparison.csv", index=False)
    (reports_dir / "split_manifest.json").write_text(json.dumps(split_manifest, indent=2), encoding="utf-8")

    metrics_payload = {
        "audit": audit,
        "splits": {k: len(v) for k, v in splits.items()},
        "anomaly_detection": {
            "zscore": z_metrics,
            "isoforest": iso_metrics,
            "lgbm": lgbm_metrics,
        },
        "fault_diagnosis": {
            "classes": FAULT_CLASSES,
            "macro_f1": round(fault_macro_f1, 4),
            "train_samples": int(len(yf_tr)),
            "val_samples": int(len(yf_va)),
            "test_samples": int(len(yf_te)),
            "per_class": {
                cls: {
                    "precision": round(fault_report[cls]["precision"], 4),
                    "recall": round(fault_report[cls]["recall"], 4),
                    "f1": round(fault_report[cls]["f1-score"], 4),
                    "support": int(fault_report[cls]["support"]),
                }
                for cls in FAULT_CLASSES
            },
            "confusion_matrix": fault_cm,
        },
        "top_lgbm_features": [{"feature": k, "importance": int(v)} for k, v in importances],
    }
    (reports_dir / "metrics.json").write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")
    print(f"\nSaved bundle -> {artifacts_dir / 'bundle.joblib'}")
    print(f"Saved metrics -> {reports_dir / 'metrics.json'}")


if __name__ == "__main__":
    main()
