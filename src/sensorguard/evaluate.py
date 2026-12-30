"""Point-level and event-level evaluation metrics for sensor fault detection."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def find_best_f1_threshold(
    y_true: np.ndarray,
    scores: np.ndarray,
    min_precision: float = 0.0,
) -> float:
    """Select the score threshold maximizing F1 strictly on validation data."""
    y = np.asarray(y_true, dtype=int)
    s = np.asarray(scores, dtype=float)
    candidates = np.unique(np.quantile(s, np.linspace(0.05, 0.99, 120)))
    best_thr = float(candidates[len(candidates) // 2])
    best_f1 = -1.0

    for thr in candidates:
        pred = (s >= thr).astype(int)
        if pred.sum() == 0:
            continue
        prec = precision_score(y, pred, zero_division=0)
        if prec < min_precision:
            continue
        f1 = f1_score(y, pred, zero_division=0)
        if f1 > best_f1:
            best_f1 = f1
            best_thr = float(thr)

    # Fall back gracefully if min_precision rejected every threshold
    if best_f1 < 0 and min_precision > 0:
        return find_best_f1_threshold(y, s, min_precision=0.0)
    return best_thr


def _contiguous_segments(binary: np.ndarray) -> list[tuple[int, int]]:
    """Return inclusive-exclusive (start, end) spans where ``binary == 1``."""
    arr = np.asarray(binary, dtype=int)
    segs: list[tuple[int, int]] = []
    in_seg = False
    start = 0
    for i, val in enumerate(arr):
        if val == 1 and not in_seg:
            start = i
            in_seg = True
        elif val == 0 and in_seg:
            segs.append((start, i))
            in_seg = False
    if in_seg:
        segs.append((start, len(arr)))
    return segs


def evaluate_predictions(
    run_labels: list[np.ndarray],
    run_scores: list[np.ndarray],
    threshold: float,
    sample_rate_hz: float = 1.0,
    debounce_samples: int = 3,
    holdoff_samples: int = 30,
) -> dict[str, object]:
    """Compute both point-level and industrial event-level metrics across runs.

    Event-level semantics:
    - A fault segment is *detected* if an alert triggers inside ``[onset, end + 30s]``.
    - *Delay* is the number of seconds from onset to the first alert inside that segment.
    - *False alarms/hour* counts distinct debounced alert episodes outside all fault windows,
      normalized by total monitored normal hours.
    """
    y_all = np.concatenate(run_labels).astype(int)
    s_all = np.concatenate(run_scores).astype(float)
    pred_all = (s_all >= threshold).astype(int)

    pr_auc = float(average_precision_score(y_all, s_all)) if len(np.unique(y_all)) > 1 else 0.0
    roc_auc = float(roc_auc_score(y_all, s_all)) if len(np.unique(y_all)) > 1 else 0.0

    total_events = 0
    detected_events = 0
    delays_sec: list[float] = []
    false_alarm_episodes = 0
    normal_samples = 0

    for y_run, s_run in zip(run_labels, run_scores):
        y_arr = np.asarray(y_run, dtype=int)
        p_raw = (np.asarray(s_run, dtype=float) >= threshold).astype(int)

        # Require ``debounce_samples`` consecutive positives for event-level alarms
        if debounce_samples > 1:
            p_deb = np.zeros_like(p_raw)
            consec = 0
            for i, val in enumerate(p_raw):
                consec = consec + 1 if val == 1 else 0
                if consec >= debounce_samples:
                    p_deb[i] = 1
        else:
            p_deb = p_raw

        normal_samples += int((y_arr == 0).sum())
        segments = _contiguous_segments(y_arr)
        covered_mask = np.zeros_like(y_arr, dtype=bool)

        for start, end in segments:
            total_events += 1
            ext_end = min(len(y_arr), end + int(30 * sample_rate_hz))
            covered_mask[start:ext_end] = True
            hits = np.where(p_deb[start:ext_end] == 1)[0]
            if len(hits) > 0:
                detected_events += 1
                delays_sec.append(float(hits[0]) / sample_rate_hz)

        # Count distinct false-alarm episodes outside fault windows with hold-off
        last_alarm = -holdoff_samples - 1
        for i in range(len(y_arr)):
            if p_deb[i] == 1 and not covered_mask[i]:
                if i - last_alarm >= holdoff_samples:
                    false_alarm_episodes += 1
                    last_alarm = i

    normal_hours = max(normal_samples / sample_rate_hz / 3600.0, 1e-6)

    return {
        "threshold": round(float(threshold), 4),
        "point": {
            "pr_auc": round(pr_auc, 4),
            "roc_auc": round(roc_auc, 4),
            "f1": round(float(f1_score(y_all, pred_all, zero_division=0)), 4),
            "precision": round(float(precision_score(y_all, pred_all, zero_division=0)), 4),
            "recall": round(float(recall_score(y_all, pred_all, zero_division=0)), 4),
        },
        "event": {
            "total_events": total_events,
            "detected_events": detected_events,
            "detection_rate": round(detected_events / max(total_events, 1), 4),
            "median_delay_sec": round(float(np.median(delays_sec)), 2) if delays_sec else None,
            "mean_delay_sec": round(float(np.mean(delays_sec)), 2) if delays_sec else None,
            "false_alarm_episodes": false_alarm_episodes,
            "false_alarms_per_hour": round(false_alarm_episodes / normal_hours, 2),
        },
    }
