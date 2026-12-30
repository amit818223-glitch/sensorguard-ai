"""Calibrated sensor fault injector for interactive simulation and fault-type training."""

from __future__ import annotations

import numpy as np
import pandas as pd

from sensorguard import FAULT_CLASSES, SENSOR_COLUMNS
from sensorguard.features import compute_baseline_stats


def inject_fault(
    df: pd.DataFrame,
    channel: str,
    fault_type: str,
    start_idx: int,
    duration: int = 80,
    severity: float = 1.0,
    seed: int = 42,
    baseline_rows: int = 200,
) -> tuple[pd.DataFrame, np.ndarray]:
    """Inject a realistic physical sensor fault into ``channel`` over ``[start_idx, start_idx + duration)``.

    Returns
    -------
    corrupted_df:
        Copy of ``df`` with the fault injected into ``channel``.
    fault_mask:
        Binary array (1 where the fault is active, 0 elsewhere).
    """
    if fault_type not in FAULT_CLASSES:
        raise ValueError(f"Unknown fault_type '{fault_type}'. Choose from {FAULT_CLASSES}.")
    if channel not in df.columns:
        raise ValueError(f"Channel '{channel}' not in DataFrame columns.")

    out = df.copy()
    n = len(out)
    mask = np.zeros(n, dtype=int)

    if fault_type == "healthy" or n == 0:
        return out, mask

    start = int(np.clip(start_idx, 0, n - 1))
    end = int(np.clip(start + duration, start + 1, n))
    length = end - start

    rng = np.random.default_rng(seed)
    base = compute_baseline_stats(df, calibration_rows=min(baseline_rows, max(start, 20)))
    scale = max(base.scales[channel], base.stds[channel], 1e-3)
    values = out[channel].to_numpy(dtype=np.float64).copy()

    if fault_type == "spike":
        # Sparse sharp impulse spikes within the window
        n_spikes = max(1, min(length, max(3, length // 10)))
        spike_positions = rng.choice(np.arange(start, end), size=n_spikes, replace=False)
        for pos in spike_positions:
            sign = rng.choice([-1.0, 1.0])
            amp = rng.uniform(5.5, 9.5) * severity * scale
            values[pos] += sign * amp
            mask[pos] = 1
    elif fault_type == "drift":
        # Gradual monotonic ramp up to ~6 sigma
        sign = float(rng.choice([-1.0, 1.0]))
        ramp = np.linspace(0.0, sign * 6.5 * severity * scale, length)
        values[start:end] += ramp
        mask[start:end] = 1
    elif fault_type == "stuck_at":
        # Frozen reading stuck at value just before start
        frozen_val = values[max(start - 1, 0)]
        values[start:end] = frozen_val
        mask[start:end] = 1
    elif fault_type == "bias":
        # Instant step offset held constant across the window
        sign = float(rng.choice([-1.0, 1.0]))
        values[start:end] += sign * 5.0 * severity * scale
        mask[start:end] = 1
    elif fault_type == "noise":
        # High-variance sensor chatter / loose-wire burst
        jitter = rng.normal(loc=0.0, scale=4.2 * severity * scale, size=length)
        values[start:end] += jitter
        mask[start:end] = 1
    elif fault_type == "dropout":
        # Dead sensor / open-circuit rail drop to zero
        values[start:end] = 0.0
        mask[start:end] = 1

    out[channel] = values
    return out, mask


def build_fault_diagnosis_dataset(
    healthy_dfs: list[pd.DataFrame],
    samples_per_class_per_channel: int = 2,
    seed: int = 42,
) -> tuple[pd.DataFrame, np.ndarray]:
    """Generate a balanced single-channel fault classification table from real healthy windows.

    Note: The underlying signal is real SKAB telemetry; only the isolated fault signature
    (drift/spike/stuck_at/bias/noise/dropout) is injected so we can train and evaluate
    a supervised 7-class fault-type diagnostician.
    """
    from sensorguard.features import build_channel_signature_features

    rng = np.random.default_rng(seed)
    feature_frames: list[pd.DataFrame] = []
    labels: list[np.ndarray] = []

    valid_dfs = [d for d in healthy_dfs if len(d) >= 180]
    if not valid_dfs:
        raise ValueError("No healthy segments of length >= 180 provided.")

    for fault_idx, fault_type in enumerate(FAULT_CLASSES):
        for ch in SENSOR_COLUMNS:
            for _ in range(samples_per_class_per_channel):
                src = valid_dfs[int(rng.integers(0, len(valid_dfs)))].reset_index(drop=True)
                # Keep a healthy calibration prefix of at least 80 rows before injecting
                calib_len = min(160, len(src) // 2)
                max_start = max(calib_len + 10, len(src) - 70)
                if max_start <= calib_len:
                    start = calib_len
                else:
                    start = int(rng.integers(calib_len, max_start))
                duration = int(rng.integers(35, min(90, max(36, len(src) - start))))
                severity = float(rng.uniform(0.75, 1.45))

                corrupted, mask = inject_fault(
                    src,
                    channel=ch,
                    fault_type=fault_type,
                    start_idx=start,
                    duration=duration,
                    severity=severity,
                    seed=int(rng.integers(0, 1_000_000)),
                    baseline_rows=calib_len,
                )
                baseline = compute_baseline_stats(src, calibration_rows=calib_len)
                sig_feats = build_channel_signature_features(corrupted, ch, baseline)

                if fault_type == "healthy":
                    pick_idx = np.where(np.arange(len(src)) >= calib_len)[0]
                    if len(pick_idx) > 40:
                        pick_idx = rng.choice(pick_idx, size=40, replace=False)
                elif fault_type == "spike":
                    pick_idx = np.where(mask == 1)[0]
                else:
                    # Sample active fault points (skip first 2 samples of drift where ramp ~0)
                    active = np.where(mask == 1)[0]
                    if fault_type in ("drift", "stuck_at") and len(active) > 8:
                        active = active[4:]
                    pick_idx = active
                    if len(pick_idx) > 40:
                        pick_idx = rng.choice(pick_idx, size=40, replace=False)

                if len(pick_idx) == 0:
                    continue
                feature_frames.append(sig_feats.iloc[pick_idx])
                labels.append(np.full(len(pick_idx), fault_idx, dtype=np.int64))

    X = pd.concat(feature_frames, ignore_index=True)
    y = np.concatenate(labels)
    return X, y
