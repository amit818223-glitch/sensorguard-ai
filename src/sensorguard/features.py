"""Causal, leak-free time-series feature engineering for SensorGuard AI.

Design invariants:
1. Per-run calibration: each sensor channel is normalized using ONLY the initial
   healthy prefix of that run (default 200 rows), avoiding cross-run offset shifts.
2. Strict causality: all rolling/diff/ewm/flatline features use backward windows
   only (no centered windows, no future rows, no global test statistics).
3. Zero protocol leakage: timestamps, row indices, elapsed time, and run IDs are
   NEVER included in the feature matrix.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from sensorguard import SENSOR_COLUMNS
from sensorguard.data import CALIBRATION_ROWS

SHORT_WIN = 5
MED_WIN = 15
LONG_WIN = 30
EPS = 1e-6


@dataclass
class BaselineStats:
    """Robust per-channel baseline statistics computed from a healthy calibration prefix."""

    medians: dict[str, float]
    scales: dict[str, float]
    means: dict[str, float]
    stds: dict[str, float]
    diff_stds: dict[str, float]
    temp_gap_median: float
    temp_gap_scale: float

    def to_dict(self) -> dict[str, object]:
        return {
            "medians": self.medians,
            "scales": self.scales,
            "means": self.means,
            "stds": self.stds,
            "diff_stds": self.diff_stds,
            "temp_gap_median": self.temp_gap_median,
            "temp_gap_scale": self.temp_gap_scale,
        }


def compute_baseline_stats(
    df: pd.DataFrame,
    calibration_rows: int = CALIBRATION_ROWS,
    sensor_cols: list[str] | None = None,
) -> BaselineStats:
    """Fit robust baseline parameters strictly on the first ``calibration_rows`` samples."""
    cols = sensor_cols or SENSOR_COLUMNS
    prefix = df[cols].iloc[: max(calibration_rows, 10)].astype(float)

    medians: dict[str, float] = {}
    scales: dict[str, float] = {}
    means: dict[str, float] = {}
    stds: dict[str, float] = {}
    diff_stds: dict[str, float] = {}

    for col in cols:
        vals = prefix[col]
        med = float(vals.median())
        mad = float((vals - med).abs().median()) * 1.4826
        std = float(vals.std(ddof=0))
        # Fall back to std or a tiny floor when MAD is zero (e.g., discrete-stepped sensors)
        scale = max(mad, std, abs(med) * 1e-3, 1e-3)
        diff_std = float(vals.diff().dropna().std(ddof=0)) if len(vals) > 2 else scale
        diff_scale = max(diff_std, scale * 0.1, 1e-4)

        medians[col] = med
        scales[col] = scale
        means[col] = float(vals.mean())
        stds[col] = max(std, 1e-3)
        diff_stds[col] = diff_scale

    if "Temperature" in cols and "Thermocouple" in cols:
        gap = prefix["Temperature"] - prefix["Thermocouple"]
        gap_med = float(gap.median())
        gap_mad = float((gap - gap_med).abs().median()) * 1.4826
        gap_std = float(gap.std(ddof=0))
        gap_scale = max(gap_mad, gap_std, 1e-3)
    else:
        gap_med, gap_scale = 0.0, 1.0

    return BaselineStats(
        medians=medians,
        scales=scales,
        means=means,
        stds=stds,
        diff_stds=diff_stds,
        temp_gap_median=gap_med,
        temp_gap_scale=gap_scale,
    )


def _consecutive_flatline(values: np.ndarray, tol: float = 1e-9) -> np.ndarray:
    """Count consecutive identical readings ending at each timestep (causal)."""
    n = len(values)
    out = np.zeros(n, dtype=np.float32)
    if n == 0:
        return out
    run = 0
    for i in range(1, n):
        if np.isnan(values[i]) or np.isnan(values[i - 1]):
            run = 0
        elif abs(values[i] - values[i - 1]) <= tol:
            run += 1
        else:
            run = 0
        out[i] = float(min(run, 60))  # cap to avoid unbounded scale drift
    return out


def compute_normalized_df(
    df: pd.DataFrame,
    baseline: BaselineStats,
    sensor_cols: list[str] | None = None,
) -> pd.DataFrame:
    """Return robustly z-scored sensor channels clipped safely for numerical stability."""
    cols = sensor_cols or SENSOR_COLUMNS
    z = pd.DataFrame(index=df.index)
    for col in cols:
        raw = df[col].astype(float)
        z[col] = ((raw - baseline.medians[col]) / baseline.scales[col]).clip(-25.0, 25.0)
    return z


def build_features(
    df: pd.DataFrame,
    baseline: BaselineStats | None = None,
    calibration_rows: int = CALIBRATION_ROWS,
    sensor_cols: list[str] | None = None,
) -> pd.DataFrame:
    """Construct causal multivariate anomaly-detection features for a single run."""
    cols = sensor_cols or SENSOR_COLUMNS
    if baseline is None:
        baseline = compute_baseline_stats(df, calibration_rows=calibration_rows, sensor_cols=cols)

    raw = df[cols].astype(float).copy()
    z = compute_normalized_df(raw, baseline, sensor_cols=cols)

    feats: dict[str, pd.Series | np.ndarray] = {}

    abs_z_matrix = []
    roll_std_matrix = []
    diff_z_matrix = []
    flatline_matrix = []
    slope_matrix = []

    for col in cols:
        zc = z[col]
        abs_zc = zc.abs()
        short_mean = zc.rolling(SHORT_WIN, min_periods=1).mean()
        med_mean = zc.rolling(MED_WIN, min_periods=1).mean()
        long_mean = zc.rolling(LONG_WIN, min_periods=1).mean()
        short_std = zc.rolling(SHORT_WIN, min_periods=1).std(ddof=0).fillna(0.0)
        med_std = zc.rolling(MED_WIN, min_periods=1).std(ddof=0).fillna(0.0)
        long_std = zc.rolling(LONG_WIN, min_periods=1).std(ddof=0).fillna(0.0)
        ewm_fast = zc.ewm(span=5, adjust=False).mean()
        ewm_slow = zc.ewm(span=25, adjust=False).mean()

        diff1 = zc.diff(1).fillna(0.0)
        diff1_abs = diff1.abs()
        diff5 = zc.diff(5).fillna(0.0)
        raw_diff_norm = (raw[col].diff(1).fillna(0.0) / baseline.diff_stds[col]).clip(-25.0, 25.0)
        slope = (short_mean - long_mean).clip(-25.0, 25.0)
        flat_run = _consecutive_flatline(raw[col].to_numpy(dtype=np.float64))

        short_tag = col.replace(" ", "_")
        feats[f"{short_tag}__z"] = zc
        feats[f"{short_tag}__abs_z"] = abs_zc
        feats[f"{short_tag}__short_mean"] = short_mean
        feats[f"{short_tag}__med_mean"] = med_mean
        feats[f"{short_tag}__long_mean"] = long_mean
        feats[f"{short_tag}__short_std"] = short_std
        feats[f"{short_tag}__med_std"] = med_std
        feats[f"{short_tag}__long_std"] = long_std
        feats[f"{short_tag}__ewm_gap"] = ewm_fast - ewm_slow
        feats[f"{short_tag}__diff1_abs"] = diff1_abs
        feats[f"{short_tag}__diff5_abs"] = diff5.abs()
        feats[f"{short_tag}__raw_diff_z"] = raw_diff_norm.abs()
        feats[f"{short_tag}__slope"] = slope
        feats[f"{short_tag}__flatline"] = flat_run

        abs_z_matrix.append(abs_zc.to_numpy(dtype=np.float32))
        roll_std_matrix.append(med_std.to_numpy(dtype=np.float32))
        diff_z_matrix.append(raw_diff_norm.abs().to_numpy(dtype=np.float32))
        flatline_matrix.append(flat_run)
        slope_matrix.append(np.abs(slope.to_numpy(dtype=np.float32)))

    abs_z_arr = np.vstack(abs_z_matrix)  # (C, T)
    std_arr = np.vstack(roll_std_matrix)
    diff_arr = np.vstack(diff_z_matrix)
    flat_arr = np.vstack(flatline_matrix)
    slope_arr = np.vstack(slope_matrix)

    # Cross-sensor system health aggregations
    feats["sys__abs_z_max"] = abs_z_arr.max(axis=0)
    feats["sys__abs_z_mean"] = abs_z_arr.mean(axis=0)
    feats["sys__abs_z_std"] = abs_z_arr.std(axis=0)
    feats["sys__abs_z_l2"] = np.sqrt(np.mean(abs_z_arr**2, axis=0))
    feats["sys__channels_gt_2"] = (abs_z_arr > 2.0).sum(axis=0).astype(np.float32)
    feats["sys__channels_gt_3_5"] = (abs_z_arr > 3.5).sum(axis=0).astype(np.float32)
    feats["sys__roll_std_max"] = std_arr.max(axis=0)
    feats["sys__roll_std_mean"] = std_arr.mean(axis=0)
    feats["sys__diff_z_max"] = diff_arr.max(axis=0)
    feats["sys__diff_z_mean"] = diff_arr.mean(axis=0)
    feats["sys__flatline_max"] = flat_arr.max(axis=0)
    feats["sys__slope_max"] = slope_arr.max(axis=0)

    # Rolling system-level anomaly energy (causal)
    sys_l2 = pd.Series(feats["sys__abs_z_l2"], index=df.index)
    feats["sys__abs_z_l2_ma5"] = sys_l2.rolling(SHORT_WIN, min_periods=1).mean()
    feats["sys__abs_z_l2_ma15"] = sys_l2.rolling(MED_WIN, min_periods=1).mean()
    feats["sys__abs_z_l2_std15"] = sys_l2.rolling(MED_WIN, min_periods=1).std(ddof=0).fillna(0.0)

    # Physical cross-sensor interaction features
    if "Temperature" in cols and "Thermocouple" in cols:
        temp_gap_z = (
            (raw["Temperature"] - raw["Thermocouple"] - baseline.temp_gap_median)
            / baseline.temp_gap_scale
        ).clip(-25.0, 25.0)
        feats["phys__temp_gap_z"] = temp_gap_z
        feats["phys__temp_gap_abs_z"] = temp_gap_z.abs()
        feats["phys__temp_gap_ma15"] = temp_gap_z.rolling(MED_WIN, min_periods=1).mean()

    if "Current" in cols and "Voltage" in cols:
        power_z = (z["Current"] + z["Voltage"]).clip(-25.0, 25.0)
        feats["phys__power_proxy_z"] = power_z
        feats["phys__power_proxy_abs"] = power_z.abs()

    if "Accelerometer1RMS" in cols and "Accelerometer2RMS" in cols:
        feats["phys__vib_diff_z"] = (z["Accelerometer1RMS"] - z["Accelerometer2RMS"]).abs()
        feats["phys__vib_sum_z"] = z["Accelerometer1RMS"] + z["Accelerometer2RMS"]

    if "Pressure" in cols and "Volume Flow RateRMS" in cols:
        feats["phys__pressure_flow_diff"] = (z["Pressure"] - z["Volume Flow RateRMS"]).abs()

    out = pd.DataFrame(feats, index=df.index).replace([np.inf, -np.inf], np.nan).fillna(0.0)
    return out.astype(np.float32)


def build_channel_signature_features(
    df: pd.DataFrame,
    channel: str,
    baseline: BaselineStats,
) -> pd.DataFrame:
    """Compute causal single-channel diagnostic features for fault-type classification."""
    raw = df[channel].astype(float)
    z = ((raw - baseline.medians[channel]) / baseline.scales[channel]).clip(-25.0, 25.0)
    abs_z = z.abs()
    raw_diff = raw.diff(1).fillna(0.0)
    diff_z = (raw_diff / baseline.diff_stds[channel]).clip(-25.0, 25.0)
    abs_diff_z = diff_z.abs()

    short_mean = z.rolling(SHORT_WIN, min_periods=1).mean()
    med_mean = z.rolling(MED_WIN, min_periods=1).mean()
    long_mean = z.rolling(LONG_WIN, min_periods=1).mean()
    short_std = z.rolling(SHORT_WIN, min_periods=1).std(ddof=0).fillna(0.0)
    med_std = z.rolling(MED_WIN, min_periods=1).std(ddof=0).fillna(0.0)
    long_std = z.rolling(LONG_WIN, min_periods=1).std(ddof=0).fillna(0.0)
    flat_run = _consecutive_flatline(raw.to_numpy(dtype=np.float64))

    # Signed change consistency over a rolling window distinguishes drift from noise/bias
    diff_sign = np.sign(z.diff(1).fillna(0.0))
    drift_consistency_15 = diff_sign.rolling(MED_WIN, min_periods=1).mean().abs()
    drift_consistency_30 = diff_sign.rolling(LONG_WIN, min_periods=1).mean().abs()

    # Ratio of current spike magnitude vs surrounding rolling window
    prev_med_abs = abs_z.shift(1).rolling(10, min_periods=1).median().fillna(0.0)
    prev_med_diff = abs_diff_z.shift(1).rolling(10, min_periods=1).median().fillna(0.0)
    spike_ratio = (abs_z - prev_med_abs).clip(-10.0, 25.0)
    diff_burst_max5 = abs_diff_z.rolling(5, min_periods=1).max()
    near_zero_flag = (raw.abs() <= max(abs(baseline.medians[channel]) * 0.05, 1e-4)).astype(np.float32)
    near_zero_run = near_zero_flag.rolling(5, min_periods=1).sum()
    drop_from_baseline = (
        (baseline.medians[channel] - raw) / max(abs(baseline.medians[channel]), baseline.scales[channel], 1e-3)
    ).clip(-10.0, 10.0)

    # Zero-variance ratio in rolling window
    low_var_5 = (raw.rolling(5, min_periods=1).std(ddof=0).fillna(0.0) <= 1e-8).astype(np.float32)
    low_var_15 = (raw.rolling(15, min_periods=1).std(ddof=0).fillna(0.0) <= 1e-8).astype(np.float32)

    # How persistent is the level shift over the last 10 steps?
    shift_persist_10 = (abs_z > 2.5).astype(np.float32).rolling(10, min_periods=1).mean()
    std_ratio_5_30 = (short_std / (long_std + 0.1)).clip(0.0, 20.0)

    feats = pd.DataFrame(
        {
            "z": z,
            "abs_z": abs_z,
            "short_mean_abs": short_mean.abs(),
            "med_mean_abs": med_mean.abs(),
            "long_mean_abs": long_mean.abs(),
            "short_std": short_std,
            "med_std": med_std,
            "long_std": long_std,
            "std_ratio_5_30": std_ratio_5_30,
            "abs_diff_z": abs_diff_z,
            "diff_burst_max5": diff_burst_max5,
            "prev_med_diff": prev_med_diff,
            "spike_ratio": spike_ratio,
            "slope_abs": (short_mean - long_mean).abs(),
            "drift_consistency_15": drift_consistency_15,
            "drift_consistency_30": drift_consistency_30,
            "flatline_run": flat_run,
            "low_var_5": low_var_5,
            "low_var_15": low_var_15,
            "near_zero_flag": near_zero_flag,
            "near_zero_run": near_zero_run,
            "drop_from_baseline": drop_from_baseline,
            "shift_persist_10": shift_persist_10,
            "abs_z_ma5": abs_z.rolling(5, min_periods=1).mean(),
            "abs_z_max5": abs_z.rolling(5, min_periods=1).max(),
            "abs_z_min5": abs_z.rolling(5, min_periods=1).min(),
            "range_10_z": (z.rolling(10, min_periods=1).max() - z.rolling(10, min_periods=1).min()),
        },
        index=df.index,
    )
    return feats.replace([np.inf, -np.inf], np.nan).fillna(0.0).astype(np.float32)


FORBIDDEN_FEATURES = {"datetime", "timestamp", "time", "index", "row", "row_id", "elapsed", "run_id", "anomaly", "changepoint"}


def assert_no_forbidden_features(columns: list[str]) -> None:
    """Guardrail ensuring no protocol-leaking or label columns enter modeling."""
    bad = [c for c in columns if c.lower() in FORBIDDEN_FEATURES]
    if bad:
        raise ValueError(f"Forbidden leaking features detected: {bad}")
