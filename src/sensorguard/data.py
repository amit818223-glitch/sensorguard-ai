"""SKAB dataset loading, duplicate-cluster detection, and grouped splitting."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from sensorguard import SENSOR_COLUMNS

DEFAULT_DATA_DIR = Path(__file__).resolve().parents[2] / "data" / "raw" / "skab"
CALIBRATION_ROWS = 200  # Healthy initial prefix used for per-run calibration


@dataclass
class RunRecord:
    """Single SKAB experiment recording."""

    run_id: str
    category: str  # valve1, valve2, other, anomaly-free
    df: pd.DataFrame
    has_labels: bool
    duplicate_group: str = ""
    split: str = ""


def load_skab_runs(data_dir: Path = DEFAULT_DATA_DIR, include_anomaly_free: bool = True) -> list[RunRecord]:
    """Load all SKAB CSV recordings sorted deterministically by run_id."""
    if not data_dir.exists():
        raise FileNotFoundError(
            f"SKAB directory not found at {data_dir}. Run `python scripts/download_skab.py` first."
        )

    runs: list[RunRecord] = []
    categories = ["valve1", "valve2", "other"]
    if include_anomaly_free:
        categories.append("anomaly-free")

    for category in categories:
        folder = data_dir / category
        if not folder.exists():
            continue
        for csv_path in sorted(folder.glob("*.csv"), key=lambda p: p.name):
            df = pd.read_csv(csv_path, sep=";")
            df["datetime"] = pd.to_datetime(df["datetime"])
            df = df.sort_values("datetime").reset_index(drop=True)
            has_labels = "anomaly" in df.columns
            if has_labels:
                df["anomaly"] = df["anomaly"].fillna(0).astype(int)
                if "changepoint" in df.columns:
                    df["changepoint"] = df["changepoint"].fillna(0).astype(int)
            run_id = f"{category}/{csv_path.stem}"
            runs.append(
                RunRecord(
                    run_id=run_id,
                    category=category,
                    df=df,
                    has_labels=has_labels,
                )
            )

    assign_duplicate_groups(runs)
    return runs


def assign_duplicate_groups(runs: list[RunRecord], min_shared_rows: int = 10) -> None:
    """Group runs that share identical sensor readings so they never split across folds.

    Some SKAB experiments overlap in raw sensor rows (e.g., other/3 and other/4).
    Using union-find on exact rounded sensor-row hashes guarantees zero cross-split leakage.
    """
    parent = {r.run_id: r.run_id for r in runs}

    def find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: str, b: str) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            if ra < rb:
                parent[rb] = ra
            else:
                parent[ra] = rb

    row_to_runs: dict[tuple[float, ...], set[str]] = {}
    for run in runs:
        if not run.has_labels:
            continue
        rounded = np.round(run.df[SENSOR_COLUMNS].to_numpy(dtype=np.float64), 5)
        for row in rounded:
            key = tuple(row.tolist())
            row_to_runs.setdefault(key, set()).add(run.run_id)

    pair_counts: dict[tuple[str, str], int] = {}
    for rids in row_to_runs.values():
        if len(rids) < 2:
            continue
        sorted_rids = sorted(rids)
        for i in range(len(sorted_rids)):
            for j in range(i + 1, len(sorted_rids)):
                pair = (sorted_rids[i], sorted_rids[j])
                pair_counts[pair] = pair_counts.get(pair, 0) + 1

    for (a, b), count in pair_counts.items():
        if count >= min_shared_rows:
            union(a, b)

    for run in runs:
        run.duplicate_group = find(run.run_id)


def dataset_audit(runs: list[RunRecord]) -> dict[str, object]:
    """Compute summary diagnostics covering duplicates, lengths, anomaly onset, and missingness."""
    labeled = [r for r in runs if r.has_labels]
    total_rows = sum(len(r.df) for r in labeled)
    anomaly_rows = sum(int(r.df["anomaly"].sum()) for r in labeled)
    onsets = []
    early_onsets = []
    for r in labeled:
        idx = r.df.index[r.df["anomaly"] == 1]
        if len(idx) > 0:
            first_idx = int(idx[0])
            onsets.append(first_idx)
            if first_idx < CALIBRATION_ROWS:
                early_onsets.append((r.run_id, first_idx))

    groups: dict[str, list[str]] = {}
    for r in labeled:
        groups.setdefault(r.duplicate_group, []).append(r.run_id)
    dup_clusters = [sorted(v) for v in groups.values() if len(v) > 1]

    missing_total = sum(int(r.df[SENSOR_COLUMNS].isna().sum().sum()) for r in labeled)

    return {
        "labeled_runs": len(labeled),
        "anomaly_free_runs": sum(1 for r in runs if not r.has_labels),
        "total_labeled_rows": total_rows,
        "anomaly_rows": anomaly_rows,
        "anomaly_ratio": round(anomaly_rows / max(total_rows, 1), 4),
        "missing_sensor_values": missing_total,
        "duplicate_clusters": dup_clusters,
        "onset_min": min(onsets) if onsets else None,
        "onset_median": int(np.median(onsets)) if onsets else None,
        "onset_max": max(onsets) if onsets else None,
        "early_anomaly_runs": early_onsets,
    }


def split_runs_grouped(
    runs: list[RunRecord],
    train_frac: float = 0.60,
    val_frac: float = 0.20,
    seed: int = 42,
    exclude_early_anomalies: bool = True,
    calibration_rows: int = CALIBRATION_ROWS,
) -> dict[str, list[RunRecord]]:
    """Split labeled SKAB runs into train/val/test at the duplicate-group level.

    Stratifies approximately by SKAB category (valve1, valve2, other) while keeping
    every duplicate cluster on the same side of the split.
    """
    rng = np.random.default_rng(seed)
    eligible: list[RunRecord] = []
    excluded: list[RunRecord] = []

    for r in runs:
        if not r.has_labels:
            continue
        if exclude_early_anomalies:
            anom_idx = r.df.index[r.df["anomaly"] == 1]
            if len(anom_idx) > 0 and int(anom_idx[0]) < calibration_rows:
                excluded.append(r)
                continue
        eligible.append(r)

    # Group eligible runs by duplicate_group
    group_map: dict[str, list[RunRecord]] = {}
    for r in eligible:
        group_map.setdefault(r.duplicate_group, []).append(r)

    # Bucket groups by their dominant category for balanced distribution
    cat_groups: dict[str, list[str]] = {"valve1": [], "valve2": [], "other": []}
    for gid, members in sorted(group_map.items()):
        cat = members[0].category
        cat_groups.setdefault(cat, []).append(gid)

    splits: dict[str, list[RunRecord]] = {"train": [], "val": [], "test": [], "excluded": excluded}

    for cat in sorted(cat_groups.keys()):
        gids = list(cat_groups[cat])
        rng.shuffle(gids)
        n = len(gids)
        if n == 0:
            continue
        if n >= 3:
            n_val = max(1, round(n * val_frac))
            n_test = max(1, round(n * (1.0 - train_frac - val_frac)))
            n_train = max(1, n - n_val - n_test)
            # Re-adjust if rounding pushed sum past n
            while n_train + n_val + n_test > n:
                if n_train >= n_val and n_train >= n_test:
                    n_train -= 1
                elif n_val >= n_test:
                    n_val -= 1
                else:
                    n_test -= 1
        else:
            n_train, n_val, n_test = n, 0, 0

        for gid in gids[:n_train]:
            for r in group_map[gid]:
                r.split = "train"
                splits["train"].append(r)
        for gid in gids[n_train : n_train + n_val]:
            for r in group_map[gid]:
                r.split = "val"
                splits["val"].append(r)
        for gid in gids[n_train + n_val :]:
            for r in group_map[gid]:
                r.split = "test"
                splits["test"].append(r)

    for k in ("train", "val", "test"):
        splits[k] = sorted(splits[k], key=lambda r: r.run_id)
    return splits


def verify_no_split_leakage(splits: dict[str, list[RunRecord]]) -> None:
    """Raise ValueError if any run_id or duplicate_group appears in more than one split."""
    seen_ids: dict[str, str] = {}
    seen_groups: dict[str, str] = {}
    for split_name in ("train", "val", "test"):
        for r in splits[split_name]:
            if r.run_id in seen_ids:
                raise ValueError(f"Run leakage: {r.run_id} in {seen_ids[r.run_id]} and {split_name}")
            if r.duplicate_group in seen_groups and seen_groups[r.duplicate_group] != split_name:
                raise ValueError(
                    f"Duplicate-group leakage: {r.duplicate_group} in "
                    f"{seen_groups[r.duplicate_group]} and {split_name}"
                )
            seen_ids[r.run_id] = split_name
            seen_groups[r.duplicate_group] = split_name
