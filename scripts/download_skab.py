"""Download the Skoltech Anomaly Benchmark (SKAB) dataset from GitHub.

SKAB is published under GPL-3.0 by Skoltech (https://github.com/waico/SKAB).
Rather than committing raw data to git, this script downloads all 35 CSV files
to ``data/raw/skab/`` and records SHA-256 checksums in ``manifest.json``.
"""

from __future__ import annotations

import hashlib
import json
import sys
import urllib.request
from pathlib import Path

BASE_RAW_URL = "https://raw.githubusercontent.com/waico/SKAB/master/data"

SKAB_FILES: dict[str, list[str]] = {
    "valve1": [f"{i}.csv" for i in range(16)],
    "valve2": [f"{i}.csv" for i in range(4)],
    "other": [f"{i}.csv" for i in range(1, 15)],
    "anomaly-free": ["anomaly-free.csv"],
}


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def download_skab(output_dir: Path = Path("data/raw/skab"), force: bool = False) -> dict:
    """Download all SKAB CSVs and return manifest metadata."""
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = output_dir / "manifest.json"
    manifest: dict[str, dict[str, object]] = {}

    if manifest_path.exists() and not force:
        existing = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest = existing.get("files", {})

    downloaded = 0
    skipped = 0

    for folder, filenames in SKAB_FILES.items():
        subdir = output_dir / folder
        subdir.mkdir(parents=True, exist_ok=True)
        for fname in filenames:
            rel_key = f"{folder}/{fname}"
            dest = subdir / fname
            if dest.exists() and not force and rel_key in manifest:
                skipped += 1
                continue

            url = f"{BASE_RAW_URL}/{rel_key}"
            req = urllib.request.Request(url, headers={"User-Agent": "sensorguard-ai/0.1"})
            with urllib.request.urlopen(req, timeout=30) as resp:
                content = resp.read()
            dest.write_bytes(content)
            manifest[rel_key] = {
                "size_bytes": len(content),
                "sha256": sha256_bytes(content),
                "url": url,
            }
            downloaded += 1

    payload = {
        "source": "https://github.com/waico/SKAB",
        "license": "GPL-3.0",
        "file_count": len(manifest),
        "files": dict(sorted(manifest.items())),
    }
    manifest_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"SKAB ready at {output_dir} (downloaded={downloaded}, skipped={skipped}, total={len(manifest)})")
    return payload


if __name__ == "__main__":
    force_flag = "--force" in sys.argv
    root = Path(__file__).resolve().parent.parent
    download_skab(root / "data" / "raw" / "skab", force=force_flag)
