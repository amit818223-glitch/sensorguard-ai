# SensorGuard AI 🛡️

**Intelligent Multivariate Sensor Fault Detection, Attribution & Diagnosis**

SensorGuard AI is an end-to-end machine learning system built on the real-world **[Skoltech Anomaly Benchmark (SKAB)](https://github.com/waico/SKAB)** water-circulation testbed (34 labeled experiments, 8 industrial sensors at 1 Hz). Instead of stopping at a toy `0/1` anomaly score, it pairs **leakage-free time-series ML** with **per-sensor blame attribution**, **7-class fault-signature diagnosis**, **SHAP explanations**, a **FastAPI scoring service**, and an **interactive Fault Lab dashboard**.

---

## Why This Project Stands Out

Most student sensor-anomaly repos split rows randomly, leak timestamps, or train on tiny hardcoded arrays. SensorGuard AI enforces production-grade ML hygiene:

1. **Real Benchmark Data (Not Toy Data):** Automated downloader (`scripts/download_skab.py`) fetches all 35 SKAB CSV files and records SHA-256 checksums in `manifest.json` (raw GPL-3.0 data is excluded from git).
2. **Duplicate-Cluster-Aware Grouped Split:** Union-find hashing detects 3 overlapping experiment clusters (`other/10–11`, `other/12–13`, `other/2–4`) and locks every cluster inside a single split. Run `other/2` (fault starts at row 104, before the 200-row calibration window) is excluded.
3. **Strict Causality & Zero Protocol Leakage:** All rolling, EWM, delta, slope, and flatline features use backward windows only. Timestamps, row indices, and elapsed time are explicitly forbidden and guarded by unit tests.
4. **Per-Run Baseline Calibration:** Sensors span 4 orders of magnitude (e.g., Voltage ~230 V vs. Accelerometer ~0.03 RMS). Every run is normalized robustly using *only* its healthy initial prefix.
5. **Point-Level + Industrial Event-Level Metrics:** Evaluates PR-AUC, ROC-AUC, and F1 alongside **event detection rate**, **median detection delay (s)**, and **debounced false alarms per hour**.

---

## Architecture

```mermaid
flowchart LR
    A["SKAB 1 Hz Telemetry<br/>(8 physical sensors)"] --> B["Per-Run Baseline<br/>Calibration (first 200 rows)"]
    B --> C["Causal Feature Engine<br/>(rolling stats, EWM gaps,<br/>physics cross-sensor diffs)"]
    C --> D["Anomaly Detectors<br/>(Z-Score · Isolation Forest · LightGBM)"]
    D --> E["Sensor Attribution<br/>(% share across 8 channels)"]
    E --> F["7-Class Fault Classifier<br/>(healthy · spike · drift · stuck_at<br/>bias · noise · dropout)"]
    D --> G["SHAP TreeExplainer<br/>+ Maintenance Action"]
    F --> H["FastAPI (/analyze) &<br/>Streamlit Fault Lab UI"]
    G --> H
```

---

## Held-Out Test Results (7 Unseen SKAB Experiments)

Thresholds are tuned strictly on the **validation split** (7 runs), never on test.

### 1. Multivariate Anomaly Detection Benchmark

| Model | Threshold | PR-AUC | ROC-AUC | F1 | Precision | Recall | Event Detection | Median Delay | False Alarms / hr |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Rolling Z-Score (Baseline) | 0.4545 | 0.6606 | 0.7089 | 0.6617 | 0.5176 | 0.9170 | 100% (7/7) | 0.0 s | 87.41 |
| Isolation Forest (Unsupervised) | 0.1270 | 0.6102 | 0.7036 | 0.6511 | 0.5069 | 0.9101 | 100% (7/7) | 0.0 s | 97.86 |
| **LightGBM (Supervised Causal)** | **0.2075** | **0.8274** | **0.8118** | **0.7506** | **0.7210** | **0.7827** | **100% (7/7)** | **4.0 s** | **36.10** |

> **Key takeaway:** Moving from the statistical baseline to causal LightGBM with cross-sensor features lifts **PR-AUC by +0.167** and cuts **false alarms/hour by 59%** (87.4 → 36.1) while still catching **100% of held-out fault events** at a 4 s median delay.

*(Note: Z-Score and Isolation Forest show 0.0 s median delay largely because their elevated false-alarm rates trigger frequently around onset — illustrating the real precision vs. latency trade-off in plant monitoring.)*

### 2. 7-Class Fault-Type Diagnosis (`Macro F1 = 0.9032`)

Because SKAB labels *when* an anomaly occurs rather than *which sensor failure mode*, the diagnostician trains on calibrated physical fault signatures injected into real healthy SKAB segments and evaluates strictly on **held-out test runs** (5,851 samples):

| Fault Class | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| `healthy` | 0.8212 | 0.8802 | 0.8497 | 960 |
| `spike` | 0.7485 | 0.9173 | 0.8243 | 133 |
| `drift` | 0.8651 | 0.8083 | 0.8357 | 944 |
| `stuck_at` | 0.9849 | 0.9610 | 0.9728 | 948 |
| `bias` | 0.8697 | 0.8898 | 0.8797 | 953 |
| `noise` | 0.9793 | 0.9425 | 0.9606 | 956 |
| `dropout` | 1.0000 | 1.0000 | 1.0000 | 957 |

### 3. Top Physical Features Learned by LightGBM

Top drivers confirm physics-based learning (zero timestamp shortcuts):
`sys__abs_z_l2_ma15`, `Accelerometer1RMS__long_std`, `Temperature__long_mean`, `Volume_Flow_RateRMS__long_mean`, `Volume_Flow_RateRMS__long_std`, `Thermocouple__long_mean`, `sys__abs_z_max`, `phys__temp_gap_ma15`, and `phys__temp_gap_abs_z`.

---

## Project Structure

```text
sensorguard-ai/
├── scripts/
│   ├── download_skab.py      # Downloads SKAB CSVs + SHA-256 manifest
│   └── train.py              # Grouped CV, benchmarking, fault classifier & artifact export
├── src/sensorguard/
│   ├── data.py               # SKAB loader, duplicate-cluster union-find, grouped split
│   ├── features.py           # Per-run calibration + strictly causal & physics features
│   ├── fault_injector.py     # Calibrated spike/drift/stuck_at/bias/noise/dropout injectors
│   ├── models.py             # RollingZScore, IsolationForest, LightGBM, FaultTypeClassifier
│   ├── evaluate.py           # Point metrics + debounced event-level delay/false-alarm metrics
│   └── explain.py            # Per-sensor attribution, SHAP wrapper, maintenance guidance
├── api/main.py               # FastAPI service (/health, /metrics, /runs, /analyze)
├── app/dashboard.py          # Interactive Streamlit Fault Lab dashboard
├── tests/test_sensorguard.py # Causality, leakage, injector, event-metric & API tests
├── reports/                  # Reproducible metrics.json, split_manifest.json, comparison CSV
├── Dockerfile
└── .github/workflows/ci.yml  # Ruff lint + pytest CI
```

---

## Quickstart

```bash
# 1. Create virtual environment and install
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e . --no-deps

# 2. Download real SKAB dataset (35 CSVs, ~4 MB, SHA-256 verified)
python scripts/download_skab.py

# 3. Train, benchmark, and export model bundle + reports
python scripts/train.py

# 4. Run tests and linter
ruff check src scripts api app tests
pytest -v

# 5. Launch interactive Fault Lab dashboard
streamlit run app/dashboard.py

# 6. Or launch the FastAPI inference service
uvicorn api.main:app --reload --port 8000
```

Interactive API docs will be available at `/docs` once the server is running.

### Docker

```bash
docker build -t sensorguard-ai .
docker run -p 8000:8000 sensorguard-ai
# For the Streamlit UI instead:
docker run -p 8501:8501 sensorguard-ai streamlit run app/dashboard.py --server.address 0.0.0.0
```

---

## Dataset Attribution & Limitations

- **Dataset:** Katser, I. D. & Kozitsin, V. O. (2020), *Skoltech Anomaly Benchmark (SKAB)*, https://github.com/waico/SKAB (GPL-3.0). Raw CSVs are downloaded locally and not redistributed in this repository.
- **Honest limitations:** SKAB comes from a single laboratory water-circulation rig (34 labeled runs, 7 in the held-out test set), so reported metrics reflect this controlled rig rather than arbitrary industrial plants. The 7-class fault classifier uses calibrated synthetic fault signatures overlaid on real healthy SKAB recordings.

## Roadmap

- [ ] Add PyTorch 1D-Conv Autoencoder baseline + ONNX export
- [ ] Add rolling drift monitoring report for incoming telemetry
- [ ] Deploy live Streamlit Cloud / Hugging Face Spaces demo + walkthrough GIF
