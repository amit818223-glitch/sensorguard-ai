"""Interactive Streamlit dashboard for SensorGuard AI."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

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

st.set_page_config(
    page_title="SensorGuard AI — Fault Detection & Diagnosis",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

BUNDLE_PATH = ROOT / "artifacts" / "bundle.joblib"
METRICS_PATH = ROOT / "reports" / "metrics.json"
COMP_PATH = ROOT / "reports" / "model_comparison.csv"


@st.cache_resource
def load_bundle() -> DetectorBundle:
    return DetectorBundle.load(BUNDLE_PATH)


@st.cache_data
def load_runs_cached():
    return load_skab_runs(DEFAULT_DATA_DIR, include_anomaly_free=True)


@st.cache_data
def load_metrics_cached() -> dict:
    return json.loads(METRICS_PATH.read_text(encoding="utf-8"))


st.markdown(
    """
    <style>
    .stApp {
        background: #0b1220;
        color: #e5e7eb;
    }
    [data-testid="stAppViewContainer"] > .main {
        background: #0b1220;
    }
    [data-testid="stHeader"] {
        background: rgba(11, 18, 32, 0.92);
    }
    .block-container {
        max-width: 100% !important;
        width: 100% !important;
        padding: 1.8rem 2.4rem 3rem 2.4rem !important;
    }
    [data-testid="stSidebar"] {
        background: #101b2d;
        border-right: 1px solid #26364d;
    }
    [data-testid="stSidebar"] > div {
        padding-top: 1.5rem;
    }
    h1 {
        color: #f8fafc !important;
        font-size: 2.15rem !important;
        font-weight: 800 !important;
        letter-spacing: -0.04em;
    }
    h2, h3 {
        color: #e2e8f0 !important;
        font-weight: 700 !important;
    }
    p, label, [data-testid="stMarkdownContainer"] {
        color: #cbd5e1;
    }
    [data-testid="stMetric"] {
        background: linear-gradient(145deg, #17263b, #111c2e);
        border: 1px solid #2b405b;
        border-radius: 16px;
        padding: 1.15rem 1.25rem;
        min-height: 125px;
        box-shadow: 0 10px 25px rgba(0,0,0,.12);
    }
    [data-testid="stMetricLabel"] {
        color: #9fb0c5 !important;
        font-size: .85rem !important;
        font-weight: 600 !important;
    }
    [data-testid="stMetricValue"] {
        color: #38bdf8 !important;
        font-size: 1.85rem !important;
        font-weight: 800 !important;
    }
    [data-testid="stMetricDelta"] {
        font-size: .78rem !important;
    }
    [data-testid="stDataFrame"] {
        border: 1px solid #2b405b;
        border-radius: 12px;
        overflow: hidden;
    }
    [data-testid="stPlotlyChart"] {
        background: #111c2e;
        border: 1px solid #26364d;
        border-radius: 16px;
        padding: .6rem;
        margin-bottom: 1rem;
    }
    .sg-banner {
        padding: 1.1rem 1.35rem;
        border-radius: 14px;
        margin: .5rem 0 1.4rem 0;
        border: 1px solid rgba(148,163,184,.2);
        line-height: 1.7;
        color: #f8fafc;
    }
    .sg-normal {
        background: linear-gradient(110deg, #10352e, #132b2c);
        border-left: 5px solid #10b981;
    }
    .sg-warning {
        background: linear-gradient(110deg, #382b12, #2a241b);
        border-left: 5px solid #f59e0b;
    }
    .sg-critical {
        background: linear-gradient(110deg, #3b1c26, #2b1b29);
        border-left: 5px solid #ef4444;
    }
    .sg-section {
        background: #111c2e;
        border: 1px solid #26364d;
        border-radius: 15px;
        padding: 1rem 1.2rem;
        margin: .6rem 0 1rem 0;
    }
    .sg-eyebrow {
        color: #38bdf8;
        font-size: .72rem;
        font-weight: 800;
        text-transform: uppercase;
        letter-spacing: .13em;
        margin-bottom: .35rem;
    }
    .sg-subtitle {
        color: #94a3b8;
        font-size: .92rem;
        margin-top: -.6rem;
        margin-bottom: 1.2rem;
    }
    div.stButton > button {
        background: #0284c7;
        color: white;
        border: 1px solid #0ea5e9;
        border-radius: 9px;
        font-weight: 700;
    }
    div.stButton > button:hover {
        background: #0369a1;
        color: white;
        border-color: #38bdf8;
    }
    [data-baseweb="select"] > div {
        background: #17263b;
        border-color: #334155;
    }
    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] {
        color: #dbeafe;
    }
    hr {
        border-color: #293b53;
    }
    @media (max-width: 900px) {
        .block-container {
            padding: 1rem !important;
        }
        h1 {
            font-size: 1.55rem !important;
        }
    }
    </style>
    """,
    unsafe_allow_html=True,
)

if not BUNDLE_PATH.exists() or not METRICS_PATH.exists():
    st.error("Trained model bundle not found. Run `python scripts/train.py` first.")
    st.stop()

bundle = load_bundle()
runs = load_runs_cached()
metrics = load_metrics_cached()
test_runs = set(bundle.metadata.get("test_runs", []))

st.markdown(
    """
    <div class="sg-eyebrow">Industrial Intelligence Platform</div>
    <h1>🛡️ SensorGuard AI</h1>
    <div class="sg-subtitle">
        Intelligent sensor monitoring, anomaly detection and fault diagnosis
        &nbsp;·&nbsp; Powered by the SKAB industrial testbed
    </div>
    """,
    unsafe_allow_html=True,
)

# Sidebar controls
st.sidebar.header("Control Panel")
run_labels = []
run_lookup = {}
for r in runs:
    tag = " [HELD-OUT TEST]" if r.run_id in test_runs else (" [HEALTHY REF]" if not r.has_labels else "")
    label = f"{r.run_id}{tag}"
    run_labels.append(label)
    run_lookup[label] = r

default_idx = next((i for i, lbl in enumerate(run_labels) if "HELD-OUT TEST" in lbl), 0)
selected_label = st.sidebar.selectbox("Select SKAB Experiment", run_labels, index=default_idx)
selected_run = run_lookup[selected_label]

model_choice = st.sidebar.selectbox(
    "Detection Model",
    [("lgbm", "LightGBM (Supervised Causal)"), ("isoforest", "Isolation Forest (Unsupervised)"), ("zscore", "Rolling Z-Score (Baseline)")],
    format_func=lambda x: x[1],
)[0]

st.sidebar.divider()
st.sidebar.subheader("⚡ Interactive Fault Lab")
st.sidebar.caption("Break a real sensor to watch SensorGuard AI catch & diagnose it live.")
fault_type = st.sidebar.selectbox("Inject Fault Type", FAULT_CLASSES, index=0)
target_channel = st.sidebar.selectbox("Target Sensor", SENSOR_COLUMNS, index=3)

max_len = len(selected_run.df)
default_start = min(max(CALIBRATION_ROWS + 60, 220), max(max_len - 120, CALIBRATION_ROWS + 10))
inject_start = st.sidebar.slider("Fault Onset (sample #)", min_value=CALIBRATION_ROWS + 5, max_value=max(CALIBRATION_ROWS + 20, max_len - 40), value=default_start)
inject_duration = st.sidebar.slider("Duration (seconds)", min_value=20, max_value=min(250, max(40, max_len - inject_start)), value=min(80, max(20, max_len - inject_start - 1)))
severity = st.sidebar.slider("Severity Multiplier", min_value=0.5, max_value=2.5, value=1.25, step=0.05)

# Run inference
work_df = selected_run.df[SENSOR_COLUMNS].astype(float).reset_index(drop=True)
orig_df = work_df.copy()
fault_mask = np.zeros(len(work_df), dtype=int)
if fault_type != "healthy":
    work_df, fault_mask = inject_fault(
        work_df,
        channel=target_channel,
        fault_type=fault_type,
        start_idx=inject_start,
        duration=inject_duration,
        severity=severity,
        seed=42,
        baseline_rows=CALIBRATION_ROWS,
    )

baseline = compute_baseline_stats(work_df, calibration_rows=CALIBRATION_ROWS)
X_feats = build_features(work_df, baseline=baseline, calibration_rows=CALIBRATION_ROWS)

if model_choice == "lgbm":
    scores = bundle.lgbm.score(X_feats)
elif model_choice == "isoforest":
    scores = bundle.isoforest.score(X_feats)
else:
    scores = bundle.zscore.score(X_feats)

threshold = float(bundle.thresholds[model_choice])
true_anom = selected_run.df["anomaly"].to_numpy(dtype=int) if selected_run.has_labels else np.zeros(len(work_df), dtype=int)
combined_anom = np.clip(true_anom + fault_mask, 0, 1)

# Pick inspection index: peak inside injected window if injected, otherwise peak post-calibration
if fault_type != "healthy" and fault_mask.sum() > 0:
    active_idx = np.where(fault_mask == 1)[0]
    default_inspect = int(active_idx[min(len(active_idx) // 2, len(active_idx) - 1)])
else:
    post_scores = scores[CALIBRATION_ROWS:] if len(scores) > CALIBRATION_ROWS else scores
    default_inspect = int(np.argmax(post_scores)) + (CALIBRATION_ROWS if len(scores) > CALIBRATION_ROWS else 0)

inspect_idx = st.sidebar.slider("Inspect Timestamp (sample #)", 0, len(work_df) - 1, default_inspect)

st.sidebar.divider()
st.sidebar.subheader("Workspace")
page = st.sidebar.radio(
    "Navigate",
    ["Live Monitoring", "Model Performance", "Fault Diagnosis"],
    label_visibility="collapsed",
)


attribution = attribute_sensors(X_feats, row_idx=inspect_idx)
top_sensor = str(attribution[0]["sensor"])
sig_df = build_channel_signature_features(work_df, top_sensor, baseline)
pred_fault, fault_probs = bundle.fault_clf.predict_label(sig_df.iloc[[inspect_idx]])

latest_vals = {c: float(work_df.iloc[inspect_idx][c]) for c in SENSOR_COLUMNS}
alert = build_alert_summary(
    anomaly_prob=float(scores[inspect_idx]),
    threshold=threshold,
    top_sensor=top_sensor,
    fault_type=pred_fault,
    baseline=baseline,
    latest_values=latest_vals,
)

# Compute quick detection delay for injected fault or labeled onset
delay_text = "—"
onset_candidates = np.where(fault_mask == 1)[0] if fault_mask.sum() > 0 else np.where(true_anom == 1)[0]
if len(onset_candidates) > 0:
    first_onset = int(onset_candidates[0])
    hits = np.where(scores[first_onset:] >= threshold)[0]
    delay_text = f"{int(hits[0])} s" if len(hits) > 0 else "Missed"

if page == "Live Monitoring":
    st.markdown("## Live monitoring")
    st.caption("Current experiment telemetry, anomaly risk and sensor-level evidence.")
    sev = alert["severity"]
    banner_cls = "sg-critical" if sev == "critical" else ("sg-warning" if sev == "warning" else "sg-normal")
    st.markdown(
        f"""
        <div class="sg-banner {banner_cls}">
            <strong>{alert['fault_title']}</strong> &nbsp;·&nbsp; {alert['message']}<br/>
            <span style="opacity:0.85;">Recommended Action: {alert['recommended_action']}</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Risk Score", f"{alert['anomaly_score']:.3f}", f"Threshold: {threshold:.3f}")
    k2.metric("Primary Suspect", alert["primary_sensor"] if alert["is_anomaly"] else "None", f"{attribution[0]['contribution_pct']}% share")
    diag_label = alert['fault_type'].replace('_', ' ').title()
    diag_sub = 'Coupled sensors' if alert['fault_type'] == 'process_anomaly' else f'{max(fault_probs.values()):.0%} conf.'
    k3.metric('Diagnosed Fault', diag_label, diag_sub)
    k4.metric("Detection Delay", delay_text, f"Inspect t={inspect_idx}")

    # Plot selected sensor + risk curve
    plot_sensor = st.selectbox("Sensor Waveform to Display", SENSOR_COLUMNS, index=SENSOR_COLUMNS.index(target_channel if fault_type != "healthy" else top_sensor))
    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.08,
        row_heights=[0.56, 0.44],
        subplot_titles=(f"{plot_sensor} Reading (Healthy vs. Observed)", f"Anomaly Risk Score — {model_choice.upper()}"),
    )

    t_axis = np.arange(len(work_df))
    if fault_type != "healthy" and plot_sensor == target_channel:
        fig.add_trace(
            go.Scatter(x=t_axis, y=orig_df[plot_sensor], name="Original (Healthy)", line=dict(color="#64748b", width=1.2, dash="dot")),
            row=1, col=1,
        )
    fig.add_trace(
        go.Scatter(x=t_axis, y=work_df[plot_sensor], name="Observed Signal", line=dict(color="#0ea5e9", width=1.8)),
        row=1, col=1,
    )
    fig.add_trace(
        go.Scatter(x=t_axis, y=scores, name="Anomaly Score", line=dict(color="#f97316", width=1.8), fill="tozeroy", fillcolor="rgba(249,115,22,0.12)"),
        row=2, col=1,
    )
    fig.add_hline(y=threshold, line_dash="dash", line_color="#ef4444", annotation_text="Threshold", row=2, col=1)
    fig.add_vrect(x0=0, x1=CALIBRATION_ROWS, fillcolor="rgba(16,185,129,0.08)", line_width=0, annotation_text="Calibration", annotation_position="top left", row=1, col=1)

    if true_anom.sum() > 0:
        idx_true = np.where(true_anom == 1)[0]
        fig.add_vrect(x0=int(idx_true[0]), x1=int(idx_true[-1]), fillcolor="rgba(239,68,68,0.10)", line_width=0, annotation_text="Labeled Anomaly", row=1, col=1)
        fig.add_vrect(x0=int(idx_true[0]), x1=int(idx_true[-1]), fillcolor="rgba(239,68,68,0.10)", line_width=0, row=2, col=1)
    if fault_mask.sum() > 0:
        idx_inj = np.where(fault_mask == 1)[0]
        fig.add_vrect(x0=int(idx_inj[0]), x1=int(idx_inj[-1]), fillcolor="rgba(168,85,247,0.14)", line_width=0, annotation_text=f"Injected: {fault_type}", row=1, col=1)
        fig.add_vrect(x0=int(idx_inj[0]), x1=int(idx_inj[-1]), fillcolor="rgba(168,85,247,0.14)", line_width=0, row=2, col=1)

    fig.add_vline(x=inspect_idx, line_color="#22c55e", line_width=1.5, line_dash="dot")
    fig.update_layout(height=560, paper_bgcolor="#111c2e", plot_bgcolor="#111c2e", font=dict(color="#cbd5e1"), margin=dict(l=25, r=25, t=55, b=25), legend=dict(orientation="h", y=1.10), hovermode="x unified")
    st.plotly_chart(fig, width="stretch")

    c_left, c_right = st.columns(2)
    with c_left:
        st.subheader("Per-Sensor Attribution (%)")
        attr_df = pd.DataFrame(attribution)
        fig_attr = px.bar(
            attr_df.sort_values("contribution_pct"),
            x="contribution_pct",
            y="sensor",
            orientation="h",
            text="contribution_pct",
            color="contribution_pct",
            color_continuous_scale="OrRd",
            labels={"contribution_pct": "Contribution %", "sensor": ""},
        )
        fig_attr.update_layout(height=360, paper_bgcolor="#111c2e", plot_bgcolor="#111c2e", font=dict(color="#cbd5e1"), showlegend=False, coloraxis_showscale=False, margin=dict(l=15, r=15, t=20, b=20))
        st.plotly_chart(fig_attr, width="stretch")

    with c_right:
        st.subheader("Fault-Signature Probabilities")
        prob_df = pd.DataFrame([{"fault": k, "probability": v} for k, v in fault_probs.items()]).sort_values("probability")
        fig_prob = px.bar(
            prob_df,
            x="probability",
            y="fault",
            orientation="h",
            color="probability",
            color_continuous_scale="Blues",
            labels={"probability": "Probability", "fault": ""},
        )
        fig_prob.update_layout(height=360, paper_bgcolor="#111c2e", plot_bgcolor="#111c2e", font=dict(color="#cbd5e1"), showlegend=False, coloraxis_showscale=False, margin=dict(l=15, r=15, t=20, b=20), xaxis_range=[0, 1])
        st.plotly_chart(fig_prob, width="stretch")

    if model_choice == "lgbm" and bundle.lgbm.model is not None:
        st.subheader(f"SHAP Feature Drivers at t={inspect_idx}")
        shap_rows = explain_lgbm_row(bundle.lgbm.model, X_feats.iloc[[inspect_idx]], top_k=8)
        st.dataframe(pd.DataFrame(shap_rows), width="stretch", hide_index=True)

elif page == "Model Performance":
    st.markdown("## Model performance")
    st.caption("Held-out experiment evaluation and data-quality audit.")
    st.subheader("Held-Out Test Set Benchmark (Grouped Experiment Split)")
    comp_df = pd.read_csv(COMP_PATH)
    st.dataframe(comp_df, width="stretch", hide_index=True)

    melt_df = comp_df.melt(
        id_vars="model",
        value_vars=["pr_auc", "roc_auc", "f1", "precision", "recall", "event_detection_rate"],
        var_name="metric",
        value_name="score",
    )
    fig_m = px.bar(melt_df, x="metric", y="score", color="model", barmode="group", text_auto=".2f")
    fig_m.update_layout(height=460, paper_bgcolor="#111c2e", plot_bgcolor="#111c2e", font=dict(color="#cbd5e1"), yaxis_range=[0, 1.08], legend=dict(orientation="h", y=1.12))
    st.plotly_chart(fig_m, width="stretch")

    audit = metrics["audit"]
    st.subheader("Data Hygiene & Leakage Prevention Audit")
    a1, a2, a3, a4 = st.columns(4)
    a1.metric("Labeled Experiments", audit["labeled_runs"], f"+{audit['anomaly_free_runs']} anomaly-free")
    a2.metric("Total Sensor Rows", f"{audit['total_labeled_rows']:,}", f"{audit['anomaly_ratio']:.1%} anomalous")
    a3.metric("Duplicate Clusters Caught", len(audit["duplicate_clusters"]), "Kept in same split")
    a4.metric("Missing Sensor Values", audit["missing_sensor_values"], "0 timestamps used")
    st.info(
        f"**Why this evaluation is honest:** Splits operate on entire experiments with duplicate-row "
        f"clusters merged (`{audit['duplicate_clusters']}`). Run `other/2` (anomaly onset row 104 < 200 calibration) "
        f"is excluded. No row index, elapsed time, or timestamp feature ever enters any model."
    )

elif page == "Fault Diagnosis":
    st.markdown("## Fault diagnosis")
    st.caption("Understand fault signatures, classifier performance and feature importance.")
    fd = metrics["fault_diagnosis"]
    st.subheader(f"7-Class Fault-Type Classifier · Macro F1 = {fd['macro_f1']:.4f}")
    st.caption(
        f"Trained on {fd['train_samples']:,} injected-fault samples built on real healthy SKAB signals; "
        f"evaluated on {fd['test_samples']:,} samples from strictly held-out runs."
    )

    cm = np.asarray(fd["confusion_matrix"])
    fig_cm = px.imshow(
        cm,
        x=fd["classes"],
        y=fd["classes"],
        text_auto=True,
        color_continuous_scale="Blues",
        labels=dict(x="Predicted Fault", y="True Fault", color="Count"),
    )
    fig_cm.update_layout(height=420, margin=dict(l=20, r=20, t=20, b=20))
    st.plotly_chart(fig_cm, width="stretch")

    per_cls = pd.DataFrame([{"fault_type": k, **v} for k, v in fd["per_class"].items()])
    st.dataframe(per_cls, width="stretch", hide_index=True)

    st.subheader("Top LightGBM Feature Importances (Anomaly Detector)")
    imp_df = pd.DataFrame(metrics["top_lgbm_features"]).sort_values("importance")
    fig_imp = px.bar(imp_df, x="importance", y="feature", orientation="h", color="importance", color_continuous_scale="Viridis")
    fig_imp.update_layout(height=400, coloraxis_showscale=False)
    st.plotly_chart(fig_imp, width="stretch")



