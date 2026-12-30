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
    :root { --bg:#080f1d; --panel:#111d30; --panel2:#16253b; --line:#263a55; --muted:#91a4bd; --cyan:#38bdf8; }
    .stApp, [data-testid="stAppViewContainer"] { background:var(--bg); color:#e8eef7; }
    [data-testid="stHeader"] { background:rgba(8,15,29,.96); }
    .block-container { max-width:100% !important; padding:1.5rem 2.2rem 3rem !important; }
    [data-testid="stSidebar"] { background:#0e192a; border-right:1px solid var(--line); }
    [data-testid="stSidebar"] > div { padding-top:1.1rem; }
    [data-testid="stSidebar"] h1,[data-testid="stSidebar"] h2,[data-testid="stSidebar"] h3 { color:#f8fafc !important; }
    h1 { color:#f8fafc !important; font-size:2.25rem !important; font-weight:850 !important; letter-spacing:-.045em; }
    h2 { color:#f8fafc !important; font-size:1.55rem !important; font-weight:750 !important; }
    h3 { color:#dce8f7 !important; font-size:1.05rem !important; font-weight:700 !important; }
    p, label, [data-testid="stMarkdownContainer"] { color:#c4d1e1; }
    .sg-hero { background:radial-gradient(circle at 85% 10%,rgba(14,165,233,.20),transparent 32%),linear-gradient(120deg,#14243a,#0e192b 65%); border:1px solid #29415e; border-radius:20px; padding:1.55rem 1.7rem; margin:.15rem 0 1.3rem; }
    .sg-eyebrow { color:#38bdf8; text-transform:uppercase; letter-spacing:.16em; font-size:.68rem; font-weight:850; margin-bottom:.45rem; }
    .sg-hero-title { color:#f8fafc; font-size:2rem; line-height:1.15; font-weight:850; letter-spacing:-.04em; }
    .sg-hero-sub { color:#9fb2c9; font-size:.91rem; margin-top:.55rem; }
    .sg-status { display:inline-block; padding:.28rem .65rem; border-radius:999px; font-size:.7rem; font-weight:800; letter-spacing:.04em; background:#103b34; color:#6ee7b7; border:1px solid #176b59; margin-top:.85rem; }
    [data-testid="stMetric"] { background:linear-gradient(145deg,#172940,#101d30); border:1px solid #2b4361; border-radius:16px; padding:1.1rem 1.15rem; min-height:126px; box-shadow:0 12px 28px rgba(0,0,0,.13); }
    [data-testid="stMetricLabel"] { color:#9fb2c9 !important; font-size:.78rem !important; font-weight:700 !important; }
    [data-testid="stMetricValue"] { color:#f1f7ff !important; font-size:1.7rem !important; font-weight:850 !important; }
    [data-testid="stMetricDelta"] { font-size:.73rem !important; }
    [data-testid="stPlotlyChart"] { background:#101c2e; border:1px solid #263b56; border-radius:16px; padding:.5rem; margin:.25rem 0 1rem; }
    [data-testid="stDataFrame"] { background:#101c2e; border:1px solid #263b56; border-radius:12px; overflow:hidden; }
    .sg-banner { padding:1.05rem 1.3rem; border-radius:14px; margin:.25rem 0 1.2rem; border:1px solid rgba(148,163,184,.2); line-height:1.65; color:#f8fafc; }
    .sg-normal { background:linear-gradient(110deg,#10382f,#122b2b); border-left:5px solid #10b981; }
    .sg-warning { background:linear-gradient(110deg,#3a2b12,#2b2418); border-left:5px solid #f59e0b; }
    .sg-critical { background:linear-gradient(110deg,#3b1b27,#2a1a29); border-left:5px solid #ef4444; }
    .sg-section { background:#101c2e; border:1px solid #263b56; border-radius:15px; padding:.9rem 1.1rem; margin:.4rem 0 1rem; }
    .sg-section-label { color:#38bdf8; font-size:.68rem; font-weight:850; letter-spacing:.13em; text-transform:uppercase; }
    .sg-muted { color:#91a4bd; font-size:.83rem; }
    .stButton > button { background:#087db5; color:#fff; border:1px solid #159bd5; border-radius:9px; font-weight:750; }
    .stButton > button:hover { background:#0369a1; color:#fff; border-color:#38bdf8; }
    [data-baseweb="select"] > div { background:#17263b; border-color:#334a66; }
    [data-testid="stRadio"] label { color:#d8e5f4; }
    hr { border-color:#263b56; }
    @media(max-width:900px) { .block-container { padding:1rem !important; } .sg-hero-title { font-size:1.55rem; } h1 { font-size:1.65rem !important; } }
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
    <div class="sg-hero">
      <div class="sg-eyebrow">Industrial intelligence · condition monitoring</div>
      <div class="sg-hero-title">🛡️ SensorGuard AI</div>
      <div class="sg-hero-sub">Intelligent sensor monitoring, anomaly detection and explainable fault diagnosis.</div>
      <span class="sg-status">● MODEL ONLINE &nbsp;·&nbsp; SKAB DATASET</span>
    </div>
    """, unsafe_allow_html=True
)

# Sidebar controls
st.sidebar.markdown("## 🛡️ SensorGuard")
st.sidebar.caption("INDUSTRIAL MONITORING CONSOLE")
st.sidebar.divider()
st.sidebar.markdown("### Workspace")
page = st.sidebar.radio(
    "Workspace page",
    ["Live Overview", "Model Performance", "Fault Intelligence"],
    label_visibility="collapsed",
)
st.sidebar.divider()
st.sidebar.markdown("### Experiment Controls")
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

if page == "Live Overview":
    st.markdown("## Live overview")
    st.caption("Selected experiment telemetry, anomaly risk and sensor-level evidence.")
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

    st.markdown("### Sensor telemetry & anomaly timeline")
    st.caption("Observed sensor signal, injected or labeled fault windows, and model risk over the experiment.")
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
    fig.update_layout(
        height=590, paper_bgcolor="#101c2e", plot_bgcolor="#101c2e",
        font=dict(color="#c4d1e1", size=12), margin=dict(l=30, r=25, t=65, b=30),
        legend=dict(orientation="h", y=1.12), hovermode="x unified",
    )
    fig.update_xaxes(gridcolor="#263b56", zerolinecolor="#263b56")
    fig.update_yaxes(gridcolor="#263b56", zerolinecolor="#263b56")
    st.plotly_chart(fig, width="stretch")

    c_left, c_right = st.columns(2)
    with c_left:
        st.markdown("### Sensor contribution")
        st.caption("Which sensors contribute most to the current anomaly score.")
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
        fig_attr.update_layout(height=380, paper_bgcolor="#101c2e", plot_bgcolor="#101c2e", font=dict(color="#c4d1e1"), showlegend=False, coloraxis_showscale=False, margin=dict(l=15, r=15, t=20, b=20))
        st.plotly_chart(fig_attr, width="stretch")

    with c_right:
        st.markdown("### Fault signature probabilities")
        st.caption("Classifier confidence across candidate fault types.")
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
        fig_prob.update_layout(height=380, paper_bgcolor="#101c2e", plot_bgcolor="#101c2e", font=dict(color="#c4d1e1"), showlegend=False, coloraxis_showscale=False, margin=dict(l=15, r=15, t=20, b=20), xaxis_range=[0, 1])
        st.plotly_chart(fig_prob, width="stretch")

    if model_choice == "lgbm" and bundle.lgbm.model is not None:
        with st.expander(f"Explain this prediction · SHAP drivers at sample {inspect_idx}", expanded=True):
            shap_rows = explain_lgbm_row(bundle.lgbm.model, X_feats.iloc[[inspect_idx]], top_k=8)
            st.dataframe(pd.DataFrame(shap_rows), width="stretch", hide_index=True)

elif page == "Model Performance":
    st.markdown("## Model performance")
    st.caption("Held-out experiment benchmark and evaluation-quality checks.")
    st.markdown("### Held-out experiment benchmark")
    st.caption("Models are evaluated on complete experiments held out from training to reduce leakage.")
    comp_df = pd.read_csv(COMP_PATH)
    st.dataframe(comp_df, width="stretch", hide_index=True)

    melt_df = comp_df.melt(
        id_vars="model",
        value_vars=["pr_auc", "roc_auc", "f1", "precision", "recall", "event_detection_rate"],
        var_name="metric",
        value_name="score",
    )
    fig_m = px.bar(melt_df, x="metric", y="score", color="model", barmode="group", text_auto=".2f")
    fig_m.update_layout(height=470, paper_bgcolor="#101c2e", plot_bgcolor="#101c2e", font=dict(color="#c4d1e1"), yaxis_range=[0, 1.08], legend=dict(orientation="h", y=1.12))
    fig_m.update_xaxes(gridcolor="#263b56")
    fig_m.update_yaxes(gridcolor="#263b56")
    st.plotly_chart(fig_m, width="stretch")

    audit = metrics["audit"]
    with st.expander("Data quality & leakage-prevention audit", expanded=False):
        a1, a2, a3, a4 = st.columns(4)
        a1.metric("Labeled experiments", audit["labeled_runs"], f"+{audit['anomaly_free_runs']} anomaly-free")
        a2.metric("Sensor rows", f"{audit['total_labeled_rows']:,}", f"{audit['anomaly_ratio']:.1%} anomalous")
        a3.metric("Duplicate clusters", len(audit["duplicate_clusters"]), "Kept in same split")
        a4.metric("Missing sensor values", audit["missing_sensor_values"], "Across sensor columns")
        st.info(
            f"**Evaluation integrity:** Splits operate on complete experiments and duplicate-row clusters are merged "
            f"(`{audit['duplicate_clusters']}`). Run `other/2` is excluded because its anomaly begins before the "
            f"calibration window. No row index, elapsed time, or timestamp feature enters any model."
        )

elif page == "Fault Intelligence":
    st.markdown("## Fault intelligence")
    st.caption("Fault classification quality, confusion patterns and model drivers.")
    fd = metrics["fault_diagnosis"]
    st.markdown(f"### 7-class fault classifier · Macro F1 {fd['macro_f1']:.4f}")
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
    fig_cm.update_layout(height=520, paper_bgcolor="#101c2e", plot_bgcolor="#101c2e", font=dict(color="#c4d1e1"), margin=dict(l=25, r=25, t=25, b=25))
    st.plotly_chart(fig_cm, width="stretch")

    per_cls = pd.DataFrame([{"fault_type": k, **v} for k, v in fd["per_class"].items()])
    st.dataframe(per_cls, width="stretch", hide_index=True)

    st.subheader("Top LightGBM Feature Importances (Anomaly Detector)")
    imp_df = pd.DataFrame(metrics["top_lgbm_features"]).sort_values("importance")
    fig_imp = px.bar(imp_df, x="importance", y="feature", orientation="h", color="importance", color_continuous_scale="Viridis")
    fig_imp.update_layout(height=470, paper_bgcolor="#101c2e", plot_bgcolor="#101c2e", font=dict(color="#c4d1e1"), coloraxis_showscale=False)
    st.plotly_chart(fig_imp, width="stretch")





st.divider()
st.caption("SensorGuard AI · Research prototype using the SKAB dataset · Predictions are decision-support signals, not a substitute for operator inspection.")
