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
from sensorguard.health import calculate_health_score  # noqa: E402
from sensorguard.alerts import (  # noqa: E402
    add_alert_to_history,
    build_alert_record,
    filter_alert_history,
)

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
    :root {
      --sg-bg:#07131e; --sg-panel:#102333; --sg-panel2:#173044;
      --sg-border:#2b5064; --sg-text:#eff8fb; --sg-muted:#a9c1ce;
      --sg-cyan:#4dd7e8; --sg-teal:#35d6ad; --sg-amber:#ffc45c; --sg-red:#ff7185;
    }
    html, body, [class*="css"] { font-size:16px; }
    .stApp,[data-testid="stAppViewContainer"] {
      background:radial-gradient(circle at 75% 0%,#153247 0%,#091925 42%,#07131e 100%);
      color:var(--sg-text);
    }
    [data-testid="stHeader"] {background:rgba(7,19,30,.96);}
    /* Force the actual Streamlit main container to use the full viewport.
       Streamlit versions differ in whether they expose .block-container or
       stMainBlockContainer, so style both selectors. */
    /* Keep the main area inside the viewport: no forced 100vw overflow. */
    [data-testid="stAppViewContainer"] {width:100%;overflow-x:hidden;}
    [data-testid="stMain"] {flex:1 1 0%!important;width:auto!important;min-width:0!important;max-width:calc(100vw - 270px)!important;overflow-x:hidden;}
    .block-container,
    [data-testid="stMainBlockContainer"] {
      box-sizing:border-box!important;width:100%!important;max-width:100%!important;
      min-width:0!important;margin:0!important;padding:1.35rem clamp(1rem,2.2vw,2.4rem) 3rem!important;
    }
    [data-testid="stAppViewContainer"] section.main {width:100%!important;min-width:0!important;}
    [data-testid="stAppViewContainer"] section.main > div {width:100%!important;max-width:100%!important;min-width:0!important;}
    [data-testid="stSidebar"] {flex:0 0 270px!important;width:270px!important;min-width:270px!important;max-width:270px!important;}
    [data-testid="stSidebar"] > div {width:270px!important;box-sizing:border-box!important;}
    [data-testid="stSidebar"] {
      background:#0b1c29;border-right:1px solid #29495d;
      min-width:270px!important;max-width:270px!important;
    }
    [data-testid="stSidebar"] > div {padding:1.25rem 1rem;}
    [data-testid="stSidebar"] h1,[data-testid="stSidebar"] h2,[data-testid="stSidebar"] h3 {color:var(--sg-text)!important;}
    [data-testid="stSidebar"] label,[data-testid="stSidebar"] p {color:#c4d6df!important;font-size:.94rem!important;}
    h1,h2,h3,h4 {color:var(--sg-text)!important;letter-spacing:-.025em;}
    h1 {font-size:2.25rem!important;font-weight:850!important;}
    h2 {font-size:1.65rem!important;font-weight:780!important;}
    h3 {font-size:1.22rem!important;font-weight:740!important;}
    p,li,label {color:#d3e1e8;line-height:1.6;}
    [data-testid="stMetric"] {
      background:linear-gradient(145deg,#173247,#102536);
      border:1px solid #31566c;border-radius:16px;padding:1.1rem 1.2rem;
      min-height:124px;box-shadow:0 10px 26px rgba(0,0,0,.18);
    }
    [data-testid="stMetricLabel"] {color:#b9d0dc!important;font-size:.92rem!important;font-weight:750!important;}
    [data-testid="stMetricValue"] {color:#f4fbff!important;font-size:2.05rem!important;font-weight:850!important;}
    [data-testid="stMetricDelta"] {
      display:inline-flex!important;
      align-items:center!important;
      width:fit-content!important;
      max-width:100%!important;
      padding:.28rem .58rem!important;
      margin-top:.38rem!important;
      border-radius:999px!important;
      background:#173d43!important;
      border:1px solid #28665e!important;
      color:#9af0d6!important;
      font-size:.78rem!important;
      font-weight:750!important;
      line-height:1.35!important;
    }
    [data-testid="stMetricDelta"] *,
    [data-testid="stMetricDelta"] svg {
      color:#9af0d6!important;
      fill:#9af0d6!important;
      -webkit-text-fill-color:#9af0d6!important;
      opacity:1!important;
    }
    [data-testid="stMetricDelta"][data-testid="stMetricDelta"] {
      background:#173d43!important;
    }
    [data-testid="stPlotlyChart"] {box-sizing:border-box;width:100%;max-width:100%;min-width:0;overflow:hidden;background:#102637;border:1px solid #31566c;border-radius:16px;padding:.55rem;}
    [data-testid="stPlotlyChart"] > div {width:100%!important;max-width:100%!important;}
    [data-testid="stHorizontalBlock"] {gap:1rem!important;}
    [data-testid="column"] {min-width:0!important;}
    [data-testid="stDataFrame"] {border:1px solid #315268;border-radius:13px;overflow:hidden;background:#102637;}
    [data-testid="stDataFrame"] * {font-size:.9rem!important;}
    [data-testid="stSidebar"] [data-testid="stVerticalBlock"] {gap:.8rem;}
    [data-testid="stSidebar"] h2 {font-size:1.35rem!important;}
    [data-testid="stSidebar"] [data-testid="stSelectbox"] label,
    [data-testid="stSidebar"] [data-testid="stSlider"] label {font-weight:750!important;color:#dceaf0!important;}
    div.stButton>button:focus,div[data-testid="stDownloadButton"]>button:focus {outline:2px solid #78e6f2!important;outline-offset:2px!important;}
    .sg-brand {display:flex;align-items:center;gap:15px;padding:.2rem 0 .8rem;}
    .sg-logo {width:52px;height:52px;border-radius:15px;display:flex;align-items:center;justify-content:center;background:linear-gradient(145deg,#0ba6b5,#1767a5);color:white;font-size:27px;font-weight:900;box-shadow:0 7px 22px #0ea5b733;}
    .sg-brand-name {color:#f7fbff;font-size:1.8rem;font-weight:900;letter-spacing:-.045em;}
    .sg-brand-sub {color:#abc2ce;font-size:.83rem;margin-top:4px;letter-spacing:.045em;}
    .sg-topline {display:flex;align-items:center;justify-content:space-between;gap:12px;flex-wrap:wrap;margin:.35rem 0 1.1rem;padding:.9rem 1.15rem;background:linear-gradient(110deg,#102b3d,#102235);border:1px solid #31536a;border-radius:13px;}
    .sg-live {color:#5ce0b4;font-size:.9rem;font-weight:900;letter-spacing:.08em;}
    .sg-toolbar {display:flex;align-items:center;justify-content:space-between;gap:1rem;flex-wrap:wrap;
      padding:.65rem .9rem;margin:.25rem 0 .85rem;background:#0b1b27;border:1px solid #29495d;border-radius:11px;}
    .sg-toolbar-links {display:flex;gap:.55rem;flex-wrap:wrap;color:#c5d9e3;font-size:.84rem;font-weight:750;}
    .sg-toolbar-links span {padding:.38rem .65rem;border-radius:7px;background:#142c3d;border:1px solid #294b60;}
    .sg-machine {display:flex;align-items:center;justify-content:space-between;gap:1rem;flex-wrap:wrap;
      padding:1rem 1.15rem;background:linear-gradient(110deg,#102b3d,#0d2231);border:1px solid #31536a;border-radius:13px;margin:.7rem 0 1rem;}
    .sg-machine-state {font-size:1.35rem;font-weight:900;color:#54e0b3;letter-spacing:.04em;}
    .sg-page-intro {display:flex;align-items:flex-end;justify-content:space-between;gap:1rem;flex-wrap:wrap;margin:.35rem 0 1rem;}
    .sg-page-eyebrow {color:#55d6e6;text-transform:uppercase;letter-spacing:.14em;font-size:.72rem;font-weight:900;margin-bottom:.35rem;}
    .sg-page-title {font-size:1.85rem;line-height:1.15;font-weight:900;color:#f2f9fc;letter-spacing:-.04em;}
    .sg-page-subtitle {color:#a9c2cf;font-size:.92rem;margin-top:.45rem;max-width:760px;}
    .sg-status-chip {display:inline-flex;align-items:center;gap:.45rem;padding:.5rem .8rem;border-radius:99px;background:#10372f;border:1px solid #26715f;color:#76edc8;font-size:.76rem;font-weight:900;letter-spacing:.06em;}
    .sg-divider {height:1px;background:linear-gradient(90deg,#2d6477,rgba(45,100,119,0));margin:1.15rem 0;}
    .sg-panel-title {font-size:1rem;font-weight:850;color:#e9f5fa;margin:0 0 .25rem;}
    .sg-panel-note {font-size:.82rem;color:#a8c0cc;margin:0 0 .7rem;}
    .sg-mini-label {font-size:.72rem;text-transform:uppercase;letter-spacing:.09em;color:#8eacba;font-weight:850;}
    .sg-mini-value {font-size:1.08rem;color:#f4fbff;font-weight:850;margin-top:.18rem;}
    .sg-machine-label {font-size:.76rem;color:#9eb9c7;text-transform:uppercase;letter-spacing:.1em;font-weight:850;}
    .sg-gauge-card {background:linear-gradient(145deg,#142c3d,#0e2130);border:1px solid #31566c;border-radius:14px;padding:.5rem .65rem;}
    .sg-muted {color:#b3c8d3;font-size:.88rem;}
    .sg-banner {border-radius:14px;padding:1.1rem 1.3rem;margin:.65rem 0 1.35rem;border:1px solid #3a5368;line-height:1.7;color:#f0f7fb;background:#132b3e;font-size:1rem;}
    .sg-banner, .sg-banner * {color:#edf7fb!important;-webkit-text-fill-color:#edf7fb!important;}
    .sg-audit-note {
      background:linear-gradient(115deg,#102b3d 0%,#132b3e 100%)!important;
      border:1px solid #31566c!important;
      border-left:4px solid #39c6d7!important;
      box-shadow:0 8px 22px rgba(0,0,0,.16);
      padding:1.05rem 1.25rem!important;
      margin-top:1rem!important;
      margin-bottom:1rem!important;
    }
    .sg-audit-title {
      color:#67dce8!important;
      font-size:.76rem;
      font-weight:900;
      letter-spacing:.12em;
      margin-bottom:.45rem;
    }
    .sg-audit-note strong {color:#ffffff!important;}
    .sg-audit-foot {
      color:#a9c7d4!important;
      font-size:.86rem;
      margin-top:.45rem;
    }
    .sg-alert-note {
      display:flex;
      align-items:center;
      gap:.65rem;
      flex-wrap:wrap;
      background:linear-gradient(110deg,#102d40,#13283a)!important;
      border:1px solid #31566c!important;
      border-left:4px solid #42c9db!important;
      padding:.85rem 1.05rem!important;
      margin:.6rem 0 1.1rem!important;
    }
    .sg-alert-note strong {
      color:#6ee2ed!important;
      font-size:.82rem;
      text-transform:uppercase;
      letter-spacing:.07em;
    }
    .sg-alert-note span {color:#dcebf1!important;}
    .sg-alert-empty {
      background:linear-gradient(110deg,#102d40,#13283a)!important;
      border:1px dashed #42647a!important;
      text-align:center;
      padding:1.6rem!important;
    }
    .sg-alert-empty-title {
      color:#70dce8!important;
      font-weight:900;
      font-size:1.05rem;
      margin-bottom:.35rem;
    }
    .sg-alert-message {
      background:#102b3d;
      border:1px solid #31566c;
      border-radius:12px;
      padding:1rem 1.1rem;
      margin:.55rem 0 .8rem;
      color:#edf7fb!important;
      line-height:1.65;
    }
    .sg-alert-message-label {
      color:#6edce8!important;
      font-size:.72rem;
      font-weight:900;
      letter-spacing:.12em;
      margin-bottom:.35rem;
    }
    .sg-alert-message div:last-child {color:#edf7fb!important;}
    /* Ensure all alert-page controls stay dark even when Streamlit rerenders them. */
    [data-testid="stSelectbox"] [data-baseweb="select"] > div {
      background:#142b3d!important;
      border:1px solid #42647a!important;
      color:#f3f9fc!important;
    }
    [data-testid="stSelectbox"] [data-baseweb="select"] *,
    [data-testid="stSelectbox"] [data-baseweb="select"] input {
      color:#f3f9fc!important;
      -webkit-text-fill-color:#f3f9fc!important;
    }
    [data-testid="stSelectbox"] [data-baseweb="select"] svg {
      fill:#d9eaf2!important;
    }
    [data-testid="stDataFrame"] {
      background:#102638!important;
      border:1px solid #42647a!important;
      border-radius:12px!important;
      overflow:hidden!important;
    }
    [data-testid="stDataFrame"] iframe {
      background:#102638!important;
    }
    .sg-normal {border-left:5px solid #38d6b0;background:linear-gradient(100deg,#103b35,#142b3d);}
    .sg-warning {border-left:5px solid #ffc45c;background:linear-gradient(100deg,#40331d,#172b3d);}
    .sg-critical {border-left:5px solid #ff7185;background:linear-gradient(100deg,#401f2d,#172b3d);}
    .sg-section-head {display:flex;align-items:center;justify-content:space-between;gap:10px;margin:.9rem 0 .5rem;}
    .sg-section-kicker {color:var(--sg-cyan);text-transform:uppercase;letter-spacing:.12em;font-size:.76rem;font-weight:900;margin-bottom:.35rem;}
    .sg-card {background:linear-gradient(145deg,#173247,#102536);border:1px solid #31566c;border-radius:15px;padding:1.1rem 1.2rem;min-height:118px;}
    .sg-card-label {color:#b5cbd6;font-size:.83rem;font-weight:800;text-transform:uppercase;letter-spacing:.055em;}
    .sg-card-value {color:#f4fbff;font-size:1.7rem;font-weight:900;margin:.45rem 0 .2rem;}
    .sg-card-note {color:#b1c6d0;font-size:.86rem;}
    .sg-pill {display:inline-block;padding:.32rem .72rem;border-radius:99px;font-size:.76rem;font-weight:900;letter-spacing:.045em;background:#123f39;color:#78edc8;border:1px solid #287b6b;}
    .sg-pill-warn {background:#49391b;color:#ffdc8b;border-color:#8a692e;}
    .sg-pill-danger {background:#4b202e;color:#ffadba;border-color:#984458;}
    div.stButton>button,div[data-testid="stDownloadButton"]>button {background:linear-gradient(135deg,#087f99,#1266a0);color:#fff;border:1px solid #43c6dc;border-radius:10px;font-weight:800;padding:.62rem 1rem;min-height:2.8rem;}
    div.stButton>button:hover,div[data-testid="stDownloadButton"]>button:hover {background:#0b7891;color:#fff;border-color:#7ce8f4;}
    /* High-contrast controls: override Streamlit's default white surfaces. */
    [data-baseweb="select"] > div,
    [data-baseweb="input"] > div,
    [data-testid="stTextInput"] input,
    [data-testid="stNumberInput"] input,
    [data-testid="stDateInput"] input,
    [data-testid="stTimeInput"] input,
    [data-testid="stTextArea"] textarea {
      background:#142b3d!important;
      border:1px solid #42647a!important;
      border-radius:10px!important;
      color:#f3f9fc!important;
      -webkit-text-fill-color:#f3f9fc!important;
      min-height:2.75rem;
    }
    [data-baseweb="select"] *,
    [data-baseweb="input"] *,
    [data-testid="stTextInput"] input,
    [data-testid="stNumberInput"] input,
    [data-testid="stTextArea"] textarea {
      color:#f3f9fc!important;
      -webkit-text-fill-color:#f3f9fc!important;
    }
    [data-baseweb="select"] svg {fill:#d9eaf2!important;}
    [data-baseweb="popover"],
    [data-baseweb="menu"],
    ul[role="listbox"],
    div[role="listbox"] {
      background:#102638!important;
      border:1px solid #42647a!important;
      color:#f3f9fc!important;
      box-shadow:0 14px 36px rgba(0,0,0,.42)!important;
    }
    [role="option"],
    [data-baseweb="menu"] li {
      background:#102638!important;
      color:#eaf4f8!important;
    }
    [role="option"]:hover,
    [role="option"][aria-selected="true"],
    [data-baseweb="menu"] li:hover {
      background:#1b4960!important;
      color:#ffffff!important;
    }
    [data-testid="stAlert"] {
      background:#142b3d!important;
      border:1px solid #42647a!important;
      color:#edf7fb!important;
      border-radius:12px!important;
    }
    [data-testid="stAlert"] p,
    [data-testid="stAlert"] span,
    [data-testid="stAlert"] div {
      color:#edf7fb!important;
      -webkit-text-fill-color:#edf7fb!important;
    }
    [data-testid="stDataFrame"] {
      background:#102638!important;
      border:1px solid #42647a!important;
      color:#edf7fb!important;
    }
    [data-testid="stDataFrame"] * {color:#edf7fb!important;}
    [data-testid="stSlider"] {padding:.25rem 0 .6rem;}
    div[data-testid="stRadio"]>label {color:#d9e8ef!important;font-size:.95rem!important;font-weight:750!important;}
    /* Main workspace navigation: visible, large, pill-style and separate from controls. */
    div[data-testid="stRadio"] div[role="radiogroup"] {
      display:flex;flex-direction:row;flex-wrap:wrap;gap:.65rem;
      padding:.55rem .65rem;background:#0d2231;border:1px solid #294d62;
      border-radius:14px;margin:.2rem 0 1.35rem;
    }
    div[data-testid="stRadio"] div[role="radiogroup"] label {
      background:#173247;border:1px solid #31566c;border-radius:10px;
      padding:.62rem 1rem;margin:0;min-height:2.8rem;
    }
    div[data-testid="stRadio"] div[role="radiogroup"] label:has(input:checked) {
      background:linear-gradient(135deg,#075d70,#126b8b);border-color:#4dd7e8;
      box-shadow:0 0 0 1px #4dd7e833;
    }
    div[data-testid="stRadio"] div[role="radiogroup"] label p {font-weight:800;color:#edf8fc!important;}
    hr {border-color:#294b60;margin:1.4rem 0;}
    .stCaption {color:#b2c7d2!important;font-size:.9rem!important;}
    @media(max-width:1100px) {
      [data-testid="stMain"]{max-width:calc(100vw - 245px)!important;}
      [data-testid="stSidebar"],[data-testid="stSidebar"] > div{width:245px!important;min-width:245px!important;max-width:245px!important;flex-basis:245px!important;}
      .block-container,[data-testid="stMainBlockContainer"]{padding:.9rem 1rem 2rem!important;}
      [data-testid="stMetricValue"]{font-size:1.55rem!important;}
    }
    @media(max-width:760px) {
      [data-testid="stMain"]{max-width:100vw!important;}
      .block-container,[data-testid="stMainBlockContainer"]{padding:.75rem!important;}
      h1{font-size:1.65rem!important;}
      div[data-testid="stRadio"] div[role="radiogroup"]{gap:.35rem;}
      div[data-testid="stRadio"] div[role="radiogroup"] label{padding:.5rem .65rem;}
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
    <div class="sg-brand">
      <div class="sg-logo">S</div>
      <div>
        <div class="sg-brand-name">SensorGuard <span style="color:#38bdf8">AI</span></div>
        <div class="sg-brand-sub">INDUSTRIAL SENSOR INTELLIGENCE · FAULT DETECTION & DIAGNOSIS</div>
      </div>
    </div>
    <div class="sg-topline">
      <span class="sg-live">● SYSTEM ONLINE</span>
      <span class="sg-muted">SKAB industrial testbed &nbsp;·&nbsp; Causal inference pipeline &nbsp;·&nbsp; Explainable AI</span>
      <span class="sg-pill">MODEL BUNDLE LOADED</span>
    </div>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="sg-toolbar">
      <div class="sg-toolbar-links">
        <span>◈ SENSOR NETWORK</span><span>▦ EXPERIMENT MONITOR</span><span>⌁ MODEL INFERENCE</span>
      </div>
      <div class="sg-muted">LOCAL ANALYTICS WORKSPACE &nbsp; · &nbsp; EXPLAINABLE ML</div>
    </div>
    """,
    unsafe_allow_html=True,
)

# Main workspace navigation stays in the wide content area so all four pages
# remain visible and easy to select, independent of the sidebar controls.
page = st.radio(
    "Workspace",
    ["Overview", "Model Lab", "Fault Intelligence", "Alert Center"],
    horizontal=True,
    label_visibility="collapsed",
    key="main_workspace_navigation",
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

attribution = attribute_sensors(X_feats, row_idx=inspect_idx)
top_sensor = str(attribution[0]["sensor"])
sig_df = build_channel_signature_features(work_df, top_sensor, baseline)
pred_fault, fault_probs = bundle.fault_clf.predict_label(sig_df.iloc[[inspect_idx]])

# Machine health indicator over the recent window.
# This is a model-derived indicator, not a physical measurement.
HEALTH_WINDOW = 60
health_start = max(0, inspect_idx - HEALTH_WINDOW + 1)
health_slice = slice(health_start, inspect_idx + 1)

health_fault_probabilities = bundle.fault_clf.predict_proba(sig_df)
health_fault_indices = np.argmax(health_fault_probabilities, axis=1)
health_fault_predictions = np.asarray(
    [bundle.fault_clf.classes[int(i)] for i in health_fault_indices],
    dtype=object,
)

health_result = calculate_health_score(
    anomaly_scores=scores[health_slice],
    fault_predictions=health_fault_predictions[health_slice],
    anomaly_threshold=threshold,
)

anomaly_risk_series = np.clip(scores / (2.0 * threshold), 0.0, 1.0)
fault_risk_series = (health_fault_predictions != "healthy").astype(float)
combined_risk_series = 0.70 * anomaly_risk_series + 0.30 * fault_risk_series
health_trend = (
    (1.0 - pd.Series(combined_risk_series))
    .rolling(window=HEALTH_WINDOW, min_periods=1)
    .mean()
    .to_numpy()
    * 100.0
)

latest_vals = {c: float(work_df.iloc[inspect_idx][c]) for c in SENSOR_COLUMNS}
alert = build_alert_summary(
    anomaly_prob=float(scores[inspect_idx]),
    threshold=threshold,
    top_sensor=top_sensor,
    fault_type=pred_fault,
    baseline=baseline,
    latest_values=latest_vals,
)

# Store the currently inspected alert in this Streamlit session.
if "alert_history" not in st.session_state:
    st.session_state.alert_history = []

current_alert_record = build_alert_record(
    alert_summary=alert,
    health_result=health_result,
    run_id=selected_run.run_id,
    sample_index=inspect_idx,
)
st.session_state.alert_history = add_alert_to_history(
    st.session_state.alert_history,
    current_alert_record,
    max_entries=500,
)

# Compute quick detection delay for injected fault or labeled onset
delay_text = "—"
onset_candidates = np.where(fault_mask == 1)[0] if fault_mask.sum() > 0 else np.where(true_anom == 1)[0]
if len(onset_candidates) > 0:
    first_onset = int(onset_candidates[0])
    hits = np.where(scores[first_onset:] >= threshold)[0]
    delay_text = f"{int(hits[0])} s" if len(hits) > 0 else "Missed"

if page == "Overview":
    st.markdown(
        """
        <div class="sg-page-intro">
          <div>
            <div class="sg-page-eyebrow">FACTORY FLOOR / OVERVIEW</div>
            <div class="sg-page-title">Machine operations</div>
            <div class="sg-page-subtitle">Operational condition, sensor telemetry and explainable fault signals for the selected industrial experiment.</div>
          </div>
          <div class="sg-status-chip">● MONITORING ACTIVE</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    machine_state = "RUNNING" if health_result["status"] == "Healthy" else str(health_result["status"]).upper()
    state_color = "#54e0b3" if machine_state == "RUNNING" else ("#ffc45c" if machine_state == "WARNING" else "#ff8293")
    st.markdown(
        f"""
        <div class="sg-machine">
          <div><div class="sg-machine-label">Machine status</div>
               <div class="sg-machine-state" style="color:{state_color}">● {machine_state}</div></div>
          <div><div class="sg-machine-label">Selected experiment</div><strong>{selected_run.run_id}</strong></div>
          <div><div class="sg-machine-label">Detection model</div><strong>{model_choice.upper()}</strong></div>
          <div><div class="sg-machine-label">Inspection sample</div><strong>{inspect_idx:,}</strong></div>
        </div>
        """,
        unsafe_allow_html=True,
    )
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

    st.markdown("### Machine health monitoring")
    health_score = float(health_result["health_score"])
    health_status = str(health_result["status"])
    h1, h2, h3, h4 = st.columns(4)
    h1.metric("Machine Health Score", f"{health_score:.1f}/100")
    h2.metric("Health Status", health_status)
    h3.metric("Anomaly Risk", f"{float(health_result['anomaly_risk']):.1%}")
    h4.metric("Fault Risk", f"{float(health_result['fault_risk']):.1%}")

    st.markdown("### Sensor condition")
    st.caption("Current readings at the inspected sample. Gauges are scaled against each sensor's calibration baseline.")
    gauge_cols = st.columns(min(4, len(SENSOR_COLUMNS)), gap="medium")
    for gauge_col, sensor_name in zip(gauge_cols, SENSOR_COLUMNS[:4]):
        current_value = float(work_df.iloc[inspect_idx][sensor_name])
        baseline_mid = float(baseline.medians.get(sensor_name, current_value))
        baseline_scale = max(float(baseline.scales.get(sensor_name, 1.0)), 1e-6)
        gauge_min = min(baseline_mid - 3.0 * baseline_scale, current_value)
        gauge_max = max(baseline_mid + 3.0 * baseline_scale, current_value)
        if gauge_max <= gauge_min:
            gauge_max = gauge_min + 1.0
        gauge_fig = go.Figure(go.Indicator(
            mode="gauge+number",
            value=current_value,
            title={"text": sensor_name, "font": {"size": 13, "color": "#c5d9e3"}},
            number={"font": {"size": 21, "color": "#f3fbff"}},
            gauge={
                "axis": {"range": [gauge_min, gauge_max], "tickfont": {"color": "#9fb9c7", "size": 9}},
                "bar": {"color": "#39c9d8", "thickness": 0.24},
                "bgcolor": "#102536", "borderwidth": 0,
                "steps": [
                    {"range": [gauge_min, baseline_mid - baseline_scale], "color": "#173448"},
                    {"range": [baseline_mid - baseline_scale, baseline_mid + baseline_scale], "color": "#16463f"},
                    {"range": [baseline_mid + baseline_scale, gauge_max], "color": "#49391f"},
                ],
                "threshold": {"line": {"color": "#ffc45c", "width": 2}, "thickness": 0.8, "value": baseline_mid},
            },
        ))
        gauge_fig.update_layout(
            height=235, autosize=True, paper_bgcolor="#102536", plot_bgcolor="#102536",
            font=dict(color="#eaf5fa", size=12),
            margin=dict(l=22, r=22, t=52, b=18),
        )
        with gauge_col:
            st.plotly_chart(gauge_fig, width="stretch", config={"displayModeBar": False})

    trend_start = max(0, inspect_idx - 119)
    trend_x = np.arange(trend_start, inspect_idx + 1)
    trend_fig = go.Figure()
    trend_fig.add_trace(
        go.Scatter(
            x=trend_x,
            y=health_trend[trend_start:inspect_idx + 1],
            mode="lines",
            name="Health score",
            line=dict(color="#34d399", width=2),
            fill="tozeroy",
            fillcolor="rgba(52,211,153,0.10)",
        )
    )
    trend_fig.add_hrect(y0=0, y1=40, fillcolor="rgba(255,113,133,.07)", line_width=0, layer="below")
    trend_fig.add_hrect(y0=40, y1=70, fillcolor="rgba(255,196,92,.06)", line_width=0, layer="below")
    trend_fig.add_hrect(y0=85, y1=100, fillcolor="rgba(53,214,173,.06)", line_width=0, layer="below")
    trend_fig.add_hline(y=85, line_dash="dot", line_color="rgba(53,214,173,.55)", line_width=1)
    trend_fig.add_hline(y=70, line_dash="dot", line_color="rgba(255,196,92,.55)", line_width=1)
    trend_fig.update_layout(
        title=dict(text="MACHINE HEALTH · RECENT TREND", x=0.02, xanchor="left", font=dict(size=14, color="#eaf6fb")),
        height=355, autosize=True,
        paper_bgcolor="#102637",
        plot_bgcolor="#0d2231",
        font=dict(color="#e4f0f6", size=13),
        margin=dict(l=72, r=34, t=64, b=58),
        yaxis=dict(
            title=dict(text="Health score / 100", font=dict(color="#d6e7ef", size=12)),
            range=[0, 100], tick0=0, dtick=20,
            tickfont=dict(color="#d4e5ed", size=11),
            gridcolor="rgba(170,205,220,.17)", zerolinecolor="rgba(170,205,220,.24)",
            automargin=True,
        ),
        xaxis=dict(
            title=dict(text="Sample index", font=dict(color="#d6e7ef", size=12)),
            tickfont=dict(color="#d4e5ed", size=11),
            gridcolor="rgba(170,205,220,.12)", automargin=True,
        ),
        hovermode="x unified", showlegend=False,
    )
    st.plotly_chart(trend_fig, width="stretch", config={"displayModeBar": False, "responsive": True})
    st.caption(
        "Health score is a heuristic indicator derived from anomaly-model scores "
        "and predicted fault classes. It is not a calibrated failure probability "
        "or a direct physical measurement."
    )

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Risk Score", f"{alert['anomaly_score']:.3f}", f"Threshold: {threshold:.3f}")
    k2.metric("Primary Suspect", alert["primary_sensor"] if alert["is_anomaly"] else "None", f"{attribution[0]['contribution_pct']}% share")
    diag_label = alert['fault_type'].replace('_', ' ').title()
    diag_sub = 'Coupled sensors' if alert['fault_type'] == 'process_anomaly' else f'{max(fault_probs.values()):.0%} conf.'
    k3.metric('Diagnosed Fault', diag_label, diag_sub)
    k4.metric("Detection Delay", delay_text, f"Inspect t={inspect_idx}")

    st.markdown("### Sensor telemetry")
    st.caption("Observed signal, anomaly score and the detection threshold across the selected experiment.")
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
    fig.update_layout(
        height=535, autosize=True, paper_bgcolor="#102637", plot_bgcolor="#0d2231",
        font=dict(color="#eaf5fa", size=13),
        margin=dict(l=88, r=48, t=88, b=68),
        legend=dict(orientation="h", y=1.12, x=0, font=dict(color="#e4f0f6", size=11)),
        hovermode="x unified",
    )
    fig.update_xaxes(
        showgrid=True, gridcolor="rgba(170,205,220,.14)",
        tickfont=dict(color="#d4e5ed", size=11), title_font=dict(color="#e0edf3"),
        automargin=True,
    )
    fig.update_yaxes(
        showgrid=True, gridcolor="rgba(170,205,220,.16)",
        tickfont=dict(color="#d4e5ed", size=11), title_font=dict(color="#e0edf3"),
        automargin=True,
    )
    st.plotly_chart(fig, width="stretch", config={"displayModeBar": True, "responsive": True, "displaylogo": False})

    c_left, c_right = st.columns(2, gap="large")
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
        fig_attr.update_layout(height=410, autosize=True, paper_bgcolor="#102637", plot_bgcolor="#102637", font=dict(color="#e4f0f6", size=11), showlegend=False, coloraxis_showscale=False, margin=dict(l=105, r=28, t=28, b=48))
        fig_attr.update_xaxes(tickfont=dict(color="#c7dbe5"), gridcolor="rgba(170,205,220,.12)", automargin=True)
        fig_attr.update_yaxes(tickfont=dict(color="#e4f0f6", size=10), automargin=True)
        st.plotly_chart(fig_attr, width="stretch", config={"displayModeBar": False, "responsive": True})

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
        fig_prob.update_layout(height=410, autosize=True, paper_bgcolor="#102637", plot_bgcolor="#102637", font=dict(color="#e4f0f6", size=11), showlegend=False, coloraxis_showscale=False, margin=dict(l=105, r=28, t=28, b=48), xaxis_range=[0, 1])
        fig_prob.update_xaxes(tickfont=dict(color="#c7dbe5"), gridcolor="rgba(170,205,220,.12)", automargin=True)
        fig_prob.update_yaxes(tickfont=dict(color="#e4f0f6", size=10), automargin=True)
        st.plotly_chart(fig_prob, width="stretch", config={"displayModeBar": False, "responsive": True})

    if model_choice == "lgbm" and bundle.lgbm.model is not None:
        st.subheader(f"SHAP Feature Drivers at t={inspect_idx}")
        shap_rows = explain_lgbm_row(bundle.lgbm.model, X_feats.iloc[[inspect_idx]], top_k=8)
        st.dataframe(pd.DataFrame(shap_rows), width="stretch", hide_index=True)

elif page == "Model Lab":
    st.markdown("<div class='sg-page-eyebrow'>MODEL GOVERNANCE / BENCHMARKS</div><div class='sg-page-title'>Model performance lab</div><div class='sg-page-subtitle'>Compare held-out model performance and review data integrity controls.</div>", unsafe_allow_html=True)
    st.markdown("<div class='sg-divider'></div>", unsafe_allow_html=True)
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
    fig_m.update_layout(height=470, paper_bgcolor="#111e31", plot_bgcolor="#111e31", font=dict(color="#c6d4e6"), yaxis_range=[0, 1.08], legend=dict(orientation="h", y=1.12))
    st.plotly_chart(fig_m, width="stretch", config={"displayModeBar": False, "responsive": True})

    audit = metrics["audit"]
    st.subheader("Data Hygiene & Leakage Prevention Audit")
    a1, a2, a3, a4 = st.columns(4)
    a1.metric("Labeled Experiments", audit["labeled_runs"], f"+{audit['anomaly_free_runs']} anomaly-free")
    a2.metric("Total Sensor Rows", f"{audit['total_labeled_rows']:,}", f"{audit['anomaly_ratio']:.1%} anomalous")
    a3.metric("Duplicate Clusters Caught", len(audit["duplicate_clusters"]), "Kept in same split")
    a4.metric("Missing Sensor Values", audit["missing_sensor_values"], "0 timestamps used")
    st.markdown(
        f"""
        <div class="sg-banner sg-audit-note">
          <div class="sg-audit-title">WHY THIS EVALUATION IS HONEST</div>
          <div>
            Splits operate on entire experiments, with duplicate-row clusters merged
            <strong>({audit['duplicate_clusters']})</strong>.
            Run <strong>other/2</strong> (anomaly onset row 104 before the 200-row
            calibration window) is excluded.
          </div>
          <div class="sg-audit-foot">
            No row index, elapsed time, or timestamp feature enters any model.
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

elif page == "Fault Intelligence":
    st.markdown("<div class='sg-page-eyebrow'>DIAGNOSTICS / EXPLAINABILITY</div><div class='sg-page-title'>Fault intelligence</div><div class='sg-page-subtitle'>Understand fault-class performance, sensor signatures and the model features driving anomaly decisions.</div>", unsafe_allow_html=True)
    st.markdown("<div class='sg-divider'></div>", unsafe_allow_html=True)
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
    fig_cm.update_layout(height=520, paper_bgcolor="#102333", plot_bgcolor="#102333", font=dict(color="#edf7fb", size=13), margin=dict(l=55, r=35, t=35, b=65), xaxis=dict(tickfont=dict(color="#edf7fb"), title_font=dict(color="#edf7fb"), gridcolor="#29495d"), yaxis=dict(tickfont=dict(color="#edf7fb"), title_font=dict(color="#edf7fb"), gridcolor="#29495d"), hoverlabel=dict(bgcolor="#173247", font_color="#ffffff"))
    st.plotly_chart(fig_cm, width="stretch", config={"displayModeBar": False, "responsive": True})

    per_cls = pd.DataFrame([{"fault_type": k, **v} for k, v in fd["per_class"].items()])
    st.dataframe(per_cls, width="stretch", hide_index=True)

    st.subheader("Top LightGBM Feature Importances (Anomaly Detector)")
    imp_df = pd.DataFrame(metrics["top_lgbm_features"]).sort_values("importance")
    fig_imp = px.bar(imp_df, x="importance", y="feature", orientation="h", color="importance", color_continuous_scale="Viridis")
    fig_imp.update_layout(height=500, paper_bgcolor="#102333", plot_bgcolor="#102333", font=dict(color="#edf7fb", size=13), coloraxis_showscale=False, margin=dict(l=190, r=28, t=28, b=55), xaxis=dict(title="Feature importance", tickfont=dict(color="#d9eaf2", size=12), title_font=dict(color="#edf7fb"), gridcolor="#29495d", zerolinecolor="#42647a"), yaxis=dict(title="", tickfont=dict(color="#edf7fb", size=11), automargin=True), hoverlabel=dict(bgcolor="#173247", font_color="#ffffff"))
    st.plotly_chart(fig_imp, width="stretch", config={"displayModeBar": False, "responsive": True})





elif page == "Alert Center":
    st.markdown("<div class='sg-page-eyebrow'>OPERATIONS / EVENT MANAGEMENT</div><div class='sg-page-title'>Smart alert center</div><div class='sg-page-subtitle'>Review, filter and export alert events generated from the currently inspected experiment samples.</div>", unsafe_allow_html=True)
    st.markdown("<div class='sg-divider'></div>", unsafe_allow_html=True)
    st.markdown(
        """
        <div class="sg-banner sg-alert-note">
          <strong>Alert history</strong>
          <span>Events are retained for this browser session and reset when the session ends.</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    history = st.session_state.get("alert_history", [])
    total_alerts = len(history)
    critical_count = sum(item.get("severity") == "critical" for item in history)
    warning_count = sum(item.get("severity") == "warning" for item in history)
    info_count = sum(item.get("severity") == "info" for item in history)

    a1, a2, a3, a4 = st.columns(4)
    a1.metric("Total Events", total_alerts)
    a2.metric("Critical", critical_count)
    a3.metric("Warning", warning_count)
    a4.metric("Info", info_count)

    st.markdown("### Filter alert history")
    f1, f2 = st.columns(2)
    with f1:
        severity_filter = st.selectbox(
            "Severity",
            ["all", "critical", "warning", "info"],
            format_func=lambda value: value.title(),
        )
    fault_options = ["all"] + sorted(
        {str(item.get("fault_type", "healthy")) for item in history}
    )
    with f2:
        fault_filter = st.selectbox(
            "Fault type",
            fault_options,
            format_func=lambda value: value.replace("_", " ").title(),
        )

    filtered_history = filter_alert_history(
        history,
        severity=severity_filter,
        fault_type=fault_filter,
    )

    if filtered_history:
        display_columns = [
            "timestamp",
            "severity",
            "run_id",
            "sample_index",
            "fault_type",
            "sensor",
            "anomaly_score",
            "health_score",
            "health_status",
        ]
        alert_df = pd.DataFrame(filtered_history)
        alert_view = alert_df[display_columns].sort_values(
            "timestamp", ascending=False
        )
        alert_styler = (
            alert_view.style
            .set_properties(
                **{
                    "background-color": "#102638",
                    "color": "#edf7fb",
                    "border-color": "#315268",
                    "font-size": "13px",
                }
            )
            .set_table_styles(
                [
                    {
                        "selector": "th",
                        "props": [
                            ("background-color", "#17384d"),
                            ("color", "#ffffff"),
                            ("font-weight", "700"),
                            ("border-color", "#42647a"),
                        ],
                    },
                    {
                        "selector": "td",
                        "props": [
                            ("background-color", "#102638"),
                            ("color", "#edf7fb"),
                            ("border-color", "#29495d"),
                        ],
                    },
                ]
            )
        )
        st.dataframe(alert_styler, width="stretch", hide_index=True)

        csv_data = alert_df.to_csv(index=False).encode("utf-8")
        st.download_button(
            "Download alert history (CSV)",
            data=csv_data,
            file_name="sensorguard_alert_history.csv",
            mime="text/csv",
        )

        st.markdown("### Selected alert details")
        selected_event = st.selectbox(
            "Choose an alert",
            options=list(range(len(filtered_history))),
            format_func=lambda index: (
                f"{filtered_history[index]['severity'].upper()} · "
                f"{filtered_history[index]['fault_type']} · "
                f"{filtered_history[index]['run_id']} · "
                f"sample {filtered_history[index]['sample_index']}"
            ),
        )
        detail = filtered_history[selected_event]
        st.markdown(
            f"""
            <div class="sg-alert-message">
              <div class="sg-alert-message-label">DETECTION SUMMARY</div>
              <div>{detail["message"]}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.markdown(f"""<div class="sg-banner sg-warning"><strong>Recommended action</strong><br>{detail['recommended_action']}</div>""", unsafe_allow_html=True)
    else:
        st.markdown(
            """
            <div class="sg-banner sg-alert-empty">
              <div class="sg-alert-empty-title">No matching alert events</div>
              <div>Change the severity or fault-type filters, or inspect another sample in the control panel to generate alert events.</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    if st.button("Clear alert history", type="secondary"):
        st.session_state.alert_history = []
        st.rerun()
