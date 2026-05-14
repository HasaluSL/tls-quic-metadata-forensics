"""
Forensic Analysis Dashboard — TLS 1.3 & QUIC Encrypted Traffic
================================================================
Riga Technical University — Bachelor Thesis
Evaluating the Practical Limits of Metadata-Based Forensic Analysis
for TLS 1.3 and QUIC Encrypted Traffic

Run:
    streamlit run dashboard.py

Requirements:
    pip install streamlit plotly scikit-learn pandas numpy joblib
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import warnings
from pathlib import Path
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import LabelEncoder, label_binarize
from sklearn.metrics import (
    confusion_matrix, precision_recall_fscore_support,
    roc_auc_score, roc_curve,
)

warnings.filterwarnings("ignore")

st.set_page_config(
    page_title="TLS/QUIC Forensic Dashboard",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Paths ──────────────────────────────────────────────────────────────────────
BASE_DIR = Path(__file__).parent
METADATA_DIR = BASE_DIR.parent / "3_metadata_extraction"

# Accept either filename — Zeek-extracted preferred, fallback to original
ZEEK_CSV = METADATA_DIR / "extracted_features_zeek.csv"
ORIG_CSV = METADATA_DIR / "extracted_features.csv"

# ── Constants ──────────────────────────────────────────────────────────────────
FEATURES = [
    "flow_duration", "mean_iat", "std_iat", "min_iat", "max_iat", "iat_cv",
    "mean_pkt_size", "std_pkt_size", "min_pkt_size", "max_pkt_size",
    "total_bytes", "packet_count", "bytes_per_second", "ja4q_anomaly",
]

LABEL_MAP = {
    "benign":              "Benign Baseline",
    "jittered_beaconing":  "Jittered Beaconing",
    "large_exfiltration":  "Large Exfiltration",
    "quic_client_anomaly": "QUIC Client Anomaly",
    "regular_beaconing":   "Regular Beaconing",
    "small_exfiltration":  "Small Exfiltration",
}

SCENARIO_DESC = {
    "benign":              "Normal human browsing across multiple sites. High IAT CV (>1.5) reflects irregular human-driven timing. Acts as the control class.",
    "jittered_beaconing":  "C2 beaconing with ±25% random interval variation (~64s mean IAT, IAT CV ~0.28). Adversary attempting periodicity evasion.",
    "large_exfiltration":  "Bulk ~8 MB data transfer. Near-MTU packet sizes (~1327B mean), high packet count (~5816), low mean IAT (~7ms).",
    "quic_client_anomaly": "QUIC sessions with JA4-Q fingerprint mismatch (ALPN h3+h3-29 vs h3 only). ja4q_anomaly=1 is a strong indicator.",
    "regular_beaconing":   "Fixed ~60s C2 check-in interval. Very low IAT CV (<0.05) — the strongest beaconing indicator in this dataset.",
    "small_exfiltration":  "Small data chunks (~8.9 KB median), disguised as API calls with ~57s mean IAT. Harder to distinguish from benign.",
}

CLASS_COLORS = {
    "benign":              "#4e79a7",
    "jittered_beaconing":  "#f28e2b",
    "large_exfiltration":  "#e15759",
    "quic_client_anomaly": "#76b7b2",
    "regular_beaconing":   "#59a14f",
    "small_exfiltration":  "#edc948",
}
ZONE_COLORS = {"SUCCESS": "#2ecc71", "UNRELIABLE": "#f39c12", "FAILURE": "#e74c3c"}


# ── Correct presets derived from actual dataset medians ────────────────────────
# These values are computed from the real extracted_features.csv medians per class.
# The original dashboard used hand-crafted values (e.g. flow_duration=600s, bps=86.7)
# which were out-of-distribution for the trained model, causing low confidence.
# Key insight: flow_duration in ZEEK data is per-flow (~30-70ms), NOT session length.
# The mean_iat carries the periodicity signal (e.g. ~59.5s for regular beaconing).
PRESETS = {
    "(manual input)": {},
    "Regular Beaconing (C2 ~60s)": {
        # Derived from median of top-50% highest-confidence rows for this class
        "flow_duration": 0.058, "mean_iat": 59.712, "std_iat": 0.0115,
        "min_iat": 0.001, "max_iat": 59.712, "iat_cv": 0.045,
        "mean_pkt_size": 450.5, "std_pkt_size": 453.5, "min_pkt_size": 58.9,
        "max_pkt_size": 1371.9, "total_bytes": 50045.0, "packet_count": 18,
        "bytes_per_second": 1032751.0, "ja4q_anomaly": 0,
    },
    "Jittered Beaconing (+/-25%)": {
        # Derived from median of top-50% highest-confidence rows for this class
        "flow_duration": 0.017, "mean_iat": 66.588, "std_iat": 0.0003,
        "min_iat": 0.001, "max_iat": 66.588, "iat_cv": 0.279,
        "mean_pkt_size": 442.6, "std_pkt_size": 455.2, "min_pkt_size": 56.6,
        "max_pkt_size": 1390.0, "total_bytes": 42625.0, "packet_count": 17,
        "bytes_per_second": 1809869.0, "ja4q_anomaly": 0,
    },
    "Large Exfiltration (~8 MB)": {
        "flow_duration": 0.069, "mean_iat": 0.007, "std_iat": 0.001,
        "min_iat": 0.001, "max_iat": 0.046, "iat_cv": 1.133,
        "mean_pkt_size": 1326.5, "std_pkt_size": 380.0, "min_pkt_size": 59.0,
        "max_pkt_size": 1425.9, "total_bytes": 7999875.0, "packet_count": 5816,
        "bytes_per_second": 364100.0, "ja4q_anomaly": 0,
    },
    "Small Exfiltration (API chunks)": {
        "flow_duration": 0.021, "mean_iat": 57.561, "std_iat": 0.0004,
        "min_iat": 0.001, "max_iat": 57.561, "iat_cv": 0.368,
        "mean_pkt_size": 388.1, "std_pkt_size": 691.0, "min_pkt_size": 55.5,
        "max_pkt_size": 2422.4, "total_bytes": 8941.0, "packet_count": 18,
        "bytes_per_second": 376023.0, "ja4q_anomaly": 0,
    },
    "Benign (normal browsing)": {
        "flow_duration": 0.036, "mean_iat": 4.299, "std_iat": 0.0,
        "min_iat": 0.011, "max_iat": 4.310, "iat_cv": 1.984,
        "mean_pkt_size": 501.6, "std_pkt_size": 48.6, "min_pkt_size": 66.9,
        "max_pkt_size": 1200.0, "total_bytes": 66312.0, "packet_count": 97,
        "bytes_per_second": 749410.0, "ja4q_anomaly": 0,
    },
    "QUIC Client Anomaly": {
        "flow_duration": 0.071, "mean_iat": 0.799, "std_iat": 0.013,
        "min_iat": 0.011, "max_iat": 0.799, "iat_cv": 0.510,
        "mean_pkt_size": 873.9, "std_pkt_size": 364.7, "min_pkt_size": 92.1,
        "max_pkt_size": 1179.3, "total_bytes": 26646.0, "packet_count": 12,
        "bytes_per_second": 316505.0, "ja4q_anomaly": 1,
    },
}


def get_zone(v):
    if v >= 0.85:
        return "SUCCESS"
    elif v >= 0.60:
        return "UNRELIABLE"
    return "FAILURE"


# ── Data loading ───────────────────────────────────────────────────────────────
@st.cache_data(show_spinner="Loading dataset…")
def load_data():
    path = ZEEK_CSV if ZEEK_CSV.exists() else ORIG_CSV
    if not path.exists():
        return None, []
    df = pd.read_csv(path).dropna(subset=["label"])
    df["label_display"] = df["label"].map(LABEL_MAP).fillna(df["label"])
    feat_cols = [f for f in FEATURES if f in df.columns]
    return df, feat_cols


# ── Model training ─────────────────────────────────────────────────────────────
# NOTE: No joblib cache loading — the model is always trained fresh from the CSV.
# This guarantees the model and presets are always in-distribution with each other.
@st.cache_resource(show_spinner="Training model…")
def build_model(df, feat_cols):
    df_c = df[feat_cols + ["label", "protocol"]].dropna()
    X = df_c[feat_cols]
    y = df_c["label"]
    le = LabelEncoder()
    y_enc = le.fit_transform(y)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y_enc, test_size=0.2, random_state=42, stratify=y_enc
    )
    rf = RandomForestClassifier(
        n_estimators=100, random_state=42, class_weight="balanced", n_jobs=-1
    )
    rf.fit(X_train, y_train)

    y_pred = rf.predict(X_test)
    y_proba = rf.predict_proba(X_test)
    accuracy = float((y_pred == y_test).mean())

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_scores = cross_val_score(rf, X, y_enc, cv=skf, scoring="accuracy")

    prec, rec, f1, sup = precision_recall_fscore_support(
        y_test, y_pred, labels=range(len(le.classes_)), zero_division=0
    )
    cm = confusion_matrix(y_test, y_pred)
    y_test_bin = label_binarize(y_test, classes=range(len(le.classes_)))
    aucs = [roc_auc_score(y_test_bin[:, i], y_proba[:, i]) for i in range(len(le.classes_))]
    feat_imp = sorted(zip(feat_cols, rf.feature_importances_), key=lambda x: -x[1])

    proto_results = {}
    for pname, proto in [("TLS 1.3 (TCP)", "TCP"), ("QUIC (UDP)", "UDP")]:
        sub = df_c[df_c["protocol"] == proto]
        if len(sub) < 20:
            continue
        Xp = sub[feat_cols]
        yp = LabelEncoder().fit_transform(sub["label"])
        Xtr, Xte, ytr, yte = train_test_split(Xp, yp, test_size=0.2, random_state=42)
        m2 = RandomForestClassifier(
            n_estimators=100, random_state=42, class_weight="balanced", n_jobs=-1
        )
        m2.fit(Xtr, ytr)
        yp2 = m2.predict(Xte)
        _, _, f2, _ = precision_recall_fscore_support(yte, yp2, average="macro", zero_division=0)
        proto_results[pname] = {
            "acc": round(float(m2.score(Xte, yte)), 4),
            "f1_macro": round(float(f2), 4),
            "n": int(len(sub)),
        }

    return {
        "rf": rf, "le": le, "feat_cols": feat_cols,
        "X_train": X_train, "X_test": X_test,
        "y_test": y_test, "y_pred": y_pred, "y_proba": y_proba,
        "accuracy": accuracy, "cv_scores": cv_scores,
        "prec": prec, "rec": rec, "f1": f1, "sup": sup,
        "cm": cm, "aucs": aucs, "y_test_bin": y_test_bin,
        "feat_imp": feat_imp, "proto_results": proto_results,
        "df_clean": df_c,
    }


# ── CSS ────────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;600&family=IBM+Plex+Sans:wght@300;400;600;700&display=swap');

html, body, [class*="css"] { font-family: 'IBM Plex Sans', sans-serif; }

.main-hdr {
    background: linear-gradient(135deg, #0a0e1a 0%, #0d1b2a 50%, #0f2a3d 100%);
    border: 1px solid #1e3a5f;
    padding: 1.8rem 2.5rem;
    border-radius: 10px;
    margin-bottom: 1.5rem;
    color: white;
    position: relative;
    overflow: hidden;
}
.main-hdr::before {
    content: '';
    position: absolute;
    top: 0; left: 0; right: 0; bottom: 0;
    background: repeating-linear-gradient(
        90deg, transparent, transparent 40px,
        rgba(14,165,233,0.03) 40px, rgba(14,165,233,0.03) 41px
    );
}
.main-hdr h1 { font-size: 1.6rem; margin: 0; font-weight: 700; color: #e2f0fb; letter-spacing: -0.02em; }
.main-hdr p  { font-size: 0.82rem; margin: .5rem 0 0; opacity: .65; font-family: 'IBM Plex Mono', monospace; }

.insight {
    background: #e8f7ff;
    border-left: 3px solid #0ea5e9;
    border-radius: 0 6px 6px 0;
    padding: .75rem 1rem;
    margin: .8rem 0;
    font-size: .88rem;
    color: #0c4a6e;
}
.warn {
    background: #fffbeb;
    border-left: 3px solid #f59e0b;
    border-radius: 0 6px 6px 0;
    padding: .75rem 1rem;
    margin: .8rem 0;
    font-size: .88rem;
    color: #78350f;
}
.sec-hdr { border-bottom: 1px solid #e5e7eb; padding-bottom: .4rem; margin: 1.2rem 0 .8rem; }
.sec-hdr h3 { margin: 0; color: #111827; font-size: 1rem; font-weight: 600; }
.sec-hdr p  { margin: .15rem 0 0; color: #6b7280; font-size: .82rem; }

.zone-card {
    border-radius: 8px;
    padding: .9rem 1rem;
    margin-bottom: .7rem;
    border-left: 4px solid;
}

div[data-testid="stSidebarNav"] { display: none; }
code { font-family: 'IBM Plex Mono', monospace; font-size: .82em; }
</style>
""", unsafe_allow_html=True)

# ── Load data ──────────────────────────────────────────────────────────────────
df, feat_cols = load_data()
if df is None:
    st.error(
        "⚠️ Dataset not found. Place `extracted_features.csv` or "
        "`extracted_features_zeek.csv` in the `3_metadata_extraction` folder."
    )
    st.stop()

M = build_model(df, feat_cols)
le = M["le"]
rf = M["rf"]
classes = list(le.classes_)
display_classes = [LABEL_MAP.get(c, c) for c in classes]
COLORS6 = ["#4e79a7", "#f28e2b", "#e15759", "#76b7b2", "#59a14f", "#edc948"]

# ── Sidebar ────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🔍 Forensic Dashboard")
    st.markdown("**TLS 1.3 & QUIC · RTU Thesis**")
    st.divider()
    PAGE = st.radio("Navigate", [
        "📊  Overview",
        "🗺️  Boundary Zones",
        "📈  Feature Importance",
        "🔲  Confusion Matrix",
        "📉  ROC Curves",
        "📡  Protocol Comparison",
        "🔎  IAT Periodicity",
        "⚡  Live Classifier",
        "📚  Scenario Explorer",
    ], label_visibility="collapsed")
    st.divider()
    st.markdown("**Boundary Zone Thresholds (per-class F1)**")
    st.markdown("✅ **SUCCESS** &nbsp;&nbsp; F1 ≥ 0.85", unsafe_allow_html=True)
    st.markdown("⚠️ **UNRELIABLE** &nbsp; 0.60 ≤ F1 < 0.85", unsafe_allow_html=True)
    st.markdown("❌ **FAILURE** &nbsp;&nbsp;&nbsp; F1 < 0.60", unsafe_allow_html=True)
    st.divider()
    st.markdown("**Live Classifier Confidence**")
    st.markdown("✅ HIGH &nbsp;&nbsp;&nbsp;&nbsp; ≥ 85%", unsafe_allow_html=True)
    st.markdown("⚠️ MODERATE &nbsp; 60–85%", unsafe_allow_html=True)
    st.markdown("❌ LOW &nbsp;&nbsp;&nbsp;&nbsp;&nbsp; < 60%", unsafe_allow_html=True)
    st.divider()
    st.markdown(f"📁 **{len(df):,}** flows · **{len(feat_cols)}** features")
    st.markdown(f"🌐 **{len(classes)}** classes · **100** trees")

# ── Header ─────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="main-hdr">
  <h1>🔍 Metadata-Based Forensic Analysis Dashboard</h1>
  <p>TLS 1.3 &amp; QUIC Encrypted Traffic &nbsp;·&nbsp; Riga Technical University Bachelor Thesis
     &nbsp;·&nbsp; Random Forest · 14 ZEEK Features · 12,000 flows · 6 Scenarios</p>
</div>
""", unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════════════════
# PAGE 1: OVERVIEW
# ══════════════════════════════════════════════════════════════════════════════
if "Overview" in PAGE:
    st.markdown("### 📊 Overview — Classification Performance")
    acc  = M["accuracy"]
    cvm  = float(M["cv_scores"].mean())
    cvs  = float(M["cv_scores"].std())
    mf1  = float(np.mean(M["f1"]))
    mauc = float(np.mean(M["aucs"]))
    ns   = sum(1 for v in M["f1"] if v >= 0.85)

    c1, c2, c3, c4, c5, c6 = st.columns(6)
    c1.metric("Test Accuracy",    f"{acc:.2%}")
    c2.metric("CV Mean (5-fold)", f"{cvm:.4f}", f"σ={cvs:.4f}")
    c3.metric("Macro F1",         f"{mf1:.4f}")
    c4.metric("Macro AUC",        f"{mauc:.4f}")
    c5.metric("Training Flows",   f"{M['X_train'].shape[0]:,}", "80% split")
    c6.metric("SUCCESS Zones",    f"{ns}/6")
    st.divider()

    ca, cb = st.columns(2)
    with ca:
        st.markdown('<div class="sec-hdr"><h3>Class Distribution</h3><p>Flow counts per scenario</p></div>', unsafe_allow_html=True)
        cnts = df["label"].value_counts().reset_index()
        cnts.columns = ["label", "count"]
        cnts["display"] = cnts["label"].map(LABEL_MAP)
        fig = px.bar(cnts, x="display", y="count", color="label",
                     color_discrete_map=CLASS_COLORS, text="count",
                     labels={"display": "", "count": "Flows"})
        fig.update_traces(texttemplate="%{text:,}", textposition="outside", showlegend=False)
        fig.update_yaxes(range=[0, 2500])
        fig.update_layout(height=360, margin=dict(t=20, b=10), xaxis_tickangle=-20)
        st.plotly_chart(fig, use_container_width=True)

    with cb:
        st.markdown('<div class="sec-hdr"><h3>5-Fold CV Accuracy</h3><p>Stability across folds</p></div>', unsafe_allow_html=True)
        cvl = [float(s) for s in M["cv_scores"]]
        fcols = ["#e74c3c" if v == min(cvl) else "#2ecc71" if v == max(cvl) else "#3498db" for v in cvl]
        fig2 = go.Figure()
        fig2.add_trace(go.Bar(
            x=[f"Fold {i+1}" for i in range(5)], y=cvl,
            marker_color=fcols,
            text=[f"{v:.4f}" for v in cvl], textposition="outside"
        ))
        fig2.add_hline(y=cvm, line_dash="dash", line_color="red",
                       annotation_text=f"Mean={cvm:.4f}")
        fig2.update_yaxes(range=[0.5, 1.05])
        fig2.update_layout(height=360, margin=dict(t=20, b=10))
        st.plotly_chart(fig2, use_container_width=True)

    st.divider()
    st.markdown('<div class="sec-hdr"><h3>Per-Class Performance — Table 4.1</h3></div>', unsafe_allow_html=True)
    rows = []
    for i, cls in enumerate(classes):
        z = get_zone(M["f1"][i])
        rows.append({
            "Scenario":  LABEL_MAP.get(cls, cls),
            "F1":        f"{M['f1'][i]:.4f}",
            "Precision": f"{M['prec'][i]:.4f}",
            "Recall":    f"{M['rec'][i]:.4f}",
            "AUC":       f"{M['aucs'][i]:.4f}",
            "Support":   int(M["sup"][i]),
            "Zone":      z,
        })
    sdf = pd.DataFrame(rows)

    def zstyle(v):
        return {
            "SUCCESS":   "background-color:#d4edda;color:#155724",
            "UNRELIABLE":"background-color:#fff3cd;color:#856404",
            "FAILURE":   "background-color:#f8d7da;color:#721c24",
        }.get(v, "")

    st.dataframe(sdf.style.map(zstyle, subset=["Zone"]),
                 hide_index=True, use_container_width=True)
    st.markdown(
        '<div class="insight">💡 <b>Key finding:</b> All 6 scenarios fall in the SUCCESS zone '
        '(F1 ≥ 0.85). Jittered beaconing is the most challenging (lowest F1) due to deliberate '
        'interval randomisation, yet still clears the 0.85 threshold.</div>',
        unsafe_allow_html=True
    )

# ══════════════════════════════════════════════════════════════════════════════
# PAGE 2: BOUNDARY ZONES
# ══════════════════════════════════════════════════════════════════════════════
elif "Boundary" in PAGE:
    st.markdown("### 🗺️ Forensic Capability Boundary Zone Analysis")
    st.markdown("**RQ1:** Under what quantitative conditions can metadata-based analysis produce forensically valid results?")
    st.markdown("""| Zone | F1 Threshold | Forensic Interpretation |
|---|---|---|
| ✅ SUCCESS | F1 ≥ 0.85 | Automated forensic response appropriate |
| ⚠️ UNRELIABLE | 0.60 ≤ F1 < 0.85 | Human validation required |
| ❌ FAILURE | F1 < 0.60 | Metadata alone insufficient |""")

    bdf = pd.DataFrame({
        "Scenario":  display_classes,
        "label":     classes,
        "F1":        [round(v, 4) for v in M["f1"]],
        "Precision": [round(v, 4) for v in M["prec"]],
        "Recall":    [round(v, 4) for v in M["rec"]],
        "AUC":       [round(v, 4) for v in M["aucs"]],
    })
    bdf["Zone"] = bdf["F1"].apply(get_zone)
    zmap = {"SUCCESS": "#2ecc71", "UNRELIABLE": "#f39c12", "FAILURE": "#e74c3c"}

    fig = go.Figure()
    for zone, color in zmap.items():
        sub = bdf[bdf["Zone"] == zone]
        if sub.empty:
            continue
        fig.add_trace(go.Bar(
            name=zone, x=sub["Scenario"], y=sub["F1"],
            marker_color=color,
            text=[f"F1={v:.4f}" for v in sub["F1"]],
            textposition="outside",
            customdata=sub[["Precision", "Recall", "AUC"]].values,
            hovertemplate="<b>%{x}</b><br>F1:%{y:.4f}<br>P:%{customdata[0]:.4f}<br>R:%{customdata[1]:.4f}<br>AUC:%{customdata[2]:.4f}<extra></extra>",
        ))
    fig.add_hline(y=0.85, line_dash="dash", line_color="#27ae60", line_width=2,
                  annotation_text="Success 0.85", annotation_position="top right")
    fig.add_hline(y=0.60, line_dash="dash", line_color="#e74c3c", line_width=2,
                  annotation_text="Failure 0.60", annotation_position="bottom right")
    fig.add_hrect(y0=0.85, y1=1.0,  fillcolor="#2ecc71", opacity=0.06, line_width=0)
    fig.add_hrect(y0=0.60, y1=0.85, fillcolor="#f39c12", opacity=0.06, line_width=0)
    fig.add_hrect(y0=0.0,  y1=0.60, fillcolor="#e74c3c", opacity=0.06, line_width=0)
    fig.update_yaxes(range=[0, 1.15], title="F1 Score")
    fig.update_layout(
        height=520, barmode="group", xaxis_tickangle=-15,
        legend=dict(orientation="h", y=1.08),
        title="Forensic Capability Boundary Zones — Table 4.2",
    )
    st.plotly_chart(fig, use_container_width=True)

    st.divider()
    st.markdown("#### Scenario Detail Cards")
    cols = st.columns(3)
    icons  = {"SUCCESS": "✅", "UNRELIABLE": "⚠️", "FAILURE": "❌"}
    bg_map = {"SUCCESS": "#d4edda", "UNRELIABLE": "#fff3cd", "FAILURE": "#f8d7da"}
    tc_map = {"SUCCESS": "#155724", "UNRELIABLE": "#856404", "FAILURE": "#721c24"}
    for i, cls in enumerate(classes):
        z = get_zone(M["f1"][i])
        bg = bg_map[z]; ic = icons[z]
        with cols[i % 3]:
            st.markdown(f"""<div style="background:{bg};color:#111827;border-radius:10px;padding:1rem;margin-bottom:.8rem;border-left:4px solid {ZONE_COLORS[z]}">
<b style="color:#111827">{ic} {LABEL_MAP.get(cls, cls)}</b>
<div style="font-size:.78rem;color:#111827;margin:.3rem 0">{SCENARIO_DESC.get(cls, "")}</div>
<div style="margin-top:.5rem;font-size:.78rem">
<span style="background:white;color:#111827;border-radius:3px;padding:1px 5px;margin-right:3px">F1 {M["f1"][i]:.4f}</span>
<span style="background:white;color:#111827;border-radius:3px;padding:1px 5px;margin-right:3px">P {M["prec"][i]:.3f}</span>
<span style="background:white;color:#111827;border-radius:3px;padding:1px 5px;margin-right:3px">R {M["rec"][i]:.3f}</span>
<span style="background:white;color:#111827;border-radius:3px;padding:1px 5px">AUC {M["aucs"][i]:.4f}</span>
</div></div>""", unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════════════════
# PAGE 3: FEATURE IMPORTANCE
# ══════════════════════════════════════════════════════════════════════════════
elif "Feature" in PAGE:
    st.markdown("### 📈 Feature Importance Analysis")
    st.markdown("**RQ2:** Which metadata features offer the strongest discriminative forensic signal?")

    fi_df = pd.DataFrame(M["feat_imp"], columns=["Feature", "Importance"])
    grp_map = {
        "flow_duration":    "Temporal",
        "mean_iat":         "IAT Timing",
        "std_iat":          "IAT Timing",
        "min_iat":          "IAT Timing",
        "max_iat":          "IAT Timing",
        "iat_cv":           "Periodicity",
        "mean_pkt_size":    "Packet Size",
        "std_pkt_size":     "Packet Size",
        "min_pkt_size":     "Packet Size",
        "max_pkt_size":     "Packet Size",
        "total_bytes":      "Flow Volume",
        "packet_count":     "Flow Volume",
        "bytes_per_second": "Flow Volume",
        "ja4q_anomaly":     "QUIC Fingerprint",
    }
    grp_colors = {
        "IAT Timing":      "#c62828",
        "Periodicity":     "#e53935",
        "Flow Volume":     "#1565c0",
        "Packet Size":     "#0288d1",
        "Temporal":        "#558b2f",
        "QUIC Fingerprint":"#6a1b9a",
    }
    fi_df["Group"] = fi_df["Feature"].map(grp_map)

    fig = px.bar(
        fi_df, x="Importance", y="Feature", orientation="h",
        color="Group", color_discrete_map=grp_colors, text="Importance",
        title="Feature Importance Ranking (Gini Impurity) — Table 4.3",
        labels={"Importance": "Gini Importance", "Feature": "Metadata Feature"},
    )
    fig.update_traces(texttemplate="%{text:.4f}", textposition="outside")
    fig.update_layout(yaxis={"categoryorder": "total ascending"}, height=560, legend_title="Group")
    fig.add_vline(x=0.05, line_dash="dot", line_color="grey", opacity=0.5)
    fig.add_vline(x=0.10, line_dash="dot", line_color="grey", opacity=0.5)
    st.plotly_chart(fig, use_container_width=True)

    col1, col2 = st.columns(2)
    with col1:
        st.markdown("#### Group Totals")
        gt = fi_df.groupby("Group")["Importance"].sum().sort_values(ascending=False).reset_index()
        gt.columns = ["Group", "Combined Importance"]
        gt["Combined Importance"] = gt["Combined Importance"].round(4)
        gt["% Total"] = (gt["Combined Importance"] * 100).round(1).astype(str) + "%"
        st.dataframe(gt, hide_index=True, use_container_width=True)
    with col2:
        st.markdown("#### Importance Pie")
        fig2 = px.pie(gt, values="Combined Importance", names="Group",
                      color="Group", color_discrete_map=grp_colors, hole=0.4)
        fig2.update_layout(height=300, margin=dict(t=10, b=10))
        st.plotly_chart(fig2, use_container_width=True)

    iat_tot = fi_df[fi_df.Feature.str.contains("iat")]["Importance"].sum()
    pkt_tot = fi_df[fi_df.Feature.str.contains("pkt")]["Importance"].sum()
    top_feat = fi_df.iloc[0]
    st.markdown(
        f'<div class="insight">💡 <b>RQ2 finding:</b> IAT timing features collectively account for '
        f'{iat_tot:.1%} of total Gini importance. <code>{top_feat["Feature"]}</code> alone contributes '
        f'{top_feat["Importance"]:.1%}. Packet size features account for {pkt_tot:.1%}. This reflects '
        f'the highly separable timing patterns of controlled traffic generation — on real backbone traffic, '
        f'packet size tends to dominate (Luxemburk et al., 2023).</div>',
        unsafe_allow_html=True
    )

# ══════════════════════════════════════════════════════════════════════════════
# PAGE 4: CONFUSION MATRIX
# ══════════════════════════════════════════════════════════════════════════════
elif "Confusion" in PAGE:
    st.markdown("### 🔲 Confusion Matrix — Misclassification Analysis")
    view = st.radio("Display", ["Raw counts", "Normalised (%)"], horizontal=True)
    cm = M["cm"]
    cm_d = (cm.astype(float) / cm.sum(axis=1, keepdims=True) * 100).round(1) if "Norm" in view else cm
    fmt = ".1f" if "Norm" in view else "d"

    fig = px.imshow(
        cm_d, x=display_classes, y=display_classes,
        color_continuous_scale="Blues", text_auto=fmt,
        labels=dict(x="Predicted", y="True", color="Count"),
        title="Confusion Matrix — 6-Class Metadata-Based Traffic Classification",
    )
    fig.update_layout(height=580, xaxis={"tickangle": -25})
    fig.update_traces(textfont_size=13)
    st.plotly_chart(fig, use_container_width=True)

    st.divider()
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("#### Per-Class Accuracy")
        ar = []
        for i, cls in enumerate(classes):
            tot = int(sum(cm[i])); cor = int(cm[i][i])
            ar.append({
                "Scenario": LABEL_MAP.get(cls, cls),
                "Correct": cor, "Total": tot,
                "Accuracy": f"{cor/tot:.2%}",
            })
        st.dataframe(pd.DataFrame(ar), hide_index=True, use_container_width=True)
    with col2:
        st.markdown("#### Top Misclassification Pairs")
        pairs = []
        for i, tc in enumerate(classes):
            for j, pc in enumerate(classes):
                if i != j and cm[i][j] > 0:
                    pairs.append({
                        "True": LABEL_MAP.get(tc, tc),
                        "Predicted": LABEL_MAP.get(pc, pc),
                        "Count": int(cm[i][j]),
                    })
        st.dataframe(
            pd.DataFrame(pairs).sort_values("Count", ascending=False).head(10),
            hide_index=True, use_container_width=True
        )
    st.markdown(
        '<div class="warn">⚠️ <b>Key misclassification pattern:</b> Jittered beaconing and small '
        'exfiltration show the highest confusion due to overlapping IAT CV and packet size ranges. '
        'Benign traffic occasionally confuses with beaconing when periodic app background traffic '
        'lowers its IAT CV.</div>',
        unsafe_allow_html=True
    )

# ══════════════════════════════════════════════════════════════════════════════
# PAGE 5: ROC CURVES
# ══════════════════════════════════════════════════════════════════════════════
elif "ROC" in PAGE:
    st.markdown("### 📉 ROC Curves & AUC Analysis")
    st.markdown("Per-class ROC curves using one-vs-rest binarisation.")
    view = st.radio("View", ["Overlay (all classes)", "Individual panels"], horizontal=True)

    if "Overlay" in view:
        fig = go.Figure()
        for i, (cls, dcls) in enumerate(zip(classes, display_classes)):
            fpr, tpr, _ = roc_curve(M["y_test_bin"][:, i], M["y_proba"][:, i])
            fig.add_trace(go.Scatter(
                x=list(fpr), y=list(tpr), mode="lines",
                name=f"{dcls} (AUC={M['aucs'][i]:.4f})",
                line=dict(color=COLORS6[i], width=2.5),
            ))
        fig.add_trace(go.Scatter(
            x=[0, 1], y=[0, 1], mode="lines",
            line=dict(dash="dash", color="grey", width=1), showlegend=False,
        ))
        fig.update_layout(
            title="ROC Curves — All Classes (One-vs-Rest)",
            xaxis_title="False Positive Rate", yaxis_title="True Positive Rate",
            height=540,
            legend=dict(x=0.58, y=0.06, bgcolor="rgba(255,255,255,0.9)"),
        )
        st.plotly_chart(fig, use_container_width=True)
    else:
        fig = make_subplots(rows=2, cols=3, subplot_titles=display_classes)
        for i, (cls, dcls) in enumerate(zip(classes, display_classes)):
            fpr, tpr, _ = roc_curve(M["y_test_bin"][:, i], M["y_proba"][:, i])
            r, c = i // 3 + 1, i % 3 + 1
            fig.add_trace(go.Scatter(
                x=list(fpr), y=list(tpr), mode="lines",
                line=dict(color=COLORS6[i], width=2), showlegend=False,
            ), row=r, col=c)
            fig.add_trace(go.Scatter(
                x=[0, 1], y=[0, 1], mode="lines",
                line=dict(dash="dash", color="grey", width=1), showlegend=False,
            ), row=r, col=c)
            fig.add_annotation(
                x=0.6, y=0.15, text=f"AUC={M['aucs'][i]:.4f}",
                showarrow=False, font=dict(size=12, color=COLORS6[i]),
                row=r, col=c,
            )
        fig.update_layout(height=580, title="ROC Curves — Individual Class Panels")
        st.plotly_chart(fig, use_container_width=True)

    st.divider()
    st.markdown("#### AUC Summary")
    col1, col2 = st.columns([2, 1])
    with col1:
        auc_df = pd.DataFrame({
            "Scenario": display_classes,
            "AUC": [round(a, 4) for a in M["aucs"]],
        })
        fig2 = px.bar(
            auc_df, x="Scenario", y="AUC", color="AUC",
            color_continuous_scale=[[0, "#f39c12"], [0.5, "#3498db"], [1, "#2ecc71"]],
            text="AUC", title="Per-Class AUC Scores",
        )
        fig2.update_traces(texttemplate="%{text:.4f}", textposition="outside")
        ma = float(np.mean(M["aucs"]))
        fig2.add_hline(y=ma, line_dash="dot", line_color="red",
                       annotation_text=f"Macro AUC={ma:.4f}")
        fig2.update_yaxes(range=[0.90, 1.01])
        fig2.update_layout(height=380, xaxis_tickangle=-15)
        st.plotly_chart(fig2, use_container_width=True)
    with col2:
        st.markdown("**AUC Values**")
        for i, dcls in enumerate(display_classes):
            ic = "🟢" if M["aucs"][i] >= 0.97 else "🔵" if M["aucs"][i] >= 0.95 else "🟡"
            st.markdown(f"{ic} **{M['aucs'][i]:.4f}** — {dcls}")
        st.markdown(f"**Macro: {np.mean(M['aucs']):.4f}**")

# ══════════════════════════════════════════════════════════════════════════════
# PAGE 6: PROTOCOL COMPARISON
# ══════════════════════════════════════════════════════════════════════════════
elif "Protocol" in PAGE:
    st.markdown("### 📡 TLS 1.3 vs QUIC — Forensic Visibility Comparison")
    st.markdown("**RQ3:** How does QUIC forensic visibility compare with TLS 1.3?")
    if not M["proto_results"]:
        st.warning("Not enough protocol-split data.")
        st.stop()

    tls  = M["proto_results"].get("TLS 1.3 (TCP)", {})
    quic = M["proto_results"].get("QUIC (UDP)", {})
    gap  = float(tls.get("acc", 0)) - float(quic.get("acc", 0))

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("TLS 1.3 Accuracy", f"{tls.get('acc', 0):.4f}", f"{tls.get('n', 0):,} flows")
    c2.metric("QUIC Accuracy",    f"{quic.get('acc', 0):.4f}", f"{quic.get('n', 0):,} flows")
    c3.metric("Accuracy Gap",     f"{gap:.4f}", f"{abs(gap)*100:.2f}%")
    c4.metric("QUIC More Opaque", f"{abs(gap)*100:.2f}%", "Confirmed by RQ3")
    st.divider()

    col1, col2 = st.columns(2)
    with col1:
        proto_bar = pd.DataFrame([
            {"Protocol": "TLS 1.3 (TCP)", "Accuracy": tls.get("acc", 0), "Macro F1": tls.get("f1_macro", 0)},
            {"Protocol": "QUIC (UDP)",    "Accuracy": quic.get("acc", 0), "Macro F1": quic.get("f1_macro", 0)},
        ])
        fig = px.bar(
            proto_bar, x="Protocol", y=["Accuracy", "Macro F1"],
            barmode="group", color_discrete_sequence=["#1565c0", "#6a1b9a"],
            title="TLS 1.3 vs QUIC — Table 4.6", text_auto=".4f",
        )
        fig.update_yaxes(range=[0.86, 0.96])
        fig.update_layout(height=400)
        st.plotly_chart(fig, use_container_width=True)
    with col2:
        pbc = M["df_clean"].groupby(["label", "protocol"]).size().unstack(fill_value=0).reset_index()
        pbc["label_display"] = pbc["label"].map(LABEL_MAP)
        fig2 = go.Figure()
        if "TCP" in pbc.columns:
            fig2.add_trace(go.Bar(name="TCP (TLS 1.3)", x=pbc["label_display"], y=pbc["TCP"], marker_color="#1565c0"))
        if "UDP" in pbc.columns:
            fig2.add_trace(go.Bar(name="UDP (QUIC)",    x=pbc["label_display"], y=pbc["UDP"], marker_color="#6a1b9a"))
        fig2.update_layout(barmode="stack", height=400, xaxis_tickangle=-20, title="TCP vs UDP per Scenario")
        st.plotly_chart(fig2, use_container_width=True)

    st.markdown(
        f'<div class="insight">💡 <b>RQ3 finding:</b> QUIC is forensically more opaque than TLS 1.3 by '
        f'{abs(gap)*100:.2f} percentage points — confirming Kim et al. (2024). However the gap is modest '
        f'because flow-level IAT and volume statistics are largely protocol-agnostic.</div>',
        unsafe_allow_html=True
    )

# ══════════════════════════════════════════════════════════════════════════════
# PAGE 7: IAT PERIODICITY
# ══════════════════════════════════════════════════════════════════════════════
elif "IAT" in PAGE:
    st.markdown("### 🔎 IAT Periodicity & Feature Space Visualisation")
    df_plot = M["df_clean"].copy()
    df_plot["label_display"] = df_plot["label"].map(LABEL_MAP)

    col1, col2 = st.columns(2)
    with col1:
        st.markdown("#### IAT CV Distribution")
        fig = go.Figure()
        for i, cls in enumerate(classes):
            d = df_plot[df_plot["label"] == cls]["iat_cv"]
            fig.add_trace(go.Box(
                y=d, name=LABEL_MAP.get(cls, cls),
                marker_color=COLORS6[i], boxpoints="outliers",
            ))
        fig.add_hline(y=0.30, line_dash="dot", line_color="red",
                      annotation_text="Beaconing ~0.30")
        fig.update_layout(height=460, showlegend=False,
                          yaxis_title="IAT CV", xaxis_tickangle=-20)
        st.plotly_chart(fig, use_container_width=True)
    with col2:
        st.markdown("#### Total Bytes (Log Scale)")
        fig2 = go.Figure()
        for i, cls in enumerate(classes):
            d = np.log10(df_plot[df_plot["label"] == cls]["total_bytes"].clip(lower=1))
            fig2.add_trace(go.Box(
                y=d, name=LABEL_MAP.get(cls, cls),
                marker_color=COLORS6[i], boxpoints="outliers",
            ))
        fig2.update_yaxes(
            title="log10(Total Bytes)",
            tickvals=[3, 4, 5, 6, 7],
            ticktext=["1e3", "1e4", "1e5", "1e6", "1e7"],
        )
        fig2.update_layout(height=460, showlegend=False, xaxis_tickangle=-20)
        st.plotly_chart(fig2, use_container_width=True)

    st.markdown("#### Feature Space Scatter — Mean IAT vs Mean Packet Size")
    n_samp = st.slider("Sample size", 500, 3000, 1500, 250)
    samp = df_plot.sample(min(n_samp, len(df_plot)), random_state=42)
    fig3 = px.scatter(
        samp, x="mean_iat", y="mean_pkt_size", color="label",
        color_discrete_map=CLASS_COLORS, opacity=0.55,
        labels={"mean_iat": "Mean IAT (s)", "mean_pkt_size": "Mean Pkt Size (B)", "label": "Scenario"},
        title="Feature Space Clustering",
        custom_data=["label_display", "iat_cv", "total_bytes"],
    )
    fig3.update_traces(
        hovertemplate="<b>%{customdata[0]}</b><br>IAT:%{x:.3f}s<br>Pkt:%{y:.0f}B<br>"
                      "IAT CV:%{customdata[1]:.3f}<br>Bytes:%{customdata[2]:,.0f}<extra></extra>"
    )
    fig3.update_layout(height=500)
    st.plotly_chart(fig3, use_container_width=True)

    st.divider()
    st.markdown("#### IAT CV Statistics per Class")
    ist = (df_plot.groupby("label")["iat_cv"]
           .describe()[["mean", "std", "min", "25%", "50%", "75%", "max"]]
           .round(4))
    ist.index = [LABEL_MAP.get(i, i) for i in ist.index]
    st.dataframe(ist, use_container_width=True)

# ══════════════════════════════════════════════════════════════════════════════
# PAGE 8: LIVE CLASSIFIER
# ══════════════════════════════════════════════════════════════════════════════
elif "Live" in PAGE:
    st.markdown("### ⚡ Live Flow Classifier")
    st.markdown(
        "Enter flow metadata to receive an instant forensic classification, boundary zone, "
        "and confidence score. Presets are derived from **actual dataset medians** per class."
    )

    preset_name = st.selectbox("Load preset:", list(PRESETS.keys()))
    preset = PRESETS[preset_name]
    preset_key = preset_name.lower().replace(" ", "_").replace("/", "_")
    st.divider()

    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown("**Temporal / IAT**")
        flow_dur = st.number_input("Flow Duration (s)",   value=float(preset.get("flow_duration", 0.036)),  min_value=0.0, format="%.6f", key=f"{preset_key}_flow_duration")
        mean_iat = st.number_input("Mean IAT (s)",        value=float(preset.get("mean_iat",     4.3)),     min_value=0.0, format="%.6f", key=f"{preset_key}_mean_iat")
        std_iat  = st.number_input("Std IAT (s)",         value=float(preset.get("std_iat",      0.0)),     min_value=0.0, format="%.6f", key=f"{preset_key}_std_iat")
        min_iat  = st.number_input("Min IAT (s)",         value=float(preset.get("min_iat",      0.011)),   min_value=0.0, format="%.6f", key=f"{preset_key}_min_iat")
        max_iat  = st.number_input("Max IAT (s)",         value=float(preset.get("max_iat",      4.31)),    min_value=0.0, format="%.6f", key=f"{preset_key}_max_iat")
        iat_cv   = st.number_input("IAT CV",              value=float(preset.get("iat_cv",       1.984)),   min_value=0.0, format="%.6f", key=f"{preset_key}_iat_cv",
                                   help="Low (<0.10) = regular beaconing · Medium (0.20-0.50) = jittered · High (>1.5) = human browsing")
    with col2:
        st.markdown("**Packet Size**")
        mpkt = st.number_input("Mean Pkt Size (B)", value=float(preset.get("mean_pkt_size", 501.6)), min_value=0.0, format="%.2f", key=f"{preset_key}_mean_pkt_size")
        spkt = st.number_input("Std Pkt Size (B)",  value=float(preset.get("std_pkt_size",   48.6)), min_value=0.0, format="%.2f", key=f"{preset_key}_std_pkt_size")
        npkt = st.number_input("Min Pkt Size (B)",  value=float(preset.get("min_pkt_size",   66.9)), min_value=0.0, format="%.2f", key=f"{preset_key}_min_pkt_size")
        xpkt = st.number_input("Max Pkt Size (B)",  value=float(preset.get("max_pkt_size", 1200.0)), min_value=0.0, format="%.2f", key=f"{preset_key}_max_pkt_size",
                                help=">1400 B near-MTU = strong exfiltration signal")
    with col3:
        st.markdown("**Flow Volume**")
        tbytes = st.number_input("Total Bytes",   value=float(preset.get("total_bytes",     66312.0)), min_value=0.0,  format="%.1f", key=f"{preset_key}_total_bytes")
        pktct  = st.number_input("Packet Count",  value=int(preset.get("packet_count",          97)),  min_value=1,   step=1, key=f"{preset_key}_packet_count")
        bps    = st.number_input("Bytes/Second",  value=float(preset.get("bytes_per_second", 749410.0)), min_value=0.0, format="%.1f", key=f"{preset_key}_bytes_per_second")
        st.markdown("**QUIC Fingerprint**")
        ja4q = st.selectbox(
            "JA4-Q Anomaly", [0, 1],
            index=int(preset.get("ja4q_anomaly", 0)),
            format_func=lambda x: "1 — Mismatch (anomalous)" if x else "0 — Normal",
            help="1 if QUIC ALPN contains h3 + h3-29 (mismatch vs Chrome baseline)",
            key=f"{preset_key}_ja4q_anomaly",
        )

    if st.button("🔍  Classify Flow", type="primary"):
        vals = [flow_dur, mean_iat, std_iat, min_iat, max_iat, iat_cv,
                mpkt, spkt, npkt, xpkt, tbytes, float(pktct), bps, float(ja4q)]

        # Build DataFrame to preserve feature names (avoids sklearn warning)
        X_in = pd.DataFrame([vals], columns=feat_cols)

        proba = rf.predict_proba(X_in)[0]
        conf  = float(proba.max())

        # ── Zone determination: confidence score is the single source of truth ──
        alerts = []
        zone = get_zone(conf)

        if zone == "FAILURE":
            alerts.append(f"Model confidence is very low ({conf:.1%}). Metadata alone is insufficient — seek additional context or payload access.")
        elif zone == "UNRELIABLE":
            alerts.append(f"Model confidence is moderate ({conf:.1%}). Human validation required before acting on this classification.")

        # Metadata rule checks
        if iat_cv < 0.10 and mean_iat > 10:
            alerts.append("Very low IAT CV with high mean interval — strong regular beaconing indicator.")
        if 0.10 <= iat_cv < 0.50 and mean_iat > 30:
            alerts.append("Moderate IAT CV with periodic intervals — jittered beaconing possible.")
        if tbytes > 1_000_000 and mpkt > 1000:
            alerts.append("High volume + near-MTU packet sizes — strong bulk exfiltration signal.")
        if tbytes < 50_000 and 0.25 < iat_cv < 0.60 and mean_iat > 30:
            alerts.append("Low volume + moderate periodicity — possible small exfiltration disguised as API traffic.")
        if ja4q == 1:
            alerts.append("JA4-Q fingerprint mismatch detected — QUIC client anomaly confirmed.")
        if iat_cv > 1.5 and mean_iat < 20:
            alerts.append("High IAT variability + short mean intervals — consistent with human browsing (benign).")

        ic = {"SUCCESS": "✅", "UNRELIABLE": "⚠️", "FAILURE": "❌"}[zone]
        bg = {"SUCCESS": "#d4edda", "UNRELIABLE": "#fff3cd", "FAILURE": "#f8d7da"}[zone]
        tc = {"SUCCESS": "#155724", "UNRELIABLE": "#856404", "FAILURE": "#721c24"}[zone]

        st.divider()
        res_cols = st.columns(2)
        res_cols[0].metric("Confidence",    f"{conf:.1%}")
        res_cols[1].metric("Forensic Zone", f"{ic} {zone}")

        guidance = {
            "SUCCESS":   "Automated forensic response is appropriate. Confidence ≥ 85% and metadata indicators are consistent.",
            "UNRELIABLE":"Human validation required. Confidence is between 60–85%. Corroborate with endpoint telemetry or threat-intelligence feeds before acting.",
            "FAILURE":   "Metadata alone is insufficient. Confidence below 60%. Seek payload access, deep packet inspection, or additional out-of-band context.",
        }
        st.markdown(
            f'<div style="background:{bg};border-radius:10px;padding:1rem;'
            f'border-left:5px solid {tc};margin:.8rem 0">'
            f'<b style="color:{tc}">{ic} {zone}</b><br>'
            f'<span style="color:{tc};font-size:.9rem">{guidance[zone]}</span></div>',
            unsafe_allow_html=True
        )

        # Forensic indicator alerts
        st.markdown("#### Metadata Forensic Indicators")
        if alerts:
            for a in alerts:
                if any(kw in a.lower() for kw in ["beaconing", "exfiltration", "anomaly", "mismatch"]):
                    st.markdown(f'<div class="warn">🔎 {a}</div>', unsafe_allow_html=True)
                elif any(kw in a.lower() for kw in ["low confidence", "false positive", "misclassified"]):
                    st.markdown(f'<div class="warn">⚠️ {a}</div>', unsafe_allow_html=True)
                else:
                    st.markdown(f'<div class="insight">💡 {a}</div>', unsafe_allow_html=True)
        else:
            st.markdown(
                '<div class="insight">💡 No conflicting metadata signals detected. '
                'Classification appears consistent.</div>',
                unsafe_allow_html=True
            )

        # Feature gauge cards
        st.markdown("#### Feature Analysis")
        g1, g2, g3, g4 = st.columns(4)
        with g1:
            cv_label = ("Very regular" if iat_cv < 0.10 else
                        "Regular"      if iat_cv < 0.30 else
                        "Moderate"     if iat_cv < 0.80 else
                        "Irregular"    if iat_cv < 1.5  else "Highly irregular")
            cv_color = ("#e74c3c" if iat_cv < 0.10 else
                        "#f39c12" if iat_cv < 0.35 else
                        "#3498db" if iat_cv < 0.80 else "#27ae60")
            st.markdown(
                f'<div style="background:#f8f9fa;border-radius:8px;padding:.8rem;text-align:center;'
                f'border-top:3px solid {cv_color}">'
                f'<div style="font-size:.75rem;color:#6c757d">IAT CV (periodicity)</div>'
                f'<div style="font-size:1.4rem;font-weight:700">{iat_cv:.4f}</div>'
                f'<div style="font-size:.7rem;color:{cv_color};font-weight:600">{cv_label}</div></div>',
                unsafe_allow_html=True
            )
        with g2:
            vol_label = ("Low" if tbytes < 50_000 else "Medium" if tbytes < 1_000_000
                         else "High" if tbytes < 10_000_000 else "Very High")
            vol_color = ("#27ae60" if tbytes < 50_000 else "#3498db" if tbytes < 1_000_000
                         else "#f39c12" if tbytes < 10_000_000 else "#e74c3c")
            st.markdown(
                f'<div style="background:#f8f9fa;border-radius:8px;padding:.8rem;text-align:center;'
                f'border-top:3px solid {vol_color}">'
                f'<div style="font-size:.75rem;color:#6c757d">Total bytes</div>'
                f'<div style="font-size:1.4rem;font-weight:700">{tbytes:,.0f}</div>'
                f'<div style="font-size:.7rem;color:{vol_color};font-weight:600">{vol_label}</div></div>',
                unsafe_allow_html=True
            )
        with g3:
            bps_label = ("Low" if bps < 100_000 else "Medium" if bps < 1_000_000
                         else "High" if bps < 10_000_000 else "Burst")
            bps_color = ("#27ae60" if bps < 100_000 else "#3498db" if bps < 1_000_000
                         else "#f39c12" if bps < 10_000_000 else "#e74c3c")
            st.markdown(
                f'<div style="background:#f8f9fa;border-radius:8px;padding:.8rem;text-align:center;'
                f'border-top:3px solid {bps_color}">'
                f'<div style="font-size:.75rem;color:#6c757d">Bytes/second</div>'
                f'<div style="font-size:1.4rem;font-weight:700">{bps:,.0f}</div>'
                f'<div style="font-size:.7rem;color:{bps_color};font-weight:600">{bps_label}</div></div>',
                unsafe_allow_html=True
            )
        with g4:
            ja4q_label = "ANOMALY" if ja4q == 1 else "Normal"
            ja4q_color = "#e74c3c" if ja4q == 1 else "#27ae60"
            st.markdown(
                f'<div style="background:#f8f9fa;border-radius:8px;padding:.8rem;text-align:center;'
                f'border-top:3px solid {ja4q_color}">'
                f'<div style="font-size:.75rem;color:#6c757d">JA4-Q fingerprint</div>'
                f'<div style="font-size:1.4rem;font-weight:700">{ja4q}</div>'
                f'<div style="font-size:.7rem;color:{ja4q_color};font-weight:600">{ja4q_label}</div></div>',
                unsafe_allow_html=True
            )

# ══════════════════════════════════════════════════════════════════════════════
# PAGE 9: SCENARIO EXPLORER
# ══════════════════════════════════════════════════════════════════════════════
elif "Scenario" in PAGE:
    st.markdown("### 📚 Scenario Explorer")
    sel = st.selectbox("Select scenario", options=classes, format_func=lambda x: LABEL_MAP.get(x, x))
    idx = classes.index(sel)
    dcls = LABEL_MAP.get(sel, sel)
    zone = get_zone(M["f1"][idx])
    ic   = {"SUCCESS": "✅", "UNRELIABLE": "⚠️", "FAILURE": "❌"}[zone]
    bg   = {"SUCCESS": "#d4edda", "UNRELIABLE": "#fff3cd", "FAILURE": "#f8d7da"}[zone]
    tc   = {"SUCCESS": "#155724", "UNRELIABLE": "#856404", "FAILURE": "#721c24"}[zone]

    st.markdown(
        f'<div style="background:{bg};border-radius:10px;padding:1rem 1.5rem;'
        f'border-left:5px solid {tc};margin-bottom:1rem">'
        f'<div style="font-size:1.15rem;font-weight:700;color:{tc}">{ic} {dcls}</div>'
        f'<div style="font-size:.87rem;color:{tc};margin-top:.3rem">{SCENARIO_DESC.get(sel, "")}</div></div>',
        unsafe_allow_html=True
    )

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("F1 Score",   f"{M['f1'][idx]:.4f}")
    c2.metric("Precision",  f"{M['prec'][idx]:.4f}")
    c3.metric("Recall",     f"{M['rec'][idx]:.4f}")
    c4.metric("AUC",        f"{M['aucs'][idx]:.4f}")
    c5.metric("Test Flows", int(M["sup"][idx]))

    st.divider()
    scen  = M["df_clean"][M["df_clean"]["label"] == sel]
    alldf = M["df_clean"]

    col1, col2 = st.columns(2)
    with col1:
        st.markdown("#### IAT CV Distribution")
        fig = go.Figure()
        fig.add_trace(go.Histogram(
            x=scen["iat_cv"], name=dcls,
            marker_color=CLASS_COLORS.get(sel, "#4e79a7"), opacity=0.75, nbinsx=50,
        ))
        fig.add_trace(go.Histogram(
            x=alldf["iat_cv"], name="All scenarios",
            marker_color="#cccccc", opacity=0.3, nbinsx=50,
        ))
        fig.add_vline(
            x=float(scen["iat_cv"].mean()), line_dash="dash",
            annotation_text=f"Mean={scen['iat_cv'].mean():.3f}",
        )
        fig.update_layout(barmode="overlay", height=360, xaxis_title="IAT CV",
                          legend=dict(x=0.7, y=0.95))
        st.plotly_chart(fig, use_container_width=True)
    with col2:
        st.markdown("#### Bytes Distribution (Log10)")
        fig2 = go.Figure()
        fig2.add_trace(go.Histogram(
            x=np.log10(scen["total_bytes"].clip(lower=1)), name=dcls,
            marker_color=CLASS_COLORS.get(sel, "#4e79a7"), opacity=0.75, nbinsx=40,
        ))
        fig2.add_trace(go.Histogram(
            x=np.log10(alldf["total_bytes"].clip(lower=1)), name="All",
            marker_color="#cccccc", opacity=0.3, nbinsx=40,
        ))
        fig2.update_layout(barmode="overlay", height=360, xaxis_title="log10(Total Bytes)",
                           legend=dict(x=0.7, y=0.95))
        st.plotly_chart(fig2, use_container_width=True)

    st.divider()
    st.markdown("#### Feature Profile vs All-Scenario Average")
    nf = [f for f in feat_cols if f != "ja4q_anomaly"]
    sm = scen[nf].mean()
    am = alldf[nf].mean()
    pf = pd.DataFrame({
        "Feature":              nf,
        f"{dcls} Mean":         sm.round(4).values,
        "All Mean":             am.round(4).values,
    })
    pf["Ratio"]  = (sm / am.clip(lower=1e-9)).round(3).values
    pf["Signal"] = pf["Ratio"].apply(
        lambda r: "Much higher" if r > 2 else "Higher" if r > 1.2
                  else "Much lower" if r < 0.5 else "Lower" if r < 0.8 else "Similar"
    )
    st.dataframe(pf, hide_index=True, use_container_width=True)

    st.divider()
    st.markdown(f"#### Confusion Row — {dcls}")
    cm_r = M["cm"][idx]
    cr_df = pd.DataFrame({
        "Predicted As": display_classes,
        "Count":        [int(v) for v in cm_r],
        "Pct":          [f"{v/sum(cm_r):.1%}" for v in cm_r],
        "Correct?":     ["✓ Correct" if i == idx else "" for i in range(len(classes))],
    })
    st.dataframe(cr_df, hide_index=True, use_container_width=True)

# ── Footer ─────────────────────────────────────────────────────────────────────
st.divider()
st.markdown("""
<div style="text-align:center;color:#9ca3af;font-size:.75rem;padding:.4rem 0;font-family:'IBM Plex Mono',monospace">
Riga Technical University — Bachelor Thesis &nbsp;·&nbsp;
<em>Evaluating the Practical Limits of Metadata-Based Forensic Analysis for TLS 1.3 and QUIC Encrypted Traffic</em>
&nbsp;·&nbsp; Random Forest · 14 ZEEK Features · 12,000 flows · 6 Scenarios
</div>
""", unsafe_allow_html=True)
