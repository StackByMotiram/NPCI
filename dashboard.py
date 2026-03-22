"""
NPCI PS3 — AI-Powered Insider Threat Detection
Module: dashboard.py  (Streamlit)
Run:  streamlit run dashboard.py

FIXES applied:
 - All hover_data / color columns checked for existence before use
 - use_container_width replaced (compatible with all Streamlit versions)
 - Department heatmap only shown when department column exists
 - Upload section shows clear guide on which CERT files to upload
"""

import os, sys, warnings
warnings.filterwarnings("ignore")

try:
    import streamlit as st
    import plotly.express as px
    import plotly.graph_objects as go
    STREAMLIT_OK = True
except ImportError:
    STREAMLIT_OK = False

import pandas as pd
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data_pipeline import load_features, load_logs
from detection_engine import load_model, load_metrics, run_inference, RISK_THRESHOLDS

# ─── Palette ──────────────────────────────────────────────────────────────────
C = {
    "CRITICAL": "#FF2D2D", "HIGH": "#FF7A00", "MEDIUM": "#FFD700",
    "LOW": "#00D4AA",      "NORMAL": "#4CAF50",
    "bg": "#0D1117",       "card": "#161B22",  "border": "#30363D",
    "text": "#E6EDF3",     "accent": "#58A6FF",
}

# ─── Helper: safe plotly_chart (works with all Streamlit versions) ─────────────
def _chart(fig, key=None):
    """Render plotly figure; compatible with old & new Streamlit."""
    try:
        st.plotly_chart(fig, use_container_width=True, key=key)
    except TypeError:
        st.plotly_chart(fig, key=key)

def _dataframe(df, **kwargs):
    try:
        st.dataframe(df, use_container_width=True, **kwargs)
    except TypeError:
        st.dataframe(df, **kwargs)

def _button(label, **kwargs):
    try:
        return st.button(label, use_container_width=True, **kwargs)
    except TypeError:
        return st.button(label, **kwargs)

# ─── Helper: safe column getter ───────────────────────────────────────────────
def col_or(df, *cols, default=0):
    """Return first existing column from df, or a Series of `default`."""
    for c in cols:
        if c in df.columns:
            return df[c]
    return pd.Series(default, index=df.index)

def has(df, *cols):
    return all(c in df.columns for c in cols)

# ─── Page setup ───────────────────────────────────────────────────────────────
def page_config():
    st.set_page_config(
        page_title="InsightGuard – CERT Insider Threat",
        page_icon="🛡️", layout="wide",
        initial_sidebar_state="expanded")
    st.markdown("""
    <style>
    .stApp{background:#0D1117;color:#E6EDF3}
    .block-container{padding-top:1rem}
    h1,h2,h3{color:#E6EDF3!important}
    div[data-testid="metric-container"]{
        background:#161B22;border:1px solid #30363D;
        border-radius:8px;padding:14px}
    .stSidebar{background:#0D1117!important}
    .al-c{border-left:4px solid #FF2D2D;background:#1A0000;
          padding:10px;border-radius:4px;margin:5px 0}
    .al-h{border-left:4px solid #FF7A00;background:#1A0800;
          padding:10px;border-radius:4px;margin:5px 0}
    .al-m{border-left:4px solid #FFD700;background:#181200;
          padding:10px;border-radius:4px;margin:5px 0}
    </style>""", unsafe_allow_html=True)

def sidebar():
    with st.sidebar:
        st.markdown("## 🛡️ InsightGuard")
        st.caption("CERT r4.2 Insider Threat Platform")
        st.markdown("---")
        page = st.radio("Navigate", [
            "📊 Overview",
            "🚨 Live Alerts",
            "👤 User Drill-Down",
            "📈 Behavioral Trends",
            "🗂️ CERT Data Explorer",
            "🔬 Model Performance",
            "⚙️ System Controls",
        ])
        st.markdown("---")
        st.caption("NPCI Hackathon PS3 · Team FitCoders")
        return page

# ─── Data loader ──────────────────────────────────────────────────────────────
@st.cache_data(ttl=300)
def get_data():
    feats   = load_features()
    logs    = load_logs()
    metrics = load_metrics()
    if not feats.empty and load_model("ensemble_detector"):
        try:
            results = run_inference(feats)
        except Exception as e:
            st.warning(f"Inference skipped: {e}")
            results = _fallback_results(feats)
    else:
        results = _fallback_results(feats)
    return feats, logs, results, metrics

def _fallback_results(feats):
    r = feats.copy()
    r["risk_score"]       = r.get("risk_score_raw", pd.Series(0, index=r.index))
    r["predicted_threat"] = 0
    r["risk_level"]       = "NORMAL"
    return r

# ─── Badge ────────────────────────────────────────────────────────────────────
def badge(level):
    col = C.get(level, "#888")
    return (f'<span style="background:{col};color:#000;padding:1px 7px;'
            f'border-radius:3px;font-size:11px;font-weight:bold">{level}</span>')

# ─── Dark chart layout ────────────────────────────────────────────────────────
DARK = dict(plot_bgcolor="#161B22", paper_bgcolor="#161B22",
            margin=dict(t=40, b=10),
            font=dict(color="#E6EDF3"))

# ─────────────────────────────────────────────────────────────────────────────
# PAGE 1 — Overview
# ─────────────────────────────────────────────────────────────────────────────
def pg_overview(results, logs, metrics):
    st.markdown("## 📊 Security Operations Overview — CERT r4.2")

    if results.empty:
        st.warning("No data loaded yet. Go to ⚙️ System Controls and run the pipeline.")
        return

    total = len(results)
    crit  = int((results["risk_level"] == "CRITICAL").sum())
    high  = int((results["risk_level"] == "HIGH").sum())
    med   = int((results["risk_level"] == "MEDIUM").sum())
    det   = int(results["predicted_threat"].sum())
    act   = int(results["is_threat"].sum()) if "is_threat" in results.columns else "N/A"

    c1,c2,c3,c4,c5,c6,c7 = st.columns(7)
    c1.metric("👥 Users",            total)
    c2.metric("🔴 Critical",          crit)
    c3.metric("🟠 High",              high)
    c4.metric("🟡 Medium",            med)
    c5.metric("🔍 Predicted Threats", det)
    c6.metric("✅ Actual Insiders",   str(act))
    c7.metric("📐 F1 Score",          metrics.get("f1_score", "N/A"))

    st.markdown("---")
    col1, col2 = st.columns(2)

    with col1:
        st.markdown("#### Risk Distribution")
        rc = (results["risk_level"]
              .value_counts()
              .reindex(["CRITICAL","HIGH","MEDIUM","LOW","NORMAL"], fill_value=0)
              .reset_index())
        rc.columns = ["Level", "Count"]
        fig = px.bar(rc, x="Level", y="Count", color="Level",
                     color_discrete_map=C, template="plotly_dark")
        fig.update_layout(**DARK, showlegend=False)
        _chart(fig, key="ov_risk_bar")

    with col2:
        st.markdown("#### Risk Score Histogram")
        fig2 = px.histogram(results, x="risk_score", nbins=50,
                            color_discrete_sequence=["#58A6FF"],
                            template="plotly_dark")
        for name, val in RISK_THRESHOLDS.items():
            fig2.add_vline(x=val, line_dash="dash",
                           line_color=C.get(name.upper(), "#888"),
                           annotation_text=name.upper(),
                           annotation_font_color="#E6EDF3")
        fig2.update_layout(**DARK)
        _chart(fig2, key="ov_hist")

    # Department heatmap — only if column exists
    if "department" in results.columns:
        st.markdown("#### Department Risk Heatmap")
        ph = results.groupby(["department","risk_level"]).size().reset_index(name="n")
        piv = ph.pivot(index="department", columns="risk_level", values="n").fillna(0)
        for lv in ["CRITICAL","HIGH","MEDIUM","LOW","NORMAL"]:
            if lv not in piv.columns:
                piv[lv] = 0
        piv = piv[["CRITICAL","HIGH","MEDIUM","LOW","NORMAL"]]
        fig3 = px.imshow(piv, text_auto=True, color_continuous_scale="Reds",
                         template="plotly_dark", aspect="auto")
        fig3.update_layout(**DARK)
        _chart(fig3, key="ov_heatmap")
    else:
        st.info("Department data not available (no LDAP files loaded). "
                "Add LDAP/*.csv to cert_data/ to enable department breakdown.")

# ─────────────────────────────────────────────────────────────────────────────
# PAGE 2 — Live Alerts
# ─────────────────────────────────────────────────────────────────────────────
def pg_alerts(results):
    st.markdown("## 🚨 Live Threat Alert Feed")

    if results.empty:
        st.warning("No data. Run the pipeline first.")
        return

    col1, col2 = st.columns([2, 1])
    with col1:
        levels = st.multiselect("Filter Risk Level",
                                ["CRITICAL","HIGH","MEDIUM","LOW"],
                                default=["CRITICAL","HIGH"])
    with col2:
        top_n = st.slider("Max Alerts", 10, 200, 50)

    filt = results[results["risk_level"].isin(levels)].head(top_n)
    st.markdown(f"**{len(filt)} alerts** — sorted by risk score ↓")

    for _, row in filt.iterrows():
        lvl   = row["risk_level"]
        uid   = str(row.get("user_id_hash", row.get("user_id","??")))[:8]
        dept  = row.get("department", "—") if "department" in row.index else "—"
        score = float(row.get("risk_score", 0))
        actual = int(row.get("is_threat", 0))
        cls   = {"CRITICAL":"al-c","HIGH":"al-h","MEDIUM":"al-m"}.get(lvl,"al-m")
        ico   = {"CRITICAL":"🔴","HIGH":"🟠","MEDIUM":"🟡","LOW":"🟢"}.get(lvl,"⚪")
        conf  = "✅ Confirmed Insider" if actual else "⚠️ Predicted"

        sigs = []
        if row.get("logon_ah", 0)       > 0: sigs.append("after-hours logins")
        if row.get("usb_total", 0)       > 0: sigs.append("USB usage")
        if row.get("http_uploadsite", 0) > 0: sigs.append("upload-site visits")
        if row.get("http_jobsite", 0)    > 0: sigs.append("job-site visits")
        if row.get("file_copy", 0)       > 0: sigs.append("file copies")
        if row.get("email_attachments", 0) > 5: sigs.append("bulk email attachments")
        sig_str = " · ".join(sigs) if sigs else "no strong signals"

        dept_str = f"Dept: <b>{dept}</b> &nbsp;|&nbsp;" if dept != "—" else ""
        st.markdown(f"""
        <div class="{cls}">
          {ico} <b>User {uid}***</b> &nbsp;|&nbsp;
          {dept_str}Score: <b>{score:.4f}</b> &nbsp;|&nbsp;
          {badge(lvl)} &nbsp;|&nbsp; {conf}<br>
          <small style="color:#8B949E">Signals: {sig_str}</small>
        </div>""", unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("#### Alert Table (Anonymized)")
    show_candidates = ["user_id_hash","department","role","risk_score","risk_level",
                       "logon_ah","usb_total","http_uploadsite","http_jobsite",
                       "email_attachments","file_copy","is_threat"]
    show = [c for c in show_candidates if c in filt.columns]
    _dataframe(filt[show].rename(columns={"user_id_hash":"User (Anon)"}))

# ─────────────────────────────────────────────────────────────────────────────
# PAGE 3 — User Drill-Down
# ─────────────────────────────────────────────────────────────────────────────
def pg_user(results, logs):
    st.markdown("## 👤 User Behavior Analysis")

    if results.empty:
        st.warning("No data. Run the pipeline first.")
        return

    top_users = results.sort_values("risk_score", ascending=False)
    uid = st.selectbox("Select User (sorted by risk ↓)", top_users["user_id"].tolist()[:100])
    row = results[results["user_id"] == uid].iloc[0]
    uid_disp = str(row.get("user_id_hash", uid))[:10] + "***"

    dept_info = f"Dept: **{row['department']}**" if "department" in row.index else ""
    role_info = f"| Role: **{row['role']}**"    if "role"       in row.index else ""
    st.markdown(f"### `{uid_disp}` {dept_info} {role_info}")

    c1,c2,c3,c4,c5 = st.columns(5)
    c1.metric("Risk Score",         f"{row.get('risk_score',0):.4f}")
    c2.metric("Risk Level",          row.get("risk_level","?"))
    c3.metric("USB Events",          int(row.get("usb_total",0)))
    c4.metric("After-Hrs Logons",    int(row.get("logon_ah",0)))
    c5.metric("Upload Site Visits",  int(row.get("http_uploadsite",0)))

    col1, col2 = st.columns(2)

    with col1:
        # Behavioral radar — only include dims with data
        dim_map = {
            "After-Hrs Logon":  "logon_ah_ratio",
            "USB Usage":        "usb_total_ratio",
            "Upload Sites":     "http_uploadsite_ratio",
            "Job Sites":        "http_jobsite_ratio",
            "Email Attachments":"email_attachments",
            "File Copy":        "file_copy",
            "File Delete":      "file_delete",
            "Logon Volume":     "logon_total",
        }
        cats, vals = [], []
        for label, key in dim_map.items():
            if key in results.columns:
                mx = float(results[key].max())
                val = min(float(row.get(key, 0)) / max(mx, 1e-9), 1.0)
                cats.append(label)
                vals.append(val)

        if cats:
            cats_c = cats + [cats[0]]
            vals_c = vals + [vals[0]]
            color  = C.get(str(row.get("risk_level","NORMAL")), "#58A6FF")
            fig = go.Figure(go.Scatterpolar(
                r=vals_c, theta=cats_c, fill="toself",
                line=dict(color=color)))
            fig.update_layout(
                polar=dict(bgcolor="#161B22",
                           radialaxis=dict(visible=True, range=[0,1], color="#8B949E"),
                           angularaxis=dict(color="#8B949E")),
                paper_bgcolor="#161B22",
                title=dict(text="Behavioral Profile", font_color="#E6EDF3"),
                margin=dict(t=40,b=10))
            _chart(fig, key="user_radar")
        else:
            st.info("Not enough feature data for radar chart.")

    with col2:
        if not logs.empty and "user_id" in logs.columns:
            ul = logs[logs["user_id"] == uid].copy()
            if not ul.empty and "timestamp" in ul.columns:
                ul["date"]   = pd.to_datetime(ul["timestamp"]).dt.date
                src_col = "source" if "source" in ul.columns else None
                if src_col:
                    daily = ul.groupby(["date","source"]).size().reset_index(name="events")
                    fig2 = px.bar(daily, x="date", y="events", color="source",
                                  title="Daily Activity by Source",
                                  template="plotly_dark",
                                  color_discrete_sequence=px.colors.qualitative.Plotly)
                else:
                    daily = ul.groupby("date").size().reset_index(name="events")
                    fig2 = px.bar(daily, x="date", y="events",
                                  title="Daily Activity Volume",
                                  template="plotly_dark",
                                  color_discrete_sequence=["#58A6FF"])
                fig2.update_layout(**DARK)
                _chart(fig2, key="user_daily")
            else:
                st.info("No timeline data for this user.")
        else:
            st.info("Unified log not loaded. Re-run pipeline.")

    # Hourly pattern
    if not logs.empty and "user_id" in logs.columns:
        ul = logs[logs["user_id"] == uid].copy()
        if not ul.empty and "hour" in ul.columns:
            hc = ul.groupby("hour").size().reset_index(name="events")
            fig3 = px.bar(hc, x="hour", y="events",
                          title="Hourly Activity Pattern",
                          template="plotly_dark",
                          color="events", color_continuous_scale="Reds")
            fig3.add_vrect(x0=-0.5, x1=7.5,  fillcolor="#FF2D2D", opacity=0.07,
                           annotation_text="After Hrs", annotation_font_color="#FF7A00")
            fig3.add_vrect(x0=18.5, x1=23.5, fillcolor="#FF2D2D", opacity=0.07)
            fig3.update_layout(**DARK)
            _chart(fig3, key="user_hourly")

# ─────────────────────────────────────────────────────────────────────────────
# PAGE 4 — Behavioral Trends
# ─────────────────────────────────────────────────────────────────────────────
def pg_trends(results, logs):
    st.markdown("## 📈 Behavioral Trends — CERT Dataset")

    if logs.empty:
        st.warning("Unified log not found. Run data pipeline first.")
        return

    logs = logs.copy()
    logs["timestamp"] = pd.to_datetime(logs["timestamp"], errors="coerce")
    logs["date"]  = logs["timestamp"].dt.date
    logs["hour"]  = logs["timestamp"].dt.hour

    col1, col2 = st.columns(2)

    with col1:
        dv = logs.groupby(["date","is_threat"]).size().reset_index(name="events")
        dv["user_type"] = dv["is_threat"].map({0:"Normal",1:"Insider"})
        fig = px.line(dv, x="date", y="events", color="user_type",
                      color_discrete_map={"Normal":"#58A6FF","Insider":"#FF2D2D"},
                      title="Daily Events: Normal vs Insider",
                      template="plotly_dark")
        fig.update_layout(**DARK)
        _chart(fig, key="trend_daily")

    with col2:
        hd = logs.groupby(["hour","is_threat"]).size().reset_index(name="count")
        hd["user_type"] = hd["is_threat"].map({0:"Normal",1:"Insider"})
        fig2 = px.bar(hd, x="hour", y="count", color="user_type",
                      color_discrete_map={"Normal":"#58A6FF","Insider":"#FF2D2D"},
                      barmode="stack", title="Hourly Activity",
                      template="plotly_dark")
        fig2.update_layout(**DARK)
        _chart(fig2, key="trend_hourly")

    col3, col4 = st.columns(2)

    with col3:
        if "source" in logs.columns:
            sd = logs.groupby(["source","is_threat"]).size().reset_index(name="count")
            sd["user_type"] = sd["is_threat"].map({0:"Normal",1:"Insider"})
            fig3 = px.bar(sd, x="count", y="source", color="user_type",
                          orientation="h", barmode="group",
                          color_discrete_map={"Normal":"#58A6FF","Insider":"#FF2D2D"},
                          title="Events by Source Type",
                          template="plotly_dark")
            fig3.update_layout(**DARK)
            _chart(fig3, key="trend_source")
        else:
            st.info("Source column not available.")

    with col4:
        # Safe scatter — check columns exist before putting in hover_data
        x_col    = "logon_total" if "logon_total" in results.columns else "risk_score_raw"
        size_col = "usb_total"   if "usb_total"   in results.columns else None
        safe_hover = [c for c in ["department","role"] if c in results.columns]

        fig4 = px.scatter(
            results, x=x_col, y="risk_score",
            color="risk_level",
            color_discrete_map=C,
            size=size_col,
            hover_data=safe_hover if safe_hover else None,
            title=f"Risk Score vs {x_col}",
            template="plotly_dark",
        )
        fig4.update_layout(**DARK)
        _chart(fig4, key="trend_scatter")

# ─────────────────────────────────────────────────────────────────────────────
# PAGE 5 — CERT Data Explorer
# ─────────────────────────────────────────────────────────────────────────────
def pg_explorer(feats, logs):
    st.markdown("## 🗂️ CERT Dataset Explorer")

    tab1, tab2, tab3 = st.tabs(["Feature Matrix", "Unified Log Sample", "Column Stats"])

    with tab1:
        if feats.empty:
            st.info("No features loaded yet.")
        else:
            st.markdown(f"**{len(feats)} users × {feats.shape[1]} features**")
            search = st.text_input("Filter by User ID (partial match)")
            disp = feats if not search else feats[
                feats["user_id"].astype(str).str.contains(search, na=False)]
            hide  = ["user_id"]
            scols = [c for c in disp.columns if c not in hide]
            _dataframe(disp[scols].head(300))

    with tab2:
        if logs.empty:
            st.info("No unified log loaded. Run pipeline first.")
        else:
            src_opts = logs["source"].unique().tolist() if "source" in logs.columns else []
            if src_opts:
                sel = st.multiselect("Source", src_opts, default=src_opts)
                sub = logs[logs["source"].isin(sel)].head(500)
            else:
                sub = logs.head(500)
            st.markdown(f"Showing {len(sub):,} events")
            _dataframe(sub)

    with tab3:
        if feats.empty:
            st.info("No features loaded.")
        else:
            num = feats.select_dtypes(include=[np.number])
            st.markdown("**Numeric Feature Summary**")
            _dataframe(num.describe().T.round(2))

# ─────────────────────────────────────────────────────────────────────────────
# PAGE 6 — Model Performance
# ─────────────────────────────────────────────────────────────────────────────
def pg_model(metrics, results):
    st.markdown("## 🔬 Model Performance Report")

    if not metrics:
        st.warning("No metrics yet. Train the model first (⚙️ System Controls → Train Models).")
        return

    c1,c2,c3,c4,c5 = st.columns(5)
    c1.metric("Accuracy",  f"{metrics.get('accuracy',0):.4f}")
    c2.metric("Precision", f"{metrics.get('precision',0):.4f}")
    c3.metric("Recall",    f"{metrics.get('recall',0):.4f}")
    c4.metric("F1 Score",  f"{metrics.get('f1_score',0):.4f}")
    c5.metric("ROC AUC",   f"{metrics.get('roc_auc',0):.4f}")

    col1, col2 = st.columns(2)
    with col1:
        cm = metrics.get("confusion_matrix", [[0,0],[0,0]])
        cmdf = pd.DataFrame(cm,
                            index=["Actual Normal","Actual Insider"],
                            columns=["Pred Normal","Pred Insider"])
        fig = px.imshow(cmdf, text_auto=True, color_continuous_scale="Blues",
                        title="Confusion Matrix", template="plotly_dark")
        fig.update_layout(**DARK)
        _chart(fig, key="perf_cm")

    with col2:
        imp = metrics.get("top_features", {})
        if imp:
            idf = pd.DataFrame(list(imp.items()), columns=["Feature","Importance"])
            idf = idf.sort_values("Importance")
            fig2 = px.bar(idf, x="Importance", y="Feature", orientation="h",
                          color="Importance", color_continuous_scale="Blues",
                          title="Top Feature Importances (RF)",
                          template="plotly_dark")
            fig2.update_layout(**DARK)
            _chart(fig2, key="perf_feat")

    st.markdown("#### Full Classification Report")
    cr = metrics.get("classification_report", {})
    rows = [{**{"Class":k}, **{m: round(vv,4) for m,vv in v.items()}}
            for k,v in cr.items() if isinstance(v,dict)]
    if rows:
        _dataframe(pd.DataFrame(rows))

    st.info(
        f"**Dataset:** CERT r4.2 — {metrics.get('n_users',0)} users, "
        f"{metrics.get('n_threats',0)} insiders ({metrics.get('threat_pct',0):.2f}%) | "
        f"**Features:** {metrics.get('feature_count',0)} | "
        f"**Trained:** {metrics.get('trained_at','N/A')}"
    )

# ─────────────────────────────────────────────────────────────────────────────
# PAGE 7 — System Controls
# ─────────────────────────────────────────────────────────────────────────────
def pg_controls():
    st.markdown("## ⚙️ System Controls")

    # ── Which files to upload guide ───────────────────────────────────────────
    with st.expander("📂 Which files do I need? (Click to expand)", expanded=True):
        st.markdown("""
### Files required in `cert_data/` folder

| File | Where to get | What it contains |
|------|-------------|-----------------|
| `logon.csv` | Kaggle CERT r4.2 | User login/logoff events |
| `device.csv` | Kaggle CERT r4.2 | USB connect/disconnect |
| `http.csv` | Kaggle CERT r4.2 | Web browsing history |
| `email.csv` | Kaggle CERT r4.2 | Email send/receive |
| `file.csv` | Kaggle CERT r4.2 | File operations (copy, delete…) |
| `psychometric.csv` | Kaggle CERT r4.2 | Big-Five personality scores |
| `LDAP/` folder | Kaggle CERT r4.2 | Employee dept/role info |
| `answers.tar.bz2` | Kaggle CERT r4.2 | Ground-truth insider labels |

**Download:** https://www.kaggle.com/datasets/nitishabharathi/cert-insider-threat

**⚠️ Do NOT upload GymIndia.txt or other unrelated files.**
The upload below is for individual CERT-format CSV files only.

**No internet / just want to test?** Run `python main.py --demo` in terminal first —
it generates all required files automatically.
        """)

    st.markdown("---")
    st.markdown("### 🔄 Run Pipeline Steps")
    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("**Step 1 — Load & Process CERT Data**")
        if _button("🗄️ Run Data Pipeline"):
            with st.spinner("Processing CERT dataset…"):
                import data_pipeline as dp
                try:
                    feats, unified = dp.run_pipeline()
                    st.cache_data.clear()
                    st.success(f"✅ {len(feats)} users | {len(unified):,} log events")
                except Exception as e:
                    st.error(f"❌ Error: {e}")
                    st.markdown("**Tip:** Make sure cert_data/ contains CERT CSV files, "
                                "or run `python main.py --demo` first.")

    with col2:
        st.markdown("**Step 2 — Train Ensemble Models**")
        if _button("🤖 Train Models"):
            with st.spinner("Training…"):
                from detection_engine import train_and_evaluate
                from data_pipeline import load_features
                feats = load_features()
                if feats.empty:
                    st.error("Run Step 1 first.")
                else:
                    try:
                        m = train_and_evaluate(feats)
                        st.cache_data.clear()
                        st.success(f"✅ F1={m['f1_score']}  AUC={m['roc_auc']}")
                    except Exception as e:
                        st.error(f"❌ {e}")

    with col3:
        st.markdown("**Step 3 — Score All Users**")
        if _button("🔍 Run Inference"):
            with st.spinner("Scoring users…"):
                from detection_engine import run_inference
                from data_pipeline import load_features
                feats = load_features()
                if feats.empty:
                    st.error("No features found. Run Steps 1 & 2 first.")
                else:
                    try:
                        r = run_inference(feats)
                        st.cache_data.clear()
                        st.success(f"✅ {r['predicted_threat'].sum()} threats detected "
                                   f"across {len(r)} users")
                    except Exception as e:
                        st.error(f"❌ {e}")

    st.markdown("---")
    st.markdown("### 📤 Upload Individual CERT Log File")
    st.caption("Upload one CERT-format CSV (logon.csv, device.csv, http.csv, email.csv, or file.csv)")

    uf = st.file_uploader(
        "Upload a CERT CSV file",
        type=["csv"],
        help="Only CERT r4.2 CSV files are supported here. Do not upload .txt files."
    )

    if uf:
        try:
            parsed = pd.read_csv(uf, low_memory=False)
            parsed.columns = parsed.columns.str.strip().str.lower()
            st.success(f"✅ Parsed **{len(parsed):,} rows × {len(parsed.columns)} columns**")

            # Show column names so user can confirm it's a CERT file
            st.markdown("**Columns found:**")
            st.code(", ".join(parsed.columns.tolist()))

            # Warn if it doesn't look like a CERT file
            cert_cols = {"date","user","pc","activity","url","filename","to","from"}
            overlap = cert_cols & set(parsed.columns)
            if not overlap:
                st.warning("⚠️ This file doesn't look like a CERT dataset file. "
                           "Expected columns like: date, user, pc, activity, url…")
            else:
                st.info(f"✅ Recognized CERT columns: {', '.join(sorted(overlap))}")

            _dataframe(parsed.head(20))

            # Save to cert_data/
            save_path = os.path.join(
                os.path.dirname(os.path.abspath(__file__)),
                "cert_data", uf.name)
            if st.button(f"💾 Save as cert_data/{uf.name} and re-run pipeline"):
                parsed.to_csv(save_path, index=False)
                st.success(f"Saved to {save_path}. Now click 'Run Data Pipeline' above.")

        except Exception as e:
            st.error(f"❌ Could not parse file: {e}")
            st.markdown("**Expected format:** CSV with CERT r4.2 columns "
                        "(date, user, pc, activity, …). "
                        "This tool does not support .txt, .xlsx, or JSON files via upload.")

    st.markdown("---")
    st.markdown("### 🔒 Privacy & Security")
    st.markdown("""
    - All user IDs displayed as **SHA-256 pseudonymized hashes** (first 8 chars shown)
    - Raw identity stored only in local `data/` — never transmitted externally
    - Production deployment: **AES-256** encryption on stored CSVs recommended
    - Run dashboard behind **OAuth2 + HTTPS** reverse proxy in production
    """)

# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────
def main():
    if not STREAMLIT_OK:
        print("Install: pip install streamlit plotly")
        return
    page_config()
    page = sidebar()
    feats, logs, results, metrics = get_data()

    if   page == "📊 Overview":           pg_overview(results, logs, metrics)
    elif page == "🚨 Live Alerts":         pg_alerts(results)
    elif page == "👤 User Drill-Down":     pg_user(results, logs)
    elif page == "📈 Behavioral Trends":   pg_trends(results, logs)
    elif page == "🗂️ CERT Data Explorer": pg_explorer(feats, logs)
    elif page == "🔬 Model Performance":   pg_model(metrics, results)
    elif page == "⚙️ System Controls":    pg_controls()

if __name__ == "__main__":
    main()
