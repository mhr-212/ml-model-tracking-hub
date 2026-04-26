"""
src/monitoring/dashboard.py — Streamlit metrics dashboard.

Provides a real-time, auto-refreshing Streamlit dashboard for:
  • Browsing experiments and runs
  • Visualising metric trends over time
  • Comparing models side-by-side (radar chart)
  • Inspecting run parameters and tags

Usage
-----
    streamlit run src/monitoring/dashboard.py

Environment
-----------
    MLFLOW_TRACKING_URI — MLflow server URI (default: http://localhost:5000)
"""

from __future__ import annotations

import time
from datetime import datetime

import mlflow
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from mlflow.tracking import MlflowClient

from src.config import settings

# ── Page config ──────────────────────────────────────────────────────────
st.set_page_config(
    page_title="ML Model Performance Dashboard",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ── Custom CSS ───────────────────────────────────────────────────────────
st.markdown(
    """
    <style>
    .stMetric { background: #1e213a; border-radius: 12px; padding: 16px; }
    .stMetric label { font-size: 0.8rem; color: #8892b0; }
    h1, h2, h3 { color: #ccd6f6; }
    .sidebar .sidebar-content { background: #0a192f; }
    </style>
    """,
    unsafe_allow_html=True,
)

# ── MLflow client ────────────────────────────────────────────────────────
@st.cache_resource
def get_client() -> MlflowClient:
    mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
    return MlflowClient(tracking_uri=settings.mlflow_tracking_uri)


client = get_client()


# ── Data fetching ─────────────────────────────────────────────────────────
@st.cache_data(ttl=settings.dashboard_refresh_interval)
def fetch_experiments() -> list[dict]:
    return [
        {"experiment_id": e.experiment_id, "name": e.name}
        for e in client.search_experiments()
        if e.name != "Default"
    ]


@st.cache_data(ttl=settings.dashboard_refresh_interval)
def fetch_runs(experiment_ids: list[str]) -> pd.DataFrame:
    if not experiment_ids:
        return pd.DataFrame()
    return mlflow.search_runs(
        experiment_ids=experiment_ids,
        order_by=["start_time DESC"],
        max_results=200,
    )


# ── Sidebar ───────────────────────────────────────────────────────────────
with st.sidebar:
    st.image(
        "https://mlflow.org/docs/latest/_static/MLflow-logo-final-black.png",
        width=140,
    )
    st.title("🤖 MLOps Dashboard")
    st.divider()

    experiments = fetch_experiments()
    exp_names = [e["name"] for e in experiments]
    exp_map = {e["name"]: e["experiment_id"] for e in experiments}

    if not exp_names:
        st.warning("No experiments found. Run an experiment first.")
        st.stop()

    selected_exps = st.multiselect(
        "Experiments",
        options=exp_names,
        default=exp_names[:1],
    )
    selected_ids = [exp_map[n] for n in selected_exps]

    st.divider()
    top_n = st.slider("Max runs to display", min_value=5, max_value=100, value=20)
    auto_refresh = st.toggle("Auto-refresh", value=True)
    refresh_interval = st.number_input(
        "Refresh every (s)", min_value=10, max_value=300,
        value=settings.dashboard_refresh_interval,
    )
    st.divider()
    if st.button("🔄 Refresh now", use_container_width=True):
        st.cache_data.clear()
        st.rerun()


# ── Main content ──────────────────────────────────────────────────────────
st.title("📊 ML Model Performance Dashboard")
st.caption(f"Last updated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

runs_df = fetch_runs(selected_ids)

if runs_df.empty:
    st.info("No runs yet. Run some experiments and refresh.")
    st.stop()

runs_df = runs_df.head(top_n)

# ── KPI cards ─────────────────────────────────────────────────────────────
metric_cols_raw = [c for c in runs_df.columns if c.startswith("metrics.")]

col1, col2, col3, col4 = st.columns(4)
col1.metric("Total Runs", len(runs_df))
col2.metric(
    "Finished",
    int((runs_df["status"] == "FINISHED").sum()),
)
col3.metric(
    "Failed",
    int((runs_df["status"] == "FAILED").sum()),
)
if metric_cols_raw:
    best_metric_col = metric_cols_raw[0]
    best_val = runs_df[best_metric_col].dropna().max()
    col4.metric(f"Best {best_metric_col.replace('metrics.', '')}", f"{best_val:.4f}")

st.divider()

# ── Tabs ──────────────────────────────────────────────────────────────────
tab_table, tab_trends, tab_compare, tab_params = st.tabs(
    ["📋 Runs Table", "📈 Metric Trends", "🕸 Model Comparison", "⚙️ Parameters"]
)

# ━━━ Tab 1: Runs Table ───────────────────────────────────────────────────
with tab_table:
    display_cols = ["run_id", "status"] + metric_cols_raw[:6]
    display_cols = [c for c in display_cols if c in runs_df.columns]
    styled = runs_df[display_cols].copy()
    styled.columns = [c.replace("metrics.", "") for c in styled.columns]
    st.dataframe(styled, use_container_width=True, height=420)

# ━━━ Tab 2: Metric Trends ────────────────────────────────────────────────
with tab_trends:
    if not metric_cols_raw:
        st.warning("No metric columns found in runs.")
    else:
        chosen_metric = st.selectbox(
            "Select metric",
            options=[c.replace("metrics.", "") for c in metric_cols_raw],
        )
        metric_col = f"metrics.{chosen_metric}"

        trend_df = runs_df[["start_time", metric_col, "run_id"]].dropna().copy()
        trend_df["start_time"] = pd.to_datetime(trend_df["start_time"], unit="ms", errors="coerce")
        trend_df = trend_df.sort_values("start_time")

        fig = px.line(
            trend_df,
            x="start_time",
            y=metric_col,
            hover_data=["run_id"],
            markers=True,
            title=f"{chosen_metric} over time",
            template="plotly_dark",
            color_discrete_sequence=["#64ffda"],
        )
        fig.update_layout(yaxis_title=chosen_metric, xaxis_title="Run Time")
        st.plotly_chart(fig, use_container_width=True)

        # Distribution
        hist_fig = px.histogram(
            trend_df,
            x=metric_col,
            nbins=20,
            title=f"{chosen_metric} distribution",
            template="plotly_dark",
            color_discrete_sequence=["#ccd6f6"],
        )
        st.plotly_chart(hist_fig, use_container_width=True)

# ━━━ Tab 3: Model Comparison Radar ───────────────────────────────────────
with tab_compare:
    if len(metric_cols_raw) < 2:
        st.info("Need at least 2 metric columns for radar comparison.")
    else:
        radar_metrics = st.multiselect(
            "Metrics for radar chart",
            options=[c.replace("metrics.", "") for c in metric_cols_raw],
            default=[c.replace("metrics.", "") for c in metric_cols_raw[:4]],
        )
        top_runs = runs_df.head(6)

        if radar_metrics and not top_runs.empty:
            fig_radar = go.Figure()
            for _, row in top_runs.iterrows():
                values = []
                for m in radar_metrics:
                    val = row.get(f"metrics.{m}", 0) or 0
                    values.append(float(val))
                run_label = str(row.get("tags.mlflow.runName", row["run_id"]))[:20]
                fig_radar.add_trace(go.Scatterpolar(
                    r=values + [values[0]],
                    theta=radar_metrics + [radar_metrics[0]],
                    fill="toself",
                    name=run_label,
                    opacity=0.7,
                ))
            fig_radar.update_layout(
                polar=dict(radialaxis=dict(visible=True)),
                showlegend=True,
                title="Model Comparison — Radar Chart",
                template="plotly_dark",
            )
            st.plotly_chart(fig_radar, use_container_width=True)

# ━━━ Tab 4: Parameters ───────────────────────────────────────────────────
with tab_params:
    param_cols = [c for c in runs_df.columns if c.startswith("params.")]
    if not param_cols:
        st.info("No parameter columns found.")
    else:
        param_display = runs_df[["run_id"] + param_cols].copy()
        param_display.columns = [c.replace("params.", "") for c in param_display.columns]
        st.dataframe(param_display, use_container_width=True, height=400)

# ── Auto-refresh ──────────────────────────────────────────────────────────
if auto_refresh:
    time.sleep(refresh_interval)
    st.rerun()
