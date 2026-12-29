"""
AI-Based Network Congestion Prediction and Performance Optimization
Using Machine Learning — Streamlit Web Dashboard

Tech Stack:
- Python | CSV | Pandas & NumPy | Scikit-learn (DecisionTreeClassifier)
- Streamlit | Plotly

Run locally:
    streamlit run app.py
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import streamlit as st

from src.data_preprocessing import (
    EXPECTED_SCHEMA,
    NUMERIC_FEATURE_COLUMNS,
    TARGET_COLUMN,
    load_dataset,
    preprocess_dataset,
    validate_dataset,
)
from src.feature_selection import (
    FEATURE_METADATA,
    compute_feature_summary,
    get_feature_label,
    select_features,
)
from src.generate_dataset import DEFAULT_OUTPUT_PATH, save_synthetic_dataset
from src.model_training import (
    DEFAULT_MODEL_PATH,
    load_model_artifact,
    save_model_artifact,
    train_decision_tree,
)
from src.prediction import predict_batch, predict_congestion
from src.recommendations import (
    ADVISORY_DISCLAIMER,
    compute_link_risk_summary,
    generate_recommendations,
)
from src.visualization import (
    plot_actual_vs_predicted,
    plot_bandwidth_usage,
    plot_confusion_matrix,
    plot_congestion_distribution,
    plot_correlation_heatmap,
    plot_feature_importance,
    plot_latency_analysis,
    plot_link_comparison,
    plot_metrics_comparison,
    plot_network_utilization,
    plot_packet_loss,
    plot_prediction_probability_gauge,
    plot_probability_bars,
    plot_scatter_relationship,
)

# ---------------------------------------------------------------------------
# Page Configuration & Theme Styling (White & Dark-Blue)
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="AI Network Congestion Prediction",
    page_icon="🌐",
    layout="wide",
    initial_sidebar_state="expanded",
)

NAV_PAGES = [
    "Home / Project Overview",
    "Dataset Upload",
    "Dataset Preview",
    "Data Preprocessing",
    "Network Performance Analysis",
    "Congestion Prediction",
    "Alerts and Recommendations",
    "Model Evaluation",
    "About Project",
]


def inject_custom_css() -> None:
    """Apply clean, responsive white and dark-blue visual styling."""
    st.markdown(
        """
        <style>
        /* Global app background & font polish */
        .stApp {
            background-color: #F4F7FB;
            color: #0F172A;
        }
        [data-testid="stSidebar"] {
            background: linear-gradient(180deg, #0B1F3A 0%, #0F2C59 100%);
            color: #F8FAFC;
        }
        [data-testid="stSidebar"] * {
            color: #F1F5F9;
        }
        [data-testid="stSidebar"] hr {
            border-color: rgba(255, 255, 255, 0.16);
        }
        [data-testid="stSidebar"] .stRadio label {
            padding: 0.28rem 0.45rem;
            border-radius: 0.45rem;
            transition: background-color 0.15s ease;
        }
        [data-testid="stSidebar"] .stRadio label:hover {
            background-color: rgba(255, 255, 255, 0.08);
        }
        /* Top hero banner */
        .hero-banner {
            background: linear-gradient(135deg, #0B1F3A 0%, #0B3D91 70%, #1D4ED8 100%);
            color: #FFFFFF;
            padding: 1.5rem 1.8rem;
            border-radius: 0.85rem;
            margin-bottom: 1.2rem;
            box-shadow: 0 6px 20px rgba(11, 31, 58, 0.14);
        }
        .hero-banner h1 {
            color: #FFFFFF !important;
            font-size: 1.75rem;
            margin: 0 0 0.35rem 0;
            line-height: 1.25;
        }
        .hero-banner p {
            color: #DBEAFE;
            font-size: 0.96rem;
            margin: 0;
        }
        /* KPI cards */
        .kpi-card {
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-left: 4px solid #0B3D91;
            border-radius: 0.7rem;
            padding: 0.95rem 1.1rem;
            box-shadow: 0 2px 8px rgba(15, 23, 42, 0.04);
            margin-bottom: 0.75rem;
        }
        .kpi-card.danger {
            border-left-color: #EF4444;
        }
        .kpi-card.success {
            border-left-color: #10B981;
        }
        .kpi-card.warning {
            border-left-color: #F59E0B;
        }
        .kpi-label {
            font-size: 0.78rem;
            font-weight: 600;
            color: #64748B;
            text-transform: uppercase;
            letter-spacing: 0.04em;
            margin-bottom: 0.25rem;
        }
        .kpi-value {
            font-size: 1.55rem;
            font-weight: 700;
            color: #0B1F3A;
            line-height: 1.2;
        }
        .kpi-sub {
            font-size: 0.76rem;
            color: #475569;
            margin-top: 0.2rem;
        }
        /* Section headers */
        .section-title {
            color: #0B1F3A;
            font-size: 1.25rem;
            font-weight: 700;
            border-bottom: 2px solid #DBEAFE;
            padding-bottom: 0.35rem;
            margin: 0.6rem 0 0.9rem 0;
        }
        /* White content card */
        .info-card {
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 0.7rem;
            padding: 1.05rem 1.25rem;
            box-shadow: 0 2px 8px rgba(15, 23, 42, 0.03);
            margin-bottom: 0.85rem;
        }
        /* Status alert banners */
        .status-congestion {
            background: #FEF2F2;
            border: 1px solid #FECACA;
            border-left: 6px solid #DC2626;
            color: #7F1D1D;
            border-radius: 0.7rem;
            padding: 1.1rem 1.3rem;
            margin-bottom: 1rem;
        }
        .status-normal {
            background: #ECFDF5;
            border: 1px solid #A7F3D0;
            border-left: 6px solid #059669;
            color: #064E3B;
            border-radius: 0.7rem;
            padding: 1.1rem 1.3rem;
            margin-bottom: 1rem;
        }
        .badge-synthetic {
            display: inline-block;
            background: #FEF3C7;
            color: #92400E;
            border: 1px solid #FDE68A;
            border-radius: 999px;
            padding: 0.18rem 0.65rem;
            font-size: 0.75rem;
            font-weight: 600;
        }
        .badge-uploaded {
            display: inline-block;
            background: #DBEAFE;
            color: #1E3A8A;
            border: 1px solid #93C5FD;
            border-radius: 999px;
            padding: 0.18rem 0.65rem;
            font-size: 0.75rem;
            font-weight: 600;
        }
        .workflow-step {
            background: #FFFFFF;
            border: 1px solid #CBD5E1;
            border-top: 3px solid #0B3D91;
            border-radius: 0.55rem;
            padding: 0.65rem 0.8rem;
            text-align: center;
            font-size: 0.84rem;
            font-weight: 600;
            color: #0B1F3A;
            height: 100%;
        }
        .sidebar-badge {
            background: rgba(255, 255, 255, 0.10);
            border: 1px solid rgba(255, 255, 255, 0.22);
            border-radius: 0.55rem;
            padding: 0.65rem 0.8rem;
            font-size: 0.8rem;
            margin-top: 0.4rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_card(label: str, value: str, sub: str = "", tone: str = "default") -> None:
    """Render a styled KPI metric card."""
    tone_class = f" {tone}" if tone in ("danger", "success", "warning") else ""
    st.markdown(
        f"""
        <div class="kpi-card{tone_class}">
            <div class="kpi-label">{label}</div>
            <div class="kpi-value">{value}</div>
            <div class="kpi-sub">{sub}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_hero(title: str, subtitle: str) -> None:
    """Render a dark-blue gradient header banner."""
    st.markdown(
        f"""
        <div class="hero-banner">
            <h1>{title}</h1>
            <p>{subtitle}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Pipeline & Session State Helpers
# ---------------------------------------------------------------------------
def _run_full_pipeline(
    raw_df: pd.DataFrame,
    dataset_label: str,
    is_synthetic: bool,
    selected_features: list[str] | None = None,
    test_size: float = 0.2,
    max_depth: int | None = 6,
    min_samples_split: int = 12,
    min_samples_leaf: int = 6,
    criterion: str = "gini",
    random_state: int = 42,
    drop_duplicates: bool = True,
    handle_out_of_range: bool = True,
    imputation_strategy: str = "median",
    persist_model: bool = False,
) -> None:
    """Run preprocessing, feature selection, and Decision Tree training into session state."""
    cleaned_df, prep_report = preprocess_dataset(
        raw_df,
        drop_duplicates=drop_duplicates,
        handle_out_of_range=handle_out_of_range,
        imputation_strategy=imputation_strategy,
    )
    X, y, active_features, feat_summary, feat_warnings = select_features(
        cleaned_df,
        selected_features=selected_features,
    )
    artifact = train_decision_tree(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        max_depth=max_depth,
        min_samples_split=min_samples_split,
        min_samples_leaf=min_samples_leaf,
        criterion=criterion,
        dataset_label=dataset_label,
    )
    if persist_model:
        try:
            save_model_artifact(artifact, DEFAULT_MODEL_PATH)
        except Exception:
            # Read-only cloud filesystem environments should not crash the app
            pass

    st.session_state["raw_df"] = raw_df
    st.session_state["cleaned_df"] = cleaned_df
    st.session_state["prep_report"] = prep_report
    st.session_state["active_features"] = active_features
    st.session_state["feature_summary"] = feat_summary
    st.session_state["feature_warnings"] = feat_warnings
    st.session_state["model_artifact"] = artifact
    st.session_state["dataset_label"] = dataset_label
    st.session_state["is_synthetic"] = is_synthetic
    st.session_state["model_error"] = None


def initialize_app_state() -> None:
    """Bootstrap demo CSV dataset and trained Decision Tree model on first load."""
    if st.session_state.get("initialized"):
        return

    try:
        # Ensure synthetic demo CSV exists (deployment-safe relative path)
        if not DEFAULT_OUTPUT_PATH.exists():
            save_synthetic_dataset(DEFAULT_OUTPUT_PATH)

        raw_df = load_dataset(DEFAULT_OUTPUT_PATH)
        cleaned_df, prep_report = preprocess_dataset(raw_df)
        X, y, active_features, feat_summary, feat_warnings = select_features(cleaned_df)

        # Load pre-trained pickle artifact if present & compatible, else train fresh
        artifact = None
        if DEFAULT_MODEL_PATH.exists():
            try:
                loaded = load_model_artifact(DEFAULT_MODEL_PATH)
                if list(loaded.get("feature_names", [])) == active_features:
                    artifact = loaded
            except Exception:
                artifact = None

        if artifact is None:
            artifact = train_decision_tree(
                X,
                y,
                dataset_label="Synthetic Demonstration Dataset (data/network_traffic.csv)",
            )
            try:
                save_model_artifact(artifact, DEFAULT_MODEL_PATH)
            except Exception:
                pass

        st.session_state["raw_df"] = raw_df
        st.session_state["cleaned_df"] = cleaned_df
        st.session_state["prep_report"] = prep_report
        st.session_state["active_features"] = active_features
        st.session_state["feature_summary"] = feat_summary
        st.session_state["feature_warnings"] = feat_warnings
        st.session_state["model_artifact"] = artifact
        st.session_state["dataset_label"] = "Synthetic Demonstration Dataset (data/network_traffic.csv)"
        st.session_state["is_synthetic"] = True
        st.session_state["model_error"] = None
        st.session_state["last_prediction"] = None
        st.session_state["last_recommendation"] = None
        st.session_state["initialized"] = True

    except Exception as exc:
        st.session_state["model_error"] = str(exc)
        st.session_state["initialized"] = True


def render_data_source_badge() -> None:
    """Display a clear badge distinguishing synthetic demo data from uploaded CSV data."""
    if st.session_state.get("is_synthetic", True):
        st.markdown(
            '<span class="badge-synthetic">DEMO MODE: Synthetic Demonstration Dataset — '
            "Not Real Network Telemetry</span>",
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            f'<span class="badge-uploaded">USER DATA: {st.session_state.get("dataset_label", "Uploaded CSV")}</span>',
            unsafe_allow_html=True,
        )


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
def render_sidebar() -> str:
    """Render sidebar navigation and live dataset/model status summary."""
    with st.sidebar:
        st.markdown("## 🌐 NetCongest AI")
        st.caption("Network Congestion Prediction & Performance Optimization")
        st.markdown("---")

        selected_page = st.radio(
            "Navigation",
            options=NAV_PAGES,
            index=0,
            key="nav_selection",
        )

        st.markdown("---")
        st.markdown("### Active Session Status")

        is_synth = st.session_state.get("is_synthetic", True)
        src_tag = "Synthetic Demo" if is_synth else "Uploaded CSV"
        cleaned_df = st.session_state.get("cleaned_df")
        row_text = f"{len(cleaned_df):,} rows" if cleaned_df is not None else "Not loaded"

        artifact = st.session_state.get("model_artifact")
        if artifact:
            acc = artifact["metrics"]["accuracy"] * 100
            model_text = f"Trained (Acc: {acc:.1f}%)"
        else:
            model_text = "Not trained"

        st.markdown(
            f"""
            <div class="sidebar-badge">
                <b>Source:</b> {src_tag}<br/>
                <b>Cleaned Records:</b> {row_text}<br/>
                <b>Algorithm:</b> Decision Tree<br/>
                <b>Model Status:</b> {model_text}
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown("---")
        st.caption("Tech Stack: Python • Pandas • NumPy • Scikit-learn • Streamlit • Plotly")
        st.caption("Note: Optimization outputs are advisory recommendations only.")

    return selected_page


# ---------------------------------------------------------------------------
# Page 1: Home / Project Overview
# ---------------------------------------------------------------------------
def page_home() -> None:
    render_hero(
        "AI-Based Network Congestion Prediction & Performance Optimization",
        "Interactive Machine Learning dashboard powered by Scikit-learn Decision Tree Classifier, "
        "Pandas, NumPy, Streamlit, and Plotly.",
    )
    render_data_source_badge()
    st.write("")

    df = st.session_state.get("cleaned_df")
    artifact = st.session_state.get("model_artifact")

    if df is None or artifact is None:
        st.error(f"Application initialization error: {st.session_state.get('model_error', 'Unknown error')}")
        return

    metrics = artifact["metrics"]
    cong_rate = float((df["congestion_target"] == 1).mean() * 100)
    avg_util = float(df["network_utilization_pct"].mean())
    avg_lat = float(df["latency_ms"].mean())
    avg_loss = float(df["packet_loss_pct"].mean())

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_kpi_card(
            "Total Cleaned Records",
            f"{len(df):,}",
            f"Raw rows: {st.session_state['prep_report']['original_rows']:,}",
        )
    with c2:
        render_kpi_card(
            "Congestion Rate",
            f"{cong_rate:.1f}%",
            f"{int((df['congestion_target'] == 1).sum())} congested intervals",
            tone="danger" if cong_rate >= 40 else "warning",
        )
    with c3:
        render_kpi_card(
            "Avg Latency / Loss",
            f"{avg_lat:.1f} ms",
            f"Avg packet loss: {avg_loss:.2f}%",
            tone="warning" if avg_lat >= 55 else "default",
        )
    with c4:
        render_kpi_card(
            "Model Test Accuracy",
            f"{metrics['accuracy'] * 100:.2f}%",
            f"F1-Score: {metrics['f1_score'] * 100:.2f}% (actual)",
            tone="success",
        )

    st.markdown('<div class="section-title">End-to-End Machine Learning Workflow</div>', unsafe_allow_html=True)
    steps = [
        "1. CSV Network Dataset",
        "2. Preprocessing (Pandas & NumPy)",
        "3. Feature Selection",
        "4. Train-Test Split",
        "5. Decision Tree Classifier",
        "6. Prediction & Probability",
        "7. Alerts & Recommendations",
        "8. Streamlit + Plotly UI",
    ]
    cols_row1 = st.columns(4)
    for idx in range(4):
        with cols_row1[idx]:
            st.markdown(f'<div class="workflow-step">{steps[idx]}</div>', unsafe_allow_html=True)
    st.write("")
    cols_row2 = st.columns(4)
    for idx in range(4):
        with cols_row2[idx]:
            st.markdown(f'<div class="workflow-step">{steps[idx + 4]}</div>', unsafe_allow_html=True)

    st.write("")
    left, right = st.columns([1.2, 1])
    with left:
        st.plotly_chart(plot_bandwidth_usage(df), use_container_width=True)
    with right:
        st.plotly_chart(plot_congestion_distribution(df), use_container_width=True)

    st.markdown(
        f"""
        <div class="info-card">
            <b>Key Project Highlights</b>
            <ul>
                <li><b>Average Link Utilization:</b> {avg_util:.1f}% across active dataset records.</li>
                <li><b>Strict Leakage Prevention:</b> Target column (<code>congestion_status</code>), encoded labels, and identifiers are always excluded from ML input features.</li>
                <li><b>Real-Time Interactive Prediction:</b> Test custom network metrics on the <i>Congestion Prediction</i> page to get live predictions, probabilities, alerts, and advisory recommendations.</li>
                <li><b>Transparency Note:</b> All evaluation metrics shown in this dashboard are calculated dynamically from the held-out test split — never hardcoded.</li>
            </ul>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Page 2: Dataset Upload
# ---------------------------------------------------------------------------
def page_dataset_upload() -> None:
    render_hero(
        "Dataset Upload & Schema Validation",
        "Use the built-in synthetic demonstration dataset or upload your own network traffic CSV file.",
    )
    render_data_source_badge()
    st.write("")

    st.markdown('<div class="section-title">Expected CSV Format</div>', unsafe_allow_html=True)
    st.markdown(
        "Uploaded CSV files are automatically validated. Common column header variations "
        "(such as `Bandwidth Usage`, `Latency`, `Packet Loss`, `Traffic Volume`, "
        "`Network Utilization`, `Throughput`, and `Congestion Status`) are matched and "
        "standardized automatically."
    )
    st.dataframe(pd.DataFrame(EXPECTED_SCHEMA), use_container_width=True, hide_index=True)

    # Download sample template button
    col_dl1, col_dl2 = st.columns([1, 2])
    with col_dl1:
        if DEFAULT_OUTPUT_PATH.exists():
            csv_bytes = DEFAULT_OUTPUT_PATH.read_bytes()
            st.download_button(
                label="Download Demo CSV (network_traffic.csv)",
                data=csv_bytes,
                file_name="network_traffic.csv",
                mime="text/csv",
                use_container_width=True,
            )
    with col_dl2:
        st.info(
            "Target values accepted: `Congestion` / `No Congestion`, `1` / `0`, `Yes` / `No`, "
            "`True` / `False`, or `High` / `Low`."
        )

    st.markdown('<div class="section-title">Upload External CSV Dataset</div>', unsafe_allow_html=True)
    uploaded_file = st.file_uploader(
        "Choose a CSV file containing network traffic metrics",
        type=["csv"],
        help="Required columns: bandwidth_usage_mbps, latency_ms, packet_loss_pct, traffic_volume_mb, network_utilization_pct, throughput_mbps, congestion_status",
    )

    if uploaded_file is not None:
        try:
            uploaded_raw = load_dataset(uploaded_file)
            validation = validate_dataset(uploaded_raw, require_target=True)

            if validation["warnings"]:
                for warn in validation["warnings"]:
                    st.warning(warn)

            if not validation["is_valid"]:
                st.error("Upload rejected — please fix the following schema issues:")
                for err in validation["errors"]:
                    st.markdown(f"- {err}")
                st.caption(
                    f"Detected columns in your file: `{', '.join(map(str, uploaded_raw.columns.tolist()))}`"
                )
            else:
                st.success(
                    f"CSV validation passed! Found {validation['row_count']:,} rows and "
                    f"{validation['column_count']} columns."
                )
                with st.expander("Preview uploaded raw records (first 10 rows)", expanded=True):
                    st.dataframe(uploaded_raw.head(10), use_container_width=True)

                if st.button("Load, Preprocess & Train Model on Uploaded CSV", type="primary"):
                    try:
                        with st.spinner("Preprocessing dataset and training Decision Tree Classifier..."):
                            _run_full_pipeline(
                                raw_df=uploaded_raw,
                                dataset_label=f"Uploaded CSV ({uploaded_file.name})",
                                is_synthetic=False,
                                persist_model=False,
                            )
                        st.success(
                            f"Successfully activated **{uploaded_file.name}** and retrained the Decision Tree model! "
                            "Explore the updated results across all dashboard pages."
                        )
                        st.rerun()
                    except Exception as train_exc:
                        st.error(f"Could not train model on the uploaded dataset: {train_exc}")
        except Exception as exc:
            st.error(f"Error reading uploaded CSV file: {exc}")

    st.markdown('<div class="section-title">Reset to Demonstration Dataset</div>', unsafe_allow_html=True)
    if st.button("Reload Built-In Synthetic Demonstration Dataset"):
        try:
            if not DEFAULT_OUTPUT_PATH.exists():
                save_synthetic_dataset(DEFAULT_OUTPUT_PATH)
            demo_raw = load_dataset(DEFAULT_OUTPUT_PATH)
            with st.spinner("Reloading synthetic demonstration dataset and retraining..."):
                _run_full_pipeline(
                    raw_df=demo_raw,
                    dataset_label="Synthetic Demonstration Dataset (data/network_traffic.csv)",
                    is_synthetic=True,
                    persist_model=False,
                )
            st.success("Restored built-in synthetic demonstration dataset.")
            st.rerun()
        except Exception as exc:
            st.error(f"Failed to reload demonstration dataset: {exc}")


# ---------------------------------------------------------------------------
# Page 3: Dataset Preview
# ---------------------------------------------------------------------------
def page_dataset_preview() -> None:
    render_hero(
        "Dataset Preview & Statistical Summary",
        "Inspect raw vs cleaned records, column data types, filter by congestion status or link, and export cleaned data.",
    )
    render_data_source_badge()
    st.write("")

    raw_df = st.session_state.get("raw_df")
    cleaned_df = st.session_state.get("cleaned_df")
    if cleaned_df is None or raw_df is None:
        st.warning("No dataset is currently loaded.")
        return

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_kpi_card("Raw Records", f"{len(raw_df):,}", f"{len(raw_df.columns)} columns")
    with c2:
        render_kpi_card("Cleaned Records", f"{len(cleaned_df):,}", f"{len(cleaned_df.columns)} columns")
    with c3:
        n_cong = int((cleaned_df["congestion_target"] == 1).sum())
        render_kpi_card("Congestion Rows", f"{n_cong:,}", f"{n_cong / len(cleaned_df) * 100:.1f}% of dataset", tone="danger")
    with c4:
        n_norm = int((cleaned_df["congestion_target"] == 0).sum())
        render_kpi_card("Normal Rows", f"{n_norm:,}", f"{n_norm / len(cleaned_df) * 100:.1f}% of dataset", tone="success")

    # Filters
    fcol1, fcol2, fcol3 = st.columns(3)
    with fcol1:
        view_mode = st.radio("Dataset Version", ["Cleaned Dataset", "Raw Dataset"], horizontal=True)
    active_df = cleaned_df if view_mode == "Cleaned Dataset" else raw_df

    filtered = active_df.copy()
    with fcol2:
        if TARGET_COLUMN in filtered.columns:
            statuses = ["All"] + sorted(filtered[TARGET_COLUMN].dropna().astype(str).unique().tolist())
            sel_status = st.selectbox("Filter by Congestion Status", statuses)
            if sel_status != "All":
                filtered = filtered[filtered[TARGET_COLUMN].astype(str) == sel_status]
    with fcol3:
        if "link_id" in filtered.columns:
            links = ["All"] + sorted(filtered["link_id"].dropna().astype(str).unique().tolist())
            sel_link = st.selectbox("Filter by Network Link", links)
            if sel_link != "All":
                filtered = filtered[filtered["link_id"].astype(str) == sel_link]

    row_limit = st.slider("Number of rows to display", min_value=10, max_value=min(500, max(10, len(filtered))), value=min(50, max(10, len(filtered))))
    st.dataframe(filtered.head(row_limit), use_container_width=True)

    st.download_button(
        label="Download Filtered View as CSV",
        data=filtered.to_csv(index=False).encode("utf-8"),
        file_name="network_traffic_filtered.csv",
        mime="text/csv",
    )

    tab1, tab2 = st.tabs(["Descriptive Statistics", "Column Metadata & Types"])
    with tab1:
        numeric_cols = [c for c in NUMERIC_FEATURE_COLUMNS if c in cleaned_df.columns]
        st.dataframe(cleaned_df[numeric_cols].describe().round(2).T, use_container_width=True)
    with tab2:
        info_df = pd.DataFrame(
            {
                "Column": active_df.columns,
                "Data Type": [str(t) for t in active_df.dtypes],
                "Non-Null Count": [int(active_df[c].notna().sum()) for c in active_df.columns],
                "Missing Count": [int(active_df[c].isna().sum()) for c in active_df.columns],
                "Unique Values": [int(active_df[c].nunique(dropna=True)) for c in active_df.columns],
            }
        )
        st.dataframe(info_df, use_container_width=True, hide_index=True)


# ---------------------------------------------------------------------------
# Page 4: Data Preprocessing
# ---------------------------------------------------------------------------
def page_data_preprocessing() -> None:
    render_hero(
        "Data Preprocessing & Feature Selection",
        "Audit missing-value imputation, duplicate removal, invalid data handling, leakage prevention, and model feature selection.",
    )
    render_data_source_badge()
    st.write("")

    report = st.session_state.get("prep_report")
    raw_df = st.session_state.get("raw_df")
    cleaned_df = st.session_state.get("cleaned_df")
    artifact = st.session_state.get("model_artifact")

    if report is None or raw_df is None or cleaned_df is None:
        st.warning("No preprocessing report available yet.")
        return

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_kpi_card("Duplicates Removed", f"{report['duplicates_removed']}", "Exact duplicate rows")
    with c2:
        render_kpi_card("Values Imputed", f"{report['total_imputed']}", f"Strategy: {report['imputation_strategy']}")
    with c3:
        render_kpi_card(
            "Out-of-Range Fixed",
            f"{report['total_out_of_range']}",
            f"Non-numeric coerced: {report['total_invalid_numeric']}",
            tone="warning" if report["total_out_of_range"] > 0 else "default",
        )
    with c4:
        render_kpi_card(
            "Missing After Cleaning",
            f"{sum(report['missing_after'].values())}",
            "Zero nulls ready for ML",
            tone="success",
        )

    st.markdown('<div class="section-title">Per-Column Data Quality Audit</div>', unsafe_allow_html=True)
    audit_rows = []
    for col in NUMERIC_FEATURE_COLUMNS:
        audit_rows.append(
            {
                "Feature Column": col,
                "Display Name": get_feature_label(col),
                "Missing Before": report["missing_before"].get(col, 0),
                "Non-Numeric Coerced": report["invalid_numeric_coerced"].get(col, 0),
                "Out-of-Range Handled": report["out_of_range_handled"].get(col, 0),
                "Total Imputed": report["imputed_values"].get(col, 0),
                "Fill Value Used": report["fill_values"].get(col, "-"),
                "Missing After": report["missing_after"].get(col, 0),
            }
        )
    st.dataframe(pd.DataFrame(audit_rows), use_container_width=True, hide_index=True)

    st.markdown(
        f"""
        <div class="info-card">
            <b>Target Leakage Prevention:</b>
            The following columns are strictly excluded from the Decision Tree input matrix <code>X</code>:
            <code>{', '.join(report['target_leakage_excluded'])}</code>.<br/>
            <b>Invalid Target Rows Removed:</b> {report['invalid_target_rows_removed']}
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown('<div class="section-title">Feature Summary & Correlation with Congestion Target</div>', unsafe_allow_html=True)
    summary_df = compute_feature_summary(cleaned_df)
    st.dataframe(summary_df, use_container_width=True, hide_index=True)

    if st.session_state.get("feature_warnings"):
        for w in st.session_state["feature_warnings"]:
            st.warning(w)

    st.markdown('<div class="section-title">Re-run Preprocessing & Retrain Decision Tree</div>', unsafe_allow_html=True)
    with st.form("preprocessing_retrain_form"):
        p1, p2, p3 = st.columns(3)
        with p1:
            drop_dups = st.checkbox("Remove duplicate rows", value=True)
            fix_oob = st.checkbox("Clean out-of-range invalid values", value=True)
        with p2:
            imp_strategy = st.selectbox("Imputation Strategy", ["median", "mean"], index=0)
            test_size_pct = st.slider("Test Split Size (%)", min_value=15, max_value=40, value=20, step=5)
        with p3:
            criterion = st.selectbox("Split Criterion", ["gini", "entropy"], index=0)
            max_depth = st.slider("Max Tree Depth", min_value=2, max_value=15, value=6)

        h1, h2, h3 = st.columns(3)
        with h1:
            min_samples_split = st.slider("Min Samples Split", min_value=2, max_value=40, value=12)
        with h2:
            min_samples_leaf = st.slider("Min Samples Leaf", min_value=1, max_value=25, value=6)
        with h3:
            random_state = st.number_input("Random State", min_value=0, max_value=9999, value=42, step=1)

        default_feats = st.session_state.get("active_features", NUMERIC_FEATURE_COLUMNS)
        chosen_features = st.multiselect(
            "Select Network Features for Model Training (Target excluded automatically)",
            options=NUMERIC_FEATURE_COLUMNS,
            default=default_feats,
            format_func=get_feature_label,
        )

        submitted = st.form_submit_button("Apply Pipeline & Retrain Model", type="primary")

    if submitted:
        if not chosen_features:
            st.error("Please select at least one feature column before training.")
        else:
            try:
                with st.spinner("Running preprocessing and retraining Decision Tree Classifier..."):
                    _run_full_pipeline(
                        raw_df=raw_df,
                        dataset_label=st.session_state.get("dataset_label", "Dataset"),
                        is_synthetic=st.session_state.get("is_synthetic", True),
                        selected_features=chosen_features,
                        test_size=test_size_pct / 100.0,
                        max_depth=max_depth,
                        min_samples_split=min_samples_split,
                        min_samples_leaf=min_samples_leaf,
                        criterion=criterion,
                        random_state=int(random_state),
                        drop_duplicates=drop_dups,
                        handle_out_of_range=fix_oob,
                        imputation_strategy=imp_strategy,
                        persist_model=False,
                    )
                new_acc = st.session_state["model_artifact"]["metrics"]["accuracy"] * 100
                st.success(f"Pipeline updated! Retrained Decision Tree test accuracy: **{new_acc:.2f}%**.")
                st.rerun()
            except Exception as exc:
                st.error(f"Pipeline failed: {exc}")

    if artifact:
        st.caption(
            f"Last trained: {artifact.get('trained_at_utc', 'N/A')} | "
            f"Train rows: {artifact['split_info']['train_samples']} | "
            f"Test rows: {artifact['split_info']['test_samples']} | "
            f"Stratified: {'Yes' if artifact['hyperparameters']['stratified_split'] else 'No'}"
        )


# ---------------------------------------------------------------------------
# Page 5: Network Performance Analysis
# ---------------------------------------------------------------------------
def page_network_analysis() -> None:
    render_hero(
        "Network Performance Analysis",
        "Interactive Plotly telemetry analytics across bandwidth usage, utilization, latency, packet loss, links, and feature correlations.",
    )
    render_data_source_badge()
    st.write("")

    df = st.session_state.get("cleaned_df")
    if df is None or df.empty:
        st.warning("No dataset loaded for analysis.")
        return

    # Optional link filter for focused inspection
    analysis_df = df.copy()
    if "link_id" in df.columns:
        link_opts = ["All Links"] + sorted(df["link_id"].dropna().unique().tolist())
        sel_link = st.selectbox("Scope Analysis to Network Link", link_opts)
        if sel_link != "All Links":
            analysis_df = analysis_df[analysis_df["link_id"] == sel_link]

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_kpi_card(
            "Avg Bandwidth Usage",
            f"{analysis_df['bandwidth_usage_mbps'].mean():.1f} Mbps",
            f"Peak: {analysis_df['bandwidth_usage_mbps'].max():.1f} Mbps",
        )
    with c2:
        render_kpi_card(
            "Avg Utilization",
            f"{analysis_df['network_utilization_pct'].mean():.1f}%",
            f"Peak: {analysis_df['network_utilization_pct'].max():.1f}%",
            tone="warning" if analysis_df["network_utilization_pct"].mean() >= 65 else "default",
        )
    with c3:
        render_kpi_card(
            "Avg Throughput",
            f"{analysis_df['throughput_mbps'].mean():.1f} Mbps",
            f"Avg traffic vol: {analysis_df['traffic_volume_mb'].mean():.0f} MB",
        )
    with c4:
        render_kpi_card(
            "Avg Packet Loss",
            f"{analysis_df['packet_loss_pct'].mean():.2f}%",
            f"Peak latency: {analysis_df['latency_ms'].max():.1f} ms",
            tone="danger" if analysis_df["packet_loss_pct"].mean() >= 1.5 else "default",
        )

    tab1, tab2, tab3, tab4, tab5 = st.tabs(
        [
            "Bandwidth & Utilization",
            "Latency & Packet Loss",
            "Congestion & Links",
            "Correlation Heatmap",
            "Custom Explorer",
        ]
    )

    with tab1:
        st.plotly_chart(plot_bandwidth_usage(analysis_df), use_container_width=True)
        st.plotly_chart(plot_network_utilization(analysis_df), use_container_width=True)

    with tab2:
        st.plotly_chart(plot_latency_analysis(analysis_df), use_container_width=True)
        st.plotly_chart(plot_packet_loss(analysis_df), use_container_width=True)

    with tab3:
        st.plotly_chart(plot_congestion_distribution(analysis_df), use_container_width=True)
        link_fig = plot_link_comparison(df)
        if link_fig is not None:
            st.plotly_chart(link_fig, use_container_width=True)
            link_summary = compute_link_risk_summary(df)
            if link_summary is not None:
                st.dataframe(link_summary, use_container_width=True, hide_index=True)

    with tab4:
        st.plotly_chart(
            plot_correlation_heatmap(analysis_df, NUMERIC_FEATURE_COLUMNS),
            use_container_width=True,
        )

    with tab5:
        ex1, ex2 = st.columns(2)
        with ex1:
            x_col = st.selectbox("X-Axis Metric", NUMERIC_FEATURE_COLUMNS, index=4, format_func=get_feature_label)
        with ex2:
            y_col = st.selectbox("Y-Axis Metric", NUMERIC_FEATURE_COLUMNS, index=1, format_func=get_feature_label)
        st.plotly_chart(plot_scatter_relationship(analysis_df, x_col, y_col), use_container_width=True)


# ---------------------------------------------------------------------------
# Page 6: Congestion Prediction
# ---------------------------------------------------------------------------
def _apply_preset_values(preset_name: str) -> None:
    """Populate prediction input state with realistic demo scenarios."""
    presets = {
        "Normal Traffic": {
            "bandwidth_usage_mbps": 340.0,
            "latency_ms": 22.0,
            "packet_loss_pct": 0.2,
            "traffic_volume_mb": 2100.0,
            "network_utilization_pct": 35.0,
            "throughput_mbps": 335.0,
        },
        "Moderate Load": {
            "bandwidth_usage_mbps": 690.0,
            "latency_ms": 54.0,
            "packet_loss_pct": 1.2,
            "traffic_volume_mb": 4250.0,
            "network_utilization_pct": 70.0,
            "throughput_mbps": 640.0,
        },
        "Severe Congestion": {
            "bandwidth_usage_mbps": 910.0,
            "latency_ms": 135.0,
            "packet_loss_pct": 4.8,
            "traffic_volume_mb": 5950.0,
            "network_utilization_pct": 92.0,
            "throughput_mbps": 655.0,
        },
    }
    vals = presets.get(preset_name, {})
    for key, val in vals.items():
        st.session_state[f"pred_{key}"] = val


def page_congestion_prediction() -> None:
    render_hero(
        "Interactive Congestion Prediction",
        "Enter network telemetry values to predict congestion using the live trained Decision Tree Classifier.",
    )
    render_data_source_badge()
    st.write("")

    artifact = st.session_state.get("model_artifact")
    cleaned_df = st.session_state.get("cleaned_df")
    if artifact is None:
        st.error("Model is not trained yet. Visit Data Preprocessing or Dataset Upload to train.")
        return

    feature_names: list[str] = artifact["feature_names"]

    # Initialize default widget values once
    for col in NUMERIC_FEATURE_COLUMNS:
        state_key = f"pred_{col}"
        if state_key not in st.session_state:
            st.session_state[state_key] = float(FEATURE_METADATA[col]["default"])

    st.markdown('<div class="section-title">Quick Demo Scenarios (for Live Review)</div>', unsafe_allow_html=True)
    p1, p2, p3, p4 = st.columns([1, 1, 1, 1.5])
    with p1:
        if st.button("Normal Traffic", use_container_width=True):
            _apply_preset_values("Normal Traffic")
            st.rerun()
    with p2:
        if st.button("Moderate Load", use_container_width=True):
            _apply_preset_values("Moderate Load")
            st.rerun()
    with p3:
        if st.button("Severe Congestion", use_container_width=True):
            _apply_preset_values("Severe Congestion")
            st.rerun()
    with p4:
        st.caption(
            f"Active model uses **{len(feature_names)}** trained feature(s). "
            "Predictions call `DecisionTreeClassifier.predict()` and `.predict_proba()` directly."
        )

    st.markdown('<div class="section-title">Enter Network Metrics</div>', unsafe_allow_html=True)
    user_inputs: dict[str, float] = {}
    with st.form("prediction_form"):
        grid_cols = st.columns(3)
        for idx, col in enumerate(NUMERIC_FEATURE_COLUMNS):
            meta = FEATURE_METADATA[col]
            used_tag = "" if col in feature_names else " (not in active model)"
            with grid_cols[idx % 3]:
                val = st.number_input(
                    f"{meta['label']} ({meta['unit']}){used_tag}",
                    min_value=float(meta["min"]),
                    max_value=float(max(meta["max"], st.session_state.get(f"pred_{col}", meta["default"]) * 1.2)),
                    step=float(meta["step"]),
                    help=meta["description"],
                    key=f"pred_{col}",
                )
                user_inputs[col] = float(val)

        predict_clicked = st.form_submit_button("Predict Network Congestion", type="primary", use_container_width=True)

    if predict_clicked:
        try:
            pred_result = predict_congestion(artifact, user_inputs)
            link_summary = compute_link_risk_summary(cleaned_df)
            rec_result = generate_recommendations(
                pred_result,
                feature_stats=artifact.get("feature_stats"),
                link_summary=link_summary,
            )
            st.session_state["last_prediction"] = pred_result
            st.session_state["last_recommendation"] = rec_result
        except Exception as exc:
            st.error(f"Prediction error: {exc}")

    # Render latest prediction results
    pred = st.session_state.get("last_prediction")
    if pred is not None:
        st.markdown('<div class="section-title">Prediction Output</div>', unsafe_allow_html=True)
        is_cong = pred["prediction_label"] == "Congestion"
        if is_cong:
            st.markdown(
                f"""
                <div class="status-congestion">
                    <h3 style="margin:0 0 0.25rem 0; color:#991B1B;">⚠️ ALERT: Network Congestion Predicted</h3>
                    <p style="margin:0; font-size:0.95rem;">
                        Predicted Status: <b>{pred['prediction_label']}</b> &nbsp;|&nbsp;
                        Congestion Probability: <b>{pred['congestion_probability'] * 100:.1f}%</b> &nbsp;|&nbsp;
                        Risk Tier: <b>{pred['risk_level']}</b><br/>
                        Open the <b>Alerts and Recommendations</b> page for detailed risk drivers and optimization advice.
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                f"""
                <div class="status-normal">
                    <h3 style="margin:0 0 0.25rem 0; color:#065F46;">✅ NORMAL: No Congestion Predicted</h3>
                    <p style="margin:0; font-size:0.95rem;">
                        Predicted Status: <b>{pred['prediction_label']}</b> &nbsp;|&nbsp;
                        No-Congestion Probability: <b>{pred['no_congestion_probability'] * 100:.1f}%</b> &nbsp;|&nbsp;
                        Risk Tier: <b>{pred['risk_level']}</b><br/>
                        Current traffic parameters appear within healthy operating margins.
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )

        g1, g2 = st.columns([1.05, 1])
        with g1:
            st.plotly_chart(
                plot_prediction_probability_gauge(pred["congestion_probability"]),
                use_container_width=True,
            )
        with g2:
            st.plotly_chart(
                plot_probability_bars(
                    pred["no_congestion_probability"],
                    pred["congestion_probability"],
                ),
                use_container_width=True,
            )
            k1, k2 = st.columns(2)
            with k1:
                render_kpi_card("Predicted Status", pred["prediction_label"], tone="danger" if is_cong else "success")
            with k2:
                render_kpi_card("Model Confidence", f"{pred['confidence'] * 100:.1f}%", f"Risk Level: {pred['risk_level']}")

    # Optional batch prediction section
    with st.expander("Run Batch Prediction on Active Dataset (Sample / Export)"):
        if cleaned_df is not None:
            if st.button("Generate Batch Predictions"):
                try:
                    batch_df = predict_batch(artifact, cleaned_df.head(200))
                    st.dataframe(
                        batch_df[
                            [c for c in ["timestamp", "link_id"] if c in batch_df.columns]
                            + artifact["feature_names"][:3]
                            + [TARGET_COLUMN, "predicted_status", "congestion_probability_pct"]
                        ].head(30),
                        use_container_width=True,
                    )
                    st.download_button(
                        "Download Batch Predictions CSV",
                        data=batch_df.to_csv(index=False).encode("utf-8"),
                        file_name="batch_congestion_predictions.csv",
                        mime="text/csv",
                    )
                except Exception as exc:
                    st.error(f"Batch prediction failed: {exc}")


# ---------------------------------------------------------------------------
# Page 7: Alerts and Recommendations
# ---------------------------------------------------------------------------
def page_alerts_recommendations() -> None:
    render_hero(
        "Alerts & Network Optimization Recommendations",
        "Automated risk metric diagnosis and advisory engineering recommendations derived from your latest prediction.",
    )
    st.warning(ADVISORY_DISCLAIMER)

    rec = st.session_state.get("last_recommendation")
    if rec is None:
        st.info(
            "No prediction has been run yet in this session. Head to **Congestion Prediction** "
            "to submit network metrics — or click below to evaluate the default demo scenario."
        )
        col_a, col_b = st.columns(2)
        with col_a:
            if st.button("Evaluate Sample Congested Scenario", type="primary"):
                _apply_preset_values("Severe Congestion")
                sample_in = {c: st.session_state[f"pred_{c}"] for c in NUMERIC_FEATURE_COLUMNS}
                artifact = st.session_state["model_artifact"]
                pred = predict_congestion(artifact, sample_in)
                st.session_state["last_prediction"] = pred
                st.session_state["last_recommendation"] = generate_recommendations(
                    pred,
                    feature_stats=artifact.get("feature_stats"),
                    link_summary=compute_link_risk_summary(st.session_state.get("cleaned_df")),
                )
                st.rerun()
        with col_b:
            if st.button("Evaluate Sample Normal Scenario"):
                _apply_preset_values("Normal Traffic")
                sample_in = {c: st.session_state[f"pred_{c}"] for c in NUMERIC_FEATURE_COLUMNS}
                artifact = st.session_state["model_artifact"]
                pred = predict_congestion(artifact, sample_in)
                st.session_state["last_prediction"] = pred
                st.session_state["last_recommendation"] = generate_recommendations(
                    pred,
                    feature_stats=artifact.get("feature_stats"),
                    link_summary=compute_link_risk_summary(st.session_state.get("cleaned_df")),
                )
                st.rerun()
        return

    if rec["status"] == "Congestion":
        st.markdown(
            f"""
            <div class="status-congestion">
                <h3 style="margin:0 0 0.25rem 0; color:#991B1B;">🚨 {rec['headline']}</h3>
                <p style="margin:0;">{rec['summary']}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            f"""
            <div class="status-normal">
                <h3 style="margin:0 0 0.25rem 0; color:#065F46;">✅ {rec['headline']}</h3>
                <p style="margin:0;">{rec['summary']}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown('<div class="section-title">Risk Indicator Assessment</div>', unsafe_allow_html=True)
    findings_df = pd.DataFrame(rec["metric_findings"])
    if not findings_df.empty:
        st.dataframe(
            findings_df[["metric", "value", "severity", "threshold", "baseline_median", "reason"]].rename(
                columns={
                    "metric": "Network Metric",
                    "value": "Submitted Value",
                    "severity": "Risk Level",
                    "threshold": "Guideline Threshold",
                    "baseline_median": "Dataset Median",
                    "reason": "Risk Explanation",
                }
            ),
            use_container_width=True,
            hide_index=True,
        )

    st.markdown('<div class="section-title">Recommended Actions (Advisory Only)</div>', unsafe_allow_html=True)
    for item in rec["recommendations"]:
        badge_color = "#DC2626" if item["priority"] == "High" else ("#D97706" if item["priority"] == "Medium" else "#059669")
        st.markdown(
            f"""
            <div class="info-card" style="border-left: 5px solid {badge_color};">
                <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:0.25rem;">
                    <span style="font-weight:700; color:#0B1F3A; font-size:1.02rem;">{item['category']} — {item['action']}</span>
                    <span style="background:{badge_color}; color:#FFFFFF; padding:0.15rem 0.55rem; border-radius:999px; font-size:0.75rem; font-weight:600;">
                        {item['priority']} Priority
                    </span>
                </div>
                <p style="margin:0; color:#334155; font-size:0.93rem;">{item['details']}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    if rec.get("top_risk_links"):
        st.markdown('<div class="section-title">High-Risk Links from Historical Dataset</div>', unsafe_allow_html=True)
        for line in rec["top_risk_links"]:
            st.markdown(f"- **{line}**")

    link_summary = compute_link_risk_summary(st.session_state.get("cleaned_df"))
    if link_summary is not None:
        with st.expander("View Full Link Risk Summary Table"):
            st.dataframe(link_summary, use_container_width=True, hide_index=True)


# ---------------------------------------------------------------------------
# Page 8: Model Evaluation
# ---------------------------------------------------------------------------
def page_model_evaluation() -> None:
    render_hero(
        "Model Evaluation — Decision Tree Classifier",
        "All metrics below are computed live on the held-out test dataset from Scikit-learn's DecisionTreeClassifier.",
    )
    render_data_source_badge()
    st.write("")

    artifact = st.session_state.get("model_artifact")
    if artifact is None:
        st.error("No trained model artifact available.")
        return

    metrics = artifact["metrics"]
    split = artifact["split_info"]
    hp = artifact["hyperparameters"]
    tree_info = artifact["tree_info"]

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_kpi_card(
            "Test Accuracy",
            f"{metrics['accuracy'] * 100:.2f}%",
            f"Train: {metrics['train_accuracy'] * 100:.2f}% (gap: {metrics['overfitting_gap'] * 100:+.2f}%)",
            tone="success",
        )
    with c2:
        render_kpi_card("Precision (Congestion)", f"{metrics['precision'] * 100:.2f}%", "Positive predictive value")
    with c3:
        render_kpi_card("Recall (Congestion)", f"{metrics['recall'] * 100:.2f}%", "True positive detection rate")
    with c4:
        render_kpi_card("F1-Score (Congestion)", f"{metrics['f1_score'] * 100:.2f}%", "Harmonic mean of P & R")

    if split.get("warnings"):
        for w in split["warnings"]:
            st.warning(w)

    col_left, col_right = st.columns(2)
    with col_left:
        st.plotly_chart(plot_confusion_matrix(metrics["confusion_matrix"]), use_container_width=True)
    with col_right:
        st.plotly_chart(plot_metrics_comparison(metrics), use_container_width=True)

    eval_data = artifact["evaluation_data"]
    st.plotly_chart(
        plot_actual_vs_predicted(eval_data["y_test"], eval_data["y_pred"], eval_data.get("y_proba")),
        use_container_width=True,
    )

    st.plotly_chart(plot_feature_importance(artifact["feature_importances"]), use_container_width=True)

    t1, t2 = st.tabs(["Classification Report", "Training Configuration & CV"])
    with t1:
        rep_df = pd.DataFrame(metrics["classification_report"]).T.round(4)
        st.dataframe(rep_df, use_container_width=True)
    with t2:
        cv_text = (
            f"{metrics['cv_accuracy_mean'] * 100:.2f}% ± {metrics['cv_accuracy_std'] * 100:.2f}% "
            f"({metrics['cv_folds']}-fold Stratified CV)"
            if metrics.get("cv_accuracy_mean") is not None
            else "Skipped (insufficient samples for cross-validation)"
        )
        config_rows = [
            ("Algorithm", artifact["algorithm"]),
            ("Dataset Source", artifact["dataset_label"]),
            ("Criterion", hp["criterion"]),
            ("Max Depth (Configured / Actual)", f"{hp['max_depth']} / {tree_info['depth']}"),
            ("Tree Leaves", str(tree_info["n_leaves"])),
            ("Min Samples Split / Leaf", f"{hp['min_samples_split']} / {hp['min_samples_leaf']}"),
            ("Test Size / Random State", f"{hp['test_size'] * 100:.0f}% / {hp['random_state']}"),
            ("Stratified Split Used", "Yes" if hp["stratified_split"] else "No"),
            ("Train / Test Samples", f"{split['train_samples']} / {split['test_samples']}"),
            ("Cross-Validation Accuracy", cv_text),
            ("Trained Features", ", ".join(artifact["feature_names"])),
            ("Trained At", artifact.get("trained_at_utc", "N/A")),
        ]
        st.dataframe(
            pd.DataFrame(config_rows, columns=["Parameter", "Value"]),
            use_container_width=True,
            hide_index=True,
        )


# ---------------------------------------------------------------------------
# Page 9: About Project
# ---------------------------------------------------------------------------
def page_about() -> None:
    render_hero(
        "About This Project",
        "AI-Based Network Congestion Prediction and Performance Optimization Using Machine Learning",
    )

    col1, col2 = st.columns(2)
    with col1:
        st.markdown(
            """
            <div class="info-card">
                <h3 style="color:#0B1F3A; margin-top:0;">Problem Statement & Objective</h3>
                <p>
                    Modern computer networks experience dynamic traffic bursts that can saturate links,
                    increase latency, cause packet drops, and degrade application throughput. Reactive
                    troubleshooting only detects issues after users are affected.
                </p>
                <p>
                    This mini project demonstrates a complete Machine Learning pipeline that analyzes
                    CSV network traffic metrics, predicts whether congestion is likely to occur using
                    a <b>Decision Tree Classifier</b>, estimates prediction probability, and presents
                    clear operational alerts and advisory optimization recommendations in a web dashboard.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.markdown(
            """
            <div class="info-card">
                <h3 style="color:#0B1F3A; margin-top:0;">Strict Technology Stack</h3>
                <ul>
                    <li><b>Language:</b> Python</li>
                    <li><b>Dataset Format:</b> CSV</li>
                    <li><b>Data Processing:</b> Pandas &amp; NumPy</li>
                    <li><b>Machine Learning:</b> Scikit-learn (<code>DecisionTreeClassifier</code>)</li>
                    <li><b>Web Dashboard:</b> Streamlit</li>
                    <li><b>Interactive Charts:</b> Plotly</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with col2:
        st.markdown(
            """
            <div class="info-card">
                <h3 style="color:#0B1F3A; margin-top:0;">Why Decision Tree Classifier?</h3>
                <ul>
                    <li><b>High Interpretability:</b> Splits mirror intuitive threshold rules familiar to network engineers (e.g., utilization &gt; 75%, packet loss &gt; 1.5%).</li>
                    <li><b>Non-Linear Modeling:</b> Captures queueing-style interactions between utilization, latency, packet loss, and throughput.</li>
                    <li><b>Overfitting Controls:</b> Configured with <code>max_depth</code>, <code>min_samples_split</code>, and <code>min_samples_leaf</code> for generalization.</li>
                    <li><b>Probability Support:</b> Outputs class probabilities via <code>predict_proba()</code> alongside hard labels.</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.markdown(
            """
            <div class="info-card">
                <h3 style="color:#0B1F3A; margin-top:0;">Important Disclaimers</h3>
                <ul>
                    <li><b>Synthetic Demo Data:</b> The bundled <code>data/network_traffic.csv</code> dataset is mathematically generated for educational demonstration and does <i>not</i> represent real-world ISP or enterprise measurements.</li>
                    <li><b>Advisory Recommendations Only:</b> Load balancing, alternative routing, and monitoring suggestions are strictly informational. The app does <i>not</i> reconfigure routers or redirect real traffic.</li>
                    <li><b>Honest Evaluation:</b> Accuracy, Precision, Recall, F1-score, and Confusion Matrix values are computed live from actual model evaluation.</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown('<div class="section-title">Modular Code Architecture</div>', unsafe_allow_html=True)
    arch_rows = [
        ("app.py", "Main Streamlit web application with 9-page navigation and dark-blue/white UI"),
        ("src/generate_dataset.py", "Generates clearly labelled synthetic network traffic CSV dataset"),
        ("src/data_preprocessing.py", "CSV loading, alias mapping, validation, cleaning, imputation, target encoding"),
        ("src/feature_selection.py", "Leakage prevention, zero-variance filtering, correlation statistics, metadata"),
        ("src/model_training.py", "Train-test split, DecisionTreeClassifier training, evaluation metrics, model pickle I/O"),
        ("src/prediction.py", "Single-instance and batch predictions with probabilities and risk tiers"),
        ("src/recommendations.py", "Advisory alerts, risk indicator explanations, load balancing & routing advice"),
        ("src/visualization.py", "Interactive Plotly charts styled with consistent dark-blue & white theme"),
        ("tests/test_model.py", "Automated unit tests validating every pipeline module"),
    ]
    st.dataframe(
        pd.DataFrame(arch_rows, columns=["File / Module", "Responsibility"]),
        use_container_width=True,
        hide_index=True,
    )


# ---------------------------------------------------------------------------
# Entry Point
# ---------------------------------------------------------------------------
def main() -> None:
    inject_custom_css()
    initialize_app_state()
    selected_page = render_sidebar()

    page_handlers = {
        "Home / Project Overview": page_home,
        "Dataset Upload": page_dataset_upload,
        "Dataset Preview": page_dataset_preview,
        "Data Preprocessing": page_data_preprocessing,
        "Network Performance Analysis": page_network_analysis,
        "Congestion Prediction": page_congestion_prediction,
        "Alerts and Recommendations": page_alerts_recommendations,
        "Model Evaluation": page_model_evaluation,
        "About Project": page_about,
    }
    handler = page_handlers.get(selected_page, page_home)
    handler()


if __name__ == "__main__":
    main()
