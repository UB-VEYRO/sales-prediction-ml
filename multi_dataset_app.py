from __future__ import annotations

from datetime import datetime, timezone
from io import BytesIO
import hashlib
import joblib

import numpy as np
import pandas as pd
import streamlit as st

from src.multi_dataset import (
    compare_dataset_models, get_feature_importance, infer_task,
    inspect_and_clean, make_prediction, make_display_safe, outlier_summary,
    remove_selected_columns, train_dataset_model, tune_dataset_model,
)

st.set_page_config(page_title="VEYRO | ML Studio", page_icon="📈", layout="wide")

# Adaptive styling follows the visitor's operating-system/browser theme.
st.markdown("""
<style>
.block-container {max-width: 1480px; padding-top: 1.5rem; padding-bottom: 3rem;}
.veyro-hero {padding: 1.55rem 1.8rem; border: 1px solid var(--secondary-background-color);
 border-radius: 20px; background: linear-gradient(115deg, rgba(224,79,103,.15), rgba(90,110,160,.09));}
.veyro-eyebrow {color: #e04f67; font-size: .76rem; font-weight: 800; letter-spacing: .15em;}
.veyro-muted {opacity: .72;}
div[data-testid="stMetric"] {border: 1px solid var(--secondary-background-color); padding: .7rem; border-radius: 12px;}
@media (prefers-color-scheme: dark) {
 .veyro-hero {background: linear-gradient(115deg, rgba(224,79,103,.20), rgba(90,110,160,.18));}
}
</style>
""", unsafe_allow_html=True)

st.markdown('<div class="veyro-hero"><div class="veyro-eyebrow">VEYRO · DATA SCIENCE STUDIO</div><h1>Multi-Dataset Analytics & ML</h1><p>Explore data, compare machine-learning algorithms, understand model behaviour, and export useful reports.</p></div>', unsafe_allow_html=True)
st.caption("Adaptive interface · Supports CSV and XLSX · Regression and classification")
st.write("")

DEFAULT_DATA_URL = "https://raw.githubusercontent.com/StephDacu/Superstore-Dataset/main/SampleSuperstore.csv"


@st.cache_data(show_spinner="Loading Sample Superstore dataset...")
def load_sample():
    return pd.read_csv(DEFAULT_DATA_URL, encoding="latin1")


def show_dataframe(data, **kwargs):
    """Render a display-safe copy; keep the modelling/export dataframe untouched."""
    safe = make_display_safe(data)
    kwargs.pop("use_container_width", None)
    kwargs.setdefault("width", "stretch")
    st.dataframe(safe, **kwargs)


@st.cache_data(show_spinner="Reading uploaded dataset...")
def read_upload(file_name: str, content: bytes):
    """Parse an uploaded file once per unique file; reuse the cached result on reruns."""
    if file_name.lower().endswith(".csv"):
        try:
            return pd.read_csv(BytesIO(content), low_memory=False)
        except UnicodeDecodeError:
            return pd.read_csv(BytesIO(content), encoding="latin1", low_memory=False)
    if file_name.lower().endswith(".xlsx"):
        return pd.read_excel(BytesIO(content), engine="openpyxl")
    raise ValueError("Upload a CSV or Excel file.")


@st.cache_data(show_spinner="Cleaning uploaded dataset...")
def load_and_clean_upload(file_name: str, content: bytes):
    """Cache parsing and cleaning together so ordinary UI reruns do not repeat the work."""
    raw = read_upload(file_name, content)
    cleaned, report = inspect_and_clean(raw)
    return raw, cleaned, report


def make_pdf_report(dataset_name, result, comparison, importance, history_count):
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.lib.units import mm
    from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle

    buffer = BytesIO()
    doc = SimpleDocTemplate(buffer, pagesize=A4, rightMargin=17*mm, leftMargin=17*mm,
                            topMargin=16*mm, bottomMargin=16*mm)
    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(name="VeyroTitle", parent=styles["Title"], textColor=colors.HexColor("#D94B67")))
    story = [
        Paragraph("VEYRO · Machine Learning Report", styles["VeyroTitle"]),
        Paragraph(f"Dataset: {dataset_name}", styles["Normal"]),
        Paragraph(f"Generated: {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}", styles["Normal"]),
        Spacer(1, 8),
        Paragraph("Model summary", styles["Heading2"]),
    ]
    rows = [["Item", "Value"], ["Task", result["task"].title()], ["Target", str(result["target"])],
            ["Algorithm", str(result["algorithm"])], ["Training rows", str(result["train_rows"])],
            ["Test rows", str(result["test_rows"])]]
    rows.extend([[str(k), f"{v:.5f}"] for k, v in result["metrics"].items()])
    table = Table(rows, colWidths=[65*mm, 95*mm])
    table.setStyle(TableStyle([("BACKGROUND",(0,0),(-1,0),colors.HexColor("#30384A")),
                               ("TEXTCOLOR",(0,0),(-1,0),colors.white),
                               ("GRID",(0,0),(-1,-1),.4,colors.grey),
                               ("ROWBACKGROUNDS",(0,1),(-1,-1),[colors.whitesmoke,colors.white]),
                               ("PADDING",(0,0),(-1,-1),6)]))
    story.extend([table, Spacer(1, 10)])
    if comparison is not None and not comparison.empty:
        story.extend([Paragraph("Algorithm comparison", styles["Heading2"])])
        comp_rows = [list(comparison.columns)] + comparison.round(5).astype(str).values.tolist()
        comp_table = Table(comp_rows, repeatRows=1)
        comp_table.setStyle(TableStyle([("BACKGROUND",(0,0),(-1,0),colors.HexColor("#30384A")),
                                        ("TEXTCOLOR",(0,0),(-1,0),colors.white),
                                        ("GRID",(0,0),(-1,-1),.35,colors.grey),
                                        ("FONTSIZE",(0,0),(-1,-1),8),("PADDING",(0,0),(-1,-1),5)]))
        story.extend([comp_table, Spacer(1, 10)])
    if importance is not None and not importance.empty:
        story.extend([Paragraph("Top feature importance (predictive, not causal)", styles["Heading2"])])
        imp_rows = [["Feature", "Importance"]] + importance.head(15).round(5).astype(str).values.tolist()
        imp_table = Table(imp_rows, colWidths=[110*mm, 50*mm])
        imp_table.setStyle(TableStyle([("BACKGROUND",(0,0),(-1,0),colors.HexColor("#30384A")),
                                       ("TEXTCOLOR",(0,0),(-1,0),colors.white),
                                       ("GRID",(0,0),(-1,-1),.35,colors.grey),
                                       ("FONTSIZE",(0,0),(-1,-1),8),("PADDING",(0,0),(-1,-1),5)]))
        story.extend([imp_table, Spacer(1, 8)])
    story.append(Paragraph(f"Saved prediction-history entries in this session: {history_count}", styles["Normal"]))
    story.append(Spacer(1, 6))
    story.append(Paragraph("Evaluation describes the selected fixed hold-out split only. It does not guarantee future performance. Feature importance and prediction patterns are not causal explanations.", styles["Italic"]))
    doc.build(story)
    return buffer.getvalue()


with st.sidebar:
    st.markdown("## 📈 VEYRO")
    st.caption("MULTI-DATASET ML STUDIO")
    st.divider()
    source = st.radio("Choose dataset", ["Sample Superstore", "Upload your dataset"])
    uploaded = None
    if source == "Upload your dataset":
        uploaded = st.file_uploader("Upload CSV or Excel", type=["csv", "xlsx"])
        st.caption("Files are processed in this app session. Avoid confidential or personal data.")
    st.divider()
    st.caption("Your interface adapts to your system light/dark appearance.")

try:
    if source == "Sample Superstore":
        raw_df, dataset_label = load_sample(), "Sample Superstore"
    elif uploaded is not None:
        dataset_label = uploaded.name
        raw_df, cleaned_df, cleaning_report = load_and_clean_upload(
            uploaded.name, uploaded.getvalue()
        )
    else:
        st.info("Upload a CSV or Excel file from the sidebar, or choose Sample Superstore.")
        st.stop()
    if source == "Sample Superstore":
        cleaned_df, cleaning_report = inspect_and_clean(raw_df)
except Exception as exc:
    st.error(f"Could not load this dataset: {exc}")
    st.stop()

base_dataset_id = hashlib.sha256(
    pd.util.hash_pandas_object(cleaned_df, index=True).values.tobytes()
).hexdigest()
default_target = "Sales" if "Sales" in cleaned_df.columns else cleaned_df.columns[0]
st.subheader("🧹 Dataset preparation")
st.caption("Choose the prediction target and remove columns you do not need. The original cleaned dataset remains unchanged.")
prep_target = st.selectbox(
    "Target column to preserve",
    cleaned_df.columns.tolist(),
    index=cleaned_df.columns.get_loc(default_target),
    key=f"veyro_target_{base_dataset_id}",
    help="This column is protected and cannot be removed.",
)
suggested_remove = [
    column for column in ["Row ID", "Order ID", "Customer ID", "Customer Name"]
    if column in cleaned_df.columns and column != prep_target
]
remove_options = [column for column in cleaned_df.columns if column != prep_target]
columns_to_remove = st.multiselect(
    "Unwanted columns to remove",
    options=remove_options,
    default=suggested_remove,
    key=f"veyro_remove_{base_dataset_id}_{prep_target}",
    help="Selected columns are excluded from analytics, training, predictions and reports. The source file is not modified.",
)
df = remove_selected_columns(cleaned_df, columns_to_remove, prep_target)
if columns_to_remove:
    st.info(f"Excluded {len(columns_to_remove)} column(s): {', '.join(columns_to_remove)}. Target '{prep_target}' is protected.")
else:
    st.success("No columns selected for removal. All cleaned columns are active.")
with st.expander("Preview original cleaned data (before column removal)"):
    show_dataframe(cleaned_df.head(100), width="stretch", hide_index=True)
with st.expander("Preview active data (after column removal)"):
    show_dataframe(df.head(100), width="stretch", hide_index=True)

dataset_id = hashlib.sha256(pd.util.hash_pandas_object(df, index=True).values.tobytes()).hexdigest()
st.success(f"Active dataset: {dataset_label} · {len(df):,} rows · {len(df.columns):,} columns")

# Session state is deliberately scoped to this browser session; no model is persisted.
st.session_state.setdefault("veyro_model_result", None)
st.session_state.setdefault("veyro_model_dataset", None)
st.session_state.setdefault("veyro_model_comparison", None)
st.session_state.setdefault("veyro_history", [])
st.session_state.setdefault("veyro_last_prediction", None)

overview_tab, analysis_tab, training_tab, explain_tab, prediction_tab, reports_tab, history_tab, about_tab = st.tabs(
    ["🗂️ Overview", "📊 Explore", "🧠 Train & Compare", "🔍 Explainability",
     "🔮 Predict", "📄 Reports", "🕘 History", "ℹ️ About"]
)

with overview_tab:
    st.subheader("Dataset health and structure")
    metrics = st.columns(5)
    metrics[0].metric("Rows", f"{len(df):,}")
    metrics[1].metric("Columns", f"{len(df.columns):,}")
    metrics[2].metric("Duplicates removed", f"{cleaning_report['duplicates_removed']:,}")
    metrics[3].metric("Blank rows removed", f"{cleaning_report['empty_rows_removed']:,}")
    metrics[4].metric("Missing cells", f"{cleaning_report['missing_cells']:,}")
    profile = pd.DataFrame({
        "Column": df.columns, "Data type": [str(x) for x in df.dtypes],
        "Missing": [int(df[c].isna().sum()) for c in df.columns],
        "Unique": [int(df[c].nunique(dropna=True)) for c in df.columns],
    })
    show_dataframe(profile, width="stretch", hide_index=True)
    left, right = st.columns(2)
    with left:
        st.markdown("#### Missing values by column")
        missing = profile.set_index("Column")["Missing"]
        st.bar_chart(missing[missing > 0] if (missing > 0).any() else pd.Series({"No missing values": 0}))
    with right:
        st.markdown("#### Numeric summary")
        if not df.select_dtypes(include=np.number).empty:
            show_dataframe(df.describe().transpose(), width="stretch")
        else:
            st.info("No numeric columns in this dataset.")
    with st.expander("Preview cleaned dataset"):
        show_dataframe(df.head(200), width="stretch")
    st.download_button("⬇️ Download cleaned CSV", df.to_csv(index=False).encode("utf-8"),
                       "veyro_cleaned_dataset.csv", "text/csv")

with analysis_tab:
    st.subheader("Exploratory data analysis")
    st.caption("Charts and summaries are descriptive; review data quality before interpreting patterns.")
    numeric_cols = df.select_dtypes(include=np.number).columns.tolist()
    categorical_cols = df.select_dtypes(exclude=np.number).columns.tolist()
    if numeric_cols:
        measure = st.selectbox("Numeric measure", numeric_cols, key="analysis_measure")
        groups = ["(No grouping)"] + categorical_cols
        group_by = st.selectbox("Group by", groups, key="analysis_group")
        series = pd.to_numeric(df[measure], errors="coerce").dropna()
        kpis = st.columns(4)
        kpis[0].metric("Total", f"{series.sum():,.2f}")
        kpis[1].metric("Mean", f"{series.mean():,.2f}")
        kpis[2].metric("Median", f"{series.median():,.2f}")
        kpis[3].metric("Valid records", f"{len(series):,}")
        if group_by != "(No grouping)":
            grouped = df.groupby(group_by, dropna=False)[measure].agg(["sum", "mean", "count"]).sort_values("sum", ascending=False).head(25)
            a, b = st.columns(2)
            with a:
                st.markdown(f"**{measure} total by {group_by}**")
                st.bar_chart(grouped["sum"])
            with b:
                st.markdown(f"**{measure} average by {group_by}**")
                st.bar_chart(grouped["mean"])
            show_dataframe(grouped.reset_index(), width="stretch", hide_index=True)
        else:
            st.line_chart(series.reset_index(drop=True))
        if categorical_cols:
            filter_col = st.selectbox("Filter category", ["(None)"] + categorical_cols)
            if filter_col != "(None)":
                options = sorted(df[filter_col].dropna().astype(str).unique().tolist())
                chosen = st.multiselect(f"Select {filter_col}", options, default=options)
                filtered = df[df[filter_col].astype(str).isin(chosen)]
                st.caption(f"{len(filtered):,} / {len(df):,} rows")
                show_dataframe(filtered.head(150), width="stretch")
                st.download_button("⬇️ Export filtered rows", filtered.to_csv(index=False).encode("utf-8"),
                                   "veyro_filtered_data.csv", "text/csv")
    else:
        st.warning("Business charts need at least one numeric column.")
    if len(numeric_cols) >= 2:
        st.markdown("#### Numeric correlation")
        corr = df[numeric_cols].corr(numeric_only=True)
        show_dataframe(corr.style.format("{:.2f}"), width="stretch")
        upper_triangle = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))
        corr_pairs = upper_triangle.stack().rename("Correlation").reset_index()
        if not corr_pairs.empty:
            corr_pairs.columns = ["Feature 1", "Feature 2", "Correlation"]
            corr_pairs["Absolute correlation"] = corr_pairs["Correlation"].abs()
            corr_pairs["Feature pair"] = corr_pairs["Feature 1"].astype(str) + " ↔ " + corr_pairs["Feature 2"].astype(str)
            top_pairs = corr_pairs.sort_values("Absolute correlation", ascending=False).head(15)
            st.markdown("**Strongest numeric relationships**")
            st.bar_chart(top_pairs.set_index("Feature pair")[["Absolute correlation"]])
            show_dataframe(top_pairs[["Feature 1", "Feature 2", "Correlation"]],
                         width="stretch", hide_index=True)
        else:
            st.info("No valid numeric correlations could be calculated for this dataset.")

with training_tab:
    st.subheader("Train and compare algorithms")
    st.caption("Algorithms are selected using cross-validation on training data; the hold-out test set is reserved for final evaluation.")
    target = prep_target
    st.caption(f"Protected target column: **{target}**")
    suggested = infer_task(df[target])
    task = st.radio("Problem type", ["Regression", "Classification"],
                    index=0 if suggested == "regression" else 1, horizontal=True).lower()
    feature_options = [c for c in df.columns if c != target]
    features = st.multiselect("Input features", feature_options, default=feature_options)
    test_fraction = st.slider("Test data proportion", .1, .4, .2, .05)
    cv_folds = st.slider("Cross-validation folds (algorithm comparison)", 2, 5, 5, 1,
                         help="The number of folds is automatically reduced if a classification class has too few training rows.")
    train_col, compare_col, tune_col = st.columns(3)
    with train_col:
        train_clicked = st.button("🚀 Train selected model", type="primary", width="stretch")
    with compare_col:
        compare_clicked = st.button("⚖️ Compare all algorithms", width="stretch")
    with tune_col:
        tune_clicked = st.button("🎯 Tune Random Forest", width="stretch")
    if train_clicked or compare_clicked or tune_clicked:
        try:
            with st.spinner("Preparing data and fitting models..."):
                comparison = None
                if compare_clicked:
                    comparison, result = compare_dataset_models(df, target, task, features, test_fraction, cv_folds=cv_folds)
                elif tune_clicked:
                    result = tune_dataset_model(df, target, task, features, test_fraction, cv_folds=cv_folds)
                else:
                    result = train_dataset_model(df, target, task, features, test_fraction)
                result["dataset_id"] = dataset_id
                result["dataset_name"] = dataset_label
                result["trained_at"] = datetime.now(timezone.utc).isoformat()
                st.session_state["veyro_model_result"] = result
                st.session_state["veyro_model_dataset"] = dataset_id
                st.session_state["veyro_model_comparison"] = comparison
                st.success(f"{result['algorithm']} trained successfully.")
        except Exception as exc:
            st.error(f"Training failed: {exc}")
    result = st.session_state.get("veyro_model_result")
    if result and st.session_state.get("veyro_model_dataset") == dataset_id:
        st.markdown(f"#### {result['algorithm']} · hold-out evaluation")
        st.caption(f"{result['train_rows']:,} training rows · {result['test_rows']:,} test rows · {result['dropped_target_rows']:,} rows excluded for missing/invalid target")
        metric_cols = st.columns(len(result["metrics"]))
        for col, (name, value) in zip(metric_cols, result["metrics"].items()):
            col.metric(name, f"{value:.4f}")
        model_buffer = BytesIO()
        joblib.dump(result["model"], model_buffer)
        model_buffer.seek(0)
        st.download_button(
            "⬇️ Download trained model (.joblib)",
            data=model_buffer.getvalue(),
            file_name=f"veyro_{result['task']}_model.joblib",
            mime="application/octet-stream",
            help="The exported pipeline includes preprocessing and the fitted estimator.",
        )
        if result.get("best_params"):
            st.markdown("#### Best hyperparameters")
            st.json(result["best_params"])
            st.caption(f"Selected from {result['tuning_iterations']} randomized configurations using {result['cv_folds']}-fold training-only cross-validation.")
        comparison_table = st.session_state.get("veyro_model_comparison")
        if comparison_table is not None:
            st.markdown("#### Algorithm leaderboard")
            show_dataframe(comparison_table, width="stretch", hide_index=True)
            if result.get("cv_metric"):
                direction = "lowest" if task == "regression" else "highest"
                st.caption(
                    f"Selected by {direction} {result['cv_metric']} across "
                    f"{result['cv_folds']} folds on training data. Hold-out metrics above "
                    "are the final evaluation on data not used for model selection."
                )

with explain_tab:
    result = st.session_state.get("veyro_model_result")
    if not result or result.get("dataset_id") != dataset_id:
        st.info("Train a model for the active dataset first.")
    else:
        st.subheader("Understand model behaviour")
        importance = get_feature_importance(result)
        if not importance.empty:
            st.markdown("#### Feature importance / coefficient magnitude")
            st.bar_chart(importance.set_index("Feature")["Importance"])
            show_dataframe(importance, width="stretch", hide_index=True)
        else:
            st.info("This estimator does not expose built-in feature importance.")
        if result["task"] == "classification":
            st.markdown("#### Confusion matrix")
            matrix = pd.DataFrame(result["confusion_matrix"],
                                  index=[f"Actual {x}" for x in result["class_labels"]],
                                  columns=[f"Predicted {x}" for x in result["class_labels"]])
            show_dataframe(matrix, width="stretch")
            st.markdown("#### Per-class report")
            show_dataframe(pd.DataFrame(result["classification_report"]).transpose(),
                         width="stretch")
        else:
            st.markdown("#### Actual vs predicted")
            scatter = pd.DataFrame({"Actual": result["actual"], "Predicted": result["predicted"]})
            st.scatter_chart(scatter, x="Actual", y="Predicted", width="stretch")
            residuals = scatter["Actual"] - scatter["Predicted"]
            st.markdown("#### Residual distribution")
            st.bar_chart(residuals.reset_index(drop=True))
        st.warning("Feature importance and coefficient magnitude describe model behaviour, not causation. They can be affected by correlated features, encoding, and sample composition.")

with prediction_tab:
    result = st.session_state.get("veyro_model_result")
    if not result or result.get("dataset_id") != dataset_id:
        st.info("Train a model for the active dataset before generating predictions.")
    else:
        st.subheader(f"Predict {result['target']}")
        inputs = {}
        with st.form("veyro_prediction_form"):
            cols = st.columns(2)
            for i, feature in enumerate(result["features"]):
                series = df[feature]
                with cols[i % 2]:
                    if pd.api.types.is_numeric_dtype(series):
                        clean = pd.to_numeric(series, errors="coerce").dropna()
                        default = float(clean.median()) if not clean.empty else 0.0
                        low = float(clean.min()) if not clean.empty else default - 1
                        high = float(clean.max()) if not clean.empty else default + 1
                        if not np.isfinite(low) or not np.isfinite(high):
                            low, high = default - 1, default + 1
                        if low == high:
                            inputs[feature] = st.number_input(feature, value=default)
                        else:
                            inputs[feature] = st.number_input(feature, min_value=low, max_value=high,
                                                              value=min(max(default, low), high))
                    else:
                        options = sorted(series.dropna().astype(str).unique().tolist())
                        inputs[feature] = st.selectbox(feature, options) if options else st.text_input(feature)
            submitted = st.form_submit_button("✨ Generate prediction", type="primary")
        if submitted:
            try:
                prediction = make_prediction(result["model"], inputs)
                entry = {"time": datetime.now(timezone.utc).isoformat(), "dataset": dataset_label,
                         "dataset_id": dataset_id, "task": result["task"], "target": result["target"],
                         "algorithm": result["algorithm"], "prediction": str(prediction),
                         "inputs": {k: str(v) for k, v in inputs.items()}}
                st.session_state["veyro_history"].append(entry)
                st.session_state["veyro_last_prediction"] = entry
            except Exception as exc:
                st.error(f"Prediction failed: {exc}")
        last = st.session_state.get("veyro_last_prediction")
        if last and last.get("dataset_id") == dataset_id:
            st.success(f"Predicted {last['target']}: {last['prediction']}")

with reports_tab:
    result = st.session_state.get("veyro_model_result")
    if not result or result.get("dataset_id") != dataset_id:
        st.info("Train a model for this dataset to create a report.")
    else:
        st.subheader("Export project and model reports")
        importance = get_feature_importance(result)
        comparison = st.session_state.get("veyro_model_comparison")
        report_rows = [{"Metric": k, "Value": v} for k, v in result["metrics"].items()]
        report_rows.extend([{"Metric": "Task", "Value": result["task"]},
                            {"Metric": "Target", "Value": result["target"]},
                            {"Metric": "Algorithm", "Value": result["algorithm"]}])
        report_df = pd.DataFrame(report_rows)
        c1, c2 = st.columns(2)
        with c1:
            st.download_button("⬇️ Download metrics CSV", report_df.to_csv(index=False).encode("utf-8"),
                               "veyro_model_metrics.csv", "text/csv", width="stretch")
        with c2:
            pdf_bytes = make_pdf_report(dataset_label, result, comparison, importance,
                                        len(st.session_state["veyro_history"]))
            st.download_button("📄 Download PDF report", pdf_bytes, "veyro_model_report.pdf",
                               "application/pdf", width="stretch")
        if comparison is not None:
            st.download_button("⬇️ Download comparison CSV", comparison.to_csv(index=False).encode("utf-8"),
                               "veyro_algorithm_comparison.csv", "text/csv")
        if not importance.empty:
            st.download_button("⬇️ Download feature analysis CSV", importance.to_csv(index=False).encode("utf-8"),
                               "veyro_feature_importance.csv", "text/csv")
        st.caption("Reports contain hold-out evaluation results and a non-causality disclaimer.")

with history_tab:
    st.subheader("Prediction history")
    history = st.session_state.get("veyro_history", [])
    if history:
        history_df = pd.DataFrame([{k: v for k, v in item.items() if k != "inputs"} for item in history])
        show_dataframe(history_df, width="stretch", hide_index=True)
        st.download_button("⬇️ Export prediction history", history_df.to_csv(index=False).encode("utf-8"),
                           "veyro_prediction_history.csv", "text/csv")
        if st.button("Clear session history"):
            st.session_state["veyro_history"] = []
            st.rerun()
    else:
        st.info("Predictions made in this browser session will appear here.")
    st.caption("History is temporary and clears when the Streamlit session ends.")

with about_tab:
    st.subheader("About VEYRO")
    st.markdown("""
    **VEYRO Multi-Dataset Analytics & ML Studio** is an educational portfolio application.

    - **Data:** built-in Sample Superstore or uploaded CSV/XLSX
    - **Analytics:** dataset profile, missing values, descriptive statistics, filters and correlations
    - **Machine learning:** regression and classification pipelines with algorithm comparison
    - **Explainability:** feature importance, linear coefficient magnitude, confusion matrix and residual/actual-predicted views
    - **Reports:** CSV exports and a PDF model report
    - **History:** session-only prediction log

    **Responsible use:** hold-out scores are not guarantees of future performance. Feature importance is not causal evidence. Uploaded data and model history are not persistently stored by this prototype.
    """)
    st.caption("Python · Pandas · Scikit-learn · Streamlit · ReportLab")
