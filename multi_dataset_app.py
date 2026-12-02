from __future__ import annotations

from io import BytesIO
import hashlib

import numpy as np
import pandas as pd
import streamlit as st

from src.multi_dataset import infer_task, inspect_and_clean, make_prediction, train_dataset_model

st.set_page_config(page_title="VEYRO | Multi-Dataset ML Studio", page_icon="📈", layout="wide")
st.markdown("""
<style>
.block-container {max-width: 1440px; padding-top: 2rem;}
.hero {padding: 1.5rem 1.7rem; border: 1px solid rgba(128,128,128,.2);
border-radius: 18px; background: linear-gradient(115deg, rgba(224,79,103,.14), rgba(90,110,160,.08));}
.eyebrow {color:#e04f67; font-size:.78rem; font-weight:750; letter-spacing:.12em;}
</style>
""", unsafe_allow_html=True)

st.markdown('<div class="hero"><div class="eyebrow">VEYRO · DATA SCIENCE STUDIO</div><h1>Multi-Dataset Analytics & ML</h1><p>Explore business data, train regression or classification models, and generate predictions from your own datasets.</p></div>', unsafe_allow_html=True)
st.write("")

DEFAULT_DATA_URL = "https://raw.githubusercontent.com/StephDacu/Superstore-Dataset/main/SampleSuperstore.csv"

@st.cache_data(show_spinner="Loading Sample Superstore dataset...")
def load_sample():
    return pd.read_csv(DEFAULT_DATA_URL, encoding="latin1")

def read_upload(uploaded):
    content = uploaded.getvalue()
    if uploaded.name.lower().endswith(".csv"):
        try:
            return pd.read_csv(BytesIO(content))
        except UnicodeDecodeError:
            return pd.read_csv(BytesIO(content), encoding="latin1")
    if uploaded.name.lower().endswith((".xlsx")):
        return pd.read_excel(BytesIO(content))
    raise ValueError("Upload a CSV or Excel file.")

with st.sidebar:
    st.markdown("## 📈 VEYRO")
    st.caption("MULTI-DATASET ML STUDIO")
    st.divider()
    source = st.radio("Choose dataset", ["Sample Superstore", "Upload your dataset"])
    uploaded = None
    if source == "Upload your dataset":
        uploaded = st.file_uploader("Upload CSV or Excel", type=["csv", "xlsx"])
        st.caption("Your uploaded data is processed in this app session. Avoid uploading confidential or personal data.")

try:
    if source == "Sample Superstore":
        raw_df = load_sample()
        dataset_label = "Sample Superstore"
    elif uploaded is not None:
        raw_df = read_upload(uploaded)
        dataset_label = uploaded.name
    else:
        st.info("Upload a CSV or Excel file from the sidebar, or choose Sample Superstore.")
        st.stop()

    df, cleaning_report = inspect_and_clean(raw_df)
except Exception as exc:
    st.error(f"Could not load this dataset: {exc}")
    st.stop()

dataset_id = hashlib.sha256(pd.util.hash_pandas_object(df, index=True).values.tobytes()).hexdigest()\nst.success(f"Active dataset: {dataset_label} · {len(df):,} rows · {len(df.columns):,} columns")
overview_tab, analysis_tab, training_tab, prediction_tab, about_tab = st.tabs(
    ["🗂️ Data overview", "📊 Business analysis", "🧠 Model training", "🔮 Prediction", "ℹ️ About"]
)

with overview_tab:
    st.subheader("Dataset health and structure")
    metric_cols = st.columns(5)
    metric_cols[0].metric("Rows", f"{len(df):,}")
    metric_cols[1].metric("Columns", f"{len(df.columns):,}")
    metric_cols[2].metric("Duplicates removed", f"{cleaning_report['duplicates_removed']:,}")
    metric_cols[3].metric("Blank rows removed", f"{cleaning_report['empty_rows_removed']:,}")
    metric_cols[4].metric("Missing cells", f"{cleaning_report['missing_cells']:,}")
    st.markdown("#### Column profile")
    profile = pd.DataFrame({
        "Column": df.columns,
        "Data type": [str(dtype) for dtype in df.dtypes],
        "Missing values": [int(df[column].isna().sum()) for column in df.columns],
        "Unique values": [int(df[column].nunique(dropna=True)) for column in df.columns],
    })
    st.dataframe(profile, use_container_width=True, hide_index=True)
    with st.expander("Preview cleaned data"):
        st.dataframe(df.head(100), use_container_width=True)
    st.download_button("⬇️ Download cleaned dataset", df.to_csv(index=False).encode("utf-8"),
                       file_name="veyro_cleaned_dataset.csv", mime="text/csv")

with analysis_tab:
    st.subheader("Exploratory business analysis")
    numeric_cols = df.select_dtypes(include=np.number).columns.tolist()
    categorical_cols = df.select_dtypes(exclude=np.number).columns.tolist()
    if not numeric_cols:
        st.warning("No numeric columns found. Descriptive charts need at least one numeric column.")
    else:
        measure = st.selectbox("Numeric measure", numeric_cols, key="analysis_measure")
        group_options = ["(No grouping)"] + categorical_cols
        group_by = st.selectbox("Group by", group_options, key="analysis_group")
        valid_measure = pd.to_numeric(df[measure], errors="coerce").dropna()
        kpis = st.columns(4)
        kpis[0].metric("Total", f"{valid_measure.sum():,.2f}")
        kpis[1].metric("Average", f"{valid_measure.mean():,.2f}")
        kpis[2].metric("Median", f"{valid_measure.median():,.2f}")
        kpis[3].metric("Records", f"{len(valid_measure):,}")
        if group_by != "(No grouping)":
            grouped = df.groupby(group_by, dropna=False)[measure].agg(["sum", "mean", "count"]).sort_values("sum", ascending=False).head(20)
            chart_left, chart_right = st.columns(2)
            with chart_left:
                st.markdown(f"#### {measure} by {group_by}")
                st.bar_chart(grouped["sum"])
            with chart_right:
                st.markdown("#### Average by group")
                st.bar_chart(grouped["mean"])
            st.dataframe(grouped.reset_index(), use_container_width=True, hide_index=True)
        else:
            st.bar_chart(valid_measure.reset_index(drop=True))
        if categorical_cols:
            filter_col = st.selectbox("Optional category filter", ["(None)"] + categorical_cols)
            if filter_col != "(None)":
                values = sorted(df[filter_col].dropna().astype(str).unique().tolist())
                selected = st.multiselect(f"Filter {filter_col}", values, default=values)
                filtered = df[df[filter_col].astype(str).isin(selected)]
                st.caption(f"{len(filtered):,} of {len(df):,} records")
                st.dataframe(filtered.head(100), use_container_width=True)
                st.download_button("⬇️ Download filtered data", filtered.to_csv(index=False).encode("utf-8"),
                                   file_name="veyro_filtered_data.csv", mime="text/csv")

with training_tab:
    st.subheader("Train a model for the active dataset")
    st.caption("Choose regression for a numeric target or classification for a category/label target.")
    target = st.selectbox("Target column", df.columns.tolist(), key="ml_target")
    suggested_task = infer_task(df[target])
    task_choice = st.radio("Problem type", ["Regression", "Classification"],
                           index=0 if suggested_task == "regression" else 1, horizontal=True)
    task = task_choice.lower()
    feature_options = [column for column in df.columns if column != target]
    default_features = feature_options
    features = st.multiselect("Input features", feature_options, default=default_features)
    test_fraction = st.slider("Test data proportion", 0.1, 0.4, 0.2, 0.05)
    if st.button("🚀 Train model", type="primary", use_container_width=True):
        try:
            with st.spinner("Preparing data and training the model..."):
                result = train_dataset_model(df, target, task, features, test_fraction)
            st.session_state["veyro_model_result"] = result
            st.session_state["veyro_model_dataset"] = dataset_id
            st.success("Model trained successfully.")
        except Exception as exc:
            st.error(f"Model training failed: {exc}")

    result = st.session_state.get("veyro_model_result")
    if result and st.session_state.get("veyro_model_dataset") == dataset_id:
        st.markdown("#### Hold-out evaluation")
        st.caption(f"Training rows: {result['train_rows']:,} · Test rows: {result['test_rows']:,} · Target-missing rows excluded: {result['dropped_target_rows']:,}")
        metric_cols = st.columns(len(result["metrics"]))
        for column, (metric_name, metric_value) in zip(metric_cols, result["metrics"].items()):
            column.metric(metric_name, f"{metric_value:.4f}")
        comparison = pd.DataFrame({"Actual": result["actual"], "Predicted": result["predicted"]})
        if task == "regression":
            st.scatter_chart(comparison, x="Actual", y="Predicted", use_container_width=True)
            st.bar_chart((comparison["Actual"] - comparison["Predicted"]).rename("Prediction error"))
        else:
            st.dataframe(comparison, use_container_width=True, hide_index=True)
            st.markdown("#### Classification report")
            st.dataframe(pd.DataFrame(result["classification_report"]).transpose(),
                         use_container_width=True)
        st.info("Evaluation describes this fixed hold-out split only. It is not a guarantee of future performance; predictive patterns do not establish causation.")

with prediction_tab:
    result = st.session_state.get("veyro_model_result")
    if not result or st.session_state.get("veyro_model_dataset") != dataset_id:
        st.info("Train a model for this dataset in the Model Training tab before making predictions.")
    else:
        st.subheader(f"Predict {result['target']}")
        input_values = {}
        with st.form("dynamic_prediction_form"):
            columns = st.columns(2)
            for index, feature in enumerate(result["features"]):
                series = df[feature]
                with columns[index % 2]:
                    if pd.api.types.is_numeric_dtype(series):
                        median = pd.to_numeric(series, errors="coerce").median()
                        minimum = float(pd.to_numeric(series, errors="coerce").min())
                        maximum = float(pd.to_numeric(series, errors="coerce").max())
                        default = float(median) if pd.notna(median) else 0.0
                        if minimum == maximum:
                            input_values[feature] = st.number_input(feature, value=default)
                        else:
                            input_values[feature] = st.number_input(
                                feature, min_value=minimum, max_value=maximum, value=min(max(default, minimum), maximum)
                            )
                    else:
                        options = series.dropna().astype(str).unique().tolist()
                        options = sorted(options)
                        input_values[feature] = st.selectbox(feature, options) if options else st.text_input(feature)
            predict_clicked = st.form_submit_button("✨ Generate prediction", type="primary")
        if predict_clicked:
            try:
                prediction = make_prediction(result["model"], input_values)
                st.session_state["veyro_last_prediction"] = {
                    "dataset": dataset_id, "dataset_name": dataset_label, "target": result["target"],
                    "prediction": str(prediction), "inputs": input_values.copy(),
                }
            except Exception as exc:
                st.error(f"Prediction failed: {exc}")
        last_prediction = st.session_state.get("veyro_last_prediction")
        if last_prediction and last_prediction["dataset"] == dataset_id:
            st.success(f"Predicted {last_prediction['target']}: {last_prediction['prediction']}")

with about_tab:
    st.subheader("About VEYRO Multi-Dataset ML Studio")
    st.markdown("""
    This application supports exploratory analysis and supervised machine learning
    on a built-in retail dataset or a user-uploaded CSV/Excel dataset.

    **Supported tasks**
    - Regression: predict numeric outcomes such as sales, revenue or price.
    - Classification: predict labels such as churn categories or customer segments.

    **Responsible interpretation**
    - Metrics describe the selected hold-out split, not guaranteed future performance.
    - Feature importance and prediction patterns are not causal explanations.
    - Model quality depends on data quality, feature selection and representativeness.
    - Uploaded files are handled in the active app session; this prototype does not provide persistent private storage.
    """)
    st.caption("VEYRO · Built with Python, Pandas, Scikit-learn and Streamlit")
