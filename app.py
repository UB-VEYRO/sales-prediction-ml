from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

BASE_DIR = Path(__file__).resolve().parent
MODEL_FILE = BASE_DIR / "models" / "sales_prediction_model.joblib"
DATA_FILE = BASE_DIR / "data" / "processed" / "superstore_cleaned.csv"
OUTPUT_DIR = BASE_DIR / "outputs"

st.set_page_config(
    page_title="Sales Prediction | VEYRO",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------- Styling ----------
st.markdown(
    """
    <style>
    :root {
        --veyro-accent: #e04f67;
        --veyro-muted: #8b95a7;
    }
    .block-container {
        padding-top: 2rem;
        padding-bottom: 2.5rem;
        max-width: 1440px;
    }
    [data-testid="stSidebar"] {
        border-right: 1px solid rgba(128, 128, 128, 0.18);
    }
    .hero {
        padding: 1.5rem 1.7rem;
        border: 1px solid rgba(128, 128, 128, 0.22);
        border-radius: 18px;
        background: linear-gradient(115deg, rgba(224,79,103,.14), rgba(90,110,160,.08));
        margin-bottom: 1.3rem;
    }
    .eyebrow {
        color: var(--veyro-accent);
        font-size: .78rem;
        font-weight: 750;
        letter-spacing: .12em;
        text-transform: uppercase;
        margin-bottom: .45rem;
    }
    .hero h1 {
        margin: 0;
        padding: 0;
        font-size: clamp(1.8rem, 3vw, 2.6rem);
        letter-spacing: -.04em;
    }
    .hero p {
        color: var(--veyro-muted);
        margin: .55rem 0 0 0;
        font-size: 1rem;
    }
    div[data-testid="stMetric"] {
        padding: 1rem 1.1rem;
        border: 1px solid rgba(128, 128, 128, .2);
        border-radius: 14px;
        background: rgba(128, 128, 128, .045);
    }
    div[data-testid="stMetricLabel"] p {
        font-size: .86rem;
    }
    .section-note {
        color: var(--veyro-muted);
        font-size: .92rem;
        margin-top: -.45rem;
        margin-bottom: 1rem;
    }
    .result-panel {
        border: 1px solid rgba(46, 160, 100, .45);
        border-radius: 16px;
        padding: 1.2rem 1.4rem;
        background: rgba(46, 160, 100, .07);
        margin-top: 1rem;
    }
    .result-label {
        color: var(--veyro-muted);
        font-size: .85rem;
        font-weight: 600;
    }
    .result-value {
        font-size: clamp(2rem, 4vw, 3rem);
        font-weight: 800;
        letter-spacing: -.04em;
        margin: .15rem 0;
    }
    div.stButton > button[kind="primary"],
    div.stFormSubmitButton > button[kind="primary"] {
        border-radius: 10px;
        min-height: 3rem;
        font-weight: 700;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------- Data and model ----------
@st.cache_resource
def load_model():
    if not MODEL_FILE.exists():
        raise FileNotFoundError(
            f"Trained model not found at {MODEL_FILE}. "
            "Run: python src/train_model.py"
        )
    return joblib.load(MODEL_FILE)


@st.cache_data
def load_data():
    if not DATA_FILE.exists():
        raise FileNotFoundError(
            f"Cleaned dataset not found at {DATA_FILE}. "
            "Run: python src/data_cleaning.py"
        )
    return pd.read_csv(DATA_FILE)


try:
    model = load_model()
    df = load_data()
except Exception as exc:
    st.error("The dashboard could not load its required files.")
    st.code(str(exc))
    st.info(
        "Prepare the dataset and model by running "
        "`python src/data_cleaning.py` followed by "
        "`python src/train_model.py`."
    )
    st.stop()


# ---------- Header ----------
st.markdown(
    """
    <div class="hero">
        <div class="eyebrow">VEYRO · MACHINE LEARNING PROJECT</div>
        <h1>Retail Sales Intelligence</h1>
        <p>Explore retail performance and estimate sales with a tuned
        Random Forest regression model.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# ---------- Sidebar ----------
with st.sidebar:
    st.markdown("## 📈 VEYRO")
    st.caption("SALES INTELLIGENCE")
    st.divider()
    st.markdown("### Project snapshot")
    st.metric("Clean transactions", f"{len(df):,}")
    st.metric("Model R²", "0.3816")
    st.metric("Model MAE", "$175.61")
    st.divider()
    st.markdown("**Model**")
    st.write("Tuned Random Forest Regressor")
    st.markdown("**Dataset**")
    st.write("Sample Superstore · United States")
    st.caption("Educational project · Predictions are estimates.")


# ---------- Main navigation ----------
prediction_tab, analysis_tab, performance_tab, about_tab = st.tabs(
    ["🧮  Sales prediction", "📊  Business analysis", "🎯  Model performance", "ℹ️  Project details"]
)

with prediction_tab:
    st.subheader("Estimate sales for an order")
    st.markdown(
        '<p class="section-note">Enter the order characteristics below. '
        'Choose values represented in the training dataset.</p>',
        unsafe_allow_html=True,
    )

    with st.form("sales_prediction_form"):
        product_col, customer_col = st.columns(2, gap="large")

        with product_col:
            st.markdown("#### 🛍️ Product and order")
            categories = sorted(df["Category"].dropna().unique().tolist())
            category = st.selectbox("Product category", categories)

            subcategories = sorted(
                df.loc[df["Category"] == category, "Sub-Category"]
                .dropna()
                .unique()
                .tolist()
            )
            subcategory = st.selectbox("Product sub-category", subcategories)

            quantity = st.number_input(
                "Quantity",
                min_value=int(df["Quantity"].min()),
                max_value=int(df["Quantity"].max()),
                value=min(3, int(df["Quantity"].max())),
                step=1,
            )
            discount = st.slider(
                "Discount",
                min_value=float(df["Discount"].min()),
                max_value=float(df["Discount"].max()),
                value=min(0.10, float(df["Discount"].max())),
                step=0.05,
                format="%.2f",
            )

        with customer_col:
            st.markdown("#### 👤 Customer and location")
            segment = st.selectbox(
                "Customer segment",
                sorted(df["Segment"].dropna().unique().tolist()),
            )
            ship_mode = st.selectbox(
                "Shipping mode",
                sorted(df["Ship Mode"].dropna().unique().tolist()),
            )
            state = st.selectbox(
                "State",
                sorted(df["State"].dropna().unique().tolist()),
            )
            state_data = df[df["State"] == state]
            city = st.selectbox(
                "City",
                sorted(state_data["City"].dropna().unique().tolist()),
            )
            region_values = sorted(
                state_data.loc[state_data["City"] == city, "Region"]
                .dropna()
                .unique()
                .tolist()
            )
            region = region_values[0]

            st.text_input("Region", value=region, disabled=True)

        submitted = st.form_submit_button(
            "✨  Predict sales",
            type="primary",
            use_container_width=True,
        )

    if submitted:
        input_data = pd.DataFrame(
            [
                {
                    "Quantity": quantity,
                    "Discount": discount,
                    "Ship Mode": ship_mode,
                    "Segment": segment,
                    "City": city,
                    "State": state,
                    "Region": region,
                    "Category": category,
                    "Sub-Category": subcategory,
                }
            ]
        )

        try:
            prediction = float(model.predict(input_data)[0])
            result_record = {
                "Predicted Sales ($)": round(prediction, 2),
                "Category": category,
                "Sub-Category": subcategory,
                "Quantity": int(quantity),
                "Discount": float(discount),
                "Segment": segment,
                "Ship Mode": ship_mode,
                "City": city,
                "State": state,
                "Region": region,
            }
            st.session_state["sales_prediction_result"] = {
                "value": prediction,
                "category": category,
                "subcategory": subcategory,
                "quantity": quantity,
                "city": city,
                "state": state,
            }
            if "prediction_history" not in st.session_state:
                st.session_state["prediction_history"] = []
            st.session_state["prediction_history"].insert(0, result_record)
        except Exception as exc:
            st.error(f"Prediction failed: {exc}")

    result = st.session_state.get("sales_prediction_result")
    if result:
        st.markdown(
            f"""
            <div class="result-panel">
                <div class="result-label">ESTIMATED ORDER SALES</div>
                <div class="result-value">${result["value"]:,.2f}</div>
                <div class="result-label">
                    {result["quantity"]} × {result["subcategory"]} ·
                    {result["category"]} · {result["city"]}, {result["state"]}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.caption(
            "This value is a model estimate, not a guaranteed transaction "
            "amount. Actual sales can differ from the prediction."
        )

    history = st.session_state.get("prediction_history", [])
    if history:
        st.divider()
        st.markdown("#### Recent prediction history")
        history_df = pd.DataFrame(history)
        st.dataframe(history_df, use_container_width=True, hide_index=True)
        st.download_button(
            "⬇️ Download prediction history (CSV)",
            data=history_df.to_csv(index=False).encode("utf-8"),
            file_name="veyro_prediction_history.csv",
            mime="text/csv",
            use_container_width=True,
        )
        if st.button("Clear prediction history", key="clear_prediction_history"):
            st.session_state["prediction_history"] = []
            st.rerun()


with analysis_tab:
    st.subheader("Business performance overview")
    st.markdown(
        '<p class="section-note">Explore the transaction data with live filters. '
        'All metrics and charts update when filters change.</p>',
        unsafe_allow_html=True,
    )

    filter_col1, filter_col2, filter_col3 = st.columns(3)
    with filter_col1:
        selected_regions = st.multiselect(
            "Region",
            sorted(df["Region"].dropna().unique().tolist()),
            default=sorted(df["Region"].dropna().unique().tolist()),
        )
    with filter_col2:
        selected_categories = st.multiselect(
            "Category",
            sorted(df["Category"].dropna().unique().tolist()),
            default=sorted(df["Category"].dropna().unique().tolist()),
        )
    with filter_col3:
        selected_segments = st.multiselect(
            "Customer segment",
            sorted(df["Segment"].dropna().unique().tolist()),
            default=sorted(df["Segment"].dropna().unique().tolist()),
        )

    filtered_df = df[
        df["Region"].isin(selected_regions)
        & df["Category"].isin(selected_categories)
        & df["Segment"].isin(selected_segments)
    ]

    if filtered_df.empty:
        st.warning("No transactions match these filters. Select at least one value in each filter.")
    else:
        sales_total = float(filtered_df["Sales"].sum())
        profit_total = float(filtered_df["Profit"].sum())
        quantity_total = int(filtered_df["Quantity"].sum())
        average_order_sales = float(filtered_df["Sales"].mean())
        record_count = len(filtered_df)
        profit_margin = (profit_total / sales_total * 100) if sales_total else 0.0

        metric_cols = st.columns(5)
        metric_cols[0].metric("Total sales", f"${sales_total:,.2f}")
        metric_cols[1].metric("Total profit", f"${profit_total:,.2f}")
        metric_cols[2].metric("Units sold", f"{quantity_total:,}")
        metric_cols[3].metric("Avg. record sales", f"${average_order_sales:,.2f}")
        metric_cols[4].metric("Profit margin", f"{profit_margin:.1f}%")

        st.caption(f"Showing {record_count:,} of {len(df):,} cleaned transactions.")
        st.divider()

        category_sales = (
            filtered_df.groupby("Category")["Sales"].sum().sort_values(ascending=False)
        )
        region_sales = (
            filtered_df.groupby("Region")["Sales"].sum().sort_values(ascending=False)
        )
        category_profit = (
            filtered_df.groupby("Category")["Profit"].sum().sort_values(ascending=False)
        )
        subcategory_sales = (
            filtered_df.groupby("Sub-Category")["Sales"]
            .sum()
            .sort_values(ascending=False)
            .head(10)
        )

        chart_col1, chart_col2 = st.columns(2, gap="large")
        with chart_col1:
            st.markdown("#### Sales by category")
            st.bar_chart(category_sales, use_container_width=True)
        with chart_col2:
            st.markdown("#### Sales by region")
            st.bar_chart(region_sales, use_container_width=True)

        chart_col3, chart_col4 = st.columns(2, gap="large")
        with chart_col3:
            st.markdown("#### Profit by category")
            st.bar_chart(category_profit, use_container_width=True)
        with chart_col4:
            st.markdown("#### Top 10 sub-categories by sales")
            st.bar_chart(subcategory_sales, use_container_width=True)

        st.divider()
        st.markdown("#### Filtered transaction sample")
        st.dataframe(
            filtered_df[
                ["Category", "Sub-Category", "Region", "Segment", "Quantity", "Sales", "Profit"]
            ].head(15),
            use_container_width=True,
            hide_index=True,
        )

        st.caption(
            "These are descriptive summaries of the selected historical transactions. "
            "Feature importance is available in the model outputs and does not establish causation."
        )
        st.download_button(
            "⬇️ Download filtered transactions (CSV)",
            data=filtered_df.to_csv(index=False).encode("utf-8"),
            file_name="veyro_filtered_sales_analysis.csv",
            mime="text/csv",
            use_container_width=True,
        )


with performance_tab:
    st.subheader("Model performance")
    st.markdown(
        '<p class="section-note">Evaluate the tuned Random Forest on the same '
        'held-out 20% test split used during model development.</p>',
        unsafe_allow_html=True,
    )

    from sklearn.dummy import DummyRegressor
    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
    from sklearn.model_selection import train_test_split
    import numpy as np

    @st.cache_data
    def calculate_model_metrics(data):
        numeric = ["Quantity", "Discount"]
        categorical = [
            "Ship Mode", "Segment", "City", "State",
            "Region", "Category", "Sub-Category"
        ]
        feature_columns = numeric + categorical
        X = data[feature_columns]
        y = data["Sales"]
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.20, random_state=42
        )
        predicted = model.predict(X_test)
        baseline = DummyRegressor(strategy="mean")
        baseline.fit(X_train, y_train)
        baseline_predicted = baseline.predict(X_test)
        return (
            y_test.reset_index(drop=True),
            pd.Series(predicted),
            {
                "MAE": mean_absolute_error(y_test, predicted),
                "RMSE": np.sqrt(mean_squared_error(y_test, predicted)),
                "R2": r2_score(y_test, predicted),
                "Baseline MAE": mean_absolute_error(y_test, baseline_predicted),
            },
        )

    actual, predicted, scores = calculate_model_metrics(df)
    errors = actual - predicted
    improvement = (1 - scores["MAE"] / scores["Baseline MAE"]) * 100

    score_cols = st.columns(4)
    score_cols[0].metric("Mean absolute error", f"${scores['MAE']:,.2f}")
    score_cols[1].metric("Root mean squared error", f"${scores['RMSE']:,.2f}")
    score_cols[2].metric("R² score", f"{scores['R2']:.4f}")
    score_cols[3].metric("MAE improvement vs baseline", f"{improvement:.1f}%")

    st.info(
        f"The tuned model's MAE is {improvement:.1f}% lower than the "
        f"mean-prediction baseline on this test split. R² of "
        f"{scores['R2']:.4f} indicates that substantial variation remains unexplained."
    )

    performance_left, performance_right = st.columns(2, gap="large")
    with performance_left:
        st.markdown("#### Actual vs. predicted sales")
        scatter_data = pd.DataFrame(
            {"Actual sales": actual, "Predicted sales": predicted}
        )
        st.scatter_chart(
            scatter_data,
            x="Actual sales",
            y="Predicted sales",
            use_container_width=True,
        )
        st.caption(
            "Points closer to the ideal diagonal relationship represent more accurate estimates."
        )

    with performance_right:
        st.markdown("#### Prediction error distribution")
        error_counts, error_edges = np.histogram(errors, bins=30)
        error_labels = [
            f"{error_edges[i]:,.0f} to {error_edges[i + 1]:,.0f}"
            for i in range(len(error_edges) - 1)
        ]
        error_histogram = pd.DataFrame(
            {"Number of predictions": error_counts},
            index=error_labels,
        )
        st.bar_chart(error_histogram, use_container_width=True)
        st.caption("Error is actual sales minus predicted sales; positive values indicate underprediction.")

    st.markdown("#### Metric comparison")
    comparison = pd.DataFrame(
        {
            "Metric": ["MAE", "RMSE"],
            "Tuned Random Forest": [scores["MAE"], scores["RMSE"]],
            "Mean baseline": [
                scores["Baseline MAE"],
                np.sqrt(mean_squared_error(actual, [df["Sales"].mean()] * len(actual))),
            ],
        }
    )
    st.dataframe(
        comparison.style.format(
            {"Tuned Random Forest": "${:,.2f}", "Mean baseline": "${:,.2f}"}
        ),
        use_container_width=True,
        hide_index=True,
    )

    st.warning(
        "These results describe one fixed hold-out split, not guaranteed future accuracy. "
        "Feature importance and prediction patterns are not causal explanations."
    )


with about_tab:
    st.subheader("About this project")
    st.markdown(
        "An end-to-end learning project combining retail data analysis, "
        "regression modelling, and an interactive application."
    )

    info_col, metrics_col = st.columns(2, gap="large")
    with info_col:
        st.markdown("#### Technology")
        st.markdown(
            "- Python 3.12\n"
            "- Pandas and NumPy\n"
            "- Matplotlib and Seaborn\n"
            "- Scikit-learn\n"
            "- Streamlit\n"
            "- Pytest and GitHub Actions"
        )
        st.markdown("#### Dataset")
        st.write("Sample Superstore · United States")
        st.write("9,994 original rows → 9,977 cleaned rows")
    with metrics_col:
        st.markdown("#### Model evaluation")
        st.metric("Algorithm", "Tuned Random Forest")
        st.metric("Test R²", "0.3816")
        st.metric("Test MAE", "$175.61")
        st.metric("Test RMSE", "$471.21")

    st.info(
        "**How to interpret these estimates**\n\n"
        "This model identifies patterns in the historical Sample Superstore data, "
        "but its current test R² of 0.3816 shows that it explains only part of the "
        "variation in sales. Treat each result as an indicative estimate for "
        "exploration and learning—not a quote, commitment, or guaranteed business "
        "forecast. Real-world sales can differ because of factors not represented "
        "in the dataset."
    )
    st.markdown(
        "[View source code on GitHub](https://github.com/UB-VEYRO/sales-prediction-ml)"
    )


st.divider()
footer_left, footer_right = st.columns(2)
with footer_left:
    st.caption("VEYRO · Retail Sales Intelligence")
with footer_right:
    st.caption("Built with Python, Scikit-learn and Streamlit")
