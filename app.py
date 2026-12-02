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
prediction_tab, analysis_tab, about_tab = st.tabs(
    ["🧮  Sales prediction", "📊  Business analysis", "ℹ️  Project details"]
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
            st.session_state["sales_prediction_result"] = {
                "value": prediction,
                "category": category,
                "subcategory": subcategory,
                "quantity": quantity,
                "city": city,
                "state": state,
            }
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


with analysis_tab:
    st.subheader("Business performance overview")
    st.markdown(
        '<p class="section-note">Summary of the cleaned Sample Superstore '
        'transactions used in this project.</p>',
        unsafe_allow_html=True,
    )

    sales_total = float(df["Sales"].sum())
    profit_total = float(df["Profit"].sum())
    quantity_total = int(df["Quantity"].sum())
    average_order_sales = float(df["Sales"].mean())

    metric_cols = st.columns(4)
    metric_cols[0].metric("Total sales", f"${sales_total:,.2f}")
    metric_cols[1].metric("Total profit", f"${profit_total:,.2f}")
    metric_cols[2].metric("Units sold", f"{quantity_total:,}")
    metric_cols[3].metric("Average record sales", f"${average_order_sales:,.2f}")

    st.divider()
    chart_files = [
        ("Sales by category", "sales_by_category.png"),
        ("Profit by category", "profit_by_category.png"),
        ("Sales by region", "sales_by_region.png"),
        ("Sales distribution", "sales_distribution.png"),
        ("Sales vs. profit", "sales_vs_profit.png"),
        ("Feature importance", "feature_importance.png"),
    ]

    for start in range(0, len(chart_files), 2):
        chart_col1, chart_col2 = st.columns(2, gap="large")
        for column, (chart_title, filename) in zip(
            (chart_col1, chart_col2), chart_files[start : start + 2]
        ):
            image_path = OUTPUT_DIR / filename
            with column:
                st.markdown(f"#### {chart_title}")
                if image_path.exists():
                    st.image(str(image_path), use_container_width=True)
                else:
                    st.info(
                        f"{filename} is not available. "
                        "Run `python src/eda.py` or "
                        "`python src/evaluate_model.py` to generate it."
                    )

    st.caption(
        "Feature importance indicates predictive contribution within this "
        "trained model; it does not prove that a feature causes sales changes."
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

    st.warning(
        "The model has a modest R² score, so a substantial portion of sales "
        "variation remains unexplained. Use predictions for demonstration "
        "and learning, not as guaranteed business forecasts."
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
