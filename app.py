from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

BASE_DIR = Path(__file__).resolve().parent

MODEL_FILE = BASE_DIR / "models/sales_prediction_model.joblib"
DATA_FILE = BASE_DIR / "data/processed/superstore_cleaned.csv"
OUTPUT_DIR = BASE_DIR / "outputs"

st.set_page_config(
    page_title="Sales Prediction | VEYRO",
    page_icon="📊",
    layout="wide"
)


@st.cache_resource
def load_model():
    return joblib.load(MODEL_FILE)


@st.cache_data
def load_data():
    return pd.read_csv(DATA_FILE)


model = load_model()
df = load_data()

st.title("📊 Sales Prediction Dashboard")
st.caption("Data Analysis and Machine Learning | Random Forest Regression")

# Sidebar
st.sidebar.title("About the Project")
st.sidebar.write(
    "An interactive application for analysing retail "
    "sales and predicting sales using Machine Learning."
)

st.sidebar.metric("Dataset Records", f"{len(df):,}")
st.sidebar.metric("Model", "Tuned Random Forest")
st.sidebar.metric("Model R²", "0.3816")
st.sidebar.metric("Model MAE", "$175.61")

prediction_tab, analysis_tab, about_tab = st.tabs([
    "Sales Prediction",
    "Business Analysis",
    "About"
])

# Prediction interface
with prediction_tab:
    st.subheader("Enter Order Information")

    left, right = st.columns(2)

    with left:
        st.markdown("### Product Information")

        category = st.selectbox(
            "Product Category",
            sorted(df["Category"].unique())
        )

        subcategories = sorted(
            df.loc[df["Category"] == category, "Sub-Category"].unique()
        )

        subcategory = st.selectbox(
            "Product Sub-Category",
            subcategories
        )

        quantity = st.number_input(
            "Quantity",
            min_value=int(df["Quantity"].min()),
            max_value=int(df["Quantity"].max()),
            value=3,
            step=1
        )

        discount = st.slider(
            "Discount",
            min_value=float(df["Discount"].min()),
            max_value=float(df["Discount"].max()),
            value=0.10,
            step=0.05,
            format="%.2f"
        )

    with right:
        st.markdown("### Customer and Location")

        segment = st.selectbox(
            "Customer Segment",
            sorted(df["Segment"].unique())
        )

        ship_mode = st.selectbox(
            "Ship Mode",
            sorted(df["Ship Mode"].unique())
        )

        state = st.selectbox(
            "State",
            sorted(df["State"].unique())
        )

        state_data = df[df["State"] == state]

        city = st.selectbox(
            "City",
            sorted(state_data["City"].unique())
        )

        region_values = state_data.loc[
            state_data["City"] == city, "Region"
        ].unique()

        region = st.selectbox(
            "Region",
            sorted(region_values),
            disabled=True
        )

    st.divider()

    if st.button("Predict Sales", type="primary", use_container_width=True):

        input_data = pd.DataFrame([{
            "Quantity": quantity,
            "Discount": discount,
            "Ship Mode": ship_mode,
            "Segment": segment,
            "City": city,
            "State": state,
            "Region": region,
            "Category": category,
            "Sub-Category": subcategory
        }])

        prediction = model.predict(input_data)[0]

        st.success("Prediction completed successfully!")

        st.metric(
            "Estimated Sales",
            f"${prediction:,.2f}"
        )

        st.caption(
            "This is a model estimate, not a guaranteed transaction value. "
            "Prediction quality depends on the training data."
        )

# Business analysis
with analysis_tab:
    st.subheader("Business Analysis")

    metric1, metric2, metric3 = st.columns(3)

    metric1.metric("Total Sales", f"${df['Sales'].sum():,.2f}")
    metric2.metric("Total Profit", f"${df['Profit'].sum():,.2f}")
    metric3.metric("Quantity Sold", f"{df['Quantity'].sum():,}")

    chart_files = [
        ("Sales by Category", "sales_by_category.png"),
        ("Profit by Category", "profit_by_category.png"),
        ("Sales by Region", "sales_by_region.png"),
        ("Sales Distribution", "sales_distribution.png"),
        ("Sales vs Profit", "sales_vs_profit.png"),
        ("Feature Importance", "feature_importance.png")
    ]

    for title, filename in chart_files:
        image_path = OUTPUT_DIR / filename

        if image_path.exists():
            st.markdown(f"#### {title}")
            st.image(str(image_path), use_container_width=True)

# About page
with about_tab:
    st.subheader("Project Information")

    st.write("""
    **Project:** Retail Sales Analysis and Prediction

    **Technology Stack:**
    - Python 3.12
    - Pandas and NumPy
    - Matplotlib and Seaborn
    - Scikit-learn
    - Streamlit

    **Machine Learning Algorithm:** Tuned Random Forest Regressor

    **Dataset:** Sample Superstore

    **Target Variable:** Sales
    """)

    st.info(
        "This is an educational Data Science project. "
        "The model has a test R² score of 0.3816."
    )

st.divider()
st.caption("Sales Prediction Project | Built with Python and Streamlit")
