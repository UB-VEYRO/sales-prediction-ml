# Sales Prediction Using Machine Learning

A machine learning project that predicts retail sales using historical Superstore data. It uses a tuned Random Forest Regressor and provides an interactive dashboard built with Streamlit.

## Project Overview

This project analyzes retail sales data from the United States and builds a machine learning model to estimate sales based on product, customer, shipping and transaction-related information.

**Objectives**
- Clean and prepare retail sales data.
- Perform Exploratory Data Analysis (EDA).
- Identify sales and profit patterns.
- Train and evaluate regression models.
- Predict sales using new input data.
- Present insights through an interactive dashboard.

## Dataset

- Dataset: Sample Superstore
- Country: United States
- Original records: 9,994
- Cleaned records: 9,977
- Features: 13 columns
- File format: CSV

The dataset contains information about sales, profit, quantity, discounts, product categories, customer segments, cities, states and regions.

## Technology Stack

- Python 3.12
- Pandas and NumPy
- Matplotlib and Seaborn
- Scikit-learn
- Joblib
- Streamlit
- Pytest

## Machine Learning Model

**Algorithm:** Tuned Random Forest Regressor

**Target variable:** Sales

**Input features:**
- Quantity
- Discount
- Ship Mode
- Segment
- City
- State
- Region
- Category
- Sub-Category

Profit is excluded from the input features to avoid target leakage.

### Model Performance

| Metric | Result |
|---|---:|
| MAE | $175.61 |
| RMSE | $471.21 |
| R² Score | 0.3816 |
| Baseline MAE | $268.36 |

The tuned Random Forest model improves MAE over the mean-prediction baseline. Its R² score indicates that substantial sales variation remains unexplained, so it should be treated as an educational predictive model rather than a production-ready forecasting system.

## Project Structure

```text
sales-prediction/
├── data/
│   ├── raw/
│   └── processed/
├── models/
├── notebooks/
├── outputs/
├── src/
│   ├── data_cleaning.py
│   ├── eda.py
│   ├── train_model.py
│   ├── evaluate_model.py
│   ├── compare_models.py
│   └── predict.py
├── tests/
│   ├── test_data_cleaning.py
│   ├── test_model.py
│   └── test_prediction.py
├── app.py
├── requirements.txt
└── README.md
```

## Installation

Clone the repository and enter the project directory:

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd sales-prediction
```

Create and activate a virtual environment:

```bash
python -m venv ai-env
source ai-env/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Running the Project

### 1. Clean the dataset

```bash
python src/data_cleaning.py
```

### 2. Perform exploratory data analysis

```bash
python src/eda.py
```

### 3. Train the machine learning model

```bash
python src/train_model.py
```

### 4. Evaluate the model

```bash
python src/evaluate_model.py
```

### 5. Run sales prediction

```bash
python src/predict.py
```

### 6. Launch the Streamlit dashboard

```bash
streamlit run app.py
```

Open `http://localhost:8501` in your browser.

**Note:** The raw dataset and trained model are excluded from Git by the project's `.gitignore`. Obtain the dataset and generate the cleaned CSV and model before running the dashboard.

## Automated Testing

This project uses Pytest.

Run all tests:

```bash
python -m pytest tests/ -v
```

Current test results:

- Data cleaning: 4 passed
- Model validation: 6 passed
- Prediction validation: 3 passed
- **Total: 13 passed**

## Outputs

The project generates visualizations and reports, including:

- Sales by category
- Sales by region
- Profit by category
- Sales distribution
- Sales versus profit
- Feature importance
- Prediction results
- Model comparison

## Limitations

- The dataset represents US retail transactions, not Indian retail sales.
- The model has a moderate R² score.
- Predictions may not generalize to different markets or future business conditions.
- Further feature engineering and model improvements may improve performance.

## Future Improvements

- Improve model accuracy through feature engineering and hyperparameter optimization.
- Add more advanced regression algorithms.
- Improve dashboard design and usability.
- Deploy the application online.
- Explore additional retail datasets.

## Author

**Uday Behra**

BCA Student | Data Science & AI/ML Enthusiast

GitHub: https://github.com/UB-VEYRO

---

*Developed as a practical machine learning portfolio project.*
