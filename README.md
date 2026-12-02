# Sales Prediction Using Machine Learning

[![Python](https://img.shields.io/badge/Python-3.12-blue?logo=python&logoColor=white)](https://www.python.org/)
[![Scikit-learn](https://img.shields.io/badge/Scikit--learn-Random%20Forest-orange?logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![Tests](https://github.com/UB-VEYRO/sales-prediction-ml/actions/workflows/tests.yml/badge.svg)](https://github.com/UB-VEYRO/sales-prediction-ml/actions/workflows/tests.yml)
[![License](https://img.shields.io/badge/License-MIT-lightgrey.svg)](LICENSE)

An end-to-end machine learning project that explores US retail transactions and predicts sales using a tuned Random Forest Regressor. The project includes data cleaning, exploratory analysis, model evaluation, a Streamlit dashboard, automated tests, and a GitHub Actions workflow.

## Project at a glance

| Item | Details |
|---|---|
| Dataset | Sample Superstore (United States) |
| Original records | 9,994 |
| Cleaned records | 9,977 |
| Input columns in source data | 13 |
| Prediction target | Sales |
| Model | Tuned Random Forest Regressor |
| Dashboard | Streamlit |
| Automated tests | 13 |

## Dashboard

The Streamlit application has three sections:

- **Sales Prediction** — enter product, order, customer, and location details to estimate sales.
- **Business Analysis** — explore total sales, profit, quantity sold, and category/region visualizations.
- **About** — review the project scope, technology stack, and model information.

To view the dashboard locally, follow the setup instructions below and run `streamlit run app.py`.

## Model performance

The model uses an 80/20 train-test split with `random_state=42`.

| Metric | Tuned Random Forest |
|---|---:|
| Mean Absolute Error (MAE) | $175.61 |
| Root Mean Squared Error (RMSE) | $471.21 |
| R² score | 0.3816 |
| Mean-baseline MAE | $268.36 |

The tuned model reduces MAE compared with the mean-prediction baseline. The R² score is modest, so the model is best understood as an educational portfolio model rather than a production-ready forecasting system. Metrics are based on the available test split and should not be interpreted as a guarantee of future performance.

### Features used

**Numeric:** Quantity, Discount

**Categorical:** Ship Mode, Segment, City, State, Region, Category, Sub-Category

Profit is intentionally excluded from the input features because it is not available at the time a sales estimate is requested and could cause target leakage.

## Dataset and data preparation

The project uses the Sample Superstore CSV dataset, which contains US retail transaction information such as product categories, customer segments, geography, quantity, discount, sales, and profit.

The cleaning pipeline:
1. Loads the original CSV from `data/raw/`.
2. Standardizes column names and trims text whitespace.
3. Removes exact duplicate records (17 in the supplied dataset).
4. Rejects non-positive sales values.
5. Saves the cleaned data to `data/processed/superstore_cleaned.csv`.

The original dataset is kept unchanged. Negative profit values are retained because loss-making transactions are meaningful business observations.

> **Dataset scope:** This is United States retail data, not Indian retail data. Model results may not generalize to other markets.

## Technology stack

- Python 3.12
- Pandas and NumPy
- Matplotlib and Seaborn
- Scikit-learn
- Joblib
- Streamlit
- Pytest
- GitHub Actions

## Repository structure

```text
sales-prediction-ml/
├── data/
│   ├── raw/
│   └── processed/
├── models/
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
├── .github/
│   └── workflows/
│       └── tests.yml
├── app.py
├── requirements.txt
└── README.md
```

## Run locally

### 1. Clone the repository

```bash
git clone https://github.com/UB-VEYRO/sales-prediction-ml.git
cd sales-prediction-ml
```

### 2. Create and activate a virtual environment

Linux / WSL:

```bash
python3 -m venv ai-env
source ai-env/bin/activate
```

Windows PowerShell:

```powershell
py -3.12 -m venv ai-env
.\ai-env\Scripts\Activate.ps1
```

### 3. Install dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Obtain the dataset

The raw dataset and generated artifacts are excluded from Git to keep the repository lightweight. Download the original `SampleSuperstore.csv` from the source used by the CI workflow and place it at:

```text
data/raw/SampleSuperstore.csv
```

### 5. Prepare data and train the model

```bash
python src/data_cleaning.py
python src/eda.py
python src/train_model.py
python src/evaluate_model.py
```

These commands create the cleaned CSV, trained model, and analysis outputs locally.

### 6. Launch the dashboard

```bash
streamlit run app.py
```

Open [http://localhost:8501](http://localhost:8501).

### 7. Run the command-line predictor

```bash
python src/predict.py
```

## Automated tests

Run the test suite:

```bash
python -m pytest tests/ -v
```

The current suite contains 13 tests:

| Test area | Tests |
|---|---:|
| Data cleaning | 4 |
| Model loading and predictions | 6 |
| Prediction input handling | 3 |
| **Total** | **13** |

GitHub Actions runs the workflow on pushes and pull requests targeting `main`. It installs dependencies, downloads the source dataset, rebuilds the cleaned data and model, and runs the tests.

## Generated outputs

The analysis pipeline creates charts and CSV reports, including:

- Sales by category and region
- Profit by category
- Sales distribution and sales-versus-profit analysis
- Feature importance
- Prediction results
- Model comparison

## Limitations and responsible interpretation

- The source data represents US retail transactions and may not reflect other markets.
- The model's R² score (0.3816) indicates that much of the variation in sales remains unexplained.
- A feature-importance score describes the model's predictive reliance on a feature; it does not establish causation.
- Predictions should be treated as estimates for learning and demonstration, not as guaranteed business outcomes.

## Future improvements

- Add richer transaction-level and time-based features if suitable data becomes available.
- Compare additional regression algorithms and validate with cross-validation.
- Improve prediction uncertainty and error analysis.
- Add dashboard filters and clearer model diagnostics.
- Deploy the Streamlit application.

## Author

**Uday Behra**  
BCA Student | Data Science & AI/ML Enthusiast

- GitHub: [@UB-VEYRO](https://github.com/UB-VEYRO)
- Project: [sales-prediction-ml](https://github.com/UB-VEYRO/sales-prediction-ml)

---

Built as a practical machine learning portfolio project.
