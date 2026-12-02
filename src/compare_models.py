from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor, ExtraTreesRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_FILE = BASE_DIR / "data/processed/superstore_cleaned.csv"
OUTPUT_DIR = BASE_DIR / "outputs"

df = pd.read_csv(DATA_FILE)

numeric_features = ["Quantity", "Discount"]
categorical_features = [
    "Ship Mode", "Segment", "City", "State",
    "Region", "Category", "Sub-Category"
]

features = numeric_features + categorical_features
X = df[features]
y = df["Sales"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42
)

preprocessor = ColumnTransformer([
    ("num", SimpleImputer(strategy="median"), numeric_features),
    ("cat", Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ]), categorical_features)
])

models = {
    "Mean Baseline": DummyRegressor(strategy="mean"),

    "Random Forest": RandomForestRegressor(
        n_estimators=300,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1
    ),

    "Extra Trees": ExtraTreesRegressor(
        n_estimators=300,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1
    ),

    "Random Forest Tuned": RandomForestRegressor(
        n_estimators=300,
        min_samples_leaf=4,
        max_features=0.8,
        random_state=42,
        n_jobs=-1
    )
}

results = []

for name, estimator in models.items():
    print(f"\nTraining: {name}")

    if name == "Mean Baseline":
        model = estimator
    else:
        model = Pipeline([
            ("preprocessor", preprocessor),
            ("regressor", estimator)
        ])

    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    results.append({
        "Model": name,
        "MAE": mean_absolute_error(y_test, predictions),
        "RMSE": np.sqrt(mean_squared_error(y_test, predictions)),
        "R2": r2_score(y_test, predictions)
    })

results_df = pd.DataFrame(results).sort_values("MAE")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
results_df.to_csv(OUTPUT_DIR / "model_comparison.csv", index=False)

print("\n========== MODEL COMPARISON ==========")
print(results_df.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

print("\nBest model by MAE:", results_df.iloc[0]["Model"])
print("\nResults saved to outputs/model_comparison.csv")
