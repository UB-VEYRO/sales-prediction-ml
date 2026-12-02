from pathlib import Path

import joblib
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_FILE = BASE_DIR / "data/processed/superstore_cleaned.csv"
MODEL_FILE = BASE_DIR / "models/sales_prediction_model.joblib"
OUTPUT_DIR = BASE_DIR / "outputs"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(DATA_FILE)
model = joblib.load(MODEL_FILE)

numeric_features = ["Quantity", "Discount"]

categorical_features = [
    "Ship Mode", "Segment", "City", "State",
    "Region", "Category", "Sub-Category"
]

features = numeric_features + categorical_features

X = df[features]
y = df["Sales"]

_, X_test, _, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42
)

predictions = model.predict(X_test)

# Actual vs predicted
results = pd.DataFrame({
    "Actual_Sales": y_test.values,
    "Predicted_Sales": predictions
})

results["Absolute_Error"] = (
    results["Actual_Sales"] - results["Predicted_Sales"]
).abs()

results.to_csv(OUTPUT_DIR / "prediction_results.csv", index=False)

print("\n========== PREDICTION RESULTS ==========")
print(results.head(10).round(2).to_string(index=False))

print("\nMAE:", round(mean_absolute_error(y_test, predictions), 2))
print("R2:", round(r2_score(y_test, predictions), 4))

# Feature importance
preprocessor = model.named_steps["preprocessor"]
regressor = model.named_steps["regressor"]

importance = pd.DataFrame({
    "Feature": preprocessor.get_feature_names_out(),
    "Importance": regressor.feature_importances_
})

importance = importance.sort_values(
    "Importance", ascending=False
)

importance.to_csv(
    OUTPUT_DIR / "feature_importance.csv", index=False
)

print("\n========== TOP 15 FEATURES ==========")
print(importance.head(15).to_string(index=False))

plt.figure(figsize=(10, 7))
top_features = importance.head(15).sort_values("Importance")

plt.barh(top_features["Feature"], top_features["Importance"])
plt.title("Top 15 Feature Importances")
plt.xlabel("Importance")
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "feature_importance.png",
    dpi=300
)
plt.close()

print("\nEvaluation files saved successfully!")
