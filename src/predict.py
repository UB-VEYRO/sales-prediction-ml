from pathlib import Path
import joblib
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_FILE = BASE_DIR / "models/sales_prediction_model.joblib"
DATA_FILE = BASE_DIR / "data/processed/superstore_cleaned.csv"

model = joblib.load(MODEL_FILE)
df = pd.read_csv(DATA_FILE)

CATEGORICAL_FIELDS = [
    "Ship Mode", "Segment", "City", "State",
    "Region", "Category", "Sub-Category"
]


def get_category(field):
    valid_values = sorted(df[field].dropna().unique())

    value = input(
        f"{field} {valid_values}: "
    ).strip()

    for valid in valid_values:
        if value.lower() == valid.lower():
            return valid

    raise ValueError(
        f"Invalid {field}: {value}. "
        f"Choose from: {valid_values}"
    )


def predict_sales():
    print("\n===== SALES PREDICTION SYSTEM =====")

    try:
        quantity = int(input("Quantity (1-14): "))
        discount = float(input("Discount (0-0.8): "))

        if not df["Quantity"].min() <= quantity <= df["Quantity"].max():
            raise ValueError("Quantity is outside the training data range.")

        if not df["Discount"].min() <= discount <= df["Discount"].max():
            raise ValueError("Discount is outside the training data range.")

        data = {
            "Quantity": [quantity],
            "Discount": [discount]
        }

        for field in CATEGORICAL_FIELDS:
            data[field] = [get_category(field)]

        input_df = pd.DataFrame(data)

        prediction = model.predict(input_df)[0]

        print("\n===== PREDICTION RESULT =====")
        print(f"Predicted Sales: ${prediction:,.2f}")

    except ValueError as error:
        print(f"\nInput error: {error}")

    except Exception as error:
        print(f"\nPrediction error: {error}")


if __name__ == "__main__":
    predict_sales()
