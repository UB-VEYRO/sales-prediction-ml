from pathlib import Path
import pandas as pd

# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent
RAW_FILE = BASE_DIR / "data" / "raw" / "SampleSuperstore.csv"
PROCESSED_DIR = BASE_DIR / "data" / "processed"
OUTPUT_FILE = PROCESSED_DIR / "superstore_cleaned.csv"

def clean_data():
    print("Loading raw dataset...")

    df = pd.read_csv(RAW_FILE, encoding="latin1")

    original_rows = len(df)

    # Standardize column names
    df.columns = df.columns.str.strip()

    # Remove unnecessary whitespace from text columns
    text_columns = df.select_dtypes(include=["str", "object"]).columns

    for column in text_columns:
        df[column] = df[column].str.strip()

    # Remove exact duplicate records
    duplicate_count = df.duplicated().sum()
    df = df.drop_duplicates().copy()

    # Validate missing values
    missing_values = df.isnull().sum().sum()

    # Validate sales values
    if (df["Sales"] <= 0).any():
        raise ValueError("Invalid non-positive sales values detected.")

    # Save cleaned dataset
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUTPUT_FILE, index=False)

    print("\n========== CLEANING REPORT ==========")
    print(f"Original rows: {original_rows}")
    print(f"Duplicates removed: {duplicate_count}")
    print(f"Final rows: {len(df)}")
    print(f"Columns: {len(df.columns)}")
    print(f"Missing values: {missing_values}")
    print(f"Negative profit records retained: {(df['Profit'] < 0).sum()}")
    print(f"Saved to: {OUTPUT_FILE}")
    print("\nDATA CLEANING COMPLETED SUCCESSFULLY!")

    return df


if __name__ == "__main__":
    clean_data()
