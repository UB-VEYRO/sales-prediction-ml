from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_FILE = BASE_DIR / "models/sales_prediction_model.joblib"
DATA_FILE = BASE_DIR / "data/processed/superstore_cleaned.csv"


@pytest.fixture(scope="module")
def model():
    return joblib.load(MODEL_FILE)


@pytest.fixture(scope="module")
def sample_input():
    df = pd.read_csv(DATA_FILE)
    features = [
        "Quantity", "Discount", "Ship Mode", "Segment",
        "City", "State", "Region", "Category", "Sub-Category"
    ]
    return df[features].head(5)


def test_model_file_exists():
    assert MODEL_FILE.exists()


def test_dataset_file_exists():
    assert DATA_FILE.exists()


def test_model_loads_successfully(model):
    assert hasattr(model, "predict")
    assert hasattr(model, "named_steps")


def test_model_has_expected_pipeline_steps(model):
    assert "preprocessor" in model.named_steps
    assert "regressor" in model.named_steps


def test_model_generates_predictions(model, sample_input):
    predictions = model.predict(sample_input)

    assert len(predictions) == 5
    assert np.isfinite(predictions).all()


def test_predictions_are_positive(model, sample_input):
    predictions = model.predict(sample_input)

    assert (predictions > 0).all()
