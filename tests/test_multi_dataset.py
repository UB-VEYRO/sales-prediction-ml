import numpy as np
import pandas as pd
import pytest

from src.multi_dataset import infer_task, inspect_and_clean, make_prediction, train_dataset_model


def test_inspect_and_clean_removes_blank_and_duplicate_rows():
    source = pd.DataFrame({
        " Product ": ["A", "A", "B", None],
        "Sales": [10, 10, 20, None],
    })
    cleaned, report = inspect_and_clean(source)
    assert list(cleaned.columns) == ["Product", "Sales"]
    assert len(cleaned) == 2
    assert report["duplicates_removed"] == 1
    assert report["empty_rows_removed"] == 1


def test_inspect_and_clean_rejects_duplicate_column_names_after_trim():
    source = pd.DataFrame([[1, 2]], columns=["Sales", " Sales "])
    with pytest.raises(ValueError, match="unique"):
        inspect_and_clean(source)


def test_infer_task_for_numeric_and_categorical_targets():
    assert infer_task(pd.Series([10, 20, 30, 40])) == "regression"
    assert infer_task(pd.Series(["yes", "no", "yes", "no"])) == "classification"


def test_regression_training_and_prediction():
    source = pd.DataFrame({
        "units": np.arange(60),
        "region": ["North", "South"] * 30,
    })
    source["sales"] = source["units"] * 12.5 + 40
    result = train_dataset_model(source, "sales", "regression", ["units", "region"])
    assert set(result["metrics"]) == {"MAE", "RMSE", "R²"}
    assert result["test_rows"] > 0
    prediction = make_prediction(result["model"], {"units": 8, "region": "North"})
    assert np.isfinite(float(prediction))


def test_classification_training_and_prediction():
    source = pd.DataFrame({
        "visits": np.arange(80),
        "plan": ["basic", "plus"] * 40,
        "churn": ["yes" if value % 3 == 0 else "no" for value in range(80)],
    })
    result = train_dataset_model(source, "churn", "classification", ["visits", "plan"])
    assert set(result["metrics"]) == {
        "Accuracy", "Precision (weighted)", "Recall (weighted)", "F1 (weighted)"
    }
    prediction = make_prediction(result["model"], {"visits": 12, "plan": "basic"})
    assert prediction in {"yes", "no"}


def test_regression_rejects_non_numeric_target():
    source = pd.DataFrame({"feature": range(12), "label": ["A"] * 12})
    with pytest.raises(ValueError, match="numeric"):
        train_dataset_model(source, "label", "regression", ["feature"])
