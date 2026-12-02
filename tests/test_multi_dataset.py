import numpy as np
import pandas as pd
import pytest

from src.multi_dataset import infer_task, inspect_and_clean, make_prediction, remove_selected_columns, train_dataset_model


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


def test_remove_selected_columns_preserves_original_and_target():
    source = pd.DataFrame({
        "Row ID": [1, 2], "Customer Name": ["A", "B"],
        "Quantity": [3, 4], "Sales": [30, 40],
    })
    active = remove_selected_columns(source, ["Row ID", "Customer Name"], "Sales")
    assert list(active.columns) == ["Quantity", "Sales"]
    assert list(source.columns) == ["Row ID", "Customer Name", "Quantity", "Sales"]
    assert active["Sales"].equals(source["Sales"])


def test_remove_selected_columns_rejects_target_removal():
    source = pd.DataFrame({"feature": [1, 2], "Sales": [10, 20]})
    with pytest.raises(ValueError, match="target column cannot be removed"):
        remove_selected_columns(source, ["Sales"], "Sales")


def test_remove_selected_columns_rejects_unknown_columns():
    source = pd.DataFrame({"feature": [1, 2], "Sales": [10, 20]})
    with pytest.raises(ValueError, match="Unknown columns"):
        remove_selected_columns(source, ["missing"], "Sales")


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


from src.multi_dataset import compare_dataset_models, get_feature_importance


def test_compare_regression_algorithms_returns_ranked_leaderboard():
    source = pd.DataFrame({"units": np.arange(80), "region": ["N", "S"] * 40})
    source["sales"] = source["units"] * 3.2 + 15
    leaderboard, result = compare_dataset_models(source, "sales", "regression", ["units", "region"])
    assert len(leaderboard) >= 4
    assert leaderboard.iloc[0]["CV Mean MAE"] <= leaderboard.iloc[-1]["CV Mean MAE"]
    assert result["algorithm"] == leaderboard.iloc[0]["Algorithm"]
    assert result["cv_folds"] == 5
    assert result["cv_metric"] == "CV Mean MAE"
    assert result["model"] is not None


def test_compare_classification_algorithms_returns_f1_ranked_leaderboard():
    source = pd.DataFrame({
        "visits": np.arange(100),
        "channel": ["web", "store"] * 50,
        "churn": ["yes" if i % 4 == 0 else "no" for i in range(100)],
    })
    leaderboard, result = compare_dataset_models(source, "churn", "classification", ["visits", "channel"])
    assert len(leaderboard) >= 4
    assert leaderboard.iloc[0]["CV Mean weighted F1"] >= leaderboard.iloc[-1]["CV Mean weighted F1"]
    assert result["cv_folds"] == 5
    assert result["cv_metric"] == "CV Mean weighted F1"
    assert result["confusion_matrix"].shape[0] == len(result["class_labels"])


def test_feature_importance_returns_ranked_features():
    source = pd.DataFrame({"units": np.arange(60), "region": ["N", "S"] * 30})
    source["sales"] = source["units"] * 2 + 5
    result = train_dataset_model(source, "sales", "regression", ["units", "region"])
    importance = get_feature_importance(result)
    assert not importance.empty
    assert list(importance.columns) == ["Feature", "Importance"]
    assert importance["Importance"].is_monotonic_decreasing


def test_classification_confusion_matrix_and_report_are_available():
    source = pd.DataFrame({
        "feature": np.arange(80),
        "label": ["low" if i < 40 else "high" for i in range(80)],
    })
    result = train_dataset_model(source, "label", "classification", ["feature"])
    assert result["confusion_matrix"].shape == (2, 2)
    assert result["classification_report"] is not None


def test_classification_cross_validation_reduces_folds_for_rare_classes():
    source = pd.DataFrame({
        "feature": np.arange(40),
        "label": ["common"] * 36 + ["rare"] * 4,
    })
    _, result = compare_dataset_models(
        source, "label", "classification", ["feature"], test_size=0.2, cv_folds=5
    )
    assert result["cv_folds"] == 3


from src.multi_dataset import make_display_safe, outlier_summary


def test_make_display_safe_normalizes_mixed_object_columns_without_mutating_source():
    source = pd.DataFrame({"StockCode": ["A1", 123, None], "Sales": [10, 20, 30]})
    display = make_display_safe(source)
    assert str(display["StockCode"].dtype) == "string"
    assert display["StockCode"].iloc[1] == "123"
    assert source["StockCode"].iloc[1] == 123
    assert pd.api.types.is_numeric_dtype(display["Sales"])


def test_outlier_summary_detects_iqr_outliers_without_mutating_data():
    source = pd.DataFrame({"amount": [1, 2, 2, 3, 4, 1000], "group": ["a"] * 6})
    summary = outlier_summary(source)
    assert summary.loc[0, "Column"] == "amount"
    assert summary.loc[0, "Outliers"] == 1
    assert source["amount"].iloc[-1] == 1000



from src.multi_dataset import tune_dataset_model


def test_random_forest_tuning_uses_training_cross_validation():
    source = pd.DataFrame({"units": np.arange(70), "region": ["N", "S"] * 35})
    source["sales"] = source["units"] * 4.5 + 10
    result = tune_dataset_model(
        source, "sales", "regression", ["units", "region"],
        cv_folds=3, n_iter=2
    )
    assert result["algorithm"] == "Tuned Random Forest"
    assert result["cv_folds"] == 3
    assert result["cv_metric"] == "CV MAE"
    assert result["tuning_iterations"] == 2
    assert result["metrics"]["MAE"] >= 0
