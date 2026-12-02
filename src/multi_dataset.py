"""Reusable data preparation and ML utilities for user-uploaded datasets."""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


def inspect_and_clean(data: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Normalize column labels, remove empty/duplicate rows and report data quality."""
    if data is None or data.empty:
        raise ValueError("The uploaded dataset is empty.")
    df = data.copy()
    df.columns = [str(column).strip() for column in df.columns]
    if any(not column for column in df.columns):
        raise ValueError("Column names cannot be blank.")
    if df.columns.duplicated().any():
        raise ValueError("Column names must be unique after trimming whitespace.")
    df = df.replace(r"^\\s*$", np.nan, regex=True)
    blank_rows = int(df.isna().all(axis=1).sum())
    df = df.dropna(how="all")
    duplicate_rows = int(df.duplicated().sum())
    df = df.drop_duplicates().reset_index(drop=True)
    if df.empty:
        raise ValueError("No usable rows remain after removing empty rows.")
    report = {
        "original_rows": int(len(data)),
        "clean_rows": int(len(df)),
        "duplicates_removed": duplicate_rows,
        "empty_rows_removed": blank_rows,
        "missing_cells": int(df.isna().sum().sum()),
        "columns": int(df.shape[1]),
    }
    return df, report


def infer_task(target: pd.Series) -> str:
    """Infer a sensible default task; user can override this in the UI."""
    non_null = target.dropna()
    if non_null.empty:
        return "regression"
    numeric = pd.api.types.is_numeric_dtype(non_null)
    unique = int(non_null.nunique())
    if not numeric:
        return "classification"
    if unique <= 15 and unique / max(len(non_null), 1) < 0.05:
        return "classification"
    return "regression"


def train_dataset_model(
    data: pd.DataFrame,
    target: str,
    task: str,
    features: list[str] | None = None,
    test_size: float = 0.2,
    random_state: int = 42,
) -> dict[str, Any]:
    """Train a dataset-specific random forest pipeline and return hold-out results."""
    if target not in data.columns:
        raise ValueError("Choose a valid target column.")
    if task not in {"regression", "classification"}:
        raise ValueError("Task must be regression or classification.")

    selected = features or [column for column in data.columns if column != target]
    selected = [column for column in selected if column != target and column in data.columns]
    if not selected:
        raise ValueError("Select at least one feature column.")

    working = data[selected + [target]].copy()
    working = working.dropna(subset=[target])
    if len(working) < 10:
        raise ValueError("At least 10 rows with a non-missing target are required.")

    X = working[selected]
    y = working[target]
    if task == "regression":
        y = pd.to_numeric(y, errors="coerce")
        valid = y.notna()
        X, y = X.loc[valid], y.loc[valid]
        if len(y) < 10:
            raise ValueError("The selected target needs at least 10 numeric values for regression.")
    else:
        y = y.astype(str)
        counts = y.value_counts()
        if len(counts) < 2:
            raise ValueError("Classification requires at least two target classes.")
        if counts.min() < 2:
            raise ValueError("Each classification class needs at least two rows.")

    if len(y) < 10:
        raise ValueError("Not enough usable rows after target validation.")

    numeric_features = X.select_dtypes(include=["number", "bool"]).columns.tolist()
    categorical_features = [column for column in selected if column not in numeric_features]
    transformers = []
    if numeric_features:
        transformers.append((
            "numeric",
            Pipeline([("imputer", SimpleImputer(strategy="median"))]),
            numeric_features,
        ))
    if categorical_features:
        transformers.append((
            "categorical",
            Pipeline([
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("encoder", OneHotEncoder(handle_unknown="ignore")),
            ]),
            categorical_features,
        ))
    if not transformers:
        raise ValueError("No usable feature columns were found.")

    preprocessor = ColumnTransformer(transformers)
    estimator = (
        RandomForestRegressor(
            n_estimators=250, min_samples_leaf=2, random_state=random_state, n_jobs=-1
        )
        if task == "regression"
        else RandomForestClassifier(
            n_estimators=250, min_samples_leaf=2, class_weight="balanced",
            random_state=random_state, n_jobs=-1
        )
    )
    model = Pipeline([("preprocessor", preprocessor), ("model", estimator)])

    stratify = None
    if task == "classification":
        class_counts = y.value_counts()
        if class_counts.min() >= 2 and len(y) * test_size >= len(class_counts):
            stratify = y

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=stratify
    )
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    if task == "regression":
        metrics = {
            "MAE": float(mean_absolute_error(y_test, predictions)),
            "RMSE": float(np.sqrt(mean_squared_error(y_test, predictions))),
            "R²": float(r2_score(y_test, predictions)) if len(y_test) > 1 else float("nan"),
        }
    else:
        metrics = {
            "Accuracy": float(accuracy_score(y_test, predictions)),
            "Precision (weighted)": float(precision_score(y_test, predictions, average="weighted", zero_division=0)),
            "Recall (weighted)": float(recall_score(y_test, predictions, average="weighted", zero_division=0)),
            "F1 (weighted)": float(f1_score(y_test, predictions, average="weighted", zero_division=0)),
        }

    return {
        "model": model,
        "task": task,
        "target": target,
        "features": selected,
        "metrics": metrics,
        "actual": pd.Series(y_test).reset_index(drop=True),
        "predicted": pd.Series(predictions),
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "dropped_target_rows": int(len(data) - len(working)),
        "classification_report": (
            classification_report(y_test, predictions, zero_division=0, output_dict=True)
            if task == "classification" else None
        ),
    }


def make_prediction(model: Any, input_values: dict[str, Any]) -> Any:
    """Predict one record using the fitted dataset-specific pipeline."""
    row = pd.DataFrame([input_values])
    return model.predict(row)[0]
