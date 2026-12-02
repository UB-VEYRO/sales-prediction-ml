"""Reusable data preparation, model comparison and explainability utilities."""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    AdaBoostClassifier, AdaBoostRegressor, ExtraTreesClassifier,
    ExtraTreesRegressor, RandomForestClassifier, RandomForestRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix, f1_score,
    mean_absolute_error, mean_squared_error, precision_score, r2_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor


def inspect_and_clean(data: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    if data is None or data.empty:
        raise ValueError("The uploaded dataset is empty.")
    df = data.copy()
    df.columns = [str(column).strip() for column in df.columns]
    if any(not column for column in df.columns):
        raise ValueError("Column names cannot be blank.")
    if df.columns.duplicated().any():
        raise ValueError("Column names must be unique after trimming whitespace.")
    df = df.replace(r"^\s*$", np.nan, regex=True)
    blank_rows = int(df.isna().all(axis=1).sum())
    df = df.dropna(how="all")
    duplicate_rows = int(df.duplicated().sum())
    df = df.drop_duplicates().reset_index(drop=True)
    if df.empty:
        raise ValueError("No usable rows remain after removing empty rows.")
    report = {
        "original_rows": int(len(data)), "clean_rows": int(len(df)),
        "duplicates_removed": duplicate_rows, "empty_rows_removed": blank_rows,
        "missing_cells": int(df.isna().sum().sum()), "columns": int(df.shape[1]),
    }
    return df, report


def infer_task(target: pd.Series) -> str:
    non_null = target.dropna()
    if non_null.empty:
        return "regression"
    if not pd.api.types.is_numeric_dtype(non_null):
        return "classification"
    unique = int(non_null.nunique())
    return "classification" if unique <= 15 and unique / max(len(non_null), 1) < 0.05 else "regression"


def _prepare_xy(data: pd.DataFrame, target: str, task: str, features: list[str] | None):
    if target not in data.columns:
        raise ValueError("Choose a valid target column.")
    if task not in {"regression", "classification"}:
        raise ValueError("Task must be regression or classification.")
    selected = features or [c for c in data.columns if c != target]
    selected = list(dict.fromkeys(c for c in selected if c != target and c in data.columns))
    if not selected:
        raise ValueError("Select at least one feature column.")
    working = data[selected + [target]].copy().dropna(subset=[target])
    if task == "regression":
        numeric_target = pd.to_numeric(working[target], errors="coerce")
        if numeric_target.notna().sum() == 0:
            raise ValueError("Regression target must be numeric.")
        working[target] = numeric_target
        working = working.dropna(subset=[target])
    else:
        working[target] = working[target].astype(str)
    if len(working) < 10:
        raise ValueError("At least 10 usable rows with a valid target are required.")
    y = working[target]
    if task == "classification":
        counts = y.value_counts()
        if len(counts) < 2:
            raise ValueError("Classification requires at least two target classes.")
        if counts.min() < 2:
            raise ValueError("Each classification class needs at least two rows.")
    return working[selected], y, selected, len(data) - len(working)


def _split(X, y, task, test_size, random_state):
    if not 0.1 <= float(test_size) <= 0.4:
        raise ValueError("Test data proportion must be between 0.1 and 0.4.")
    stratify = None
    if task == "classification":
        counts = y.value_counts()
        n_test = int(np.ceil(len(y) * test_size))
        n_train = len(y) - n_test
        if counts.min() >= 2 and n_test >= len(counts) and n_train >= len(counts):
            stratify = y
    return train_test_split(X, y, test_size=test_size, random_state=random_state, stratify=stratify)


def _preprocessor(X: pd.DataFrame, scale: bool = False):
    numeric = X.select_dtypes(include=["number", "bool"]).columns.tolist()
    categorical = [c for c in X.columns if c not in numeric]
    transformers = []
    if numeric:
        steps = [("imputer", SimpleImputer(strategy="median"))]
        if scale:
            steps.append(("scaler", StandardScaler()))
        transformers.append(("numeric", Pipeline(steps), numeric))
    if categorical:
        transformers.append(("categorical", Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ]), categorical))
    if not transformers:
        raise ValueError("No usable feature columns were found.")
    return ColumnTransformer(transformers)


def _algorithms(task: str):
    if task == "regression":
        return {
            "Random Forest": (RandomForestRegressor(n_estimators=220, min_samples_leaf=2, n_jobs=-1, random_state=42), False),
            "Extra Trees": (ExtraTreesRegressor(n_estimators=220, min_samples_leaf=2, n_jobs=-1, random_state=42), False),
            "Decision Tree": (DecisionTreeRegressor(min_samples_leaf=3, random_state=42), False),
            "AdaBoost": (AdaBoostRegressor(n_estimators=100, random_state=42), False),
            "Ridge Regression": (Ridge(alpha=1.0), True),
        }
    return {
        "Random Forest": (RandomForestClassifier(n_estimators=220, min_samples_leaf=2, class_weight="balanced", n_jobs=-1, random_state=42), False),
        "Extra Trees": (ExtraTreesClassifier(n_estimators=220, min_samples_leaf=2, class_weight="balanced", n_jobs=-1, random_state=42), False),
        "Decision Tree": (DecisionTreeClassifier(min_samples_leaf=3, class_weight="balanced", random_state=42), False),
        "AdaBoost": (AdaBoostClassifier(n_estimators=100, random_state=42), False),
        "Logistic Regression": (LogisticRegression(max_iter=1500, class_weight="balanced"), True),
    }


def _fit_model(X_train, y_train, estimator, scale=False):
    pipeline = Pipeline([("preprocessor", _preprocessor(X_train, scale)), ("model", estimator)])
    pipeline.fit(X_train, y_train)
    return pipeline


def _metrics(task, actual, predicted):
    if task == "regression":
        return {
            "MAE": float(mean_absolute_error(actual, predicted)),
            "RMSE": float(np.sqrt(mean_squared_error(actual, predicted))),
            "R²": float(r2_score(actual, predicted)) if len(actual) > 1 else float("nan"),
        }
    return {
        "Accuracy": float(accuracy_score(actual, predicted)),
        "Precision (weighted)": float(precision_score(actual, predicted, average="weighted", zero_division=0)),
        "Recall (weighted)": float(recall_score(actual, predicted, average="weighted", zero_division=0)),
        "F1 (weighted)": float(f1_score(actual, predicted, average="weighted", zero_division=0)),
    }


def train_dataset_model(data: pd.DataFrame, target: str, task: str,
                        features: list[str] | None = None, test_size: float = 0.2,
                        random_state: int = 42, algorithm: str = "Random Forest") -> dict[str, Any]:
    X, y, selected, dropped = _prepare_xy(data, target, task, features)
    X_train, X_test, y_train, y_test = _split(X, y, task, test_size, random_state)
    algorithms = _algorithms(task)
    if algorithm not in algorithms:
        raise ValueError(f"Unsupported {task} algorithm: {algorithm}")
    estimator, scale = algorithms[algorithm]
    model = _fit_model(X_train, y_train, estimator, scale)
    predicted = model.predict(X_test)
    report = classification_report(y_test, predicted, zero_division=0, output_dict=True) if task == "classification" else None
    labels = sorted(pd.Series(y).astype(str).unique().tolist()) if task == "classification" else None
    matrix = confusion_matrix(y_test, predicted, labels=labels) if task == "classification" else None
    return {
        "model": model, "task": task, "target": target, "features": selected,
        "algorithm": algorithm, "metrics": _metrics(task, y_test, predicted),
        "actual": pd.Series(y_test).reset_index(drop=True),
        "predicted": pd.Series(predicted).reset_index(drop=True),
        "train_rows": len(X_train), "test_rows": len(X_test), "dropped_target_rows": dropped,
        "classification_report": report, "confusion_matrix": matrix, "class_labels": labels,
    }


def compare_dataset_models(data: pd.DataFrame, target: str, task: str,
                           features: list[str] | None = None, test_size: float = 0.2,
                           random_state: int = 42) -> tuple[pd.DataFrame, dict[str, Any]]:
    X, y, selected, dropped = _prepare_xy(data, target, task, features)
    X_train, X_test, y_train, y_test = _split(X, y, task, test_size, random_state)
    rows, fitted = [], {}
    for name, (estimator, scale) in _algorithms(task).items():
        model = _fit_model(X_train, y_train, estimator, scale)
        predicted = model.predict(X_test)
        metrics = _metrics(task, y_test, predicted)
        rows.append({"Algorithm": name, **metrics})
        fitted[name] = model
    table = pd.DataFrame(rows)
    score = "MAE" if task == "regression" else "F1 (weighted)"
    best_name = table.sort_values(score, ascending=(task == "regression")).iloc[0]["Algorithm"]
    best_model = fitted[best_name]
    best_pred = best_model.predict(X_test)
    report = classification_report(y_test, best_pred, zero_division=0, output_dict=True) if task == "classification" else None
    labels = sorted(pd.Series(y).astype(str).unique().tolist()) if task == "classification" else None
    result = {
        "model": best_model, "task": task, "target": target, "features": selected,
        "algorithm": best_name, "metrics": _metrics(task, y_test, best_pred),
        "actual": pd.Series(y_test).reset_index(drop=True),
        "predicted": pd.Series(best_pred).reset_index(drop=True),
        "train_rows": len(X_train), "test_rows": len(X_test), "dropped_target_rows": dropped,
        "classification_report": report,
        "confusion_matrix": confusion_matrix(y_test, best_pred, labels=labels) if task == "classification" else None,
        "class_labels": labels,
    }
    return table.sort_values(score, ascending=(task == "regression")).reset_index(drop=True), result


def get_feature_importance(result: dict[str, Any]) -> pd.DataFrame:
    """Return tree importance or absolute linear coefficients when available."""
    model = result["model"]
    estimator = model.named_steps["model"]
    names = model.named_steps["preprocessor"].get_feature_names_out()
    if hasattr(estimator, "feature_importances_"):
        values = estimator.feature_importances_
    elif hasattr(estimator, "coef_"):
        values = np.mean(np.abs(np.atleast_2d(estimator.coef_)), axis=0)
    else:
        return pd.DataFrame(columns=["Feature", "Importance"])
    output = pd.DataFrame({"Feature": names, "Importance": values})
    return output.sort_values("Importance", ascending=False).head(30).reset_index(drop=True)


def make_prediction(model: Any, input_values: dict[str, Any]) -> Any:
    return model.predict(pd.DataFrame([input_values]))[0]
