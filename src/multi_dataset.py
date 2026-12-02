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
from sklearn.model_selection import KFold, StratifiedKFold, RandomizedSearchCV, cross_val_score, train_test_split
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


def remove_selected_columns(data: pd.DataFrame, columns_to_remove: list[str] | None,
                           target: str) -> pd.DataFrame:
    """Return a copy without selected columns while always preserving the target."""
    if target not in data.columns:
        raise ValueError("Choose a valid target column to preserve.")
    requested = list(dict.fromkeys(columns_to_remove or []))
    unknown = [column for column in requested if column not in data.columns]
    if unknown:
        raise ValueError(f"Unknown columns selected for removal: {unknown}")
    if target in requested:
        raise ValueError("The selected target column cannot be removed.")
    return data.drop(columns=requested).copy()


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
                           random_state: int = 42, cv_folds: int = 5) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Select the algorithm by cross-validation on training data, then evaluate once on the hold-out test set."""
    X, y, selected, dropped = _prepare_xy(data, target, task, features)
    X_train, X_test, y_train, y_test = _split(X, y, task, test_size, random_state)

    requested_folds = int(cv_folds)
    if requested_folds < 2:
        raise ValueError("Cross-validation folds must be at least 2.")
    if task == "classification":
        smallest_class = int(y_train.value_counts().min())
        effective_folds = min(requested_folds, smallest_class)
        if effective_folds < 2:
            raise ValueError("Cross-validation needs at least two training rows in every class. Increase the dataset size or test split.")
        splitter = StratifiedKFold(n_splits=effective_folds, shuffle=True, random_state=random_state)
        scoring = "f1_weighted"
        cv_metric = "CV Mean weighted F1"
        higher_is_better = True
    else:
        effective_folds = min(requested_folds, len(y_train))
        if effective_folds < 2:
            raise ValueError("Cross-validation needs at least two training rows.")
        splitter = KFold(n_splits=effective_folds, shuffle=True, random_state=random_state)
        scoring = "neg_mean_absolute_error"
        cv_metric = "CV Mean MAE"
        higher_is_better = False

    rows, fitted = [], {}
    for name, (estimator, scale) in _algorithms(task).items():
        pipeline = Pipeline([("preprocessor", _preprocessor(X_train, scale)), ("model", estimator)])
        scores = cross_val_score(pipeline, X_train, y_train, cv=splitter, scoring=scoring, n_jobs=None)
        cv_scores = scores if higher_is_better else -scores
        model = _fit_model(X_train, y_train, estimator, scale)
        predicted = model.predict(X_test)
        metrics = _metrics(task, y_test, predicted)
        rows.append({
            "Algorithm": name,
            cv_metric: float(np.mean(cv_scores)),
            "CV Std": float(np.std(cv_scores, ddof=1)) if len(cv_scores) > 1 else 0.0,
            **metrics,
        })
        fitted[name] = model

    table = pd.DataFrame(rows)
    best_name = table.sort_values(cv_metric, ascending=not higher_is_better).iloc[0]["Algorithm"]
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
        "class_labels": labels, "cv_folds": effective_folds, "cv_metric": cv_metric,
        "cv_score": float(table.loc[table["Algorithm"] == best_name, cv_metric].iloc[0]),
    }
    return table.sort_values(cv_metric, ascending=not higher_is_better).reset_index(drop=True), result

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


def make_display_safe(data: Any) -> Any:
    """Return a display-only copy with mixed object columns normalized for Arrow.

    Model inputs and exported source data are never changed by this helper.
    """
    if not isinstance(data, pd.DataFrame):
        return data
    display = data.copy()
    for column in display.select_dtypes(include=["object"]).columns:
        display[column] = display[column].map(
            lambda value: str(value) if pd.notna(value) else pd.NA
        ).astype("string")
    return display


def outlier_summary(data: pd.DataFrame) -> pd.DataFrame:
    """Summarize IQR outlier counts for numeric columns without modifying data."""
    rows = []
    for column in data.select_dtypes(include=np.number).columns:
        values = pd.to_numeric(data[column], errors="coerce").dropna()
        if values.empty:
            continue
        q1, q3 = values.quantile([0.25, 0.75])
        spread = q3 - q1
        lower, upper = q1 - 1.5 * spread, q3 + 1.5 * spread
        count = int(((values < lower) | (values > upper)).sum())
        rows.append({
            "Column": column, "Outliers": count,
            "Outlier rate (%)": round(count / len(values) * 100, 2),
            "Lower IQR bound": float(lower), "Upper IQR bound": float(upper),
        })
    return pd.DataFrame(rows, columns=[
        "Column", "Outliers", "Outlier rate (%)", "Lower IQR bound", "Upper IQR bound"
    ])



def tune_dataset_model(data: pd.DataFrame, target: str, task: str,
                       features: list[str] | None = None, test_size: float = 0.2,
                       random_state: int = 42, cv_folds: int = 5,
                       n_iter: int = 12) -> dict[str, Any]:
    """Tune a Random Forest using training-only CV and return hold-out metrics."""
    X, y, selected, dropped = _prepare_xy(data, target, task, features)
    X_train, X_test, y_train, y_test = _split(X, y, task, test_size, random_state)
    if task == "classification":
        folds = min(int(cv_folds), int(y_train.value_counts().min()))
        if folds < 2:
            raise ValueError("Tuning needs at least two training rows in every class.")
        cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=random_state)
        scoring = "f1_weighted"
        cv_metric = "CV weighted F1"
    else:
        folds = min(int(cv_folds), len(y_train))
        if folds < 2:
            raise ValueError("Tuning needs at least two training rows.")
        cv = KFold(n_splits=folds, shuffle=True, random_state=random_state)
        scoring = "neg_mean_absolute_error"
        cv_metric = "CV MAE"
    estimator, scale = _algorithms(task)["Random Forest"]
    pipeline = Pipeline([("preprocessor", _preprocessor(X_train, scale)), ("model", estimator)])
    search = RandomizedSearchCV(
        pipeline,
        param_distributions={
            "model__n_estimators": [150, 220, 300, 400],
            "model__max_depth": [None, 10, 20, 30],
            "model__min_samples_split": [2, 4, 8, 12],
            "model__min_samples_leaf": [1, 2, 4, 6],
            "model__max_features": ["sqrt", 0.6, 0.8, 1.0],
        },
        n_iter=max(1, min(int(n_iter), 24)),
        scoring=scoring, cv=cv, random_state=random_state, n_jobs=-1,
        refit=True, error_score="raise",
    )
    search.fit(X_train, y_train)
    model = search.best_estimator_
    predicted = model.predict(X_test)
    report = classification_report(y_test, predicted, zero_division=0, output_dict=True) if task == "classification" else None
    labels = sorted(pd.Series(y).astype(str).unique().tolist()) if task == "classification" else None
    return {
        "model": model, "task": task, "target": target, "features": selected,
        "algorithm": "Tuned Random Forest", "metrics": _metrics(task, y_test, predicted),
        "actual": pd.Series(y_test).reset_index(drop=True),
        "predicted": pd.Series(predicted).reset_index(drop=True),
        "train_rows": len(X_train), "test_rows": len(X_test), "dropped_target_rows": dropped,
        "classification_report": report,
        "confusion_matrix": confusion_matrix(y_test, predicted, labels=labels) if task == "classification" else None,
        "class_labels": labels, "cv_folds": folds, "cv_metric": cv_metric,
        "cv_score": float(-search.best_score_ if task == "regression" else search.best_score_),
        "best_params": search.best_params_, "tuning_iterations": len(search.cv_results_["params"]),
    }
