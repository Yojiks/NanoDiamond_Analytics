"""ML-модуль для пользовательской экспериментальной базы."""

from __future__ import annotations

import pickle
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from arcndh2.io_utils import analyze_dataframe, read_table

TARGET_COLUMNS = [
    "H2_mol_percent",
    "SEC_H2",
    "sec_kJ_per_mol",
    "solid_yield",
    "ND_Likeness_Index",
    "soot_risk_score",
]

FEATURE_COLUMNS = [
    "feedstock_type",
    "current_A",
    "voltage_V",
    "time_s",
    "gap_mm",
    "gas_volume_L",
    "gas_pressure_kPa",
    "gas_temperature_K",
    "feedstock_mass_g",
    "solid_mass_g",
    "anode_material",
    "cathode_material",
    "argon_used",
    "argon_flow_sccm",
]


def prepare_ml_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Добавляет расчетные цели, если они отсутствуют в пользовательской таблице."""

    prepared = df.copy()
    if "ND_Likeness_Index" not in prepared.columns or "soot_risk_score" not in prepared.columns:
        calculated = analyze_dataframe(prepared)
        for column in calculated.columns:
            if column not in prepared.columns:
                prepared[column] = calculated[column]
    if "SEC_H2" not in prepared.columns and "sec_kJ_per_mol" in prepared.columns:
        prepared["SEC_H2"] = prepared["sec_kJ_per_mol"]
    return prepared


def train_model(
    df: pd.DataFrame,
    target: str = "ND_Likeness_Index",
    model_name: str = "RandomForestRegressor",
    *,
    test_size: float = 0.25,
    random_state: int = 42,
) -> dict[str, Any]:
    """Обучает регрессионную модель и возвращает метрики и предупреждения."""

    prepared = prepare_ml_dataframe(df)
    warnings = ml_warnings(len(prepared))
    if target not in prepared.columns:
        raise ValueError(f"Целевая переменная {target!r} отсутствует.")

    feature_columns = [column for column in FEATURE_COLUMNS if column in prepared.columns]
    data = prepared[feature_columns + [target]].dropna(subset=[target]).copy()
    if data.empty:
        raise ValueError("Нет строк с целевой переменной для обучения.")

    X = data[feature_columns]
    y = data[target].astype(float)
    numeric_features = [column for column in feature_columns if pd.api.types.is_numeric_dtype(X[column])]
    categorical_features = [column for column in feature_columns if column not in numeric_features]

    model = _make_model(model_name, random_state=random_state)
    pipeline = Pipeline(
        steps=[
            (
                "preprocess",
                ColumnTransformer(
                    transformers=[
                        ("num", StandardScaler(), numeric_features),
                        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features),
                    ],
                    remainder="drop",
                ),
            ),
            ("model", model),
        ]
    )

    if len(data) < 4:
        pipeline.fit(X, y)
        predictions = pipeline.predict(X)
        metrics = _metrics(y, predictions)
        cv_scores: list[float] = []
    else:
        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=min(test_size, 0.5),
            random_state=random_state,
        )
        pipeline.fit(X_train, y_train)
        predictions = pipeline.predict(X_test)
        metrics = _metrics(y_test, predictions)
        cv_scores = []
        if len(data) >= 20:
            folds = min(5, len(data))
            cv_scores = list(cross_val_score(pipeline, X, y, cv=folds, scoring="r2"))

    importances = feature_importance(pipeline, numeric_features, categorical_features)
    return {
        "pipeline": pipeline,
        "target": target,
        "metrics": metrics,
        "cv_r2": cv_scores,
        "warnings": warnings,
        "feature_importance": importances,
        "n_rows": len(data),
    }


def ml_warnings(n_rows: int) -> list[str]:
    """Предупреждения о размере базы для ML."""

    if n_rows < 20:
        return [
            "Данных недостаточно для надежного машинного обучения. "
            "Используйте экспертную модель и расчетные формулы."
        ]
    if n_rows < 50:
        return ["Модель предварительная, интерпретация ограничена."]
    return []


def predict(model_bundle: dict[str, Any] | Pipeline, df: pd.DataFrame) -> np.ndarray:
    """Прогноз по новым условиям."""

    pipeline = model_bundle["pipeline"] if isinstance(model_bundle, dict) else model_bundle
    feature_columns = [column for column in FEATURE_COLUMNS if column in df.columns]
    return pipeline.predict(df[feature_columns])


def save_model(model_bundle: dict[str, Any] | Pipeline, path: str | Path) -> None:
    """Сохраняет модель в pkl-файл."""

    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("wb") as fh:
        pickle.dump(model_bundle, fh)


def load_model(path: str | Path) -> Any:
    """Загружает модель из pkl-файла."""

    with Path(path).open("rb") as fh:
        return pickle.load(fh)


def load_or_demo(path: str | Path | None = None) -> tuple[pd.DataFrame, list[str]]:
    """Загружает базу или включает demo mode на sample dataset."""

    if path is None:
        sample_path = Path("data/sample_experiments.csv")
        return read_table(sample_path), ["Demo mode: используется демонстрационный sample dataset."]
    return read_table(path), []


def feature_importance(
    pipeline: Pipeline,
    numeric_features: list[str],
    categorical_features: list[str],
) -> pd.DataFrame:
    """Возвращает feature importance для моделей, где она доступна."""

    model = pipeline.named_steps["model"]
    if not hasattr(model, "feature_importances_"):
        return pd.DataFrame(columns=["feature", "importance"])
    preprocessor = pipeline.named_steps["preprocess"]
    names: list[str] = []
    if numeric_features:
        names.extend(numeric_features)
    if categorical_features:
        encoder = preprocessor.named_transformers_["cat"]
        names.extend(list(encoder.get_feature_names_out(categorical_features)))
    importances = getattr(model, "feature_importances_")
    return (
        pd.DataFrame({"feature": names, "importance": importances})
        .sort_values("importance", ascending=False)
        .reset_index(drop=True)
    )


def _make_model(model_name: str, random_state: int) -> Any:
    normalized = model_name.lower()
    if "gradient" in normalized:
        return GradientBoostingRegressor(random_state=random_state)
    if "linear" in normalized:
        return LinearRegression()
    return RandomForestRegressor(n_estimators=200, random_state=random_state)


def _metrics(y_true: pd.Series, y_pred: np.ndarray) -> dict[str, float]:
    return {
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "RMSE": float(mean_squared_error(y_true, y_pred, squared=False)),
        "R2": float(r2_score(y_true, y_pred)) if len(y_true) > 1 else float("nan"),
    }
