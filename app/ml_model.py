"""Machine-learning models for next-candle stock direction."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from sklearn.pipeline import Pipeline

try:
    from xgboost import XGBClassifier
except Exception:  # pragma: no cover - optional dependency
    XGBClassifier = None

try:
    from lightgbm import LGBMClassifier
except Exception:  # pragma: no cover - optional dependency
    LGBMClassifier = None


@dataclass
class MLResult:
    """ML training and prediction outputs."""

    model_name: str
    accuracy: float
    confusion_matrix: pd.DataFrame
    prediction_frame: pd.DataFrame
    feature_importance: pd.DataFrame
    latest_prediction: str
    latest_probability: float
    trained_model: Any
    latest_bullish_probability: float = 0.0
    metrics: dict[str, float] = field(default_factory=dict)
    model_scores: pd.DataFrame = field(default_factory=pd.DataFrame)
    selected_features: list[str] = field(default_factory=list)


class StockMovementPredictor:
    """Train models that predict whether the next bar closes higher."""

    feature_columns = [
        "RSI",
        "MACD",
        "Signal_Line",
        "MACD_Histogram",
        "Volume",
        "EMA_Diff",
        "Momentum_5",
        "Momentum_10",
        "Daily_Return",
        "Return_3",
        "Return_5",
        "Log_Return",
        "SMA_20",
        "SMA_50",
        "EMA_20",
        "EMA_50",
        "ATR",
        "ATR_Pct",
        "ADX",
        "ADX_Pos",
        "ADX_Neg",
        "Trend_Strength",
        "VWAP_Distance",
        "StochRSI",
        "Volume_Ratio",
        "Volume_Change",
        "Volatility_20",
        "Volatility_50",
        "Close_to_SMA20",
        "Close_to_SMA50",
        "MA_Crossover_Distance",
        "BB_Width",
        "BB_Position",
        "Supertrend_Direction",
        "News_Sentiment",
        "Headline_Count",
    ]

    def __init__(
        self,
        test_size: float = 0.2,
        random_state: int = 42,
        min_rows: int = 100,
    ) -> None:
        self.test_size = test_size
        self.random_state = random_state
        self.min_rows = min_rows

    def train(self, data: pd.DataFrame) -> MLResult:
        dataset = self._build_dataset(data)
        if len(dataset) < self.min_rows:
            raise ValueError(
                "Not enough clean rows for ML training. Try a longer period or a "
                "higher-frequency timeframe."
            )

        features = [
            column
            for column in self.feature_columns
            if column in dataset.columns and dataset[column].nunique(dropna=True) > 1
        ]
        if not features:
            raise ValueError("No non-constant ML features are available.")
        X = dataset[features]
        y = dataset["Target"].astype(int)

        split_index = int(len(dataset) * (1 - self.test_size))
        split_index = min(max(split_index, 60), len(dataset) - 20)
        X_train, X_test = X.iloc[:split_index], X.iloc[split_index:]
        y_train, y_test = y.iloc[:split_index], y.iloc[split_index:]
        if y_train.nunique() < 2 or y_test.nunique() < 2:
            raise ValueError("ML target has only one class in train/test data.")

        tscv = TimeSeriesSplit(n_splits=self._cv_splits(len(X_train)))
        trained: list[tuple[str, Any, dict[str, float], np.ndarray, np.ndarray]] = []
        score_rows: list[dict[str, float | str]] = []

        for name, estimator, grid in self._model_specs(len(features)):
            try:
                search = GridSearchCV(
                    estimator=estimator,
                    param_grid=grid,
                    scoring="f1",
                    cv=tscv,
                    n_jobs=-1,
                    error_score=np.nan,
                )
                search.fit(X_train, y_train)
                model = search.best_estimator_
                predictions = model.predict(X_test)
                probabilities = self._bullish_probabilities(model, X_test)
                metrics = self._metrics(y_test, predictions, probabilities)
                metrics["best_cv_f1"] = float(search.best_score_)
                trained.append((name, model, metrics, predictions, probabilities))
                score_rows.append({"Model": name, **metrics})
            except Exception:
                continue

        if len(trained) >= 2:
            ensemble = VotingClassifier(
                estimators=[
                    (self._safe_estimator_name(name), model)
                    for name, model, _, _, _ in trained
                ],
                voting="soft",
            )
            try:
                ensemble.fit(X_train, y_train)
                predictions = ensemble.predict(X_test)
                probabilities = self._bullish_probabilities(ensemble, X_test)
                metrics = self._metrics(y_test, predictions, probabilities)
                metrics["best_cv_f1"] = float("nan")
                trained.append(("Ensemble", ensemble, metrics, predictions, probabilities))
                score_rows.append({"Model": "Ensemble", **metrics})
            except Exception:
                pass

        if not trained:
            raise ValueError("All ML models failed to train on the current data.")

        best_name, best_model, best_metrics, best_predictions, best_probabilities = max(
            trained,
            key=lambda item: (
                np.nan_to_num(item[2].get("f1", 0.0)),
                np.nan_to_num(item[2].get("roc_auc", 0.0)),
                np.nan_to_num(item[2].get("accuracy", 0.0)),
            ),
        )

        prediction_frame = pd.DataFrame(
            {
                "Actual": y_test,
                "Predicted": best_predictions,
                "Bearish_Probability": 1 - best_probabilities,
                "Bullish_Probability": best_probabilities,
                "Actual_Return": dataset.loc[X_test.index, "Target_Return"],
            },
            index=X_test.index,
        )
        prediction_frame["Prediction_Label"] = np.where(
            prediction_frame["Predicted"].eq(1), "Bullish", "Bearish"
        )

        latest_features = data[features].replace([np.inf, -np.inf], np.nan).tail(1)
        if latest_features.empty:
            latest_prediction = "Unknown"
            latest_probability = 0.0
            latest_bullish_probability = 0.0
        else:
            latest_raw = int(best_model.predict(latest_features)[0])
            latest_bullish_probability = float(
                self._bullish_probabilities(best_model, latest_features)[0]
            )
            latest_prediction = "Bullish" if latest_raw == 1 else "Bearish"
            latest_probability = (
                latest_bullish_probability
                if latest_raw == 1
                else 1 - latest_bullish_probability
            )

        matrix = confusion_matrix(y_test, best_predictions, labels=[0, 1])
        matrix_frame = pd.DataFrame(
            matrix,
            index=["Actual Bearish", "Actual Bullish"],
            columns=["Predicted Bearish", "Predicted Bullish"],
        )
        feature_importance = self._feature_importance(best_model, features)

        return MLResult(
            model_name=best_name,
            accuracy=float(best_metrics["accuracy"]),
            confusion_matrix=matrix_frame,
            prediction_frame=prediction_frame,
            feature_importance=feature_importance,
            latest_prediction=latest_prediction,
            latest_probability=latest_probability,
            trained_model=best_model,
            latest_bullish_probability=latest_bullish_probability,
            metrics={key: float(value) for key, value in best_metrics.items()},
            model_scores=pd.DataFrame(score_rows).sort_values("f1", ascending=False),
            selected_features=feature_importance["Feature"].head(20).tolist(),
        )

    def save_model(self, result: MLResult, path: str | bytes | Any) -> None:
        """Persist the trained model with joblib."""
        joblib.dump(result.trained_model, path)

    def _build_dataset(self, data: pd.DataFrame) -> pd.DataFrame:
        frame = data.copy()
        frame["Target_Return"] = frame["Close"].shift(-1) / frame["Close"] - 1
        frame["Target"] = (frame["Target_Return"] > 0).astype(int)

        features = [column for column in self.feature_columns if column in frame.columns]
        dataset = frame[features + ["Target", "Target_Return"]].replace(
            [np.inf, -np.inf], np.nan
        )
        dataset = dataset.dropna(subset=["Target", "Target_Return"])
        return dataset

    def _model_specs(self, n_features: int) -> list[tuple[str, Pipeline, dict[str, list[Any]]]]:
        k_values: list[int | str] = sorted({min(8, n_features), min(14, n_features)})
        k_values.append("all")
        specs: list[tuple[str, Pipeline, dict[str, list[Any]]]] = []

        rf = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("selector", SelectKBest(score_func=f_classif)),
                (
                    "model",
                    RandomForestClassifier(
                        class_weight="balanced_subsample",
                        random_state=self.random_state,
                        n_jobs=-1,
                    ),
                ),
            ]
        )
        specs.append(
            (
                "Random Forest",
                rf,
                {
                    "selector__k": k_values,
                    "model__n_estimators": [250],
                    "model__max_depth": [5, 9],
                    "model__min_samples_leaf": [3, 6],
                    "model__max_features": ["sqrt"],
                },
            )
        )

        if XGBClassifier is not None:
            xgb = Pipeline(
                steps=[
                    ("imputer", SimpleImputer(strategy="median")),
                    ("selector", SelectKBest(score_func=f_classif)),
                    (
                        "model",
                        XGBClassifier(
                            eval_metric="logloss",
                            random_state=self.random_state,
                            n_jobs=1,
                        ),
                    ),
                ]
            )
            specs.append(
                (
                    "XGBoost",
                    xgb,
                    {
                        "selector__k": k_values,
                        "model__n_estimators": [160, 260],
                        "model__max_depth": [2, 4],
                        "model__learning_rate": [0.03],
                        "model__subsample": [0.85],
                        "model__colsample_bytree": [0.85],
                    },
                )
            )

        if LGBMClassifier is not None:
            lgbm = Pipeline(
                steps=[
                    ("imputer", SimpleImputer(strategy="median")),
                    ("selector", SelectKBest(score_func=f_classif)),
                    (
                        "model",
                        LGBMClassifier(
                            class_weight="balanced",
                            random_state=self.random_state,
                            verbosity=-1,
                            n_jobs=1,
                        ),
                    ),
                ]
            )
            specs.append(
                (
                    "LightGBM",
                    lgbm,
                    {
                        "selector__k": k_values,
                        "model__n_estimators": [160, 260],
                        "model__num_leaves": [15, 31],
                        "model__learning_rate": [0.03],
                    },
                )
            )

        return specs

    @staticmethod
    def _metrics(
        actual: pd.Series,
        predicted: np.ndarray,
        probabilities: np.ndarray,
    ) -> dict[str, float]:
        metrics = {
            "accuracy": accuracy_score(actual, predicted),
            "precision": precision_score(actual, predicted, zero_division=0),
            "recall": recall_score(actual, predicted, zero_division=0),
            "f1": f1_score(actual, predicted, zero_division=0),
            "roc_auc": float("nan"),
        }
        if actual.nunique() == 2:
            metrics["roc_auc"] = roc_auc_score(actual, probabilities)
        return {key: float(value) for key, value in metrics.items()}

    @staticmethod
    def _bullish_probabilities(model: Any, features: pd.DataFrame) -> np.ndarray:
        if not hasattr(model, "predict_proba"):
            return model.predict(features).astype(float)

        probabilities = model.predict_proba(features)
        classes = list(getattr(model, "classes_", []))
        if 1 in classes:
            class_index = classes.index(1)
            return probabilities[:, class_index]

        only_class = classes[0] if classes else 0
        return np.ones(len(features)) if only_class == 1 else np.zeros(len(features))

    @classmethod
    def _feature_importance(cls, model: Any, features: list[str]) -> pd.DataFrame:
        if isinstance(model, VotingClassifier) and hasattr(model, "estimators_"):
            scores = pd.Series(0.0, index=features)
            count = 0
            for estimator in model.estimators_:
                frame = cls._pipeline_feature_importance(estimator, features)
                if not frame.empty:
                    scores = scores.add(frame.set_index("Feature")["Importance"], fill_value=0.0)
                    count += 1
            if count:
                scores = scores / count
                return (
                    scores.rename("Importance")
                    .reset_index()
                    .rename(columns={"index": "Feature"})
                    .sort_values("Importance", ascending=False)
                    .reset_index(drop=True)
                )

        frame = cls._pipeline_feature_importance(model, features)
        if not frame.empty:
            return frame
        return pd.DataFrame({"Feature": features, "Importance": np.zeros(len(features))})

    @staticmethod
    def _pipeline_feature_importance(model: Any, features: list[str]) -> pd.DataFrame:
        selector = model.named_steps.get("selector") if hasattr(model, "named_steps") else None
        raw_model = model.named_steps.get("model") if hasattr(model, "named_steps") else model

        selected_features = features
        if selector is not None and hasattr(selector, "get_support"):
            support = selector.get_support()
            selected_features = [feature for feature, keep in zip(features, support) if keep]

        if hasattr(raw_model, "feature_importances_"):
            importance = raw_model.feature_importances_
        elif hasattr(raw_model, "coef_"):
            importance = np.abs(raw_model.coef_[0])
        else:
            return pd.DataFrame()

        frame = pd.DataFrame(
            {
                "Feature": selected_features[: len(importance)],
                "Importance": importance[: len(selected_features)],
            }
        )
        return frame.sort_values("Importance", ascending=False).reset_index(drop=True)

    @staticmethod
    def _cv_splits(train_rows: int) -> int:
        return int(min(5, max(2, train_rows // 80)))

    @staticmethod
    def _safe_estimator_name(name: str) -> str:
        return name.lower().replace(" ", "_")
