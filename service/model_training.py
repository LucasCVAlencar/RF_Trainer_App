"""Train and evaluate Random Forest regression models across saved folds."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
import joblib
import sklearn
from pandas.api.types import is_numeric_dtype
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


PathInput = Union[str, Path]


@dataclass
class SplitResult:
    actual: Dict[str, List[float]]
    predicted: Dict[str, List[float]]
    mae: float
    mae_by_target: Dict[str, float]
    r2_by_target: Dict[str, Optional[float]]
    r2: Optional[float]
    permutation_importance_mean: Dict[str, float] = field(default_factory=dict)
    permutation_importance_std: Dict[str, float] = field(default_factory=dict)
    permutation_importance_mean_by_target: Dict[str, Dict[str, float]] = field(
        default_factory=dict
    )
    permutation_importance_std_by_target: Dict[str, Dict[str, float]] = field(
        default_factory=dict
    )


@dataclass
class FoldResult:
    fold_number: int
    splits: Dict[str, SplitResult]


@dataclass
class GeneralResult:
    test: SplitResult


def _build_model(
    input_columns: List[str],
    train_data: pd.DataFrame,
    n_estimators: int,
    min_samples_leaf: int,
    min_samples_split: int,
    max_depth: Optional[int],
    max_features: Union[str, float],
    criterion: str,
    bootstrap: bool,
    random_state: int,
) -> Pipeline:
    numeric_inputs = [
        column
        for column in input_columns
        if is_numeric_dtype(train_data[column])
    ]
    categorical_inputs = [
        column for column in input_columns if column not in numeric_inputs
    ]
    transformers = []
    if categorical_inputs:
        transformers.append(
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore"),
                categorical_inputs,
            )
        )
    preprocessor = (
        ColumnTransformer(
            transformers,
            remainder="passthrough",
            verbose_feature_names_out=False,
        )
        if transformers
        else "passthrough"
    )
    return Pipeline(
        [
            ("preprocessor", preprocessor),
            (
                "regressor",
                RandomForestRegressor(
                    n_estimators=n_estimators,
                    min_samples_leaf=min_samples_leaf,
                    min_samples_split=min_samples_split,
                    max_depth=max_depth,
                    max_features=max_features,
                    criterion=criterion,
                    bootstrap=bootstrap,
                    random_state=random_state,
                    n_jobs=-1,
                ),
            ),
        ]
    )


def _evaluate_model(
    model: Pipeline,
    data: pd.DataFrame,
    input_columns: List[str],
    target_columns: List[str],
    calculate_importance: bool = False,
) -> SplitResult:
    actual_frame = data[target_columns]
    predictions = np.asarray(model.predict(data[input_columns]))
    predictions = predictions.reshape(len(data), len(target_columns))
    mae_by_target = {}
    r2_by_target = {}
    for index, column in enumerate(target_columns):
        actual_values = actual_frame[column].to_numpy(dtype=float)
        predicted_values = predictions[:, index]
        mae_by_target[column] = float(
            mean_absolute_error(actual_values, predicted_values)
        )
        r2_by_target[column] = (
            float(r2_score(actual_values, predicted_values))
            if len(actual_values) >= 2
            else None
        )
    available_r2 = [
        value for value in r2_by_target.values() if value is not None
    ]
    importance_mean = {}
    importance_std = {}
    importance_mean_by_target = {}
    importance_std_by_target = {}
    if calculate_importance:
        importance = permutation_importance(
            model,
            data[input_columns],
            _target_values(data, target_columns),
            scoring="r2",
            n_repeats=10,
            random_state=42,
            n_jobs=-1,
        )
        importance_mean = dict(zip(input_columns, importance.importances_mean))
        importance_std = dict(zip(input_columns, importance.importances_std))
        for target_index, target in enumerate(target_columns):
            def target_r2_scorer(
                estimator: Pipeline,
                features: pd.DataFrame,
                target_values: pd.Series,
                index: int = target_index,
            ) -> float:
                predictions = np.asarray(estimator.predict(features))
                if predictions.ndim > 1:
                    predictions = predictions[:, index]
                return float(r2_score(target_values, predictions))

            target_importance = permutation_importance(
                model,
                data[input_columns],
                data[target],
                scoring=target_r2_scorer,
                n_repeats=10,
                random_state=42,
                n_jobs=-1,
            )
            importance_mean_by_target[target] = dict(
                zip(input_columns, target_importance.importances_mean)
            )
            importance_std_by_target[target] = dict(
                zip(input_columns, target_importance.importances_std)
            )
    return SplitResult(
        actual={
            column: actual_frame[column].astype(float).tolist()
            for column in target_columns
        },
        predicted={
            column: predictions[:, index].astype(float).tolist()
            for index, column in enumerate(target_columns)
        },
        mae_by_target=mae_by_target,
        r2_by_target=r2_by_target,
        mae=float(np.mean(list(mae_by_target.values()))),
        r2=float(np.mean(available_r2)) if available_r2 else None,
        permutation_importance_mean=importance_mean,
        permutation_importance_std=importance_std,
        permutation_importance_mean_by_target=importance_mean_by_target,
        permutation_importance_std_by_target=importance_std_by_target,
    )


def _target_values(
    data: pd.DataFrame, target_columns: List[str]
) -> Union[pd.DataFrame, pd.Series]:
    if len(target_columns) == 1:
        return data[target_columns[0]]
    return data[target_columns]


def train_random_forest(
    fold_directories: List[PathInput],
    input_columns: List[str],
    target_columns: List[str],
    n_estimators: int = 100,
    min_samples_leaf: int = 1,
    min_samples_split: int = 2,
    max_depth: Optional[int] = None,
    max_features: Union[str, float] = 1.0,
    criterion: str = "squared_error",
    bootstrap: bool = True,
    random_state: int = 42,
    progress_callback: Optional[Callable[[int, int], None]] = None,
    model_output_path: Optional[PathInput] = None,
) -> Tuple[List[FoldResult], GeneralResult]:
    """Fit folds, then fit a final model on all development rows."""
    if not fold_directories:
        raise ValueError("At least one fold directory is required.")
    if not input_columns:
        raise ValueError("Select at least one input column.")
    if not target_columns:
        raise ValueError("Select at least one numeric target column.")
    if set(input_columns) & set(target_columns):
        raise ValueError("Input and target columns must not overlap.")
    if n_estimators < 1:
        raise ValueError("n_estimators must be at least 1.")
    if min_samples_leaf < 1:
        raise ValueError("min_samples_leaf must be at least 1.")
    if min_samples_split < 2:
        raise ValueError("min_samples_split must be at least 2.")
    if max_depth is not None and max_depth < 1:
        raise ValueError("max_depth must be at least 1 or None.")

    output_path = Path(model_output_path) if model_output_path is not None else None
    if output_path is not None and output_path.exists():
        raise FileExistsError(
            "Refusing to overwrite existing model file: {}".format(output_path)
        )

    results = []
    total_folds = len(fold_directories)

    for fold_number, fold_directory in enumerate(fold_directories, start=1):
        fold_path = Path(fold_directory)
        partitions = {
            split_name: pd.read_csv(fold_path / (split_name + ".csv"))
            for split_name in ("train", "validation", "test")
        }
        train_data = partitions["train"]
        missing_columns = set(input_columns + target_columns) - set(train_data.columns)
        if missing_columns:
            raise ValueError(
                "Selected columns missing from fold {}: {}".format(
                    fold_number, ", ".join(sorted(missing_columns))
                )
            )

        non_numeric_targets = [
            column
            for column in target_columns
            if not is_numeric_dtype(train_data[column])
        ]
        if non_numeric_targets:
            raise ValueError(
                "Regression targets must be numeric: "
                + ", ".join(non_numeric_targets)
            )

        model = _build_model(
            input_columns=input_columns,
            train_data=train_data,
            n_estimators=n_estimators,
            min_samples_leaf=min_samples_leaf,
            min_samples_split=min_samples_split,
            max_depth=max_depth,
            max_features=max_features,
            criterion=criterion,
            bootstrap=bootstrap,
            random_state=random_state,
        )
        model.fit(
            train_data[input_columns],
            _target_values(train_data, target_columns),
        )

        split_results = {}
        for split_name, split_data in partitions.items():
            split_results[split_name] = _evaluate_model(
                model,
                split_data,
                input_columns,
                target_columns,
                calculate_importance=split_name == "validation",
            )

        results.append(FoldResult(fold_number=fold_number, splits=split_results))
        if progress_callback is not None:
            progress_callback(fold_number, total_folds)

    development_data = pd.concat(
        [
            pd.read_csv(Path(fold_directories[0]) / "train.csv"),
            pd.read_csv(Path(fold_directories[0]) / "validation.csv"),
        ],
        ignore_index=True,
    )
    final_model = _build_model(
        input_columns=input_columns,
        train_data=development_data,
        n_estimators=n_estimators,
        min_samples_leaf=min_samples_leaf,
        min_samples_split=min_samples_split,
        max_depth=max_depth,
        max_features=max_features,
        criterion=criterion,
        bootstrap=bootstrap,
        random_state=random_state,
    )
    final_model.fit(
        development_data[input_columns],
        _target_values(development_data, target_columns),
    )
    general_result = GeneralResult(
        test=_evaluate_model(
            final_model,
            pd.read_csv(Path(fold_directories[0]) / "test.csv"),
            input_columns,
            target_columns,
            calculate_importance=True,
        )
    )

    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        cross_validation_metrics = [
            {
                "fold": result.fold_number,
                "mae": result.splits["validation"].mae,
                "r2": result.splits["validation"].r2,
                "mae_by_target": result.splits["validation"].mae_by_target,
                "r2_by_target": result.splits["validation"].r2_by_target,
            }
            for result in results
        ]
        joblib.dump(
            {
                "model": final_model,
                "input_columns": input_columns,
                "target_columns": target_columns,
                "hyperparameters": {
                    "n_estimators": n_estimators,
                    "min_samples_leaf": min_samples_leaf,
                    "min_samples_split": min_samples_split,
                    "max_depth": max_depth,
                    "max_features": max_features,
                    "criterion": criterion,
                    "bootstrap": bootstrap,
                    "random_state": random_state,
                },
                "metrics": {
                    "cross_validation": cross_validation_metrics,
                    "test": {
                        "mae": general_result.test.mae,
                        "r2": general_result.test.r2,
                        "mae_by_target": general_result.test.mae_by_target,
                        "r2_by_target": general_result.test.r2_by_target,
                    },
                },
                "permutation_importance": {
                    "mean": general_result.test.permutation_importance_mean,
                    "std": general_result.test.permutation_importance_std,
                    "mean_by_target": (
                        general_result.test.permutation_importance_mean_by_target
                    ),
                    "std_by_target": (
                        general_result.test.permutation_importance_std_by_target
                    ),
                },
                "sklearn_version": sklearn.__version__,
            },
            output_path,
        )

    return results, general_result
