"""Train and evaluate Random Forest regression models across saved folds."""

from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Union

import numpy as np
import pandas as pd
import joblib
from pandas.api.types import is_numeric_dtype
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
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


@dataclass
class FoldResult:
    fold_number: int
    splits: Dict[str, SplitResult]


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
) -> List[FoldResult]:
    """Fit one multi-output regressor per fold and return split predictions."""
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
    best_model = None
    best_fold_number = 0
    best_validation_mae = float("inf")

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
        model = Pipeline(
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
        model.fit(
            train_data[input_columns],
            train_data[target_columns],
        )

        split_results = {}
        for split_name, split_data in partitions.items():
            actual_frame = split_data[target_columns]
            predictions = np.asarray(model.predict(split_data[input_columns]))
            predictions = predictions.reshape(len(split_data), len(target_columns))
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
            split_results[split_name] = SplitResult(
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
                mae=float(
                    np.mean(list(mae_by_target.values()))
                ),
            )

        results.append(FoldResult(fold_number=fold_number, splits=split_results))
        validation_mae = split_results["validation"].mae
        if validation_mae < best_validation_mae:
            best_model = model
            best_fold_number = fold_number
            best_validation_mae = validation_mae
        if progress_callback is not None:
            progress_callback(fold_number, total_folds)

    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {
                "model": best_model,
                "input_columns": input_columns,
                "target_columns": target_columns,
                "best_fold": best_fold_number,
                "validation_mae": best_validation_mae,
                "parameters": {
                    "n_estimators": n_estimators,
                    "min_samples_leaf": min_samples_leaf,
                    "min_samples_split": min_samples_split,
                    "max_depth": max_depth,
                    "max_features": max_features,
                    "criterion": criterion,
                    "bootstrap": bootstrap,
                    "random_state": random_state,
                },
            },
            output_path,
        )

    return results
