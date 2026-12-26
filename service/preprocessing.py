"""Create reproducible train/validation/test CSVs for cross-validation."""

import math
from pathlib import Path
from typing import List, Union

import pandas as pd
from sklearn.model_selection import KFold, train_test_split


PathInput = Union[str, Path]


def create_cv_folds(
    input_pickle: PathInput,
    output_directory: PathInput,
    n_folds: int,
    test_pct: float = 20,
    random_state: int = 42,
) -> List[Path]:
    """Save K-fold train/validation splits with one fixed holdout test set.

    The requested percentage is reserved for the fixed test set. KFold divides
    the remaining development data into validation folds; each fold trains on
    the other development rows.
    """
    if n_folds < 2:
        raise ValueError("n_folds must be at least 2.")
    if not math.isfinite(test_pct) or not 0 < test_pct < 100:
        raise ValueError("test_pct must be a finite number between 0 and 100.")

    dataframe = pd.read_pickle(input_pickle)
    if not isinstance(dataframe, pd.DataFrame):
        raise ValueError("The input pickle must contain a pandas DataFrame.")
    if dataframe.empty:
        raise ValueError("The input DataFrame must contain at least one row.")

    expected_test_rows = math.ceil(len(dataframe) * test_pct / 100)
    development_rows = len(dataframe) - expected_test_rows
    if expected_test_rows < 1:
        raise ValueError("The test split must contain at least one row.")
    if development_rows < n_folds:
        raise ValueError(
            "The development split must contain at least one row per fold."
        )

    development_data, test_data = train_test_split(
        dataframe,
        test_size=test_pct / 100,
        random_state=random_state,
        shuffle=True,
    )
    output_path = Path(output_directory)
    fold_directories = [
        output_path / "fold_{:02d}".format(fold_number)
        for fold_number in range(1, n_folds + 1)
    ]
    existing_folds = [path for path in fold_directories if path.exists()]
    if existing_folds:
        raise FileExistsError(
            "Refusing to overwrite existing fold directory: "
            + ", ".join(str(path) for path in existing_folds)
        )

    output_path.mkdir(parents=True, exist_ok=True)
    splitter = KFold(n_splits=n_folds, shuffle=True, random_state=random_state)
    fold_paths = []

    for fold_number, (train_indices, validation_indices) in enumerate(
        splitter.split(development_data), start=1
    ):
        fold_directory = fold_directories[fold_number - 1]
        fold_directory.mkdir()
        development_data.iloc[train_indices].to_csv(
            fold_directory / "train.csv", index=False
        )
        development_data.iloc[validation_indices].to_csv(
            fold_directory / "validation.csv", index=False
        )
        test_data.to_csv(fold_directory / "test.csv", index=False)
        fold_paths.append(fold_directory)

    return fold_paths
