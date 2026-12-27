"""Internal API facade for the GUI; the GUI should not call services directly."""

from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple, Union

import pandas as pd

from service.data_cleaning import clean_csv, load_cleaned_csv
from service.model_training import FoldResult, GeneralResult, train_random_forest
from service.preprocessing import create_cv_folds


PathInput = Union[str, Path]


def preview_dataset(input_csv: PathInput) -> pd.DataFrame:
    """Return a cleaned CSV DataFrame for the GUI to inspect."""
    return load_cleaned_csv(input_csv)


def clean_dataset(input_csv: PathInput, output_pickle: PathInput) -> Path:
    """Clean a CSV and return the path to its cleaned DataFrame pickle."""
    return clean_csv(input_csv, output_pickle)


def prepare_folds(
    input_pickle: PathInput,
    output_directory: PathInput,
    n_folds: int,
    test_pct: float = 20,
    random_state: int = 42,
) -> List[Path]:
    """Create cross-validation files through the preprocessing service."""
    return create_cv_folds(
        input_pickle=input_pickle,
        output_directory=output_directory,
        n_folds=n_folds,
        test_pct=test_pct,
        random_state=random_state,
    )


def train_model(
    fold_directories: List[PathInput],
    input_columns: List[str],
    target_columns: List[str],
    n_estimators: int,
    min_samples_leaf: int,
    min_samples_split: int,
    max_depth: Optional[int],
    max_features: Union[str, float],
    criterion: str,
    bootstrap: bool,
    random_state: int,
    progress_callback: Optional[Callable[[int, int], None]] = None,
    model_output_path: Optional[PathInput] = None,
) -> Tuple[List[FoldResult], GeneralResult]:
    """Train and evaluate a Random Forest through the model service."""
    return train_random_forest(
        fold_directories=fold_directories,
        input_columns=input_columns,
        target_columns=target_columns,
        n_estimators=n_estimators,
        min_samples_leaf=min_samples_leaf,
        min_samples_split=min_samples_split,
        max_depth=max_depth,
        max_features=max_features,
        criterion=criterion,
        bootstrap=bootstrap,
        random_state=random_state,
        progress_callback=progress_callback,
        model_output_path=model_output_path,
    )
