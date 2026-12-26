"""Load a CSV, remove incomplete and duplicate rows, and save the result."""

from pathlib import Path
from typing import Union

import pandas as pd


PathInput = Union[str, Path]


def load_cleaned_csv(input_csv: PathInput) -> pd.DataFrame:
    """Load a CSV and remove rows containing missing or duplicate values."""
    dataframe = pd.read_csv(input_csv)
    cleaned_dataframe = dataframe.dropna().drop_duplicates()
    if cleaned_dataframe.empty:
        raise ValueError("The CSV has no rows remaining after cleaning.")
    if cleaned_dataframe.shape[1] == 0:
        raise ValueError("The CSV must contain at least one column.")
    return cleaned_dataframe


def clean_csv(input_csv: PathInput, output_pickle: PathInput) -> Path:
    """Clean a CSV and export the resulting DataFrame as a pickle file.

    Rows with any missing values are removed first, followed by duplicate rows.
    """
    output_path = Path(output_pickle)
    cleaned_dataframe = load_cleaned_csv(input_csv)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    cleaned_dataframe.to_pickle(output_path)
    return output_path
