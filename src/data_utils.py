"""Shared dataset loading and cleaning utilities for Student Performance Analysis."""

from pathlib import Path
import pandas as pd

DATA_PATH = Path(__file__).resolve().parent.parent / "dataset" / "student_performance_1000.csv"

PERFORMANCE_LABELS = ["Low Performance", "Average Performance", "High Performance"]
PERFORMANCE_BINS = [0.0, 60.0, 80.0, 100.1]

NUMERIC_FEATURES = [
    "Attendance",
    "Study_Hours",
    "Assignment_Score",
    "Internal_Marks",
    "Previous_Semester_Marks",
    "Sleep_Hours",
]

CATEGORICAL_FEATURES = [
    "Gender",
    "Extracurricular_Activities",
]

ALL_CLASSIFICATION_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES
REGRESSION_FEATURES = [
    "Attendance",
    "Study_Hours",
    "Assignment_Score",
    "Internal_Marks",
    "Previous_Semester_Marks",
]


def load_raw_dataset(path: Path = DATA_PATH) -> pd.DataFrame:
    """Load the raw student performance CSV dataset."""
    return pd.read_csv(path)


def get_preprocessing_summary(raw_df: pd.DataFrame) -> dict:
    """Inspect duplicates, missing values, and column types on the raw dataset."""
    missing_by_col = raw_df.isna().sum()
    dedup_df = raw_df.drop_duplicates().reset_index(drop=True)
    num_cols = dedup_df.select_dtypes(include="number").columns.tolist()
    cat_cols = dedup_df.select_dtypes(exclude="number").columns.tolist()
    return {
        "raw_rows": int(len(raw_df)),
        "duplicate_rows": int(raw_df.duplicated().sum()),
        "clean_rows": int(len(dedup_df)),
        "total_missing": int(missing_by_col.sum()),
        "missing_by_col": missing_by_col[missing_by_col > 0].to_dict(),
        "numerical_cols": num_cols,
        "categorical_cols": cat_cols,
    }


def load_deduplicated_dataset(path: Path = DATA_PATH) -> pd.DataFrame:
    """Load dataset and remove exact duplicate rows without imputing (prevents leakage)."""
    raw_df = load_raw_dataset(path)
    return raw_df.drop_duplicates().reset_index(drop=True)


def load_cleaned_dataset_for_eda(path: Path = DATA_PATH) -> pd.DataFrame:
    """Load deduplicated dataset with median imputation for exploratory/regression modules."""
    df = load_deduplicated_dataset(path)
    num_cols = df.select_dtypes(include="number").columns.tolist()
    for col in num_cols:
        if df[col].isna().any():
            df[col] = df[col].fillna(df[col].median())
    return df


def assign_performance_category(marks_series: pd.Series) -> pd.Series:
    """Map continuous Final_Marks into Low, Average, and High Performance categories."""
    return pd.cut(
        marks_series,
        bins=PERFORMANCE_BINS,
        labels=PERFORMANCE_LABELS,
        right=False,
    )
