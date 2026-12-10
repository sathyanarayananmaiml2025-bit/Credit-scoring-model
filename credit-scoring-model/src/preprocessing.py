"""Data loading, cleaning, feature engineering and the sklearn preprocessor."""
from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src import config


class DataError(Exception):
    """Raised when the dataset is missing or malformed."""


def load_data(path: Path = config.DATA_PATH) -> pd.DataFrame:
    """Load the CSV and validate that all required columns exist."""
    path = Path(path)
    if not path.exists():
        raise DataError(
            f"Dataset not found at '{path}'.\n"
            "Run `python -m src.data_generator` to create a synthetic dataset, or place the "
            "Kaggle 'credit_risk_dataset.csv' in the data/ folder."
        )
    try:
        df = pd.read_csv(path)
    except Exception as exc:  # pandas raises many different error types
        raise DataError(f"Could not read '{path}': {exc}") from exc

    if df.empty:
        raise DataError("The dataset is empty.")
    missing = [c for c in config.REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise DataError(f"Dataset is missing required columns: {missing}")
    return df


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Remove duplicates and impossible values (training-time cleaning only)."""
    df = df.copy()
    before = len(df)
    df = df.drop_duplicates()
    df = df[df["person_age"].between(18, 100)]
    df = df[(df["person_emp_length"].isna()) | (df["person_emp_length"].between(0, 60))]
    df = df[df["person_income"] > 0]
    df = df[df["loan_amnt"] > 0]
    df = df.dropna(subset=[config.TARGET])
    df[config.TARGET] = df[config.TARGET].astype(int)
    df = df.reset_index(drop=True)
    print(f"[clean_data] kept {len(df):,} of {before:,} rows")
    return df


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create additional predictive features. Safe for a single-row input too."""
    df = df.copy()
    income = df["person_income"].astype(float).clip(lower=1)
    age = df["person_age"].astype(float).clip(lower=18)
    emp = df["person_emp_length"].astype(float)
    rate = df["loan_int_rate"].astype(float)

    df["log_income"] = np.log1p(income)
    df["loan_to_income"] = df["loan_amnt"] / income
    df["interest_burden"] = df["loan_amnt"] * rate / 100.0 / income
    df["emp_to_age_ratio"] = emp / age
    df["cred_hist_to_age_ratio"] = df["cb_person_cred_hist_length"] / age
    df["income_per_emp_year"] = income / (emp + 1.0)
    df["age_group"] = pd.cut(
        age,
        bins=[0, 25, 35, 45, 55, 200],
        labels=["<=25", "26-35", "36-45", "46-55", "55+"],
    ).astype(str)
    return df


def build_preprocessor() -> ColumnTransformer:
    """Imputation + scaling for numbers, imputation + one-hot for categories."""
    numeric_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    categorical_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])
    return ColumnTransformer([
        ("num", numeric_pipe, config.NUMERIC_FEATURES),
        ("cat", categorical_pipe, config.CATEGORICAL_FEATURES),
    ])


def prepare_dataset(
    path: Path = config.DATA_PATH,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, pd.DataFrame]:
    """Load -> clean -> engineer -> stratified split.

    Returns X_train, X_test, y_train, y_test and the full engineered frame.
    """
    raw = load_data(path)
    clean = clean_data(raw)
    full = engineer_features(clean)
    X = full[config.NUMERIC_FEATURES + config.CATEGORICAL_FEATURES]
    y = full[config.TARGET]
    if y.nunique() < 2:
        raise DataError("Target column must contain both classes (0 and 1).")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=config.TEST_SIZE, stratify=y, random_state=config.RANDOM_STATE
    )
    return X_train, X_test, y_train, y_test, full
