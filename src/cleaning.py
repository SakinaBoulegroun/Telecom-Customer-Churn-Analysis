"""Row-wise cleaning for the raw Telco export.

Used by both ``01_data_cleaning`` (to build ``clean_dataset.csv``) and
``05_churn_prediction`` (so the same logic runs at serve time too).
"""

import re

import numpy as np
import pandas as pd


# Special column renames
SPECIAL_RENAMES = {"Churn": "churned"}


def to_snake_case(name: str) -> str:
    """Convert a column name to snake_case."""
    name = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", "_", name)
    name = re.sub(r"(?<=[A-Z])(?=[A-Z][a-z])", "_", name)
    return name.lower()


def rename_map(columns) -> dict:
    """Build a mapping from raw column names to standardized names."""
    return {
        col: SPECIAL_RENAMES.get(col, to_snake_case(col))
        for col in columns
    }


# Columns where "No internet service" represents a missing value.
NEEDS_INTERNET_COLS = [
    "online_security",
    "online_backup",
    "device_protection",
    "tech_support",
    "streaming_tv",
    "streaming_movies",
]


# Binary columns encoded as 1/0.
YES_NO_COLS = [
    "partner",
    "dependents",
    "phone_service",
    "paperless_billing",
    "churned",
] + NEEDS_INTERNET_COLS + ["multiple_lines"]


def clean_raw(df: pd.DataFrame) -> pd.DataFrame:
    """Clean the raw export while preserving unknown values as NaN."""
    df = df.rename(columns=rename_map(df.columns)).copy()

    # Convert total charges to numeric, coercing invalid values to NaN.
    df["total_charges"] = pd.to_numeric(
        df["total_charges"],
        errors="coerce",
    )

    # Treat service-related "No service" values as missing.
    df[NEEDS_INTERNET_COLS] = df[NEEDS_INTERNET_COLS].replace(
        "No internet service",
        np.nan,
    )
    df["multiple_lines"] = df["multiple_lines"].replace(
        "No phone service",
        np.nan,
    )

    # Encode Yes/No columns as nullable integers.
    for col in YES_NO_COLS:
        df[col] = df[col].map({"Yes": 1, "No": 0}).astype("Int8")

    # Ensure senior citizen is stored as a nullable integer.
    df["senior_citizen"] = df["senior_citizen"].astype("Int8")

    # Create a derived feature identifying new customers.
    df["is_new_customer"] = (df["tenure"] == 0).astype("Int8")

    return df