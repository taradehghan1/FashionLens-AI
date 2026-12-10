"""
data_loader.py
--------------
Loading, validating and cleaning CSV datasets.

The loader recognises two dataset types:
* "sales"   - product sales data (needs at least a category column plus a
              numeric measure such as units_sold or revenue)
* "reviews" - customer reviews (needs a review text column and/or a rating)

Column names are standardised to snake_case so that, for example, the real
Kaggle column "Review Text" becomes "review_text".
"""

from __future__ import annotations

import io
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import IO, Union

import pandas as pd

import config

CsvSource = Union[str, Path, IO[bytes], IO[str]]

# Map frequent alternative column names to our standard names.
COLUMN_ALIASES = {
    "quantity": "units_sold",
    "units": "units_sold",
    "qty": "units_sold",
    "sales": "revenue",
    "total_sales": "revenue",
    "colour": "color",
    "product_category": "category",
    "rating": "rating",
    "avg_rating": "rating",
    "customer_rating": "rating",
    "review": "review_text",
    "review_text": "review_text",
    "order_date": "date",
    "month": "date",
}


@dataclass
class DataQualityReport:
    """Summary of what happened while loading and cleaning a dataset."""

    rows_loaded: int = 0
    rows_after_cleaning: int = 0
    duplicates_removed: int = 0
    missing_values: dict[str, int] = field(default_factory=dict)
    dataset_type: str = "unknown"
    warnings: list[str] = field(default_factory=list)


def standardise_column_name(name: str) -> str:
    """'Review Text' -> 'review_text', 'Units Sold (#)' -> 'units_sold'."""
    name = re.sub(r"[^0-9a-zA-Z]+", "_", str(name).strip()).strip("_").lower()
    return COLUMN_ALIASES.get(name, name)


def read_csv(source: CsvSource) -> pd.DataFrame:
    """Read a CSV from a path or an uploaded file object, trying common encodings."""
    if isinstance(source, (str, Path)):
        path = Path(source)
        if not path.exists():
            raise FileNotFoundError(f"File not found: {path}")
        if path.suffix.lower() != ".csv":
            raise ValueError("Only .csv files are supported.")
        raw = path.read_bytes()
    else:
        raw = source.read()
        if isinstance(raw, str):
            raw = raw.encode("utf-8")
    if not raw:
        raise ValueError("The uploaded file is empty.")
    if len(raw) > config.MAX_UPLOAD_MB * 1024 * 1024:
        raise ValueError(f"File is larger than {config.MAX_UPLOAD_MB} MB.")

    for encoding in ("utf-8", "utf-8-sig", "latin-1"):
        try:
            return pd.read_csv(io.BytesIO(raw), encoding=encoding)
        except UnicodeDecodeError:
            continue
        except pd.errors.EmptyDataError as exc:
            raise ValueError("The CSV file contains no data.") from exc
        except pd.errors.ParserError as exc:
            raise ValueError(f"The file could not be parsed as CSV: {exc}") from exc
    raise ValueError("Could not decode the file. Please save it as UTF-8 CSV.")


def detect_dataset_type(df: pd.DataFrame) -> str:
    """Guess whether a (standardised) dataframe holds sales or review data."""
    cols = set(df.columns)
    if "review_text" in cols:
        return "reviews"
    if "category" in cols and cols & {"units_sold", "revenue"}:
        return "sales"
    if "rating" in cols and cols & {"class_name", "department_name"}:
        return "reviews"
    return "unknown"


def clean_dataframe(df: pd.DataFrame) -> tuple[pd.DataFrame, DataQualityReport]:
    """Standardise columns, remove duplicates, fix types and report issues."""
    report = DataQualityReport(rows_loaded=len(df))
    if df.empty:
        report.warnings.append("Dataset is empty.")
        return df, report

    df = df.copy()
    df.columns = [standardise_column_name(c) for c in df.columns]
    # Drop pandas index columns that were saved by mistake ("Unnamed: 0").
    df = df.loc[:, ~df.columns.str.startswith("unnamed")]
    df = df.loc[:, ~df.columns.duplicated()]

    # Trim whitespace in text columns and give categories a consistent case.
    for col in df.select_dtypes(include=["object", "string"]).columns:
        df[col] = df[col].astype("string").str.strip()
    for col in ("category", "style", "color", "season", "class_name", "department_name", "division_name"):
        if col in df.columns:
            df[col] = df[col].str.title()

    # Numeric columns: convert, turn impossible values into missing values.
    for col in ("price", "units_sold", "revenue", "rating"):
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
            invalid = df[col] < 0
            if invalid.any():
                report.warnings.append(f"{int(invalid.sum())} negative values in '{col}' set to missing.")
                df.loc[invalid, col] = pd.NA
    if "rating" in df.columns:
        out_of_range = df["rating"] > 5
        if out_of_range.any():
            report.warnings.append(f"{int(out_of_range.sum())} ratings above 5 set to missing.")
            df.loc[out_of_range, "rating"] = pd.NA

    if "date" in df.columns:
        df["date"] = pd.to_datetime(df["date"], errors="coerce")
        bad_dates = int(df["date"].isna().sum())
        if bad_dates:
            report.warnings.append(f"{bad_dates} rows have missing or invalid dates.")

    # Revenue can be derived when it is missing but price and units exist.
    if "revenue" not in df.columns and {"price", "units_sold"} <= set(df.columns):
        df["revenue"] = df["price"] * df["units_sold"]
        report.warnings.append("'revenue' was calculated as price x units_sold.")

    before = len(df)
    df = df.drop_duplicates().reset_index(drop=True)
    report.duplicates_removed = before - len(df)

    if "review_text" in df.columns:
        empty_text = df["review_text"].isna() | (df["review_text"].str.len() == 0)
        report.warnings.append(f"{int(empty_text.sum())} reviews have no text (kept for rating statistics).")

    report.missing_values = {c: int(n) for c, n in df.isna().sum().items() if n > 0}
    report.rows_after_cleaning = len(df)
    report.dataset_type = detect_dataset_type(df)
    if report.dataset_type == "unknown":
        report.warnings.append(
            "Dataset type not recognised. Sales data needs 'category' and 'units_sold' or 'revenue'; "
            "review data needs 'review_text' or 'rating'."
        )
    return df, report


def load_dataset(source: CsvSource) -> tuple[pd.DataFrame, DataQualityReport]:
    """Read and clean a CSV in one step."""
    return clean_dataframe(read_csv(source))


def default_reviews_path() -> Path:
    """Prefer the real Kaggle dataset when the user has downloaded it."""
    return config.REAL_REVIEWS_FILE if config.REAL_REVIEWS_FILE.exists() else config.SAMPLE_REVIEWS_FILE


def is_synthetic(df: pd.DataFrame) -> bool:
    """True if the dataframe is (or contains) the generated demo data."""
    if "data_origin" in df.columns and (df["data_origin"] == "SYNTHETIC_DEMO").any():
        return True
    return "brand" in df.columns and (df["brand"] == "FashionLens Demo Brand").any()
