"""
Data Utilities

Helper functions for data processing and transformation.
"""

from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import pandas as pd
import numpy as np


def detect_encoding(filepath: Union[str, Path], sample_size: int = 10000) -> str:
    """
    Detect file encoding.

    Args:
        filepath: Path to file
        sample_size: Number of bytes to sample

    Returns:
        Detected encoding string
    """
    try:
        import chardet

        with open(filepath, "rb") as f:
            raw = f.read(sample_size)
            result = chardet.detect(raw)
            return result.get("encoding", "utf-8")
    except ImportError:
        # Fallback if chardet not installed
        return "utf-8"


def infer_dtypes(
    df: pd.DataFrame,
    sample_size: int = 1000,
    date_threshold: float = 0.8
) -> Dict[str, str]:
    """
    Infer optimal data types for columns.

    Args:
        df: DataFrame to analyze
        sample_size: Number of rows to sample
        date_threshold: Min ratio of valid dates to infer datetime

    Returns:
        Dictionary of column -> suggested dtype
    """
    sample = df.head(sample_size) if len(df) > sample_size else df
    suggestions = {}

    for col in sample.columns:
        series = sample[col]

        # Skip if all null
        if series.isnull().all():
            suggestions[col] = "object"
            continue

        # Check for boolean
        unique = series.dropna().unique()
        if len(unique) <= 2:
            unique_lower = [str(v).lower() for v in unique]
            bool_values = {"true", "false", "yes", "no", "1", "0", "t", "f", "y", "n"}
            if set(unique_lower).issubset(bool_values):
                suggestions[col] = "bool"
                continue

        # Check for numeric
        if series.dtype == "object":
            try:
                pd.to_numeric(series.dropna())
                # Check if integers
                if series.dropna().apply(lambda x: float(x) == int(float(x))).all():
                    suggestions[col] = "int64"
                else:
                    suggestions[col] = "float64"
                continue
            except (ValueError, TypeError):
                pass

        # Check for datetime
        if series.dtype == "object":
            try:
                parsed = pd.to_datetime(series, errors="coerce")
                valid_ratio = parsed.notna().sum() / series.notna().sum()
                if valid_ratio >= date_threshold:
                    suggestions[col] = "datetime64[ns]"
                    continue
            except Exception:
                pass

        # Check for category (low cardinality string)
        if series.dtype == "object":
            unique_ratio = series.nunique() / len(series)
            if unique_ratio < 0.05:  # Less than 5% unique values
                suggestions[col] = "category"
            else:
                suggestions[col] = "object"
        else:
            suggestions[col] = str(series.dtype)

    return suggestions


def parse_dates_auto(
    df: pd.DataFrame,
    columns: Optional[List[str]] = None,
    infer: bool = True
) -> pd.DataFrame:
    """
    Automatically parse datetime columns.

    Args:
        df: DataFrame
        columns: Specific columns to parse
        infer: Infer date columns automatically

    Returns:
        DataFrame with parsed dates
    """
    df = df.copy()

    if columns:
        for col in columns:
            if col in df.columns:
                df[col] = pd.to_datetime(df[col], errors="coerce")
    elif infer:
        date_keywords = ["date", "time", "timestamp", "created", "updated", "modified"]

        for col in df.columns:
            col_lower = col.lower()
            is_date_name = any(kw in col_lower for kw in date_keywords)

            if is_date_name and df[col].dtype == "object":
                try:
                    parsed = pd.to_datetime(df[col], errors="coerce")
                    if parsed.notna().sum() / df[col].notna().sum() > 0.8:
                        df[col] = parsed
                except Exception:
                    pass

    return df


def optimize_dtypes(
    df: pd.DataFrame,
    include_objects: bool = False,
    verbose: bool = False
) -> pd.DataFrame:
    """
    Optimize DataFrame memory usage by downcasting types.

    Args:
        df: DataFrame to optimize
        include_objects: Convert object columns to category
        verbose: Print optimization details

    Returns:
        Optimized DataFrame
    """
    original_memory = df.memory_usage(deep=True).sum()
    df = df.copy()

    # Downcast integers
    for col in df.select_dtypes(include=["int"]).columns:
        df[col] = pd.to_numeric(df[col], downcast="integer")

    # Downcast floats
    for col in df.select_dtypes(include=["float"]).columns:
        df[col] = pd.to_numeric(df[col], downcast="float")

    # Convert low-cardinality objects to category
    if include_objects:
        for col in df.select_dtypes(include=["object"]).columns:
            unique_ratio = df[col].nunique() / len(df)
            if unique_ratio < 0.5:  # Less than 50% unique
                df[col] = df[col].astype("category")

    new_memory = df.memory_usage(deep=True).sum()

    if verbose:
        reduction = (1 - new_memory / original_memory) * 100
        print(f"Memory reduced from {original_memory/1024/1024:.2f}MB to "
              f"{new_memory/1024/1024:.2f}MB ({reduction:.1f}% reduction)")

    return df


def convert_units(
    series: pd.Series,
    from_unit: str,
    to_unit: str
) -> pd.Series:
    """
    Convert units in a series.

    Args:
        series: Numeric series
        from_unit: Source unit
        to_unit: Target unit

    Returns:
        Converted series

    Supported conversions:
    - Length: mm, cm, m, km, in, ft, mi
    - Weight: g, kg, lb, oz
    - Temperature: C, F, K
    - Time: s, min, h, d
    """
    conversions = {
        # Length to meters
        ("mm", "m"): 0.001,
        ("cm", "m"): 0.01,
        ("km", "m"): 1000,
        ("in", "m"): 0.0254,
        ("ft", "m"): 0.3048,
        ("mi", "m"): 1609.344,
        ("m", "m"): 1,

        # Weight to grams
        ("kg", "g"): 1000,
        ("lb", "g"): 453.592,
        ("oz", "g"): 28.3495,
        ("g", "g"): 1,

        # Time to seconds
        ("min", "s"): 60,
        ("h", "s"): 3600,
        ("d", "s"): 86400,
        ("s", "s"): 1,
    }

    # Temperature requires special handling
    if from_unit == "C" and to_unit == "F":
        return series * 9/5 + 32
    elif from_unit == "F" and to_unit == "C":
        return (series - 32) * 5/9
    elif from_unit == "C" and to_unit == "K":
        return series + 273.15
    elif from_unit == "K" and to_unit == "C":
        return series - 273.15
    elif from_unit == "F" and to_unit == "K":
        return (series - 32) * 5/9 + 273.15
    elif from_unit == "K" and to_unit == "F":
        return (series - 273.15) * 9/5 + 32

    # Handle other unit conversions
    # Convert from source to base unit
    base_units = {"m": "m", "g": "g", "s": "s"}

    # Find base unit for source
    base_unit = None
    for (src, tgt), _ in conversions.items():
        if from_unit == src:
            base_unit = tgt
            break

    if base_unit is None:
        raise ValueError(f"Unknown source unit: {from_unit}")

    # Convert to base unit
    if (from_unit, base_unit) in conversions:
        base_value = series * conversions[(from_unit, base_unit)]
    else:
        base_value = series

    # Convert from base unit to target
    if (to_unit, base_unit) in conversions:
        factor = conversions[(to_unit, base_unit)]
        return base_value / factor
    elif from_unit == to_unit:
        return series
    else:
        raise ValueError(f"Unknown target unit: {to_unit}")


def chunk_dataframe(
    df: pd.DataFrame,
    chunk_size: int
) -> List[pd.DataFrame]:
    """
    Split DataFrame into chunks.

    Args:
        df: DataFrame to split
        chunk_size: Number of rows per chunk

    Returns:
        List of DataFrame chunks
    """
    return [df.iloc[i:i + chunk_size] for i in range(0, len(df), chunk_size)]


def merge_with_report(
    left: pd.DataFrame,
    right: pd.DataFrame,
    on: Union[str, List[str]],
    how: str = "inner"
) -> Dict[str, Any]:
    """
    Merge DataFrames and report merge statistics.

    Args:
        left: Left DataFrame
        right: Right DataFrame
        on: Column(s) to merge on
        how: Merge type

    Returns:
        Dictionary with merged DataFrame and statistics
    """
    # Indicator to track merge
    merged = pd.merge(left, right, on=on, how=how, indicator=True)

    stats = {
        "left_rows": len(left),
        "right_rows": len(right),
        "result_rows": len(merged),
        "both": (merged["_merge"] == "both").sum(),
        "left_only": (merged["_merge"] == "left_only").sum(),
        "right_only": (merged["_merge"] == "right_only").sum(),
    }

    # Calculate match rates
    stats["left_match_rate"] = stats["both"] / len(left) if len(left) > 0 else 0
    stats["right_match_rate"] = stats["both"] / len(right) if len(right) > 0 else 0

    # Clean up indicator
    merged = merged.drop(columns=["_merge"])

    return {"data": merged, "stats": stats}
