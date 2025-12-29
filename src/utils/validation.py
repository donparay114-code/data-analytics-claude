"""
Data Validation Utilities

Functions for validating data quality and integrity.
"""

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Union

import pandas as pd
import numpy as np


@dataclass
class ValidationResult:
    """Result of a validation check."""
    passed: bool
    check_name: str
    message: str
    details: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "passed": self.passed,
            "check_name": self.check_name,
            "message": self.message,
            "details": self.details
        }


def validate_dataframe(
    df: pd.DataFrame,
    checks: Optional[List[Dict[str, Any]]] = None
) -> List[ValidationResult]:
    """
    Run multiple validation checks on a DataFrame.

    Args:
        df: DataFrame to validate
        checks: List of check specifications, each containing:
            - type: Check type
            - column: Column name (if applicable)
            - params: Additional parameters

    Returns:
        List of ValidationResult objects

    Example:
        checks = [
            {"type": "not_empty"},
            {"type": "no_duplicates"},
            {"type": "column_exists", "column": "id"},
            {"type": "no_nulls", "column": "id"},
            {"type": "unique", "column": "id"},
            {"type": "value_range", "column": "age", "params": {"min": 0, "max": 150}},
        ]
    """
    results = []

    if checks is None:
        # Default checks
        checks = [
            {"type": "not_empty"},
            {"type": "no_duplicates"},
        ]

    for check in checks:
        check_type = check.get("type")
        column = check.get("column")
        params = check.get("params", {})

        if check_type == "not_empty":
            result = _check_not_empty(df)
        elif check_type == "no_duplicates":
            result = _check_no_duplicates(df, column)
        elif check_type == "column_exists":
            result = _check_column_exists(df, column)
        elif check_type == "no_nulls":
            result = _check_no_nulls(df, column)
        elif check_type == "unique":
            result = _check_unique(df, column)
        elif check_type == "value_range":
            result = _check_value_range(df, column, **params)
        elif check_type == "dtype":
            result = _check_dtype(df, column, params.get("expected_dtype"))
        elif check_type == "regex":
            result = _check_regex(df, column, params.get("pattern"))
        elif check_type == "values_in":
            result = _check_values_in(df, column, params.get("allowed_values"))
        else:
            result = ValidationResult(
                passed=False,
                check_name=check_type,
                message=f"Unknown check type: {check_type}"
            )

        results.append(result)

    return results


def _check_not_empty(df: pd.DataFrame) -> ValidationResult:
    """Check if DataFrame is not empty."""
    passed = len(df) > 0
    return ValidationResult(
        passed=passed,
        check_name="not_empty",
        message="DataFrame is not empty" if passed else "DataFrame is empty",
        details={"row_count": len(df)}
    )


def _check_no_duplicates(
    df: pd.DataFrame,
    subset: Optional[Union[str, List[str]]] = None
) -> ValidationResult:
    """Check for duplicate rows."""
    duplicates = df.duplicated(subset=subset).sum()
    passed = duplicates == 0

    return ValidationResult(
        passed=passed,
        check_name="no_duplicates",
        message="No duplicate rows found" if passed else f"Found {duplicates} duplicate rows",
        details={
            "duplicate_count": int(duplicates),
            "subset": subset
        }
    )


def _check_column_exists(
    df: pd.DataFrame,
    column: str
) -> ValidationResult:
    """Check if column exists."""
    passed = column in df.columns

    return ValidationResult(
        passed=passed,
        check_name="column_exists",
        message=f"Column '{column}' exists" if passed else f"Column '{column}' not found",
        details={
            "column": column,
            "available_columns": list(df.columns)
        }
    )


def _check_no_nulls(
    df: pd.DataFrame,
    column: str
) -> ValidationResult:
    """Check for null values in a column."""
    if column not in df.columns:
        return ValidationResult(
            passed=False,
            check_name="no_nulls",
            message=f"Column '{column}' not found"
        )

    null_count = df[column].isnull().sum()
    passed = null_count == 0

    return ValidationResult(
        passed=passed,
        check_name="no_nulls",
        message=f"No null values in '{column}'" if passed else f"Found {null_count} null values in '{column}'",
        details={
            "column": column,
            "null_count": int(null_count),
            "null_percentage": float(null_count / len(df) * 100)
        }
    )


def _check_unique(
    df: pd.DataFrame,
    column: str
) -> ValidationResult:
    """Check if values in a column are unique."""
    if column not in df.columns:
        return ValidationResult(
            passed=False,
            check_name="unique",
            message=f"Column '{column}' not found"
        )

    duplicates = df[column].duplicated().sum()
    passed = duplicates == 0

    return ValidationResult(
        passed=passed,
        check_name="unique",
        message=f"All values in '{column}' are unique" if passed else f"Found {duplicates} duplicate values in '{column}'",
        details={
            "column": column,
            "duplicate_count": int(duplicates),
            "unique_count": int(df[column].nunique())
        }
    )


def _check_value_range(
    df: pd.DataFrame,
    column: str,
    min_value: Optional[float] = None,
    max_value: Optional[float] = None
) -> ValidationResult:
    """Check if values are within a range."""
    if column not in df.columns:
        return ValidationResult(
            passed=False,
            check_name="value_range",
            message=f"Column '{column}' not found"
        )

    series = df[column].dropna()
    violations = 0

    if min_value is not None:
        violations += (series < min_value).sum()
    if max_value is not None:
        violations += (series > max_value).sum()

    passed = violations == 0

    return ValidationResult(
        passed=passed,
        check_name="value_range",
        message=f"All values in range" if passed else f"Found {violations} values outside range",
        details={
            "column": column,
            "min_allowed": min_value,
            "max_allowed": max_value,
            "actual_min": float(series.min()) if len(series) > 0 else None,
            "actual_max": float(series.max()) if len(series) > 0 else None,
            "violations": int(violations)
        }
    )


def _check_dtype(
    df: pd.DataFrame,
    column: str,
    expected_dtype: str
) -> ValidationResult:
    """Check column data type."""
    if column not in df.columns:
        return ValidationResult(
            passed=False,
            check_name="dtype",
            message=f"Column '{column}' not found"
        )

    actual_dtype = str(df[column].dtype)
    passed = expected_dtype in actual_dtype

    return ValidationResult(
        passed=passed,
        check_name="dtype",
        message=f"Column '{column}' has expected dtype" if passed else f"Expected {expected_dtype}, got {actual_dtype}",
        details={
            "column": column,
            "expected_dtype": expected_dtype,
            "actual_dtype": actual_dtype
        }
    )


def _check_regex(
    df: pd.DataFrame,
    column: str,
    pattern: str
) -> ValidationResult:
    """Check if values match a regex pattern."""
    if column not in df.columns:
        return ValidationResult(
            passed=False,
            check_name="regex",
            message=f"Column '{column}' not found"
        )

    matches = df[column].astype(str).str.match(pattern)
    non_matches = (~matches).sum()
    passed = non_matches == 0

    return ValidationResult(
        passed=passed,
        check_name="regex",
        message=f"All values match pattern" if passed else f"Found {non_matches} values not matching pattern",
        details={
            "column": column,
            "pattern": pattern,
            "non_matches": int(non_matches)
        }
    )


def _check_values_in(
    df: pd.DataFrame,
    column: str,
    allowed_values: List[Any]
) -> ValidationResult:
    """Check if values are in an allowed set."""
    if column not in df.columns:
        return ValidationResult(
            passed=False,
            check_name="values_in",
            message=f"Column '{column}' not found"
        )

    invalid = ~df[column].isin(allowed_values)
    invalid_count = invalid.sum()
    passed = invalid_count == 0

    return ValidationResult(
        passed=passed,
        check_name="values_in",
        message=f"All values are valid" if passed else f"Found {invalid_count} invalid values",
        details={
            "column": column,
            "allowed_values": allowed_values,
            "invalid_count": int(invalid_count),
            "invalid_values": df[column][invalid].unique().tolist()[:10] if invalid_count > 0 else []
        }
    )


def validate_column_types(
    df: pd.DataFrame,
    expected_types: Dict[str, str]
) -> List[ValidationResult]:
    """
    Validate multiple column types at once.

    Args:
        df: DataFrame to validate
        expected_types: Dict of column -> expected dtype

    Returns:
        List of ValidationResult
    """
    results = []
    for column, dtype in expected_types.items():
        results.append(_check_dtype(df, column, dtype))
    return results


def validate_value_ranges(
    df: pd.DataFrame,
    ranges: Dict[str, Dict[str, float]]
) -> List[ValidationResult]:
    """
    Validate multiple column value ranges.

    Args:
        df: DataFrame to validate
        ranges: Dict of column -> {"min": value, "max": value}

    Returns:
        List of ValidationResult
    """
    results = []
    for column, range_spec in ranges.items():
        results.append(_check_value_range(
            df, column,
            min_value=range_spec.get("min"),
            max_value=range_spec.get("max")
        ))
    return results


def check_data_quality(
    df: pd.DataFrame
) -> Dict[str, Any]:
    """
    Comprehensive data quality check.

    Args:
        df: DataFrame to check

    Returns:
        Dictionary with quality metrics and issues
    """
    issues = []
    metrics = {
        "rows": len(df),
        "columns": len(df.columns),
        "total_cells": df.size,
    }

    # Completeness
    missing_total = df.isnull().sum().sum()
    metrics["missing_cells"] = int(missing_total)
    metrics["completeness"] = round((1 - missing_total / df.size) * 100, 2)

    if metrics["completeness"] < 90:
        issues.append({
            "type": "completeness",
            "severity": "high" if metrics["completeness"] < 70 else "medium",
            "message": f"Data completeness is {metrics['completeness']}%"
        })

    # Uniqueness (duplicates)
    duplicates = df.duplicated().sum()
    metrics["duplicates"] = int(duplicates)
    metrics["uniqueness"] = round((1 - duplicates / len(df)) * 100, 2)

    if duplicates > 0:
        issues.append({
            "type": "uniqueness",
            "severity": "medium",
            "message": f"Found {duplicates} duplicate rows"
        })

    # Column-level issues
    column_issues = []
    for col in df.columns:
        col_issues = {}

        # Missing values
        missing = df[col].isnull().sum()
        if missing > len(df) * 0.5:
            col_issues["high_missing"] = int(missing)

        # Constant values
        if df[col].nunique() <= 1:
            col_issues["constant"] = True

        # High cardinality
        if df[col].dtype == "object":
            unique_ratio = df[col].nunique() / len(df)
            if unique_ratio > 0.95:
                col_issues["high_cardinality"] = round(unique_ratio, 2)

        if col_issues:
            column_issues.append({"column": col, **col_issues})

    if column_issues:
        issues.append({
            "type": "column_quality",
            "severity": "medium",
            "details": column_issues
        })

    return {
        "metrics": metrics,
        "issues": issues,
        "quality_score": _calculate_quality_score(metrics, issues)
    }


def _calculate_quality_score(
    metrics: Dict[str, Any],
    issues: List[Dict]
) -> float:
    """Calculate overall quality score (0-100)."""
    score = 100.0

    # Deduct for completeness
    if metrics["completeness"] < 100:
        score -= (100 - metrics["completeness"]) * 0.5

    # Deduct for duplicates
    if metrics["duplicates"] > 0:
        duplicate_rate = metrics["duplicates"] / metrics["rows"]
        score -= duplicate_rate * 20

    # Deduct for issues
    for issue in issues:
        if issue["severity"] == "high":
            score -= 10
        elif issue["severity"] == "medium":
            score -= 5

    return max(0, round(score, 1))
