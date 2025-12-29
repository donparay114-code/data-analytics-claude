"""
Data Cleaning Sub-Agent

Specialized agent for data preprocessing and cleaning, including:
- Missing value handling
- Outlier treatment
- Duplicate removal
- Data type conversion
- Text cleaning
- Data validation
"""

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
from scipy import stats

from .base import AnalysisResult, AnalysisStatus, BaseAnalyticsAgent


@dataclass
class CleaningReport:
    """Report of cleaning operations performed."""
    operation: str
    columns_affected: List[str]
    rows_before: int
    rows_after: int
    changes_made: int
    details: Dict[str, Any]

    def to_dict(self) -> dict:
        return {
            "operation": self.operation,
            "columns_affected": self.columns_affected,
            "rows_before": self.rows_before,
            "rows_after": self.rows_after,
            "changes_made": self.changes_made,
            "details": self.details
        }


class DataCleaningAgent(BaseAnalyticsAgent):
    """
    Agent specialized in data cleaning and preprocessing.

    Capabilities:
    - Handle missing values (imputation, removal)
    - Detect and treat outliers
    - Remove duplicates
    - Convert data types
    - Clean text data
    - Validate data integrity
    """

    def __init__(self):
        super().__init__(
            name="Data Cleaning Agent",
            description="Performs data cleaning and preprocessing"
        )
        self._cleaning_log: List[CleaningReport] = []

    def analyze(self, **kwargs) -> AnalysisResult:
        """Analyze data for cleaning requirements."""
        validation = self.validate_data()
        if validation.status == AnalysisStatus.ERROR:
            return validation

        try:
            issues = self._identify_issues()

            return AnalysisResult(
                status=AnalysisStatus.SUCCESS,
                message="Data cleaning analysis complete",
                data={
                    "issues": issues,
                    "recommendations": self._generate_recommendations(issues)
                },
                metadata=self._metadata,
                warnings=validation.warnings
            )
        except Exception as e:
            return AnalysisResult(
                status=AnalysisStatus.ERROR,
                message=f"Analysis failed: {str(e)}",
                errors=[str(e)]
            )

    def _identify_issues(self) -> Dict[str, Any]:
        """Identify data quality issues."""
        issues = {
            "missing_values": {},
            "duplicates": 0,
            "outliers": {},
            "type_issues": [],
            "constant_columns": [],
            "high_cardinality": []
        }

        # Missing values
        missing = self._data.isnull().sum()
        issues["missing_values"] = {
            col: {
                "count": int(missing[col]),
                "percentage": round(missing[col] / len(self._data) * 100, 2)
            }
            for col in missing.index if missing[col] > 0
        }

        # Duplicates
        issues["duplicates"] = int(self._data.duplicated().sum())

        # Outliers (for numeric columns)
        col_types = self.get_column_types()
        for col in col_types["numeric"]:
            series = self._data[col].dropna()
            if len(series) > 0:
                q1, q3 = series.quantile([0.25, 0.75])
                iqr = q3 - q1
                outlier_count = ((series < q1 - 1.5 * iqr) | (series > q3 + 1.5 * iqr)).sum()
                if outlier_count > 0:
                    issues["outliers"][col] = int(outlier_count)

        # Constant columns
        for col in self._data.columns:
            if self._data[col].nunique() <= 1:
                issues["constant_columns"].append(col)

        # High cardinality categorical
        for col in col_types["categorical"]:
            unique_ratio = self._data[col].nunique() / len(self._data)
            if unique_ratio > 0.5:
                issues["high_cardinality"].append({
                    "column": col,
                    "unique_ratio": round(unique_ratio, 2)
                })

        return issues

    def _generate_recommendations(self, issues: Dict) -> List[str]:
        """Generate cleaning recommendations based on issues."""
        recommendations = []

        if issues["missing_values"]:
            high_missing = [
                col for col, info in issues["missing_values"].items()
                if info["percentage"] > 50
            ]
            if high_missing:
                recommendations.append(
                    f"Consider dropping columns with >50% missing: {high_missing}"
                )
            recommendations.append("Impute remaining missing values")

        if issues["duplicates"] > 0:
            recommendations.append(
                f"Remove {issues['duplicates']} duplicate rows"
            )

        if issues["outliers"]:
            recommendations.append(
                f"Address outliers in: {list(issues['outliers'].keys())}"
            )

        if issues["constant_columns"]:
            recommendations.append(
                f"Remove constant columns: {issues['constant_columns']}"
            )

        return recommendations

    def get_cleaning_log(self) -> List[Dict]:
        """Get log of all cleaning operations performed."""
        return [report.to_dict() for report in self._cleaning_log]

    def handle_missing_values(
        self,
        strategy: str = "drop",
        columns: Optional[List[str]] = None,
        fill_value: Optional[Any] = None,
        method: Optional[str] = None
    ) -> CleaningReport:
        """
        Handle missing values in the dataset.

        Args:
            strategy: 'drop', 'fill', 'mean', 'median', 'mode', 'ffill', 'bfill'
            columns: Specific columns to handle (default: all)
            fill_value: Value to use with 'fill' strategy
            method: Fill method for 'ffill' or 'bfill'

        Returns:
            CleaningReport with operation details
        """
        rows_before = len(self._data)
        cols = columns or self._data.columns.tolist()
        changes = 0

        if strategy == "drop":
            # Drop rows with any missing values in specified columns
            self._data = self._data.dropna(subset=cols)
            changes = rows_before - len(self._data)

        elif strategy == "fill":
            if fill_value is None:
                raise ValueError("fill_value required for 'fill' strategy")
            for col in cols:
                missing_before = self._data[col].isnull().sum()
                self._data[col] = self._data[col].fillna(fill_value)
                changes += missing_before

        elif strategy in ["mean", "median", "mode"]:
            col_types = self.get_column_types()
            for col in cols:
                missing_before = self._data[col].isnull().sum()
                if col in col_types["numeric"]:
                    if strategy == "mean":
                        value = self._data[col].mean()
                    elif strategy == "median":
                        value = self._data[col].median()
                    else:  # mode
                        value = self._data[col].mode()[0] if len(self._data[col].mode()) > 0 else 0
                else:
                    # For non-numeric, always use mode
                    value = self._data[col].mode()[0] if len(self._data[col].mode()) > 0 else ""
                self._data[col] = self._data[col].fillna(value)
                changes += missing_before

        elif strategy in ["ffill", "bfill"]:
            for col in cols:
                missing_before = self._data[col].isnull().sum()
                self._data[col] = self._data[col].fillna(method=strategy)
                missing_after = self._data[col].isnull().sum()
                changes += missing_before - missing_after

        self._update_metadata()

        report = CleaningReport(
            operation=f"handle_missing_values ({strategy})",
            columns_affected=cols,
            rows_before=rows_before,
            rows_after=len(self._data),
            changes_made=changes,
            details={"strategy": strategy}
        )
        self._cleaning_log.append(report)

        return report

    def remove_duplicates(
        self,
        subset: Optional[List[str]] = None,
        keep: str = "first"
    ) -> CleaningReport:
        """
        Remove duplicate rows.

        Args:
            subset: Columns to consider for duplicates
            keep: 'first', 'last', or False to drop all duplicates

        Returns:
            CleaningReport with operation details
        """
        rows_before = len(self._data)
        duplicates = self._data.duplicated(subset=subset, keep=keep).sum()

        self._data = self._data.drop_duplicates(subset=subset, keep=keep)
        self._update_metadata()

        report = CleaningReport(
            operation="remove_duplicates",
            columns_affected=subset or self._data.columns.tolist(),
            rows_before=rows_before,
            rows_after=len(self._data),
            changes_made=duplicates,
            details={"subset": subset, "keep": keep}
        )
        self._cleaning_log.append(report)

        return report

    def handle_outliers(
        self,
        columns: Optional[List[str]] = None,
        method: str = "iqr",
        action: str = "clip",
        threshold: float = 1.5
    ) -> CleaningReport:
        """
        Handle outliers in numeric columns.

        Args:
            columns: Columns to process (default: all numeric)
            method: Detection method ('iqr', 'zscore')
            action: 'clip', 'remove', or 'nan'
            threshold: Threshold for detection (1.5 for IQR, 3 for zscore)

        Returns:
            CleaningReport with operation details
        """
        col_types = self.get_column_types()
        cols = columns or col_types["numeric"]
        rows_before = len(self._data)
        total_changes = 0
        details = {}

        for col in cols:
            if col not in self._data.columns:
                continue

            series = self._data[col]
            original_values = series.copy()

            if method == "iqr":
                q1, q3 = series.quantile([0.25, 0.75])
                iqr = q3 - q1
                lower = q1 - threshold * iqr
                upper = q3 + threshold * iqr
                outlier_mask = (series < lower) | (series > upper)

            elif method == "zscore":
                z_scores = np.abs(stats.zscore(series.dropna()))
                z_series = pd.Series(index=series.index, dtype=float)
                z_series.loc[series.notna()] = z_scores
                outlier_mask = z_series > threshold

            else:
                raise ValueError(f"Unknown method: {method}")

            outlier_count = outlier_mask.sum()

            if outlier_count > 0:
                if action == "clip":
                    if method == "iqr":
                        self._data[col] = series.clip(lower=lower, upper=upper)
                    else:
                        mean, std = series.mean(), series.std()
                        self._data[col] = series.clip(
                            lower=mean - threshold * std,
                            upper=mean + threshold * std
                        )

                elif action == "remove":
                    self._data = self._data[~outlier_mask]

                elif action == "nan":
                    self._data.loc[outlier_mask, col] = np.nan

                total_changes += outlier_count
                details[col] = {
                    "outliers_found": int(outlier_count),
                    "action": action
                }

        self._update_metadata()

        report = CleaningReport(
            operation=f"handle_outliers ({method}, {action})",
            columns_affected=cols,
            rows_before=rows_before,
            rows_after=len(self._data),
            changes_made=total_changes,
            details=details
        )
        self._cleaning_log.append(report)

        return report

    def convert_types(
        self,
        type_mapping: Dict[str, str]
    ) -> CleaningReport:
        """
        Convert column data types.

        Args:
            type_mapping: Dictionary of column -> target type
                Supported types: 'int', 'float', 'str', 'datetime', 'category', 'bool'

        Returns:
            CleaningReport with operation details
        """
        rows_before = len(self._data)
        changes = 0
        details = {}

        type_funcs = {
            "int": lambda x: pd.to_numeric(x, errors="coerce").astype("Int64"),
            "float": lambda x: pd.to_numeric(x, errors="coerce"),
            "str": lambda x: x.astype(str),
            "datetime": lambda x: pd.to_datetime(x, errors="coerce"),
            "category": lambda x: x.astype("category"),
            "bool": lambda x: x.astype(bool)
        }

        for col, target_type in type_mapping.items():
            if col not in self._data.columns:
                continue

            if target_type not in type_funcs:
                details[col] = {"error": f"Unknown type: {target_type}"}
                continue

            original_type = str(self._data[col].dtype)
            try:
                self._data[col] = type_funcs[target_type](self._data[col])
                new_type = str(self._data[col].dtype)
                if original_type != new_type:
                    changes += 1
                    details[col] = {
                        "from": original_type,
                        "to": new_type
                    }
            except Exception as e:
                details[col] = {"error": str(e)}

        self._update_metadata()

        report = CleaningReport(
            operation="convert_types",
            columns_affected=list(type_mapping.keys()),
            rows_before=rows_before,
            rows_after=len(self._data),
            changes_made=changes,
            details=details
        )
        self._cleaning_log.append(report)

        return report

    def clean_text(
        self,
        columns: List[str],
        operations: List[str]
    ) -> CleaningReport:
        """
        Clean text columns.

        Args:
            columns: Text columns to clean
            operations: List of operations to apply:
                - 'lowercase': Convert to lowercase
                - 'uppercase': Convert to uppercase
                - 'strip': Remove leading/trailing whitespace
                - 'remove_punctuation': Remove punctuation
                - 'remove_numbers': Remove numeric characters
                - 'remove_extra_spaces': Replace multiple spaces with single

        Returns:
            CleaningReport with operation details
        """
        import re

        rows_before = len(self._data)
        changes = 0

        for col in columns:
            if col not in self._data.columns:
                continue

            original = self._data[col].copy()

            for op in operations:
                if op == "lowercase":
                    self._data[col] = self._data[col].str.lower()
                elif op == "uppercase":
                    self._data[col] = self._data[col].str.upper()
                elif op == "strip":
                    self._data[col] = self._data[col].str.strip()
                elif op == "remove_punctuation":
                    self._data[col] = self._data[col].str.replace(
                        r"[^\w\s]", "", regex=True
                    )
                elif op == "remove_numbers":
                    self._data[col] = self._data[col].str.replace(
                        r"\d+", "", regex=True
                    )
                elif op == "remove_extra_spaces":
                    self._data[col] = self._data[col].str.replace(
                        r"\s+", " ", regex=True
                    )

            # Count changes
            changes += (original != self._data[col]).sum()

        self._update_metadata()

        report = CleaningReport(
            operation="clean_text",
            columns_affected=columns,
            rows_before=rows_before,
            rows_after=len(self._data),
            changes_made=changes,
            details={"operations": operations}
        )
        self._cleaning_log.append(report)

        return report

    def drop_columns(
        self,
        columns: List[str]
    ) -> CleaningReport:
        """
        Drop specified columns.

        Args:
            columns: List of column names to drop

        Returns:
            CleaningReport with operation details
        """
        existing = [c for c in columns if c in self._data.columns]
        self._data = self._data.drop(columns=existing)
        self._update_metadata()

        report = CleaningReport(
            operation="drop_columns",
            columns_affected=existing,
            rows_before=len(self._data),
            rows_after=len(self._data),
            changes_made=len(existing),
            details={"dropped": existing}
        )
        self._cleaning_log.append(report)

        return report

    def rename_columns(
        self,
        mapping: Dict[str, str]
    ) -> CleaningReport:
        """
        Rename columns.

        Args:
            mapping: Dictionary of old_name -> new_name

        Returns:
            CleaningReport with operation details
        """
        existing = {k: v for k, v in mapping.items() if k in self._data.columns}
        self._data = self._data.rename(columns=existing)
        self._update_metadata()

        report = CleaningReport(
            operation="rename_columns",
            columns_affected=list(existing.keys()),
            rows_before=len(self._data),
            rows_after=len(self._data),
            changes_made=len(existing),
            details={"renamed": existing}
        )
        self._cleaning_log.append(report)

        return report

    def filter_rows(
        self,
        condition: str
    ) -> CleaningReport:
        """
        Filter rows based on a condition.

        Args:
            condition: Pandas query string (e.g., "age > 18 and status == 'active'")

        Returns:
            CleaningReport with operation details
        """
        rows_before = len(self._data)
        self._data = self._data.query(condition)
        self._update_metadata()

        report = CleaningReport(
            operation="filter_rows",
            columns_affected=[],
            rows_before=rows_before,
            rows_after=len(self._data),
            changes_made=rows_before - len(self._data),
            details={"condition": condition}
        )
        self._cleaning_log.append(report)

        return report

    def standardize_values(
        self,
        column: str,
        mapping: Dict[str, str]
    ) -> CleaningReport:
        """
        Standardize values in a column using a mapping.

        Args:
            column: Column to standardize
            mapping: Dictionary of original -> standardized values

        Returns:
            CleaningReport with operation details
        """
        rows_before = len(self._data)
        original = self._data[column].copy()

        self._data[column] = self._data[column].replace(mapping)
        changes = (original != self._data[column]).sum()

        self._update_metadata()

        report = CleaningReport(
            operation="standardize_values",
            columns_affected=[column],
            rows_before=rows_before,
            rows_after=len(self._data),
            changes_made=changes,
            details={"column": column, "mapping": mapping}
        )
        self._cleaning_log.append(report)

        return report

    def auto_clean(
        self,
        drop_threshold: float = 0.5,
        remove_duplicates: bool = True,
        handle_outliers: bool = False
    ) -> List[CleaningReport]:
        """
        Automatically clean data with sensible defaults.

        Args:
            drop_threshold: Drop columns with more than this % missing
            remove_duplicates: Whether to remove duplicate rows
            handle_outliers: Whether to clip outliers

        Returns:
            List of CleaningReports for all operations
        """
        reports = []

        # Drop columns with too many missing values
        high_missing = [
            col for col in self._data.columns
            if self._data[col].isnull().mean() > drop_threshold
        ]
        if high_missing:
            reports.append(self.drop_columns(high_missing))

        # Remove constant columns
        constant = [
            col for col in self._data.columns
            if self._data[col].nunique() <= 1
        ]
        if constant:
            reports.append(self.drop_columns(constant))

        # Fill remaining missing values
        col_types = self.get_column_types()
        if col_types["numeric"]:
            reports.append(
                self.handle_missing_values("median", columns=col_types["numeric"])
            )
        if col_types["categorical"]:
            reports.append(
                self.handle_missing_values("mode", columns=col_types["categorical"])
            )

        # Remove duplicates
        if remove_duplicates:
            reports.append(self.remove_duplicates())

        # Handle outliers
        if handle_outliers and col_types["numeric"]:
            reports.append(
                self.handle_outliers(
                    columns=col_types["numeric"],
                    method="iqr",
                    action="clip"
                )
            )

        return reports
