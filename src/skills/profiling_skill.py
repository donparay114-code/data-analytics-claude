"""
Profiling Skill

Quick data profiling capabilities.
"""

from typing import Any, Dict, List, Optional, Union

import numpy as np
import pandas as pd

from .base_skill import BaseSkill, SkillResult


class ProfilingSkill(BaseSkill):
    """
    Skill for quick data profiling.

    Operations:
    - Generate quick profile
    - Detailed column analysis
    - Data quality scores
    - Summary reports
    """

    def __init__(self):
        super().__init__(
            name="Profiling Skill",
            description="Quick data profiling and quality assessment"
        )

    def execute(
        self,
        operation: str,
        **kwargs
    ) -> SkillResult:
        """Execute a profiling operation."""
        operations = {
            "quick_profile": self.quick_profile,
            "column_profile": self.column_profile,
            "quality_score": self.quality_score,
            "summary": self.summary,
            "compare": self.compare_datasets,
        }

        if operation not in operations:
            return SkillResult(
                success=False,
                message=f"Unknown operation: {operation}",
                error=f"Available operations: {list(operations.keys())}"
            )

        try:
            return operations[operation](**kwargs)
        except Exception as e:
            return SkillResult(
                success=False,
                message=f"Operation '{operation}' failed",
                error=str(e)
            )

    def quick_profile(
        self,
        df: pd.DataFrame
    ) -> SkillResult:
        """
        Generate a quick profile of a DataFrame.

        Args:
            df: DataFrame to profile

        Returns:
            SkillResult with profile data
        """
        profile = {
            "shape": {"rows": len(df), "columns": len(df.columns)},
            "memory_mb": round(df.memory_usage(deep=True).sum() / 1024 / 1024, 2),
            "columns": {},
            "overall": {
                "total_missing": int(df.isnull().sum().sum()),
                "missing_percentage": round(df.isnull().mean().mean() * 100, 2),
                "duplicates": int(df.duplicated().sum()),
            }
        }

        for col in df.columns:
            series = df[col]
            col_profile = {
                "dtype": str(series.dtype),
                "missing": int(series.isnull().sum()),
                "missing_pct": round(series.isnull().mean() * 100, 2),
                "unique": int(series.nunique()),
                "unique_pct": round(series.nunique() / len(series) * 100, 2),
            }

            # Numeric columns
            if np.issubdtype(series.dtype, np.number):
                clean = series.dropna()
                if len(clean) > 0:
                    col_profile.update({
                        "mean": round(float(clean.mean()), 4),
                        "std": round(float(clean.std()), 4),
                        "min": float(clean.min()),
                        "max": float(clean.max()),
                        "median": float(clean.median()),
                    })

            # Categorical/string columns
            elif series.dtype == "object":
                value_counts = series.value_counts()
                if len(value_counts) > 0:
                    col_profile["top_value"] = str(value_counts.index[0])
                    col_profile["top_count"] = int(value_counts.iloc[0])

            profile["columns"][col] = col_profile

        return SkillResult(
            success=True,
            message=f"Profiled {len(df)} rows x {len(df.columns)} columns",
            data=profile,
            metadata={"rows": len(df), "columns": len(df.columns)}
        )

    def column_profile(
        self,
        df: pd.DataFrame,
        column: str
    ) -> SkillResult:
        """
        Generate detailed profile for a single column.

        Args:
            df: DataFrame
            column: Column name to profile

        Returns:
            SkillResult with column profile
        """
        if column not in df.columns:
            return SkillResult(
                success=False,
                message=f"Column '{column}' not found",
                error=f"Available columns: {list(df.columns)}"
            )

        series = df[column]
        profile = {
            "name": column,
            "dtype": str(series.dtype),
            "count": len(series),
            "missing": int(series.isnull().sum()),
            "missing_pct": round(series.isnull().mean() * 100, 2),
            "unique": int(series.nunique()),
            "unique_pct": round(series.nunique() / len(series) * 100, 2),
            "memory_bytes": int(series.memory_usage(deep=True)),
        }

        # Numeric analysis
        if np.issubdtype(series.dtype, np.number):
            clean = series.dropna()
            if len(clean) > 0:
                profile["numeric"] = {
                    "mean": round(float(clean.mean()), 4),
                    "std": round(float(clean.std()), 4),
                    "min": float(clean.min()),
                    "25%": float(clean.quantile(0.25)),
                    "50%": float(clean.median()),
                    "75%": float(clean.quantile(0.75)),
                    "max": float(clean.max()),
                    "range": float(clean.max() - clean.min()),
                    "iqr": float(clean.quantile(0.75) - clean.quantile(0.25)),
                    "skewness": round(float(clean.skew()), 4),
                    "zeros": int((clean == 0).sum()),
                    "negatives": int((clean < 0).sum()),
                }

                # Histogram bins
                hist, edges = np.histogram(clean, bins=10)
                profile["histogram"] = {
                    "counts": hist.tolist(),
                    "edges": [round(e, 4) for e in edges.tolist()]
                }

        # Categorical analysis
        elif series.dtype == "object" or series.dtype.name == "category":
            value_counts = series.value_counts()
            profile["categorical"] = {
                "top_values": value_counts.head(10).to_dict(),
                "bottom_values": value_counts.tail(5).to_dict(),
                "mode": str(value_counts.index[0]) if len(value_counts) > 0 else None,
                "mode_frequency": int(value_counts.iloc[0]) if len(value_counts) > 0 else 0,
            }

            # String length analysis
            str_lengths = series.dropna().astype(str).str.len()
            if len(str_lengths) > 0:
                profile["string_lengths"] = {
                    "min": int(str_lengths.min()),
                    "max": int(str_lengths.max()),
                    "mean": round(float(str_lengths.mean()), 2),
                }

        # Datetime analysis
        elif np.issubdtype(series.dtype, np.datetime64):
            clean = series.dropna()
            if len(clean) > 0:
                profile["datetime"] = {
                    "min": str(clean.min()),
                    "max": str(clean.max()),
                    "range_days": (clean.max() - clean.min()).days,
                }

        return SkillResult(
            success=True,
            message=f"Detailed profile for '{column}'",
            data=profile
        )

    def quality_score(
        self,
        df: pd.DataFrame
    ) -> SkillResult:
        """
        Calculate data quality scores.

        Args:
            df: DataFrame to assess

        Returns:
            SkillResult with quality scores
        """
        scores = {}

        # Completeness (% of non-null values)
        completeness = (1 - df.isnull().mean().mean()) * 100
        scores["completeness"] = round(completeness, 2)

        # Uniqueness (% unique values on average)
        uniqueness = df.nunique().mean() / len(df) * 100 if len(df) > 0 else 0
        scores["uniqueness"] = round(min(uniqueness * 10, 100), 2)  # Scale it

        # Validity (no constant columns, reasonable cardinality)
        constant_cols = sum(1 for col in df.columns if df[col].nunique() <= 1)
        validity = (1 - constant_cols / len(df.columns)) * 100 if len(df.columns) > 0 else 0
        scores["validity"] = round(validity, 2)

        # Consistency (no duplicates)
        duplicate_rate = df.duplicated().mean()
        consistency = (1 - duplicate_rate) * 100
        scores["consistency"] = round(consistency, 2)

        # Overall score (weighted average)
        overall = (
            scores["completeness"] * 0.4 +
            scores["uniqueness"] * 0.2 +
            scores["validity"] * 0.2 +
            scores["consistency"] * 0.2
        )
        scores["overall"] = round(overall, 2)

        # Grade
        if overall >= 90:
            grade = "A"
        elif overall >= 80:
            grade = "B"
        elif overall >= 70:
            grade = "C"
        elif overall >= 60:
            grade = "D"
        else:
            grade = "F"
        scores["grade"] = grade

        # Issues
        issues = []
        if scores["completeness"] < 90:
            issues.append("High missing value rate")
        if constant_cols > 0:
            issues.append(f"{constant_cols} constant column(s)")
        if duplicate_rate > 0.01:
            issues.append(f"{round(duplicate_rate * 100, 1)}% duplicate rows")
        scores["issues"] = issues

        return SkillResult(
            success=True,
            message=f"Quality grade: {grade} ({overall:.1f}/100)",
            data=scores
        )

    def summary(
        self,
        df: pd.DataFrame,
        format: str = "text"
    ) -> SkillResult:
        """
        Generate a human-readable summary.

        Args:
            df: DataFrame to summarize
            format: Output format ('text', 'markdown', 'dict')

        Returns:
            SkillResult with summary
        """
        # Gather stats
        n_rows, n_cols = df.shape
        memory_mb = df.memory_usage(deep=True).sum() / 1024 / 1024
        missing_total = df.isnull().sum().sum()
        missing_pct = df.isnull().mean().mean() * 100
        duplicates = df.duplicated().sum()

        # Column types
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        categorical_cols = df.select_dtypes(include=["object", "category"]).columns.tolist()
        datetime_cols = df.select_dtypes(include=["datetime64"]).columns.tolist()

        if format == "text":
            summary = f"""
Dataset Summary
===============
Rows: {n_rows:,}
Columns: {n_cols}
Memory: {memory_mb:.2f} MB

Column Types:
- Numeric: {len(numeric_cols)}
- Categorical: {len(categorical_cols)}
- Datetime: {len(datetime_cols)}

Data Quality:
- Missing values: {missing_total:,} ({missing_pct:.1f}%)
- Duplicate rows: {duplicates:,}
"""
        elif format == "markdown":
            summary = f"""
## Dataset Summary

| Metric | Value |
|--------|-------|
| Rows | {n_rows:,} |
| Columns | {n_cols} |
| Memory | {memory_mb:.2f} MB |
| Missing Values | {missing_total:,} ({missing_pct:.1f}%) |
| Duplicates | {duplicates:,} |

### Column Types
- **Numeric**: {len(numeric_cols)}
- **Categorical**: {len(categorical_cols)}
- **Datetime**: {len(datetime_cols)}
"""
        else:
            summary = {
                "rows": n_rows,
                "columns": n_cols,
                "memory_mb": round(memory_mb, 2),
                "missing_total": missing_total,
                "missing_pct": round(missing_pct, 2),
                "duplicates": duplicates,
                "column_types": {
                    "numeric": len(numeric_cols),
                    "categorical": len(categorical_cols),
                    "datetime": len(datetime_cols)
                }
            }

        return SkillResult(
            success=True,
            message="Summary generated",
            data=summary
        )

    def compare_datasets(
        self,
        df1: pd.DataFrame,
        df2: pd.DataFrame,
        df1_name: str = "Dataset 1",
        df2_name: str = "Dataset 2"
    ) -> SkillResult:
        """
        Compare two datasets.

        Args:
            df1: First DataFrame
            df2: Second DataFrame
            df1_name: Name for first dataset
            df2_name: Name for second dataset

        Returns:
            SkillResult with comparison
        """
        comparison = {
            "shape": {
                df1_name: {"rows": len(df1), "columns": len(df1.columns)},
                df2_name: {"rows": len(df2), "columns": len(df2.columns)},
            },
            "columns": {
                "common": list(set(df1.columns) & set(df2.columns)),
                f"only_in_{df1_name}": list(set(df1.columns) - set(df2.columns)),
                f"only_in_{df2_name}": list(set(df2.columns) - set(df1.columns)),
            },
            "dtypes_match": {},
            "statistics": {}
        }

        # Compare dtypes for common columns
        for col in comparison["columns"]["common"]:
            dt1, dt2 = str(df1[col].dtype), str(df2[col].dtype)
            comparison["dtypes_match"][col] = {
                df1_name: dt1,
                df2_name: dt2,
                "match": dt1 == dt2
            }

            # Compare statistics for numeric columns
            if np.issubdtype(df1[col].dtype, np.number) and np.issubdtype(df2[col].dtype, np.number):
                comparison["statistics"][col] = {
                    df1_name: {
                        "mean": round(float(df1[col].mean()), 4),
                        "std": round(float(df1[col].std()), 4),
                    },
                    df2_name: {
                        "mean": round(float(df2[col].mean()), 4),
                        "std": round(float(df2[col].std()), 4),
                    }
                }

        return SkillResult(
            success=True,
            message=f"Compared {df1_name} and {df2_name}",
            data=comparison
        )
