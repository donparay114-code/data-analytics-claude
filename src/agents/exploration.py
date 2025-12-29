"""
Data Exploration Sub-Agent

Specialized agent for exploratory data analysis (EDA), including:
- Dataset profiling and summary statistics
- Data quality assessment
- Distribution analysis
- Correlation analysis
- Outlier detection
"""

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
from scipy import stats

from .base import AnalysisResult, AnalysisStatus, BaseAnalyticsAgent


@dataclass
class DataProfile:
    """Comprehensive data profile for a column."""
    name: str
    dtype: str
    count: int
    missing: int
    missing_pct: float
    unique: int
    unique_pct: float
    memory_usage: int
    # Numeric-specific
    mean: Optional[float] = None
    std: Optional[float] = None
    min: Optional[float] = None
    max: Optional[float] = None
    median: Optional[float] = None
    q1: Optional[float] = None
    q3: Optional[float] = None
    skewness: Optional[float] = None
    kurtosis: Optional[float] = None
    # Categorical-specific
    top_value: Optional[str] = None
    top_freq: Optional[int] = None
    categories: Optional[List[str]] = None

    def to_dict(self) -> dict:
        """Convert profile to dictionary."""
        return {k: v for k, v in self.__dict__.items() if v is not None}


class DataExplorationAgent(BaseAnalyticsAgent):
    """
    Agent specialized in exploratory data analysis.

    Capabilities:
    - Generate comprehensive data profiles
    - Calculate summary statistics
    - Analyze distributions and correlations
    - Detect outliers and anomalies
    - Assess data quality
    """

    def __init__(self):
        super().__init__(
            name="Data Exploration Agent",
            description="Performs exploratory data analysis and data profiling"
        )

    def analyze(self, **kwargs) -> AnalysisResult:
        """Perform comprehensive exploratory data analysis."""
        validation = self.validate_data()
        if validation.status == AnalysisStatus.ERROR:
            return validation

        try:
            profile = self.generate_profile()
            summary = self.get_summary_statistics()
            quality = self.assess_data_quality()

            return AnalysisResult(
                status=AnalysisStatus.SUCCESS,
                message="Exploratory analysis complete",
                data={
                    "profile": profile,
                    "summary": summary,
                    "quality": quality,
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

    def generate_profile(self) -> Dict[str, DataProfile]:
        """Generate a comprehensive profile for each column."""
        profiles = {}

        for col in self._data.columns:
            series = self._data[col]
            dtype = str(series.dtype)

            profile = DataProfile(
                name=col,
                dtype=dtype,
                count=len(series),
                missing=series.isnull().sum(),
                missing_pct=series.isnull().mean() * 100,
                unique=series.nunique(),
                unique_pct=series.nunique() / len(series) * 100,
                memory_usage=series.memory_usage(deep=True),
            )

            # Numeric column analysis
            if np.issubdtype(series.dtype, np.number):
                clean = series.dropna()
                if len(clean) > 0:
                    profile.mean = float(clean.mean())
                    profile.std = float(clean.std())
                    profile.min = float(clean.min())
                    profile.max = float(clean.max())
                    profile.median = float(clean.median())
                    profile.q1 = float(clean.quantile(0.25))
                    profile.q3 = float(clean.quantile(0.75))
                    if len(clean) > 2:
                        profile.skewness = float(stats.skew(clean))
                        profile.kurtosis = float(stats.kurtosis(clean))

            # Categorical column analysis
            elif series.dtype == "object" or series.dtype.name == "category":
                value_counts = series.value_counts()
                if len(value_counts) > 0:
                    profile.top_value = str(value_counts.index[0])
                    profile.top_freq = int(value_counts.iloc[0])
                    profile.categories = list(value_counts.head(10).index.astype(str))

            profiles[col] = profile

        return profiles

    def get_summary_statistics(self) -> Dict[str, Any]:
        """Get summary statistics for the dataset."""
        col_types = self.get_column_types()

        summary = {
            "shape": self._data.shape,
            "total_cells": self._data.size,
            "total_missing": self._data.isnull().sum().sum(),
            "missing_pct": self._data.isnull().mean().mean() * 100,
            "memory_usage_mb": self._data.memory_usage(deep=True).sum() / 1024 / 1024,
            "column_types": {k: len(v) for k, v in col_types.items()},
            "duplicates": self._data.duplicated().sum(),
        }

        # Numeric summary
        if col_types["numeric"]:
            numeric_df = self._data[col_types["numeric"]]
            summary["numeric_summary"] = {
                "mean": numeric_df.mean().to_dict(),
                "std": numeric_df.std().to_dict(),
                "min": numeric_df.min().to_dict(),
                "max": numeric_df.max().to_dict(),
            }

        return summary

    def assess_data_quality(self) -> Dict[str, Any]:
        """Assess overall data quality."""
        total_cells = self._data.size
        missing_cells = self._data.isnull().sum().sum()

        # Calculate completeness score (0-100)
        completeness = (1 - missing_cells / total_cells) * 100 if total_cells > 0 else 0

        # Calculate uniqueness per column
        uniqueness = {
            col: self._data[col].nunique() / len(self._data) * 100
            for col in self._data.columns
        }

        # Identify potential issues
        issues = []

        # High missing rate columns
        missing_rate = self._data.isnull().mean()
        high_missing = missing_rate[missing_rate > 0.5]
        if not high_missing.empty:
            issues.append({
                "type": "high_missing_rate",
                "columns": list(high_missing.index),
                "severity": "high"
            })

        # Constant columns (single unique value)
        constant_cols = [col for col in self._data.columns if self._data[col].nunique() <= 1]
        if constant_cols:
            issues.append({
                "type": "constant_columns",
                "columns": constant_cols,
                "severity": "medium"
            })

        # High cardinality categorical columns
        col_types = self.get_column_types()
        for col in col_types["categorical"]:
            if self._data[col].nunique() > len(self._data) * 0.9:
                issues.append({
                    "type": "high_cardinality",
                    "column": col,
                    "severity": "low"
                })

        return {
            "completeness_score": round(completeness, 2),
            "uniqueness_scores": uniqueness,
            "duplicate_rows": self._data.duplicated().sum(),
            "issues": issues,
            "quality_grade": self._calculate_quality_grade(completeness, len(issues))
        }

    def _calculate_quality_grade(self, completeness: float, issue_count: int) -> str:
        """Calculate an overall quality grade."""
        score = completeness - (issue_count * 5)
        if score >= 95:
            return "A"
        elif score >= 85:
            return "B"
        elif score >= 70:
            return "C"
        elif score >= 50:
            return "D"
        else:
            return "F"

    def get_correlations(
        self,
        method: str = "pearson",
        threshold: float = 0.5
    ) -> Dict[str, Any]:
        """
        Calculate correlations between numeric columns.

        Args:
            method: Correlation method ('pearson', 'spearman', 'kendall')
            threshold: Minimum absolute correlation to include

        Returns:
            Dictionary with correlation matrix and significant pairs
        """
        col_types = self.get_column_types()
        if not col_types["numeric"]:
            return {"message": "No numeric columns for correlation analysis"}

        numeric_df = self._data[col_types["numeric"]]
        corr_matrix = numeric_df.corr(method=method)

        # Find highly correlated pairs
        significant_pairs = []
        for i, col1 in enumerate(corr_matrix.columns):
            for j, col2 in enumerate(corr_matrix.columns):
                if i < j:
                    corr = corr_matrix.loc[col1, col2]
                    if abs(corr) >= threshold:
                        significant_pairs.append({
                            "column1": col1,
                            "column2": col2,
                            "correlation": round(corr, 4)
                        })

        # Sort by absolute correlation
        significant_pairs.sort(key=lambda x: abs(x["correlation"]), reverse=True)

        return {
            "matrix": corr_matrix.round(4).to_dict(),
            "significant_pairs": significant_pairs,
            "method": method
        }

    def detect_outliers(
        self,
        method: str = "iqr",
        threshold: float = 1.5
    ) -> Dict[str, Any]:
        """
        Detect outliers in numeric columns.

        Args:
            method: Detection method ('iqr', 'zscore', 'isolation_forest')
            threshold: Threshold for outlier detection

        Returns:
            Dictionary with outlier counts and indices per column
        """
        col_types = self.get_column_types()
        if not col_types["numeric"]:
            return {"message": "No numeric columns for outlier detection"}

        outliers = {}

        for col in col_types["numeric"]:
            series = self._data[col].dropna()

            if method == "iqr":
                q1 = series.quantile(0.25)
                q3 = series.quantile(0.75)
                iqr = q3 - q1
                lower = q1 - threshold * iqr
                upper = q3 + threshold * iqr
                mask = (series < lower) | (series > upper)

            elif method == "zscore":
                z_scores = np.abs(stats.zscore(series))
                mask = z_scores > threshold

            else:
                raise ValueError(f"Unknown method: {method}")

            outlier_indices = series[mask].index.tolist()
            outliers[col] = {
                "count": len(outlier_indices),
                "percentage": len(outlier_indices) / len(series) * 100,
                "indices": outlier_indices[:100],  # Limit to first 100
            }

        total_outliers = sum(o["count"] for o in outliers.values())

        return {
            "method": method,
            "threshold": threshold,
            "total_outliers": total_outliers,
            "by_column": outliers
        }

    def analyze_distributions(self) -> Dict[str, Any]:
        """Analyze distributions of numeric columns."""
        col_types = self.get_column_types()
        distributions = {}

        for col in col_types["numeric"]:
            series = self._data[col].dropna()
            if len(series) < 8:
                continue

            # Calculate histogram data
            hist, bin_edges = np.histogram(series, bins="auto")

            # Normality test
            if len(series) >= 20:
                stat, p_value = stats.normaltest(series)
                is_normal = p_value > 0.05
            else:
                is_normal = None
                p_value = None

            distributions[col] = {
                "histogram": {
                    "counts": hist.tolist(),
                    "bin_edges": bin_edges.tolist()
                },
                "normality_test": {
                    "is_normal": is_normal,
                    "p_value": float(p_value) if p_value else None
                },
                "skewness": float(stats.skew(series)),
                "kurtosis": float(stats.kurtosis(series))
            }

        return distributions

    def get_value_counts(
        self,
        columns: Optional[List[str]] = None,
        top_n: int = 10
    ) -> Dict[str, Any]:
        """Get value counts for categorical columns."""
        col_types = self.get_column_types()
        target_cols = columns or col_types["categorical"]

        value_counts = {}
        for col in target_cols:
            if col in self._data.columns:
                vc = self._data[col].value_counts()
                value_counts[col] = {
                    "top_values": vc.head(top_n).to_dict(),
                    "total_unique": len(vc),
                    "mode": str(vc.index[0]) if len(vc) > 0 else None,
                    "mode_frequency": int(vc.iloc[0]) if len(vc) > 0 else 0
                }

        return value_counts
