"""
Data Pipeline Sub-Agent

Specialized agent for ETL and data pipeline operations, including:
- Data extraction from various sources
- Data transformation pipelines
- Data loading and export
- Pipeline orchestration
- Data validation in pipelines
"""

from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Union

import pandas as pd
import numpy as np

from .base import AnalysisResult, AnalysisStatus, BaseAnalyticsAgent, DataFormat


@dataclass
class PipelineStep:
    """A single step in a data pipeline."""
    name: str
    operation: Callable
    params: Dict[str, Any] = field(default_factory=dict)
    description: str = ""


@dataclass
class PipelineResult:
    """Result of a pipeline execution."""
    success: bool
    steps_completed: int
    total_steps: int
    execution_time: float
    step_results: List[Dict[str, Any]]
    errors: List[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "success": self.success,
            "steps_completed": self.steps_completed,
            "total_steps": self.total_steps,
            "execution_time_seconds": round(self.execution_time, 3),
            "step_results": self.step_results,
            "errors": self.errors
        }


class DataPipelineAgent(BaseAnalyticsAgent):
    """
    Agent specialized in data pipeline operations.

    Capabilities:
    - Build and execute data pipelines
    - Extract data from multiple sources
    - Apply transformations
    - Load/export data to various formats
    - Validate data at each step
    """

    def __init__(self):
        super().__init__(
            name="Data Pipeline Agent",
            description="Builds and executes data pipelines"
        )
        self._pipeline: List[PipelineStep] = []
        self._results: List[PipelineResult] = []

    def analyze(self, **kwargs) -> AnalysisResult:
        """Analyze current pipeline configuration."""
        return AnalysisResult(
            status=AnalysisStatus.SUCCESS,
            message="Pipeline analysis complete",
            data={
                "steps": [
                    {"name": s.name, "description": s.description}
                    for s in self._pipeline
                ],
                "total_steps": len(self._pipeline),
                "data_loaded": self._data is not None
            },
            metadata=self._metadata
        )

    def add_step(
        self,
        name: str,
        operation: Callable,
        params: Optional[Dict[str, Any]] = None,
        description: str = ""
    ) -> "DataPipelineAgent":
        """
        Add a step to the pipeline.

        Args:
            name: Step name
            operation: Function to execute
            params: Parameters for the operation
            description: Step description

        Returns:
            Self for chaining
        """
        step = PipelineStep(
            name=name,
            operation=operation,
            params=params or {},
            description=description
        )
        self._pipeline.append(step)
        return self

    def clear_pipeline(self) -> "DataPipelineAgent":
        """Clear all pipeline steps."""
        self._pipeline = []
        return self

    def run(self, validate_between_steps: bool = True) -> PipelineResult:
        """
        Execute the pipeline.

        Args:
            validate_between_steps: Validate data after each step

        Returns:
            PipelineResult with execution details
        """
        import time

        start_time = time.time()
        step_results = []
        errors = []
        completed = 0

        for i, step in enumerate(self._pipeline):
            step_start = time.time()

            try:
                # Execute step
                result = step.operation(self._data, **step.params)

                # Update data if operation returns a DataFrame
                if isinstance(result, pd.DataFrame):
                    self._data = result
                    self._update_metadata()

                step_results.append({
                    "step": step.name,
                    "status": "success",
                    "time": round(time.time() - step_start, 3),
                    "rows_after": len(self._data) if self._data is not None else 0
                })

                # Validate if requested
                if validate_between_steps and self._data is not None:
                    validation = self.validate_data()
                    if validation.warnings:
                        step_results[-1]["warnings"] = validation.warnings

                completed += 1

            except Exception as e:
                error_msg = f"Step '{step.name}' failed: {str(e)}"
                errors.append(error_msg)
                step_results.append({
                    "step": step.name,
                    "status": "failed",
                    "error": str(e),
                    "time": round(time.time() - step_start, 3)
                })
                break

        result = PipelineResult(
            success=len(errors) == 0,
            steps_completed=completed,
            total_steps=len(self._pipeline),
            execution_time=time.time() - start_time,
            step_results=step_results,
            errors=errors
        )
        self._results.append(result)

        return result

    def get_history(self) -> List[Dict]:
        """Get history of pipeline executions."""
        return [r.to_dict() for r in self._results]

    # Built-in transformation functions

    @staticmethod
    def transform_select_columns(
        df: pd.DataFrame,
        columns: List[str]
    ) -> pd.DataFrame:
        """Select specific columns."""
        return df[columns]

    @staticmethod
    def transform_drop_columns(
        df: pd.DataFrame,
        columns: List[str]
    ) -> pd.DataFrame:
        """Drop specific columns."""
        return df.drop(columns=columns, errors="ignore")

    @staticmethod
    def transform_filter(
        df: pd.DataFrame,
        condition: str
    ) -> pd.DataFrame:
        """Filter rows using a query."""
        return df.query(condition)

    @staticmethod
    def transform_sort(
        df: pd.DataFrame,
        by: Union[str, List[str]],
        ascending: bool = True
    ) -> pd.DataFrame:
        """Sort by columns."""
        return df.sort_values(by=by, ascending=ascending)

    @staticmethod
    def transform_rename(
        df: pd.DataFrame,
        mapping: Dict[str, str]
    ) -> pd.DataFrame:
        """Rename columns."""
        return df.rename(columns=mapping)

    @staticmethod
    def transform_fill_na(
        df: pd.DataFrame,
        value: Any = None,
        method: str = None
    ) -> pd.DataFrame:
        """Fill missing values."""
        if method:
            return df.fillna(method=method)
        return df.fillna(value)

    @staticmethod
    def transform_drop_na(
        df: pd.DataFrame,
        subset: Optional[List[str]] = None
    ) -> pd.DataFrame:
        """Drop rows with missing values."""
        return df.dropna(subset=subset)

    @staticmethod
    def transform_drop_duplicates(
        df: pd.DataFrame,
        subset: Optional[List[str]] = None
    ) -> pd.DataFrame:
        """Drop duplicate rows."""
        return df.drop_duplicates(subset=subset)

    @staticmethod
    def transform_apply(
        df: pd.DataFrame,
        column: str,
        func: Callable,
        new_column: Optional[str] = None
    ) -> pd.DataFrame:
        """Apply a function to a column."""
        target = new_column or column
        df = df.copy()
        df[target] = df[column].apply(func)
        return df

    @staticmethod
    def transform_merge(
        df: pd.DataFrame,
        right: pd.DataFrame,
        on: Union[str, List[str]],
        how: str = "inner"
    ) -> pd.DataFrame:
        """Merge with another DataFrame."""
        return pd.merge(df, right, on=on, how=how)

    @staticmethod
    def transform_groupby_agg(
        df: pd.DataFrame,
        by: Union[str, List[str]],
        agg: Dict[str, Union[str, List[str]]]
    ) -> pd.DataFrame:
        """Group by and aggregate."""
        return df.groupby(by).agg(agg).reset_index()

    @staticmethod
    def transform_pivot(
        df: pd.DataFrame,
        index: str,
        columns: str,
        values: str,
        aggfunc: str = "mean"
    ) -> pd.DataFrame:
        """Pivot the DataFrame."""
        return df.pivot_table(
            index=index,
            columns=columns,
            values=values,
            aggfunc=aggfunc
        ).reset_index()

    @staticmethod
    def transform_melt(
        df: pd.DataFrame,
        id_vars: List[str],
        value_vars: List[str],
        var_name: str = "variable",
        value_name: str = "value"
    ) -> pd.DataFrame:
        """Unpivot the DataFrame."""
        return pd.melt(
            df,
            id_vars=id_vars,
            value_vars=value_vars,
            var_name=var_name,
            value_name=value_name
        )

    @staticmethod
    def transform_add_column(
        df: pd.DataFrame,
        column: str,
        value: Any
    ) -> pd.DataFrame:
        """Add a new column with a constant value."""
        df = df.copy()
        df[column] = value
        return df

    @staticmethod
    def transform_add_date_parts(
        df: pd.DataFrame,
        column: str,
        parts: List[str]
    ) -> pd.DataFrame:
        """Extract date parts from a datetime column."""
        df = df.copy()
        dt = pd.to_datetime(df[column])

        part_funcs = {
            "year": lambda x: x.dt.year,
            "month": lambda x: x.dt.month,
            "day": lambda x: x.dt.day,
            "weekday": lambda x: x.dt.weekday,
            "hour": lambda x: x.dt.hour,
            "minute": lambda x: x.dt.minute,
            "quarter": lambda x: x.dt.quarter,
            "dayofyear": lambda x: x.dt.dayofyear,
            "week": lambda x: x.dt.isocalendar().week,
        }

        for part in parts:
            if part in part_funcs:
                df[f"{column}_{part}"] = part_funcs[part](dt)

        return df

    def export(
        self,
        path: Union[str, Path],
        format: Optional[DataFormat] = None,
        **kwargs
    ) -> AnalysisResult:
        """
        Export the current data to a file.

        Args:
            path: Output file path
            format: Output format (auto-detected if not specified)
            **kwargs: Additional arguments for the writer

        Returns:
            AnalysisResult with export status
        """
        if self._data is None:
            return AnalysisResult(
                status=AnalysisStatus.ERROR,
                message="No data to export",
                errors=["Load or generate data before exporting"]
            )

        path = Path(path)

        # Auto-detect format
        if format is None:
            format = self._detect_format(path)

        try:
            exporters = {
                DataFormat.CSV: lambda: self._data.to_csv(path, index=False, **kwargs),
                DataFormat.EXCEL: lambda: self._data.to_excel(path, index=False, **kwargs),
                DataFormat.JSON: lambda: self._data.to_json(path, orient="records", **kwargs),
                DataFormat.PARQUET: lambda: self._data.to_parquet(path, index=False, **kwargs),
                DataFormat.PICKLE: lambda: self._data.to_pickle(path, **kwargs),
            }

            if format not in exporters:
                return AnalysisResult(
                    status=AnalysisStatus.ERROR,
                    message=f"Unsupported export format: {format}",
                    errors=[f"Format {format} not supported for export"]
                )

            exporters[format]()

            return AnalysisResult(
                status=AnalysisStatus.SUCCESS,
                message=f"Exported {len(self._data)} rows to {path}",
                metadata={
                    "path": str(path),
                    "format": format.value,
                    "rows": len(self._data),
                    "columns": len(self._data.columns)
                }
            )

        except Exception as e:
            return AnalysisResult(
                status=AnalysisStatus.ERROR,
                message=f"Export failed: {str(e)}",
                errors=[str(e)]
            )

    def create_sample_pipeline(self) -> "DataPipelineAgent":
        """Create a sample pipeline demonstrating common operations."""
        return (
            self
            .add_step(
                "drop_duplicates",
                self.transform_drop_duplicates,
                description="Remove duplicate rows"
            )
            .add_step(
                "fill_missing",
                self.transform_fill_na,
                {"value": 0},
                description="Fill missing values with 0"
            )
            .add_step(
                "sort_data",
                self.transform_sort,
                {"by": self._data.columns[0] if self._data is not None else "id"},
                description="Sort by first column"
            )
        )

    def validate_schema(
        self,
        expected_columns: List[str],
        expected_types: Optional[Dict[str, str]] = None
    ) -> Dict[str, Any]:
        """
        Validate data schema against expectations.

        Args:
            expected_columns: List of required column names
            expected_types: Optional dict of column -> expected dtype

        Returns:
            Validation result dictionary
        """
        issues = []

        # Check columns exist
        missing = set(expected_columns) - set(self._data.columns)
        if missing:
            issues.append(f"Missing columns: {list(missing)}")

        # Check extra columns
        extra = set(self._data.columns) - set(expected_columns)

        # Check types if specified
        type_mismatches = {}
        if expected_types:
            for col, expected in expected_types.items():
                if col in self._data.columns:
                    actual = str(self._data[col].dtype)
                    if expected not in actual:
                        type_mismatches[col] = {
                            "expected": expected,
                            "actual": actual
                        }

        if type_mismatches:
            issues.append(f"Type mismatches: {type_mismatches}")

        return {
            "valid": len(issues) == 0,
            "issues": issues,
            "extra_columns": list(extra),
            "type_mismatches": type_mismatches
        }
