"""
Base Analytics Agent

Provides the foundation for all data analytics sub-agents with common
functionality for data loading, validation, and result formatting.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Optional, Union

import pandas as pd
import numpy as np


class DataFormat(Enum):
    """Supported data formats."""
    CSV = "csv"
    EXCEL = "excel"
    JSON = "json"
    PARQUET = "parquet"
    SQL = "sql"
    PICKLE = "pickle"


class AnalysisStatus(Enum):
    """Status of an analysis operation."""
    SUCCESS = "success"
    WARNING = "warning"
    ERROR = "error"
    PENDING = "pending"


@dataclass
class AnalysisResult:
    """Container for analysis results."""
    status: AnalysisStatus
    message: str
    data: Optional[Any] = None
    metadata: dict = field(default_factory=dict)
    warnings: list = field(default_factory=list)
    errors: list = field(default_factory=list)

    def to_dict(self) -> dict:
        """Convert result to dictionary."""
        return {
            "status": self.status.value,
            "message": self.message,
            "data": self.data if not isinstance(self.data, pd.DataFrame) else self.data.to_dict(),
            "metadata": self.metadata,
            "warnings": self.warnings,
            "errors": self.errors,
        }

    def __str__(self) -> str:
        """String representation of result."""
        output = [f"Status: {self.status.value}", f"Message: {self.message}"]
        if self.warnings:
            output.append(f"Warnings: {self.warnings}")
        if self.errors:
            output.append(f"Errors: {self.errors}")
        return "\n".join(output)


class BaseAnalyticsAgent(ABC):
    """
    Base class for all data analytics sub-agents.

    Provides common functionality for:
    - Data loading from various sources
    - Data validation
    - Result formatting
    - Error handling
    """

    def __init__(self, name: str, description: str):
        self.name = name
        self.description = description
        self._data: Optional[pd.DataFrame] = None
        self._metadata: dict = {}

    @property
    def data(self) -> Optional[pd.DataFrame]:
        """Get the current working data."""
        return self._data

    @data.setter
    def data(self, value: pd.DataFrame):
        """Set the working data."""
        if not isinstance(value, pd.DataFrame):
            raise TypeError("Data must be a pandas DataFrame")
        self._data = value
        self._update_metadata()

    def _update_metadata(self):
        """Update metadata about the current data."""
        if self._data is not None:
            self._metadata = {
                "rows": len(self._data),
                "columns": len(self._data.columns),
                "column_names": list(self._data.columns),
                "dtypes": {col: str(dtype) for col, dtype in self._data.dtypes.items()},
                "memory_usage": self._data.memory_usage(deep=True).sum(),
            }

    def load_data(
        self,
        source: Union[str, Path, pd.DataFrame],
        format: Optional[DataFormat] = None,
        **kwargs
    ) -> AnalysisResult:
        """
        Load data from various sources.

        Args:
            source: File path, URL, or DataFrame
            format: Data format (auto-detected if not specified)
            **kwargs: Additional arguments for the reader

        Returns:
            AnalysisResult with status and loaded data info
        """
        try:
            if isinstance(source, pd.DataFrame):
                self.data = source
                return AnalysisResult(
                    status=AnalysisStatus.SUCCESS,
                    message="Data loaded from DataFrame",
                    metadata=self._metadata
                )

            source = Path(source) if isinstance(source, str) else source

            # Auto-detect format from extension
            if format is None:
                format = self._detect_format(source)

            # Load based on format
            loaders = {
                DataFormat.CSV: lambda: pd.read_csv(source, **kwargs),
                DataFormat.EXCEL: lambda: pd.read_excel(source, **kwargs),
                DataFormat.JSON: lambda: pd.read_json(source, **kwargs),
                DataFormat.PARQUET: lambda: pd.read_parquet(source, **kwargs),
                DataFormat.PICKLE: lambda: pd.read_pickle(source, **kwargs),
            }

            if format not in loaders:
                return AnalysisResult(
                    status=AnalysisStatus.ERROR,
                    message=f"Unsupported format: {format}",
                    errors=[f"Format {format} is not supported"]
                )

            self.data = loaders[format]()

            return AnalysisResult(
                status=AnalysisStatus.SUCCESS,
                message=f"Successfully loaded {self._metadata['rows']} rows from {source}",
                metadata=self._metadata
            )

        except Exception as e:
            return AnalysisResult(
                status=AnalysisStatus.ERROR,
                message=f"Failed to load data: {str(e)}",
                errors=[str(e)]
            )

    def _detect_format(self, path: Path) -> DataFormat:
        """Detect data format from file extension."""
        suffix = path.suffix.lower()
        format_map = {
            ".csv": DataFormat.CSV,
            ".xlsx": DataFormat.EXCEL,
            ".xls": DataFormat.EXCEL,
            ".json": DataFormat.JSON,
            ".parquet": DataFormat.PARQUET,
            ".pkl": DataFormat.PICKLE,
            ".pickle": DataFormat.PICKLE,
        }
        return format_map.get(suffix, DataFormat.CSV)

    def validate_data(self) -> AnalysisResult:
        """Validate the current data for analysis."""
        if self._data is None:
            return AnalysisResult(
                status=AnalysisStatus.ERROR,
                message="No data loaded",
                errors=["Data must be loaded before analysis"]
            )

        warnings = []

        # Check for empty data
        if len(self._data) == 0:
            return AnalysisResult(
                status=AnalysisStatus.ERROR,
                message="Data is empty",
                errors=["Cannot analyze empty dataset"]
            )

        # Check for missing values
        missing = self._data.isnull().sum()
        if missing.any():
            cols_with_missing = missing[missing > 0].to_dict()
            warnings.append(f"Missing values found: {cols_with_missing}")

        # Check for duplicate rows
        duplicates = self._data.duplicated().sum()
        if duplicates > 0:
            warnings.append(f"Found {duplicates} duplicate rows")

        status = AnalysisStatus.WARNING if warnings else AnalysisStatus.SUCCESS
        return AnalysisResult(
            status=status,
            message="Data validation complete",
            metadata=self._metadata,
            warnings=warnings
        )

    def get_column_types(self) -> dict:
        """Categorize columns by their data types."""
        if self._data is None:
            return {}

        return {
            "numeric": list(self._data.select_dtypes(include=[np.number]).columns),
            "categorical": list(self._data.select_dtypes(include=["object", "category"]).columns),
            "datetime": list(self._data.select_dtypes(include=["datetime64"]).columns),
            "boolean": list(self._data.select_dtypes(include=["bool"]).columns),
        }

    @abstractmethod
    def analyze(self, **kwargs) -> AnalysisResult:
        """
        Perform the main analysis operation.
        Must be implemented by subclasses.
        """
        pass

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(name='{self.name}')"
