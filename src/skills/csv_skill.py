"""
CSV Skill

Skills for working with CSV files.
"""

from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import pandas as pd

from .base_skill import BaseSkill, SkillResult


class CSVSkill(BaseSkill):
    """
    Skill for CSV file operations.

    Operations:
    - Read CSV files with various options
    - Write DataFrames to CSV
    - Preview CSV without loading fully
    - Merge multiple CSV files
    - Split CSV by column values
    """

    def __init__(self):
        super().__init__(
            name="CSV Skill",
            description="Read, write, and manipulate CSV files"
        )

    def execute(
        self,
        operation: str,
        **kwargs
    ) -> SkillResult:
        """Execute a CSV operation."""
        operations = {
            "read": self.read,
            "write": self.write,
            "preview": self.preview,
            "merge": self.merge_files,
            "split": self.split_by_column,
            "info": self.get_info,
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

    def read(
        self,
        path: Union[str, Path],
        encoding: str = "utf-8",
        delimiter: str = ",",
        header: Union[int, List[int], str] = 0,
        usecols: Optional[List[str]] = None,
        dtype: Optional[Dict[str, str]] = None,
        parse_dates: Optional[List[str]] = None,
        na_values: Optional[List[str]] = None,
        skiprows: Optional[int] = None,
        nrows: Optional[int] = None,
        **kwargs
    ) -> SkillResult:
        """
        Read a CSV file into a DataFrame.

        Args:
            path: Path to CSV file
            encoding: File encoding
            delimiter: Column delimiter
            header: Row number(s) for headers
            usecols: Columns to read
            dtype: Column data types
            parse_dates: Columns to parse as dates
            na_values: Values to treat as NA
            skiprows: Rows to skip at start
            nrows: Number of rows to read

        Returns:
            SkillResult with DataFrame
        """
        df = pd.read_csv(
            path,
            encoding=encoding,
            delimiter=delimiter,
            header=header,
            usecols=usecols,
            dtype=dtype,
            parse_dates=parse_dates,
            na_values=na_values,
            skiprows=skiprows,
            nrows=nrows,
            **kwargs
        )

        return SkillResult(
            success=True,
            message=f"Read {len(df)} rows from {path}",
            data=df,
            metadata={
                "path": str(path),
                "rows": len(df),
                "columns": len(df.columns),
                "column_names": list(df.columns)
            }
        )

    def write(
        self,
        df: pd.DataFrame,
        path: Union[str, Path],
        encoding: str = "utf-8",
        delimiter: str = ",",
        index: bool = False,
        header: bool = True,
        **kwargs
    ) -> SkillResult:
        """
        Write a DataFrame to CSV.

        Args:
            df: DataFrame to write
            path: Output path
            encoding: File encoding
            delimiter: Column delimiter
            index: Include index column
            header: Include header row

        Returns:
            SkillResult with write status
        """
        df.to_csv(
            path,
            encoding=encoding,
            sep=delimiter,
            index=index,
            header=header,
            **kwargs
        )

        return SkillResult(
            success=True,
            message=f"Wrote {len(df)} rows to {path}",
            metadata={
                "path": str(path),
                "rows": len(df),
                "columns": len(df.columns)
            }
        )

    def preview(
        self,
        path: Union[str, Path],
        n_rows: int = 10,
        encoding: str = "utf-8"
    ) -> SkillResult:
        """
        Preview first N rows of a CSV without loading entire file.

        Args:
            path: Path to CSV file
            n_rows: Number of rows to preview
            encoding: File encoding

        Returns:
            SkillResult with preview data
        """
        df = pd.read_csv(path, encoding=encoding, nrows=n_rows)

        return SkillResult(
            success=True,
            message=f"Preview of first {n_rows} rows from {path}",
            data=df,
            metadata={
                "path": str(path),
                "preview_rows": len(df)
            }
        )

    def merge_files(
        self,
        paths: List[Union[str, Path]],
        output_path: Optional[Union[str, Path]] = None,
        **read_kwargs
    ) -> SkillResult:
        """
        Merge multiple CSV files into one.

        Args:
            paths: List of CSV file paths
            output_path: Optional output path
            **read_kwargs: Arguments passed to pd.read_csv

        Returns:
            SkillResult with merged DataFrame
        """
        dfs = []
        for path in paths:
            df = pd.read_csv(path, **read_kwargs)
            df["_source_file"] = str(path)
            dfs.append(df)

        merged = pd.concat(dfs, ignore_index=True)

        if output_path:
            merged.to_csv(output_path, index=False)

        return SkillResult(
            success=True,
            message=f"Merged {len(paths)} files into {len(merged)} rows",
            data=merged,
            metadata={
                "files_merged": len(paths),
                "total_rows": len(merged),
                "output_path": str(output_path) if output_path else None
            }
        )

    def split_by_column(
        self,
        df: pd.DataFrame,
        column: str,
        output_dir: Union[str, Path],
        prefix: str = "split_"
    ) -> SkillResult:
        """
        Split DataFrame into multiple CSV files by column values.

        Args:
            df: DataFrame to split
            column: Column to split by
            output_dir: Output directory
            prefix: Filename prefix

        Returns:
            SkillResult with split info
        """
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        files_created = []
        for value, group in df.groupby(column):
            safe_value = str(value).replace("/", "_").replace("\\", "_")
            filepath = output_dir / f"{prefix}{safe_value}.csv"
            group.to_csv(filepath, index=False)
            files_created.append({
                "value": str(value),
                "path": str(filepath),
                "rows": len(group)
            })

        return SkillResult(
            success=True,
            message=f"Split into {len(files_created)} files by '{column}'",
            metadata={
                "files_created": files_created,
                "split_column": column
            }
        )

    def get_info(
        self,
        path: Union[str, Path],
        encoding: str = "utf-8"
    ) -> SkillResult:
        """
        Get information about a CSV file without loading it fully.

        Args:
            path: Path to CSV file
            encoding: File encoding

        Returns:
            SkillResult with file info
        """
        import os

        # Get file size
        file_size = os.path.getsize(path)

        # Count lines
        with open(path, "r", encoding=encoding) as f:
            line_count = sum(1 for _ in f)

        # Read just headers and a sample
        sample = pd.read_csv(path, encoding=encoding, nrows=5)

        return SkillResult(
            success=True,
            message=f"CSV info for {path}",
            metadata={
                "path": str(path),
                "file_size_bytes": file_size,
                "file_size_mb": round(file_size / 1024 / 1024, 2),
                "line_count": line_count,
                "estimated_rows": line_count - 1,  # Exclude header
                "columns": list(sample.columns),
                "column_count": len(sample.columns),
                "dtypes": {col: str(dtype) for col, dtype in sample.dtypes.items()},
                "sample": sample.head(3).to_dict()
            }
        )
