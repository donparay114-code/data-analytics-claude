"""
JSON Skill

Skills for working with JSON data.
"""

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import pandas as pd

from .base_skill import BaseSkill, SkillResult


class JSONSkill(BaseSkill):
    """
    Skill for JSON data operations.

    Operations:
    - Read JSON files
    - Write data to JSON
    - Flatten nested JSON
    - Normalize JSON structures
    - Convert between JSON and DataFrames
    """

    def __init__(self):
        super().__init__(
            name="JSON Skill",
            description="Read, write, and manipulate JSON data"
        )

    def execute(
        self,
        operation: str,
        **kwargs
    ) -> SkillResult:
        """Execute a JSON operation."""
        operations = {
            "read": self.read,
            "write": self.write,
            "flatten": self.flatten,
            "normalize": self.normalize,
            "to_dataframe": self.to_dataframe,
            "from_dataframe": self.from_dataframe,
            "validate": self.validate_json,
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
        encoding: str = "utf-8"
    ) -> SkillResult:
        """
        Read a JSON file.

        Args:
            path: Path to JSON file
            encoding: File encoding

        Returns:
            SkillResult with parsed JSON data
        """
        with open(path, "r", encoding=encoding) as f:
            data = json.load(f)

        # Determine structure
        if isinstance(data, list):
            structure = f"array with {len(data)} items"
        elif isinstance(data, dict):
            structure = f"object with {len(data)} keys"
        else:
            structure = type(data).__name__

        return SkillResult(
            success=True,
            message=f"Read JSON from {path}",
            data=data,
            metadata={
                "path": str(path),
                "structure": structure
            }
        )

    def write(
        self,
        data: Any,
        path: Union[str, Path],
        encoding: str = "utf-8",
        indent: int = 2,
        ensure_ascii: bool = False
    ) -> SkillResult:
        """
        Write data to a JSON file.

        Args:
            data: Data to write (must be JSON serializable)
            path: Output path
            encoding: File encoding
            indent: Indentation level
            ensure_ascii: Escape non-ASCII characters

        Returns:
            SkillResult with write status
        """
        # Handle DataFrames
        if isinstance(data, pd.DataFrame):
            data = data.to_dict(orient="records")

        with open(path, "w", encoding=encoding) as f:
            json.dump(data, f, indent=indent, ensure_ascii=ensure_ascii, default=str)

        return SkillResult(
            success=True,
            message=f"Wrote JSON to {path}",
            metadata={"path": str(path)}
        )

    def flatten(
        self,
        data: Union[Dict, List],
        separator: str = ".",
        max_depth: Optional[int] = None
    ) -> SkillResult:
        """
        Flatten nested JSON structure.

        Args:
            data: Nested JSON data
            separator: Key separator for nested keys
            max_depth: Maximum depth to flatten

        Returns:
            SkillResult with flattened data
        """
        def _flatten(obj, parent_key="", depth=0):
            items = {}

            if max_depth is not None and depth >= max_depth:
                return {parent_key: obj} if parent_key else {"": obj}

            if isinstance(obj, dict):
                for k, v in obj.items():
                    new_key = f"{parent_key}{separator}{k}" if parent_key else k
                    items.update(_flatten(v, new_key, depth + 1))
            elif isinstance(obj, list):
                for i, v in enumerate(obj):
                    new_key = f"{parent_key}{separator}{i}" if parent_key else str(i)
                    items.update(_flatten(v, new_key, depth + 1))
            else:
                items[parent_key] = obj

            return items

        if isinstance(data, list):
            flattened = [_flatten(item) for item in data]
        else:
            flattened = _flatten(data)

        return SkillResult(
            success=True,
            message="JSON flattened successfully",
            data=flattened,
            metadata={"separator": separator}
        )

    def normalize(
        self,
        data: Union[Dict, List],
        record_path: Optional[Union[str, List[str]]] = None,
        meta: Optional[List[str]] = None,
        max_level: Optional[int] = None
    ) -> SkillResult:
        """
        Normalize semi-structured JSON into a DataFrame.

        Args:
            data: JSON data
            record_path: Path to records in nested data
            meta: Fields to use as metadata
            max_level: Maximum normalization depth

        Returns:
            SkillResult with normalized DataFrame
        """
        df = pd.json_normalize(
            data,
            record_path=record_path,
            meta=meta,
            max_level=max_level
        )

        return SkillResult(
            success=True,
            message=f"Normalized to {len(df)} rows",
            data=df,
            metadata={
                "rows": len(df),
                "columns": len(df.columns)
            }
        )

    def to_dataframe(
        self,
        data: Union[Dict, List],
        orient: str = "records"
    ) -> SkillResult:
        """
        Convert JSON data to DataFrame.

        Args:
            data: JSON data (list of records or dict)
            orient: Orientation ('records', 'columns', 'index')

        Returns:
            SkillResult with DataFrame
        """
        if isinstance(data, list):
            df = pd.DataFrame(data)
        else:
            df = pd.DataFrame.from_dict(data, orient=orient)

        return SkillResult(
            success=True,
            message=f"Converted to DataFrame with {len(df)} rows",
            data=df,
            metadata={
                "rows": len(df),
                "columns": len(df.columns)
            }
        )

    def from_dataframe(
        self,
        df: pd.DataFrame,
        orient: str = "records",
        date_format: str = "iso"
    ) -> SkillResult:
        """
        Convert DataFrame to JSON.

        Args:
            df: DataFrame to convert
            orient: Orientation ('records', 'columns', 'index', 'values')
            date_format: Date format ('iso', 'epoch')

        Returns:
            SkillResult with JSON data
        """
        data = df.to_dict(orient=orient)

        return SkillResult(
            success=True,
            message=f"Converted {len(df)} rows to JSON",
            data=data,
            metadata={
                "orient": orient,
                "rows": len(df)
            }
        )

    def validate_json(
        self,
        data: str,
        schema: Optional[Dict] = None
    ) -> SkillResult:
        """
        Validate JSON string or against a schema.

        Args:
            data: JSON string to validate
            schema: Optional JSON schema for validation

        Returns:
            SkillResult with validation status
        """
        # First, try to parse the JSON
        try:
            parsed = json.loads(data) if isinstance(data, str) else data
        except json.JSONDecodeError as e:
            return SkillResult(
                success=False,
                message="Invalid JSON",
                error=str(e)
            )

        # Schema validation if provided
        if schema:
            try:
                import jsonschema
                jsonschema.validate(parsed, schema)
            except ImportError:
                return SkillResult(
                    success=True,
                    message="JSON is valid (schema validation skipped - jsonschema not installed)",
                    data=parsed
                )
            except jsonschema.ValidationError as e:
                return SkillResult(
                    success=False,
                    message="Schema validation failed",
                    error=str(e)
                )

        return SkillResult(
            success=True,
            message="JSON is valid",
            data=parsed
        )

    def extract_paths(
        self,
        data: Union[Dict, List],
        path: str
    ) -> SkillResult:
        """
        Extract values at a JSON path.

        Args:
            data: JSON data
            path: Dot-notation path (e.g., "users.0.name")

        Returns:
            SkillResult with extracted values
        """
        def _get_path(obj, keys):
            for key in keys:
                if isinstance(obj, dict):
                    obj = obj.get(key)
                elif isinstance(obj, list):
                    try:
                        obj = obj[int(key)]
                    except (ValueError, IndexError):
                        return None
                else:
                    return None
                if obj is None:
                    return None
            return obj

        keys = path.split(".")
        result = _get_path(data, keys)

        return SkillResult(
            success=True,
            message=f"Extracted value at path '{path}'",
            data=result,
            metadata={"path": path}
        )
