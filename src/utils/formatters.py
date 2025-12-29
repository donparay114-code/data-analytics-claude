"""
Formatting Utilities

Functions for formatting data for display and output.
"""

from typing import Any, Dict, List, Optional, Union

import pandas as pd
import numpy as np


def format_number(
    value: Union[int, float],
    decimals: int = 2,
    thousands_separator: str = ",",
    decimal_separator: str = "."
) -> str:
    """
    Format a number for display.

    Args:
        value: Number to format
        decimals: Number of decimal places
        thousands_separator: Character for thousands
        decimal_separator: Character for decimals

    Returns:
        Formatted string
    """
    if pd.isna(value):
        return "N/A"

    if isinstance(value, int) or (isinstance(value, float) and value == int(value)):
        formatted = f"{int(value):,}"
    else:
        formatted = f"{value:,.{decimals}f}"

    # Replace separators if non-standard
    if thousands_separator != ",":
        formatted = formatted.replace(",", thousands_separator)
    if decimal_separator != ".":
        formatted = formatted.replace(".", decimal_separator)

    return formatted


def format_percentage(
    value: float,
    decimals: int = 1,
    include_sign: bool = False
) -> str:
    """
    Format a decimal as percentage.

    Args:
        value: Decimal value (0.5 = 50%)
        decimals: Number of decimal places
        include_sign: Include + for positive values

    Returns:
        Formatted percentage string
    """
    if pd.isna(value):
        return "N/A"

    pct = value * 100

    if include_sign and pct > 0:
        return f"+{pct:.{decimals}f}%"
    return f"{pct:.{decimals}f}%"


def format_bytes(
    bytes_value: int,
    precision: int = 2
) -> str:
    """
    Format bytes in human-readable format.

    Args:
        bytes_value: Number of bytes
        precision: Decimal precision

    Returns:
        Formatted string (e.g., "1.5 GB")
    """
    if bytes_value < 0:
        return "N/A"

    units = ["B", "KB", "MB", "GB", "TB", "PB"]
    value = float(bytes_value)
    unit_index = 0

    while value >= 1024 and unit_index < len(units) - 1:
        value /= 1024
        unit_index += 1

    if unit_index == 0:
        return f"{int(value)} {units[unit_index]}"
    return f"{value:.{precision}f} {units[unit_index]}"


def format_duration(
    seconds: float,
    precision: str = "auto"
) -> str:
    """
    Format duration in human-readable format.

    Args:
        seconds: Duration in seconds
        precision: 'auto', 'seconds', 'minutes', 'hours'

    Returns:
        Formatted duration string
    """
    if pd.isna(seconds) or seconds < 0:
        return "N/A"

    if precision == "auto":
        if seconds < 60:
            return f"{seconds:.2f}s"
        elif seconds < 3600:
            minutes = seconds / 60
            return f"{minutes:.1f}m"
        elif seconds < 86400:
            hours = seconds / 3600
            return f"{hours:.1f}h"
        else:
            days = seconds / 86400
            return f"{days:.1f}d"

    elif precision == "seconds":
        return f"{seconds:.2f}s"
    elif precision == "minutes":
        return f"{seconds/60:.2f}m"
    elif precision == "hours":
        return f"{seconds/3600:.2f}h"

    return str(seconds)


def format_table(
    df: pd.DataFrame,
    max_rows: int = 20,
    max_cols: int = 10,
    max_col_width: int = 50,
    format: str = "simple"
) -> str:
    """
    Format DataFrame as a text table.

    Args:
        df: DataFrame to format
        max_rows: Maximum rows to show
        max_cols: Maximum columns to show
        max_col_width: Maximum column width
        format: Table format ('simple', 'markdown', 'grid')

    Returns:
        Formatted table string
    """
    # Limit data
    display_df = df.head(max_rows)
    if len(df.columns) > max_cols:
        display_df = display_df.iloc[:, :max_cols]

    # Truncate column values
    for col in display_df.columns:
        if display_df[col].dtype == "object":
            display_df[col] = display_df[col].astype(str).str[:max_col_width]

    # Generate table
    if format == "markdown":
        return display_df.to_markdown(index=False)
    elif format == "grid":
        return _format_grid_table(display_df)
    else:
        return display_df.to_string(index=False)


def _format_grid_table(df: pd.DataFrame) -> str:
    """Format DataFrame as grid table."""
    # Calculate column widths
    widths = {}
    for col in df.columns:
        max_width = max(
            len(str(col)),
            df[col].astype(str).str.len().max()
        )
        widths[col] = min(max_width, 30)

    # Build table
    lines = []

    # Header separator
    sep = "+" + "+".join("-" * (widths[col] + 2) for col in df.columns) + "+"
    lines.append(sep)

    # Header
    header = "|" + "|".join(
        f" {str(col)[:widths[col]]:^{widths[col]}} "
        for col in df.columns
    ) + "|"
    lines.append(header)
    lines.append(sep)

    # Rows
    for _, row in df.iterrows():
        row_str = "|" + "|".join(
            f" {str(row[col])[:widths[col]]:<{widths[col]}} "
            for col in df.columns
        ) + "|"
        lines.append(row_str)

    lines.append(sep)

    return "\n".join(lines)


def format_summary(
    data: Dict[str, Any],
    format: str = "text"
) -> str:
    """
    Format a summary dictionary for display.

    Args:
        data: Dictionary of key-value pairs
        format: 'text', 'markdown', or 'json'

    Returns:
        Formatted summary string
    """
    if format == "json":
        import json
        return json.dumps(data, indent=2, default=str)

    lines = []

    if format == "markdown":
        lines.append("| Metric | Value |")
        lines.append("|--------|-------|")
        for key, value in data.items():
            formatted_value = _format_value(value)
            lines.append(f"| {key} | {formatted_value} |")
    else:
        max_key_len = max(len(str(k)) for k in data.keys())
        for key, value in data.items():
            formatted_value = _format_value(value)
            lines.append(f"{key:<{max_key_len}}: {formatted_value}")

    return "\n".join(lines)


def _format_value(value: Any) -> str:
    """Format a single value for display."""
    if isinstance(value, float):
        if abs(value) < 0.01 or abs(value) >= 1000000:
            return f"{value:.2e}"
        return f"{value:,.2f}"
    elif isinstance(value, int):
        return f"{value:,}"
    elif isinstance(value, list):
        if len(value) > 5:
            return f"[{', '.join(str(v) for v in value[:5])}, ...]"
        return str(value)
    elif isinstance(value, dict):
        if len(value) > 3:
            keys = list(value.keys())[:3]
            return f"{{{', '.join(f'{k}: ...' for k in keys)}, ...}}"
        return str(value)
    else:
        return str(value)


def format_dataframe_info(df: pd.DataFrame) -> str:
    """
    Format DataFrame info similar to df.info().

    Args:
        df: DataFrame to describe

    Returns:
        Formatted info string
    """
    lines = []
    lines.append(f"DataFrame: {len(df)} rows × {len(df.columns)} columns")
    lines.append("")

    # Column info
    lines.append(f"{'Column':<30} {'Type':<15} {'Non-Null':<12} {'Null %':<8}")
    lines.append("-" * 70)

    for col in df.columns:
        dtype = str(df[col].dtype)
        non_null = df[col].notna().sum()
        null_pct = df[col].isna().mean() * 100
        lines.append(f"{col[:30]:<30} {dtype:<15} {non_null:<12} {null_pct:>6.1f}%")

    lines.append("")
    lines.append(f"Memory usage: {format_bytes(df.memory_usage(deep=True).sum())}")

    return "\n".join(lines)


def highlight_values(
    df: pd.DataFrame,
    column: str,
    condition: str,
    threshold: float,
    highlight: str = "*"
) -> pd.DataFrame:
    """
    Add highlight markers to values meeting a condition.

    Args:
        df: DataFrame
        column: Column to check
        condition: 'gt', 'lt', 'gte', 'lte', 'eq'
        threshold: Threshold value
        highlight: Marker to add

    Returns:
        DataFrame with highlighted column
    """
    df = df.copy()

    conditions = {
        "gt": lambda x: x > threshold,
        "lt": lambda x: x < threshold,
        "gte": lambda x: x >= threshold,
        "lte": lambda x: x <= threshold,
        "eq": lambda x: x == threshold,
    }

    if condition not in conditions:
        raise ValueError(f"Unknown condition: {condition}")

    mask = conditions[condition](df[column])
    df[column] = df[column].astype(str)
    df.loc[mask, column] = df.loc[mask, column] + highlight

    return df
