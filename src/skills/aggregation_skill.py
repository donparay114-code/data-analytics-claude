"""
Aggregation Skill

Data aggregation and summarization capabilities.
"""

from typing import Any, Callable, Dict, List, Optional, Union

import pandas as pd
import numpy as np

from .base_skill import BaseSkill, SkillResult


class AggregationSkill(BaseSkill):
    """
    Skill for data aggregation operations.

    Operations:
    - Group by aggregations
    - Rolling aggregations
    - Pivot tables
    - Cross tabulations
    - Custom aggregations
    """

    def __init__(self):
        super().__init__(
            name="Aggregation Skill",
            description="Perform data aggregation and summarization"
        )

    def execute(
        self,
        operation: str,
        **kwargs
    ) -> SkillResult:
        """Execute an aggregation operation."""
        operations = {
            "groupby": self.groupby_aggregate,
            "rolling": self.rolling_aggregate,
            "pivot": self.pivot_table,
            "crosstab": self.cross_tabulation,
            "resample": self.time_resample,
            "window": self.window_function,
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

    def groupby_aggregate(
        self,
        df: pd.DataFrame,
        by: Union[str, List[str]],
        agg: Dict[str, Union[str, List[str], Callable]],
        dropna: bool = True,
        sort: bool = True
    ) -> SkillResult:
        """
        Perform group by aggregation.

        Args:
            df: DataFrame to aggregate
            by: Column(s) to group by
            agg: Aggregation specification {column: function(s)}
            dropna: Drop NA values in grouping columns
            sort: Sort by group keys

        Returns:
            SkillResult with aggregated DataFrame
        """
        result = df.groupby(by, dropna=dropna, sort=sort).agg(agg)

        # Flatten multi-level columns if needed
        if isinstance(result.columns, pd.MultiIndex):
            result.columns = ["_".join(col).strip() for col in result.columns.values]

        result = result.reset_index()

        return SkillResult(
            success=True,
            message=f"Grouped by {by}, {len(result)} groups",
            data=result,
            metadata={
                "group_columns": by if isinstance(by, list) else [by],
                "aggregations": list(agg.keys()),
                "group_count": len(result)
            }
        )

    def rolling_aggregate(
        self,
        df: pd.DataFrame,
        column: str,
        window: int,
        functions: List[str] = ["mean"],
        min_periods: int = 1,
        center: bool = False
    ) -> SkillResult:
        """
        Perform rolling window aggregation.

        Args:
            df: DataFrame
            column: Column to aggregate
            window: Window size
            functions: Aggregation functions ('mean', 'sum', 'std', etc.)
            min_periods: Minimum observations required
            center: Center the window

        Returns:
            SkillResult with rolling aggregations added
        """
        result = df.copy()
        rolling = result[column].rolling(window=window, min_periods=min_periods, center=center)

        for func in functions:
            if hasattr(rolling, func):
                result[f"{column}_rolling_{func}_{window}"] = getattr(rolling, func)()
            else:
                result[f"{column}_rolling_{func}_{window}"] = rolling.apply(func)

        return SkillResult(
            success=True,
            message=f"Added {len(functions)} rolling aggregations with window={window}",
            data=result,
            metadata={
                "column": column,
                "window": window,
                "functions": functions
            }
        )

    def pivot_table(
        self,
        df: pd.DataFrame,
        values: Union[str, List[str]],
        index: Union[str, List[str]],
        columns: Union[str, List[str]],
        aggfunc: str = "mean",
        fill_value: Optional[Any] = None,
        margins: bool = False
    ) -> SkillResult:
        """
        Create a pivot table.

        Args:
            df: DataFrame to pivot
            values: Column(s) to aggregate
            index: Column(s) for rows
            columns: Column(s) for columns
            aggfunc: Aggregation function
            fill_value: Value to fill missing cells
            margins: Add row/column totals

        Returns:
            SkillResult with pivot table
        """
        result = pd.pivot_table(
            df,
            values=values,
            index=index,
            columns=columns,
            aggfunc=aggfunc,
            fill_value=fill_value,
            margins=margins
        )

        return SkillResult(
            success=True,
            message=f"Created pivot table: {result.shape[0]} rows x {result.shape[1]} columns",
            data=result.reset_index(),
            metadata={
                "values": values,
                "index": index,
                "columns": columns,
                "aggfunc": aggfunc
            }
        )

    def cross_tabulation(
        self,
        df: pd.DataFrame,
        index: str,
        columns: str,
        values: Optional[str] = None,
        aggfunc: str = "count",
        normalize: Optional[str] = None,
        margins: bool = False
    ) -> SkillResult:
        """
        Create a cross-tabulation.

        Args:
            df: DataFrame
            index: Column for rows
            columns: Column for columns
            values: Optional values column
            aggfunc: Aggregation function
            normalize: 'all', 'index', 'columns', or None
            margins: Add row/column totals

        Returns:
            SkillResult with cross-tabulation
        """
        kwargs = {
            "index": df[index],
            "columns": df[columns],
            "margins": margins,
            "normalize": normalize
        }

        if values:
            kwargs["values"] = df[values]
            kwargs["aggfunc"] = aggfunc

        result = pd.crosstab(**kwargs)

        return SkillResult(
            success=True,
            message=f"Cross-tabulation: {index} x {columns}",
            data=result.reset_index(),
            metadata={
                "index": index,
                "columns": columns,
                "shape": result.shape
            }
        )

    def time_resample(
        self,
        df: pd.DataFrame,
        date_column: str,
        rule: str,
        agg: Dict[str, Union[str, List[str]]],
        closed: str = "right",
        label: str = "right"
    ) -> SkillResult:
        """
        Resample time series data.

        Args:
            df: DataFrame with datetime column
            date_column: Name of datetime column
            rule: Resampling frequency ('D', 'W', 'M', 'Q', 'Y', etc.)
            agg: Aggregation specification
            closed: Which side of interval is closed
            label: Which edge to label

        Returns:
            SkillResult with resampled data
        """
        # Ensure datetime index
        df_indexed = df.set_index(pd.to_datetime(df[date_column]))

        result = df_indexed.resample(rule, closed=closed, label=label).agg(agg)

        # Flatten columns if needed
        if isinstance(result.columns, pd.MultiIndex):
            result.columns = ["_".join(col).strip() for col in result.columns.values]

        result = result.reset_index()
        result = result.rename(columns={result.columns[0]: date_column})

        return SkillResult(
            success=True,
            message=f"Resampled to {rule} frequency, {len(result)} periods",
            data=result,
            metadata={
                "rule": rule,
                "periods": len(result)
            }
        )

    def window_function(
        self,
        df: pd.DataFrame,
        column: str,
        window_type: str,
        partition_by: Optional[List[str]] = None,
        order_by: Optional[str] = None,
        **kwargs
    ) -> SkillResult:
        """
        Apply window functions.

        Args:
            df: DataFrame
            column: Column to apply window function to
            window_type: Type of window function:
                - 'rank': Row rank within partition
                - 'dense_rank': Dense rank
                - 'row_number': Row number
                - 'cumsum': Cumulative sum
                - 'cummax': Cumulative max
                - 'cummin': Cumulative min
                - 'lag': Previous value
                - 'lead': Next value
                - 'pct_change': Percentage change
            partition_by: Columns to partition by
            order_by: Column to order by within partition
            **kwargs: Additional arguments for specific functions

        Returns:
            SkillResult with window function applied
        """
        result = df.copy()

        if order_by:
            result = result.sort_values(order_by)

        if partition_by:
            grouped = result.groupby(partition_by)[column]
        else:
            grouped = result[column]

        new_col = f"{column}_{window_type}"

        if window_type == "rank":
            result[new_col] = grouped.rank(method="min")
        elif window_type == "dense_rank":
            result[new_col] = grouped.rank(method="dense")
        elif window_type == "row_number":
            if partition_by:
                result[new_col] = grouped.cumcount() + 1
            else:
                result[new_col] = range(1, len(result) + 1)
        elif window_type == "cumsum":
            result[new_col] = grouped.cumsum()
        elif window_type == "cummax":
            result[new_col] = grouped.cummax()
        elif window_type == "cummin":
            result[new_col] = grouped.cummin()
        elif window_type == "lag":
            periods = kwargs.get("periods", 1)
            result[new_col] = grouped.shift(periods)
        elif window_type == "lead":
            periods = kwargs.get("periods", 1)
            result[new_col] = grouped.shift(-periods)
        elif window_type == "pct_change":
            result[new_col] = grouped.pct_change()
        else:
            return SkillResult(
                success=False,
                message=f"Unknown window type: {window_type}",
                error="Valid types: rank, dense_rank, row_number, cumsum, cummax, cummin, lag, lead, pct_change"
            )

        return SkillResult(
            success=True,
            message=f"Applied {window_type} window function",
            data=result,
            metadata={
                "window_type": window_type,
                "column": column,
                "new_column": new_col,
                "partition_by": partition_by
            }
        )

    def multi_aggregate(
        self,
        df: pd.DataFrame,
        aggregations: List[Dict[str, Any]]
    ) -> SkillResult:
        """
        Perform multiple aggregations and combine results.

        Args:
            df: DataFrame
            aggregations: List of aggregation specs, each containing:
                - name: Result name
                - by: Group by columns
                - agg: Aggregation dict

        Returns:
            SkillResult with all aggregation results
        """
        results = {}

        for spec in aggregations:
            name = spec.get("name", f"agg_{len(results)}")
            by = spec.get("by")
            agg = spec.get("agg")

            if by and agg:
                agg_result = df.groupby(by).agg(agg)
                if isinstance(agg_result.columns, pd.MultiIndex):
                    agg_result.columns = ["_".join(col).strip() for col in agg_result.columns.values]
                results[name] = agg_result.reset_index()

        return SkillResult(
            success=True,
            message=f"Computed {len(results)} aggregations",
            data=results,
            metadata={"aggregation_names": list(results.keys())}
        )
