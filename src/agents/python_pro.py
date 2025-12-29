"""
Python Pro Agent

Specialized agent for optimizing Python code for data processing,
with focus on entertainment/streaming data workloads.
"""

import ast
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd

from .base import AnalysisResult, AnalysisStatus, BaseAnalyticsAgent


@dataclass
class PerformanceMetrics:
    """Container for performance metrics."""
    operation: str
    original_time: float
    optimized_time: float
    speedup: float
    memory_saved: float = 0.0
    recommendations: List[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "operation": self.operation,
            "original_time_ms": round(self.original_time * 1000, 2),
            "optimized_time_ms": round(self.optimized_time * 1000, 2),
            "speedup": f"{self.speedup:.2f}x",
            "memory_saved_mb": round(self.memory_saved, 2),
            "recommendations": self.recommendations
        }


@dataclass
class CodeOptimization:
    """Code optimization suggestion."""
    issue: str
    severity: str  # 'high', 'medium', 'low'
    original_code: str
    optimized_code: str
    explanation: str
    estimated_speedup: float

    def to_dict(self) -> dict:
        return self.__dict__


class PythonProAgent(BaseAnalyticsAgent):
    """
    Python Pro agent for code optimization and performance tuning.

    Capabilities:
    - Optimize pandas operations for music/video data processing
    - Vectorize operations for better performance
    - Memory optimization for large streaming datasets
    - Parallel processing recommendations
    - Code profiling and bottleneck detection
    """

    def __init__(self):
        super().__init__(
            name="Python Pro Agent",
            description="Optimizes Python code for data processing"
        )
        self._benchmarks: List[PerformanceMetrics] = []
        self._optimizations: List[CodeOptimization] = []

    def analyze(self, **kwargs) -> AnalysisResult:
        """Analyze data operations for optimization opportunities."""
        validation = self.validate_data()
        if validation.status == AnalysisStatus.ERROR:
            return validation

        try:
            # Profile data operations
            profile = self._profile_dataframe_operations()
            optimizations = self._identify_optimizations()
            memory_report = self._analyze_memory_usage()

            return AnalysisResult(
                status=AnalysisStatus.SUCCESS,
                message="Code optimization analysis complete",
                data={
                    "profile": profile,
                    "optimizations": optimizations,
                    "memory_report": memory_report,
                },
                metadata=self._metadata
            )
        except Exception as e:
            return AnalysisResult(
                status=AnalysisStatus.ERROR,
                message=f"Analysis failed: {str(e)}",
                errors=[str(e)]
            )

    # ==================== PERFORMANCE PROFILING ====================

    def _profile_dataframe_operations(self) -> Dict[str, Any]:
        """Profile common DataFrame operations."""
        profile = {"operations": []}

        # Test various operations
        operations = [
            ("column_access", lambda: self._data.iloc[:, 0]),
            ("filtering", lambda: self._data[self._data.iloc[:, 0].notna()]),
            ("aggregation", lambda: self._data.select_dtypes(include=[np.number]).sum()),
            ("sorting", lambda: self._data.sort_values(self._data.columns[0])),
            ("groupby", lambda: self._data.groupby(self._data.columns[0]).size() if self._data.columns[0] else None),
        ]

        for name, op in operations:
            try:
                start = time.perf_counter()
                op()
                elapsed = time.perf_counter() - start
                profile["operations"].append({
                    "name": name,
                    "time_ms": round(elapsed * 1000, 2),
                    "status": "ok"
                })
            except Exception as e:
                profile["operations"].append({
                    "name": name,
                    "status": "error",
                    "error": str(e)
                })

        return profile

    def _identify_optimizations(self) -> List[Dict[str, Any]]:
        """Identify optimization opportunities."""
        optimizations = []

        # Check data types
        for col in self._data.columns:
            dtype = self._data[col].dtype

            # Object columns that could be categorical
            if dtype == "object":
                unique_ratio = self._data[col].nunique() / len(self._data)
                if unique_ratio < 0.5:
                    optimizations.append({
                        "type": "dtype_optimization",
                        "column": col,
                        "current_dtype": "object",
                        "suggested_dtype": "category",
                        "reason": f"Low cardinality ({unique_ratio:.1%} unique)",
                        "memory_savings_estimate": "50-90%"
                    })

            # Int64 that could be smaller
            elif dtype == "int64":
                max_val = self._data[col].max()
                min_val = self._data[col].min()
                if min_val >= 0 and max_val < 256:
                    optimizations.append({
                        "type": "dtype_optimization",
                        "column": col,
                        "current_dtype": "int64",
                        "suggested_dtype": "uint8",
                        "reason": f"Values fit in uint8 range",
                        "memory_savings_estimate": "87.5%"
                    })
                elif min_val >= -128 and max_val < 128:
                    optimizations.append({
                        "type": "dtype_optimization",
                        "column": col,
                        "current_dtype": "int64",
                        "suggested_dtype": "int8",
                        "memory_savings_estimate": "87.5%"
                    })

            # Float64 that could be float32
            elif dtype == "float64":
                optimizations.append({
                    "type": "dtype_optimization",
                    "column": col,
                    "current_dtype": "float64",
                    "suggested_dtype": "float32",
                    "reason": "Most ML applications don't need float64 precision",
                    "memory_savings_estimate": "50%"
                })

        return optimizations

    def _analyze_memory_usage(self) -> Dict[str, Any]:
        """Analyze memory usage of DataFrame."""
        memory_usage = self._data.memory_usage(deep=True)

        report = {
            "total_mb": round(memory_usage.sum() / 1024 / 1024, 2),
            "by_column": {},
            "by_dtype": {}
        }

        for col in self._data.columns:
            report["by_column"][col] = {
                "bytes": int(memory_usage[col]),
                "mb": round(memory_usage[col] / 1024 / 1024, 4),
                "dtype": str(self._data[col].dtype)
            }

        # Group by dtype
        for dtype in self._data.dtypes.unique():
            cols = self._data.select_dtypes(include=[dtype]).columns
            total = sum(memory_usage[col] for col in cols)
            report["by_dtype"][str(dtype)] = {
                "columns": len(cols),
                "bytes": int(total),
                "mb": round(total / 1024 / 1024, 2)
            }

        return report

    # ==================== OPTIMIZATION OPERATIONS ====================

    def optimize_dataframe(
        self,
        inplace: bool = False,
        aggressive: bool = False
    ) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        """
        Optimize DataFrame for memory and performance.

        Args:
            inplace: Modify original DataFrame
            aggressive: Apply aggressive optimizations

        Returns:
            Tuple of (optimized DataFrame, optimization report)
        """
        df = self._data if inplace else self._data.copy()
        original_memory = df.memory_usage(deep=True).sum()
        changes = []

        # Optimize integer columns
        for col in df.select_dtypes(include=["int"]).columns:
            col_min, col_max = df[col].min(), df[col].max()

            if col_min >= 0:
                if col_max < 256:
                    df[col] = df[col].astype("uint8")
                    changes.append(f"{col}: int64 -> uint8")
                elif col_max < 65536:
                    df[col] = df[col].astype("uint16")
                    changes.append(f"{col}: int64 -> uint16")
                elif col_max < 4294967296:
                    df[col] = df[col].astype("uint32")
                    changes.append(f"{col}: int64 -> uint32")
            else:
                if col_min >= -128 and col_max < 128:
                    df[col] = df[col].astype("int8")
                    changes.append(f"{col}: int64 -> int8")
                elif col_min >= -32768 and col_max < 32768:
                    df[col] = df[col].astype("int16")
                    changes.append(f"{col}: int64 -> int16")
                elif col_min >= -2147483648 and col_max < 2147483648:
                    df[col] = df[col].astype("int32")
                    changes.append(f"{col}: int64 -> int32")

        # Optimize float columns
        if aggressive:
            for col in df.select_dtypes(include=["float64"]).columns:
                df[col] = df[col].astype("float32")
                changes.append(f"{col}: float64 -> float32")

        # Convert low-cardinality object columns to category
        for col in df.select_dtypes(include=["object"]).columns:
            unique_ratio = df[col].nunique() / len(df)
            if unique_ratio < 0.5:
                df[col] = df[col].astype("category")
                changes.append(f"{col}: object -> category")

        new_memory = df.memory_usage(deep=True).sum()

        report = {
            "original_memory_mb": round(original_memory / 1024 / 1024, 2),
            "optimized_memory_mb": round(new_memory / 1024 / 1024, 2),
            "memory_saved_mb": round((original_memory - new_memory) / 1024 / 1024, 2),
            "reduction_pct": round((1 - new_memory / original_memory) * 100, 2),
            "changes": changes
        }

        if inplace:
            self._data = df

        return df, report

    def benchmark_operation(
        self,
        operation: Callable,
        iterations: int = 100,
        name: str = "operation"
    ) -> PerformanceMetrics:
        """
        Benchmark a data operation.

        Args:
            operation: Function to benchmark
            iterations: Number of iterations
            name: Name for the operation

        Returns:
            PerformanceMetrics object
        """
        times = []

        # Warm-up
        for _ in range(5):
            operation()

        # Benchmark
        for _ in range(iterations):
            start = time.perf_counter()
            operation()
            elapsed = time.perf_counter() - start
            times.append(elapsed)

        mean_time = np.mean(times)
        std_time = np.std(times)

        metrics = PerformanceMetrics(
            operation=name,
            original_time=mean_time,
            optimized_time=mean_time,  # Same since no optimization applied
            speedup=1.0,
            recommendations=[]
        )

        self._benchmarks.append(metrics)
        return metrics

    def compare_implementations(
        self,
        implementations: Dict[str, Callable],
        iterations: int = 100
    ) -> Dict[str, Any]:
        """
        Compare multiple implementations of the same operation.

        Args:
            implementations: Dict of name -> callable
            iterations: Benchmark iterations

        Returns:
            Comparison results
        """
        results = {}

        for name, impl in implementations.items():
            times = []

            # Warm-up
            for _ in range(5):
                impl()

            # Benchmark
            for _ in range(iterations):
                start = time.perf_counter()
                impl()
                elapsed = time.perf_counter() - start
                times.append(elapsed)

            results[name] = {
                "mean_ms": round(np.mean(times) * 1000, 4),
                "std_ms": round(np.std(times) * 1000, 4),
                "min_ms": round(np.min(times) * 1000, 4),
                "max_ms": round(np.max(times) * 1000, 4)
            }

        # Find fastest
        fastest = min(results.items(), key=lambda x: x[1]["mean_ms"])
        results["_fastest"] = fastest[0]

        # Calculate speedups relative to slowest
        slowest_time = max(r["mean_ms"] for r in results.values() if isinstance(r, dict))
        for name, data in results.items():
            if isinstance(data, dict):
                data["speedup_vs_slowest"] = round(slowest_time / data["mean_ms"], 2)

        return results

    # ==================== STREAMING DATA OPTIMIZATION ====================

    def optimize_streaming_aggregation(
        self,
        group_col: str,
        agg_col: str,
        agg_func: str = "sum"
    ) -> Dict[str, Any]:
        """
        Optimize aggregation for streaming data.

        Args:
            group_col: Column to group by
            agg_col: Column to aggregate
            agg_func: Aggregation function

        Returns:
            Optimized results and performance comparison
        """
        # Standard approach
        def standard_agg():
            return self._data.groupby(group_col)[agg_col].agg(agg_func)

        # Optimized with sorted data
        def sorted_agg():
            df_sorted = self._data.sort_values(group_col)
            return df_sorted.groupby(group_col, sort=False)[agg_col].agg(agg_func)

        # NumPy-based for numeric data
        def numpy_agg():
            if agg_func == "sum":
                groups = self._data.groupby(group_col)[agg_col]
                return groups.transform("sum").drop_duplicates()
            return standard_agg()

        comparison = self.compare_implementations({
            "standard": standard_agg,
            "sorted": sorted_agg,
            "numpy_based": numpy_agg
        }, iterations=50)

        return {
            "benchmark": comparison,
            "recommendation": f"Use '{comparison['_fastest']}' approach for best performance"
        }

    def generate_optimized_pipeline(
        self,
        operations: List[Dict[str, Any]]
    ) -> str:
        """
        Generate optimized Python code for a data pipeline.

        Args:
            operations: List of operation specifications

        Returns:
            Optimized Python code as string
        """
        code_lines = [
            "import pandas as pd",
            "import numpy as np",
            "",
            "def optimized_pipeline(df: pd.DataFrame) -> pd.DataFrame:",
            '    """Optimized data processing pipeline."""',
            "    # Optimize memory first",
            "    df = df.copy()",
            ""
        ]

        for op in operations:
            op_type = op.get("type")

            if op_type == "filter":
                col = op.get("column")
                condition = op.get("condition")
                code_lines.append(f"    # Filter: {col} {condition}")
                code_lines.append(f"    mask = df['{col}'] {condition}")
                code_lines.append(f"    df = df.loc[mask]")
                code_lines.append("")

            elif op_type == "groupby":
                group_col = op.get("group_by")
                agg = op.get("aggregations", {})
                code_lines.append(f"    # GroupBy aggregation")
                code_lines.append(f"    df = df.groupby('{group_col}', sort=False).agg({agg}).reset_index()")
                code_lines.append("")

            elif op_type == "transform":
                col = op.get("column")
                func = op.get("function")
                code_lines.append(f"    # Transform: {col}")
                code_lines.append(f"    df['{col}'] = df['{col}'].{func}")
                code_lines.append("")

            elif op_type == "merge":
                right_df = op.get("right_df")
                on = op.get("on")
                how = op.get("how", "inner")
                code_lines.append(f"    # Merge with {right_df}")
                code_lines.append(f"    df = pd.merge(df, {right_df}, on='{on}', how='{how}')")
                code_lines.append("")

        code_lines.append("    return df")

        return "\n".join(code_lines)

    def suggest_vectorization(
        self,
        code_snippet: str
    ) -> List[CodeOptimization]:
        """
        Suggest vectorization improvements for code.

        Args:
            code_snippet: Python code to analyze

        Returns:
            List of optimization suggestions
        """
        suggestions = []

        # Check for iterrows
        if "iterrows" in code_snippet:
            suggestions.append(CodeOptimization(
                issue="Using iterrows() - extremely slow",
                severity="high",
                original_code="for idx, row in df.iterrows():",
                optimized_code="df.apply(lambda row: ..., axis=1)  # or vectorized operations",
                explanation="iterrows() is slow. Use vectorized operations or apply()",
                estimated_speedup=100.0
            ))

        # Check for iloc in loop
        if "iloc" in code_snippet and "for" in code_snippet:
            suggestions.append(CodeOptimization(
                issue="Using iloc in loop",
                severity="high",
                original_code="for i in range(len(df)):\n    df.iloc[i]",
                optimized_code="df.values  # or df['col'].values for numpy array access",
                explanation="Accessing iloc in a loop is slow. Use vectorized operations",
                estimated_speedup=50.0
            ))

        # Check for append in loop
        if "append" in code_snippet and "for" in code_snippet:
            suggestions.append(CodeOptimization(
                issue="Using append() in loop",
                severity="high",
                original_code="for item in items:\n    df = df.append(row)",
                optimized_code="rows = []\nfor item in items:\n    rows.append(row)\ndf = pd.DataFrame(rows)",
                explanation="DataFrame.append() in a loop is O(n²). Collect rows in a list first.",
                estimated_speedup=100.0
            ))

        # Check for apply that could be vectorized
        if "apply" in code_snippet:
            suggestions.append(CodeOptimization(
                issue="Consider vectorizing apply()",
                severity="medium",
                original_code="df['col'].apply(lambda x: x * 2)",
                optimized_code="df['col'] * 2",
                explanation="Many apply() operations can be replaced with vectorized operations",
                estimated_speedup=10.0
            ))

        self._optimizations.extend(suggestions)
        return suggestions

    def get_streaming_data_tips(self) -> List[str]:
        """Get optimization tips for streaming data processing."""
        tips = [
            "Use chunked reading with pd.read_csv(chunksize=N) for large files",
            "Process data in chunks to manage memory: for chunk in pd.read_csv(..., chunksize=10000)",
            "Use categorical dtypes for repeated string values (genre, artist_name, etc.)",
            "Sort data by grouping column before groupby operations",
            "Use numba @jit decorator for custom numerical operations",
            "Consider using Dask for out-of-memory datasets",
            "Use pyarrow/parquet for faster I/O on large datasets",
            "Pre-allocate arrays instead of growing them in loops",
            "Use df.eval() and df.query() for complex expressions",
            "Enable copy-on-write with pd.options.mode.copy_on_write = True"
        ]

        # Add data-specific tips
        if self._data is not None:
            if len(self._data) > 1000000:
                tips.insert(0, f"Large dataset ({len(self._data):,} rows): Consider using Dask or Vaex")

            object_cols = self._data.select_dtypes(include=["object"]).columns
            if len(object_cols) > 0:
                tips.insert(0, f"Convert {len(object_cols)} object columns to category for memory savings")

        return tips

    def get_benchmarks(self) -> List[Dict]:
        """Get all benchmark results."""
        return [b.to_dict() for b in self._benchmarks]

    def get_optimizations(self) -> List[Dict]:
        """Get all optimization suggestions."""
        return [o.to_dict() for o in self._optimizations]
