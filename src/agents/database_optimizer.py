"""
Database Optimizer Agent

Specialized agent for optimizing database operations and handling
large-scale viewership/streaming data.
"""

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple, Union
from datetime import datetime

import numpy as np
import pandas as pd

from .base import AnalysisResult, AnalysisStatus, BaseAnalyticsAgent


@dataclass
class QueryOptimization:
    """Query optimization suggestion."""
    original_query: str
    optimized_query: str
    explanation: str
    estimated_improvement: str
    index_suggestions: List[str]

    def to_dict(self) -> dict:
        return self.__dict__


@dataclass
class IndexRecommendation:
    """Database index recommendation."""
    table: str
    columns: List[str]
    index_type: str
    reason: str
    priority: str  # 'high', 'medium', 'low'

    def to_dict(self) -> dict:
        return self.__dict__


@dataclass
class PartitionStrategy:
    """Table partitioning strategy."""
    column: str
    partition_type: str  # 'range', 'list', 'hash'
    partitions: List[Dict[str, Any]]
    estimated_improvement: str

    def to_dict(self) -> dict:
        return self.__dict__


class DatabaseOptimizerAgent(BaseAnalyticsAgent):
    """
    Database Optimizer agent for handling large-scale streaming data.

    Capabilities:
    - Query optimization for viewership data
    - Index recommendations
    - Partitioning strategies for millions of records
    - Data archival strategies
    - Performance monitoring queries
    """

    def __init__(self):
        super().__init__(
            name="Database Optimizer Agent",
            description="Optimizes database operations for large-scale data"
        )
        self._query_optimizations: List[QueryOptimization] = []
        self._index_recommendations: List[IndexRecommendation] = []

    def analyze(self, **kwargs) -> AnalysisResult:
        """Analyze data for database optimization opportunities."""
        validation = self.validate_data()
        if validation.status == AnalysisStatus.ERROR:
            return validation

        try:
            analysis = {
                "table_analysis": self._analyze_table_structure(),
                "index_recommendations": self._generate_index_recommendations(),
                "partition_strategy": self._suggest_partitioning(),
                "query_patterns": self._analyze_query_patterns(),
            }

            return AnalysisResult(
                status=AnalysisStatus.SUCCESS,
                message="Database optimization analysis complete",
                data=analysis,
                metadata=self._metadata
            )
        except Exception as e:
            return AnalysisResult(
                status=AnalysisStatus.ERROR,
                message=f"Analysis failed: {str(e)}",
                errors=[str(e)]
            )

    # ==================== TABLE ANALYSIS ====================

    def _analyze_table_structure(self) -> Dict[str, Any]:
        """Analyze table structure for optimization opportunities."""
        analysis = {
            "row_count": len(self._data),
            "column_count": len(self._data.columns),
            "estimated_size_mb": round(self._data.memory_usage(deep=True).sum() / 1024 / 1024, 2),
            "columns": [],
            "issues": [],
            "recommendations": []
        }

        for col in self._data.columns:
            col_info = {
                "name": col,
                "dtype": str(self._data[col].dtype),
                "null_count": int(self._data[col].isnull().sum()),
                "null_pct": round(self._data[col].isnull().mean() * 100, 2),
                "unique_count": int(self._data[col].nunique()),
                "cardinality": round(self._data[col].nunique() / len(self._data), 4)
            }
            analysis["columns"].append(col_info)

            # Check for issues
            if col_info["null_pct"] > 50:
                analysis["issues"].append(f"Column '{col}' has {col_info['null_pct']}% NULL values")

            if col_info["cardinality"] < 0.01 and self._data[col].dtype == "object":
                analysis["recommendations"].append(
                    f"Consider ENUM or lookup table for '{col}' (low cardinality: {col_info['unique_count']} unique values)"
                )

        # Size recommendations
        if analysis["row_count"] > 10000000:
            analysis["recommendations"].append("Consider partitioning - table has >10M rows")

        if analysis["estimated_size_mb"] > 1000:
            analysis["recommendations"].append("Consider data archival strategy - table exceeds 1GB")

        return analysis

    def _generate_index_recommendations(self) -> List[Dict[str, Any]]:
        """Generate index recommendations based on data patterns."""
        recommendations = []

        # Check for potential primary key columns
        for col in self._data.columns:
            if "id" in col.lower():
                if self._data[col].nunique() == len(self._data):
                    recommendations.append(IndexRecommendation(
                        table="analyzed_table",
                        columns=[col],
                        index_type="PRIMARY KEY",
                        reason="Unique identifier column",
                        priority="high"
                    ))

        # Check for foreign key candidates
        for col in self._data.columns:
            if col.endswith("_id") and col not in [r.columns[0] for r in recommendations if r.index_type == "PRIMARY KEY"]:
                recommendations.append(IndexRecommendation(
                    table="analyzed_table",
                    columns=[col],
                    index_type="INDEX",
                    reason="Foreign key candidate - frequently used in JOINs",
                    priority="high"
                ))

        # Check for datetime columns (common in WHERE clauses)
        for col in self._data.select_dtypes(include=["datetime64"]).columns:
            recommendations.append(IndexRecommendation(
                table="analyzed_table",
                columns=[col],
                index_type="INDEX",
                reason="Datetime column - commonly used in range queries",
                priority="high"
            ))

        # Check for low-cardinality columns (good for composite indexes)
        low_cardinality_cols = []
        for col in self._data.columns:
            cardinality = self._data[col].nunique() / len(self._data)
            if 0.01 < cardinality < 0.1:
                low_cardinality_cols.append(col)

        if len(low_cardinality_cols) >= 2:
            recommendations.append(IndexRecommendation(
                table="analyzed_table",
                columns=low_cardinality_cols[:3],
                index_type="COMPOSITE INDEX",
                reason="Low-cardinality columns suitable for composite index",
                priority="medium"
            ))

        self._index_recommendations = recommendations
        return [r.to_dict() for r in recommendations]

    def _suggest_partitioning(self) -> Dict[str, Any]:
        """Suggest partitioning strategy."""
        if len(self._data) < 1000000:
            return {"recommendation": "Partitioning not necessary for current data size"}

        suggestions = []

        # Check for datetime columns - best for range partitioning
        datetime_cols = self._data.select_dtypes(include=["datetime64"]).columns
        if len(datetime_cols) > 0:
            col = datetime_cols[0]
            date_range = self._data[col].max() - self._data[col].min()

            if date_range.days > 365:
                suggestions.append(PartitionStrategy(
                    column=col,
                    partition_type="RANGE",
                    partitions=[
                        {"name": "p_historical", "condition": f"{col} < '2023-01-01'"},
                        {"name": "p_2023", "condition": f"{col} >= '2023-01-01' AND {col} < '2024-01-01'"},
                        {"name": "p_2024", "condition": f"{col} >= '2024-01-01' AND {col} < '2025-01-01'"},
                        {"name": "p_current", "condition": f"{col} >= '2025-01-01'"},
                    ],
                    estimated_improvement="50-80% faster range queries"
                ))

        # Check for categorical columns - good for list partitioning
        for col in self._data.columns:
            if self._data[col].dtype == "object":
                unique_count = self._data[col].nunique()
                if 2 <= unique_count <= 20:
                    values = self._data[col].unique().tolist()
                    suggestions.append(PartitionStrategy(
                        column=col,
                        partition_type="LIST",
                        partitions=[
                            {"name": f"p_{str(v)[:20]}", "values": [v]}
                            for v in values[:10]
                        ],
                        estimated_improvement="30-50% faster filtered queries"
                    ))
                    break

        # Hash partitioning for high-cardinality columns
        for col in self._data.columns:
            if "id" in col.lower() and self._data[col].nunique() > 10000:
                suggestions.append(PartitionStrategy(
                    column=col,
                    partition_type="HASH",
                    partitions=[
                        {"name": f"p_{i}", "modulus": 8, "remainder": i}
                        for i in range(8)
                    ],
                    estimated_improvement="Even data distribution, parallel query execution"
                ))
                break

        return {
            "row_count": len(self._data),
            "partitioning_recommended": len(self._data) > 1000000,
            "strategies": [s.to_dict() for s in suggestions]
        }

    def _analyze_query_patterns(self) -> Dict[str, Any]:
        """Analyze common query patterns and suggest optimizations."""
        patterns = {
            "common_filters": [],
            "common_aggregations": [],
            "join_candidates": [],
            "optimization_tips": []
        }

        # Identify common filter columns
        datetime_cols = list(self._data.select_dtypes(include=["datetime64"]).columns)
        categorical_cols = [
            col for col in self._data.columns
            if self._data[col].dtype == "object" and self._data[col].nunique() < 100
        ]

        patterns["common_filters"] = datetime_cols + categorical_cols[:5]

        # Identify aggregation columns
        numeric_cols = list(self._data.select_dtypes(include=[np.number]).columns)
        patterns["common_aggregations"] = numeric_cols[:5]

        # Identify join candidates (ID columns)
        patterns["join_candidates"] = [col for col in self._data.columns if "_id" in col.lower()]

        # Generate optimization tips
        if len(self._data) > 1000000:
            patterns["optimization_tips"].append("Use LIMIT clauses when testing queries")
            patterns["optimization_tips"].append("Consider materialized views for complex aggregations")

        if len(datetime_cols) > 0:
            patterns["optimization_tips"].append("Use date range conditions on indexed datetime columns")

        if len(patterns["join_candidates"]) > 2:
            patterns["optimization_tips"].append("Ensure foreign key columns are indexed for JOINs")

        return patterns

    # ==================== QUERY OPTIMIZATION ====================

    def optimize_query(
        self,
        query: str,
        table_name: str = "viewership_data"
    ) -> QueryOptimization:
        """
        Analyze and optimize a SQL query.

        Args:
            query: SQL query to optimize
            table_name: Name of the main table

        Returns:
            QueryOptimization object
        """
        optimized = query
        explanations = []
        index_suggestions = []

        query_upper = query.upper()

        # Check for SELECT *
        if "SELECT *" in query_upper:
            # Get actual columns
            columns = ", ".join(self._data.columns[:10])
            optimized = optimized.replace("SELECT *", f"SELECT {columns}")
            explanations.append("Replaced SELECT * with specific columns")

        # Check for missing WHERE clause on large tables
        if "WHERE" not in query_upper and len(self._data) > 100000:
            explanations.append("Consider adding WHERE clause for large table")

        # Check for ORDER BY without LIMIT
        if "ORDER BY" in query_upper and "LIMIT" not in query_upper:
            optimized += " LIMIT 1000"
            explanations.append("Added LIMIT clause to ORDER BY query")

        # Check for functions on indexed columns
        if "WHERE" in query_upper:
            # Look for function calls on columns
            import re
            functions = re.findall(r'(YEAR|MONTH|DAY|DATE|UPPER|LOWER)\s*\((\w+)\)', query_upper)
            for func, col in functions:
                explanations.append(f"Avoid using {func}() on column {col} - prevents index usage")
                index_suggestions.append(f"Consider computed column for {func}({col})")

        # Check for OR conditions
        or_count = query_upper.count(" OR ")
        if or_count > 2:
            explanations.append("Multiple OR conditions may prevent index usage - consider UNION")

        # Check for NOT IN / NOT EXISTS
        if "NOT IN" in query_upper:
            explanations.append("Consider replacing NOT IN with LEFT JOIN ... IS NULL for better performance")

        # Check for implicit conversions
        if "= '" in query and "id" in query.lower():
            explanations.append("Possible implicit type conversion - ensure data types match")

        optimization = QueryOptimization(
            original_query=query,
            optimized_query=optimized,
            explanation="; ".join(explanations) if explanations else "Query looks optimized",
            estimated_improvement="10-50% depending on data size" if explanations else "N/A",
            index_suggestions=index_suggestions
        )

        self._query_optimizations.append(optimization)
        return optimization

    def generate_efficient_queries(
        self,
        query_type: str = "viewership"
    ) -> Dict[str, str]:
        """
        Generate efficient query templates for common operations.

        Args:
            query_type: Type of queries ('viewership', 'streaming', 'analytics')

        Returns:
            Dictionary of query templates
        """
        if query_type == "viewership":
            return {
                "daily_views": """
SELECT
    DATE(view_timestamp) as view_date,
    content_id,
    COUNT(*) as view_count,
    COUNT(DISTINCT user_id) as unique_viewers,
    SUM(watch_duration_seconds) as total_watch_time
FROM viewership_data
WHERE view_timestamp >= :start_date
  AND view_timestamp < :end_date
GROUP BY DATE(view_timestamp), content_id
ORDER BY view_date, view_count DESC;
""",
                "top_content": """
SELECT
    content_id,
    title,
    SUM(view_count) as total_views,
    AVG(completion_rate) as avg_completion
FROM viewership_data v
JOIN content c ON v.content_id = c.id
WHERE view_timestamp >= DATE_SUB(CURRENT_DATE, INTERVAL 30 DAY)
GROUP BY content_id, title
ORDER BY total_views DESC
LIMIT 100;
""",
                "user_retention": """
WITH user_cohorts AS (
    SELECT
        user_id,
        DATE(MIN(view_timestamp)) as cohort_date
    FROM viewership_data
    GROUP BY user_id
)
SELECT
    cohort_date,
    COUNT(DISTINCT uc.user_id) as cohort_size,
    COUNT(DISTINCT CASE WHEN DATEDIFF(v.view_timestamp, uc.cohort_date) BETWEEN 1 AND 7
                        THEN v.user_id END) as week1_retained
FROM user_cohorts uc
LEFT JOIN viewership_data v ON uc.user_id = v.user_id
GROUP BY cohort_date;
"""
            }

        elif query_type == "streaming":
            return {
                "hourly_streams": """
SELECT
    DATE(played_at) as play_date,
    HOUR(played_at) as play_hour,
    COUNT(*) as stream_count,
    COUNT(DISTINCT user_id) as unique_listeners
FROM streaming_data
WHERE played_at >= :start_date
GROUP BY DATE(played_at), HOUR(played_at)
ORDER BY play_date, play_hour;
""",
                "popular_tracks": """
SELECT
    track_id,
    track_name,
    artist_name,
    COUNT(*) as play_count,
    COUNT(DISTINCT user_id) as unique_listeners,
    SUM(duration_ms) / 1000 / 60 as total_minutes_played
FROM streaming_data
WHERE played_at >= DATE_SUB(CURRENT_DATE, INTERVAL 7 DAY)
GROUP BY track_id, track_name, artist_name
ORDER BY play_count DESC
LIMIT 100;
""",
                "user_listening_patterns": """
SELECT
    user_id,
    DAYOFWEEK(played_at) as day_of_week,
    AVG(HOUR(played_at)) as avg_listen_hour,
    COUNT(*) as total_plays,
    COUNT(DISTINCT track_id) as unique_tracks
FROM streaming_data
WHERE played_at >= DATE_SUB(CURRENT_DATE, INTERVAL 30 DAY)
GROUP BY user_id, DAYOFWEEK(played_at);
"""
            }

        return {}

    # ==================== LARGE SCALE OPERATIONS ====================

    def generate_batch_processing_queries(
        self,
        operation: str,
        batch_size: int = 10000
    ) -> List[str]:
        """
        Generate queries for batch processing large datasets.

        Args:
            operation: Type of operation ('archive', 'update', 'delete')
            batch_size: Rows per batch

        Returns:
            List of batch queries
        """
        queries = []

        if operation == "archive":
            queries = [
                f"""
-- Step 1: Create archive table if not exists
CREATE TABLE IF NOT EXISTS viewership_archive LIKE viewership_data;
""",
                f"""
-- Step 2: Archive old data in batches
INSERT INTO viewership_archive
SELECT * FROM viewership_data
WHERE view_timestamp < DATE_SUB(CURRENT_DATE, INTERVAL 1 YEAR)
LIMIT {batch_size};
""",
                f"""
-- Step 3: Delete archived records
DELETE FROM viewership_data
WHERE id IN (
    SELECT id FROM viewership_archive
    ORDER BY id
    LIMIT {batch_size}
);
""",
                """
-- Step 4: Verify and repeat until complete
-- Run steps 2-3 in a loop until no more records match the criteria
"""
            ]

        elif operation == "update":
            queries = [
                f"""
-- Batch update pattern
UPDATE viewership_data
SET processed = 1
WHERE processed = 0
  AND id >= :min_id
  AND id < :min_id + {batch_size};

-- Update :min_id += {batch_size} and repeat
"""
            ]

        elif operation == "delete":
            queries = [
                f"""
-- Safe batch delete pattern
DELETE FROM viewership_data
WHERE view_timestamp < :cutoff_date
ORDER BY id
LIMIT {batch_size};

-- Check ROW_COUNT() and repeat until 0
"""
            ]

        return queries

    def generate_monitoring_queries(self) -> Dict[str, str]:
        """Generate database monitoring queries."""
        return {
            "table_sizes": """
SELECT
    table_name,
    ROUND(data_length / 1024 / 1024, 2) as data_mb,
    ROUND(index_length / 1024 / 1024, 2) as index_mb,
    table_rows
FROM information_schema.tables
WHERE table_schema = DATABASE()
ORDER BY data_length + index_length DESC;
""",
            "slow_queries": """
SELECT
    query,
    exec_count,
    avg_latency,
    rows_sent_avg,
    rows_examined_avg
FROM sys.statement_analysis
WHERE avg_latency > 1000000000  -- 1 second
ORDER BY avg_latency DESC
LIMIT 20;
""",
            "index_usage": """
SELECT
    table_name,
    index_name,
    rows_read,
    rows_inserted,
    rows_updated,
    rows_deleted
FROM sys.schema_index_statistics
WHERE table_schema = DATABASE()
ORDER BY rows_read DESC;
""",
            "unused_indexes": """
SELECT
    s.table_name,
    s.index_name
FROM sys.schema_unused_indexes s
WHERE object_schema = DATABASE();
""",
            "table_io_latency": """
SELECT
    table_name,
    count_read,
    count_write,
    ROUND(sum_timer_read / 1000000000, 2) as read_latency_ms,
    ROUND(sum_timer_write / 1000000000, 2) as write_latency_ms
FROM sys.schema_table_statistics
WHERE table_schema = DATABASE()
ORDER BY sum_timer_read + sum_timer_write DESC
LIMIT 20;
"""
        }

    def get_optimization_report(self) -> Dict[str, Any]:
        """Get comprehensive optimization report."""
        return {
            "query_optimizations": [q.to_dict() for q in self._query_optimizations],
            "index_recommendations": [i.to_dict() for i in self._index_recommendations],
            "general_recommendations": [
                "Implement connection pooling for high-traffic applications",
                "Use read replicas for reporting queries",
                "Consider Redis/Memcached for frequently accessed data",
                "Implement query result caching for dashboard queries",
                "Use prepared statements to reduce parsing overhead",
                "Monitor and set appropriate query timeouts",
                "Regular ANALYZE TABLE to update statistics",
                "Consider columnar storage (ClickHouse, Redshift) for analytics"
            ]
        }
