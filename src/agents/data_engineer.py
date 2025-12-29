"""
Data Engineer Agent

Specialized agent for building ETL pipelines and data infrastructure
for entertainment streaming platforms.
"""

from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Union
import hashlib
import json

import numpy as np
import pandas as pd

from .base import AnalysisResult, AnalysisStatus, BaseAnalyticsAgent, DataFormat


@dataclass
class ETLJob:
    """Represents an ETL job configuration."""
    job_id: str
    name: str
    source: Dict[str, Any]
    transformations: List[Dict[str, Any]]
    destination: Dict[str, Any]
    schedule: Optional[str] = None
    created_at: str = field(default_factory=lambda: datetime.now().isoformat())
    last_run: Optional[str] = None
    status: str = "created"

    def to_dict(self) -> dict:
        return self.__dict__


@dataclass
class DataQualityCheck:
    """Data quality check result."""
    check_name: str
    passed: bool
    message: str
    details: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return self.__dict__


class DataEngineerAgent(BaseAnalyticsAgent):
    """
    Data Engineer agent for ETL pipelines and data infrastructure.

    Music Streaming Capabilities:
    - Build ETL pipelines for Spotify/streaming data
    - Audio feature extraction pipelines
    - Playlist data aggregation
    - Real-time streaming data processing

    Film/TV Streaming Capabilities:
    - Multi-platform data pipelines
    - Viewership data aggregation
    - Content metadata enrichment
    - Cross-platform data integration
    """

    def __init__(self):
        super().__init__(
            name="Data Engineer Agent",
            description="Builds ETL pipelines and data infrastructure"
        )
        self._jobs: List[ETLJob] = []
        self._data_sources: Dict[str, pd.DataFrame] = {}
        self._quality_checks: List[DataQualityCheck] = []

    def analyze(self, **kwargs) -> AnalysisResult:
        """Analyze data engineering requirements."""
        validation = self.validate_data()
        if validation.status == AnalysisStatus.ERROR:
            return validation

        try:
            # Analyze data structure for pipeline recommendations
            schema = self._analyze_schema()
            quality = self.run_data_quality_checks()
            recommendations = self._generate_pipeline_recommendations()

            return AnalysisResult(
                status=AnalysisStatus.SUCCESS,
                message="Data engineering analysis complete",
                data={
                    "schema": schema,
                    "quality_checks": [q.to_dict() for q in quality],
                    "recommendations": recommendations,
                },
                metadata=self._metadata
            )
        except Exception as e:
            return AnalysisResult(
                status=AnalysisStatus.ERROR,
                message=f"Analysis failed: {str(e)}",
                errors=[str(e)]
            )

    # ==================== ETL PIPELINE CREATION ====================

    def create_etl_job(
        self,
        name: str,
        source_config: Dict[str, Any],
        transformations: List[Dict[str, Any]],
        destination_config: Dict[str, Any],
        schedule: Optional[str] = None
    ) -> ETLJob:
        """
        Create an ETL job configuration.

        Args:
            name: Job name
            source_config: Source configuration (type, path, connection, etc.)
            transformations: List of transformation steps
            destination_config: Destination configuration
            schedule: Optional cron schedule

        Returns:
            ETLJob object
        """
        job_id = hashlib.md5(f"{name}{datetime.now().isoformat()}".encode()).hexdigest()[:12]

        job = ETLJob(
            job_id=job_id,
            name=name,
            source=source_config,
            transformations=transformations,
            destination=destination_config,
            schedule=schedule
        )

        self._jobs.append(job)
        return job

    def create_spotify_etl_pipeline(
        self,
        source_path: str,
        destination_path: str,
        include_audio_features: bool = True
    ) -> ETLJob:
        """
        Create ETL pipeline for Spotify streaming data.

        Args:
            source_path: Path to source data
            destination_path: Path for processed data
            include_audio_features: Include audio feature transformations

        Returns:
            ETLJob for Spotify data
        """
        transformations = [
            {"name": "parse_timestamps", "column": "played_at", "format": "iso"},
            {"name": "extract_date_parts", "column": "played_at", "parts": ["year", "month", "day", "hour", "dayofweek"]},
            {"name": "calculate_duration", "start_col": "played_at", "end_col": "ended_at"},
            {"name": "clean_track_names", "column": "track_name"},
            {"name": "standardize_artist_names", "column": "artist_name"},
            {"name": "deduplicate", "subset": ["track_id", "played_at", "user_id"]},
        ]

        if include_audio_features:
            transformations.extend([
                {"name": "normalize_audio_features", "columns": ["energy", "danceability", "valence"]},
                {"name": "categorize_tempo", "column": "tempo", "bins": [0, 80, 120, 160, 300]},
                {"name": "create_mood_score", "columns": ["valence", "energy"]},
            ])

        return self.create_etl_job(
            name="Spotify Streaming ETL",
            source_config={
                "type": "file",
                "path": source_path,
                "format": "json"
            },
            transformations=transformations,
            destination_config={
                "type": "file",
                "path": destination_path,
                "format": "parquet",
                "partition_by": ["year", "month"]
            }
        )

    def create_netflix_etl_pipeline(
        self,
        source_path: str,
        destination_path: str,
        multi_platform: bool = False
    ) -> ETLJob:
        """
        Create ETL pipeline for Netflix-style viewing data.

        Args:
            source_path: Path to source data
            destination_path: Path for processed data
            multi_platform: Include multi-platform integration

        Returns:
            ETLJob for viewing data
        """
        transformations = [
            {"name": "parse_timestamps", "column": "view_timestamp"},
            {"name": "extract_date_parts", "column": "view_timestamp", "parts": ["year", "month", "day", "hour"]},
            {"name": "calculate_watch_time", "duration_col": "watch_duration_seconds"},
            {"name": "calculate_completion_rate", "watched_col": "watch_duration_seconds", "total_col": "content_duration_seconds"},
            {"name": "categorize_content", "column": "content_type"},
            {"name": "extract_genre_features", "column": "genres"},
            {"name": "deduplicate", "subset": ["user_id", "content_id", "view_timestamp"]},
        ]

        if multi_platform:
            transformations.extend([
                {"name": "standardize_platform", "column": "platform"},
                {"name": "unify_content_ids", "columns": ["content_id", "platform"]},
                {"name": "merge_platform_data"},
            ])

        return self.create_etl_job(
            name="Netflix Viewing ETL",
            source_config={
                "type": "database" if multi_platform else "file",
                "path": source_path,
                "format": "csv"
            },
            transformations=transformations,
            destination_config={
                "type": "file",
                "path": destination_path,
                "format": "parquet",
                "partition_by": ["year", "month", "content_type"]
            }
        )

    def run_etl_job(self, job: ETLJob) -> Dict[str, Any]:
        """
        Execute an ETL job.

        Args:
            job: ETL job to execute

        Returns:
            Execution results
        """
        start_time = datetime.now()
        results = {
            "job_id": job.job_id,
            "job_name": job.name,
            "start_time": start_time.isoformat(),
            "steps": [],
            "errors": []
        }

        try:
            # Extract
            df = self._extract(job.source)
            results["steps"].append({
                "step": "extract",
                "status": "success",
                "rows": len(df)
            })

            # Transform
            for transform in job.transformations:
                df = self._apply_transformation(df, transform)
                results["steps"].append({
                    "step": f"transform_{transform['name']}",
                    "status": "success",
                    "rows": len(df)
                })

            # Load
            self._load(df, job.destination)
            results["steps"].append({
                "step": "load",
                "status": "success",
                "rows": len(df)
            })

            job.status = "completed"
            job.last_run = datetime.now().isoformat()
            results["status"] = "success"

        except Exception as e:
            results["status"] = "failed"
            results["errors"].append(str(e))
            job.status = "failed"

        results["end_time"] = datetime.now().isoformat()
        results["duration_seconds"] = (datetime.now() - start_time).total_seconds()

        return results

    def _extract(self, source_config: Dict[str, Any]) -> pd.DataFrame:
        """Extract data from source."""
        source_type = source_config.get("type", "file")
        path = source_config.get("path")
        format_type = source_config.get("format", "csv")

        if source_type == "file":
            if format_type == "csv":
                return pd.read_csv(path)
            elif format_type == "json":
                return pd.read_json(path)
            elif format_type == "parquet":
                return pd.read_parquet(path)
            elif format_type == "excel":
                return pd.read_excel(path)
        elif source_type == "dataframe":
            return self._data.copy()

        raise ValueError(f"Unsupported source type: {source_type}")

    def _apply_transformation(
        self,
        df: pd.DataFrame,
        transform: Dict[str, Any]
    ) -> pd.DataFrame:
        """Apply a transformation to the DataFrame."""
        name = transform.get("name")

        if name == "parse_timestamps":
            col = transform.get("column")
            if col in df.columns:
                df[col] = pd.to_datetime(df[col], errors="coerce")

        elif name == "extract_date_parts":
            col = transform.get("column")
            parts = transform.get("parts", [])
            if col in df.columns:
                dt = pd.to_datetime(df[col])
                for part in parts:
                    if part == "year":
                        df[f"{col}_year"] = dt.dt.year
                    elif part == "month":
                        df[f"{col}_month"] = dt.dt.month
                    elif part == "day":
                        df[f"{col}_day"] = dt.dt.day
                    elif part == "hour":
                        df[f"{col}_hour"] = dt.dt.hour
                    elif part == "dayofweek":
                        df[f"{col}_dayofweek"] = dt.dt.dayofweek

        elif name == "deduplicate":
            subset = transform.get("subset")
            df = df.drop_duplicates(subset=subset)

        elif name == "normalize_audio_features":
            columns = transform.get("columns", [])
            for col in columns:
                if col in df.columns:
                    min_val, max_val = df[col].min(), df[col].max()
                    if max_val > min_val:
                        df[f"{col}_normalized"] = (df[col] - min_val) / (max_val - min_val)

        elif name == "calculate_completion_rate":
            watched = transform.get("watched_col")
            total = transform.get("total_col")
            if watched in df.columns and total in df.columns:
                df["completion_rate"] = df[watched] / df[total].replace(0, np.nan)
                df["completion_rate"] = df["completion_rate"].clip(0, 1)

        elif name == "categorize_tempo":
            col = transform.get("column")
            bins = transform.get("bins", [0, 80, 120, 160, 300])
            labels = ["slow", "moderate", "fast", "very_fast"]
            if col in df.columns:
                df[f"{col}_category"] = pd.cut(df[col], bins=bins, labels=labels)

        elif name == "clean_track_names":
            col = transform.get("column")
            if col in df.columns:
                df[col] = df[col].str.strip().str.lower()

        elif name == "standardize_artist_names":
            col = transform.get("column")
            if col in df.columns:
                df[col] = df[col].str.strip().str.title()

        return df

    def _load(self, df: pd.DataFrame, dest_config: Dict[str, Any]):
        """Load data to destination."""
        dest_type = dest_config.get("type", "file")
        path = dest_config.get("path")
        format_type = dest_config.get("format", "csv")

        if dest_type == "file":
            Path(path).parent.mkdir(parents=True, exist_ok=True)

            if format_type == "csv":
                df.to_csv(path, index=False)
            elif format_type == "json":
                df.to_json(path, orient="records")
            elif format_type == "parquet":
                df.to_parquet(path, index=False)
            elif format_type == "excel":
                df.to_excel(path, index=False)

    # ==================== DATA QUALITY ====================

    def run_data_quality_checks(
        self,
        checks: Optional[List[str]] = None
    ) -> List[DataQualityCheck]:
        """
        Run data quality checks.

        Args:
            checks: Specific checks to run (default: all)

        Returns:
            List of DataQualityCheck results
        """
        if self._data is None:
            return []

        all_checks = checks or [
            "completeness", "uniqueness", "validity",
            "consistency", "timeliness"
        ]

        results = []

        for check in all_checks:
            if check == "completeness":
                results.append(self._check_completeness())
            elif check == "uniqueness":
                results.append(self._check_uniqueness())
            elif check == "validity":
                results.append(self._check_validity())
            elif check == "consistency":
                results.append(self._check_consistency())
            elif check == "timeliness":
                results.append(self._check_timeliness())

        self._quality_checks = results
        return results

    def _check_completeness(self) -> DataQualityCheck:
        """Check data completeness."""
        missing_pct = self._data.isnull().mean().mean() * 100
        passed = missing_pct < 5  # Less than 5% missing

        return DataQualityCheck(
            check_name="completeness",
            passed=passed,
            message=f"Data is {100 - missing_pct:.2f}% complete",
            details={
                "completeness_pct": round(100 - missing_pct, 2),
                "columns_with_missing": {
                    col: round(pct * 100, 2)
                    for col, pct in self._data.isnull().mean().items()
                    if pct > 0
                }
            }
        )

    def _check_uniqueness(self) -> DataQualityCheck:
        """Check for duplicate records."""
        duplicates = self._data.duplicated().sum()
        passed = duplicates == 0

        return DataQualityCheck(
            check_name="uniqueness",
            passed=passed,
            message=f"Found {duplicates} duplicate rows",
            details={
                "duplicate_count": int(duplicates),
                "duplicate_pct": round(duplicates / len(self._data) * 100, 2)
            }
        )

    def _check_validity(self) -> DataQualityCheck:
        """Check data validity (types, ranges)."""
        issues = []

        # Check numeric columns for invalid values
        for col in self._data.select_dtypes(include=[np.number]).columns:
            if (self._data[col] == np.inf).any() or (self._data[col] == -np.inf).any():
                issues.append(f"{col} contains infinite values")

        # Check for empty strings in object columns
        for col in self._data.select_dtypes(include=["object"]).columns:
            empty_count = (self._data[col] == "").sum()
            if empty_count > 0:
                issues.append(f"{col} has {empty_count} empty strings")

        passed = len(issues) == 0

        return DataQualityCheck(
            check_name="validity",
            passed=passed,
            message=f"Found {len(issues)} validity issues",
            details={"issues": issues}
        )

    def _check_consistency(self) -> DataQualityCheck:
        """Check data consistency."""
        issues = []

        # Check for consistent categories
        for col in self._data.select_dtypes(include=["object", "category"]).columns:
            unique_count = self._data[col].nunique()
            if unique_count > len(self._data) * 0.5:
                issues.append(f"{col} may have inconsistent values ({unique_count} unique)")

        passed = len(issues) == 0

        return DataQualityCheck(
            check_name="consistency",
            passed=passed,
            message=f"Found {len(issues)} consistency issues",
            details={"issues": issues}
        )

    def _check_timeliness(self) -> DataQualityCheck:
        """Check data timeliness."""
        datetime_cols = self._data.select_dtypes(include=["datetime64"]).columns

        if len(datetime_cols) == 0:
            return DataQualityCheck(
                check_name="timeliness",
                passed=True,
                message="No datetime columns to check"
            )

        details = {}
        for col in datetime_cols:
            max_date = self._data[col].max()
            min_date = self._data[col].min()
            details[col] = {
                "min_date": str(min_date),
                "max_date": str(max_date),
                "range_days": (max_date - min_date).days
            }

        return DataQualityCheck(
            check_name="timeliness",
            passed=True,
            message="Datetime ranges checked",
            details=details
        )

    # ==================== SCHEMA MANAGEMENT ====================

    def _analyze_schema(self) -> Dict[str, Any]:
        """Analyze data schema."""
        schema = {
            "columns": [],
            "row_count": len(self._data),
            "memory_usage_mb": round(self._data.memory_usage(deep=True).sum() / 1024 / 1024, 2)
        }

        for col in self._data.columns:
            col_info = {
                "name": col,
                "dtype": str(self._data[col].dtype),
                "nullable": self._data[col].isnull().any(),
                "unique_count": int(self._data[col].nunique()),
                "sample_values": self._data[col].dropna().head(3).tolist()
            }

            if np.issubdtype(self._data[col].dtype, np.number):
                col_info["min"] = float(self._data[col].min())
                col_info["max"] = float(self._data[col].max())

            schema["columns"].append(col_info)

        return schema

    def generate_schema_ddl(
        self,
        table_name: str,
        dialect: str = "postgresql"
    ) -> str:
        """
        Generate SQL DDL for creating a table.

        Args:
            table_name: Name for the table
            dialect: SQL dialect (postgresql, mysql, sqlite)

        Returns:
            DDL statement string
        """
        type_mapping = {
            "postgresql": {
                "int64": "BIGINT",
                "int32": "INTEGER",
                "float64": "DOUBLE PRECISION",
                "float32": "REAL",
                "object": "TEXT",
                "bool": "BOOLEAN",
                "datetime64[ns]": "TIMESTAMP",
                "category": "TEXT"
            },
            "mysql": {
                "int64": "BIGINT",
                "int32": "INT",
                "float64": "DOUBLE",
                "float32": "FLOAT",
                "object": "TEXT",
                "bool": "BOOLEAN",
                "datetime64[ns]": "DATETIME",
                "category": "VARCHAR(255)"
            }
        }

        mapping = type_mapping.get(dialect, type_mapping["postgresql"])

        columns = []
        for col in self._data.columns:
            dtype = str(self._data[col].dtype)
            sql_type = mapping.get(dtype, "TEXT")
            nullable = "NULL" if self._data[col].isnull().any() else "NOT NULL"
            columns.append(f"    {col} {sql_type} {nullable}")

        ddl = f"CREATE TABLE {table_name} (\n"
        ddl += ",\n".join(columns)
        ddl += "\n);"

        return ddl

    def _generate_pipeline_recommendations(self) -> List[str]:
        """Generate recommendations for data pipeline."""
        recommendations = []

        # Check for datetime columns needing parsing
        for col in self._data.columns:
            if "date" in col.lower() or "time" in col.lower():
                if self._data[col].dtype == "object":
                    recommendations.append(f"Parse '{col}' as datetime")

        # Check for high cardinality
        for col in self._data.select_dtypes(include=["object"]).columns:
            if self._data[col].nunique() > 1000:
                recommendations.append(f"Consider indexing or encoding '{col}' (high cardinality)")

        # Check for normalization opportunities
        numeric_cols = self._data.select_dtypes(include=[np.number]).columns
        for col in numeric_cols:
            if self._data[col].max() > 1000000:
                recommendations.append(f"Consider normalizing '{col}' for ML pipelines")

        # Check for partitioning opportunities
        if len(self._data) > 100000:
            recommendations.append("Consider partitioning by date for large dataset")

        return recommendations

    def get_jobs(self) -> List[Dict]:
        """Get all ETL jobs."""
        return [job.to_dict() for job in self._jobs]

    def register_data_source(
        self,
        name: str,
        df: pd.DataFrame
    ):
        """Register a data source for pipeline use."""
        self._data_sources[name] = df

    def merge_data_sources(
        self,
        sources: List[str],
        on: Union[str, List[str]],
        how: str = "inner"
    ) -> pd.DataFrame:
        """
        Merge multiple registered data sources.

        Args:
            sources: Names of data sources to merge
            on: Column(s) to merge on
            how: Merge type

        Returns:
            Merged DataFrame
        """
        if len(sources) < 2:
            raise ValueError("Need at least 2 sources to merge")

        result = self._data_sources[sources[0]]
        for source_name in sources[1:]:
            result = pd.merge(result, self._data_sources[source_name], on=on, how=how)

        return result
