"""
Reporting Skill

Generate data reports and summaries.
"""

from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import pandas as pd
import numpy as np

from .base_skill import BaseSkill, SkillResult


class ReportingSkill(BaseSkill):
    """
    Skill for generating data reports.

    Operations:
    - Generate text reports
    - Generate markdown reports
    - Generate HTML reports
    - Create executive summaries
    """

    def __init__(self):
        super().__init__(
            name="Reporting Skill",
            description="Generate data reports and summaries"
        )

    def execute(
        self,
        operation: str,
        **kwargs
    ) -> SkillResult:
        """Execute a reporting operation."""
        operations = {
            "text_report": self.text_report,
            "markdown_report": self.markdown_report,
            "html_report": self.html_report,
            "executive_summary": self.executive_summary,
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

    def text_report(
        self,
        df: pd.DataFrame,
        title: str = "Data Report",
        output_path: Optional[Union[str, Path]] = None
    ) -> SkillResult:
        """
        Generate a plain text report.

        Args:
            df: DataFrame to report on
            title: Report title
            output_path: Optional path to save report

        Returns:
            SkillResult with report content
        """
        lines = []
        lines.append("=" * 60)
        lines.append(title.center(60))
        lines.append("=" * 60)
        lines.append(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        lines.append("")

        # Overview
        lines.append("OVERVIEW")
        lines.append("-" * 40)
        lines.append(f"  Rows: {len(df):,}")
        lines.append(f"  Columns: {len(df.columns)}")
        lines.append(f"  Memory: {df.memory_usage(deep=True).sum() / 1024 / 1024:.2f} MB")
        lines.append("")

        # Missing values
        missing = df.isnull().sum()
        missing = missing[missing > 0]
        lines.append("MISSING VALUES")
        lines.append("-" * 40)
        if len(missing) == 0:
            lines.append("  No missing values")
        else:
            for col, count in missing.items():
                pct = count / len(df) * 100
                lines.append(f"  {col}: {count:,} ({pct:.1f}%)")
        lines.append("")

        # Numeric summary
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        if len(numeric_cols) > 0:
            lines.append("NUMERIC COLUMNS")
            lines.append("-" * 40)
            for col in numeric_cols[:10]:  # Limit to first 10
                series = df[col].dropna()
                if len(series) > 0:
                    lines.append(f"  {col}:")
                    lines.append(f"    Mean: {series.mean():.4f}, Std: {series.std():.4f}")
                    lines.append(f"    Range: [{series.min():.4f}, {series.max():.4f}]")
            lines.append("")

        # Categorical summary
        cat_cols = df.select_dtypes(include=["object", "category"]).columns
        if len(cat_cols) > 0:
            lines.append("CATEGORICAL COLUMNS")
            lines.append("-" * 40)
            for col in cat_cols[:10]:  # Limit to first 10
                unique = df[col].nunique()
                top = df[col].value_counts().head(3)
                lines.append(f"  {col}: {unique} unique values")
                for val, count in top.items():
                    lines.append(f"    - {val}: {count}")
            lines.append("")

        lines.append("=" * 60)
        lines.append("END OF REPORT")
        lines.append("=" * 60)

        report = "\n".join(lines)

        if output_path:
            with open(output_path, "w") as f:
                f.write(report)

        return SkillResult(
            success=True,
            message="Text report generated",
            data=report,
            metadata={"output_path": str(output_path) if output_path else None}
        )

    def markdown_report(
        self,
        df: pd.DataFrame,
        title: str = "Data Report",
        output_path: Optional[Union[str, Path]] = None,
        include_sample: bool = True
    ) -> SkillResult:
        """
        Generate a Markdown report.

        Args:
            df: DataFrame to report on
            title: Report title
            output_path: Optional path to save report
            include_sample: Include data sample

        Returns:
            SkillResult with report content
        """
        lines = []
        lines.append(f"# {title}")
        lines.append("")
        lines.append(f"*Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}*")
        lines.append("")

        # Overview
        lines.append("## Overview")
        lines.append("")
        lines.append("| Metric | Value |")
        lines.append("|--------|-------|")
        lines.append(f"| Rows | {len(df):,} |")
        lines.append(f"| Columns | {len(df.columns)} |")
        lines.append(f"| Memory | {df.memory_usage(deep=True).sum() / 1024 / 1024:.2f} MB |")
        lines.append(f"| Missing Values | {df.isnull().sum().sum():,} |")
        lines.append(f"| Duplicates | {df.duplicated().sum():,} |")
        lines.append("")

        # Column Types
        lines.append("## Column Types")
        lines.append("")
        lines.append("| Column | Type | Missing | Unique |")
        lines.append("|--------|------|---------|--------|")
        for col in df.columns:
            dtype = str(df[col].dtype)
            missing = df[col].isnull().sum()
            unique = df[col].nunique()
            lines.append(f"| {col} | {dtype} | {missing} | {unique} |")
        lines.append("")

        # Numeric Statistics
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        if len(numeric_cols) > 0:
            lines.append("## Numeric Statistics")
            lines.append("")
            lines.append("| Column | Mean | Std | Min | Max |")
            lines.append("|--------|------|-----|-----|-----|")
            for col in numeric_cols:
                series = df[col].dropna()
                if len(series) > 0:
                    lines.append(
                        f"| {col} | {series.mean():.2f} | {series.std():.2f} | "
                        f"{series.min():.2f} | {series.max():.2f} |"
                    )
            lines.append("")

        # Sample data
        if include_sample:
            lines.append("## Data Sample")
            lines.append("")
            sample = df.head(5)
            lines.append(sample.to_markdown(index=False))
            lines.append("")

        report = "\n".join(lines)

        if output_path:
            with open(output_path, "w") as f:
                f.write(report)

        return SkillResult(
            success=True,
            message="Markdown report generated",
            data=report,
            metadata={"output_path": str(output_path) if output_path else None}
        )

    def html_report(
        self,
        df: pd.DataFrame,
        title: str = "Data Report",
        output_path: Optional[Union[str, Path]] = None
    ) -> SkillResult:
        """
        Generate an HTML report.

        Args:
            df: DataFrame to report on
            title: Report title
            output_path: Optional path to save report

        Returns:
            SkillResult with report content
        """
        html = f"""
<!DOCTYPE html>
<html>
<head>
    <title>{title}</title>
    <style>
        body {{ font-family: Arial, sans-serif; margin: 40px; background: #f5f5f5; }}
        .container {{ max-width: 1200px; margin: 0 auto; background: white; padding: 30px; border-radius: 8px; box-shadow: 0 2px 4px rgba(0,0,0,0.1); }}
        h1 {{ color: #333; border-bottom: 2px solid #4CAF50; padding-bottom: 10px; }}
        h2 {{ color: #666; margin-top: 30px; }}
        table {{ border-collapse: collapse; width: 100%; margin: 20px 0; }}
        th, td {{ border: 1px solid #ddd; padding: 12px; text-align: left; }}
        th {{ background-color: #4CAF50; color: white; }}
        tr:nth-child(even) {{ background-color: #f9f9f9; }}
        tr:hover {{ background-color: #f1f1f1; }}
        .metric {{ display: inline-block; margin: 10px; padding: 20px; background: #e8f5e9; border-radius: 8px; text-align: center; }}
        .metric .value {{ font-size: 24px; font-weight: bold; color: #2e7d32; }}
        .metric .label {{ color: #666; margin-top: 5px; }}
        .timestamp {{ color: #999; font-size: 12px; }}
    </style>
</head>
<body>
    <div class="container">
        <h1>{title}</h1>
        <p class="timestamp">Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}</p>

        <h2>Overview</h2>
        <div class="metrics">
            <div class="metric">
                <div class="value">{len(df):,}</div>
                <div class="label">Rows</div>
            </div>
            <div class="metric">
                <div class="value">{len(df.columns)}</div>
                <div class="label">Columns</div>
            </div>
            <div class="metric">
                <div class="value">{df.memory_usage(deep=True).sum() / 1024 / 1024:.1f} MB</div>
                <div class="label">Memory</div>
            </div>
            <div class="metric">
                <div class="value">{df.isnull().sum().sum():,}</div>
                <div class="label">Missing</div>
            </div>
        </div>

        <h2>Column Information</h2>
        <table>
            <tr>
                <th>Column</th>
                <th>Type</th>
                <th>Missing</th>
                <th>Missing %</th>
                <th>Unique</th>
            </tr>
"""
        for col in df.columns:
            missing = df[col].isnull().sum()
            missing_pct = missing / len(df) * 100
            html += f"""
            <tr>
                <td>{col}</td>
                <td>{df[col].dtype}</td>
                <td>{missing:,}</td>
                <td>{missing_pct:.1f}%</td>
                <td>{df[col].nunique():,}</td>
            </tr>
"""
        html += """
        </table>

        <h2>Sample Data</h2>
"""
        html += df.head(10).to_html(index=False, classes="data-table")
        html += """
    </div>
</body>
</html>
"""
        if output_path:
            with open(output_path, "w") as f:
                f.write(html)

        return SkillResult(
            success=True,
            message="HTML report generated",
            data=html,
            metadata={"output_path": str(output_path) if output_path else None}
        )

    def executive_summary(
        self,
        df: pd.DataFrame,
        context: str = "",
        key_metrics: Optional[List[str]] = None
    ) -> SkillResult:
        """
        Generate an executive summary.

        Args:
            df: DataFrame to summarize
            context: Business context for the data
            key_metrics: Specific metrics to highlight

        Returns:
            SkillResult with summary
        """
        summary = {
            "title": "Executive Summary",
            "generated": datetime.now().isoformat(),
            "context": context,
            "key_findings": [],
            "recommendations": []
        }

        # Data overview
        summary["overview"] = {
            "records": len(df),
            "features": len(df.columns),
            "data_quality_score": round((1 - df.isnull().mean().mean()) * 100, 1)
        }

        # Key findings
        missing_pct = df.isnull().mean().mean() * 100
        if missing_pct > 5:
            summary["key_findings"].append(
                f"Data completeness is {100 - missing_pct:.1f}% - {missing_pct:.1f}% missing values"
            )

        duplicates = df.duplicated().sum()
        if duplicates > 0:
            summary["key_findings"].append(
                f"Found {duplicates:,} duplicate records ({duplicates / len(df) * 100:.1f}%)"
            )

        # Numeric insights
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        for col in numeric_cols[:3]:
            series = df[col].dropna()
            if len(series) > 0:
                summary["key_findings"].append(
                    f"{col}: Average = {series.mean():.2f}, Range = [{series.min():.2f}, {series.max():.2f}]"
                )

        # Key metrics if specified
        if key_metrics:
            summary["key_metrics"] = {}
            for metric in key_metrics:
                if metric in df.columns:
                    series = df[metric]
                    if np.issubdtype(series.dtype, np.number):
                        summary["key_metrics"][metric] = {
                            "sum": float(series.sum()),
                            "mean": float(series.mean()),
                            "median": float(series.median())
                        }

        # Recommendations
        if missing_pct > 10:
            summary["recommendations"].append("Address missing data through imputation or collection")
        if duplicates > 0:
            summary["recommendations"].append("Review and remove duplicate records")

        constant_cols = [col for col in df.columns if df[col].nunique() <= 1]
        if constant_cols:
            summary["recommendations"].append(f"Consider removing constant columns: {constant_cols}")

        return SkillResult(
            success=True,
            message="Executive summary generated",
            data=summary
        )
