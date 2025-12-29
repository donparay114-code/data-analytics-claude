"""
Data Analytics Skills

Focused skills for specific data analytics tasks:

Core Data Skills:
- CSVSkill: CSV file operations
- ExcelSkill: Excel file operations
- SQLSkill: SQL query execution
- JSONSkill: JSON data handling
- ProfilingSkill: Quick data profiling
- ReportingSkill: Generate data reports
- AggregationSkill: Data aggregation operations
- SamplingSkill: Data sampling techniques

Entertainment Industry Skills:
- StreamingSkill: Music and video streaming analytics (play counts, listen time, watch patterns)
- RecommendationSkill: Quick recommendation operations (similar items, trending, personalized)
"""

from .base_skill import BaseSkill, SkillResult
from .csv_skill import CSVSkill
from .excel_skill import ExcelSkill
from .sql_skill import SQLSkill
from .json_skill import JSONSkill
from .profiling_skill import ProfilingSkill
from .reporting_skill import ReportingSkill
from .aggregation_skill import AggregationSkill
from .sampling_skill import SamplingSkill

# Entertainment Industry Skills
from .streaming_skill import StreamingSkill
from .recommendation_skill import RecommendationSkill

__all__ = [
    # Base
    "BaseSkill",
    "SkillResult",
    # Core Data Skills
    "CSVSkill",
    "ExcelSkill",
    "SQLSkill",
    "JSONSkill",
    "ProfilingSkill",
    "ReportingSkill",
    "AggregationSkill",
    "SamplingSkill",
    # Entertainment Industry Skills
    "StreamingSkill",
    "RecommendationSkill",
]
