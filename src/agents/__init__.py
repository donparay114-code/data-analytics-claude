"""
Data Analytics Sub-Agents

This module provides specialized sub-agents for various data analytics tasks:

Core Analytics Agents:
- DataExplorationAgent: Exploratory data analysis and profiling
- DataVisualizationAgent: Creating charts, plots, and dashboards
- StatisticalAnalysisAgent: Statistical tests and analysis
- MachineLearningAgent: ML model training and evaluation
- DataCleaningAgent: Data preprocessing and cleaning
- DataPipelineAgent: ETL and data pipeline operations

Entertainment Industry Agents (Music & Film/TV Streaming):
- DataScientistAgent: Audio feature analysis, viewership trends, audience segmentation
- DataAnalystAgent: KPI dashboards, streaming metrics, executive reporting
- DataEngineerAgent: ETL pipelines for Spotify/Netflix data
- PythonProAgent: Code optimization for streaming data processing
- MLEngineerAgent: Recommendation systems (collaborative, content-based, hybrid)
- NLPEngineerAgent: Sentiment analysis for music/movie reviews
- DatabaseOptimizerAgent: Large-scale viewership data handling
"""

from .base import BaseAnalyticsAgent
from .exploration import DataExplorationAgent
from .visualization import DataVisualizationAgent
from .statistical import StatisticalAnalysisAgent
from .machine_learning import MachineLearningAgent
from .cleaning import DataCleaningAgent
from .pipeline import DataPipelineAgent

# Entertainment Industry Agents
from .data_scientist import DataScientistAgent
from .data_analyst import DataAnalystAgent
from .data_engineer import DataEngineerAgent
from .python_pro import PythonProAgent
from .ml_engineer import MLEngineerAgent
from .nlp_engineer import NLPEngineerAgent
from .database_optimizer import DatabaseOptimizerAgent

__all__ = [
    # Base
    "BaseAnalyticsAgent",
    # Core Analytics Agents
    "DataExplorationAgent",
    "DataVisualizationAgent",
    "StatisticalAnalysisAgent",
    "MachineLearningAgent",
    "DataCleaningAgent",
    "DataPipelineAgent",
    # Entertainment Industry Agents
    "DataScientistAgent",
    "DataAnalystAgent",
    "DataEngineerAgent",
    "PythonProAgent",
    "MLEngineerAgent",
    "NLPEngineerAgent",
    "DatabaseOptimizerAgent",
]
