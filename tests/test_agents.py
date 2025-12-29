"""
Tests for data analytics agents.
"""

import pytest
import pandas as pd
import numpy as np
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.agents import (
    DataExplorationAgent,
    DataVisualizationAgent,
    StatisticalAnalysisAgent,
    MachineLearningAgent,
    DataCleaningAgent,
    DataPipelineAgent,
)
from src.agents.base import AnalysisStatus


@pytest.fixture
def sample_df():
    """Create sample DataFrame for testing."""
    np.random.seed(42)
    n = 100
    return pd.DataFrame({
        "id": range(1, n + 1),
        "category": np.random.choice(["A", "B", "C"], n),
        "value": np.random.normal(100, 15, n),
        "count": np.random.poisson(10, n),
        "flag": np.random.choice([True, False], n),
    })


class TestDataExplorationAgent:
    """Tests for DataExplorationAgent."""

    def test_init(self):
        agent = DataExplorationAgent()
        assert agent.name == "Data Exploration Agent"
        assert agent.data is None

    def test_load_data(self, sample_df):
        agent = DataExplorationAgent()
        result = agent.load_data(sample_df)
        assert result.status == AnalysisStatus.SUCCESS
        assert agent.data is not None
        assert len(agent.data) == 100

    def test_analyze(self, sample_df):
        agent = DataExplorationAgent()
        agent.data = sample_df
        result = agent.analyze()
        assert result.status == AnalysisStatus.SUCCESS
        assert "profile" in result.data
        assert "summary" in result.data
        assert "quality" in result.data

    def test_get_summary_statistics(self, sample_df):
        agent = DataExplorationAgent()
        agent.data = sample_df
        summary = agent.get_summary_statistics()
        assert "shape" in summary
        assert summary["shape"] == (100, 5)

    def test_assess_data_quality(self, sample_df):
        agent = DataExplorationAgent()
        agent.data = sample_df
        quality = agent.assess_data_quality()
        assert "completeness_score" in quality
        assert "quality_grade" in quality

    def test_get_correlations(self, sample_df):
        agent = DataExplorationAgent()
        agent.data = sample_df
        correlations = agent.get_correlations()
        assert "matrix" in correlations
        assert "significant_pairs" in correlations


class TestStatisticalAnalysisAgent:
    """Tests for StatisticalAnalysisAgent."""

    def test_descriptive_statistics(self, sample_df):
        agent = StatisticalAnalysisAgent()
        agent.data = sample_df
        stats = agent.descriptive_statistics(columns=["value", "count"])
        assert "value" in stats
        assert "mean" in stats["value"]
        assert "std" in stats["value"]

    def test_t_test(self, sample_df):
        agent = StatisticalAnalysisAgent()
        # Create two groups
        group1 = np.random.normal(100, 10, 50)
        group2 = np.random.normal(105, 10, 50)
        agent.data = pd.DataFrame({"g1": group1, "g2": group2})

        result = agent.t_test("g1", "g2")
        assert result.test_name == "Independent t-test (equal var)"
        assert result.p_value is not None

    def test_correlation_test(self, sample_df):
        agent = StatisticalAnalysisAgent()
        agent.data = sample_df
        result = agent.correlation_test("value", "count")
        assert result.test_name == "Pearson correlation"
        assert result.p_value is not None


class TestMachineLearningAgent:
    """Tests for MachineLearningAgent."""

    def test_prepare_features(self, sample_df):
        agent = MachineLearningAgent()
        agent.data = sample_df

        X_train, X_test, y_train, y_test = agent.prepare_features(
            target_column="flag"
        )
        assert len(X_train) + len(X_test) == 100
        assert len(y_train) == len(X_train)

    def test_train_classifier(self, sample_df):
        agent = MachineLearningAgent()
        agent.data = sample_df

        X_train, X_test, y_train, y_test = agent.prepare_features(
            target_column="flag"
        )
        model = agent.train_classifier(X_train, y_train, model_type="logistic_regression")
        assert model is not None


class TestDataCleaningAgent:
    """Tests for DataCleaningAgent."""

    def test_handle_missing_values(self, sample_df):
        df = sample_df.copy()
        df.loc[10:20, "value"] = np.nan

        agent = DataCleaningAgent()
        agent.data = df

        report = agent.handle_missing_values(strategy="median", columns=["value"])
        assert report.changes_made > 0
        assert agent.data["value"].isnull().sum() == 0

    def test_remove_duplicates(self, sample_df):
        df = pd.concat([sample_df, sample_df.iloc[:5]], ignore_index=True)

        agent = DataCleaningAgent()
        agent.data = df

        report = agent.remove_duplicates()
        assert report.changes_made == 5
        assert len(agent.data) == 100


class TestDataPipelineAgent:
    """Tests for DataPipelineAgent."""

    def test_add_step(self, sample_df):
        agent = DataPipelineAgent()
        agent.data = sample_df

        agent.add_step(
            "test_step",
            agent.transform_drop_duplicates,
            description="Test step"
        )
        assert len(agent._pipeline) == 1

    def test_run_pipeline(self, sample_df):
        agent = DataPipelineAgent()
        agent.data = sample_df

        agent.add_step(
            "drop_dups",
            agent.transform_drop_duplicates
        )
        agent.add_step(
            "filter",
            agent.transform_filter,
            {"condition": "value > 90"}
        )

        result = agent.run()
        assert result.success
        assert result.steps_completed == 2


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
