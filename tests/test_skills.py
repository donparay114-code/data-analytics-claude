"""
Tests for data analytics skills.
"""

import pytest
import pandas as pd
import numpy as np
from pathlib import Path
import tempfile
import sys

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.skills import (
    CSVSkill,
    ExcelSkill,
    JSONSkill,
    ProfilingSkill,
    AggregationSkill,
    SamplingSkill,
)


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
    })


class TestCSVSkill:
    """Tests for CSVSkill."""

    def test_read_write(self, sample_df):
        skill = CSVSkill()

        with tempfile.NamedTemporaryFile(suffix=".csv", delete=False) as f:
            path = f.name

        # Write
        result = skill.execute("write", df=sample_df, path=path)
        assert result.success

        # Read
        result = skill.execute("read", path=path)
        assert result.success
        assert len(result.data) == 100

        Path(path).unlink()

    def test_preview(self, sample_df):
        skill = CSVSkill()

        with tempfile.NamedTemporaryFile(suffix=".csv", delete=False) as f:
            path = f.name

        skill.execute("write", df=sample_df, path=path)
        result = skill.execute("preview", path=path, n_rows=5)
        assert result.success
        assert len(result.data) == 5

        Path(path).unlink()


class TestJSONSkill:
    """Tests for JSONSkill."""

    def test_read_write(self):
        skill = JSONSkill()
        data = {"name": "test", "values": [1, 2, 3]}

        with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as f:
            path = f.name

        # Write
        result = skill.execute("write", data=data, path=path)
        assert result.success

        # Read
        result = skill.execute("read", path=path)
        assert result.success
        assert result.data["name"] == "test"

        Path(path).unlink()

    def test_flatten(self):
        skill = JSONSkill()
        nested = {
            "user": {
                "name": "John",
                "address": {
                    "city": "NYC"
                }
            }
        }

        result = skill.execute("flatten", data=nested)
        assert result.success
        assert "user.name" in result.data
        assert "user.address.city" in result.data


class TestProfilingSkill:
    """Tests for ProfilingSkill."""

    def test_quick_profile(self, sample_df):
        skill = ProfilingSkill()
        result = skill.execute("quick_profile", df=sample_df)

        assert result.success
        assert "shape" in result.data
        assert "columns" in result.data

    def test_quality_score(self, sample_df):
        skill = ProfilingSkill()
        result = skill.execute("quality_score", df=sample_df)

        assert result.success
        assert "overall" in result.data
        assert "grade" in result.data

    def test_column_profile(self, sample_df):
        skill = ProfilingSkill()
        result = skill.execute("column_profile", df=sample_df, column="value")

        assert result.success
        assert "name" in result.data
        assert "dtype" in result.data


class TestAggregationSkill:
    """Tests for AggregationSkill."""

    def test_groupby(self, sample_df):
        skill = AggregationSkill()
        result = skill.execute(
            "groupby",
            df=sample_df,
            by="category",
            agg={"value": "mean", "count": "sum"}
        )

        assert result.success
        assert len(result.data) == 3  # 3 categories

    def test_pivot(self, sample_df):
        # Add another grouping column
        sample_df["region"] = np.random.choice(["North", "South"], len(sample_df))

        skill = AggregationSkill()
        result = skill.execute(
            "pivot",
            df=sample_df,
            values="value",
            index="category",
            columns="region",
            aggfunc="mean"
        )

        assert result.success


class TestSamplingSkill:
    """Tests for SamplingSkill."""

    def test_random_sample(self, sample_df):
        skill = SamplingSkill()
        result = skill.execute("random", df=sample_df, n=20, random_state=42)

        assert result.success
        assert len(result.data) == 20

    def test_stratified_sample(self, sample_df):
        skill = SamplingSkill()
        result = skill.execute(
            "stratified",
            df=sample_df,
            stratify_column="category",
            frac=0.3,
            random_state=42
        )

        assert result.success
        # Check proportions are maintained approximately
        original_props = sample_df["category"].value_counts(normalize=True)
        sample_props = result.data["category"].value_counts(normalize=True)
        for cat in original_props.index:
            assert abs(original_props[cat] - sample_props[cat]) < 0.1

    def test_train_test_split(self, sample_df):
        skill = SamplingSkill()
        result = skill.execute(
            "split",
            df=sample_df,
            test_size=0.2,
            random_state=42
        )

        assert result.success
        assert "train" in result.data
        assert "test" in result.data
        assert len(result.data["train"]) + len(result.data["test"]) == 100


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
