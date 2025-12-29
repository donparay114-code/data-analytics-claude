"""
Basic Usage Examples

Demonstrates the core functionality of the data analytics agents and skills.
"""

import pandas as pd
import numpy as np
from pathlib import Path

# Add parent directory to path for imports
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
from src.skills import CSVSkill, ProfilingSkill, AggregationSkill


def create_sample_data() -> pd.DataFrame:
    """Create sample data for demonstration."""
    np.random.seed(42)
    n = 1000

    return pd.DataFrame({
        "id": range(1, n + 1),
        "category": np.random.choice(["A", "B", "C", "D"], n),
        "region": np.random.choice(["North", "South", "East", "West"], n),
        "sales": np.random.normal(1000, 200, n),
        "quantity": np.random.poisson(50, n),
        "price": np.random.uniform(10, 100, n),
        "date": pd.date_range("2024-01-01", periods=n, freq="H"),
        "is_premium": np.random.choice([True, False], n),
    })


def example_exploration():
    """Example: Data Exploration"""
    print("\n" + "=" * 60)
    print("DATA EXPLORATION EXAMPLE")
    print("=" * 60)

    df = create_sample_data()

    explorer = DataExplorationAgent()
    explorer.data = df

    # Full analysis
    result = explorer.analyze()
    print(f"\nAnalysis Status: {result.status.value}")
    print(f"Message: {result.message}")

    # Get summary statistics
    summary = explorer.get_summary_statistics()
    print(f"\nDataset Shape: {summary['shape']}")
    print(f"Memory Usage: {summary['memory_usage_mb']:.2f} MB")
    print(f"Duplicates: {summary['duplicates']}")

    # Data quality
    quality = explorer.assess_data_quality()
    print(f"\nData Quality Grade: {quality['quality_grade']}")
    print(f"Completeness: {quality['completeness_score']}%")

    # Correlations
    correlations = explorer.get_correlations(threshold=0.3)
    print(f"\nSignificant Correlations: {len(correlations['significant_pairs'])}")


def example_visualization():
    """Example: Data Visualization"""
    print("\n" + "=" * 60)
    print("DATA VISUALIZATION EXAMPLE")
    print("=" * 60)

    df = create_sample_data()

    viz = DataVisualizationAgent()
    viz.data = df

    # Create output directory
    output_dir = Path(__file__).parent / "output"
    output_dir.mkdir(exist_ok=True)

    # Histogram
    viz.histogram("sales", save_path=str(output_dir / "sales_histogram.png"))
    print(f"\nCreated: sales_histogram.png")

    # Box plot
    viz.box_plot("sales", by="category", save_path=str(output_dir / "sales_boxplot.png"))
    print(f"Created: sales_boxplot.png")

    # Correlation heatmap
    viz.correlation_heatmap(save_path=str(output_dir / "correlation_heatmap.png"))
    print(f"Created: correlation_heatmap.png")

    # Scatter plot
    viz.scatter_plot("price", "sales", hue="category",
                     save_path=str(output_dir / "price_vs_sales.png"))
    print(f"Created: price_vs_sales.png")


def example_statistics():
    """Example: Statistical Analysis"""
    print("\n" + "=" * 60)
    print("STATISTICAL ANALYSIS EXAMPLE")
    print("=" * 60)

    df = create_sample_data()

    stats = StatisticalAnalysisAgent()
    stats.data = df

    # Descriptive statistics
    descriptive = stats.descriptive_statistics(columns=["sales", "quantity", "price"])
    print("\nDescriptive Statistics:")
    for col, values in descriptive.items():
        print(f"  {col}: mean={values['mean']:.2f}, std={values['std']:.2f}")

    # Normality test
    normality = stats.test_normality(columns=["sales"])
    for col, result in normality.items():
        print(f"\nNormality Test ({col}): {result.interpretation}")

    # ANOVA: Compare sales across categories
    anova_result = stats.anova("sales", "category")
    print(f"\nANOVA Result: {anova_result['main_test']['interpretation']}")

    # Correlation test
    corr = stats.correlation_test("price", "sales")
    print(f"\nCorrelation (price vs sales): {corr.interpretation}")


def example_machine_learning():
    """Example: Machine Learning"""
    print("\n" + "=" * 60)
    print("MACHINE LEARNING EXAMPLE")
    print("=" * 60)

    # Create classification dataset
    np.random.seed(42)
    n = 500
    df = pd.DataFrame({
        "feature1": np.random.normal(0, 1, n),
        "feature2": np.random.normal(0, 1, n),
        "feature3": np.random.uniform(0, 1, n),
        "category": np.random.choice(["A", "B"], n),
    })
    # Create target based on features
    df["target"] = (
        df["feature1"] + df["feature2"] * 0.5 + np.random.normal(0, 0.5, n) > 0
    ).astype(int)

    ml = MachineLearningAgent()
    ml.data = df

    # Prepare features
    X_train, X_test, y_train, y_test = ml.prepare_features(
        target_column="target",
        feature_columns=["feature1", "feature2", "feature3", "category"]
    )

    print(f"\nTraining set: {len(X_train)} samples")
    print(f"Test set: {len(X_test)} samples")

    # Compare models
    results = ml.compare_models(
        X_train, X_test, y_train, y_test,
        task="classification",
        models=["logistic_regression", "random_forest"]
    )

    print("\nModel Comparison:")
    for name, metrics in results.items():
        if hasattr(metrics, "metrics"):
            print(f"  {name}: Accuracy={metrics.metrics['accuracy']:.3f}, "
                  f"F1={metrics.metrics['f1']:.3f}")


def example_data_cleaning():
    """Example: Data Cleaning"""
    print("\n" + "=" * 60)
    print("DATA CLEANING EXAMPLE")
    print("=" * 60)

    # Create dirty data
    np.random.seed(42)
    n = 100
    df = pd.DataFrame({
        "id": range(1, n + 1),
        "name": [f"Item {i}" for i in range(1, n + 1)],
        "value": np.random.normal(100, 20, n),
        "category": np.random.choice(["A", "B", "C"], n),
    })

    # Add issues
    df.loc[10:15, "value"] = np.nan
    df.loc[50:55, "name"] = np.nan
    df = pd.concat([df, df.iloc[:5]], ignore_index=True)  # Add duplicates
    df.loc[80:85, "value"] = 500  # Add outliers

    cleaner = DataCleaningAgent()
    cleaner.data = df

    print(f"\nOriginal data: {len(cleaner.data)} rows")

    # Analyze issues
    result = cleaner.analyze()
    print(f"\nIssues found:")
    for issue_type, issue_data in result.data["issues"].items():
        if issue_data:
            print(f"  - {issue_type}: {issue_data}")

    # Auto-clean
    reports = cleaner.auto_clean(
        drop_threshold=0.5,
        remove_duplicates=True,
        handle_outliers=True
    )

    print(f"\nCleaning operations:")
    for report in reports:
        print(f"  - {report.operation}: {report.changes_made} changes")

    print(f"\nCleaned data: {len(cleaner.data)} rows")


def example_pipeline():
    """Example: Data Pipeline"""
    print("\n" + "=" * 60)
    print("DATA PIPELINE EXAMPLE")
    print("=" * 60)

    df = create_sample_data()

    pipeline = DataPipelineAgent()
    pipeline.data = df

    # Build pipeline
    pipeline.add_step(
        "remove_duplicates",
        pipeline.transform_drop_duplicates,
        description="Remove duplicate rows"
    )
    pipeline.add_step(
        "filter_premium",
        pipeline.transform_filter,
        {"condition": "is_premium == True"},
        description="Filter premium customers"
    )
    pipeline.add_step(
        "aggregate",
        pipeline.transform_groupby_agg,
        {"by": ["category", "region"], "agg": {"sales": ["sum", "mean"], "quantity": "sum"}},
        description="Aggregate by category and region"
    )

    print(f"\nPipeline steps: {len(pipeline._pipeline)}")
    for step in pipeline._pipeline:
        print(f"  - {step.name}: {step.description}")

    # Run pipeline
    result = pipeline.run()

    print(f"\nExecution result:")
    print(f"  Success: {result.success}")
    print(f"  Steps completed: {result.steps_completed}/{result.total_steps}")
    print(f"  Time: {result.execution_time:.3f}s")
    print(f"  Final rows: {len(pipeline.data)}")


def example_skills():
    """Example: Using Skills"""
    print("\n" + "=" * 60)
    print("SKILLS EXAMPLE")
    print("=" * 60)

    df = create_sample_data()

    # CSV Skill
    csv = CSVSkill()
    output_dir = Path(__file__).parent / "output"
    output_dir.mkdir(exist_ok=True)

    # Write CSV
    result = csv.execute("write", df=df, path=str(output_dir / "sample_data.csv"))
    print(f"\nCSV Write: {result.message}")

    # Get CSV info
    result = csv.execute("info", path=str(output_dir / "sample_data.csv"))
    print(f"CSV Info: {result.metadata['estimated_rows']} rows, "
          f"{result.metadata['column_count']} columns")

    # Profiling Skill
    profiler = ProfilingSkill()
    profile = profiler.execute("quick_profile", df=df)
    print(f"\nQuick Profile: {profile.data['shape']}")

    quality = profiler.execute("quality_score", df=df)
    print(f"Quality Score: {quality.data['overall']}/100 (Grade: {quality.data['grade']})")

    # Aggregation Skill
    agg = AggregationSkill()
    result = agg.execute(
        "groupby",
        df=df,
        by="category",
        agg={"sales": ["sum", "mean"], "quantity": "sum"}
    )
    print(f"\nAggregation: {result.message}")


if __name__ == "__main__":
    print("\n" + "=" * 60)
    print("DATA ANALYTICS CLAUDE - EXAMPLES")
    print("=" * 60)

    example_exploration()
    example_visualization()
    example_statistics()
    example_machine_learning()
    example_data_cleaning()
    example_pipeline()
    example_skills()

    print("\n" + "=" * 60)
    print("ALL EXAMPLES COMPLETED")
    print("=" * 60)
