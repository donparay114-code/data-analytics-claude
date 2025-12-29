# Data Analytics Claude

A comprehensive suite of data analytics sub-agents and skills for Claude Code, providing powerful data analysis, visualization, statistical testing, machine learning, and data pipeline capabilities.

## Features

### Sub-Agents

| Agent | Description |
|-------|-------------|
| **DataExplorationAgent** | Exploratory data analysis, profiling, and data quality assessment |
| **DataVisualizationAgent** | Create charts, plots, heatmaps, and dashboards |
| **StatisticalAnalysisAgent** | Hypothesis testing, ANOVA, correlation analysis |
| **MachineLearningAgent** | Model training, evaluation, and feature importance |
| **DataCleaningAgent** | Missing value handling, outlier treatment, data preprocessing |
| **DataPipelineAgent** | ETL operations, data transformations, pipeline orchestration |

### Skills

| Skill | Description |
|-------|-------------|
| **CSVSkill** | Read, write, merge, and manipulate CSV files |
| **ExcelSkill** | Excel file operations with formatting support |
| **SQLSkill** | Database queries and operations |
| **JSONSkill** | JSON parsing, flattening, and normalization |
| **ProfilingSkill** | Quick data profiling and quality scores |
| **ReportingSkill** | Generate text, markdown, and HTML reports |
| **AggregationSkill** | Group by, pivot tables, rolling aggregations |
| **SamplingSkill** | Random, stratified, bootstrap sampling |

## Installation

```bash
# Clone the repository
git clone https://github.com/your-org/data-analytics-claude.git
cd data-analytics-claude

# Install dependencies
pip install -e .

# Or with optional ML dependencies
pip install -e ".[ml]"

# For development
pip install -e ".[dev]"
```

## Quick Start

### Using Sub-Agents

```python
from src.agents import DataExplorationAgent, DataVisualizationAgent
import pandas as pd

# Load your data
df = pd.read_csv("your_data.csv")

# Exploratory Data Analysis
explorer = DataExplorationAgent()
explorer.data = df
result = explorer.analyze()
print(result.data["summary"])

# Get correlations
correlations = explorer.get_correlations(threshold=0.7)
print(correlations["significant_pairs"])

# Create visualizations
viz = DataVisualizationAgent()
viz.data = df
viz.histogram("revenue", save_path="revenue_dist.png")
viz.correlation_heatmap(save_path="correlations.png")
```

### Using Skills

```python
from src.skills import CSVSkill, ProfilingSkill

# Read CSV with custom options
csv = CSVSkill()
result = csv.execute("read", path="data.csv", encoding="utf-8")
df = result.data

# Quick profiling
profiler = ProfilingSkill()
profile = profiler.execute("quick_profile", df=df)
print(profile.data)

# Get quality score
quality = profiler.execute("quality_score", df=df)
print(f"Quality Grade: {quality.data['grade']}")
```

### Statistical Analysis

```python
from src.agents import StatisticalAnalysisAgent
import pandas as pd

df = pd.read_csv("experiment.csv")

stats = StatisticalAnalysisAgent()
stats.data = df

# T-test between groups
result = stats.t_test("group_a_scores", "group_b_scores")
print(result.interpretation)

# ANOVA
anova_result = stats.anova("score", "treatment_group")
print(anova_result)

# Correlation test
corr = stats.correlation_test("x", "y", method="pearson")
print(f"Correlation: {corr.statistic}, p-value: {corr.p_value}")
```

### Machine Learning

```python
from src.agents import MachineLearningAgent
import pandas as pd

df = pd.read_csv("customers.csv")

ml = MachineLearningAgent()
ml.data = df

# Prepare features
X_train, X_test, y_train, y_test = ml.prepare_features(
    target_column="churn",
    categorical_encoding="onehot",
    scaling="standard"
)

# Train and evaluate models
results = ml.compare_models(
    X_train, X_test, y_train, y_test,
    task="classification",
    models=["logistic_regression", "random_forest", "gradient_boosting"]
)

for name, metrics in results.items():
    print(f"{name}: Accuracy={metrics.metrics['accuracy']:.3f}")
```

### Data Pipelines

```python
from src.agents import DataPipelineAgent

pipeline = DataPipelineAgent()
pipeline.load_data("raw_data.csv")

# Build pipeline
pipeline.add_step(
    "remove_duplicates",
    pipeline.transform_drop_duplicates,
    description="Remove duplicate rows"
)
pipeline.add_step(
    "filter_active",
    pipeline.transform_filter,
    {"condition": "status == 'active'"},
    description="Keep only active records"
)
pipeline.add_step(
    "aggregate",
    pipeline.transform_groupby_agg,
    {"by": "category", "agg": {"amount": "sum", "count": "count"}},
    description="Aggregate by category"
)

# Execute pipeline
result = pipeline.run()
print(f"Pipeline completed: {result.steps_completed}/{result.total_steps} steps")

# Export results
pipeline.export("processed_data.parquet")
```

## Claude Code Commands

This repository includes custom slash commands for Claude Code:

| Command | Description |
|---------|-------------|
| `/analyze-data <file>` | Comprehensive data analysis |
| `/visualize-data <file>` | Create visualizations |
| `/clean-data <file>` | Data cleaning operations |
| `/ml-train <file>` | Train ML models |
| `/stats-test <file>` | Statistical hypothesis testing |
| `/generate-report <file>` | Generate data reports |

### Example Usage

```
/analyze-data ./data/sales.csv
/visualize-data ./data/sales.csv --type heatmap
/clean-data ./data/raw.csv --auto --output ./data/clean.csv
/ml-train ./data/customers.csv --target churn --task classification
/stats-test ./data/experiment.csv --test ttest --columns score --group treatment
/generate-report ./data/metrics.csv --format html --output ./reports/metrics.html
```

## Project Structure

```
data-analytics-claude/
├── src/
│   ├── agents/
│   │   ├── __init__.py
│   │   ├── base.py              # Base agent class
│   │   ├── exploration.py       # Data exploration agent
│   │   ├── visualization.py     # Visualization agent
│   │   ├── statistical.py       # Statistical analysis agent
│   │   ├── machine_learning.py  # ML agent
│   │   ├── cleaning.py          # Data cleaning agent
│   │   └── pipeline.py          # Pipeline agent
│   ├── skills/
│   │   ├── __init__.py
│   │   ├── base_skill.py        # Base skill class
│   │   ├── csv_skill.py         # CSV operations
│   │   ├── excel_skill.py       # Excel operations
│   │   ├── sql_skill.py         # SQL operations
│   │   ├── json_skill.py        # JSON operations
│   │   ├── profiling_skill.py   # Data profiling
│   │   ├── reporting_skill.py   # Report generation
│   │   ├── aggregation_skill.py # Data aggregation
│   │   └── sampling_skill.py    # Data sampling
│   └── utils/
│       ├── __init__.py
│       ├── data_utils.py        # Data utilities
│       ├── validation.py        # Data validation
│       └── formatters.py        # Output formatting
├── .claude/
│   └── commands/                # Claude Code slash commands
├── examples/                    # Usage examples
├── tests/                       # Test suite
├── pyproject.toml              # Project configuration
└── README.md
```

## Dependencies

**Core:**
- pandas >= 2.0.0
- numpy >= 1.24.0
- scipy >= 1.11.0
- scikit-learn >= 1.3.0

**Visualization:**
- matplotlib >= 3.7.0
- seaborn >= 0.12.0
- plotly >= 5.15.0

**Data I/O:**
- openpyxl >= 3.1.0
- sqlalchemy >= 2.0.0
- pyarrow >= 12.0.0

## Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

## License

MIT License - see [LICENSE](LICENSE) for details.
