# Data Analytics Claude

A comprehensive suite of data analytics sub-agents and skills for Claude Code, providing powerful data analysis, visualization, statistical testing, machine learning, and data pipeline capabilities.

## Features

### Core Sub-Agents

| Agent | Description |
|-------|-------------|
| **DataExplorationAgent** | Exploratory data analysis, profiling, and data quality assessment |
| **DataVisualizationAgent** | Create charts, plots, heatmaps, and dashboards |
| **StatisticalAnalysisAgent** | Hypothesis testing, ANOVA, correlation analysis |
| **MachineLearningAgent** | Model training, evaluation, and feature importance |
| **DataCleaningAgent** | Missing value handling, outlier treatment, data preprocessing |
| **DataPipelineAgent** | ETL operations, data transformations, pipeline orchestration |

### Entertainment Industry Agents (Music & Film/TV Streaming)

| Agent | Description |
|-------|-------------|
| **DataScientistAgent** | Audio feature analysis, viewership trends, A/B testing, audience segmentation |
| **DataAnalystAgent** | KPI dashboards, playlist performance, executive reporting, streaming metrics |
| **DataEngineerAgent** | Spotify/Netflix ETL pipelines, data lake architecture, real-time processing |
| **PythonProAgent** | Code optimization, streaming data processing, performance profiling |
| **MLEngineerAgent** | Recommendation systems (collaborative, content-based, hybrid), matrix factorization |
| **NLPEngineerAgent** | Sentiment analysis for reviews, text classification, content tagging |
| **DatabaseOptimizerAgent** | Query optimization, partitioning strategies, large-scale viewership data |

### Core Skills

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

### Entertainment Industry Skills

| Skill | Description |
|-------|-------------|
| **StreamingSkill** | Music/video streaming analytics - play counts, listen time, watch patterns |
| **RecommendationSkill** | Quick recommendations - similar items, trending, personalized suggestions |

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

### Entertainment Industry - Music Streaming Analytics

```python
from src.agents import DataScientistAgent, MLEngineerAgent
from src.skills import StreamingSkill, RecommendationSkill
import pandas as pd

# Music streaming data
tracks_df = pd.read_csv("spotify_tracks.csv")
plays_df = pd.read_csv("user_plays.csv")

# Audio feature analysis
data_scientist = DataScientistAgent()
data_scientist.data = tracks_df
audio_analysis = data_scientist.analyze_audio_features(
    features=["danceability", "energy", "valence", "tempo"]
)
print(audio_analysis.data["clusters"])

# Streaming metrics
streaming = StreamingSkill()
plays_result = streaming.execute(
    "play_counts",
    df=plays_df,
    item_col="track_id"
)
print(plays_result.data["total_plays"])

# Get recommendations
recommender = RecommendationSkill()
similar = recommender.execute(
    "similar_items",
    df=tracks_df,
    item_id="track_123",
    item_col="track_id",
    feature_cols=["danceability", "energy", "valence"]
)
print(similar.data["recommendations"])
```

### Entertainment Industry - Film/TV Streaming Analytics

```python
from src.agents import DataAnalystAgent, NLPEngineerAgent, DatabaseOptimizerAgent
from src.skills import RecommendationSkill
import pandas as pd

# Load Netflix-style data
viewership_df = pd.read_csv("viewership.csv")
reviews_df = pd.read_csv("reviews.csv")

# KPI Dashboard
analyst = DataAnalystAgent()
analyst.data = viewership_df
dashboard = analyst.create_streaming_dashboard(
    metrics=["watch_time", "completion_rate", "retention"],
    dimensions=["genre", "release_year"]
)
print(dashboard.data["kpis"])

# Sentiment analysis on reviews
nlp = NLPEngineerAgent()
nlp.data = reviews_df
sentiment = nlp.analyze_sentiment(text_column="review_text")
print(f"Average sentiment: {sentiment.data['overall_sentiment']}")

# Database optimization for large-scale data
db_optimizer = DatabaseOptimizerAgent()
db_optimizer.data = viewership_df
optimization_plan = db_optimizer.suggest_optimizations(
    query_patterns=["time_series", "aggregation", "join"]
)
print(optimization_plan.data["recommendations"])

# Personalized recommendations
recommender = RecommendationSkill()
personalized = recommender.execute(
    "for_you",
    df=viewership_df,
    user_id="user_456",
    user_col="user_id",
    item_col="title_id",
    rating_col="watch_percentage"
)
print(personalized.data["recommendations"])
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
│   │   ├── base.py                # Base agent class
│   │   │
│   │   │  # Core Analytics Agents
│   │   ├── exploration.py         # Data exploration agent
│   │   ├── visualization.py       # Visualization agent
│   │   ├── statistical.py         # Statistical analysis agent
│   │   ├── machine_learning.py    # ML agent
│   │   ├── cleaning.py            # Data cleaning agent
│   │   ├── pipeline.py            # Pipeline agent
│   │   │
│   │   │  # Entertainment Industry Agents
│   │   ├── data_scientist.py      # Audio/viewership analytics
│   │   ├── data_analyst.py        # KPI dashboards & metrics
│   │   ├── data_engineer.py       # Spotify/Netflix ETL
│   │   ├── python_pro.py          # Code optimization
│   │   ├── ml_engineer.py         # Recommendation systems
│   │   ├── nlp_engineer.py        # Sentiment analysis
│   │   └── database_optimizer.py  # Large-scale data handling
│   │
│   ├── skills/
│   │   ├── __init__.py
│   │   ├── base_skill.py          # Base skill class
│   │   │
│   │   │  # Core Data Skills
│   │   ├── csv_skill.py           # CSV operations
│   │   ├── excel_skill.py         # Excel operations
│   │   ├── sql_skill.py           # SQL operations
│   │   ├── json_skill.py          # JSON operations
│   │   ├── profiling_skill.py     # Data profiling
│   │   ├── reporting_skill.py     # Report generation
│   │   ├── aggregation_skill.py   # Data aggregation
│   │   ├── sampling_skill.py      # Data sampling
│   │   │
│   │   │  # Entertainment Industry Skills
│   │   ├── streaming_skill.py     # Streaming analytics
│   │   └── recommendation_skill.py # Recommendation utilities
│   │
│   └── utils/
│       ├── __init__.py
│       ├── data_utils.py          # Data utilities
│       ├── validation.py          # Data validation
│       └── formatters.py          # Output formatting
├── .claude/
│   └── commands/                  # Claude Code slash commands
├── examples/                      # Usage examples
├── tests/                         # Test suite
├── pyproject.toml                 # Project configuration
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
