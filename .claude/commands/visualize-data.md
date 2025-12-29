# Visualize Data

Create visualizations from a dataset.

## Usage
```
/visualize-data <file_path> [--type <chart_type>] [--columns <col1,col2>]
```

## Instructions

When this command is invoked:

1. **Load the data** from the specified file

2. **Create appropriate visualizations** based on the data:
   - For numeric columns: histograms, box plots, scatter plots
   - For categorical columns: bar charts, pie charts
   - For time series: line plots
   - Correlation heatmaps for multiple numeric columns

3. **Available chart types**:
   - `histogram`: Distribution of numeric column
   - `box`: Box plot for outlier visualization
   - `scatter`: Relationship between two numeric columns
   - `bar`: Category value counts
   - `line`: Time series or sequential data
   - `heatmap`: Correlation matrix
   - `pair`: Pair plot for multiple columns

4. **Save visualizations** to the output directory or display inline

## Examples

```
/visualize-data ./data/sales.csv --type histogram --columns revenue
/visualize-data ./data/sales.csv --type scatter --columns price,quantity
/visualize-data ./data/sales.csv --type heatmap
```
