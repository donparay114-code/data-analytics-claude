# Generate Report

Generate a comprehensive data report.

## Usage
```
/generate-report <file_path> [--format <text|markdown|html>] [--output <output_path>]
```

## Instructions

When this command is invoked:

1. **Load and analyze the data** thoroughly

2. **Generate a comprehensive report** including:

   **Executive Summary**
   - Key findings
   - Data quality score
   - Recommendations

   **Dataset Overview**
   - Number of rows and columns
   - Memory usage
   - Column types breakdown

   **Data Quality Assessment**
   - Completeness score
   - Missing values by column
   - Duplicate rows
   - Potential data issues

   **Statistical Summary**
   - Descriptive statistics for numeric columns
   - Value distributions for categorical columns
   - Correlation analysis

   **Visualizations** (for HTML format)
   - Distribution plots
   - Correlation heatmap
   - Missing values visualization

   **Recommendations**
   - Data cleaning suggestions
   - Feature engineering ideas
   - Analysis recommendations

3. **Save the report** in the requested format

## Examples

```
# Generate markdown report
/generate-report ./data/sales.csv --format markdown --output ./reports/sales_report.md

# Generate HTML report with visualizations
/generate-report ./data/customers.csv --format html --output ./reports/customer_analysis.html

# Quick text report to console
/generate-report ./data/metrics.csv --format text
```

## Output Formats

| Format | Description |
|--------|-------------|
| text | Plain text report for terminal viewing |
| markdown | GitHub-flavored markdown, suitable for documentation |
| html | Interactive HTML with styling and embedded visualizations |
