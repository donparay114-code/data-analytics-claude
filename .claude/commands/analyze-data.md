# Analyze Data

Perform comprehensive data analysis on a dataset file.

## Usage
```
/analyze-data <file_path>
```

## Instructions

When this command is invoked with a file path:

1. **Load the data** using appropriate reader based on file extension (CSV, Excel, JSON, Parquet)

2. **Generate a comprehensive analysis** including:
   - Dataset overview (rows, columns, memory usage)
   - Column profiling (types, missing values, unique counts)
   - Statistical summary for numeric columns
   - Value distribution for categorical columns
   - Data quality assessment
   - Correlation analysis for numeric columns

3. **Identify potential issues**:
   - Missing values
   - Duplicate rows
   - Outliers
   - High cardinality columns
   - Constant columns

4. **Provide recommendations** for data cleaning and preparation

## Example

```
/analyze-data ./data/sales.csv
```

This will analyze the sales.csv file and provide a full exploratory data analysis report.
