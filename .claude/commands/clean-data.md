# Clean Data

Perform data cleaning operations on a dataset.

## Usage
```
/clean-data <file_path> [--auto] [--output <output_path>]
```

## Instructions

When this command is invoked:

1. **Load and analyze the data** to identify cleaning requirements

2. **Identify issues**:
   - Missing values (by column)
   - Duplicate rows
   - Outliers in numeric columns
   - Inconsistent text formatting
   - Invalid data types

3. **Apply cleaning operations** (in auto mode or interactively):
   - Handle missing values (drop, fill with mean/median/mode)
   - Remove duplicate rows
   - Handle outliers (clip, remove, or convert to NaN)
   - Standardize text (lowercase, trim whitespace)
   - Convert data types as needed
   - Drop constant or near-constant columns

4. **Generate a cleaning report** showing:
   - Operations performed
   - Rows/values affected
   - Before/after statistics

5. **Save cleaned data** to output path if specified

## Examples

```
# Auto-clean with sensible defaults
/clean-data ./data/raw_sales.csv --auto --output ./data/clean_sales.csv

# Interactive cleaning (review each step)
/clean-data ./data/raw_sales.csv
```
