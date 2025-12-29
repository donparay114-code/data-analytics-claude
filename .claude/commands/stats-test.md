# Statistical Test

Perform statistical tests on data.

## Usage
```
/stats-test <file_path> --test <test_type> --columns <col1,col2> [--group <group_col>]
```

## Instructions

When this command is invoked:

1. **Load the data** and validate columns exist

2. **Perform the requested statistical test**:
   - t-test: Compare means of two groups
   - anova: Compare means across multiple groups
   - chi-square: Test independence of categorical variables
   - correlation: Test correlation between numeric variables
   - normality: Test if data follows normal distribution
   - mann-whitney: Non-parametric alternative to t-test

3. **Report results including**:
   - Test statistic value
   - P-value
   - Effect size (where applicable)
   - Interpretation (significant or not at α=0.05)
   - Confidence intervals

4. **Provide recommendations** based on results

## Examples

```
# T-test comparing two groups
/stats-test ./data/experiment.csv --test ttest --columns score --group treatment

# ANOVA for multiple groups
/stats-test ./data/survey.csv --test anova --columns satisfaction --group age_group

# Chi-square test
/stats-test ./data/customers.csv --test chi-square --columns gender,purchase_category

# Correlation test
/stats-test ./data/sales.csv --test correlation --columns price,quantity

# Normality test
/stats-test ./data/measurements.csv --test normality --columns value
```

## Available Tests

| Test | Purpose | Requirements |
|------|---------|--------------|
| ttest | Compare two group means | 1 numeric, 1 binary group column |
| anova | Compare multiple group means | 1 numeric, 1 categorical group column |
| chi-square | Test categorical independence | 2 categorical columns |
| correlation | Test linear relationship | 2 numeric columns |
| normality | Test normal distribution | 1 numeric column |
| mann-whitney | Non-parametric mean comparison | 1 numeric, 1 binary group column |
