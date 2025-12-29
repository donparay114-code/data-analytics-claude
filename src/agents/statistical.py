"""
Statistical Analysis Sub-Agent

Specialized agent for statistical analysis, including:
- Descriptive statistics
- Hypothesis testing
- ANOVA and t-tests
- Chi-square tests
- Regression analysis
- Time series analysis
"""

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
from scipy import stats
from scipy.stats import (
    ttest_ind, ttest_rel, mannwhitneyu, wilcoxon,
    f_oneway, kruskal, chi2_contingency, pearsonr, spearmanr
)

from .base import AnalysisResult, AnalysisStatus, BaseAnalyticsAgent


@dataclass
class TestResult:
    """Result of a statistical test."""
    test_name: str
    statistic: float
    p_value: float
    effect_size: Optional[float] = None
    confidence_interval: Optional[Tuple[float, float]] = None
    interpretation: str = ""
    significant: bool = False
    alpha: float = 0.05

    def to_dict(self) -> dict:
        return {
            "test_name": self.test_name,
            "statistic": round(self.statistic, 4),
            "p_value": round(self.p_value, 6),
            "effect_size": round(self.effect_size, 4) if self.effect_size else None,
            "confidence_interval": self.confidence_interval,
            "interpretation": self.interpretation,
            "significant": self.significant,
            "alpha": self.alpha
        }


class StatisticalAnalysisAgent(BaseAnalyticsAgent):
    """
    Agent specialized in statistical analysis.

    Capabilities:
    - Descriptive statistics calculation
    - Hypothesis testing (t-tests, ANOVA, chi-square)
    - Correlation analysis
    - Regression analysis
    - Effect size calculations
    - Confidence intervals
    """

    def __init__(self):
        super().__init__(
            name="Statistical Analysis Agent",
            description="Performs statistical tests and analysis"
        )
        self.alpha = 0.05  # Default significance level

    def set_alpha(self, alpha: float = 0.05):
        """Set the significance level for hypothesis tests."""
        if not 0 < alpha < 1:
            raise ValueError("Alpha must be between 0 and 1")
        self.alpha = alpha

    def analyze(self, **kwargs) -> AnalysisResult:
        """Perform comprehensive statistical analysis."""
        validation = self.validate_data()
        if validation.status == AnalysisStatus.ERROR:
            return validation

        try:
            descriptive = self.descriptive_statistics()
            normality = self.test_normality()

            return AnalysisResult(
                status=AnalysisStatus.SUCCESS,
                message="Statistical analysis complete",
                data={
                    "descriptive": descriptive,
                    "normality_tests": normality,
                },
                metadata=self._metadata,
                warnings=validation.warnings
            )
        except Exception as e:
            return AnalysisResult(
                status=AnalysisStatus.ERROR,
                message=f"Analysis failed: {str(e)}",
                errors=[str(e)]
            )

    def descriptive_statistics(
        self,
        columns: Optional[List[str]] = None,
        include_advanced: bool = True
    ) -> Dict[str, Dict[str, float]]:
        """
        Calculate descriptive statistics for numeric columns.

        Args:
            columns: Specific columns to analyze (default: all numeric)
            include_advanced: Include skewness, kurtosis, etc.

        Returns:
            Dictionary of statistics per column
        """
        col_types = self.get_column_types()
        cols = columns or col_types["numeric"]

        results = {}

        for col in cols:
            if col not in self._data.columns:
                continue

            series = self._data[col].dropna()

            stats_dict = {
                "count": len(series),
                "mean": float(series.mean()),
                "std": float(series.std()),
                "min": float(series.min()),
                "25%": float(series.quantile(0.25)),
                "50%": float(series.median()),
                "75%": float(series.quantile(0.75)),
                "max": float(series.max()),
                "range": float(series.max() - series.min()),
                "iqr": float(series.quantile(0.75) - series.quantile(0.25)),
            }

            if include_advanced and len(series) > 2:
                stats_dict.update({
                    "variance": float(series.var()),
                    "sem": float(series.sem()),
                    "skewness": float(stats.skew(series)),
                    "kurtosis": float(stats.kurtosis(series)),
                    "cv": float(series.std() / series.mean()) if series.mean() != 0 else None,
                })

            results[col] = stats_dict

        return results

    def test_normality(
        self,
        columns: Optional[List[str]] = None,
        method: str = "shapiro"
    ) -> Dict[str, TestResult]:
        """
        Test normality of numeric columns.

        Args:
            columns: Columns to test (default: all numeric)
            method: Test method ('shapiro', 'anderson', 'dagostino')

        Returns:
            Dictionary of test results per column
        """
        col_types = self.get_column_types()
        cols = columns or col_types["numeric"]

        results = {}

        for col in cols:
            series = self._data[col].dropna()

            if len(series) < 8:
                continue

            # Limit sample size for Shapiro (max 5000)
            sample = series.sample(min(5000, len(series)), random_state=42)

            if method == "shapiro":
                stat, p = stats.shapiro(sample)
                test_name = "Shapiro-Wilk"
            elif method == "dagostino":
                stat, p = stats.normaltest(sample)
                test_name = "D'Agostino-Pearson"
            else:
                result = stats.anderson(sample)
                stat, p = result.statistic, 0.05  # Use critical value
                test_name = "Anderson-Darling"

            significant = p < self.alpha
            interpretation = (
                f"Data is {'NOT ' if significant else ''}normally distributed "
                f"(p={p:.4f}, α={self.alpha})"
            )

            results[col] = TestResult(
                test_name=test_name,
                statistic=stat,
                p_value=p,
                interpretation=interpretation,
                significant=significant,
                alpha=self.alpha
            )

        return results

    def t_test(
        self,
        group1: Union[str, pd.Series, List],
        group2: Union[str, pd.Series, List],
        paired: bool = False,
        equal_var: bool = True
    ) -> TestResult:
        """
        Perform t-test between two groups.

        Args:
            group1: First group (column name or data)
            group2: Second group (column name or data)
            paired: Whether to perform paired t-test
            equal_var: Assume equal variances (only for independent)

        Returns:
            TestResult with test statistics
        """
        # Convert to arrays
        g1 = self._data[group1].dropna() if isinstance(group1, str) else pd.Series(group1).dropna()
        g2 = self._data[group2].dropna() if isinstance(group2, str) else pd.Series(group2).dropna()

        if paired:
            if len(g1) != len(g2):
                raise ValueError("Paired t-test requires equal sample sizes")
            stat, p = ttest_rel(g1, g2)
            test_name = "Paired t-test"
        else:
            stat, p = ttest_ind(g1, g2, equal_var=equal_var)
            test_name = f"Independent t-test {'(equal var)' if equal_var else '(Welch)'}"

        # Calculate Cohen's d effect size
        pooled_std = np.sqrt(((len(g1) - 1) * g1.std()**2 + (len(g2) - 1) * g2.std()**2) /
                            (len(g1) + len(g2) - 2))
        cohens_d = (g1.mean() - g2.mean()) / pooled_std if pooled_std > 0 else 0

        significant = p < self.alpha
        effect_interp = (
            "negligible" if abs(cohens_d) < 0.2 else
            "small" if abs(cohens_d) < 0.5 else
            "medium" if abs(cohens_d) < 0.8 else
            "large"
        )

        interpretation = (
            f"{'Significant' if significant else 'No significant'} difference between groups "
            f"(t={stat:.3f}, p={p:.4f}, Cohen's d={cohens_d:.3f} [{effect_interp}])"
        )

        return TestResult(
            test_name=test_name,
            statistic=stat,
            p_value=p,
            effect_size=cohens_d,
            interpretation=interpretation,
            significant=significant,
            alpha=self.alpha
        )

    def mann_whitney_u(
        self,
        group1: Union[str, pd.Series],
        group2: Union[str, pd.Series]
    ) -> TestResult:
        """
        Perform Mann-Whitney U test (non-parametric alternative to t-test).

        Args:
            group1: First group (column name or data)
            group2: Second group (column name or data)

        Returns:
            TestResult with test statistics
        """
        g1 = self._data[group1].dropna() if isinstance(group1, str) else pd.Series(group1).dropna()
        g2 = self._data[group2].dropna() if isinstance(group2, str) else pd.Series(group2).dropna()

        stat, p = mannwhitneyu(g1, g2, alternative="two-sided")

        # Calculate effect size (rank-biserial correlation)
        n1, n2 = len(g1), len(g2)
        effect_size = 1 - (2 * stat) / (n1 * n2)

        significant = p < self.alpha
        interpretation = (
            f"{'Significant' if significant else 'No significant'} difference "
            f"(U={stat:.1f}, p={p:.4f}, r={effect_size:.3f})"
        )

        return TestResult(
            test_name="Mann-Whitney U",
            statistic=stat,
            p_value=p,
            effect_size=effect_size,
            interpretation=interpretation,
            significant=significant,
            alpha=self.alpha
        )

    def anova(
        self,
        value_column: str,
        group_column: str,
        posthoc: bool = True
    ) -> Dict[str, Any]:
        """
        Perform one-way ANOVA.

        Args:
            value_column: Numeric column with values
            group_column: Categorical column defining groups
            posthoc: Whether to perform post-hoc tests

        Returns:
            Dictionary with ANOVA results and optional post-hoc tests
        """
        groups = [
            group[value_column].dropna()
            for name, group in self._data.groupby(group_column)
        ]

        stat, p = f_oneway(*groups)

        # Calculate effect size (eta-squared)
        ss_between = sum(len(g) * (g.mean() - self._data[value_column].mean())**2 for g in groups)
        ss_total = sum((self._data[value_column].dropna() - self._data[value_column].mean())**2)
        eta_squared = ss_between / ss_total if ss_total > 0 else 0

        significant = p < self.alpha
        interpretation = (
            f"{'Significant' if significant else 'No significant'} difference between groups "
            f"(F={stat:.3f}, p={p:.4f}, η²={eta_squared:.3f})"
        )

        result = {
            "main_test": TestResult(
                test_name="One-way ANOVA",
                statistic=stat,
                p_value=p,
                effect_size=eta_squared,
                interpretation=interpretation,
                significant=significant,
                alpha=self.alpha
            ).to_dict()
        }

        # Post-hoc pairwise comparisons if significant
        if posthoc and significant:
            group_names = self._data[group_column].unique()
            posthoc_results = []

            for i, name1 in enumerate(group_names):
                for name2 in group_names[i+1:]:
                    g1 = self._data[self._data[group_column] == name1][value_column].dropna()
                    g2 = self._data[self._data[group_column] == name2][value_column].dropna()
                    stat_ph, p_ph = ttest_ind(g1, g2)

                    # Bonferroni correction
                    n_comparisons = len(group_names) * (len(group_names) - 1) / 2
                    p_adjusted = min(p_ph * n_comparisons, 1.0)

                    posthoc_results.append({
                        "group1": str(name1),
                        "group2": str(name2),
                        "t_statistic": round(stat_ph, 4),
                        "p_value": round(p_ph, 6),
                        "p_adjusted": round(p_adjusted, 6),
                        "significant": p_adjusted < self.alpha
                    })

            result["posthoc"] = posthoc_results

        return result

    def kruskal_wallis(
        self,
        value_column: str,
        group_column: str
    ) -> TestResult:
        """
        Perform Kruskal-Wallis H-test (non-parametric alternative to ANOVA).

        Args:
            value_column: Numeric column with values
            group_column: Categorical column defining groups

        Returns:
            TestResult with test statistics
        """
        groups = [
            group[value_column].dropna().values
            for name, group in self._data.groupby(group_column)
        ]

        stat, p = kruskal(*groups)

        significant = p < self.alpha
        interpretation = (
            f"{'Significant' if significant else 'No significant'} difference between groups "
            f"(H={stat:.3f}, p={p:.4f})"
        )

        return TestResult(
            test_name="Kruskal-Wallis H",
            statistic=stat,
            p_value=p,
            interpretation=interpretation,
            significant=significant,
            alpha=self.alpha
        )

    def chi_square_test(
        self,
        column1: str,
        column2: str,
        correction: bool = True
    ) -> Dict[str, Any]:
        """
        Perform chi-square test of independence.

        Args:
            column1: First categorical column
            column2: Second categorical column
            correction: Apply Yates' correction

        Returns:
            Dictionary with test results and contingency table
        """
        contingency = pd.crosstab(self._data[column1], self._data[column2])
        chi2, p, dof, expected = chi2_contingency(contingency, correction=correction)

        # Calculate Cramér's V for effect size
        n = contingency.sum().sum()
        min_dim = min(contingency.shape) - 1
        cramers_v = np.sqrt(chi2 / (n * min_dim)) if min_dim > 0 and n > 0 else 0

        significant = p < self.alpha
        interpretation = (
            f"{'Significant' if significant else 'No significant'} association "
            f"(χ²={chi2:.3f}, p={p:.4f}, Cramér's V={cramers_v:.3f})"
        )

        return {
            "test": TestResult(
                test_name="Chi-square test of independence",
                statistic=chi2,
                p_value=p,
                effect_size=cramers_v,
                interpretation=interpretation,
                significant=significant,
                alpha=self.alpha
            ).to_dict(),
            "degrees_of_freedom": dof,
            "contingency_table": contingency.to_dict(),
            "expected_frequencies": pd.DataFrame(
                expected,
                index=contingency.index,
                columns=contingency.columns
            ).round(2).to_dict()
        }

    def correlation_test(
        self,
        x: str,
        y: str,
        method: str = "pearson"
    ) -> TestResult:
        """
        Test correlation between two variables.

        Args:
            x: First column name
            y: Second column name
            method: Correlation method ('pearson' or 'spearman')

        Returns:
            TestResult with correlation coefficient and p-value
        """
        # Get clean paired data
        df = self._data[[x, y]].dropna()
        x_data, y_data = df[x], df[y]

        if method == "pearson":
            corr, p = pearsonr(x_data, y_data)
            test_name = "Pearson correlation"
        else:
            corr, p = spearmanr(x_data, y_data)
            test_name = "Spearman correlation"

        significant = p < self.alpha
        strength = (
            "negligible" if abs(corr) < 0.1 else
            "weak" if abs(corr) < 0.3 else
            "moderate" if abs(corr) < 0.5 else
            "strong" if abs(corr) < 0.7 else
            "very strong"
        )
        direction = "positive" if corr > 0 else "negative"

        interpretation = (
            f"{'Significant' if significant else 'No significant'} {strength} {direction} "
            f"correlation (r={corr:.3f}, p={p:.4f})"
        )

        return TestResult(
            test_name=test_name,
            statistic=corr,
            p_value=p,
            effect_size=corr,
            interpretation=interpretation,
            significant=significant,
            alpha=self.alpha
        )

    def confidence_interval(
        self,
        column: str,
        confidence: float = 0.95,
        method: str = "normal"
    ) -> Dict[str, Any]:
        """
        Calculate confidence interval for a column.

        Args:
            column: Column name
            confidence: Confidence level (default 0.95)
            method: Method ('normal', 'bootstrap')

        Returns:
            Dictionary with confidence interval bounds
        """
        series = self._data[column].dropna()
        n = len(series)
        mean = series.mean()
        se = series.sem()

        if method == "normal":
            t_val = stats.t.ppf((1 + confidence) / 2, n - 1)
            lower = mean - t_val * se
            upper = mean + t_val * se
        else:
            # Bootstrap method
            bootstrap_means = []
            for _ in range(1000):
                sample = series.sample(n, replace=True)
                bootstrap_means.append(sample.mean())
            alpha = 1 - confidence
            lower = np.percentile(bootstrap_means, alpha / 2 * 100)
            upper = np.percentile(bootstrap_means, (1 - alpha / 2) * 100)

        return {
            "mean": round(mean, 4),
            "confidence": confidence,
            "lower_bound": round(lower, 4),
            "upper_bound": round(upper, 4),
            "margin_of_error": round((upper - lower) / 2, 4),
            "method": method,
            "sample_size": n
        }

    def power_analysis(
        self,
        effect_size: float,
        sample_size: Optional[int] = None,
        alpha: float = 0.05,
        power: float = 0.8
    ) -> Dict[str, float]:
        """
        Perform statistical power analysis for t-test.

        Args:
            effect_size: Cohen's d effect size
            sample_size: Sample size (if None, calculates required size)
            alpha: Significance level
            power: Desired power (if calculating sample size)

        Returns:
            Dictionary with power analysis results
        """
        from scipy.stats import norm

        if sample_size:
            # Calculate power for given sample size
            se = 1 / np.sqrt(sample_size)
            z_alpha = norm.ppf(1 - alpha / 2)
            z_power = (effect_size / se) - z_alpha
            calculated_power = norm.cdf(z_power)

            return {
                "effect_size": effect_size,
                "sample_size": sample_size,
                "alpha": alpha,
                "power": round(calculated_power, 4)
            }
        else:
            # Calculate required sample size for desired power
            z_alpha = norm.ppf(1 - alpha / 2)
            z_power = norm.ppf(power)
            required_n = int(np.ceil(((z_alpha + z_power) / effect_size) ** 2))

            return {
                "effect_size": effect_size,
                "required_sample_size": required_n,
                "alpha": alpha,
                "target_power": power
            }
