"""
Sampling Skill

Data sampling and subset selection capabilities.
"""

from typing import Any, Dict, List, Optional, Union

import pandas as pd
import numpy as np

from .base_skill import BaseSkill, SkillResult


class SamplingSkill(BaseSkill):
    """
    Skill for data sampling operations.

    Operations:
    - Random sampling
    - Stratified sampling
    - Systematic sampling
    - Bootstrap sampling
    - Train/test splitting
    """

    def __init__(self):
        super().__init__(
            name="Sampling Skill",
            description="Perform various data sampling operations"
        )

    def execute(
        self,
        operation: str,
        **kwargs
    ) -> SkillResult:
        """Execute a sampling operation."""
        operations = {
            "random": self.random_sample,
            "stratified": self.stratified_sample,
            "systematic": self.systematic_sample,
            "bootstrap": self.bootstrap_sample,
            "split": self.train_test_split,
            "kfold": self.k_fold_split,
            "time_split": self.time_series_split,
        }

        if operation not in operations:
            return SkillResult(
                success=False,
                message=f"Unknown operation: {operation}",
                error=f"Available operations: {list(operations.keys())}"
            )

        try:
            return operations[operation](**kwargs)
        except Exception as e:
            return SkillResult(
                success=False,
                message=f"Operation '{operation}' failed",
                error=str(e)
            )

    def random_sample(
        self,
        df: pd.DataFrame,
        n: Optional[int] = None,
        frac: Optional[float] = None,
        replace: bool = False,
        random_state: Optional[int] = None,
        weights: Optional[str] = None
    ) -> SkillResult:
        """
        Random sampling from DataFrame.

        Args:
            df: DataFrame to sample from
            n: Number of samples
            frac: Fraction of samples
            replace: Sample with replacement
            random_state: Random seed
            weights: Column name for sampling weights

        Returns:
            SkillResult with sampled DataFrame
        """
        sample = df.sample(
            n=n,
            frac=frac,
            replace=replace,
            random_state=random_state,
            weights=weights
        )

        return SkillResult(
            success=True,
            message=f"Sampled {len(sample)} rows ({len(sample)/len(df)*100:.1f}%)",
            data=sample,
            metadata={
                "original_size": len(df),
                "sample_size": len(sample),
                "fraction": len(sample) / len(df)
            }
        )

    def stratified_sample(
        self,
        df: pd.DataFrame,
        stratify_column: str,
        n: Optional[int] = None,
        frac: Optional[float] = None,
        random_state: Optional[int] = None
    ) -> SkillResult:
        """
        Stratified sampling maintaining class proportions.

        Args:
            df: DataFrame to sample from
            stratify_column: Column to stratify by
            n: Number of samples per stratum (or total if frac is None)
            frac: Fraction per stratum
            random_state: Random seed

        Returns:
            SkillResult with stratified sample
        """
        if frac is not None:
            # Sample fraction from each group
            sample = df.groupby(stratify_column, group_keys=False).apply(
                lambda x: x.sample(frac=frac, random_state=random_state)
            )
        elif n is not None:
            # Sample n from each group, or proportionally from total
            group_counts = df[stratify_column].value_counts()

            if n > len(df):
                n = len(df)

            # Calculate proportional allocation
            proportions = group_counts / len(df)
            samples_per_group = (proportions * n).round().astype(int)

            samples = []
            for group, count in samples_per_group.items():
                group_df = df[df[stratify_column] == group]
                sample_count = min(count, len(group_df))
                if sample_count > 0:
                    samples.append(group_df.sample(n=sample_count, random_state=random_state))

            sample = pd.concat(samples, ignore_index=True)
        else:
            return SkillResult(
                success=False,
                message="Either n or frac must be specified",
                error="Missing sampling parameter"
            )

        # Verify stratification
        original_props = df[stratify_column].value_counts(normalize=True)
        sample_props = sample[stratify_column].value_counts(normalize=True)

        return SkillResult(
            success=True,
            message=f"Stratified sample: {len(sample)} rows",
            data=sample,
            metadata={
                "stratify_column": stratify_column,
                "original_proportions": original_props.to_dict(),
                "sample_proportions": sample_props.to_dict()
            }
        )

    def systematic_sample(
        self,
        df: pd.DataFrame,
        step: int,
        start: int = 0
    ) -> SkillResult:
        """
        Systematic sampling (every nth row).

        Args:
            df: DataFrame to sample from
            step: Take every step-th row
            start: Starting offset

        Returns:
            SkillResult with systematic sample
        """
        indices = range(start, len(df), step)
        sample = df.iloc[list(indices)]

        return SkillResult(
            success=True,
            message=f"Systematic sample: {len(sample)} rows (every {step}th)",
            data=sample,
            metadata={
                "step": step,
                "start": start,
                "sample_size": len(sample)
            }
        )

    def bootstrap_sample(
        self,
        df: pd.DataFrame,
        n_samples: int = 1000,
        sample_size: Optional[int] = None,
        statistic: Optional[str] = None,
        column: Optional[str] = None,
        random_state: Optional[int] = None
    ) -> SkillResult:
        """
        Bootstrap sampling for statistical estimation.

        Args:
            df: DataFrame to sample from
            n_samples: Number of bootstrap samples
            sample_size: Size of each sample (default: same as original)
            statistic: Statistic to compute ('mean', 'median', 'std')
            column: Column to compute statistic on
            random_state: Random seed

        Returns:
            SkillResult with bootstrap samples or statistics
        """
        np.random.seed(random_state)

        sample_size = sample_size or len(df)

        if statistic and column:
            # Compute bootstrap distribution of statistic
            statistics = []
            for _ in range(n_samples):
                boot_sample = df.sample(n=sample_size, replace=True)
                if statistic == "mean":
                    stat = boot_sample[column].mean()
                elif statistic == "median":
                    stat = boot_sample[column].median()
                elif statistic == "std":
                    stat = boot_sample[column].std()
                else:
                    stat = getattr(boot_sample[column], statistic)()
                statistics.append(stat)

            statistics = np.array(statistics)

            return SkillResult(
                success=True,
                message=f"Bootstrap {statistic}: {len(statistics)} samples",
                data={
                    "statistics": statistics.tolist(),
                    "mean": float(np.mean(statistics)),
                    "std": float(np.std(statistics)),
                    "ci_95": (float(np.percentile(statistics, 2.5)),
                              float(np.percentile(statistics, 97.5)))
                },
                metadata={
                    "n_samples": n_samples,
                    "statistic": statistic,
                    "column": column
                }
            )
        else:
            # Return single bootstrap sample
            sample = df.sample(n=sample_size, replace=True)

            return SkillResult(
                success=True,
                message=f"Bootstrap sample: {len(sample)} rows",
                data=sample,
                metadata={
                    "sample_size": sample_size,
                    "with_replacement": True
                }
            )

    def train_test_split(
        self,
        df: pd.DataFrame,
        test_size: float = 0.2,
        stratify_column: Optional[str] = None,
        random_state: Optional[int] = None,
        shuffle: bool = True
    ) -> SkillResult:
        """
        Split data into train and test sets.

        Args:
            df: DataFrame to split
            test_size: Fraction for test set
            stratify_column: Column for stratified split
            random_state: Random seed
            shuffle: Shuffle before splitting

        Returns:
            SkillResult with train and test DataFrames
        """
        from sklearn.model_selection import train_test_split as sklearn_split

        if stratify_column:
            stratify = df[stratify_column]
        else:
            stratify = None

        train, test = sklearn_split(
            df,
            test_size=test_size,
            stratify=stratify,
            random_state=random_state,
            shuffle=shuffle
        )

        return SkillResult(
            success=True,
            message=f"Split: {len(train)} train, {len(test)} test",
            data={"train": train, "test": test},
            metadata={
                "train_size": len(train),
                "test_size": len(test),
                "train_fraction": len(train) / len(df),
                "test_fraction": len(test) / len(df),
                "stratified": stratify_column is not None
            }
        )

    def k_fold_split(
        self,
        df: pd.DataFrame,
        n_splits: int = 5,
        stratify_column: Optional[str] = None,
        shuffle: bool = True,
        random_state: Optional[int] = None
    ) -> SkillResult:
        """
        Create K-fold cross-validation splits.

        Args:
            df: DataFrame to split
            n_splits: Number of folds
            stratify_column: Column for stratified split
            shuffle: Shuffle before splitting
            random_state: Random seed

        Returns:
            SkillResult with fold indices
        """
        from sklearn.model_selection import KFold, StratifiedKFold

        if stratify_column:
            kf = StratifiedKFold(
                n_splits=n_splits,
                shuffle=shuffle,
                random_state=random_state
            )
            y = df[stratify_column]
            splits = list(kf.split(df, y))
        else:
            kf = KFold(
                n_splits=n_splits,
                shuffle=shuffle,
                random_state=random_state
            )
            splits = list(kf.split(df))

        folds = []
        for i, (train_idx, val_idx) in enumerate(splits):
            folds.append({
                "fold": i + 1,
                "train_indices": train_idx.tolist(),
                "val_indices": val_idx.tolist(),
                "train_size": len(train_idx),
                "val_size": len(val_idx)
            })

        return SkillResult(
            success=True,
            message=f"Created {n_splits} folds",
            data=folds,
            metadata={
                "n_splits": n_splits,
                "stratified": stratify_column is not None,
                "total_samples": len(df)
            }
        )

    def time_series_split(
        self,
        df: pd.DataFrame,
        date_column: str,
        n_splits: int = 5,
        test_size: Optional[int] = None,
        gap: int = 0
    ) -> SkillResult:
        """
        Time series cross-validation split.

        Args:
            df: DataFrame with datetime column
            date_column: Name of datetime column
            n_splits: Number of splits
            test_size: Fixed test size (None for expanding)
            gap: Gap between train and test

        Returns:
            SkillResult with time series splits
        """
        from sklearn.model_selection import TimeSeriesSplit

        # Sort by date
        df_sorted = df.sort_values(date_column).reset_index(drop=True)

        tscv = TimeSeriesSplit(
            n_splits=n_splits,
            test_size=test_size,
            gap=gap
        )

        splits = []
        for i, (train_idx, test_idx) in enumerate(tscv.split(df_sorted)):
            train_dates = df_sorted.iloc[train_idx][date_column]
            test_dates = df_sorted.iloc[test_idx][date_column]

            splits.append({
                "split": i + 1,
                "train_indices": train_idx.tolist(),
                "test_indices": test_idx.tolist(),
                "train_size": len(train_idx),
                "test_size": len(test_idx),
                "train_date_range": (str(train_dates.min()), str(train_dates.max())),
                "test_date_range": (str(test_dates.min()), str(test_dates.max()))
            })

        return SkillResult(
            success=True,
            message=f"Created {n_splits} time series splits",
            data=splits,
            metadata={
                "n_splits": n_splits,
                "gap": gap,
                "date_column": date_column
            }
        )

    def imbalanced_sample(
        self,
        df: pd.DataFrame,
        target_column: str,
        strategy: str = "oversample",
        target_ratio: Optional[float] = None,
        random_state: Optional[int] = None
    ) -> SkillResult:
        """
        Handle imbalanced data through sampling.

        Args:
            df: DataFrame with imbalanced classes
            target_column: Target column
            strategy: 'oversample', 'undersample', or 'balanced'
            target_ratio: Target ratio of minority to majority
            random_state: Random seed

        Returns:
            SkillResult with balanced sample
        """
        np.random.seed(random_state)

        class_counts = df[target_column].value_counts()
        majority_class = class_counts.index[0]
        minority_class = class_counts.index[-1]
        majority_count = class_counts.iloc[0]
        minority_count = class_counts.iloc[-1]

        majority_df = df[df[target_column] == majority_class]
        minority_df = df[df[target_column] == minority_class]

        if strategy == "oversample":
            # Oversample minority class
            target_count = majority_count if target_ratio is None else int(majority_count * target_ratio)
            minority_oversampled = minority_df.sample(
                n=target_count,
                replace=True,
                random_state=random_state
            )
            result = pd.concat([majority_df, minority_oversampled], ignore_index=True)

        elif strategy == "undersample":
            # Undersample majority class
            target_count = minority_count if target_ratio is None else int(minority_count / target_ratio)
            majority_undersampled = majority_df.sample(
                n=target_count,
                random_state=random_state
            )
            result = pd.concat([majority_undersampled, minority_df], ignore_index=True)

        elif strategy == "balanced":
            # Make classes equal
            target_count = (majority_count + minority_count) // 2
            majority_undersampled = majority_df.sample(
                n=min(target_count, len(majority_df)),
                random_state=random_state
            )
            minority_oversampled = minority_df.sample(
                n=target_count,
                replace=True,
                random_state=random_state
            )
            result = pd.concat([majority_undersampled, minority_oversampled], ignore_index=True)

        else:
            return SkillResult(
                success=False,
                message=f"Unknown strategy: {strategy}",
                error="Valid strategies: oversample, undersample, balanced"
            )

        # Shuffle result
        result = result.sample(frac=1, random_state=random_state).reset_index(drop=True)

        new_counts = result[target_column].value_counts()

        return SkillResult(
            success=True,
            message=f"Balanced sample: {len(result)} rows",
            data=result,
            metadata={
                "strategy": strategy,
                "original_counts": class_counts.to_dict(),
                "new_counts": new_counts.to_dict(),
                "original_ratio": minority_count / majority_count,
                "new_ratio": new_counts.min() / new_counts.max()
            }
        )
