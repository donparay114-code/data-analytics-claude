"""
Data Visualization Sub-Agent

Specialized agent for creating data visualizations, including:
- Statistical plots (histograms, box plots, scatter plots)
- Trend analysis charts
- Correlation heatmaps
- Distribution plots
- Interactive visualizations with Plotly
"""

import io
import base64
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend
import matplotlib.pyplot as plt
import seaborn as sns

from .base import AnalysisResult, AnalysisStatus, BaseAnalyticsAgent


class DataVisualizationAgent(BaseAnalyticsAgent):
    """
    Agent specialized in data visualization.

    Capabilities:
    - Create statistical plots and charts
    - Generate correlation heatmaps
    - Build distribution visualizations
    - Create time series plots
    - Export visualizations in various formats
    """

    def __init__(self):
        super().__init__(
            name="Data Visualization Agent",
            description="Creates data visualizations and charts"
        )
        self._style = "seaborn-v0_8-whitegrid"
        self._figsize = (10, 6)
        self._dpi = 100

    def set_style(
        self,
        style: str = "seaborn-v0_8-whitegrid",
        figsize: Tuple[int, int] = (10, 6),
        dpi: int = 100
    ):
        """Configure visualization style settings."""
        self._style = style
        self._figsize = figsize
        self._dpi = dpi

    def analyze(self, **kwargs) -> AnalysisResult:
        """Generate a comprehensive visualization report."""
        validation = self.validate_data()
        if validation.status == AnalysisStatus.ERROR:
            return validation

        try:
            plots = []
            col_types = self.get_column_types()

            # Generate distribution plots for numeric columns
            for col in col_types["numeric"][:5]:  # Limit to first 5
                plot = self.histogram(col, save_path=None)
                if plot:
                    plots.append({"type": "histogram", "column": col})

            # Generate correlation heatmap if multiple numeric columns
            if len(col_types["numeric"]) > 1:
                self.correlation_heatmap()
                plots.append({"type": "heatmap", "description": "correlation_matrix"})

            return AnalysisResult(
                status=AnalysisStatus.SUCCESS,
                message=f"Generated {len(plots)} visualizations",
                data={"plots": plots},
                metadata=self._metadata,
                warnings=validation.warnings
            )
        except Exception as e:
            return AnalysisResult(
                status=AnalysisStatus.ERROR,
                message=f"Visualization failed: {str(e)}",
                errors=[str(e)]
            )

    def _setup_plot(self) -> Tuple[plt.Figure, plt.Axes]:
        """Set up a new plot with configured style."""
        try:
            plt.style.use(self._style)
        except OSError:
            plt.style.use("seaborn-v0_8-whitegrid")
        fig, ax = plt.subplots(figsize=self._figsize, dpi=self._dpi)
        return fig, ax

    def _save_or_show(
        self,
        fig: plt.Figure,
        save_path: Optional[Union[str, Path]] = None,
        format: str = "png"
    ) -> Optional[str]:
        """Save plot to file or return base64 encoded string."""
        if save_path:
            fig.savefig(save_path, format=format, bbox_inches="tight", dpi=self._dpi)
            plt.close(fig)
            return str(save_path)
        else:
            buffer = io.BytesIO()
            fig.savefig(buffer, format=format, bbox_inches="tight", dpi=self._dpi)
            buffer.seek(0)
            plt.close(fig)
            return base64.b64encode(buffer.getvalue()).decode("utf-8")

    def histogram(
        self,
        column: str,
        bins: Union[int, str] = "auto",
        kde: bool = True,
        save_path: Optional[str] = None
    ) -> Optional[str]:
        """
        Create a histogram for a numeric column.

        Args:
            column: Column name
            bins: Number of bins or 'auto'
            kde: Whether to overlay a KDE plot
            save_path: Optional path to save the plot

        Returns:
            Path to saved file or base64 encoded image
        """
        if column not in self._data.columns:
            raise ValueError(f"Column '{column}' not found")

        fig, ax = self._setup_plot()

        data = self._data[column].dropna()
        sns.histplot(data=data, bins=bins, kde=kde, ax=ax)

        ax.set_xlabel(column)
        ax.set_ylabel("Frequency")
        ax.set_title(f"Distribution of {column}")

        return self._save_or_show(fig, save_path)

    def box_plot(
        self,
        column: str,
        by: Optional[str] = None,
        save_path: Optional[str] = None
    ) -> Optional[str]:
        """
        Create a box plot for a numeric column.

        Args:
            column: Numeric column name
            by: Optional grouping column
            save_path: Optional path to save the plot

        Returns:
            Path to saved file or base64 encoded image
        """
        if column not in self._data.columns:
            raise ValueError(f"Column '{column}' not found")

        fig, ax = self._setup_plot()

        if by:
            sns.boxplot(data=self._data, x=by, y=column, ax=ax)
            ax.set_xlabel(by)
        else:
            sns.boxplot(data=self._data, y=column, ax=ax)

        ax.set_ylabel(column)
        title = f"Box Plot of {column}" + (f" by {by}" if by else "")
        ax.set_title(title)

        if by and self._data[by].nunique() > 5:
            plt.xticks(rotation=45, ha="right")

        return self._save_or_show(fig, save_path)

    def scatter_plot(
        self,
        x: str,
        y: str,
        hue: Optional[str] = None,
        size: Optional[str] = None,
        save_path: Optional[str] = None
    ) -> Optional[str]:
        """
        Create a scatter plot between two numeric columns.

        Args:
            x: X-axis column name
            y: Y-axis column name
            hue: Optional column for color coding
            size: Optional column for point sizing
            save_path: Optional path to save the plot

        Returns:
            Path to saved file or base64 encoded image
        """
        for col in [x, y]:
            if col not in self._data.columns:
                raise ValueError(f"Column '{col}' not found")

        fig, ax = self._setup_plot()

        sns.scatterplot(
            data=self._data,
            x=x,
            y=y,
            hue=hue,
            size=size,
            alpha=0.6,
            ax=ax
        )

        ax.set_xlabel(x)
        ax.set_ylabel(y)
        ax.set_title(f"{y} vs {x}")

        if hue:
            ax.legend(bbox_to_anchor=(1.05, 1), loc="upper left")

        return self._save_or_show(fig, save_path)

    def correlation_heatmap(
        self,
        columns: Optional[List[str]] = None,
        method: str = "pearson",
        annot: bool = True,
        save_path: Optional[str] = None
    ) -> Optional[str]:
        """
        Create a correlation heatmap.

        Args:
            columns: Optional list of columns (defaults to all numeric)
            method: Correlation method ('pearson', 'spearman', 'kendall')
            annot: Whether to annotate cells with values
            save_path: Optional path to save the plot

        Returns:
            Path to saved file or base64 encoded image
        """
        col_types = self.get_column_types()
        cols = columns or col_types["numeric"]

        if len(cols) < 2:
            raise ValueError("Need at least 2 numeric columns for correlation")

        corr_matrix = self._data[cols].corr(method=method)

        # Adjust figure size based on number of columns
        size = max(8, len(cols) * 0.8)
        fig, ax = plt.subplots(figsize=(size, size), dpi=self._dpi)

        # Create heatmap
        mask = np.triu(np.ones_like(corr_matrix, dtype=bool), k=1)
        cmap = sns.diverging_palette(250, 10, as_cmap=True)

        sns.heatmap(
            corr_matrix,
            mask=mask,
            cmap=cmap,
            center=0,
            annot=annot,
            fmt=".2f",
            square=True,
            linewidths=0.5,
            cbar_kws={"shrink": 0.8},
            ax=ax
        )

        ax.set_title(f"Correlation Matrix ({method.title()})")
        plt.tight_layout()

        return self._save_or_show(fig, save_path)

    def line_plot(
        self,
        x: str,
        y: Union[str, List[str]],
        hue: Optional[str] = None,
        save_path: Optional[str] = None
    ) -> Optional[str]:
        """
        Create a line plot for time series or sequential data.

        Args:
            x: X-axis column name
            y: Y-axis column name(s)
            hue: Optional column for color coding
            save_path: Optional path to save the plot

        Returns:
            Path to saved file or base64 encoded image
        """
        fig, ax = self._setup_plot()

        y_cols = [y] if isinstance(y, str) else y

        for col in y_cols:
            if col not in self._data.columns:
                raise ValueError(f"Column '{col}' not found")
            ax.plot(self._data[x], self._data[col], label=col, marker="o", markersize=3)

        ax.set_xlabel(x)
        ax.set_ylabel("Value" if len(y_cols) > 1 else y_cols[0])
        ax.set_title(f"Line Plot: {', '.join(y_cols)} over {x}")

        if len(y_cols) > 1:
            ax.legend()

        plt.xticks(rotation=45, ha="right")

        return self._save_or_show(fig, save_path)

    def bar_chart(
        self,
        x: str,
        y: Optional[str] = None,
        hue: Optional[str] = None,
        horizontal: bool = False,
        save_path: Optional[str] = None
    ) -> Optional[str]:
        """
        Create a bar chart.

        Args:
            x: Categorical column for bars
            y: Optional numeric column for bar heights (defaults to count)
            hue: Optional column for grouping
            horizontal: Whether to create horizontal bars
            save_path: Optional path to save the plot

        Returns:
            Path to saved file or base64 encoded image
        """
        fig, ax = self._setup_plot()

        if horizontal:
            sns.barplot(data=self._data, y=x, x=y, hue=hue, ax=ax)
        else:
            sns.barplot(data=self._data, x=x, y=y, hue=hue, ax=ax)

        title = f"Bar Chart of {y or 'count'} by {x}"
        ax.set_title(title)

        if not horizontal and self._data[x].nunique() > 5:
            plt.xticks(rotation=45, ha="right")

        return self._save_or_show(fig, save_path)

    def pair_plot(
        self,
        columns: Optional[List[str]] = None,
        hue: Optional[str] = None,
        save_path: Optional[str] = None
    ) -> Optional[str]:
        """
        Create a pair plot (scatter matrix) for multiple columns.

        Args:
            columns: Columns to include (defaults to all numeric)
            hue: Optional column for color coding
            save_path: Optional path to save the plot

        Returns:
            Path to saved file or base64 encoded image
        """
        col_types = self.get_column_types()
        cols = columns or col_types["numeric"][:5]  # Limit for performance

        plot_data = self._data[cols + ([hue] if hue else [])]

        g = sns.pairplot(plot_data, hue=hue, diag_kind="kde", corner=True)
        g.fig.suptitle("Pair Plot", y=1.02)

        return self._save_or_show(g.fig, save_path)

    def distribution_grid(
        self,
        columns: Optional[List[str]] = None,
        cols_per_row: int = 3,
        save_path: Optional[str] = None
    ) -> Optional[str]:
        """
        Create a grid of distribution plots for multiple columns.

        Args:
            columns: Columns to plot (defaults to all numeric)
            cols_per_row: Number of columns per row in the grid
            save_path: Optional path to save the plot

        Returns:
            Path to saved file or base64 encoded image
        """
        col_types = self.get_column_types()
        cols = columns or col_types["numeric"]

        n_cols = min(cols_per_row, len(cols))
        n_rows = (len(cols) + n_cols - 1) // n_cols

        fig, axes = plt.subplots(n_rows, n_cols, figsize=(5 * n_cols, 4 * n_rows))
        axes = np.array(axes).flatten() if n_rows * n_cols > 1 else [axes]

        for idx, col in enumerate(cols):
            ax = axes[idx]
            sns.histplot(self._data[col].dropna(), kde=True, ax=ax)
            ax.set_title(f"Distribution of {col}")
            ax.set_xlabel(col)

        # Hide unused subplots
        for idx in range(len(cols), len(axes)):
            axes[idx].set_visible(False)

        plt.tight_layout()

        return self._save_or_show(fig, save_path)

    def missing_values_plot(
        self,
        save_path: Optional[str] = None
    ) -> Optional[str]:
        """
        Create a visualization of missing values.

        Args:
            save_path: Optional path to save the plot

        Returns:
            Path to saved file or base64 encoded image
        """
        fig, ax = self._setup_plot()

        missing = self._data.isnull().sum()
        missing = missing[missing > 0].sort_values(ascending=True)

        if len(missing) == 0:
            ax.text(0.5, 0.5, "No missing values", ha="center", va="center", fontsize=14)
        else:
            colors = plt.cm.Reds(missing / missing.max())
            missing.plot(kind="barh", ax=ax, color=colors)
            ax.set_xlabel("Count of Missing Values")
            ax.set_ylabel("Column")

            # Add percentage labels
            for i, (col, val) in enumerate(missing.items()):
                pct = val / len(self._data) * 100
                ax.text(val, i, f" {pct:.1f}%", va="center")

        ax.set_title("Missing Values by Column")

        return self._save_or_show(fig, save_path)

    def categorical_summary(
        self,
        column: str,
        top_n: int = 10,
        save_path: Optional[str] = None
    ) -> Optional[str]:
        """
        Create a bar chart of value counts for a categorical column.

        Args:
            column: Categorical column name
            top_n: Number of top categories to show
            save_path: Optional path to save the plot

        Returns:
            Path to saved file or base64 encoded image
        """
        if column not in self._data.columns:
            raise ValueError(f"Column '{column}' not found")

        fig, ax = self._setup_plot()

        value_counts = self._data[column].value_counts().head(top_n)
        colors = plt.cm.viridis(np.linspace(0, 0.8, len(value_counts)))

        value_counts.plot(kind="bar", ax=ax, color=colors)
        ax.set_xlabel(column)
        ax.set_ylabel("Count")
        ax.set_title(f"Top {top_n} Values in {column}")
        plt.xticks(rotation=45, ha="right")

        return self._save_or_show(fig, save_path)
