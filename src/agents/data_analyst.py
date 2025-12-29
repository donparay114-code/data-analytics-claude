"""
Data Analyst Agent

Specialized agent for creating KPI dashboards, performance metrics,
and executive reporting for entertainment streaming platforms.
"""

from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd

from .base import AnalysisResult, AnalysisStatus, BaseAnalyticsAgent


@dataclass
class KPIMetric:
    """Container for a KPI metric."""
    name: str
    value: float
    previous_value: Optional[float] = None
    target: Optional[float] = None
    unit: str = ""
    trend: str = "stable"
    change_pct: float = 0.0

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "value": round(self.value, 2),
            "previous_value": round(self.previous_value, 2) if self.previous_value else None,
            "target": self.target,
            "unit": self.unit,
            "trend": self.trend,
            "change_pct": round(self.change_pct, 2),
            "on_target": self.value >= self.target if self.target else None,
        }


@dataclass
class Dashboard:
    """Container for dashboard configuration."""
    name: str
    kpis: List[KPIMetric]
    charts: List[Dict[str, Any]]
    filters: List[str]
    refresh_rate: str = "daily"
    created_at: str = field(default_factory=lambda: datetime.now().isoformat())

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "kpis": [k.to_dict() for k in self.kpis],
            "charts": self.charts,
            "filters": self.filters,
            "refresh_rate": self.refresh_rate,
            "created_at": self.created_at,
        }


class DataAnalystAgent(BaseAnalyticsAgent):
    """
    Data Analyst agent specialized for entertainment industry dashboards and KPIs.

    Music Streaming Capabilities:
    - Streaming KPI dashboards
    - Playlist performance metrics
    - Artist and track analytics
    - Revenue and subscription metrics

    Film/TV Streaming Capabilities:
    - Executive dashboards for streaming metrics
    - Content performance scorecards
    - Subscriber analytics
    - Engagement metrics
    """

    def __init__(self):
        super().__init__(
            name="Data Analyst Agent",
            description="Creates KPI dashboards and performance analytics"
        )
        self._dashboards: List[Dashboard] = []
        self._kpis: Dict[str, KPIMetric] = {}

    def analyze(self, **kwargs) -> AnalysisResult:
        """Perform data analysis and generate insights."""
        validation = self.validate_data()
        if validation.status == AnalysisStatus.ERROR:
            return validation

        try:
            analysis_type = kwargs.get("analysis_type", "general")

            if analysis_type == "music":
                return self._create_music_dashboard(**kwargs)
            elif analysis_type == "video":
                return self._create_video_dashboard(**kwargs)
            else:
                return self._general_analysis(**kwargs)

        except Exception as e:
            return AnalysisResult(
                status=AnalysisStatus.ERROR,
                message=f"Analysis failed: {str(e)}",
                errors=[str(e)]
            )

    def _general_analysis(self, **kwargs) -> AnalysisResult:
        """General data analysis."""
        kpis = self.calculate_basic_kpis()

        return AnalysisResult(
            status=AnalysisStatus.SUCCESS,
            message="Analysis complete",
            data={"kpis": {name: kpi.to_dict() for name, kpi in kpis.items()}},
            metadata=self._metadata
        )

    # ==================== MUSIC STREAMING DASHBOARDS ====================

    def _create_music_dashboard(self, **kwargs) -> AnalysisResult:
        """Create music streaming dashboard."""
        dashboard = self.create_streaming_kpi_dashboard()
        playlist_metrics = self.analyze_playlist_performance()

        return AnalysisResult(
            status=AnalysisStatus.SUCCESS,
            message="Music streaming dashboard created",
            data={
                "dashboard": dashboard.to_dict(),
                "playlist_metrics": playlist_metrics,
            },
            metadata=self._metadata
        )

    def create_streaming_kpi_dashboard(
        self,
        date_col: str = "date",
        streams_col: str = "streams",
        users_col: str = "user_id",
        revenue_col: str = "revenue"
    ) -> Dashboard:
        """
        Create a comprehensive streaming KPI dashboard.

        Args:
            date_col: Date column
            streams_col: Streams/plays column
            users_col: User identifier column
            revenue_col: Revenue column

        Returns:
            Dashboard object with KPIs and charts
        """
        kpis = []

        # Total Streams KPI
        if streams_col in self._data.columns:
            total_streams = self._data[streams_col].sum()
            kpis.append(KPIMetric(
                name="Total Streams",
                value=total_streams,
                unit="plays",
                trend="increasing" if total_streams > 0 else "stable"
            ))

        # Daily Active Users (DAU)
        if users_col in self._data.columns and date_col in self._data.columns:
            df = self._data.copy()
            df[date_col] = pd.to_datetime(df[date_col])
            dau = df.groupby(date_col)[users_col].nunique().mean()
            kpis.append(KPIMetric(
                name="Average DAU",
                value=dau,
                unit="users"
            ))

            # Monthly Active Users (MAU) estimate
            mau = df[users_col].nunique()
            kpis.append(KPIMetric(
                name="MAU",
                value=mau,
                unit="users"
            ))

            # DAU/MAU Ratio (stickiness)
            stickiness = dau / mau if mau > 0 else 0
            kpis.append(KPIMetric(
                name="Stickiness (DAU/MAU)",
                value=stickiness * 100,
                unit="%"
            ))

        # Revenue KPIs
        if revenue_col in self._data.columns:
            total_revenue = self._data[revenue_col].sum()
            kpis.append(KPIMetric(
                name="Total Revenue",
                value=total_revenue,
                unit="$"
            ))

            # ARPU
            if users_col in self._data.columns:
                unique_users = self._data[users_col].nunique()
                arpu = total_revenue / unique_users if unique_users > 0 else 0
                kpis.append(KPIMetric(
                    name="ARPU",
                    value=arpu,
                    unit="$/user"
                ))

        # Streams per user
        if streams_col in self._data.columns and users_col in self._data.columns:
            streams_per_user = self._data.groupby(users_col)[streams_col].sum().mean()
            kpis.append(KPIMetric(
                name="Avg Streams/User",
                value=streams_per_user,
                unit="plays"
            ))

        # Create charts configuration
        charts = [
            {"type": "line", "title": "Daily Streams Trend", "x": date_col, "y": streams_col},
            {"type": "bar", "title": "Top Tracks", "metric": streams_col},
            {"type": "pie", "title": "Genre Distribution"},
            {"type": "heatmap", "title": "Listening by Hour/Day"},
        ]

        dashboard = Dashboard(
            name="Music Streaming KPI Dashboard",
            kpis=kpis,
            charts=charts,
            filters=["date_range", "genre", "region", "subscription_type"]
        )

        self._dashboards.append(dashboard)
        return dashboard

    def analyze_playlist_performance(
        self,
        playlist_col: str = "playlist_id",
        playlist_name_col: str = "playlist_name",
        streams_col: str = "streams",
        followers_col: str = "followers",
        tracks_col: str = "track_count"
    ) -> Dict[str, Any]:
        """
        Analyze playlist performance metrics.

        Args:
            playlist_col: Playlist identifier
            playlist_name_col: Playlist name column
            streams_col: Streams column
            followers_col: Followers column
            tracks_col: Track count column

        Returns:
            Dictionary with playlist performance metrics
        """
        if playlist_col not in self._data.columns:
            return {"message": "Playlist column not found"}

        metrics = {"playlists": []}
        grouped = self._data.groupby(playlist_col)

        for playlist_id, group in grouped:
            playlist_metrics = {"playlist_id": playlist_id}

            if playlist_name_col in group.columns:
                playlist_metrics["name"] = group[playlist_name_col].iloc[0]

            if streams_col in group.columns:
                playlist_metrics["total_streams"] = int(group[streams_col].sum())
                playlist_metrics["avg_streams_per_track"] = round(float(group[streams_col].mean()), 2)

            if followers_col in group.columns:
                playlist_metrics["followers"] = int(group[followers_col].iloc[0])

            if tracks_col in group.columns:
                playlist_metrics["track_count"] = int(group[tracks_col].iloc[0])

            # Calculate efficiency score
            if "followers" in playlist_metrics and "total_streams" in playlist_metrics:
                followers = playlist_metrics["followers"]
                streams = playlist_metrics["total_streams"]
                playlist_metrics["efficiency_score"] = round(streams / followers if followers > 0 else 0, 4)

            metrics["playlists"].append(playlist_metrics)

        # Sort by total streams
        metrics["playlists"].sort(key=lambda x: x.get("total_streams", 0), reverse=True)

        # Summary metrics
        all_streams = [p.get("total_streams", 0) for p in metrics["playlists"]]
        metrics["summary"] = {
            "total_playlists": len(metrics["playlists"]),
            "total_streams": sum(all_streams),
            "avg_streams_per_playlist": round(np.mean(all_streams), 2) if all_streams else 0,
            "top_playlist": metrics["playlists"][0] if metrics["playlists"] else None,
        }

        return metrics

    def create_artist_scorecard(
        self,
        artist_col: str = "artist_id",
        artist_name_col: str = "artist_name",
        streams_col: str = "streams",
        monthly_listeners_col: str = "monthly_listeners"
    ) -> Dict[str, Any]:
        """
        Create artist performance scorecards.

        Args:
            artist_col: Artist identifier
            artist_name_col: Artist name column
            streams_col: Streams column
            monthly_listeners_col: Monthly listeners column

        Returns:
            Dictionary with artist scorecards
        """
        if artist_col not in self._data.columns:
            return {"message": "Artist column not found"}

        scorecards = []
        grouped = self._data.groupby(artist_col)

        for artist_id, group in grouped:
            scorecard = {"artist_id": artist_id}

            if artist_name_col in group.columns:
                scorecard["name"] = group[artist_name_col].iloc[0]

            if streams_col in group.columns:
                scorecard["total_streams"] = int(group[streams_col].sum())
                scorecard["track_count"] = len(group)
                scorecard["avg_streams_per_track"] = round(float(group[streams_col].mean()), 2)

            if monthly_listeners_col in group.columns:
                scorecard["monthly_listeners"] = int(group[monthly_listeners_col].max())

            scorecards.append(scorecard)

        # Sort by total streams
        scorecards.sort(key=lambda x: x.get("total_streams", 0), reverse=True)

        return {
            "artists": scorecards[:100],  # Top 100
            "total_artists": len(scorecards),
        }

    # ==================== VIDEO/TV STREAMING DASHBOARDS ====================

    def _create_video_dashboard(self, **kwargs) -> AnalysisResult:
        """Create video streaming dashboard."""
        dashboard = self.create_executive_dashboard()

        return AnalysisResult(
            status=AnalysisStatus.SUCCESS,
            message="Video streaming dashboard created",
            data={"dashboard": dashboard.to_dict()},
            metadata=self._metadata
        )

    def create_executive_dashboard(
        self,
        date_col: str = "date",
        views_col: str = "views",
        watch_time_col: str = "watch_time_minutes",
        users_col: str = "user_id",
        revenue_col: str = "revenue",
        subscribers_col: str = "subscriber_count"
    ) -> Dashboard:
        """
        Create executive dashboard for streaming metrics.

        Args:
            date_col: Date column
            views_col: Views column
            watch_time_col: Watch time column
            users_col: User identifier column
            revenue_col: Revenue column
            subscribers_col: Subscriber count column

        Returns:
            Executive Dashboard object
        """
        kpis = []

        # Subscriber metrics
        if subscribers_col in self._data.columns:
            total_subs = self._data[subscribers_col].max()
            kpis.append(KPIMetric(
                name="Total Subscribers",
                value=total_subs,
                unit="subscribers"
            ))

        # View metrics
        if views_col in self._data.columns:
            total_views = self._data[views_col].sum()
            kpis.append(KPIMetric(
                name="Total Views",
                value=total_views,
                unit="views"
            ))

        # Watch time metrics
        if watch_time_col in self._data.columns:
            total_watch_time = self._data[watch_time_col].sum()
            kpis.append(KPIMetric(
                name="Total Watch Time",
                value=total_watch_time / 60,  # Convert to hours
                unit="hours"
            ))

            # Average watch time per view
            if views_col in self._data.columns:
                avg_watch_time = total_watch_time / self._data[views_col].sum()
                kpis.append(KPIMetric(
                    name="Avg Watch Time/View",
                    value=avg_watch_time,
                    unit="minutes"
                ))

        # User engagement
        if users_col in self._data.columns:
            unique_users = self._data[users_col].nunique()
            kpis.append(KPIMetric(
                name="Active Users",
                value=unique_users,
                unit="users"
            ))

            if views_col in self._data.columns:
                views_per_user = self._data[views_col].sum() / unique_users
                kpis.append(KPIMetric(
                    name="Views per User",
                    value=views_per_user,
                    unit="views"
                ))

        # Revenue metrics
        if revenue_col in self._data.columns:
            total_revenue = self._data[revenue_col].sum()
            kpis.append(KPIMetric(
                name="Total Revenue",
                value=total_revenue,
                unit="$"
            ))

            if users_col in self._data.columns:
                arpu = total_revenue / self._data[users_col].nunique()
                kpis.append(KPIMetric(
                    name="ARPU",
                    value=arpu,
                    unit="$/user"
                ))

        # Charts for executive dashboard
        charts = [
            {"type": "line", "title": "Daily Active Users Trend", "metric": "dau"},
            {"type": "line", "title": "Revenue Trend", "metric": revenue_col},
            {"type": "bar", "title": "Top Content by Views", "metric": views_col},
            {"type": "funnel", "title": "User Retention Funnel"},
            {"type": "geo", "title": "Geographic Distribution"},
            {"type": "bar", "title": "Content Category Performance"},
        ]

        dashboard = Dashboard(
            name="Executive Streaming Dashboard",
            kpis=kpis,
            charts=charts,
            filters=["date_range", "region", "subscription_tier", "content_type"]
        )

        self._dashboards.append(dashboard)
        return dashboard

    def create_content_performance_dashboard(
        self,
        content_col: str = "content_id",
        title_col: str = "title",
        views_col: str = "views",
        completion_col: str = "completion_rate",
        rating_col: str = "rating"
    ) -> Dict[str, Any]:
        """
        Create content performance dashboard.

        Args:
            content_col: Content identifier
            title_col: Content title column
            views_col: Views column
            completion_col: Completion rate column
            rating_col: Rating column

        Returns:
            Dictionary with content performance metrics
        """
        if content_col not in self._data.columns:
            return {"message": "Content column not found"}

        content_metrics = []
        grouped = self._data.groupby(content_col)

        for content_id, group in grouped:
            metrics = {"content_id": content_id}

            if title_col in group.columns:
                metrics["title"] = group[title_col].iloc[0]

            if views_col in group.columns:
                metrics["total_views"] = int(group[views_col].sum())

            if completion_col in group.columns:
                metrics["avg_completion_rate"] = round(float(group[completion_col].mean()), 4)

            if rating_col in group.columns:
                metrics["avg_rating"] = round(float(group[rating_col].mean()), 2)
                metrics["rating_count"] = int(group[rating_col].notna().sum())

            # Calculate performance score
            score = 0
            if "total_views" in metrics:
                score += metrics["total_views"] / self._data[views_col].sum() * 40
            if "avg_completion_rate" in metrics:
                score += metrics["avg_completion_rate"] * 30
            if "avg_rating" in metrics:
                score += (metrics["avg_rating"] / 5) * 30
            metrics["performance_score"] = round(score, 2)

            content_metrics.append(metrics)

        # Sort by performance score
        content_metrics.sort(key=lambda x: x.get("performance_score", 0), reverse=True)

        return {
            "content": content_metrics[:50],  # Top 50
            "total_content": len(content_metrics),
            "avg_completion_rate": round(float(self._data[completion_col].mean()), 4) if completion_col in self._data.columns else None,
            "avg_rating": round(float(self._data[rating_col].mean()), 2) if rating_col in self._data.columns else None,
        }

    def calculate_retention_metrics(
        self,
        user_col: str = "user_id",
        date_col: str = "date",
        cohort_period: str = "month"
    ) -> Dict[str, Any]:
        """
        Calculate user retention metrics and cohort analysis.

        Args:
            user_col: User identifier column
            date_col: Date column
            cohort_period: Period for cohort grouping ('day', 'week', 'month')

        Returns:
            Dictionary with retention metrics
        """
        if user_col not in self._data.columns or date_col not in self._data.columns:
            return {"message": "Required columns not found"}

        df = self._data.copy()
        df[date_col] = pd.to_datetime(df[date_col])

        # Determine first activity date for each user
        user_first_date = df.groupby(user_col)[date_col].min().reset_index()
        user_first_date.columns = [user_col, "cohort_date"]

        # Create cohort period
        if cohort_period == "month":
            user_first_date["cohort"] = user_first_date["cohort_date"].dt.to_period("M")
        elif cohort_period == "week":
            user_first_date["cohort"] = user_first_date["cohort_date"].dt.to_period("W")
        else:
            user_first_date["cohort"] = user_first_date["cohort_date"].dt.to_period("D")

        df = df.merge(user_first_date, on=user_col)

        # Calculate periods since cohort
        if cohort_period == "month":
            df["period_number"] = (
                df[date_col].dt.to_period("M").astype(str).apply(lambda x: pd.Period(x, freq="M")) -
                df["cohort"]
            ).apply(lambda x: x.n if hasattr(x, 'n') else 0)
        else:
            df["period_number"] = (df[date_col] - df["cohort_date"]).dt.days // (7 if cohort_period == "week" else 1)

        # Build retention matrix
        cohort_data = df.groupby(["cohort", "period_number"])[user_col].nunique().reset_index()
        cohort_data.columns = ["cohort", "period", "users"]

        cohort_sizes = df.groupby("cohort")[user_col].nunique().to_dict()

        retention_matrix = {}
        for cohort in cohort_data["cohort"].unique():
            cohort_str = str(cohort)
            cohort_df = cohort_data[cohort_data["cohort"] == cohort]
            cohort_size = cohort_sizes.get(cohort, 1)

            retention_matrix[cohort_str] = {
                "cohort_size": int(cohort_size),
                "retention": {
                    int(row["period"]): round(row["users"] / cohort_size * 100, 2)
                    for _, row in cohort_df.iterrows()
                }
            }

        return {
            "cohort_period": cohort_period,
            "retention_matrix": retention_matrix,
            "total_cohorts": len(retention_matrix),
        }

    # ==================== UTILITY METHODS ====================

    def calculate_basic_kpis(self) -> Dict[str, KPIMetric]:
        """Calculate basic KPIs from any dataset."""
        kpis = {}

        # Row count
        kpis["total_records"] = KPIMetric(
            name="Total Records",
            value=len(self._data),
            unit="records"
        )

        # Numeric column aggregations
        numeric_cols = self._data.select_dtypes(include=[np.number]).columns
        for col in numeric_cols[:5]:  # Limit to first 5
            kpis[f"{col}_total"] = KPIMetric(
                name=f"Total {col}",
                value=float(self._data[col].sum()),
                unit=""
            )
            kpis[f"{col}_avg"] = KPIMetric(
                name=f"Average {col}",
                value=float(self._data[col].mean()),
                unit=""
            )

        self._kpis = kpis
        return kpis

    def compare_periods(
        self,
        date_col: str,
        metric_col: str,
        current_start: str,
        current_end: str,
        previous_start: str,
        previous_end: str
    ) -> Dict[str, Any]:
        """
        Compare metrics between two time periods.

        Args:
            date_col: Date column
            metric_col: Metric to compare
            current_start: Start of current period
            current_end: End of current period
            previous_start: Start of previous period
            previous_end: End of previous period

        Returns:
            Dictionary with period comparison
        """
        df = self._data.copy()
        df[date_col] = pd.to_datetime(df[date_col])

        current = df[(df[date_col] >= current_start) & (df[date_col] <= current_end)]
        previous = df[(df[date_col] >= previous_start) & (df[date_col] <= previous_end)]

        current_value = current[metric_col].sum()
        previous_value = previous[metric_col].sum()

        change = current_value - previous_value
        change_pct = (change / previous_value * 100) if previous_value > 0 else 0

        return {
            "metric": metric_col,
            "current_period": {"start": current_start, "end": current_end, "value": round(float(current_value), 2)},
            "previous_period": {"start": previous_start, "end": previous_end, "value": round(float(previous_value), 2)},
            "change": round(float(change), 2),
            "change_pct": round(float(change_pct), 2),
            "trend": "up" if change > 0 else "down" if change < 0 else "flat",
        }

    def get_dashboards(self) -> List[Dict]:
        """Get all created dashboards."""
        return [d.to_dict() for d in self._dashboards]
