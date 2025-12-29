"""
Streaming Analytics Skill

Specialized skill for music and video streaming analytics.
"""

from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional, Union

import numpy as np
import pandas as pd

from .base_skill import BaseSkill, SkillResult


class StreamingSkill(BaseSkill):
    """
    Skill for streaming platform analytics.

    Music Streaming Operations:
    - Stream count analytics
    - Listener engagement metrics
    - Playlist analytics
    - Artist performance

    Video Streaming Operations:
    - View count analytics
    - Watch time metrics
    - Content performance
    - Engagement analysis
    """

    def __init__(self):
        super().__init__(
            name="Streaming Skill",
            description="Analytics for music and video streaming platforms"
        )

    def execute(
        self,
        operation: str,
        **kwargs
    ) -> SkillResult:
        """Execute a streaming analytics operation."""
        operations = {
            # Music operations
            "stream_metrics": self.calculate_stream_metrics,
            "listener_engagement": self.analyze_listener_engagement,
            "playlist_analytics": self.analyze_playlist_performance,
            "artist_metrics": self.calculate_artist_metrics,
            # Video operations
            "view_metrics": self.calculate_view_metrics,
            "watch_time_analysis": self.analyze_watch_time,
            "content_performance": self.analyze_content_performance,
            "retention_analysis": self.analyze_retention,
            # Common operations
            "peak_hours": self.find_peak_hours,
            "trend_analysis": self.analyze_trends,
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

    # ==================== MUSIC STREAMING ====================

    def calculate_stream_metrics(
        self,
        df: pd.DataFrame,
        streams_col: str = "streams",
        user_col: str = "user_id",
        track_col: str = "track_id",
        date_col: Optional[str] = None
    ) -> SkillResult:
        """
        Calculate comprehensive streaming metrics.

        Args:
            df: DataFrame with streaming data
            streams_col: Column with stream counts
            user_col: User identifier column
            track_col: Track identifier column
            date_col: Optional date column

        Returns:
            SkillResult with metrics
        """
        metrics = {
            "total_streams": int(df[streams_col].sum()) if streams_col in df.columns else len(df),
            "unique_listeners": int(df[user_col].nunique()) if user_col in df.columns else None,
            "unique_tracks": int(df[track_col].nunique()) if track_col in df.columns else None,
        }

        if user_col in df.columns and track_col in df.columns:
            # Streams per user
            user_streams = df.groupby(user_col).size()
            metrics["streams_per_user"] = {
                "mean": round(float(user_streams.mean()), 2),
                "median": round(float(user_streams.median()), 2),
                "max": int(user_streams.max())
            }

            # Streams per track
            track_streams = df.groupby(track_col).size()
            metrics["streams_per_track"] = {
                "mean": round(float(track_streams.mean()), 2),
                "median": round(float(track_streams.median()), 2),
                "max": int(track_streams.max())
            }

        if date_col and date_col in df.columns:
            df_copy = df.copy()
            df_copy[date_col] = pd.to_datetime(df_copy[date_col])
            daily = df_copy.groupby(df_copy[date_col].dt.date).size()
            metrics["daily_streams"] = {
                "mean": round(float(daily.mean()), 2),
                "max": int(daily.max()),
                "min": int(daily.min())
            }

        return SkillResult(
            success=True,
            message="Stream metrics calculated",
            data=metrics
        )

    def analyze_listener_engagement(
        self,
        df: pd.DataFrame,
        user_col: str = "user_id",
        timestamp_col: str = "played_at",
        duration_col: Optional[str] = None
    ) -> SkillResult:
        """
        Analyze listener engagement patterns.

        Args:
            df: DataFrame with listening data
            user_col: User identifier column
            timestamp_col: Timestamp column
            duration_col: Optional listen duration column

        Returns:
            SkillResult with engagement metrics
        """
        engagement = {}

        if user_col not in df.columns:
            return SkillResult(
                success=False,
                message="User column not found",
                error=f"Column '{user_col}' not in DataFrame"
            )

        # User activity levels
        user_activity = df.groupby(user_col).size()
        engagement["user_segments"] = {
            "power_users": int((user_activity > user_activity.quantile(0.9)).sum()),
            "active_users": int(((user_activity > user_activity.quantile(0.5)) &
                                (user_activity <= user_activity.quantile(0.9))).sum()),
            "casual_users": int((user_activity <= user_activity.quantile(0.5)).sum()),
        }

        # Session analysis
        if timestamp_col in df.columns:
            df_sorted = df.sort_values([user_col, timestamp_col])
            df_sorted[timestamp_col] = pd.to_datetime(df_sorted[timestamp_col])

            # Calculate session gaps
            df_sorted["time_diff"] = df_sorted.groupby(user_col)[timestamp_col].diff()
            session_threshold = timedelta(minutes=30)
            df_sorted["new_session"] = df_sorted["time_diff"] > session_threshold

            sessions_per_user = df_sorted.groupby(user_col)["new_session"].sum() + 1
            engagement["sessions"] = {
                "avg_per_user": round(float(sessions_per_user.mean()), 2),
                "total_estimated": int(sessions_per_user.sum())
            }

        # Listen duration analysis
        if duration_col and duration_col in df.columns:
            engagement["listen_duration"] = {
                "avg_seconds": round(float(df[duration_col].mean()), 2),
                "total_hours": round(float(df[duration_col].sum() / 3600), 2),
            }

        return SkillResult(
            success=True,
            message="Engagement analysis complete",
            data=engagement
        )

    def analyze_playlist_performance(
        self,
        df: pd.DataFrame,
        playlist_col: str = "playlist_id",
        streams_col: str = "streams",
        followers_col: Optional[str] = None
    ) -> SkillResult:
        """
        Analyze playlist performance metrics.

        Args:
            df: DataFrame with playlist data
            playlist_col: Playlist identifier column
            streams_col: Streams column
            followers_col: Optional followers column

        Returns:
            SkillResult with playlist analytics
        """
        if playlist_col not in df.columns:
            return SkillResult(
                success=False,
                message="Playlist column not found"
            )

        grouped = df.groupby(playlist_col)

        analytics = {
            "total_playlists": int(df[playlist_col].nunique()),
            "playlist_metrics": []
        }

        for playlist_id, group in grouped:
            metrics = {"playlist_id": playlist_id}

            if streams_col in group.columns:
                metrics["total_streams"] = int(group[streams_col].sum())
                metrics["avg_streams"] = round(float(group[streams_col].mean()), 2)

            if followers_col and followers_col in group.columns:
                metrics["followers"] = int(group[followers_col].iloc[0])
                if "total_streams" in metrics:
                    followers = metrics["followers"]
                    if followers > 0:
                        metrics["streams_per_follower"] = round(
                            metrics["total_streams"] / followers, 4
                        )

            analytics["playlist_metrics"].append(metrics)

        # Sort by total streams
        analytics["playlist_metrics"].sort(
            key=lambda x: x.get("total_streams", 0),
            reverse=True
        )

        # Summary stats
        all_streams = [p.get("total_streams", 0) for p in analytics["playlist_metrics"]]
        analytics["summary"] = {
            "total_streams": sum(all_streams),
            "avg_per_playlist": round(np.mean(all_streams), 2) if all_streams else 0,
            "top_playlist_streams": all_streams[0] if all_streams else 0
        }

        return SkillResult(
            success=True,
            message=f"Analyzed {analytics['total_playlists']} playlists",
            data=analytics
        )

    def calculate_artist_metrics(
        self,
        df: pd.DataFrame,
        artist_col: str = "artist_id",
        streams_col: str = "streams",
        listeners_col: Optional[str] = None
    ) -> SkillResult:
        """
        Calculate artist performance metrics.

        Args:
            df: DataFrame with artist streaming data
            artist_col: Artist identifier column
            streams_col: Streams column
            listeners_col: Optional monthly listeners column

        Returns:
            SkillResult with artist metrics
        """
        if artist_col not in df.columns:
            return SkillResult(
                success=False,
                message="Artist column not found"
            )

        grouped = df.groupby(artist_col)

        metrics = {
            "total_artists": int(df[artist_col].nunique()),
            "artist_metrics": []
        }

        for artist_id, group in grouped:
            artist_data = {"artist_id": artist_id}

            if streams_col in group.columns:
                artist_data["total_streams"] = int(group[streams_col].sum())
                artist_data["track_count"] = len(group)
                artist_data["avg_streams_per_track"] = round(
                    float(group[streams_col].mean()), 2
                )

            if listeners_col and listeners_col in group.columns:
                artist_data["monthly_listeners"] = int(group[listeners_col].max())

            metrics["artist_metrics"].append(artist_data)

        # Sort by total streams
        metrics["artist_metrics"].sort(
            key=lambda x: x.get("total_streams", 0),
            reverse=True
        )

        return SkillResult(
            success=True,
            message=f"Calculated metrics for {metrics['total_artists']} artists",
            data=metrics
        )

    # ==================== VIDEO STREAMING ====================

    def calculate_view_metrics(
        self,
        df: pd.DataFrame,
        views_col: str = "views",
        user_col: str = "user_id",
        content_col: str = "content_id"
    ) -> SkillResult:
        """
        Calculate view metrics for video streaming.

        Args:
            df: DataFrame with viewing data
            views_col: Views column
            user_col: User identifier column
            content_col: Content identifier column

        Returns:
            SkillResult with view metrics
        """
        metrics = {
            "total_views": int(df[views_col].sum()) if views_col in df.columns else len(df),
            "unique_viewers": int(df[user_col].nunique()) if user_col in df.columns else None,
            "unique_content": int(df[content_col].nunique()) if content_col in df.columns else None,
        }

        if user_col in df.columns:
            views_per_user = df.groupby(user_col).size()
            metrics["views_per_user"] = {
                "mean": round(float(views_per_user.mean()), 2),
                "median": round(float(views_per_user.median()), 2),
                "max": int(views_per_user.max())
            }

        if content_col in df.columns:
            views_per_content = df.groupby(content_col).size()
            metrics["views_per_content"] = {
                "mean": round(float(views_per_content.mean()), 2),
                "median": round(float(views_per_content.median()), 2),
                "max": int(views_per_content.max())
            }

        return SkillResult(
            success=True,
            message="View metrics calculated",
            data=metrics
        )

    def analyze_watch_time(
        self,
        df: pd.DataFrame,
        watch_time_col: str = "watch_time_minutes",
        content_duration_col: Optional[str] = None,
        user_col: str = "user_id"
    ) -> SkillResult:
        """
        Analyze watch time metrics.

        Args:
            df: DataFrame with watch time data
            watch_time_col: Watch time column (in minutes)
            content_duration_col: Optional total content duration
            user_col: User identifier column

        Returns:
            SkillResult with watch time analysis
        """
        if watch_time_col not in df.columns:
            return SkillResult(
                success=False,
                message=f"Watch time column '{watch_time_col}' not found"
            )

        analysis = {
            "total_watch_time_hours": round(float(df[watch_time_col].sum() / 60), 2),
            "avg_watch_time_minutes": round(float(df[watch_time_col].mean()), 2),
            "median_watch_time_minutes": round(float(df[watch_time_col].median()), 2),
        }

        # Completion rate
        if content_duration_col and content_duration_col in df.columns:
            completion_rate = df[watch_time_col] / df[content_duration_col]
            completion_rate = completion_rate.clip(0, 1)
            analysis["completion_rate"] = {
                "mean": round(float(completion_rate.mean()), 4),
                "median": round(float(completion_rate.median()), 4),
                "completed_fully": int((completion_rate >= 0.9).sum()),
                "abandoned_early": int((completion_rate < 0.25).sum()),
            }

        # Per user analysis
        if user_col in df.columns:
            user_watch_time = df.groupby(user_col)[watch_time_col].sum()
            analysis["per_user"] = {
                "avg_total_minutes": round(float(user_watch_time.mean()), 2),
                "max_total_minutes": round(float(user_watch_time.max()), 2),
            }

        return SkillResult(
            success=True,
            message="Watch time analysis complete",
            data=analysis
        )

    def analyze_content_performance(
        self,
        df: pd.DataFrame,
        content_col: str = "content_id",
        views_col: str = "views",
        rating_col: Optional[str] = None,
        completion_col: Optional[str] = None
    ) -> SkillResult:
        """
        Analyze content performance metrics.

        Args:
            df: DataFrame with content viewing data
            content_col: Content identifier column
            views_col: Views column
            rating_col: Optional rating column
            completion_col: Optional completion rate column

        Returns:
            SkillResult with content performance analysis
        """
        if content_col not in df.columns:
            return SkillResult(
                success=False,
                message="Content column not found"
            )

        grouped = df.groupby(content_col)
        content_metrics = []

        for content_id, group in grouped:
            metrics = {"content_id": content_id}

            if views_col in group.columns:
                metrics["total_views"] = int(group[views_col].sum())

            if rating_col and rating_col in group.columns:
                metrics["avg_rating"] = round(float(group[rating_col].mean()), 2)
                metrics["rating_count"] = int(group[rating_col].notna().sum())

            if completion_col and completion_col in group.columns:
                metrics["avg_completion"] = round(float(group[completion_col].mean()), 4)

            # Calculate performance score
            score = 0
            if "total_views" in metrics:
                score += min(metrics["total_views"] / df[views_col].sum() * 50, 25)
            if "avg_rating" in metrics:
                score += (metrics["avg_rating"] / 5) * 25
            if "avg_completion" in metrics:
                score += metrics["avg_completion"] * 25

            metrics["performance_score"] = round(score, 2)
            content_metrics.append(metrics)

        # Sort by performance score
        content_metrics.sort(key=lambda x: x.get("performance_score", 0), reverse=True)

        return SkillResult(
            success=True,
            message=f"Analyzed {len(content_metrics)} content items",
            data={
                "content_count": len(content_metrics),
                "top_performers": content_metrics[:20],
                "bottom_performers": content_metrics[-10:] if len(content_metrics) > 10 else []
            }
        )

    def analyze_retention(
        self,
        df: pd.DataFrame,
        user_col: str = "user_id",
        date_col: str = "view_date",
        cohort_period: str = "month"
    ) -> SkillResult:
        """
        Analyze user retention metrics.

        Args:
            df: DataFrame with user activity data
            user_col: User identifier column
            date_col: Date column
            cohort_period: Period for cohort analysis ('week', 'month')

        Returns:
            SkillResult with retention analysis
        """
        if user_col not in df.columns or date_col not in df.columns:
            return SkillResult(
                success=False,
                message="Required columns not found"
            )

        df_copy = df.copy()
        df_copy[date_col] = pd.to_datetime(df_copy[date_col])

        # First activity date for each user
        first_activity = df_copy.groupby(user_col)[date_col].min().reset_index()
        first_activity.columns = [user_col, "cohort_date"]

        if cohort_period == "month":
            first_activity["cohort"] = first_activity["cohort_date"].dt.to_period("M")
        else:
            first_activity["cohort"] = first_activity["cohort_date"].dt.to_period("W")

        df_copy = df_copy.merge(first_activity[[user_col, "cohort"]], on=user_col)

        # Calculate retention by cohort
        retention = {}
        for cohort in df_copy["cohort"].unique():
            cohort_users = df_copy[df_copy["cohort"] == cohort][user_col].unique()
            cohort_size = len(cohort_users)

            retention[str(cohort)] = {
                "cohort_size": cohort_size,
            }

        return SkillResult(
            success=True,
            message="Retention analysis complete",
            data={
                "cohort_period": cohort_period,
                "cohorts": retention,
                "total_users": int(df[user_col].nunique())
            }
        )

    # ==================== COMMON OPERATIONS ====================

    def find_peak_hours(
        self,
        df: pd.DataFrame,
        timestamp_col: str = "timestamp"
    ) -> SkillResult:
        """
        Find peak activity hours.

        Args:
            df: DataFrame with timestamp data
            timestamp_col: Timestamp column

        Returns:
            SkillResult with peak hours analysis
        """
        if timestamp_col not in df.columns:
            return SkillResult(
                success=False,
                message=f"Timestamp column '{timestamp_col}' not found"
            )

        df_copy = df.copy()
        df_copy[timestamp_col] = pd.to_datetime(df_copy[timestamp_col])

        hourly = df_copy.groupby(df_copy[timestamp_col].dt.hour).size()
        daily = df_copy.groupby(df_copy[timestamp_col].dt.dayofweek).size()

        day_names = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]

        return SkillResult(
            success=True,
            message="Peak hours analysis complete",
            data={
                "hourly_distribution": hourly.to_dict(),
                "daily_distribution": {day_names[k]: v for k, v in daily.to_dict().items()},
                "peak_hour": int(hourly.idxmax()),
                "peak_day": day_names[daily.idxmax()],
                "low_hour": int(hourly.idxmin()),
                "low_day": day_names[daily.idxmin()]
            }
        )

    def analyze_trends(
        self,
        df: pd.DataFrame,
        date_col: str = "date",
        metric_col: str = "value",
        window: int = 7
    ) -> SkillResult:
        """
        Analyze trends over time.

        Args:
            df: DataFrame with time series data
            date_col: Date column
            metric_col: Metric to analyze
            window: Rolling window for trend calculation

        Returns:
            SkillResult with trend analysis
        """
        if date_col not in df.columns or metric_col not in df.columns:
            return SkillResult(
                success=False,
                message="Required columns not found"
            )

        df_copy = df.copy()
        df_copy[date_col] = pd.to_datetime(df_copy[date_col])
        daily = df_copy.groupby(date_col)[metric_col].sum().sort_index()

        # Calculate trends
        rolling_mean = daily.rolling(window=window).mean()
        trend_direction = "increasing" if rolling_mean.iloc[-1] > rolling_mean.iloc[-window] else "decreasing"

        # Calculate growth rate
        recent = daily.tail(window).mean()
        previous = daily.tail(window * 2).head(window).mean()
        growth_rate = (recent - previous) / previous * 100 if previous > 0 else 0

        return SkillResult(
            success=True,
            message="Trend analysis complete",
            data={
                "trend_direction": trend_direction,
                "growth_rate_pct": round(float(growth_rate), 2),
                "recent_avg": round(float(recent), 2),
                "previous_avg": round(float(previous), 2),
                "rolling_mean": {str(k): round(v, 2) for k, v in rolling_mean.tail(30).to_dict().items()}
            }
        )
