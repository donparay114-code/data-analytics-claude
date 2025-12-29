"""
Data Scientist Agent

Specialized agent for data science tasks including:
- Audio feature analysis for music streaming
- Viewership trends and audience segmentation for video streaming
- Advanced statistical modeling
- Pattern recognition and trend analysis
"""

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
from scipy import stats, signal
from scipy.fft import fft, fftfreq

from .base import AnalysisResult, AnalysisStatus, BaseAnalyticsAgent


@dataclass
class AudioFeatures:
    """Container for audio feature analysis results."""
    tempo: Optional[float] = None
    energy: Optional[float] = None
    danceability: Optional[float] = None
    valence: Optional[float] = None
    acousticness: Optional[float] = None
    instrumentalness: Optional[float] = None
    speechiness: Optional[float] = None
    loudness: Optional[float] = None
    key: Optional[int] = None
    mode: Optional[int] = None
    time_signature: Optional[int] = None

    def to_dict(self) -> dict:
        return {k: v for k, v in self.__dict__.items() if v is not None}


@dataclass
class AudienceSegment:
    """Container for audience segment information."""
    segment_id: int
    name: str
    size: int
    percentage: float
    characteristics: Dict[str, Any]
    top_preferences: List[str]

    def to_dict(self) -> dict:
        return self.__dict__


class DataScientistAgent(BaseAnalyticsAgent):
    """
    Data Scientist agent specialized for entertainment industry analytics.

    Music Streaming Capabilities:
    - Audio feature extraction and analysis
    - Listening pattern analysis
    - Trend detection and forecasting
    - User behavior clustering

    Film/TV Streaming Capabilities:
    - Viewership trend analysis
    - Audience segmentation
    - Content performance prediction
    - Engagement pattern analysis
    """

    def __init__(self):
        super().__init__(
            name="Data Scientist Agent",
            description="Advanced analytics for entertainment data science"
        )
        self._segments: List[AudienceSegment] = []

    def analyze(self, **kwargs) -> AnalysisResult:
        """Perform comprehensive data science analysis."""
        validation = self.validate_data()
        if validation.status == AnalysisStatus.ERROR:
            return validation

        try:
            analysis_type = kwargs.get("analysis_type", "general")

            if analysis_type == "music":
                return self._analyze_music_data(**kwargs)
            elif analysis_type == "video":
                return self._analyze_video_data(**kwargs)
            else:
                return self._general_analysis(**kwargs)

        except Exception as e:
            return AnalysisResult(
                status=AnalysisStatus.ERROR,
                message=f"Analysis failed: {str(e)}",
                errors=[str(e)]
            )

    def _general_analysis(self, **kwargs) -> AnalysisResult:
        """General data science analysis."""
        col_types = self.get_column_types()

        results = {
            "summary_statistics": self._compute_summary_stats(),
            "distributions": self._analyze_distributions(),
            "correlations": self._compute_correlations(),
            "patterns": self._detect_patterns(),
        }

        return AnalysisResult(
            status=AnalysisStatus.SUCCESS,
            message="Data science analysis complete",
            data=results,
            metadata=self._metadata
        )

    # ==================== MUSIC STREAMING ANALYTICS ====================

    def _analyze_music_data(self, **kwargs) -> AnalysisResult:
        """Analyze music streaming data."""
        results = {
            "listening_patterns": self.analyze_listening_patterns(),
            "audio_feature_analysis": self.analyze_audio_features(),
            "trend_analysis": self.detect_music_trends(),
        }

        return AnalysisResult(
            status=AnalysisStatus.SUCCESS,
            message="Music streaming analysis complete",
            data=results,
            metadata=self._metadata
        )

    def analyze_audio_features(
        self,
        feature_columns: Optional[List[str]] = None
    ) -> Dict[str, Any]:
        """
        Analyze audio features from music data.

        Expected columns: tempo, energy, danceability, valence, acousticness,
                         instrumentalness, speechiness, loudness, key, mode

        Args:
            feature_columns: Specific audio feature columns to analyze

        Returns:
            Dictionary with audio feature analysis
        """
        audio_cols = feature_columns or [
            "tempo", "energy", "danceability", "valence", "acousticness",
            "instrumentalness", "speechiness", "loudness"
        ]

        available_cols = [c for c in audio_cols if c in self._data.columns]

        if not available_cols:
            return {"message": "No audio feature columns found"}

        analysis = {
            "feature_statistics": {},
            "feature_correlations": {},
            "feature_clusters": {},
        }

        # Statistics for each feature
        for col in available_cols:
            series = self._data[col].dropna()
            analysis["feature_statistics"][col] = {
                "mean": round(float(series.mean()), 4),
                "std": round(float(series.std()), 4),
                "min": round(float(series.min()), 4),
                "max": round(float(series.max()), 4),
                "median": round(float(series.median()), 4),
                "skewness": round(float(stats.skew(series)), 4),
            }

        # Feature correlations
        if len(available_cols) > 1:
            corr_matrix = self._data[available_cols].corr()
            analysis["feature_correlations"] = corr_matrix.round(4).to_dict()

        # Identify high-energy dance tracks
        if "energy" in available_cols and "danceability" in available_cols:
            high_energy_dance = self._data[
                (self._data["energy"] > 0.7) & (self._data["danceability"] > 0.7)
            ]
            analysis["high_energy_dance_tracks"] = len(high_energy_dance)

        # Mood analysis based on valence
        if "valence" in available_cols:
            valence = self._data["valence"]
            analysis["mood_distribution"] = {
                "happy": int((valence > 0.6).sum()),
                "neutral": int(((valence >= 0.4) & (valence <= 0.6)).sum()),
                "melancholic": int((valence < 0.4).sum()),
            }

        return analysis

    def analyze_listening_patterns(
        self,
        timestamp_col: str = "timestamp",
        user_col: str = "user_id",
        track_col: str = "track_id"
    ) -> Dict[str, Any]:
        """
        Analyze user listening patterns.

        Args:
            timestamp_col: Column with timestamps
            user_col: Column with user IDs
            track_col: Column with track IDs

        Returns:
            Dictionary with listening pattern insights
        """
        patterns = {}

        # Time-based patterns
        if timestamp_col in self._data.columns:
            ts = pd.to_datetime(self._data[timestamp_col])

            patterns["hourly_distribution"] = ts.dt.hour.value_counts().sort_index().to_dict()
            patterns["daily_distribution"] = ts.dt.dayofweek.value_counts().sort_index().to_dict()

            # Peak listening times
            hour_counts = ts.dt.hour.value_counts()
            patterns["peak_hour"] = int(hour_counts.idxmax())
            patterns["peak_day"] = int(ts.dt.dayofweek.value_counts().idxmax())

        # User engagement patterns
        if user_col in self._data.columns:
            user_plays = self._data[user_col].value_counts()
            patterns["user_engagement"] = {
                "total_users": int(user_plays.nunique()),
                "avg_plays_per_user": round(float(user_plays.mean()), 2),
                "median_plays_per_user": round(float(user_plays.median()), 2),
                "top_10_percent_threshold": round(float(user_plays.quantile(0.9)), 2),
            }

            # User segments by engagement
            patterns["user_segments"] = {
                "power_users": int((user_plays > user_plays.quantile(0.9)).sum()),
                "regular_users": int(((user_plays >= user_plays.quantile(0.5)) &
                                     (user_plays <= user_plays.quantile(0.9))).sum()),
                "casual_users": int((user_plays < user_plays.quantile(0.5)).sum()),
            }

        # Track popularity
        if track_col in self._data.columns:
            track_plays = self._data[track_col].value_counts()
            patterns["track_popularity"] = {
                "total_unique_tracks": int(track_plays.nunique()),
                "avg_plays_per_track": round(float(track_plays.mean()), 2),
                "top_track_plays": int(track_plays.max()),
            }

        return patterns

    def detect_music_trends(
        self,
        date_col: str = "date",
        metric_col: str = "streams",
        window: int = 7
    ) -> Dict[str, Any]:
        """
        Detect trends in music streaming data.

        Args:
            date_col: Date column
            metric_col: Metric to analyze for trends
            window: Rolling window size

        Returns:
            Dictionary with trend analysis
        """
        trends = {}

        if date_col not in self._data.columns or metric_col not in self._data.columns:
            return {"message": "Required columns not found"}

        df = self._data.copy()
        df[date_col] = pd.to_datetime(df[date_col])
        daily = df.groupby(date_col)[metric_col].sum().sort_index()

        # Rolling statistics
        trends["rolling_mean"] = daily.rolling(window=window).mean().dropna().to_dict()
        trends["rolling_std"] = daily.rolling(window=window).std().dropna().to_dict()

        # Trend direction
        recent_trend = daily.tail(window).mean()
        previous_trend = daily.tail(window * 2).head(window).mean()
        trends["trend_direction"] = "increasing" if recent_trend > previous_trend else "decreasing"
        trends["trend_change_pct"] = round((recent_trend - previous_trend) / previous_trend * 100, 2)

        # Detect anomalies (spikes)
        mean, std = daily.mean(), daily.std()
        anomalies = daily[daily > mean + 2 * std]
        trends["anomaly_dates"] = [str(d) for d in anomalies.index.tolist()]
        trends["anomaly_count"] = len(anomalies)

        return trends

    def analyze_playlist_performance(
        self,
        playlist_col: str = "playlist_id",
        streams_col: str = "streams",
        followers_col: str = "followers"
    ) -> Dict[str, Any]:
        """
        Analyze playlist performance metrics.

        Args:
            playlist_col: Playlist identifier column
            streams_col: Streams metric column
            followers_col: Followers metric column

        Returns:
            Dictionary with playlist performance analysis
        """
        if playlist_col not in self._data.columns:
            return {"message": "Playlist column not found"}

        performance = {}

        grouped = self._data.groupby(playlist_col)

        if streams_col in self._data.columns:
            stream_stats = grouped[streams_col].agg(["sum", "mean", "std"])
            performance["top_playlists_by_streams"] = (
                stream_stats["sum"].nlargest(10).to_dict()
            )
            performance["avg_streams_per_playlist"] = round(float(stream_stats["sum"].mean()), 2)

        if followers_col in self._data.columns:
            follower_stats = grouped[followers_col].first()
            performance["top_playlists_by_followers"] = (
                follower_stats.nlargest(10).to_dict()
            )

            # Conversion rate (streams per follower)
            if streams_col in self._data.columns:
                total_streams = grouped[streams_col].sum()
                conversion = total_streams / follower_stats.replace(0, np.nan)
                performance["best_conversion_playlists"] = (
                    conversion.nlargest(10).round(4).to_dict()
                )

        return performance

    # ==================== VIDEO/TV STREAMING ANALYTICS ====================

    def _analyze_video_data(self, **kwargs) -> AnalysisResult:
        """Analyze video/TV streaming data."""
        results = {
            "viewership_trends": self.analyze_viewership_trends(),
            "audience_segments": self.segment_audience(),
            "content_performance": self.analyze_content_performance(),
        }

        return AnalysisResult(
            status=AnalysisStatus.SUCCESS,
            message="Video streaming analysis complete",
            data=results,
            metadata=self._metadata
        )

    def analyze_viewership_trends(
        self,
        date_col: str = "view_date",
        views_col: str = "views",
        content_col: str = "content_id"
    ) -> Dict[str, Any]:
        """
        Analyze viewership trends for video streaming.

        Args:
            date_col: Date column
            views_col: Views/watch time column
            content_col: Content identifier column

        Returns:
            Dictionary with viewership trend analysis
        """
        trends = {}

        if date_col in self._data.columns:
            df = self._data.copy()
            df[date_col] = pd.to_datetime(df[date_col])

            # Daily viewership
            daily_views = df.groupby(date_col)[views_col].sum() if views_col in df.columns else df.groupby(date_col).size()

            trends["daily_viewership"] = {
                "mean": round(float(daily_views.mean()), 2),
                "std": round(float(daily_views.std()), 2),
                "max": round(float(daily_views.max()), 2),
                "min": round(float(daily_views.min()), 2),
            }

            # Day of week patterns
            df["day_of_week"] = df[date_col].dt.dayofweek
            dow_views = df.groupby("day_of_week")[views_col].sum() if views_col in df.columns else df.groupby("day_of_week").size()
            trends["day_of_week_pattern"] = dow_views.to_dict()

            # Weekend vs weekday
            weekend_mask = df["day_of_week"].isin([5, 6])
            trends["weekend_vs_weekday"] = {
                "weekend_avg": round(float(df[weekend_mask][views_col].mean()) if views_col in df.columns else float(weekend_mask.sum() / 2), 2),
                "weekday_avg": round(float(df[~weekend_mask][views_col].mean()) if views_col in df.columns else float((~weekend_mask).sum() / 5), 2),
            }

        # Content-level trends
        if content_col in self._data.columns and views_col in self._data.columns:
            content_views = self._data.groupby(content_col)[views_col].sum()
            trends["content_distribution"] = {
                "total_content": int(content_views.nunique()),
                "top_10_content_share": round(float(content_views.nlargest(10).sum() / content_views.sum() * 100), 2),
            }

        return trends

    def segment_audience(
        self,
        user_col: str = "user_id",
        features: Optional[List[str]] = None,
        n_segments: int = 5
    ) -> Dict[str, Any]:
        """
        Segment audience based on viewing behavior.

        Args:
            user_col: User identifier column
            features: Features to use for segmentation
            n_segments: Number of segments to create

        Returns:
            Dictionary with audience segments
        """
        from sklearn.cluster import KMeans
        from sklearn.preprocessing import StandardScaler

        if user_col not in self._data.columns:
            return {"message": "User column not found"}

        # Aggregate user-level features
        user_features = self._data.groupby(user_col).agg({
            col: ["mean", "sum", "count"] if np.issubdtype(self._data[col].dtype, np.number) else "count"
            for col in self._data.columns if col != user_col
        }).head(10000)  # Limit for performance

        # Flatten column names
        user_features.columns = ["_".join(col).strip() for col in user_features.columns.values]

        # Select numeric features
        numeric_features = user_features.select_dtypes(include=[np.number])

        if len(numeric_features.columns) < 2:
            return {"message": "Insufficient numeric features for segmentation"}

        # Standardize and cluster
        scaler = StandardScaler()
        scaled_features = scaler.fit_transform(numeric_features.fillna(0))

        kmeans = KMeans(n_clusters=min(n_segments, len(user_features)), random_state=42, n_init=10)
        clusters = kmeans.fit_predict(scaled_features)

        # Analyze segments
        user_features["segment"] = clusters
        segments = []

        segment_names = ["Light Viewers", "Regular Viewers", "Binge Watchers", "Genre Specialists", "Power Users"]

        for i in range(min(n_segments, len(user_features))):
            segment_data = user_features[user_features["segment"] == i]
            segment = AudienceSegment(
                segment_id=i,
                name=segment_names[i] if i < len(segment_names) else f"Segment {i}",
                size=len(segment_data),
                percentage=round(len(segment_data) / len(user_features) * 100, 2),
                characteristics={
                    col: round(float(segment_data[col].mean()), 4)
                    for col in numeric_features.columns[:5]
                },
                top_preferences=[]
            )
            segments.append(segment)

        self._segments = segments

        return {
            "n_segments": len(segments),
            "segments": [s.to_dict() for s in segments],
            "segment_sizes": {s.name: s.size for s in segments},
        }

    def analyze_content_performance(
        self,
        content_col: str = "content_id",
        views_col: str = "views",
        watch_time_col: str = "watch_time",
        completion_col: str = "completion_rate"
    ) -> Dict[str, Any]:
        """
        Analyze content performance metrics.

        Args:
            content_col: Content identifier column
            views_col: Views column
            watch_time_col: Watch time column
            completion_col: Completion rate column

        Returns:
            Dictionary with content performance analysis
        """
        if content_col not in self._data.columns:
            return {"message": "Content column not found"}

        performance = {}
        grouped = self._data.groupby(content_col)

        # Views analysis
        if views_col in self._data.columns:
            views_stats = grouped[views_col].agg(["sum", "mean"])
            performance["top_by_views"] = views_stats["sum"].nlargest(20).to_dict()
            performance["avg_views"] = round(float(views_stats["sum"].mean()), 2)

        # Watch time analysis
        if watch_time_col in self._data.columns:
            watch_stats = grouped[watch_time_col].agg(["sum", "mean"])
            performance["top_by_watch_time"] = watch_stats["sum"].nlargest(20).to_dict()
            performance["avg_watch_time"] = round(float(watch_stats["mean"].mean()), 2)

        # Completion rate analysis
        if completion_col in self._data.columns:
            completion_stats = grouped[completion_col].mean()
            performance["top_by_completion"] = completion_stats.nlargest(20).to_dict()
            performance["avg_completion_rate"] = round(float(completion_stats.mean()), 4)

            # Content categories by completion
            performance["completion_distribution"] = {
                "high_completion": int((completion_stats > 0.7).sum()),
                "medium_completion": int(((completion_stats >= 0.4) & (completion_stats <= 0.7)).sum()),
                "low_completion": int((completion_stats < 0.4).sum()),
            }

        return performance

    def predict_content_success(
        self,
        features: List[str],
        target: str = "views",
        model_type: str = "random_forest"
    ) -> Dict[str, Any]:
        """
        Build a model to predict content success.

        Args:
            features: Feature columns for prediction
            target: Target variable
            model_type: Model type to use

        Returns:
            Dictionary with model results and feature importance
        """
        from sklearn.model_selection import train_test_split, cross_val_score
        from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
        from sklearn.linear_model import LinearRegression

        available_features = [f for f in features if f in self._data.columns]

        if not available_features or target not in self._data.columns:
            return {"message": "Required columns not found"}

        X = self._data[available_features].fillna(0)
        y = self._data[target]

        # Handle categorical features
        X = pd.get_dummies(X, drop_first=True)

        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

        # Select model
        models = {
            "random_forest": RandomForestRegressor(n_estimators=100, random_state=42),
            "gradient_boosting": GradientBoostingRegressor(n_estimators=100, random_state=42),
            "linear": LinearRegression()
        }

        model = models.get(model_type, models["random_forest"])
        model.fit(X_train, y_train)

        # Evaluate
        train_score = model.score(X_train, y_train)
        test_score = model.score(X_test, y_test)
        cv_scores = cross_val_score(model, X, y, cv=5)

        results = {
            "model_type": model_type,
            "train_r2": round(train_score, 4),
            "test_r2": round(test_score, 4),
            "cv_mean": round(float(cv_scores.mean()), 4),
            "cv_std": round(float(cv_scores.std()), 4),
        }

        # Feature importance
        if hasattr(model, "feature_importances_"):
            importance = dict(zip(X.columns, model.feature_importances_))
            results["feature_importance"] = dict(
                sorted(importance.items(), key=lambda x: x[1], reverse=True)[:10]
            )

        return results

    # ==================== UTILITY METHODS ====================

    def _compute_summary_stats(self) -> Dict[str, Any]:
        """Compute summary statistics for numeric columns."""
        numeric_cols = self._data.select_dtypes(include=[np.number]).columns
        return self._data[numeric_cols].describe().round(4).to_dict()

    def _analyze_distributions(self) -> Dict[str, Any]:
        """Analyze distributions of numeric columns."""
        distributions = {}
        numeric_cols = self._data.select_dtypes(include=[np.number]).columns

        for col in numeric_cols[:10]:  # Limit columns
            series = self._data[col].dropna()
            if len(series) > 0:
                distributions[col] = {
                    "skewness": round(float(stats.skew(series)), 4),
                    "kurtosis": round(float(stats.kurtosis(series)), 4),
                    "normality_pvalue": round(float(stats.normaltest(series)[1]) if len(series) >= 20 else None, 4),
                }

        return distributions

    def _compute_correlations(self) -> Dict[str, Any]:
        """Compute correlation matrix for numeric columns."""
        numeric_cols = self._data.select_dtypes(include=[np.number]).columns
        if len(numeric_cols) < 2:
            return {}

        corr_matrix = self._data[numeric_cols].corr()
        return corr_matrix.round(4).to_dict()

    def _detect_patterns(self) -> Dict[str, Any]:
        """Detect patterns in the data."""
        patterns = {}

        # Time-based patterns if datetime columns exist
        datetime_cols = self._data.select_dtypes(include=["datetime64"]).columns
        if len(datetime_cols) > 0:
            dt_col = datetime_cols[0]
            patterns["time_patterns"] = {
                "date_range": {
                    "start": str(self._data[dt_col].min()),
                    "end": str(self._data[dt_col].max()),
                },
                "hourly_distribution": self._data[dt_col].dt.hour.value_counts().to_dict() if hasattr(self._data[dt_col].dt, 'hour') else {}
            }

        return patterns
