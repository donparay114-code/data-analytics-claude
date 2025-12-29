"""
Recommendation Skill

Quick recommendation utilities for entertainment platforms.
"""

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity

from .base_skill import BaseSkill, SkillResult


class RecommendationSkill(BaseSkill):
    """
    Skill for quick recommendation operations.

    Operations:
    - Similar items
    - Popular items
    - Trending items
    - Personalized suggestions
    """

    def __init__(self):
        super().__init__(
            name="Recommendation Skill",
            description="Quick recommendations for entertainment content"
        )
        self._item_similarity: Optional[np.ndarray] = None

    def execute(
        self,
        operation: str,
        **kwargs
    ) -> SkillResult:
        """Execute a recommendation operation."""
        operations = {
            "similar_items": self.get_similar_items,
            "popular": self.get_popular_items,
            "trending": self.get_trending_items,
            "for_you": self.get_personalized,
            "because_you_watched": self.because_you_watched,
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

    def get_similar_items(
        self,
        df: pd.DataFrame,
        item_id: Any,
        item_col: str = "item_id",
        feature_cols: List[str] = None,
        n_recommendations: int = 10
    ) -> SkillResult:
        """
        Get similar items based on features.

        Args:
            df: DataFrame with item features
            item_id: Reference item ID
            item_col: Item identifier column
            feature_cols: Feature columns for similarity
            n_recommendations: Number of similar items

        Returns:
            SkillResult with similar items
        """
        if item_col not in df.columns:
            return SkillResult(
                success=False,
                message=f"Item column '{item_col}' not found"
            )

        if item_id not in df[item_col].values:
            return SkillResult(
                success=False,
                message=f"Item '{item_id}' not found"
            )

        # Get feature columns
        if feature_cols is None:
            feature_cols = df.select_dtypes(include=[np.number]).columns.tolist()
            feature_cols = [c for c in feature_cols if c != item_col]

        if not feature_cols:
            return SkillResult(
                success=False,
                message="No feature columns found"
            )

        # Build feature matrix
        item_features = df.set_index(item_col)[feature_cols].fillna(0)

        # Calculate similarity
        similarity = cosine_similarity(item_features)
        self._item_similarity = similarity

        # Get similar items
        item_idx = item_features.index.get_loc(item_id)
        similarities = similarity[item_idx]

        # Sort and get top N (excluding itself)
        similar_indices = np.argsort(similarities)[::-1][1:n_recommendations + 1]

        recommendations = []
        for rank, idx in enumerate(similar_indices, 1):
            similar_item = item_features.index[idx]
            sim_score = similarities[idx]
            recommendations.append({
                "item_id": similar_item,
                "similarity": round(float(sim_score), 4),
                "rank": rank
            })

        return SkillResult(
            success=True,
            message=f"Found {len(recommendations)} similar items",
            data={
                "reference_item": item_id,
                "recommendations": recommendations
            }
        )

    def get_popular_items(
        self,
        df: pd.DataFrame,
        item_col: str = "item_id",
        interaction_col: Optional[str] = None,
        n_items: int = 20
    ) -> SkillResult:
        """
        Get most popular items.

        Args:
            df: DataFrame with interaction data
            item_col: Item identifier column
            interaction_col: Optional interaction count column
            n_items: Number of items to return

        Returns:
            SkillResult with popular items
        """
        if item_col not in df.columns:
            return SkillResult(
                success=False,
                message=f"Item column '{item_col}' not found"
            )

        if interaction_col and interaction_col in df.columns:
            popularity = df.groupby(item_col)[interaction_col].sum()
        else:
            popularity = df[item_col].value_counts()

        top_items = popularity.nlargest(n_items)

        recommendations = [
            {"item_id": item, "popularity_score": int(score), "rank": i + 1}
            for i, (item, score) in enumerate(top_items.items())
        ]

        return SkillResult(
            success=True,
            message=f"Top {n_items} popular items",
            data={
                "recommendations": recommendations,
                "total_items": int(df[item_col].nunique())
            }
        )

    def get_trending_items(
        self,
        df: pd.DataFrame,
        item_col: str = "item_id",
        date_col: str = "date",
        recent_days: int = 7,
        n_items: int = 20
    ) -> SkillResult:
        """
        Get trending items (recent growth).

        Args:
            df: DataFrame with timestamped interaction data
            item_col: Item identifier column
            date_col: Date column
            recent_days: Days to consider as recent
            n_items: Number of items to return

        Returns:
            SkillResult with trending items
        """
        if item_col not in df.columns or date_col not in df.columns:
            return SkillResult(
                success=False,
                message="Required columns not found"
            )

        df_copy = df.copy()
        df_copy[date_col] = pd.to_datetime(df_copy[date_col])
        max_date = df_copy[date_col].max()

        # Recent vs previous period
        recent_mask = df_copy[date_col] > (max_date - pd.Timedelta(days=recent_days))
        previous_mask = (
            (df_copy[date_col] <= (max_date - pd.Timedelta(days=recent_days))) &
            (df_copy[date_col] > (max_date - pd.Timedelta(days=recent_days * 2)))
        )

        recent_counts = df_copy[recent_mask][item_col].value_counts()
        previous_counts = df_copy[previous_mask][item_col].value_counts()

        # Calculate growth
        trending_scores = {}
        for item in recent_counts.index:
            recent = recent_counts.get(item, 0)
            previous = previous_counts.get(item, 1)  # Avoid division by zero
            growth = (recent - previous) / previous
            trending_scores[item] = {
                "recent_count": int(recent),
                "previous_count": int(previous),
                "growth_rate": round(float(growth), 4)
            }

        # Sort by growth rate
        sorted_items = sorted(
            trending_scores.items(),
            key=lambda x: x[1]["growth_rate"],
            reverse=True
        )[:n_items]

        recommendations = [
            {
                "item_id": item,
                "rank": i + 1,
                **data
            }
            for i, (item, data) in enumerate(sorted_items)
        ]

        return SkillResult(
            success=True,
            message=f"Top {n_items} trending items",
            data={
                "period_days": recent_days,
                "recommendations": recommendations
            }
        )

    def get_personalized(
        self,
        df: pd.DataFrame,
        user_id: Any,
        user_col: str = "user_id",
        item_col: str = "item_id",
        rating_col: Optional[str] = None,
        n_recommendations: int = 10
    ) -> SkillResult:
        """
        Get personalized recommendations for a user.

        Args:
            df: DataFrame with user-item interactions
            user_id: Target user ID
            user_col: User identifier column
            item_col: Item identifier column
            rating_col: Optional rating column
            n_recommendations: Number of recommendations

        Returns:
            SkillResult with personalized recommendations
        """
        if user_col not in df.columns or item_col not in df.columns:
            return SkillResult(
                success=False,
                message="Required columns not found"
            )

        if user_id not in df[user_col].values:
            # Cold start - return popular items
            return self.get_popular_items(df, item_col, rating_col, n_recommendations)

        # Build user-item matrix
        if rating_col and rating_col in df.columns:
            matrix = df.pivot_table(
                index=user_col,
                columns=item_col,
                values=rating_col,
                aggfunc="mean",
                fill_value=0
            )
        else:
            matrix = df.groupby([user_col, item_col]).size().unstack(fill_value=0)

        # User-based collaborative filtering
        user_similarity = cosine_similarity(matrix)
        user_idx = matrix.index.get_loc(user_id)

        # Get similar users
        similarities = user_similarity[user_idx]
        similar_indices = np.argsort(similarities)[::-1][1:21]

        # Get user's items
        user_items = set(matrix.columns[matrix.loc[user_id] > 0])

        # Score candidate items
        scores = {}
        for item in matrix.columns:
            if item in user_items:
                continue

            score = 0
            for sim_idx in similar_indices:
                sim_user = matrix.index[sim_idx]
                sim_score = similarities[sim_idx]
                item_value = matrix.loc[sim_user, item]
                score += sim_score * item_value

            scores[item] = score

        # Get top items
        top_items = sorted(scores.items(), key=lambda x: x[1], reverse=True)[:n_recommendations]

        recommendations = [
            {"item_id": item, "score": round(float(score), 4), "rank": i + 1}
            for i, (item, score) in enumerate(top_items)
        ]

        return SkillResult(
            success=True,
            message=f"Personalized recommendations for user {user_id}",
            data={
                "user_id": user_id,
                "recommendations": recommendations,
                "method": "collaborative_filtering"
            }
        )

    def because_you_watched(
        self,
        df: pd.DataFrame,
        user_id: Any,
        reference_item: Any,
        user_col: str = "user_id",
        item_col: str = "item_id",
        feature_cols: Optional[List[str]] = None,
        n_recommendations: int = 10
    ) -> SkillResult:
        """
        Get recommendations based on a specific item the user watched.

        Args:
            df: DataFrame with viewing data
            user_id: User ID
            reference_item: Item to base recommendations on
            user_col: User identifier column
            item_col: Item identifier column
            feature_cols: Feature columns for similarity
            n_recommendations: Number of recommendations

        Returns:
            SkillResult with "because you watched" recommendations
        """
        # Get similar items
        similar_result = self.get_similar_items(
            df, reference_item, item_col, feature_cols, n_recommendations * 2
        )

        if not similar_result.success:
            return similar_result

        # Filter out items user has already seen
        user_items = set()
        if user_col in df.columns:
            user_items = set(df[df[user_col] == user_id][item_col].values)

        recommendations = [
            rec for rec in similar_result.data["recommendations"]
            if rec["item_id"] not in user_items
        ][:n_recommendations]

        # Re-rank
        for i, rec in enumerate(recommendations):
            rec["rank"] = i + 1

        return SkillResult(
            success=True,
            message=f"Recommendations because you watched '{reference_item}'",
            data={
                "user_id": user_id,
                "because_you_watched": reference_item,
                "recommendations": recommendations
            }
        )
