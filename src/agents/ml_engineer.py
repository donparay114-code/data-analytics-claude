"""
Machine Learning Engineer Agent

Specialized agent for building recommendation systems and ML models
for entertainment streaming platforms.
"""

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import (
    precision_score, recall_score, ndcg_score,
    mean_squared_error, mean_absolute_error
)

from .base import AnalysisResult, AnalysisStatus, BaseAnalyticsAgent


@dataclass
class RecommendationResult:
    """Container for recommendation results."""
    user_id: Any
    recommendations: List[Dict[str, Any]]
    method: str
    score_type: str

    def to_dict(self) -> dict:
        return {
            "user_id": self.user_id,
            "recommendations": self.recommendations,
            "method": self.method,
            "score_type": self.score_type
        }


@dataclass
class ModelEvaluation:
    """Container for model evaluation metrics."""
    model_name: str
    metrics: Dict[str, float]
    params: Dict[str, Any]

    def to_dict(self) -> dict:
        return {
            "model_name": self.model_name,
            "metrics": {k: round(v, 4) for k, v in self.metrics.items()},
            "params": self.params
        }


class MLEngineerAgent(BaseAnalyticsAgent):
    """
    Machine Learning Engineer agent for recommendation systems.

    Music Streaming Capabilities:
    - Collaborative filtering for music recommendations
    - Content-based filtering using audio features
    - Hybrid recommendation systems
    - Playlist generation models

    Film/TV Streaming Capabilities:
    - Netflix-style recommendation engines
    - Matrix factorization models
    - Deep learning recommendations
    - Similar content discovery
    """

    def __init__(self):
        super().__init__(
            name="ML Engineer Agent",
            description="Builds recommendation systems and ML models"
        )
        self._user_item_matrix: Optional[pd.DataFrame] = None
        self._item_features: Optional[pd.DataFrame] = None
        self._user_features: Optional[pd.DataFrame] = None
        self._similarity_matrix: Optional[np.ndarray] = None
        self._models: Dict[str, Any] = {}

    def analyze(self, **kwargs) -> AnalysisResult:
        """Analyze data for recommendation system design."""
        validation = self.validate_data()
        if validation.status == AnalysisStatus.ERROR:
            return validation

        try:
            analysis = {
                "data_suitability": self._analyze_recommendation_suitability(),
                "sparsity_analysis": self._analyze_sparsity(),
                "cold_start_analysis": self._analyze_cold_start_problem(),
                "recommendations": self._generate_model_recommendations()
            }

            return AnalysisResult(
                status=AnalysisStatus.SUCCESS,
                message="ML analysis complete",
                data=analysis,
                metadata=self._metadata
            )
        except Exception as e:
            return AnalysisResult(
                status=AnalysisStatus.ERROR,
                message=f"Analysis failed: {str(e)}",
                errors=[str(e)]
            )

    def _analyze_recommendation_suitability(self) -> Dict[str, Any]:
        """Analyze if data is suitable for recommendation systems."""
        suitability = {"suitable": False, "issues": [], "suggestions": []}

        # Check for user and item columns
        potential_user_cols = [c for c in self._data.columns if "user" in c.lower()]
        potential_item_cols = [c for c in self._data.columns if any(
            x in c.lower() for x in ["item", "track", "movie", "content", "song", "video"]
        )]

        if not potential_user_cols:
            suitability["issues"].append("No user identifier column found")
        if not potential_item_cols:
            suitability["issues"].append("No item identifier column found")

        # Check for interaction data
        potential_interaction_cols = [c for c in self._data.columns if any(
            x in c.lower() for x in ["rating", "play", "view", "watch", "like", "stream"]
        )]

        if potential_interaction_cols:
            suitability["interaction_columns"] = potential_interaction_cols
            suitability["suitable"] = True
        else:
            suitability["suggestions"].append("Consider adding interaction signals (plays, views, ratings)")

        suitability["detected_columns"] = {
            "user": potential_user_cols,
            "item": potential_item_cols,
            "interaction": potential_interaction_cols
        }

        return suitability

    def _analyze_sparsity(self) -> Dict[str, Any]:
        """Analyze matrix sparsity for collaborative filtering."""
        # Attempt to find user/item columns
        user_col = None
        item_col = None

        for col in self._data.columns:
            if "user" in col.lower() and user_col is None:
                user_col = col
            if any(x in col.lower() for x in ["track", "movie", "content", "item"]) and item_col is None:
                item_col = col

        if user_col is None or item_col is None:
            return {"message": "Cannot analyze sparsity without user and item columns"}

        n_users = self._data[user_col].nunique()
        n_items = self._data[item_col].nunique()
        n_interactions = len(self._data)

        total_possible = n_users * n_items
        sparsity = 1 - (n_interactions / total_possible) if total_possible > 0 else 1

        return {
            "n_users": n_users,
            "n_items": n_items,
            "n_interactions": n_interactions,
            "total_possible": total_possible,
            "sparsity": round(sparsity, 6),
            "sparsity_pct": round(sparsity * 100, 2),
            "density": round((1 - sparsity) * 100, 4),
            "avg_items_per_user": round(n_interactions / n_users, 2) if n_users > 0 else 0,
            "avg_users_per_item": round(n_interactions / n_items, 2) if n_items > 0 else 0
        }

    def _analyze_cold_start_problem(self) -> Dict[str, Any]:
        """Analyze cold start scenarios."""
        user_col = None
        item_col = None

        for col in self._data.columns:
            if "user" in col.lower() and user_col is None:
                user_col = col
            if any(x in col.lower() for x in ["track", "movie", "content", "item"]) and item_col is None:
                item_col = col

        if user_col is None or item_col is None:
            return {"message": "Cannot analyze cold start without user and item columns"}

        user_counts = self._data[user_col].value_counts()
        item_counts = self._data[item_col].value_counts()

        return {
            "cold_users": {
                "count": int((user_counts < 5).sum()),
                "percentage": round((user_counts < 5).mean() * 100, 2),
                "threshold": 5
            },
            "cold_items": {
                "count": int((item_counts < 5).sum()),
                "percentage": round((item_counts < 5).mean() * 100, 2),
                "threshold": 5
            },
            "recommendations": [
                "Use content-based filtering for cold items",
                "Use demographic-based recommendations for cold users",
                "Consider hybrid approaches to mitigate cold start"
            ]
        }

    def _generate_model_recommendations(self) -> List[str]:
        """Generate recommendations for model selection."""
        recommendations = []

        sparsity = self._analyze_sparsity()
        if isinstance(sparsity, dict) and "sparsity_pct" in sparsity:
            if sparsity["sparsity_pct"] > 99:
                recommendations.append("High sparsity: Consider matrix factorization (ALS, SVD)")
                recommendations.append("Use implicit feedback models")
            elif sparsity["sparsity_pct"] > 95:
                recommendations.append("Moderate sparsity: Collaborative filtering should work well")
            else:
                recommendations.append("Dense data: Can use various approaches effectively")

        # Check for content features
        numeric_cols = self._data.select_dtypes(include=[np.number]).columns
        if len(numeric_cols) > 5:
            recommendations.append("Rich features available: Consider content-based filtering")

        return recommendations

    # ==================== COLLABORATIVE FILTERING ====================

    def build_user_item_matrix(
        self,
        user_col: str,
        item_col: str,
        value_col: Optional[str] = None,
        aggregation: str = "count"
    ) -> pd.DataFrame:
        """
        Build user-item interaction matrix.

        Args:
            user_col: User identifier column
            item_col: Item identifier column
            value_col: Value column (ratings, plays, etc.)
            aggregation: How to aggregate multiple interactions

        Returns:
            User-item matrix as DataFrame
        """
        if value_col and value_col in self._data.columns:
            matrix = self._data.pivot_table(
                index=user_col,
                columns=item_col,
                values=value_col,
                aggfunc=aggregation,
                fill_value=0
            )
        else:
            # Binary interaction matrix
            matrix = self._data.groupby([user_col, item_col]).size().unstack(fill_value=0)

        self._user_item_matrix = matrix
        return matrix

    def user_based_cf(
        self,
        user_id: Any,
        n_recommendations: int = 10,
        n_similar_users: int = 20
    ) -> RecommendationResult:
        """
        User-based collaborative filtering recommendations.

        Args:
            user_id: Target user ID
            n_recommendations: Number of recommendations
            n_similar_users: Number of similar users to consider

        Returns:
            RecommendationResult object
        """
        if self._user_item_matrix is None:
            raise ValueError("Build user-item matrix first")

        if user_id not in self._user_item_matrix.index:
            raise ValueError(f"User {user_id} not found in matrix")

        # Calculate user similarity
        user_similarity = cosine_similarity(self._user_item_matrix)
        user_idx = self._user_item_matrix.index.get_loc(user_id)

        # Get similar users
        similarities = user_similarity[user_idx]
        similar_indices = np.argsort(similarities)[::-1][1:n_similar_users + 1]

        # Get items user hasn't interacted with
        user_items = set(self._user_item_matrix.columns[
            self._user_item_matrix.loc[user_id] > 0
        ])
        all_items = set(self._user_item_matrix.columns)
        candidate_items = all_items - user_items

        # Score candidates based on similar users
        scores = {}
        for item in candidate_items:
            item_idx = self._user_item_matrix.columns.get_loc(item)
            score = 0
            for sim_idx in similar_indices:
                sim_user = self._user_item_matrix.index[sim_idx]
                sim_score = similarities[sim_idx]
                item_value = self._user_item_matrix.iloc[sim_idx, item_idx]
                score += sim_score * item_value
            scores[item] = score

        # Sort and get top N
        top_items = sorted(scores.items(), key=lambda x: x[1], reverse=True)[:n_recommendations]

        recommendations = [
            {"item_id": item, "score": round(score, 4), "rank": i + 1}
            for i, (item, score) in enumerate(top_items)
        ]

        return RecommendationResult(
            user_id=user_id,
            recommendations=recommendations,
            method="user_based_cf",
            score_type="similarity_weighted_sum"
        )

    def item_based_cf(
        self,
        user_id: Any,
        n_recommendations: int = 10
    ) -> RecommendationResult:
        """
        Item-based collaborative filtering recommendations.

        Args:
            user_id: Target user ID
            n_recommendations: Number of recommendations

        Returns:
            RecommendationResult object
        """
        if self._user_item_matrix is None:
            raise ValueError("Build user-item matrix first")

        # Calculate item similarity
        item_similarity = cosine_similarity(self._user_item_matrix.T)
        self._similarity_matrix = item_similarity

        # Get user's interactions
        user_interactions = self._user_item_matrix.loc[user_id]
        interacted_items = user_interactions[user_interactions > 0].index.tolist()
        interacted_indices = [self._user_item_matrix.columns.get_loc(item) for item in interacted_items]

        # Score all items
        scores = {}
        for item_idx, item in enumerate(self._user_item_matrix.columns):
            if item in interacted_items:
                continue

            # Score based on similarity to interacted items
            score = 0
            for inter_idx in interacted_indices:
                sim = item_similarity[item_idx, inter_idx]
                interaction_strength = user_interactions.iloc[inter_idx]
                score += sim * interaction_strength

            scores[item] = score

        # Get top N
        top_items = sorted(scores.items(), key=lambda x: x[1], reverse=True)[:n_recommendations]

        recommendations = [
            {"item_id": item, "score": round(score, 4), "rank": i + 1}
            for i, (item, score) in enumerate(top_items)
        ]

        return RecommendationResult(
            user_id=user_id,
            recommendations=recommendations,
            method="item_based_cf",
            score_type="similarity_weighted_sum"
        )

    # ==================== CONTENT-BASED FILTERING ====================

    def build_content_features(
        self,
        item_col: str,
        feature_cols: List[str],
        normalize: bool = True
    ) -> pd.DataFrame:
        """
        Build item content feature matrix.

        Args:
            item_col: Item identifier column
            feature_cols: Feature columns to use
            normalize: Whether to normalize features

        Returns:
            Item features DataFrame
        """
        features = self._data.groupby(item_col)[feature_cols].mean()

        if normalize:
            scaler = StandardScaler()
            features_scaled = pd.DataFrame(
                scaler.fit_transform(features),
                index=features.index,
                columns=features.columns
            )
            self._item_features = features_scaled
            return features_scaled

        self._item_features = features
        return features

    def content_based_recommendations(
        self,
        item_id: Any,
        n_recommendations: int = 10,
        feature_cols: Optional[List[str]] = None
    ) -> List[Dict[str, Any]]:
        """
        Get similar items based on content features.

        Args:
            item_id: Reference item ID
            n_recommendations: Number of similar items
            feature_cols: Feature columns to use

        Returns:
            List of similar items with scores
        """
        if self._item_features is None:
            raise ValueError("Build content features first")

        if item_id not in self._item_features.index:
            raise ValueError(f"Item {item_id} not found")

        # Calculate content similarity
        features = self._item_features if feature_cols is None else self._item_features[feature_cols]
        similarity = cosine_similarity(features)

        item_idx = features.index.get_loc(item_id)
        similarities = similarity[item_idx]

        # Get top similar items (excluding itself)
        similar_indices = np.argsort(similarities)[::-1][1:n_recommendations + 1]

        recommendations = []
        for rank, idx in enumerate(similar_indices, 1):
            similar_item = features.index[idx]
            sim_score = similarities[idx]
            recommendations.append({
                "item_id": similar_item,
                "similarity": round(float(sim_score), 4),
                "rank": rank
            })

        return recommendations

    def hybrid_recommendations(
        self,
        user_id: Any,
        n_recommendations: int = 10,
        cf_weight: float = 0.6,
        content_weight: float = 0.4
    ) -> RecommendationResult:
        """
        Hybrid recommendation combining CF and content-based.

        Args:
            user_id: Target user ID
            n_recommendations: Number of recommendations
            cf_weight: Weight for collaborative filtering
            content_weight: Weight for content-based

        Returns:
            RecommendationResult object
        """
        # Get CF recommendations
        cf_recs = self.item_based_cf(user_id, n_recommendations * 2)

        # Get user's top items for content-based
        user_interactions = self._user_item_matrix.loc[user_id]
        top_items = user_interactions.nlargest(5).index.tolist()

        # Get content-based recommendations for each top item
        content_scores = {}
        for item in top_items:
            try:
                similar = self.content_based_recommendations(item, n_recommendations)
                for rec in similar:
                    item_id = rec["item_id"]
                    if item_id not in content_scores:
                        content_scores[item_id] = 0
                    content_scores[item_id] += rec["similarity"]
            except:
                continue

        # Combine scores
        combined_scores = {}

        # Add CF scores
        for rec in cf_recs.recommendations:
            item_id = rec["item_id"]
            combined_scores[item_id] = cf_weight * rec["score"]

        # Add content scores
        max_content = max(content_scores.values()) if content_scores else 1
        for item_id, score in content_scores.items():
            normalized_score = score / max_content
            if item_id in combined_scores:
                combined_scores[item_id] += content_weight * normalized_score
            else:
                combined_scores[item_id] = content_weight * normalized_score

        # Sort and get top N
        top_items = sorted(combined_scores.items(), key=lambda x: x[1], reverse=True)[:n_recommendations]

        recommendations = [
            {"item_id": item, "score": round(score, 4), "rank": i + 1}
            for i, (item, score) in enumerate(top_items)
        ]

        return RecommendationResult(
            user_id=user_id,
            recommendations=recommendations,
            method="hybrid",
            score_type="weighted_combination"
        )

    # ==================== MATRIX FACTORIZATION ====================

    def train_svd_model(
        self,
        n_factors: int = 50,
        n_epochs: int = 20,
        learning_rate: float = 0.005,
        regularization: float = 0.02
    ) -> Dict[str, Any]:
        """
        Train SVD-based matrix factorization model.

        Args:
            n_factors: Number of latent factors
            n_epochs: Training epochs
            learning_rate: Learning rate
            regularization: Regularization parameter

        Returns:
            Training results
        """
        if self._user_item_matrix is None:
            raise ValueError("Build user-item matrix first")

        # Initialize factors
        n_users, n_items = self._user_item_matrix.shape
        user_factors = np.random.normal(0, 0.1, (n_users, n_factors))
        item_factors = np.random.normal(0, 0.1, (n_items, n_factors))

        user_bias = np.zeros(n_users)
        item_bias = np.zeros(n_items)
        global_mean = self._user_item_matrix.values.mean()

        # Training
        matrix = self._user_item_matrix.values
        training_loss = []

        for epoch in range(n_epochs):
            epoch_loss = 0

            for i in range(n_users):
                for j in range(n_items):
                    if matrix[i, j] > 0:
                        prediction = (
                            global_mean +
                            user_bias[i] +
                            item_bias[j] +
                            np.dot(user_factors[i], item_factors[j])
                        )
                        error = matrix[i, j] - prediction
                        epoch_loss += error ** 2

                        # Update biases
                        user_bias[i] += learning_rate * (error - regularization * user_bias[i])
                        item_bias[j] += learning_rate * (error - regularization * item_bias[j])

                        # Update factors
                        user_factors[i] += learning_rate * (
                            error * item_factors[j] - regularization * user_factors[i]
                        )
                        item_factors[j] += learning_rate * (
                            error * user_factors[i] - regularization * item_factors[j]
                        )

            training_loss.append(epoch_loss)

        # Store model
        self._models["svd"] = {
            "user_factors": user_factors,
            "item_factors": item_factors,
            "user_bias": user_bias,
            "item_bias": item_bias,
            "global_mean": global_mean
        }

        return {
            "n_factors": n_factors,
            "n_epochs": n_epochs,
            "final_loss": round(training_loss[-1], 4),
            "loss_history": [round(l, 4) for l in training_loss]
        }

    def svd_recommendations(
        self,
        user_id: Any,
        n_recommendations: int = 10
    ) -> RecommendationResult:
        """
        Get recommendations using trained SVD model.

        Args:
            user_id: Target user ID
            n_recommendations: Number of recommendations

        Returns:
            RecommendationResult object
        """
        if "svd" not in self._models:
            raise ValueError("Train SVD model first")

        model = self._models["svd"]
        user_idx = self._user_item_matrix.index.get_loc(user_id)

        # Predict scores for all items
        predictions = (
            model["global_mean"] +
            model["user_bias"][user_idx] +
            model["item_bias"] +
            np.dot(model["user_factors"][user_idx], model["item_factors"].T)
        )

        # Exclude already interacted items
        user_interactions = self._user_item_matrix.loc[user_id]
        interacted_mask = user_interactions.values > 0
        predictions[interacted_mask] = -np.inf

        # Get top N
        top_indices = np.argsort(predictions)[::-1][:n_recommendations]

        recommendations = [
            {
                "item_id": self._user_item_matrix.columns[idx],
                "score": round(float(predictions[idx]), 4),
                "rank": i + 1
            }
            for i, idx in enumerate(top_indices)
        ]

        return RecommendationResult(
            user_id=user_id,
            recommendations=recommendations,
            method="svd",
            score_type="predicted_rating"
        )

    # ==================== EVALUATION ====================

    def evaluate_recommendations(
        self,
        test_interactions: pd.DataFrame,
        user_col: str,
        item_col: str,
        k_values: List[int] = [5, 10, 20]
    ) -> Dict[str, Any]:
        """
        Evaluate recommendation quality.

        Args:
            test_interactions: Test set with actual interactions
            user_col: User column
            item_col: Item column
            k_values: K values for precision@k and recall@k

        Returns:
            Evaluation metrics
        """
        metrics = {f"precision@{k}": [] for k in k_values}
        metrics.update({f"recall@{k}": [] for k in k_values})

        # Group test interactions by user
        user_actual = test_interactions.groupby(user_col)[item_col].apply(set).to_dict()

        for user_id, actual_items in user_actual.items():
            try:
                # Get recommendations for user
                recs = self.item_based_cf(user_id, max(k_values))
                rec_items = [r["item_id"] for r in recs.recommendations]

                for k in k_values:
                    top_k = set(rec_items[:k])
                    hits = len(top_k & actual_items)

                    precision = hits / k if k > 0 else 0
                    recall = hits / len(actual_items) if len(actual_items) > 0 else 0

                    metrics[f"precision@{k}"].append(precision)
                    metrics[f"recall@{k}"].append(recall)

            except:
                continue

        # Average metrics
        results = {}
        for metric, values in metrics.items():
            if values:
                results[metric] = round(np.mean(values), 4)
            else:
                results[metric] = 0.0

        return results

    def get_model_summary(self) -> Dict[str, Any]:
        """Get summary of trained models."""
        summary = {
            "models_trained": list(self._models.keys()),
            "user_item_matrix_shape": self._user_item_matrix.shape if self._user_item_matrix is not None else None,
            "item_features_shape": self._item_features.shape if self._item_features is not None else None,
        }
        return summary
