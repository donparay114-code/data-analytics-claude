"""
Machine Learning Sub-Agent

Specialized agent for machine learning tasks, including:
- Feature engineering
- Model training and evaluation
- Cross-validation
- Hyperparameter tuning
- Model comparison
- Feature importance analysis
"""

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
from sklearn.model_selection import (
    train_test_split, cross_val_score, GridSearchCV,
    StratifiedKFold, KFold
)
from sklearn.preprocessing import (
    StandardScaler, MinMaxScaler, LabelEncoder,
    OneHotEncoder
)
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report,
    mean_squared_error, mean_absolute_error, r2_score
)
from sklearn.linear_model import (
    LogisticRegression, LinearRegression, Ridge, Lasso,
    ElasticNet
)
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.ensemble import (
    RandomForestClassifier, RandomForestRegressor,
    GradientBoostingClassifier, GradientBoostingRegressor
)
from sklearn.svm import SVC, SVR
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor

from .base import AnalysisResult, AnalysisStatus, BaseAnalyticsAgent


@dataclass
class ModelMetrics:
    """Container for model evaluation metrics."""
    model_name: str
    task_type: str  # 'classification' or 'regression'
    metrics: Dict[str, float]
    feature_importance: Optional[Dict[str, float]] = None
    confusion_matrix: Optional[List[List[int]]] = None

    def to_dict(self) -> dict:
        return {
            "model_name": self.model_name,
            "task_type": self.task_type,
            "metrics": {k: round(v, 4) for k, v in self.metrics.items()},
            "feature_importance": (
                {k: round(v, 4) for k, v in self.feature_importance.items()}
                if self.feature_importance else None
            ),
            "confusion_matrix": self.confusion_matrix
        }


class MachineLearningAgent(BaseAnalyticsAgent):
    """
    Agent specialized in machine learning tasks.

    Capabilities:
    - Automated feature engineering
    - Model training for classification and regression
    - Cross-validation and model evaluation
    - Hyperparameter tuning
    - Feature importance analysis
    - Model comparison
    """

    CLASSIFIERS = {
        "logistic_regression": LogisticRegression,
        "decision_tree": DecisionTreeClassifier,
        "random_forest": RandomForestClassifier,
        "gradient_boosting": GradientBoostingClassifier,
        "svm": SVC,
        "knn": KNeighborsClassifier,
    }

    REGRESSORS = {
        "linear_regression": LinearRegression,
        "ridge": Ridge,
        "lasso": Lasso,
        "elastic_net": ElasticNet,
        "decision_tree": DecisionTreeRegressor,
        "random_forest": RandomForestRegressor,
        "gradient_boosting": GradientBoostingRegressor,
        "svm": SVR,
        "knn": KNeighborsRegressor,
    }

    def __init__(self):
        super().__init__(
            name="Machine Learning Agent",
            description="Performs machine learning model training and evaluation"
        )
        self._models = {}
        self._scalers = {}
        self._encoders = {}
        self._feature_names = []

    def analyze(self, **kwargs) -> AnalysisResult:
        """Perform basic ML-readiness analysis."""
        validation = self.validate_data()
        if validation.status == AnalysisStatus.ERROR:
            return validation

        try:
            col_types = self.get_column_types()
            readiness = self._assess_ml_readiness()

            return AnalysisResult(
                status=AnalysisStatus.SUCCESS,
                message="ML readiness assessment complete",
                data={
                    "column_types": col_types,
                    "ml_readiness": readiness,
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

    def _assess_ml_readiness(self) -> Dict[str, Any]:
        """Assess if data is ready for ML."""
        issues = []
        recommendations = []

        # Check sample size
        n_samples = len(self._data)
        if n_samples < 100:
            issues.append("Very small sample size")
            recommendations.append("Consider collecting more data")

        # Check missing values
        missing_pct = self._data.isnull().mean().mean() * 100
        if missing_pct > 20:
            issues.append(f"High missing rate: {missing_pct:.1f}%")
            recommendations.append("Handle missing values before training")

        # Check for high cardinality
        col_types = self.get_column_types()
        for col in col_types["categorical"]:
            unique_ratio = self._data[col].nunique() / len(self._data)
            if unique_ratio > 0.5:
                issues.append(f"High cardinality in {col}")
                recommendations.append(f"Consider encoding or binning {col}")

        return {
            "sample_size": n_samples,
            "n_features": len(self._data.columns),
            "missing_percentage": round(missing_pct, 2),
            "issues": issues,
            "recommendations": recommendations,
            "ready": len(issues) == 0
        }

    def prepare_features(
        self,
        target_column: str,
        feature_columns: Optional[List[str]] = None,
        categorical_encoding: str = "onehot",
        scaling: str = "standard",
        test_size: float = 0.2,
        random_state: int = 42
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Prepare features for machine learning.

        Args:
            target_column: Name of target variable
            feature_columns: Feature columns (default: all except target)
            categorical_encoding: 'onehot', 'label', or 'none'
            scaling: 'standard', 'minmax', or 'none'
            test_size: Test set proportion
            random_state: Random seed

        Returns:
            X_train, X_test, y_train, y_test
        """
        # Select features
        if feature_columns is None:
            feature_columns = [c for c in self._data.columns if c != target_column]

        X = self._data[feature_columns].copy()
        y = self._data[target_column].copy()

        # Handle missing values
        X = X.fillna(X.median(numeric_only=True))
        for col in X.select_dtypes(include=["object", "category"]).columns:
            X[col] = X[col].fillna(X[col].mode()[0] if len(X[col].mode()) > 0 else "Unknown")

        # Encode categorical variables
        cat_columns = X.select_dtypes(include=["object", "category"]).columns.tolist()

        if categorical_encoding == "onehot" and cat_columns:
            encoder = OneHotEncoder(sparse_output=False, handle_unknown="ignore")
            encoded = encoder.fit_transform(X[cat_columns])
            encoded_df = pd.DataFrame(
                encoded,
                columns=encoder.get_feature_names_out(cat_columns),
                index=X.index
            )
            X = pd.concat([X.drop(columns=cat_columns), encoded_df], axis=1)
            self._encoders["onehot"] = encoder

        elif categorical_encoding == "label" and cat_columns:
            for col in cat_columns:
                le = LabelEncoder()
                X[col] = le.fit_transform(X[col].astype(str))
                self._encoders[col] = le

        # Encode target if categorical
        if y.dtype == "object" or y.dtype.name == "category":
            le = LabelEncoder()
            y = le.fit_transform(y)
            self._encoders["target"] = le

        self._feature_names = X.columns.tolist()

        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X.values, y, test_size=test_size, random_state=random_state
        )

        # Scale features
        if scaling == "standard":
            scaler = StandardScaler()
            X_train = scaler.fit_transform(X_train)
            X_test = scaler.transform(X_test)
            self._scalers["standard"] = scaler

        elif scaling == "minmax":
            scaler = MinMaxScaler()
            X_train = scaler.fit_transform(X_train)
            X_test = scaler.transform(X_test)
            self._scalers["minmax"] = scaler

        return X_train, X_test, y_train, y_test

    def train_classifier(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        model_type: str = "random_forest",
        **kwargs
    ) -> Any:
        """
        Train a classification model.

        Args:
            X_train: Training features
            y_train: Training labels
            model_type: Type of classifier
            **kwargs: Model hyperparameters

        Returns:
            Trained model
        """
        if model_type not in self.CLASSIFIERS:
            raise ValueError(f"Unknown classifier: {model_type}")

        model_class = self.CLASSIFIERS[model_type]

        # Set default parameters
        if model_type == "random_forest":
            kwargs.setdefault("n_estimators", 100)
            kwargs.setdefault("random_state", 42)
        elif model_type == "logistic_regression":
            kwargs.setdefault("random_state", 42)
            kwargs.setdefault("max_iter", 1000)
        elif model_type == "svm":
            kwargs.setdefault("probability", True)

        model = model_class(**kwargs)
        model.fit(X_train, y_train)
        self._models[model_type] = model

        return model

    def train_regressor(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        model_type: str = "random_forest",
        **kwargs
    ) -> Any:
        """
        Train a regression model.

        Args:
            X_train: Training features
            y_train: Training targets
            model_type: Type of regressor
            **kwargs: Model hyperparameters

        Returns:
            Trained model
        """
        if model_type not in self.REGRESSORS:
            raise ValueError(f"Unknown regressor: {model_type}")

        model_class = self.REGRESSORS[model_type]

        # Set default parameters
        if model_type in ["random_forest", "gradient_boosting"]:
            kwargs.setdefault("n_estimators", 100)
            kwargs.setdefault("random_state", 42)
        elif model_type in ["ridge", "lasso", "elastic_net"]:
            kwargs.setdefault("alpha", 1.0)

        model = model_class(**kwargs)
        model.fit(X_train, y_train)
        self._models[model_type] = model

        return model

    def evaluate_classifier(
        self,
        model: Any,
        X_test: np.ndarray,
        y_test: np.ndarray,
        model_name: str = "classifier"
    ) -> ModelMetrics:
        """
        Evaluate a classification model.

        Args:
            model: Trained model
            X_test: Test features
            y_test: Test labels
            model_name: Name for the model

        Returns:
            ModelMetrics with evaluation results
        """
        y_pred = model.predict(X_test)

        metrics = {
            "accuracy": accuracy_score(y_test, y_pred),
            "precision": precision_score(y_test, y_pred, average="weighted", zero_division=0),
            "recall": recall_score(y_test, y_pred, average="weighted", zero_division=0),
            "f1": f1_score(y_test, y_pred, average="weighted", zero_division=0),
        }

        # Add ROC-AUC for binary classification
        if len(np.unique(y_test)) == 2:
            if hasattr(model, "predict_proba"):
                y_prob = model.predict_proba(X_test)[:, 1]
                metrics["roc_auc"] = roc_auc_score(y_test, y_prob)

        # Get feature importance if available
        feature_importance = self._get_feature_importance(model)

        # Confusion matrix
        cm = confusion_matrix(y_test, y_pred).tolist()

        return ModelMetrics(
            model_name=model_name,
            task_type="classification",
            metrics=metrics,
            feature_importance=feature_importance,
            confusion_matrix=cm
        )

    def evaluate_regressor(
        self,
        model: Any,
        X_test: np.ndarray,
        y_test: np.ndarray,
        model_name: str = "regressor"
    ) -> ModelMetrics:
        """
        Evaluate a regression model.

        Args:
            model: Trained model
            X_test: Test features
            y_test: Test targets
            model_name: Name for the model

        Returns:
            ModelMetrics with evaluation results
        """
        y_pred = model.predict(X_test)

        metrics = {
            "mse": mean_squared_error(y_test, y_pred),
            "rmse": np.sqrt(mean_squared_error(y_test, y_pred)),
            "mae": mean_absolute_error(y_test, y_pred),
            "r2": r2_score(y_test, y_pred),
        }

        # Get feature importance if available
        feature_importance = self._get_feature_importance(model)

        return ModelMetrics(
            model_name=model_name,
            task_type="regression",
            metrics=metrics,
            feature_importance=feature_importance
        )

    def _get_feature_importance(self, model: Any) -> Optional[Dict[str, float]]:
        """Extract feature importance from model if available."""
        if hasattr(model, "feature_importances_"):
            importances = model.feature_importances_
        elif hasattr(model, "coef_"):
            importances = np.abs(model.coef_).flatten()
        else:
            return None

        if len(self._feature_names) == len(importances):
            return dict(zip(self._feature_names, importances.tolist()))
        return None

    def cross_validate(
        self,
        X: np.ndarray,
        y: np.ndarray,
        model: Any,
        cv: int = 5,
        scoring: str = "accuracy"
    ) -> Dict[str, Any]:
        """
        Perform cross-validation.

        Args:
            X: Features
            y: Target
            model: Model to evaluate
            cv: Number of folds
            scoring: Scoring metric

        Returns:
            Dictionary with CV results
        """
        scores = cross_val_score(model, X, y, cv=cv, scoring=scoring)

        return {
            "scoring": scoring,
            "cv_folds": cv,
            "mean_score": round(float(scores.mean()), 4),
            "std_score": round(float(scores.std()), 4),
            "fold_scores": [round(s, 4) for s in scores.tolist()],
            "ci_95": (
                round(float(scores.mean() - 1.96 * scores.std()), 4),
                round(float(scores.mean() + 1.96 * scores.std()), 4)
            )
        }

    def compare_models(
        self,
        X_train: np.ndarray,
        X_test: np.ndarray,
        y_train: np.ndarray,
        y_test: np.ndarray,
        task: str = "classification",
        models: Optional[List[str]] = None
    ) -> Dict[str, ModelMetrics]:
        """
        Compare multiple models on the same data.

        Args:
            X_train, X_test: Training and test features
            y_train, y_test: Training and test targets
            task: 'classification' or 'regression'
            models: List of model names to compare

        Returns:
            Dictionary of model metrics
        """
        if task == "classification":
            available = self.CLASSIFIERS
            train_fn = self.train_classifier
            eval_fn = self.evaluate_classifier
            default_models = ["logistic_regression", "decision_tree", "random_forest"]
        else:
            available = self.REGRESSORS
            train_fn = self.train_regressor
            eval_fn = self.evaluate_regressor
            default_models = ["linear_regression", "decision_tree", "random_forest"]

        models = models or default_models
        results = {}

        for model_name in models:
            if model_name not in available:
                continue

            try:
                model = train_fn(X_train, y_train, model_name)
                metrics = eval_fn(model, X_test, y_test, model_name)
                results[model_name] = metrics
            except Exception as e:
                results[model_name] = {"error": str(e)}

        return results

    def tune_hyperparameters(
        self,
        X: np.ndarray,
        y: np.ndarray,
        model_type: str,
        param_grid: Dict[str, List],
        task: str = "classification",
        cv: int = 5,
        scoring: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Perform hyperparameter tuning using grid search.

        Args:
            X: Features
            y: Target
            model_type: Type of model
            param_grid: Parameters to search
            task: 'classification' or 'regression'
            cv: Cross-validation folds
            scoring: Scoring metric

        Returns:
            Best parameters and scores
        """
        if task == "classification":
            model_class = self.CLASSIFIERS.get(model_type)
            scoring = scoring or "accuracy"
        else:
            model_class = self.REGRESSORS.get(model_type)
            scoring = scoring or "r2"

        if model_class is None:
            raise ValueError(f"Unknown model type: {model_type}")

        model = model_class()
        grid_search = GridSearchCV(
            model,
            param_grid,
            cv=cv,
            scoring=scoring,
            n_jobs=-1,
            return_train_score=True
        )
        grid_search.fit(X, y)

        return {
            "best_params": grid_search.best_params_,
            "best_score": round(grid_search.best_score_, 4),
            "cv_results": {
                "mean_test_score": [round(s, 4) for s in grid_search.cv_results_["mean_test_score"].tolist()],
                "std_test_score": [round(s, 4) for s in grid_search.cv_results_["std_test_score"].tolist()],
                "params": grid_search.cv_results_["params"]
            }
        }

    def predict(
        self,
        X: np.ndarray,
        model_type: str = "random_forest"
    ) -> np.ndarray:
        """
        Make predictions using a trained model.

        Args:
            X: Features to predict on
            model_type: Model to use

        Returns:
            Predictions array
        """
        if model_type not in self._models:
            raise ValueError(f"Model {model_type} not trained")

        model = self._models[model_type]

        # Apply scaling if was used during training
        for scaler in self._scalers.values():
            X = scaler.transform(X)

        return model.predict(X)
