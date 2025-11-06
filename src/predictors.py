"""
Predictor models for estimating LLM performance.
"""

import logging
from typing import Dict, Any, Tuple
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    roc_auc_score,
    precision_recall_fscore_support
)

try:
    import xgboost as xgb
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False
    logging.warning("XGBoost not available. Install with: pip install xgboost")

logger = logging.getLogger(__name__)


class BasePredictor:
    """Base class for predictors."""

    def __init__(self, random_state: int = 42):
        self.random_state = random_state
        self.model = None

    def fit(self, X_train: np.ndarray, y_train: np.ndarray):
        """Train the predictor."""
        raise NotImplementedError

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict binary labels."""
        return self.model.predict(X)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Predict probability of positive class."""
        return self.model.predict_proba(X)[:, 1]

    def evaluate(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_test: np.ndarray,
        y_test: np.ndarray
    ) -> Dict[str, Any]:
        """
        Evaluate the predictor on train and test sets.

        Returns:
            Dictionary containing metrics
        """
        # Train predictions
        y_train_pred = self.predict(X_train)
        y_train_proba = self.predict_proba(X_train)

        # Test predictions
        y_test_pred = self.predict(X_test)
        y_test_proba = self.predict_proba(X_test)

        # Calculate metrics
        results = {
            'train': {
                'accuracy': float(accuracy_score(y_train, y_train_pred)),
                'roc_auc': float(roc_auc_score(y_train, y_train_proba)),
            },
            'test': {
                'accuracy': float(accuracy_score(y_test, y_test_pred)),
                'roc_auc': float(roc_auc_score(y_test, y_test_proba)),
            }
        }

        # Detailed test metrics
        precision, recall, f1, _ = precision_recall_fscore_support(
            y_test, y_test_pred, average='binary'
        )

        results['test']['precision'] = float(precision)
        results['test']['recall'] = float(recall)
        results['test']['f1'] = float(f1)

        # Classification report
        report = classification_report(
            y_test, y_test_pred,
            target_names=['Incorrect', 'Correct'],
            output_dict=True
        )
        results['test']['classification_report'] = report

        return results


class LogisticRegressionPredictor(BasePredictor):
    """Logistic Regression predictor."""

    def __init__(self, max_iter: int = 1000, solver: str = "lbfgs",
                 C: float = 1.0, random_state: int = 42):
        super().__init__(random_state)
        self.max_iter = max_iter
        self.solver = solver
        self.C = C

        logger.info(f"Initializing Logistic Regression (C={C}, solver={solver})")

        self.model = LogisticRegression(
            max_iter=max_iter,
            solver=solver,
            C=C,
            random_state=random_state
        )

    def fit(self, X_train: np.ndarray, y_train: np.ndarray):
        """Train the logistic regression model."""
        logger.info("Training Logistic Regression...")
        self.model.fit(X_train, y_train)
        logger.info("Training complete")


class XGBoostPredictor(BasePredictor):
    """XGBoost predictor."""

    def __init__(
        self,
        n_estimators: int = 100,
        max_depth: int = 6,
        learning_rate: float = 0.1,
        subsample: float = 0.8,
        colsample_bytree: float = 0.8,
        random_state: int = 42
    ):
        super().__init__(random_state)

        if not XGBOOST_AVAILABLE:
            raise ImportError("XGBoost is not installed. Install with: pip install xgboost")

        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.learning_rate = learning_rate
        self.subsample = subsample
        self.colsample_bytree = colsample_bytree

        logger.info(
            f"Initializing XGBoost (n_estimators={n_estimators}, "
            f"max_depth={max_depth}, lr={learning_rate})"
        )

        self.model = xgb.XGBClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            learning_rate=learning_rate,
            subsample=subsample,
            colsample_bytree=colsample_bytree,
            random_state=random_state,
            eval_metric='logloss'
        )

    def fit(self, X_train: np.ndarray, y_train: np.ndarray):
        """Train the XGBoost model."""
        logger.info("Training XGBoost...")
        self.model.fit(X_train, y_train)
        logger.info("Training complete")


def create_predictor(predictor_type: str, config: Dict[str, Any]) -> BasePredictor:
    """
    Factory function to create a predictor based on type.

    Args:
        predictor_type: Type of predictor ("logistic_regression" or "xgboost")
        config: Configuration dictionary for the predictor

    Returns:
        Predictor instance
    """
    if predictor_type == "logistic_regression":
        params = config.get("logistic_regression", {})
        return LogisticRegressionPredictor(**params)

    elif predictor_type == "xgboost":
        params = config.get("xgboost", {})
        return XGBoostPredictor(**params)

    else:
        raise ValueError(
            f"Unknown predictor type: {predictor_type}. "
            f"Must be 'logistic_regression' or 'xgboost'"
        )
