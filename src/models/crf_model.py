"""
CRF Model for POS Tagging
==========================
Conditional Random Fields model using sklearn-crfsuite.
Includes hyperparameter tuning via RandomizedSearchCV.
"""

import numpy as np
from typing import List, Dict, Optional

import sklearn_crfsuite
from sklearn_crfsuite import metrics as crf_metrics
from sklearn.model_selection import RandomizedSearchCV
import scipy.stats


class CRFTagger:
    """
    CRF-based POS tagger wrapping sklearn-crfsuite.
    
    Supports:
    - Configurable hyperparameters (c1, c2, algorithm)
    - Hyperparameter tuning via RandomizedSearchCV
    - Feature importance analysis
    """

    def __init__(self, algorithm: str = "lbfgs", c1: float = 0.1,
                 c2: float = 0.1, max_iterations: int = 100,
                 all_possible_transitions: bool = True):
        """
        Initialize CRF tagger.
        
        Args:
            algorithm: Training algorithm ('lbfgs', 'l2sgd', 'ap', 'pa', 'arow')
            c1: L1 regularization coefficient
            c2: L2 regularization coefficient
            max_iterations: Maximum training iterations
            all_possible_transitions: Generate features for all possible transitions
        """
        self.crf = sklearn_crfsuite.CRF(
            algorithm=algorithm,
            c1=c1,
            c2=c2,
            max_iterations=max_iterations,
            all_possible_transitions=all_possible_transitions,
        )
        self.is_fitted = False
        self.best_params = {
            "algorithm": algorithm,
            "c1": c1,
            "c2": c2,
            "max_iterations": max_iterations,
        }

    def fit(self, X_train: List, y_train: List, verbose: bool = True):
        """
        Train the CRF model.
        
        Args:
            X_train: List of lists of feature dicts
            y_train: List of lists of tag strings
            verbose: Print training info
        """
        if verbose:
            print("Training CRF model...")
            print(f"  Training sentences: {len(X_train)}")
            print(f"  Params: c1={self.crf.c1}, c2={self.crf.c2}, "
                  f"algo={self.crf.algorithm}")

        self.crf.fit(X_train, y_train)
        self.is_fitted = True

        if verbose:
            labels = list(self.crf.classes_)
            print(f"  Learned labels: {labels}")

        return self

    def predict(self, X: List) -> List[List[str]]:
        """Predict POS tags for feature sequences."""
        if not self.is_fitted:
            raise RuntimeError("Model not fitted. Call fit() first.")
        return self.crf.predict(X)

    def evaluate(self, X_test: List, y_test: List,
                 verbose: bool = True) -> Dict:
        """
        Evaluate model on test data.
        
        Returns:
            Dictionary with metrics (accuracy, per-tag F1, etc.)
        """
        y_pred = self.predict(X_test)

        # Get labels excluding padding
        labels = list(self.crf.classes_)
        labels = [l for l in labels if l not in ("<PAD>", "O")]

        # Token-level accuracy
        correct = 0
        total = 0
        for pred_seq, true_seq in zip(y_pred, y_test):
            for p, t in zip(pred_seq, true_seq):
                if p == t:
                    correct += 1
                total += 1

        accuracy = correct / total if total > 0 else 0

        if verbose:
            print(f"\n{'='*60}")
            print("CRF Evaluation Results")
            print(f"{'='*60}")
            print(f"Token Accuracy: {accuracy:.4f}")
            print(f"\nPer-tag Report:")
            report = crf_metrics.flat_classification_report(
                y_test, y_pred, labels=labels, digits=4
            )
            print(report)

        return {
            "accuracy": accuracy,
            "y_pred": y_pred,
            "labels": labels,
        }

    def tune_hyperparameters(self, X_train: List, y_train: List,
                             n_iter: int = 30,
                             cv: int = 3,
                             verbose: bool = True) -> Dict:
        """
        Perform hyperparameter tuning using RandomizedSearchCV.
        
        Args:
            X_train: Training features
            y_train: Training labels
            n_iter: Number of parameter settings sampled
            cv: Number of cross-validation folds
            verbose: Print results
            
        Returns:
            Best parameters found
        """
        if verbose:
            print("Starting CRF hyperparameter tuning...")
            print(f"  n_iter={n_iter}, cv={cv}")

        # Define search space
        params_space = {
            "c1": scipy.stats.expon(scale=0.5),
            "c2": scipy.stats.expon(scale=0.05),
        }

        # Base CRF for search
        crf_search = sklearn_crfsuite.CRF(
            algorithm="lbfgs",
            max_iterations=100,
            all_possible_transitions=True,
        )

        # Get labels for scoring
        labels = sorted(set(tag for sent in y_train for tag in sent))
        labels = [l for l in labels if l not in ("<PAD>",)]

        # Use f1 scorer
        f1_scorer = crf_metrics.make_scorer(
            crf_metrics.flat_f1_score,
            average="weighted",
            labels=labels,
        )

        rs = RandomizedSearchCV(
            crf_search,
            params_space,
            cv=cv,
            verbose=1 if verbose else 0,
            n_iter=n_iter,
            scoring=f1_scorer,
            n_jobs=-1,
        )

        rs.fit(X_train, y_train)

        self.best_params = rs.best_params_
        self.crf = rs.best_estimator_
        self.is_fitted = True

        if verbose:
            print(f"\nBest parameters: {rs.best_params_}")
            print(f"Best CV score: {rs.best_score_:.4f}")

        return {
            "best_params": rs.best_params_,
            "best_score": rs.best_score_,
        }

    def get_top_features(self, n: int = 20) -> Dict:
        """Get the most informative features for each label."""
        if not self.is_fitted:
            raise RuntimeError("Model not fitted.")

        top_features = {}
        for label in self.crf.classes_:
            if label in ("<PAD>",):
                continue

            state_features = self.crf.state_features_
            features_for_label = {
                attr: weight
                for (attr, lab), weight in state_features.items()
                if lab == label
            }

            # Sort by absolute weight
            sorted_features = sorted(
                features_for_label.items(),
                key=lambda x: abs(x[1]),
                reverse=True
            )[:n]

            top_features[label] = sorted_features

        return top_features

    def get_params(self) -> Dict:
        """Return model parameters for documentation."""
        return {
            "model": "CRF",
            "algorithm": self.crf.algorithm,
            "c1": self.crf.c1,
            "c2": self.crf.c2,
            "max_iterations": self.crf.max_iterations,
            "best_params": self.best_params,
        }
