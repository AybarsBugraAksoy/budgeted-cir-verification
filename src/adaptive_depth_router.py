"""Small, explicit adaptive-depth controller.

Inference consumes a numeric feature vector only.  Candidate relevance and the
scores of unverified candidates are deliberately outside this module's API.
Training targets are observed AP differences on training components, not model
probabilities or relevance labels available at deployment.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import math
from typing import Sequence

import numpy as np


ACTIONS = (20, 30, 40, 50)
NUMERIC_TOLERANCE = 1e-12


def _matrix(values, name: str) -> np.ndarray:
    result = np.asarray(values, dtype=float)
    if result.ndim != 2 or not len(result) or not result.shape[1] or not np.isfinite(result).all():
        raise ValueError(f"{name} must be a nonempty finite numeric matrix")
    return result


def component_folds(component_ids: Sequence[str], n_folds: int, salt: str) -> list[list[str]]:
    """Balanced, outcome-independent folds; every component stays intact."""
    unique = sorted(set(component_ids))
    if not unique or len(unique) < n_folds or n_folds < 2 or any(not isinstance(c, str) or not c for c in unique):
        raise ValueError("Need at least two folds and one valid component per fold")
    ordered = sorted(unique, key=lambda c: (hashlib.sha256(f"{salt}:{c}".encode("utf-8")).hexdigest(), c))
    return [sorted(ordered[i::n_folds]) for i in range(n_folds)]


@dataclass(frozen=True)
class RidgeDepthModel:
    feature_names: tuple[str, ...]
    alpha: float
    center: np.ndarray
    scale: np.ndarray
    intercept: np.ndarray
    coefficients: np.ndarray

    def predict_deltas(self, features) -> np.ndarray:
        values = _matrix(features, "Inference features")
        if values.shape[1] != len(self.feature_names):
            raise ValueError("Feature count or order changed")
        result = np.zeros((len(values), len(ACTIONS)), dtype=float)
        result[:, 1:] = ((values - self.center) / self.scale) @ self.coefficients + self.intercept
        if not np.isfinite(result).all():
            raise ValueError("Nonfinite ridge prediction")
        return result

    def to_dict(self) -> dict:
        return {
            "feature_names": list(self.feature_names), "alpha": self.alpha,
            "center": self.center.tolist(), "scale": self.scale.tolist(),
            "intercept": self.intercept.tolist(), "coefficients": self.coefficients.tolist(),
            "targets": [f"ap{depth}_minus_ap20" for depth in ACTIONS[1:]],
            "objective": "mean squared error plus alpha times coefficient squared norm; unpenalized intercept",
        }


def fit_ridge(features, target_deltas, feature_names: Sequence[str], alpha: float) -> RidgeDepthModel:
    """Fit three action-gain regressions with statistics learned on train rows."""
    x = _matrix(features, "Training features")
    y = _matrix(target_deltas, "Training deltas")
    if x.shape[0] != y.shape[0] or y.shape[1] != 3 or x.shape[1] != len(feature_names):
        raise ValueError("Training feature, target and name dimensions disagree")
    if len(set(feature_names)) != len(feature_names) or any(not isinstance(n, str) or not n for n in feature_names):
        raise ValueError("Feature names must be distinct nonempty strings")
    if isinstance(alpha, bool) or not math.isfinite(alpha) or alpha <= 0:
        raise ValueError("Ridge alpha must be strictly positive")
    center = x.mean(axis=0)
    scale = x.std(axis=0, ddof=0)
    scale[scale < 1e-12] = 1.0
    z = (x - center) / scale
    intercept = y.mean(axis=0)
    coefficients = np.linalg.solve(z.T @ z + len(z) * alpha * np.eye(z.shape[1]), z.T @ (y - intercept))
    return RidgeDepthModel(tuple(feature_names), float(alpha), center, scale, intercept, coefficients)


def choose_actions(predicted_deltas, cost_penalty: float) -> list[int]:
    """Maximize predicted AP gain minus normalized extra-check cost.

    The penalty is the AP cost of all 30 possible additional checks.  Numerical
    ties within 1e-12 use the smaller depth.  The K20 prediction is exactly zero.
    """
    predictions = _matrix(predicted_deltas, "Action predictions")
    if predictions.shape[1] != len(ACTIONS) or np.any(predictions[:, 0] != 0):
        raise ValueError("Need four actions with K20 predicted delta fixed to zero")
    if isinstance(cost_penalty, bool) or not math.isfinite(cost_penalty) or cost_penalty < 0:
        raise ValueError("Cost penalty must be finite and nonnegative")
    utilities = predictions - cost_penalty * (np.asarray(ACTIONS) - 20) / 30
    result = []
    for utility in utilities:
        best = float(np.max(utility))
        result.append(next(depth for depth, value in zip(ACTIONS, utility) if value >= best - NUMERIC_TOLERANCE))
    return result


def global_ranking(candidate_ids: Sequence[str], original_scores: Sequence[float], depth: int) -> list[str]:
    """Score all candidates in the selected retrieval prefix, then rank freely."""
    if depth not in ACTIONS or len(candidate_ids) < depth or len(original_scores) < depth:
        raise ValueError("Incomplete candidate prefix or unsupported depth")
    ids = list(candidate_ids[:depth]); scores = list(original_scores[:depth])
    if len(set(ids)) != depth or any(isinstance(s, bool) or not isinstance(s, (float, int)) or not math.isfinite(s) or not 0 <= s <= 1 for s in scores):
        raise ValueError("Candidate identities or original pointwise scores invalid")
    return [ids[i] for i in sorted(range(depth), key=lambda i: (-scores[i], i))]
