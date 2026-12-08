"""Two-stage online adaptive-depth execution without access to future scores.

The caller supplies a scorer bound to this query's original instruction,
reference image and pointwise verifier. Only the requested candidate identities
are passed to it. This wrapper itself has no relevance labels or complete
fifty-candidate score cache. No runtime advantage is implied by its logical
judgment accounting; actual end-to-end runtime has not been measured here.
"""
from __future__ import annotations

import math
import json
from pathlib import Path
from typing import Callable, Sequence

import numpy as np

from adaptive_depth_features import FEATURE_NAMES, build_features, finite_vector
from adaptive_depth_router import RidgeDepthModel, choose_actions, global_ranking


def load_depth_controller(final_model_path: str | Path) -> tuple[RidgeDepthModel | None, float]:
    """Load the evaluator's final-model artifact for actual callback inference.

    Only serialized model parameters and its selected price are consumed. The
    selection's search diagnostics and training component identities are not
    passed into prediction. A serialized fallback50 returns ``(None, 0.0)``.
    """
    payload = json.loads(Path(final_model_path).read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or not isinstance(payload.get("selection"), dict):
        raise ValueError("Final controller requires an evaluator selection object")
    choice = payload["selection"].get("selected_router")
    if (not isinstance(choice, dict) or not {"mode", "alpha", "price"} <= choice.keys()
            or choice.get("mode") not in ("ridge", "fallback50") or "model" not in payload):
        raise ValueError("Selected controller mode must be ridge or fallback50")
    stored = payload.get("model")
    if choice["mode"] == "fallback50":
        if stored is not None or choice.get("alpha") is not None or choice.get("price") is not None:
            raise ValueError("A fallback50 artifact cannot contain a fitted model, alpha or price")
        return None, 0.0
    if not isinstance(stored, dict) or stored.get("feature_names") != list(FEATURE_NAMES):
        raise ValueError("Serialized ridge feature names or order differ from the frozen schema")

    def scalar(value, name: str, strictly_positive: bool) -> float:
        if (isinstance(value, bool) or not isinstance(value, (int, float))
                or not math.isfinite(value) or value < 0
                or (strictly_positive and value == 0)):
            raise ValueError(f"Serialized {name} must be finite and "
                             + ("strictly positive" if strictly_positive else "nonnegative"))
        return float(value)

    def array(name: str, shape: tuple[int, ...]) -> np.ndarray:
        try:
            values = np.asarray(stored.get(name), dtype=object)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Serialized {name} has malformed dimensions") from exc
        if values.shape != shape:
            raise ValueError(f"Serialized {name} must have dimensions {shape}")
        if any(isinstance(value, bool) or not isinstance(value, (int, float))
               or not math.isfinite(value) for value in values.flat):
            raise ValueError(f"Serialized {name} must contain finite numeric values")
        return np.asarray(values, dtype=float)

    alpha = scalar(stored.get("alpha"), "ridge alpha", True)
    selected_alpha = scalar(choice.get("alpha"), "selected alpha", True)
    if alpha != selected_alpha:
        raise ValueError("Selected alpha differs from the serialized ridge alpha")
    price = scalar(choice.get("price"), "price", False)
    center = array("center", (len(FEATURE_NAMES),))
    scale = array("scale", (len(FEATURE_NAMES),))
    intercept = array("intercept", (3,))
    coefficients = array("coefficients", (len(FEATURE_NAMES), 3))
    if np.any(scale <= 0):
        raise ValueError("Serialized feature scales must be strictly positive")
    if stored.get("targets") != ["ap30_minus_ap20", "ap40_minus_ap20", "ap50_minus_ap20"]:
        raise ValueError("Serialized ridge target order differs from the depth action order")
    model = RidgeDepthModel(FEATURE_NAMES, alpha, center, scale, intercept, coefficients)
    return model, price


def verify_adaptive_depth(candidate_ids: Sequence[str],
                          retrieval_scores: Sequence[float],
                          scorer: Callable[[list[str]], Sequence[float]],
                          model: RidgeDepthModel | None = None,
                          price: float = 0.0) -> dict:
    """Verify twenty candidates, choose K, verify only the needed remaining IDs.

    ``model=None`` executes the explicitly specified K50 fallback. A learned
    model receives one ordered twelve-feature row, all computed before any
    expanded-prefix scoring. Scores and rankings in the return value contain
    exactly the selected K candidates. Equal supports retain retrieval order.
    """
    ids = list(candidate_ids)
    if (len(ids) != 50 or any(not isinstance(cid, str) or not cid for cid in ids)
            or len(set(ids)) != 50):
        raise ValueError("Need exactly fifty unique, nonempty candidate identities")
    retrieval = finite_vector(retrieval_scores, 50, "retrieval top50")
    if any(left < right for left, right in zip(retrieval, retrieval[1:])):
        raise ValueError("Retrieval top50 cosines must be in descending order")
    if not callable(scorer):
        raise ValueError("A callable pointwise scorer is required")
    if (isinstance(price, bool) or not isinstance(price, (int, float))
            or not math.isfinite(price) or price < 0):
        raise ValueError("Price must be finite and nonnegative")
    if model is not None:
        if tuple(getattr(model, "feature_names", ())) != FEATURE_NAMES:
            raise ValueError("The model's feature contract differs from the twelve-feature schema")
        if not callable(getattr(model, "predict_deltas", None)):
            raise ValueError("The model must predict action deltas from feature rows")

    # A new list protects the immutable local identity order from a callback
    # that modifies its request. No later-candidate score exists in this scope.
    first_scores = finite_vector(list(scorer(ids[:20])), 20, "first20 p0", probability=True)
    features = build_features(retrieval, first_scores)
    if model is None:
        depth = 50
    else:
        feature_row = [features[name] for name in FEATURE_NAMES]
        selected = choose_actions(model.predict_deltas([feature_row]), price)
        if len(selected) != 1:
            raise ValueError("One input query requires exactly one predicted action")
        depth = selected[0]
    scores = first_scores.copy()
    if depth > 20:
        additional = finite_vector(list(scorer(ids[20:depth])), depth - 20,
                                   "additional p0", probability=True)
        scores.extend(additional)
    ranking = global_ranking(ids, scores, depth)
    return {
        "depth": depth,
        "ranking": ranking,
        "scores": scores,
        "feature_names": list(FEATURE_NAMES),
        "feature_values": [features[name] for name in FEATURE_NAMES],
        "features": features,
        "logical_judgments": depth,
        "image_presentations": 2 * depth,
        "scoring_callback_calls": 1 + int(depth > 20),
        "runtime_measured": False,
    }
