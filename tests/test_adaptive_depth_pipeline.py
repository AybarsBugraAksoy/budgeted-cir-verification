"""Synthetic callback checks for the actual two-stage execution boundary."""
from __future__ import annotations

import math
import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from adaptive_depth_features import FEATURE_NAMES, build_features
from adaptive_depth_pipeline import load_depth_controller, verify_adaptive_depth
from adaptive_depth_router import RidgeDepthModel


def candidates() -> list[str]:
    return [f"candidate_{index:02d}" for index in range(50)]


def retrieval() -> list[float]:
    return [1 - index / 100 for index in range(50)]


class PredictionOnlyModel:
    """Explicit synthetic decision stub; it never fits or reads any labels."""
    feature_names = FEATURE_NAMES

    def __init__(self, depth: int, callback_calls: list[list[str]]):
        self.depth = depth
        self.callback_calls = callback_calls
        self.seen_rows = []

    def predict_deltas(self, rows):
        if self.callback_calls != [candidates()[:20]]:
            raise AssertionError("Prediction must precede any later-candidate scoring")
        self.seen_rows.extend(rows)
        values = [0.0, -1.0, -1.0, -1.0]
        if self.depth > 20:
            values[(20, 30, 40, 50).index(self.depth)] = 1.0
        return [values]


class AdaptiveDepthPipelineTests(unittest.TestCase):
    def test_each_depth_requests_twenty_then_exact_remaining_once(self):
        ids = candidates()
        for depth in (20, 30, 40, 50):
            with self.subTest(depth=depth):
                calls = []

                def scorer(request):
                    calls.append(request.copy())
                    return [0.2] * len(request)

                model = PredictionOnlyModel(depth, calls)
                result = verify_adaptive_depth(ids, retrieval(), scorer, model, 0.0)
                expected_calls = [ids[:20]] + ([ids[20:depth]] if depth > 20 else [])
                self.assertEqual(calls, expected_calls)
                self.assertEqual(result["depth"], depth)
                self.assertEqual(result["ranking"], ids[:depth])
                self.assertEqual(result["scores"], [0.2] * depth)
                self.assertEqual(result["logical_judgments"], depth)
                self.assertEqual(result["image_presentations"], 2 * depth)
                self.assertEqual(result["scoring_callback_calls"], len(expected_calls))
                self.assertFalse(result["runtime_measured"])
                features = build_features(retrieval(), [0.2] * 20)
                self.assertEqual(model.seen_rows, [[features[name] for name in FEATURE_NAMES]])

    def test_global_expansion_can_promote_a_later_candidate_to_first(self):
        ids = candidates()
        calls = []

        def scorer(request):
            calls.append(request.copy())
            return [0.99 if cid == ids[29] else 0.3 for cid in request]

        result = verify_adaptive_depth(ids, retrieval(), scorer,
                                       PredictionOnlyModel(30, calls), 0.0)
        self.assertEqual(result["ranking"], [ids[29]] + ids[:29])
        self.assertEqual(result["features"]["p0_max"], 0.3)
        self.assertNotIn(ids[30], result["ranking"])

    def test_missing_model_falls_back_to_fifty_even_at_large_price(self):
        ids = candidates()
        calls = []

        def scorer(request):
            calls.append(request.copy())
            return [0.4] * len(request)

        result = verify_adaptive_depth(ids, retrieval(), scorer, None, 100.0)
        self.assertEqual(result["depth"], 50)
        self.assertEqual(calls, [ids[:20], ids[20:50]])

    def test_price_affects_the_decision_using_only_first_stage_features(self):
        ids, calls = candidates(), []

        def scorer(request):
            calls.append(request.copy())
            return [0.6] * len(request)

        # At price2, the predicted unit gain for K50 is below its cost2.
        result = verify_adaptive_depth(ids, retrieval(), scorer,
                                       PredictionOnlyModel(50, calls), 2.0)
        self.assertEqual(result["depth"], 20)
        self.assertEqual(calls, [ids[:20]])

    def test_invalid_initial_inputs_fail_before_any_scorer_call(self):
        calls = []

        def scorer(request):
            calls.append(request)
            raise AssertionError("Invalid input must not invoke an expensive scorer")

        invalid_ids = [candidates()[:-1], candidates() + ["extra"],
                       candidates()[:49] + [candidates()[0]],
                       candidates()[:49] + [""], candidates()[:49] + [None]]
        for ids in invalid_ids:
            with self.assertRaises(ValueError):
                verify_adaptive_depth(ids, retrieval(), scorer)
        invalid_cosines = [retrieval()[:-1], retrieval() + [0.0],
                           [math.nan] + retrieval()[1:], [True] + retrieval()[1:],
                           list(reversed(retrieval()))]
        for cosine in invalid_cosines:
            with self.assertRaises(ValueError):
                verify_adaptive_depth(candidates(), cosine, scorer)
        for price in (-0.1, math.nan, math.inf, True, "0.1"):
            with self.assertRaises(ValueError):
                verify_adaptive_depth(candidates(), retrieval(), scorer, None, price)
        self.assertEqual(calls, [])

    def test_wrong_model_feature_contract_fails_before_scorer_call(self):
        calls = []
        model = PredictionOnlyModel(30, calls)
        model.feature_names = tuple(reversed(FEATURE_NAMES))
        with self.assertRaises(ValueError):
            verify_adaptive_depth(candidates(), retrieval(), lambda ids: calls.append(ids), model)
        self.assertEqual(calls, [])

    def test_invalid_first_stage_scores_stop_before_prediction_and_expansion(self):
        for invalid in ([0.5] * 19, [0.5] * 21,
                        [math.nan] + [0.5] * 19, [1.1] + [0.5] * 19):
            calls = []

            def scorer(request):
                calls.append(request.copy())
                return invalid

            model = PredictionOnlyModel(50, calls)
            with self.assertRaises(ValueError):
                verify_adaptive_depth(candidates(), retrieval(), scorer, model)
            self.assertEqual(calls, [candidates()[:20]])
            self.assertEqual(model.seen_rows, [])

    def test_invalid_extra_stage_score_length_or_support_is_rejected(self):
        for invalid in ([0.5] * 9, [0.5] * 11,
                        [math.inf] + [0.5] * 9, [-0.1] + [0.5] * 9):
            calls = []

            def scorer(request):
                calls.append(request.copy())
                return [0.5] * 20 if len(calls) == 1 else invalid

            with self.assertRaises(ValueError):
                verify_adaptive_depth(candidates(), retrieval(), scorer,
                                       PredictionOnlyModel(30, calls))
            self.assertEqual(calls, [candidates()[:20], candidates()[20:30]])

    def test_callback_request_mutation_cannot_change_local_candidate_order(self):
        ids, calls = candidates(), []

        def scorer(request):
            calls.append(request.copy())
            count = len(request)
            request.reverse()
            return [0.5] * count

        result = verify_adaptive_depth(ids, retrieval(), scorer,
                                       PredictionOnlyModel(30, calls))
        self.assertEqual(result["ranking"], ids[:30])
        self.assertEqual(ids, candidates())


class AdaptiveDepthControllerLoaderTests(unittest.TestCase):
    def fixture(self) -> tuple[dict, RidgeDepthModel]:
        # Parameters are explicit synthetic constants, not a fitted outcome.
        model = RidgeDepthModel(FEATURE_NAMES, 1.0, np.zeros(12), np.ones(12),
                                np.array([0.01, 0.02, 0.03]), np.zeros((12, 3)))
        payload = {
            "selection": {"selected_router": {"mode": "ridge", "alpha": 1.0, "price": 0.005}},
            "model": model.to_dict(),
            "train_components": ["synthetic_only"],
        }
        return payload, model

    def load_fixture(self, payload: dict):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "synthetic_final_model.json"
            path.write_text(json.dumps(payload), encoding="utf-8")
            return load_depth_controller(path)

    def test_serialized_ridge_reconstructs_predictions_and_drives_online_wrapper(self):
        payload, original = self.fixture()
        loaded, price = self.load_fixture(payload)
        self.assertIsInstance(loaded, RidgeDepthModel)
        self.assertEqual(price, 0.005)
        feature_row = [[build_features(retrieval(), [0.5] * 20)[name] for name in FEATURE_NAMES]]
        np.testing.assert_array_equal(loaded.predict_deltas(feature_row), original.predict_deltas(feature_row))
        calls = []

        def scorer(request):
            calls.append(request.copy())
            return [0.5] * len(request)

        result = verify_adaptive_depth(candidates(), retrieval(), scorer, loaded, price)
        self.assertEqual(result["depth"], 50)
        self.assertEqual(calls, [candidates()[:20], candidates()[20:]])

    def test_serialized_fallback_returns_none_and_zero_price(self):
        payload = {"selection": {"selected_router": {"mode": "fallback50", "alpha": None, "price": None}},
                   "model": None}
        self.assertEqual(self.load_fixture(payload), (None, 0.0))

    def test_malformed_schema_mode_feature_order_and_alpha_mismatch_are_rejected(self):
        payload, _ = self.fixture()
        malformed = [{}, {"selection": []}, {"selection": {"selected_router": {"mode": "unknown"}}},
                     {"selection": {"selected_router": {"mode": "fallback50"}}, "model": None},
                     {"selection": {"selected_router": {"mode": "fallback50", "alpha": None, "price": None}}}]
        for field, value in (("feature_names", list(reversed(FEATURE_NAMES))),
                             ("targets", ["ap50_minus_ap20", "ap40_minus_ap20", "ap30_minus_ap20"]),
                             ("alpha", 2.0)):
            changed = copy.deepcopy(payload)
            changed["model"][field] = value
            malformed.append(changed)
        for changed in malformed:
            with self.assertRaises(ValueError):
                self.load_fixture(changed)

    def test_rejects_malformed_dimensions_nonfinite_values_and_nonpositive_scales(self):
        payload, _ = self.fixture()
        corruptions = [
            ("center", [0.0] * 11), ("scale", [1.0] * 13),
            ("intercept", [0.0, 0.0]), ("coefficients", [[0.0] * 12] * 3),
            ("center", [math.nan] + [0.0] * 11),
            ("scale", [0.0] + [1.0] * 11), ("scale", [-1.0] + [1.0] * 11),
            ("scale", [math.inf] + [1.0] * 11),
            ("center", [True] + [0.0] * 11), ("intercept", ["0.1", 0.0, 0.0]),
            ("coefficients", [[0.0, 0.0, math.inf]] + [[0.0] * 3] * 11),
        ]
        for field, value in corruptions:
            changed = copy.deepcopy(payload)
            changed["model"][field] = value
            with self.subTest(field=field, value=str(value)[:40]), self.assertRaises(ValueError):
                self.load_fixture(changed)

    def test_rejects_invalid_selected_alpha_price_and_inconsistent_fallback(self):
        payload, _ = self.fixture()
        for field, values in (("alpha", (0, -1, math.nan, math.inf, True, "1.0")),
                              ("price", (-0.1, math.nan, math.inf, True, "0.1"))):
            for value in values:
                changed = copy.deepcopy(payload)
                changed["selection"]["selected_router"][field] = value
                with self.assertRaises(ValueError):
                    self.load_fixture(changed)
        for key, value in (("model", payload["model"]), ("alpha", 1.0), ("price", 0.0)):
            changed = {"selection": {"selected_router": {"mode": "fallback50", "alpha": None, "price": None}},
                       "model": None}
            if key == "model":
                changed[key] = value
            else:
                changed["selection"]["selected_router"][key] = value
            with self.assertRaises(ValueError):
                self.load_fixture(changed)


if __name__ == "__main__":
    unittest.main()
