"""Synthetic correctness and leakage-boundary tests for cached depth replay."""
from __future__ import annotations

import copy
import math
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from adaptive_depth_features import ACTIONS, FEATURE_NAMES, build_features
from prepare_adaptive_depth import build_row, static_action


def retrieval() -> list[float]:
    return [1 - i / 100 for i in range(50)]


def synthetic_row() -> tuple[dict, list[str], list[float]]:
    candidates = [f"candidate_{i:02d}" for i in range(50)]
    scores = [0.95 - i * 0.01 for i in range(50)]
    metadata = {
        "query_id": "example",
        "intent_id": "family",
        "component_id": "component",
        "reference_group": "component",
        "reference_signature": "reference",
        "instruction": "Make the shoe red",
        "candidate_ids": candidates.copy(),
        "retrieval_scores": retrieval(),
        "positives": [candidates[0], candidates[10], "outside_pool_positive"],
        "negatives": [candidates[1], candidates[30]],
    }
    return metadata, candidates, scores


class AdaptiveDepthFeatureTests(unittest.TestCase):
    def test_fixed_contract_and_constant_p0(self):
        features = build_features(retrieval(), [0.5] * 20)
        self.assertEqual(tuple(features), FEATURE_NAMES)
        self.assertEqual(len(features), 12)
        self.assertEqual(ACTIONS, (20, 30, 40, 50))
        self.assertEqual(features["p0_mean"], 0.5)
        self.assertEqual(features["p0_std"], 0.0)
        self.assertEqual(features["p0_fraction_ge_0_5"], 1.0)
        self.assertAlmostEqual(features["p0_binary_entropy_mean"], math.log(2))
        self.assertEqual(features["p0_gap_rank10_rank11"], 0.0)
        self.assertEqual(features["p0_gap_rank1_rank2"], 0.0)
        self.assertEqual(features["p0_retrieval_rank_correlation"], 1.0)

    def test_population_std_rank_gaps_and_cosine_positions(self):
        p0 = [i / 20 for i in range(20)]
        features = build_features(retrieval(), p0)
        self.assertAlmostEqual(features["p0_mean"], 0.475)
        self.assertAlmostEqual(features["p0_std"], math.sqrt(0.083125))
        self.assertAlmostEqual(features["p0_max"], 0.95)
        self.assertAlmostEqual(features["p0_sorted_rank10"], 0.5)
        self.assertAlmostEqual(features["p0_gap_rank10_rank11"], 0.05)
        self.assertAlmostEqual(features["p0_gap_rank1_rank2"], 0.05)
        self.assertAlmostEqual(features["retrieval_gap20_21"], 0.01)
        self.assertAlmostEqual(features["retrieval_gap20_50"], 0.30)
        self.assertAlmostEqual(features["retrieval_gap1_20"], 0.19)
        self.assertEqual(features["p0_retrieval_rank_correlation"], -1.0)

    def test_entropy_clips_endpoints_without_changing_other_features(self):
        features = build_features(retrieval(), [0.0] * 10 + [1.0] * 10)
        epsilon = 1e-12
        entropy_zero = -epsilon * math.log(epsilon) - (1 - epsilon) * math.log(1 - epsilon)
        clipped_one = 1 - epsilon
        entropy_one = (-clipped_one * math.log(clipped_one)
                       - (1 - clipped_one) * math.log(1 - clipped_one))
        self.assertAlmostEqual(features["p0_binary_entropy_mean"],
                               (entropy_zero + entropy_one) / 2, places=25)
        self.assertEqual(features["p0_max"], 1.0)
        self.assertEqual(features["p0_std"], 0.5)
        self.assertEqual(features["p0_gap_rank10_rank11"], 1.0)
        self.assertEqual(features["p0_fraction_ge_0_5"], 0.5)

    def test_rank_ties_retain_original_retrieval_indices(self):
        scores = [0.4] * 20
        scores[1] = 0.8
        feature = build_features(retrieval(), scores)["p0_retrieval_rank_correlation"]
        # Swap verifier ranks of the first two retrieval candidates only.
        expected = 1 - 6 * 2 / (20 * (20 * 20 - 1))
        self.assertAlmostEqual(feature, expected)

    def test_rejects_post20_scores_and_wrong_retrieval_lengths(self):
        for p0 in ([0.2] * 19, [0.2] * 21, [0.2] * 50):
            with self.assertRaises(ValueError):
                build_features(retrieval(), p0)
        for count in (49, 51, 100):
            with self.assertRaises(ValueError):
                build_features([1 - i / 1000 for i in range(count)], [0.2] * 20)

    def test_rejects_nonfinite_probability_and_unsorted_retrieval(self):
        for invalid in (float("nan"), float("inf"), -0.1, 1.1, True, "0.1"):
            p0 = [0.2] * 20
            p0[0] = invalid
            with self.assertRaises(ValueError):
                build_features(retrieval(), p0)
        for invalid in (float("nan"), float("inf"), True, "0.1"):
            cosine = retrieval()
            cosine[0] = invalid
            with self.assertRaises(ValueError):
                build_features(cosine, [0.2] * 20)
        cosine = retrieval()
        cosine[10], cosine[11] = cosine[11], cosine[10]
        with self.assertRaises(ValueError):
            build_features(cosine, [0.2] * 20)

    def test_labels_post20_verification_and_text_cannot_change_features(self):
        metadata, candidates, scores = synthetic_row()
        original = build_row(metadata, candidates, scores, "development")
        changed_metadata = copy.deepcopy(metadata)
        changed_metadata["positives"] = [candidates[40]]
        changed_metadata["negatives"] = [candidates[41]]
        changed_metadata["instruction"] = "A completely different native wording"
        changed_scores = scores[:20] + [1.0] * 30
        changed = build_row(changed_metadata, candidates, changed_scores, "development")
        self.assertEqual(original["features"], changed["features"])
        self.assertEqual(original["feature_values"], changed["feature_values"])
        self.assertNotEqual(original["actions"]["50"], changed["actions"]["50"])

    def test_retrieval_beyond_fifty_cannot_change_features(self):
        metadata, candidates, scores = synthetic_row()
        extended = copy.deepcopy(metadata)
        extended["candidate_ids"] += [f"tail_{i}" for i in range(50)]
        extended["retrieval_scores"] += [0.49 - i / 100 for i in range(50)]
        original = build_row(metadata, candidates, scores, "development")
        changed = build_row(extended, candidates, scores, "development")
        self.assertEqual(original["features"], changed["features"])


class AdaptiveDepthStaticControlTests(unittest.TestCase):
    def test_globally_ranks_each_prefix_with_retrieval_tie_break(self):
        ids = [f"image_{i:02d}" for i in range(50)]
        scores = [0.4] * 50
        scores[29] = 0.9
        scores[39] = 0.95
        scores[49] = 1.0
        expected_leaders = {20: ids[0], 30: ids[29], 40: ids[39], 50: ids[49]}
        for depth in ACTIONS:
            action = static_action(ids, scores, depth, {ids[0]}, {ids[1]})
            self.assertEqual(action["ranking"][0], expected_leaders[depth])
            self.assertEqual(len(action["ranking"]), depth)
            self.assertEqual(set(action["ranking"]), set(ids[:depth]))
        self.assertEqual(static_action(ids, scores, 20, {ids[0]}, set())["ranking"], ids[:20])

    def test_ap_uses_total_known_positive_denominator_and_unknowns_are_separate(self):
        ids = [f"image_{i:02d}" for i in range(50)]
        scores = [1 - i / 100 for i in range(50)]
        positives = {ids[0], ids[2], "not_in_pool"}
        action = static_action(ids, scores, 20, positives, {ids[1]})
        self.assertAlmostEqual(action["ap10"], (1 + 2 / 3) / 3)
        self.assertEqual(action["explicit_negative_rate10"], 0.1)
        self.assertEqual(action["unjudged_rate10"], 0.7)
        self.assertEqual(action["logical_checks"], 20)

    def test_rejects_duplicate_candidates_empty_or_overlapping_labels(self):
        ids = [f"image_{i:02d}" for i in range(50)]
        scores = [0.5] * 50
        with self.assertRaises(ValueError):
            static_action(ids, scores, 20, set(), set())
        with self.assertRaises(ValueError):
            static_action(ids, scores, 20, {ids[0]}, {ids[0]})
        duplicate_ids = ids.copy()
        duplicate_ids[49] = duplicate_ids[0]
        with self.assertRaises(ValueError):
            static_action(duplicate_ids, scores, 20, {ids[0]}, set())


if __name__ == "__main__":
    unittest.main()
