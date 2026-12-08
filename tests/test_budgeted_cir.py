"""Synthetic engineering tests, never empirical retrieval evidence."""

import math
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from budgeted_cir import (POLICIES, CachedQuery, aggregate_intents, average_precision_at_k,
                         evaluate_ranking, normalized_binary_score,
                         paired_group_bootstrap, rerank, select_rechecks,
                         third_check_diagnostic, validate_cache)


def fixture(**updates):
    record = {"query_id": "q0", "intent_id": "i0", "reference_group": "r0",
              "candidate_ids": [f"c{i}" for i in range(20)],
              "scores": [[.8 - i * .02, .6 - i * .01, .5] for i in range(20)],
              "positives": ["c0", "c2", "outside_pool"], "negatives": ["c1"]}
    record.update(updates)
    return CachedQuery.from_mapping(record)


class ScoreAndCacheTests(unittest.TestCase):
    def test_binary_normalization_is_shift_invariant_and_stable(self):
        self.assertAlmostEqual(normalized_binary_score(2, 0), normalized_binary_score(12, 10))
        self.assertEqual(normalized_binary_score(1000, -1000), 1.)
        self.assertEqual(normalized_binary_score(-1000, 1000), 0.)
        self.assertAlmostEqual(normalized_binary_score(-1000, -1000), .5)
        with self.assertRaises(ValueError):
            normalized_binary_score(float("nan"), 0)

    def test_reject_duplicate_candidates_and_label_conflicts(self):
        with self.assertRaises(ValueError):
            fixture(candidate_ids=["x"] * 20)
        with self.assertRaises(ValueError):
            fixture(negatives=["c0"])
        with self.assertRaises(ValueError):
            fixture(positives=[])

    def test_reject_partial_or_invalid_score_cache(self):
        for scores in ([[.1, .2, .3]] * 19, [[.1, .2]] * 20,
                       [[.1, math.nan, .3]] * 20, [[.1, 1.1, .3]] * 20):
            with self.assertRaises(ValueError):
                fixture(scores=scores)

    def test_reject_missing_queries_and_cross_group_intents(self):
        q = fixture()
        with self.assertRaises(ValueError):
            validate_cache([q, q])
        with self.assertRaises(ValueError):
            validate_cache([q, fixture(query_id="q1", reference_group="r1")])
        with self.assertRaises(ValueError):
            aggregate_intents([q], {})


class PolicyTests(unittest.TestCase):
    def test_exact_costs_and_shortlist_invariance(self):
        query = fixture()
        for policy in POLICIES:
            result = rerank(query, policy)
            expected = 0 if policy == "retrieval" else 20 if policy == "original" else 40 if policy == "two_view" else 60 if policy == "uniform" else 50
            self.assertEqual(result.verifier_calls, expected, policy)
            self.assertEqual(set(result.ranking), set(query.candidate_ids))
            self.assertEqual(len(result.selected_indices), expected-40 if expected >= 40 else 0)

    def test_third_scores_cannot_change_selection(self):
        first = fixture()
        second = fixture(scores=[[a, b, 0.] for a, b, c in first.scores],
                         positives=["c19"], negatives=["c0"])
        self.assertNotEqual(first.scores, second.scores)
        for policy in POLICIES:
            self.assertEqual(rerank(first, policy, 10).selected_indices,
                             rerank(second, policy, 10).selected_indices)

    def test_unselected_third_score_is_never_used(self):
        query = fixture()
        result = rerank(query, "disagreement")
        for i, score in enumerate(result.final_scores):
            expected = sum(query.scores[i])/3 if i in result.selected_indices else sum(query.scores[i][:2])/2
            self.assertAlmostEqual(score, expected)

    def test_entropy_and_disagreement_distinguish_equal_means(self):
        observed = [[.9, .1], [.51, .49]] + [[.9, .9]] * 18
        self.assertEqual(select_rechecks(observed, "disagreement", 1), (0,))
        self.assertEqual(select_rechecks(observed, "entropy", 2), (0, 1))

    def test_ties_preserve_initial_retrieval_rank(self):
        query = fixture(scores=[[.5, .5, .5]] * 20)
        for policy in POLICIES:
            self.assertEqual(rerank(query, policy).ranking, query.candidate_ids)
        self.assertEqual(select_rechecks([[.5, .5]] * 20, "disagreement"), tuple(range(10)))

    def test_random_selector_reproducible(self):
        scores = [[.5, .5]] * 20
        self.assertEqual(select_rechecks(scores, "random", seed=1), select_rechecks(scores, "random", seed=1))
        self.assertNotEqual(select_rechecks(scores, "random", seed=1), select_rechecks(scores, "random", seed=2))
        with self.assertRaises(ValueError):
            select_rechecks([[.1, .2, .3]] * 20, "disagreement")

    def test_rank_impact_distinguishes_movable_rank_from_remote_disagreement(self):
        observed = [[.9-i*.05, .9-i*.05] for i in range(8)]
        observed += [[.53, .47], [.501, .501]]
        observed += [[.4-i*.015, .4-i*.015] for i in range(9)]
        observed += [[.2, 0.]]
        self.assertEqual(select_rechecks(observed, "disagreement", 1), (19,))
        self.assertEqual(select_rechecks(observed, "rank_impact", 1), (8,))

    def test_head_margin_prioritizes_ambiguous_head_over_remote_entropy(self):
        means = [.9, .899, .8, .75, .7, .65, .6, .55, .52, .51,
                 .5, .49, .48, .4, .35, .3, .25, .2, .15, .1]
        observed = [[m, m] for m in means]
        self.assertEqual(select_rechecks(observed, "entropy", 1), (10,))
        self.assertEqual(select_rechecks(observed, "head_margin", 1), (0,))
        # A highly isolated first candidate loses priority to a close pair
        # below it: the control uses local ambiguity as well as head rank.
        means = [.99, .49, .489] + [.4-i*.02 for i in range(17)]
        self.assertEqual(select_rechecks([[m, m] for m in means], "head_margin", 1), (1,))

    def test_diagnostic_finds_helpful_and_harmful_third_checks(self):
        scores = [[.51, .51, 0.], [.50, .50, 1.]] + [[.1, .1, .1]] * 18
        query = fixture(scores=scores, positives=["c1"], negatives=["c0"])
        diagnostic = third_check_diagnostic(query, "disagreement", count=2)
        self.assertEqual(diagnostic["selected_helpful"], 2)
        self.assertEqual(diagnostic["available_helpful"], 2)
        self.assertEqual(diagnostic["baseline_ap10"], .5)
        self.assertEqual(diagnostic["candidates"][0]["isolated_ap10_delta"], .5)


class EvaluationTests(unittest.TestCase):
    def test_hand_worked_ap_preserves_missing_positive_penalty(self):
        # Positives at ranks 1 and 3; third known positive not retrieved.
        self.assertAlmostEqual(average_precision_at_k(["a", "x", "b"], {"a", "b", "z"}), (1 + 2/3)/3)
        self.assertEqual(average_precision_at_k(["x"], {"z"}), 0.)
        with self.assertRaises(ValueError):
            average_precision_at_k(["a", "a"], {"a"})

    def test_hard_negative_unjudged_and_ceiling_separated(self):
        query = fixture()
        row = evaluate_ranking(query, query.candidate_ids)
        self.assertAlmostEqual(row["explicit_negative_rate10"], .1)
        self.assertAlmostEqual(row["unjudged_rate10"], .7)
        self.assertAlmostEqual(row["shortlist_positive_recall20"], 2/3)
        self.assertAlmostEqual(row["shortlist_ap10_ceiling"], 2/3)
        self.assertEqual(row["shortlist_hit20"], 1.)

    def test_zero_shortlist_positives_are_retained(self):
        query = fixture(positives=["outside_pool"])
        row = evaluate_ranking(query, query.candidate_ids)
        self.assertEqual(row["ap10"], 0.)
        self.assertEqual(row["shortlist_ap10_ceiling"], 0.)

    def test_worst_wording_is_intent_level_not_global_min(self):
        queries = [fixture(query_id="q0"), fixture(query_id="q1"),
                   fixture(query_id="q2", intent_id="i1")]
        rows = {"q0": {"ap10": .2}, "q1": {"ap10": .8}, "q2": {"ap10": .6}}
        result = aggregate_intents(queries, rows)
        self.assertAlmostEqual(result["i0"]["worst_wording_ap10"], .2)
        self.assertAlmostEqual(result["i0"]["mean_ap10"], .5)
        self.assertAlmostEqual(result["i0"]["ap10_range"], .6)

    def test_bootstrap_keeps_intents_paired_with_reference_cluster(self):
        first = {"a": {"reference_group": "g1", "x": .4},
                 "b": {"reference_group": "g1", "x": .6},
                 "c": {"reference_group": "g2", "x": .8}}
        second = {key: {"reference_group": row["reference_group"], "x": row["x"]-.1}
                  for key, row in first.items()}
        result = paired_group_bootstrap(first, second, "x", replicates=200)
        self.assertEqual(result["reference_groups"], 2)
        self.assertAlmostEqual(result["difference"], .1)
        for value in result["ci95"]:
            self.assertAlmostEqual(value, .1)


if __name__ == "__main__":
    unittest.main()
