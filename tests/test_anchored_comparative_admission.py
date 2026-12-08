import copy
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from anchored_comparative_admission import (
    ACAConfig, ACAPlan, CRITERIA, LABELS, ORDERS,
    apply_evidence, make_plan,
)


def plan(config=None, extra=0):
    ids = [f"image_{i:02d}" for i in range(30 + extra)]
    scores = [.95 - .025 * i for i in range(20)] + [.99, .98, .86, .81] + [.1] * 6
    return make_plan("query", ids, scores, config)


def evidence(nomination, change="win", retain="equal", mass=.999, gap=8.):
    observations = []
    for criterion, outcome in zip(CRITERIA, [change, retain]):
        for order in ORDERS:
            label = {
                "win": "A" if order == "challenger_first" else "B",
                "lose": "B" if order == "challenger_first" else "A",
                "equal": "E", "neither": "N", "unclear": "U",
            }[outcome]
            observations.append({"criterion": criterion, "order": order,
                                 "label_logits": {x: gap if x == label else 0. for x in LABELS},
                                 "label_mass": mass})
    return {"pair_id": nomination.pair_id, "query_id": nomination.query_id,
            "challenger_id": nomination.challenger_id, "incumbent_id": nomination.incumbent_id,
            "observations": observations}


class ACAPlanningTests(unittest.TestCase):
    def test_nomination_deduplicates_original_slots_in_score_priority(self):
        p = plan()
        self.assertEqual([n.challenger_id for n in p.nominations], ["image_20", "image_22", "image_23"])
        self.assertEqual([n.incumbent_slot for n in p.nominations], [4, 5, 7])
        self.assertEqual([n.incumbent_id for n in p.nominations], ["image_03", "image_04", "image_06"])

    def test_later_retrieval_score_tie_does_not_outrank_anchor(self):
        ids = [str(i) for i in range(30)]
        scores = [.95 - .025 * i for i in range(20)] + [.875] + [.1] * 9
        p = make_plan("query", ids, scores)
        self.assertEqual(p.nominations[0].raw_proposed_rank, 5)

    def test_serialized_plan_recomputes_and_rejects_changed_incumbent(self):
        p = plan()
        self.assertEqual(ACAPlan.from_mapping(p.to_mapping()), p)
        changed = p.to_mapping()
        changed["proposals"][0]["incumbent_id"] = "image_09"
        with self.assertRaises(ValueError):
            ACAPlan.from_mapping(changed)

    def test_duplicate_ids_invalid_probabilities_and_hidden_extra_scores_fail(self):
        ids = [str(i) for i in range(30)]
        for values in [[float("nan")] * 30, [True] * 30, [1.1] * 30, [.5] * 31]:
            with self.assertRaises(ValueError):
                make_plan("query", ids, values)
        with self.assertRaises(ValueError):
            make_plan("query", ids[:-1] + [ids[0]], [.5] * 30)
        with self.assertRaises(ValueError):
            ACAConfig(protected_prefix=11)


class ACAAdmissionTests(unittest.TestCase):
    def test_exact_replacement_evicts_the_compared_incumbent_and_preserves_every_other_position(self):
        p = plan(extra=20)
        records = {n.pair_id: evidence(n) for n in p.nominations}
        result = apply_evidence(p, records)
        expected = list(p.baseline_ranking)
        for n in p.nominations:
            expected[n.incumbent_slot - 1], expected[n.challenger_tail_position - 1] = (
                n.challenger_id, n.incumbent_id)
        self.assertEqual(result["ranking"], expected)
        self.assertEqual(result["accepted_count"], 3)
        self.assertEqual(result["ranking"][:3], list(p.baseline_ranking[:3]))
        self.assertEqual(result["ranking"][30:], list(p.baseline_ranking[30:]))
        self.assertEqual(set(result["ranking"]), set(p.candidate_ids))
        self.assertEqual(result["ranking_prompts_planned"], 42)
        self.assertEqual(result["image_slots_planned"], 96)

    def test_weak_dominance_allows_equal_valid_preservation_but_not_equal_everywhere(self):
        p = plan(ACAConfig(nominee_limit=1))
        n = p.nominations[0]
        self.assertEqual(apply_evidence(p, {n.pair_id: evidence(n)})["accepted_count"], 1)
        result = apply_evidence(p, {n.pair_id: evidence(n, "equal", "equal")})
        self.assertEqual(result["accepted_count"], 0)
        self.assertEqual(result["ranking"][:20], list(p.baseline_ranking[:20]))
        self.assertEqual(result["decisions"][0]["reason"], "no_strict_preference")

    def test_physical_image_order_is_mapped_to_the_same_challenger(self):
        p = plan(ACAConfig(nominee_limit=1))
        n = p.nominations[0]
        data = evidence(n)
        data["observations"][1]["label_logits"] = {x: 8. if x == "A" else 0. for x in LABELS}
        result = apply_evidence(p, {n.pair_id: data})
        self.assertEqual(result["accepted_count"], 0)
        self.assertEqual(result["decisions"][0]["reason"], "order_inconsistent")

    def test_neither_unclear_and_incumbent_preference_abstain(self):
        p = plan(ACAConfig(nominee_limit=1))
        n = p.nominations[0]
        for outcome in ["neither", "unclear", "lose"]:
            result = apply_evidence(p, {n.pair_id: evidence(n, retain=outcome)})
            self.assertEqual(result["ranking"], list(p.baseline_ranking))
            self.assertEqual(result["accepted_count"], 0)

    def test_tied_logits_and_format_support_do_not_create_confident_wins(self):
        p = plan(ACAConfig(nominee_limit=1))
        n = p.nominations[0]
        low = apply_evidence(p, {n.pair_id: evidence(n, mass=.89)})
        self.assertEqual(low["decisions"][0]["reason"], "low_answer_format_mass")
        tied = evidence(n)
        tied["observations"][0]["label_logits"]["B"] = 8.
        self.assertEqual(apply_evidence(p, {n.pair_id: tied})["accepted_count"], 0)

    def test_logit_gap_threshold_is_an_untuned_guard_not_a_probability(self):
        p = plan(ACAConfig(nominee_limit=1, min_logit_margin=1.))
        n = p.nominations[0]
        result = apply_evidence(p, {n.pair_id: evidence(n, gap=.2)})
        self.assertEqual(result["decisions"][0]["reason"], "low_logit_margin")

    def test_bounded_float32_label_mass_rounding_matches_scorer_tolerance(self):
        p = plan(ACAConfig(nominee_limit=1))
        n = p.nominations[0]
        self.assertEqual(apply_evidence(p, {n.pair_id: evidence(n, mass=1.000003)})["accepted_count"], 1)
        with self.assertRaises(ValueError):
            apply_evidence(p, {n.pair_id: evidence(n, mass=1.00002)})

    def test_missing_evidence_preserves_baseline_and_is_not_complete_model_data(self):
        p = plan()
        result = apply_evidence(p, {})
        self.assertEqual(result["ranking"], list(p.baseline_ranking))
        self.assertFalse(result["evidence_complete"])
        self.assertEqual(result["relative_prompts_observed"], 0)
        self.assertEqual(result["relative_prompts_planned"], 12)

    def test_changed_pair_identity_or_missing_order_is_rejected(self):
        p = plan(ACAConfig(nominee_limit=1))
        n = p.nominations[0]
        changed = evidence(n)
        changed["incumbent_id"] = "image_19"
        with self.assertRaises(ValueError):
            apply_evidence(p, {n.pair_id: changed})
        missing = evidence(n)
        missing["observations"].pop()
        with self.assertRaises(ValueError):
            apply_evidence(p, {n.pair_id: missing})

    def test_zero_nominee_budget_does_not_call_relative_evidence(self):
        p = plan(ACAConfig(nominee_limit=0))
        result = apply_evidence(p, {})
        self.assertTrue(result["evidence_complete"])
        self.assertEqual(result["relative_prompts_planned"], 0)
        self.assertEqual(result["image_slots_planned"], 60)
        self.assertEqual(result["ranking"], list(p.baseline_ranking))


if __name__ == "__main__":
    unittest.main()
