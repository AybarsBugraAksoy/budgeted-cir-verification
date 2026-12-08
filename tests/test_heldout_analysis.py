"""Outcome-free engineering checks of the frozen held-out decision logic."""
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))
from analyze_heldout_full import CONTROLS, frozen_decision
from budgeted_cir import paired_group_bootstrap


def example_intervals(worst_lower=.001, mean_lower=-.005):
    result = {f"disagreement_minus_{c}:worst_wording_ap10": {"ci95":[worst_lower,.02]}
              for c in CONTROLS}
    result["disagreement_minus_entropy:mean_ap10"] = {"ci95":[mean_lower,.01]}
    return result


class FrozenHeldoutDecisionTests(unittest.TestCase):
    def test_all_three_and_noninferiority_are_required(self):
        self.assertTrue(frozen_decision(example_intervals())["overall_frozen_criterion_met"])
        for control in CONTROLS:
            intervals = example_intervals()
            intervals[f"disagreement_minus_{control}:worst_wording_ap10"]["ci95"][0] = 0.
            self.assertFalse(frozen_decision(intervals)["overall_frozen_criterion_met"])

    def test_noninferiority_margin_is_strict(self):
        result = frozen_decision(example_intervals(mean_lower=-.01))
        self.assertTrue(result["joint_all_three_worst_wording_criterion_met"])
        self.assertFalse(result["mean_entropy_noninferiority_lower_bound_passes"])
        self.assertFalse(result["overall_frozen_criterion_met"])

    def test_partial_primary_success_does_not_declare_global_success(self):
        result = frozen_decision(example_intervals(worst_lower=-.0001))
        self.assertTrue(result["mean_entropy_noninferiority_lower_bound_passes"])
        self.assertFalse(result["joint_all_three_worst_wording_criterion_met"])

    def test_bootstrap_point_keeps_equal_intent_weight_with_unequal_clusters(self):
        # Engineering metric fixture only: one single-family cluster and one
        # seven-family cluster. No model scores or held-out outcomes are used.
        first, second = {}, {}
        for i in range(8):
            group = "one" if i == 0 else "seven"
            first[str(i)] = {"reference_group":group,"metric":1. if i == 0 else 0.}
            second[str(i)] = {"reference_group":group,"metric":0.}
        result = paired_group_bootstrap(first, second, "metric", 2000, 586)
        self.assertEqual(result["difference"], .125)
        self.assertEqual(result["reference_groups"], 2)
        self.assertEqual(result["intents"], 8)
        self.assertEqual(result["ci95"], [0.,1.])


if __name__ == "__main__":
    unittest.main()
