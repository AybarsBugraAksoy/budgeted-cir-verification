import importlib.util
from pathlib import Path
import sys
import unittest


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
SPEC = importlib.util.spec_from_file_location("fresh_analysis", ROOT / "scripts/analyze_breadth_fresh.py")
MOD = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MOD)


class FreshAPAnalysisTests(unittest.TestCase):
    def test_absent_known_positive_remains_in_ap_denominator(self):
        candidates = [f"c{i}" for i in range(20)]
        result = MOD.ranking_metrics(candidates, candidates, {"c0", "outside"}, {"c1"})
        self.assertEqual(result["ap10"], .5)
        self.assertEqual(result["positive_first_ap10_ceiling"], .5)
        self.assertEqual(result["known_positive_recall"], .5)
        self.assertEqual(result["explicit_negative_rate10"], .1)
        self.assertEqual(result["unjudged_rate10"], .8)

    def test_zero_positive_shortlist_is_a_valid_zero_result(self):
        candidates = [f"c{i}" for i in range(20)]
        result = MOD.ranking_metrics(candidates, candidates, {"outside"}, set())
        self.assertEqual(result["ap10"], 0)
        self.assertEqual(result["shortlist_hit"], 0)
        self.assertEqual(result["positive_first_ap10_ceiling"], 0)

    def test_ties_preserve_retrieval_rank_and_invalid_scores_are_rejected(self):
        self.assertEqual(MOD.rank_original(["a", "b", "c"], [.5, .5, .9]), ["c", "a", "b"])
        for bad in [float("nan"), float("inf"), True, 1.01, -.01]:
            with self.assertRaises(ValueError):
                MOD.rank_original(["a"], [bad])

    def test_new_known_positive_can_help_without_changing_first20_scores(self):
        candidates = [f"c{i}" for i in range(50)]
        scores = [.2] * 50
        scores[30] = .9
        original20 = MOD.rank_original(candidates[:20], scores[:20])
        original50 = MOD.rank_original(candidates, scores)
        m20 = MOD.ranking_metrics(original20, candidates[:20], {"c30"}, set())
        m50 = MOD.ranking_metrics(original50, candidates, {"c30"}, set())
        self.assertEqual(m20["ap10"], 0)
        self.assertEqual(m50["ap10"], 1)


if __name__ == "__main__":
    unittest.main()
