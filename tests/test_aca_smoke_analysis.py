from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from analyze_aca_smoke import manual_ap, metrics


class ACASmokeMetricTests(unittest.TestCase):
    def test_known_positive_beyond_scored_pool_retains_denominator(self):
        ranking = [f"i{x}" for x in range(30)]
        self.assertAlmostEqual(manual_ap(ranking, {"i0", "absent"}), .5)

    def test_exact_swap_is_not_a_rank_insertion(self):
        ranking = [f"i{x}" for x in range(30)]
        positives = {"i3", "i9"}
        swapped = ranking.copy()
        swapped[3], swapped[20] = swapped[20], swapped[3]
        # The known positive at10 never shifts to11: only slot4 is replaced.
        self.assertEqual(swapped[9], "i9")
        self.assertAlmostEqual(manual_ap(swapped, positives), .05)

    def test_unjudged_results_are_separate_from_explicit_negatives(self):
        ranking = [f"i{x}" for x in range(30)]
        values = metrics(ranking, {"i0", "absent"}, {"i1"})
        self.assertEqual(values["explicit_negative_rate10"], .1)
        self.assertEqual(values["unjudged_rate10"], .8)

    def test_duplicate_ranking_and_empty_positive_set_rejected(self):
        with self.assertRaises(ValueError):
            manual_ap(["same", "same"], {"same"})
        with self.assertRaises(ValueError):
            manual_ap(["candidate"], set())


if __name__ == "__main__":
    unittest.main()
