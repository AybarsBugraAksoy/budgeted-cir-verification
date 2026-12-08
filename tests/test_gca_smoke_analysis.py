"""Non-model checks of sparse-label metrics and honest control construction."""
import json
from pathlib import Path
import sys
import unittest

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"scripts"));sys.path.insert(0,str(ROOT/"src"))
import analyze_gca_smoke as analysis
from grouped_setwise_admission import make_plan


class GCASmokeAnalysisTests(unittest.TestCase):
    def test_sparse_positive_denominator_and_unjudged_not_negative(self):
        ranking=["yes","unknown","no"]+[str(i) for i in range(7)]
        values=analysis.metrics(ranking,{"yes","missing"},{"no"})
        self.assertEqual(values["ap10"],.5)
        self.assertEqual(values["explicit_negative_rate10"],.1)
        self.assertEqual(values["unjudged_rate10"],.8)
        with self.assertRaises(ValueError): analysis.manual_ap(["yes","yes"],{"yes"})

    def test_controls_exact_group_swaps_and_incumbent_tie_retention(self):
        ids=[f"c{i}" for i in range(50)];scores=[.9-.01*i for i in range(20)]+[.1]*30
        plan=make_plan("mock",ids[:44],scores[:20]);scores[20]=scores[0]
        scores[28]=.99;scores[36]=.98
        result=analysis.pointwise_controls(plan,{"candidate_ids":ids,"original_scores":scores},{"candidate_ids":ids})
        same=result["same_slot_pointwise44"]
        self.assertEqual(same[0],ids[0]);self.assertEqual(same[4],ids[28]);self.assertEqual(same[9],ids[36])
        self.assertEqual(same[28],ids[4]);self.assertEqual(same[36],ids[9])
        self.assertEqual(len(set(same)),44)
        self.assertEqual(result["original50"][0],ids[28])
        scores[0]=.8
        with self.assertRaises(ValueError): analysis.pointwise_controls(plan,{"candidate_ids":ids,"original_scores":scores},{"candidate_ids":ids})

    def test_family_worst_is_mean_of_minima_and_missing_wordings_fail(self):
        rows=[{"policy":"p","intent_id":f,"ap10":v,"explicit_negative_rate10":0.,"unjudged_rate10":1.}
              for f,values in [("a",[0.,1.,1.,1.,1.,1.]),("b",[.5]*6)] for v in values]
        summary,_=analysis.summarize(rows)
        self.assertEqual(summary["p"]["worst_wording_ap10"],.25)
        self.assertAlmostEqual(summary["p"]["mean_ap10"],2/3)
        with self.assertRaises(ValueError): analysis.summarize(rows[:-1])

    def test_prepared_source_panel_is_all_twelve_and_no_challenger_scores(self):
        manifest=json.loads((ROOT/"results/gca_smoke/manifest.json").read_text())
        inputs=analysis.rows(ROOT/"results/gca_smoke/inputs.jsonl")
        self.assertEqual(len(inputs),72);self.assertEqual(len({r["query_id"] for r in inputs}),12)
        self.assertTrue(all(len(r["anchor_scores"])==20 for r in manifest["queries"]))
        self.assertTrue(all(len(r["candidate_images"])==9 and "positives" not in r and "negatives" not in r for r in inputs))


if __name__=="__main__": unittest.main()
