"""Mocked evidence/statistical contracts; no model-performance fixtures."""
import copy
import hashlib
import json
from pathlib import Path
import sys
import unittest

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"scripts"));sys.path.insert(0,str(ROOT/"src"))
import analyze_gca_development as analysis
from grouped_setwise_admission import expected_context,make_plan


def plan():
    return make_plan("mock-query",[f"c{i:02d}" for i in range(44)],[.9-.01*i for i in range(20)])


def observation(p,gid,order,winner,format_pass=True):
    context=expected_context(p,gid,order)
    label="U" if winner==analysis.ABSTAIN else next(k for k,v in context["candidate_label_map"].items() if v==winner)
    return {**context,"result":{"label_logits":{k:5. if k==label else 0. for k in analysis.LABELS},
                               "format_guard_passed":format_pass}}


def observations(p,mode="challenger"):
    result={}
    for g in p.groups:
        winner=g.challenger_ids[0] if mode=="challenger" else g.incumbent_id
        for order in ("forward","reverse"): result[g.group_id,order]=observation(p,g.group_id,order,winner)
    return result


def gate_fixture():
    def cohort():
        result={p:{"mean_ap10":.27,"worst_wording_ap10":.1,
                   "explicit_negative_rate10":.12,"unjudged_rate10":.6} for p in analysis.POLICIES}
        result["gca"].update(mean_ap10=.3,worst_wording_ap10=.15,explicit_negative_rate10=.1)
        result["original50"]["mean_ap10"]=.28
        return result
    summaries={"all216":cohort(),"exclude_pilot204":cohort()}
    contrasts={"all216":{"gca_minus_original50":{"mean_ap10":{"estimate":.02,"ci95":[.001,.04]}}}}
    return summaries,contrasts


class GCADevelopmentAnalysisTests(unittest.TestCase):
    def test_agreement_uses_actual_canonical_identity_and_disjoint_exact_swaps(self):
        p=plan();obs=observations(p)
        result=analysis.ablation_ranking(p,obs,"agreement_required")
        self.assertEqual(sum(d["accepted"] for d in result["decisions"]),3)
        for g in p.groups:
            self.assertEqual(result["ranking"][g.incumbent_slot-1],g.challenger_ids[0])
            self.assertEqual(result["ranking"][p.candidate_ids.index(g.challenger_ids[0])],g.incumbent_id)
        self.assertEqual(len(set(result["ranking"])),44)

    def test_disagreement_changes_agreement_but_single_views_are_genuine_subsets(self):
        p=plan();obs=observations(p);g=p.groups[0]
        obs[g.group_id,"reverse"]=observation(p,g.group_id,"reverse",g.incumbent_id)
        agreed=analysis.ablation_ranking(p,obs,"agreement_required")
        self.assertEqual(agreed["decisions"][0]["reason"],"order_disagreement")
        forward={k:v for k,v in obs.items() if k[1]=="forward"}
        single=analysis.ablation_ranking(p,forward,"forward_only")
        self.assertEqual(single["ranking"][0],g.challenger_ids[0])
        with self.assertRaises(KeyError): analysis.ablation_ranking(p,forward,"agreement_required")

    def test_one_view_format_failure_does_not_invent_failure_in_other_view(self):
        p=plan();obs=observations(p)
        obs["g0","reverse"]["result"]["format_guard_passed"]=False
        self.assertEqual(analysis.ablation_ranking(p,obs,"agreement_required")["decisions"][0]["reason"],"answer_format_guard")
        self.assertTrue(analysis.ablation_ranking(p,obs,"forward_only")["decisions"][0]["accepted"])
        self.assertFalse(analysis.ablation_ranking(p,obs,"reverse_only")["decisions"][0]["accepted"])

    def test_u_and_real_argmax_ties_retain_without_negative_relabeling(self):
        p=plan();obs=observations(p);g=p.groups[0]
        for order in ("forward","reverse"): obs[g.group_id,order]=observation(p,g.group_id,order,analysis.ABSTAIN)
        self.assertEqual(analysis.ablation_ranking(p,obs,"agreement_required")["decisions"][0]["reason"],"abstain_choice")
        obs["g0","forward"]["result"]["label_logits"]={k:0. for k in analysis.LABELS}
        self.assertEqual(analysis.ablation_ranking(p,obs,"forward_only")["decisions"][0]["reason"],"per_order_tie")
        values=analysis.metrics(["yes","no"]+[str(i) for i in range(8)],{"yes","not-retrieved"},{"no"})
        self.assertEqual(values,{"ap10":.5,"explicit_negative_rate10":.1,"unjudged_rate10":.8})

    def test_top10_exposure_changes_keep_unknown_separate(self):
        before=["old_positive","old_negative","old_unknown"]+[str(i) for i in range(7)]
        after=["new_positive","new_negative","new_unknown"]+[str(i) for i in range(7)]
        values=analysis.exposure_changes(before,after,{"old_positive","new_positive"},{"old_negative","new_negative"})
        self.assertEqual(values,{"known_positives_gained":1,"known_positives_lost":1,"explicit_negatives_added":1,
            "explicit_negatives_removed":1,"unjudged_added":1,"unjudged_removed":1})

    def test_different_tied_argmax_sets_are_not_order_agreement(self):
        p=plan();obs=observations(p)
        a,b=obs["g0","forward"],obs["g0","reverse"]
        for record,physical in ((a,p.groups[0].challenger_ids[:2]),(b,p.groups[0].challenger_ids[2:4])):
            record["result"]["label_logits"]={k:1. if cid in physical else 0. for k,cid in record["candidate_label_map"].items()}
            record["result"]["label_logits"]["U"]=0.
        self.assertEqual(analysis.canonical_winner(a),analysis.TIE)
        self.assertEqual(analysis.canonical_winner(b),analysis.TIE)
        self.assertNotEqual(analysis.canonical_argmax_set(a),analysis.canonical_argmax_set(b))

    def test_borda_equal_rank_sums_use_retrieval_tie_not_pointwise_tie(self):
        ids=[f"i{i}" for i in range(50)];scores=[.01*(i+1) for i in range(50)]
        p=make_plan("mock",ids[:44],scores[:20])
        controls=analysis.actual_controls(p,{"candidate_ids":ids,"original_scores":scores},{"candidate_ids":ids})
        self.assertEqual(controls["rank_fusion"],ids[:44])  # rank sums all45
        self.assertEqual(controls["original44"],ids[:44][::-1])
        scores[0]=.7
        with self.assertRaises(ValueError): analysis.actual_controls(p,{"candidate_ids":ids,"original_scores":scores},{"candidate_ids":ids})

    def test_same_slot_pointwise_ties_keep_incumbent(self):
        ids=[f"i{i}" for i in range(50)];scores=[.9-.01*i for i in range(20)]+[.1]*30
        p=make_plan("mock",ids[:44],scores[:20]);scores[20]=scores[0]
        controls=analysis.actual_controls(p,{"candidate_ids":ids,"original_scores":scores},{"candidate_ids":ids})
        self.assertEqual(controls["same_slot_pointwise44"][0],p.groups[0].incumbent_id)

    def test_components_are_complete_one_to_one_families(self):
        metadata=[{"query_id":f"{c}{i}","component_id":c,"intent_id":c,"reference_group":c} for c in ("a","b") for i in range(6)]
        self.assertEqual(analysis.validate_units(metadata,12,2),["a","b"])
        with self.assertRaises(ValueError): analysis.validate_units(metadata[:-1],11,2)
        metadata[0]["intent_id"]="wrong"
        with self.assertRaises(ValueError): analysis.validate_units(metadata,12,2)

    def test_worst_estimand_is_difference_of_method_minima(self):
        metric_rows=[]
        for p in analysis.POLICIES:
            a=[0.,1.,1.,1.,1.,1.] if p=="gca" else [1.,0.,1.,1.,1.,1.]
            for unit,values in (("a",a),("b",[.5]*6)):
                for i,v in enumerate(values):
                    metric_rows.append({"policy":p,"component_id":unit,"query_id":f"{unit}{i}","intent_id":unit,
                        "reference_group":unit,"is_reused_pilot":False,"ap10":v,"explicit_negative_rate10":.1,"unjudged_rate10":.8})
        summaries,values,_=analysis.component_statistics(metric_rows,["a","b"])
        self.assertEqual(summaries["gca"]["worst_wording_ap10"],.25)
        contrasts,_=analysis.paired_contrasts(summaries,values,["a","b"],0,replicates=3)
        self.assertEqual(contrasts["gca_minus_original20"]["worst_wording_ap10"],{"estimate":0.,"ci95":[0.,0.]})

    def test_exact_bootstrap_rng_draws_shared_across_metrics_and_linear_quantiles(self):
        values={p:{m:([.2,.6] if p=="gca" else [0.,0.]) for m in analysis.SUMMARY_METRICS} for p in analysis.POLICIES}
        summaries={p:{m:sum(v)/2 for m,v in data.items()} for p,data in values.items()}
        contrasts,metadata=analysis.paired_contrasts(summaries,values,["a","b"],0,replicates=3)
        expected_hash=hashlib.sha256(json.dumps([[1,1],[0,1],[1,1]],separators=(",",":")).encode()).hexdigest()
        self.assertEqual(metadata["draw_indices_sha256"],expected_hash)
        interval=contrasts["gca_minus_original20"]["mean_ap10"]["ci95"]
        self.assertAlmostEqual(interval[0],.41);self.assertAlmostEqual(interval[1],.6)
        for metric in analysis.SUMMARY_METRICS:
            self.assertEqual(contrasts["gca_minus_original20"][metric]["ci95"],interval)
        self.assertEqual(analysis.quantile([0.,10.],.25),2.5)

    def test_gate_is_conjunctive_and_negative_guard_can_fail_positive_ap(self):
        summaries,contrasts=gate_fixture()
        self.assertTrue(analysis.progression_gate(summaries,contrasts)["all_passed"])
        summaries["all216"]["gca"]["explicit_negative_rate10"]=.13
        gate=analysis.progression_gate(summaries,contrasts)
        self.assertFalse(gate["all_passed"])
        self.assertFalse(gate["conditions"]["negatives_no_more_than_original20"])
        self.assertTrue(gate["conditions"]["mean_ci_lower_positive"])

    def test_gate_tolerance_prevents_fake_strict_wins_and_accepts_nonstrict_equality(self):
        summaries,contrasts=gate_fixture();a=summaries["all216"]
        a["rank_fusion"]["mean_ap10"]=a["gca"]["mean_ap10"]-5e-13
        contrasts["all216"]["gca_minus_original50"]["mean_ap10"].update(estimate=.01-5e-13,ci95=[1e-12,.03])
        a["gca"]["worst_wording_ap10"]=a["original20"]["worst_wording_ap10"]-5e-13
        gate=analysis.progression_gate(summaries,contrasts)
        self.assertFalse(gate["conditions"]["mean_above_rank_fusion"])
        self.assertFalse(gate["conditions"]["mean_ci_lower_positive"])
        self.assertTrue(gate["conditions"]["mean_gain_at_least_one_pp"])
        self.assertTrue(gate["conditions"]["worst_at_least_original20"])

    def test_authoritative_plan_matches_fixed_constants(self):
        p=json.loads((ROOT/"results/gca_development/analysis_plan.json").read_text())
        self.assertEqual(p["policies"],list(analysis.POLICIES))
        self.assertEqual(p["metrics"],list(analysis.SUMMARY_METRICS))
        self.assertEqual(p["bootstrap"]["replicates"],analysis.BOOTSTRAP_REPLICATES)
        self.assertEqual(p["advancement"]["numeric_tolerance"],analysis.NUMERIC_TOLERANCE)
        for name,seed in analysis.COHORT_SEEDS.items(): self.assertEqual(p["cohorts"][name]["bootstrap_seed"],seed)


if __name__=="__main__": unittest.main()
