"""Synthetic failure tests of semantic grouping, fusion and cost accounting."""
from copy import deepcopy
import importlib.util
import math
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location("semantic_pilot_analysis",ROOT/"scripts/analyze_change_keep_pilot.py")
analysis=importlib.util.module_from_spec(spec); spec.loader.exec_module(analysis)


def result(score,channel,program):
    margin=math.log(score/(1-score))
    normalizer=math.log(math.exp(margin)+1)
    return {"score":score,"margin":margin,"true_logit":margin,"false_logit":0.,
            "true_logprob":margin-normalizer,"false_logprob":-normalizer,
            "full_vocab_logsumexp":normalizer,"label_mass":1.,
            "global_greedy_logit":max(margin,0.),"global_greedy_token_id":2514 if margin>=0 else 4049,
            "global_greedy_is_allowed":True,"label_token_ids":{"True":2514,"False":4049},
            "full_vocab_dtype":"torch.bfloat16","full_vocab_size":5000,"tf32_disabled":True,
            "bf16_reduced_precision_reduction":True,"channel":channel,"program_sha256":program}


def fixture():
    queries=[]; contexts=[]; records=[]; baseline=[]
    for i in range(36):
        qid=f"q{i:02d}"; ids=[f"{qid}-c{r:02d}" for r in range(1,51)]
        ready=i>=7; keep=7<=i<23
        q={"query_id":qid,"component_id":f"g{i//6}","intent_id":f"intent{i//6}",
           "reference_signature":f"ref{i//6}","instruction":"Make the product blue", "reference_image_path":f"/ref{i//6}.jpg",
           "candidate_ids":ids[:20],"candidate_images":{cid:"/"+cid+".jpg" for cid in ids[:20]},
           "positives":[ids[0],ids[20]],"negatives":[ids[1],ids[21]],
           "program_sha256":"a"*64,"program_status":"ready" if ready else "fallback_original20",
           "has_keep_channel":keep,"fallback_reason":"" if ready else "Unresolved source request",
           "historical_two_view40_scores":[.5]*20}
        queries.append(q)
        for r,cid in enumerate(ids,1):
            b={key:q[key] for key in ("query_id","component_id","intent_id","reference_signature","instruction")}
            b.update(reference=q["reference_image_path"],candidate="/"+cid+".jpg",candidate_id=cid,retrieval_rank=r,
                     judgment_id=f"{qid}:{r:02d}",result={"readouts":{name:{"score":.5,"true_logit":0.,"false_logit":0.,"margin":0.}
                         for name in ("full_bf16","two_row_bf16","two_row_fp32")}})
            baseline.append(b)
            if r>20 or not ready:
                continue
            for channel in analysis.channels_for(q):
                c={key:q[key] for key in ("query_id","component_id","intent_id","reference_signature","instruction")}
                c.update(context_id=f"{qid}:{r:02d}:{channel}",reference=q["reference_image_path"],candidate="/"+cid+".jpg",
                         candidate_id=cid,retrieval_rank=r,channel=channel,program_sha256=q["program_sha256"])
                score=(.6 if r==1 else .9 if r==2 else .1) if channel=="change" else (
                    (.9 if r==1 else .05 if r==2 else .8) if channel=="keep" else (
                    (.1 if r==1 else .9 if r==2 else .05) if channel=="joint_forward" else
                    (.9 if r==1 else .1 if r==2 else .05)))
                contexts.append(c); records.append({**c,"run_fingerprint":"b"*64,"input_fingerprint":analysis.fingerprint(c),
                    "result":result(score,channel,q["program_sha256"]),"batch_stats":{"upstream_forward_count":1}})
    return queries,contexts,records,baseline


class ChangeKeepAnalysisTests(unittest.TestCase):
    def test_gate_requires_all_six_predeclared_conditions_with_strict_joint_guards(self):
        summary={"original20":{"mean_ap10":.2,"worst_wording_ap10":.05,"explicit_negative_rate10":.1},
                 "change_keep_min":{"mean_ap10":.21,"worst_wording_ap10":.05,"explicit_negative_rate10":.1},
                 "joint_mean_matched":{"mean_ap10":.205},"joint_min_matched":{"mean_ap10":.204},"joint_single":{"mean_ap10":.206}}
        self.assertTrue(all(analysis.eligibility_conditions(summary).values()))
        summary["joint_mean_matched"]["mean_ap10"]=.21
        self.assertFalse(analysis.eligibility_conditions(summary)["mean_AP_strictly_above_matched_joint_mean"])
        summary["joint_min_matched"]["mean_ap10"]=.21
        self.assertFalse(analysis.eligibility_conditions(summary)["mean_AP_strictly_above_matched_joint_min"])
        summary["change_keep_min"]["explicit_negative_rate10"]+=.0001
        self.assertFalse(analysis.eligibility_conditions(summary)["explicit_negative_exposure_at_most_original20"])

    def test_pinned_source_changes_or_duplicate_bindings_are_rejected(self):
        with TemporaryDirectory() as name:
            path=Path(name)/"source.json"; path.write_text("actual input")
            artifact={"path":str(path),"sha256":analysis.sha(path)}
            self.assertEqual(analysis.verify_source_artifacts([artifact]),{path:artifact["sha256"]})
            with self.assertRaises(ValueError):
                analysis.verify_source_artifacts([artifact,artifact])
            path.write_text("changed input")
            with self.assertRaises(ValueError):
                analysis.verify_source_artifacts([artifact])

    def test_complete_panel_preserves_all_policies_and_actual_method_costs(self):
        summary,rankings,components,channels=analysis.analyze_records(*fixture())
        self.assertEqual(len(rankings),36*8); self.assertEqual(len(components),6*8); self.assertEqual(len(channels),1800)
        self.assertEqual(summary["summaries"]["change_keep_min"]["logical_judgments"],1040)
        self.assertEqual(summary["summaries"]["joint_mean_matched"]["logical_judgments"],1040)
        self.assertEqual(summary["summaries"]["joint_min_matched"]["logical_judgments"],1040)
        self.assertEqual(summary["summaries"]["joint_single"]["logical_judgments"],720)
        self.assertEqual(summary["cost_accounting"]["new_physical_semantic_forwards"],1800)
        self.assertFalse(summary["pilot_eligibility_is_superiority_or_efficiency_confirmation"])

    def test_factorized_score_uses_minimum_and_joint_control_uses_mean(self):
        _,entries,_,_=analysis.analyze_records(*fixture())
        indexed={(r["query_id"],r["policy"]):r for r in entries}
        self.assertEqual(indexed["q07","change_keep_min"]["ranking"][0],"q07-c01")
        self.assertEqual(indexed["q07","change_keep_min"]["ranking"][-1],"q07-c02")
        self.assertEqual(indexed["q07","joint_single"]["ranking"][0],"q07-c02")
        self.assertEqual(indexed["q07","joint_mean_matched"]["ranking"][:2],["q07-c01","q07-c02"])
        self.assertEqual(indexed["q07","joint_min_matched"]["ranking"][:2],["q07-c01","q07-c02"])

    def test_empty_keep_skips_calls_and_does_not_invent_a_neutral_observation(self):
        q,c,r,b=fixture()
        self.assertEqual({x["channel"] for x in c if x["query_id"]=="q23"},{"change","joint_forward"})
        _,entries,_,_=analysis.analyze_records(q,c,r,b)
        local={v["policy"]:v for v in entries if v["query_id"]=="q23"}
        self.assertEqual(local["change_keep_min"]["logical_judgments"],20)
        self.assertEqual(local["joint_mean_matched"]["ranking"],local["joint_single"]["ranking"])
        self.assertEqual(local["joint_min_matched"]["ranking"],local["joint_single"]["ranking"])
        self.assertEqual(local["change_keep_min"]["ranking"][0],"q23-c02")

    def test_fallbacks_remain_in_all36_and_exactly_reuse_fresh_original20(self):
        summary,entries,_,_=analysis.analyze_records(*fixture())
        self.assertEqual(summary["subset_diagnostics"]["fallback_original20"]["query_count"],7)
        local={v["policy"]:v for v in entries if v["query_id"]=="q00"}
        for policy in ("change_keep_min","joint_single","joint_mean_matched","joint_min_matched"):
            self.assertEqual(local[policy]["ranking"],local["original20"]["ranking"])
            self.assertTrue(local[policy]["fallback_original20"])
            self.assertEqual(local[policy]["logical_judgments"],20)

    def test_duplicate_missing_or_wrong_program_context_rejected(self):
        for kind in ("duplicate","missing","program"):
            q,c,r,b=fixture()
            if kind=="duplicate": r[-1]=deepcopy(r[0])
            elif kind=="missing": r.pop()
            else: r[0]["result"]["program_sha256"]="f"*64
            with self.assertRaises((ValueError,KeyError)):
                analysis.analyze_records(q,c,r,b)

    def test_saved_support_tampering_is_rejected(self):
        q,c,r,b=fixture(); r[0]["result"]["score"]+=.01
        with self.assertRaises(ValueError):
            analysis.analyze_records(q,c,r,b)

    def test_wrong_baseline_pool_or_incomplete_precision_panel_rejected(self):
        for incomplete in (True,False):
            q,c,r,b=fixture()
            if incomplete: b.pop()
            else: b[0]["candidate_id"]="wrong-candidate"
            with self.assertRaises((ValueError,KeyError)):
                analysis.analyze_records(q,c,r,b)

    def test_explicit_negatives_are_distinct_from_unjudged(self):
        metric=analysis.measure(["u","p","n"]+[f"u{i}" for i in range(7)],{"p","other"},{"n"})
        self.assertEqual(metric["ap10"],.25)
        self.assertEqual(metric["explicit_negative_rate10"],.1)
        self.assertEqual(metric["unjudged_rate10"],.8)

    def test_probability_sorting_is_preserved_when_margin_has_more_resolution(self):
        q,c,r,b=fixture()
        for index,margin in ((0,1000.),(1,1001.)):
            b[index]["result"]["readouts"]["full_bf16"].update(true_logit=margin,margin=margin,score=1.)
        summary,entries,_,_=analysis.analyze_records(q,c,r,b)
        self.assertEqual(summary["baseline_probability_vs_margin_ranking_difference_count"],3)
        local=next(e for e in entries if e["query_id"]=="q00" and e["policy"]=="original20")
        self.assertEqual(local["ranking"][:2],["q00-c01","q00-c02"])

    def test_component_wordings_cannot_be_dropped_or_reassigned(self):
        q,c,r,b=fixture(); q[0]["component_id"]="isolated"
        with self.assertRaises(ValueError):
            analysis.analyze_records(q,c,r,b)


if __name__=="__main__":
    unittest.main()
