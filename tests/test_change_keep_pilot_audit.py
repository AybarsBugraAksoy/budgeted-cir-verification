"""Failure-focused tests for the independent semantic reconstruction only."""
from copy import deepcopy
import hashlib
import json
import math
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"scripts"))
import audit_change_keep_pilot as independent


def evidence(logit):
    normalizer=math.log(math.exp(logit)+1+math.exp(-2))
    return {"true_logit":logit,"false_logit":0.,"score":1/(1+math.exp(-logit)),"margin":logit,
            "true_logprob":logit-normalizer,"false_logprob":-normalizer,"full_vocab_logsumexp":normalizer,
            "label_mass":math.exp(logit-normalizer)+math.exp(-normalizer),"label_token_ids":{"True":2514,"False":4049},
            "full_vocab_dtype":"torch.bfloat16","full_vocab_size":5000,"tf32_disabled":True,
            "bf16_reduced_precision_reduction":True,"global_greedy_token_id":2514 if logit>=0 else 4049,
            "global_greedy_logit":max(logit,0.),"global_greedy_is_allowed":True}


def synthetic_panel():
    queries=[]; contexts=[]; observed=[]; baseline=[]
    for index in range(36):
        qid=f"q{index:02d}"; component=f"g{index//6}"; ready=index<29; keep=index<16
        q={"query_id":qid,"component_id":component,"intent_id":"intent-"+component,
           "reference_signature":"ref-"+component,"instruction":"Make it blue.","reference_image_path":"/reference-"+component+".jpg",
           "candidate_ids":[f"candidate{i}" for i in range(20)],"positives":["candidate0"],"negatives":["candidate1"],
           "program_status":"ready" if ready else "fallback_original20","has_keep_channel":keep,"program_sha256":"a"*64,
           "historical_two_view40_scores":[.5]*20}
        queries.append(q)
        for rank in range(1,51):
            actual=evidence(1. if rank==1 else 0.)
            baseline.append({**{k:q[k] for k in ("query_id","component_id","intent_id","reference_signature","instruction")},
                "reference":q["reference_image_path"],"candidate_id":f"candidate{rank-1}","retrieval_rank":rank,
                "result":{"readouts":{"full_bf16":actual}}})
            if not ready or rank>20:continue
            channels=independent.CHANNELS if keep else ("change","joint_forward")
            for channel in channels:
                c={"context_id":f"{qid}:{rank:02d}:{channel}","query_id":qid,"component_id":component,
                   "intent_id":q["intent_id"],"reference_signature":q["reference_signature"],"instruction":q["instruction"],
                   "reference":q["reference_image_path"],"candidate":"/candidate.jpg","candidate_id":f"candidate{rank-1}",
                   "retrieval_rank":rank,"channel":channel,"program_sha256":q["program_sha256"]}
                contexts.append(c)
                logit=(.25 if channel=="joint_forward" else -.25 if channel=="joint_reverse" else 1.) if rank==1 else 0.
                result={**evidence(logit),"channel":channel,"program_sha256":q["program_sha256"]}
                observed.append({**c,"input_fingerprint":independent.canonical(c),"result":result})
    return queries,contexts,observed,baseline


class IndependentSemanticAuditTests(unittest.TestCase):
    def test_raw_logits_reconstruct_support_and_legal_nonanswer_greedy(self):
        result=evidence(.5)
        self.assertAlmostEqual(independent.binary_evidence(result),1/(1+math.exp(-.5)))
        result.update(global_greedy_token_id=7,global_greedy_logit=2.,global_greedy_is_allowed=False)
        self.assertGreater(independent.binary_evidence(result),.5)

    def test_arithmetic_metadata_and_non_bf16_logits_cannot_be_fabricated(self):
        for field,value in (("score",.1),("margin",3.),("label_mass",.01),("tf32_disabled",False),
                            ("true_logit",.1234567),("global_greedy_logit",2.)):
            result=evidence(.5); result[field]=value
            with self.subTest(field=field),self.assertRaises(independent.AuditError):
                independent.binary_evidence(result)

    def test_top_ten_global_rank_and_unknowns_are_distinct_from_negatives(self):
        ranking,values=independent.rank_and_measure(["negative","unknown","positive"],[.1,.2,.9],{"positive","outside"},{"negative"})
        self.assertEqual(ranking,["positive","unknown","negative"])
        self.assertEqual(values,{"ap10":.5,"explicit_negative_rate10":.1,"unjudged_rate10":.1})
        ranking,_=independent.rank_and_measure(["b","a"],[.5,.5],{"a"},set())
        self.assertEqual(ranking,["b","a"])

    def test_eight_policies_all_fallbacks_and_exact_logical_costs(self):
        q,c,r,b=synthetic_panel()
        analysis,rankings,components,diagnostics=independent.reconstruct_policies(q,c,r,b)
        self.assertEqual((len(rankings),len(components),len(diagnostics)),(288,48,1800))
        self.assertEqual(set(analysis["summaries"]),set(independent.POLICIES))
        for policy in ("change_keep_min","joint_mean_matched","joint_min_matched"):
            self.assertEqual(analysis["summaries"][policy]["logical_judgments"],1040)
        self.assertEqual(analysis["summaries"]["joint_single"]["logical_judgments"],720)
        by={(x["query_id"],x["policy"]):x for x in rankings}
        for query in q[29:]:
            baseline=by[query["query_id"],"original20"]
            for policy in ("change_keep_min","joint_single","joint_mean_matched","joint_min_matched"):
                actual=by[query["query_id"],policy]
                self.assertTrue(actual["fallback_original20"])
                self.assertEqual(actual["ranking"],baseline["ranking"])
                self.assertEqual(actual["logical_judgments"],20)
        self.assertFalse(analysis["pilot_eligibility_is_superiority_or_efficiency_confirmation"])

    def test_duplicate_missing_or_wrong_program_contexts_fail(self):
        q,c,r,b=synthetic_panel()
        for mutate in (lambda rows:rows.pop(),lambda rows:rows.__setitem__(0,deepcopy(rows[1])),
                       lambda rows:rows[0]["result"].update(program_sha256="f"*64)):
            changed=deepcopy(r); mutate(changed)
            with self.assertRaises((independent.AuditError,KeyError)):
                independent.reconstruct_policies(q,c,changed,b)

    def test_min_control_differs_from_mean_and_empty_keep_is_neutral(self):
        q,c,r,b=synthetic_panel()
        _,rankings,_,_=independent.reconstruct_policies(q,c,r,b)
        by={(x["query_id"],x["policy"]):x for x in rankings}
        self.assertNotEqual(by["q00","joint_min_matched"]["ranking"],by["q00","joint_mean_matched"]["ranking"])
        for qid in ("q16","q28"):
            self.assertEqual(by[qid,"joint_min_matched"]["ranking"],by[qid,"joint_single"]["ranking"])
            self.assertEqual(by[qid,"joint_mean_matched"]["ranking"],by[qid,"joint_single"]["ranking"])

    def test_six_part_gate_cannot_pass_when_matched_min_control_ties(self):
        summaries={name:{"mean_ap10":.20,"worst_wording_ap10":.10,"explicit_negative_rate10":.05}
                   for name in independent.POLICIES}
        summaries["change_keep_min"]["mean_ap10"]=.22
        gate=independent.independent_gate(summaries)
        self.assertEqual(len(gate),6); self.assertTrue(all(gate.values()))
        summaries["joint_min_matched"]["mean_ap10"]=.22
        gate=independent.independent_gate(summaries)
        self.assertFalse(gate["mean_AP_strictly_above_matched_joint_min"])
        self.assertEqual(sum(gate.values()),5)

    def test_utf8_canonical_hash_and_json_duplicate_keys(self):
        source={"instruction":"blå jacket"}
        expected=hashlib.sha256(json.dumps(source,sort_keys=True,ensure_ascii=False,separators=(",",":")).encode()).hexdigest()
        self.assertEqual(independent.canonical(source),expected)
        with self.assertRaises(independent.AuditError):independent.decode('{"x":1,"x":2}')
        with self.assertRaises(independent.AuditError):independent.decode('{"x":NaN}')

    def test_protocol_sidecar_and_actual_bound_source_tampering_fail(self):
        with TemporaryDirectory() as folder:
            p=Path(folder); source=p/"source.txt"; source.write_text("closed")
            protocol=p/"protocol.json"
            record={"source_artifacts":[{"path":str(source),"sha256":independent.sha(source)},
                {"path":independent.__file__,"sha256":independent.sha(independent.__file__)}]}
            protocol.write_text(json.dumps(record)); protocol.with_suffix(".sha256").write_text(independent.sha(protocol)+" protocol.json\n")
            independent.verify_protocol(protocol)
            source.write_text("changed")
            with self.assertRaises(independent.AuditError):independent.verify_protocol(protocol)

    def test_process_events_reject_overlap_backwards_time_and_unclosed_run(self):
        runtime={"torch":"fixed","model_load_seconds":1.}
        def event(kind,time,pid="p"):
            row={"event":kind,"utc":f"2026-11-23T00:00:{time:02d}+00:00","process_id":pid,"run_fingerprint":"run","shard_id":0}
            if kind=="model_loaded":row["runtime"]=runtime
            return row
        events=[event("start",0),event("model_loaded",1),event("complete",3)]
        self.assertEqual(len(independent.process_ledger(events,"run",0,runtime)),1)
        for bad in ([event("start",0),event("start",1,"other"),event("complete",3)],
                    [event("start",2),event("model_loaded",1),event("complete",3)],events[:-1]):
            with self.assertRaises(independent.AuditError):independent.process_ledger(bad,"run",0,runtime)


if __name__=="__main__":
    unittest.main()
