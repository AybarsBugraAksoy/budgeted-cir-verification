"""Synthetic failure-focused checks for the small paired precision probe."""
import base64
import copy
import hashlib
import math
from pathlib import Path
import sys
import unittest

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"scripts"))
import prepare_precision_probe as prep
import analyze_precision_probe as analysis


def tensor_payload(shape):
    data=b"\x80\x3f"*math.prod(shape)
    return {"dtype":"bfloat16","shape":shape,"byteorder":"little",
            "base64":base64.b64encode(data).decode(),"sha256":hashlib.sha256(data).hexdigest()}


def result_at(index,damage=False):
    base=2. if index==0 else 1.
    precise=0. if damage and index==0 else 2. if index==0 else 1.+index/1000
    lse=math.log(math.exp(base)+1)
    hidden=tensor_payload([1,1,2])
    return {"readouts":{name:{"true_logit":margin,"false_logit":0.,"margin":margin,"score":analysis.sigmoid(margin)}
                        for name,margin in (("full_bf16",base),("two_row_bf16",base),("two_row_fp32",precise))},
            "same_hidden_state":True,"tf32_disabled":True,"fp32_autocast_disabled":True,"head_bias_is_none":True,
            "hidden_dtype":"torch.bfloat16","row_bf16_dtype":"torch.bfloat16","row_fp32_dtype":"torch.float32",
            "full_vocab_dtype":"torch.bfloat16","hidden_shape":[1,1,2],"hidden_device":"cuda:0",
            "hidden_state":hidden,"hidden_sha256":hidden["sha256"],"weight_rows_sha256":"a"*64,
            "label_token_ids":{"True":0,"False":1},"full_vocab_size":2,"full_vocab_logsumexp":lse,
            "true_logprob":base-lse,"false_logprob":-lse,"label_mass":math.exp(base-lse)+math.exp(-lse),
            "global_greedy_token_id":0,"global_greedy_is_allowed":True,"global_greedy_logit":base}


def fixture(damage=False):
    queries=[]; inputs=[]; records=[]
    for component in range(6):
        for wording in range(6):
            qid=f"q{component}-{wording}"
            ids=[f"c{i}" for i in range(50)]
            queries.append({"query_id":qid,"component_id":f"group{component}","candidate_ids":ids,
                            "positives":["c0"],"negatives":[],
                            "historical_original_scores":[analysis.sigmoid(2. if i==0 else 1.) for i in range(50)]})
            for index,cid in enumerate(ids):
                source={"judgment_id":f"{qid}:{index+1:02d}","query_id":qid,"candidate_id":cid,"retrieval_rank":index+1}
                inputs.append(source)
                records.append({**source,"input_fingerprint":prep.fingerprint(source),"run_fingerprint":"b"*64,
                                "result":result_at(index,damage),"batch_stats":{"upstream_forward_count":1,"readout_count":3}})
    return queries,inputs,records


class PrecisionPreparationTests(unittest.TestCase):
    def development(self):
        return [{"query_id":f"q{g}-{i}","component_id":f"group{g}","outcome":i}
                for g in range(36) for i in range(6)]

    def test_selection_ignores_outcomes_and_input_order(self):
        original=self.development(); changed=copy.deepcopy(original)
        for row in changed:
            row["outcome"]=9999
            row["positives"]=["irrelevant-label"]
        self.assertEqual(prep.select_components(original),prep.select_components(list(reversed(changed))))
        selected=set(prep.select_components(original))
        self.assertEqual(sum(r["component_id"] in selected for r in original),36)

    def test_selection_rejects_incomplete_wording_or_component_panel(self):
        with self.assertRaises(ValueError):
            prep.select_components(self.development()[:-1])
        changed=self.development(); changed[0]["component_id"]="group1"
        with self.assertRaises(ValueError):
            prep.select_components(changed)

    def test_projection_contains_only_source_fields(self):
        row={name:name for name in prep.PROJECTION_FIELDS}
        row.update(candidate_ids=["secret"],positives=["secret"],scores=[1.],actions={})
        projection=prep.source_projection(row)
        self.assertEqual(set(projection),set(prep.PROJECTION_FIELDS))
        self.assertNotIn("secret",str(projection))

    def test_physical_shards_preserve_whole_queries_and_balance_nine(self):
        qids=[f"q{i}" for i in range(36)]
        shards=prep.shard_queries(qids)
        self.assertEqual([len(s) for s in shards],[9]*4)
        self.assertEqual(sorted(q for s in shards for q in s),sorted(qids))
        self.assertEqual(shards,prep.shard_queries(list(reversed(qids))))


class PrecisionAnalysisTests(unittest.TestCase):
    def test_margin_ranking_preserves_distinctions_when_support_saturates(self):
        values=[100.,200.]+[0.]*48
        self.assertEqual(analysis.sigmoid(values[0]),analysis.sigmoid(values[1]))
        self.assertEqual(analysis.stable_order(values,20)[:3],[1,0,2])
        self.assertEqual(analysis.stable_order([1.]*50,20),list(range(20)))

    def test_label_metrics_do_not_convert_unjudged_into_negatives(self):
        values=analysis.measure(["known","unjudged","negative"]+[f"u{i}" for i in range(7)],
                                ["known","other-positive"],["negative"])
        self.assertEqual(values["ap10"],.5)
        self.assertEqual(values["explicit_negative_rate10"],.1)
        self.assertEqual(values["unjudged_rate10"],.8)

    def test_payload_or_same_state_tampering_fails(self):
        good=result_at(0)
        analysis.validate_result(good)
        bad=copy.deepcopy(good); bad["hidden_state"]["base64"]="AAAA"
        with self.assertRaises(ValueError):
            analysis.validate_result(bad)
        bad=copy.deepcopy(good); bad["same_hidden_state"]=False
        with self.assertRaises(ValueError):
            analysis.validate_result(bad)
        bad=copy.deepcopy(good); bad["readouts"]["two_row_fp32"]["margin"]+=1
        with self.assertRaises(ValueError):
            analysis.validate_result(bad)

    def test_complete_panel_can_pass_eligibility_without_quality_improvement_claim(self):
        result,rankings,components,historical=analysis.analyze_records(*fixture())
        self.assertTrue(result["eligible_for_larger_precision_study"])
        self.assertFalse(result["eligibility_is_quality_superiority_or_efficiency_success"])
        self.assertEqual(len(rankings),36*2*3)
        self.assertEqual(len(components),6*2*3)
        self.assertEqual(len(historical),36*2)
        self.assertEqual(result["new_pointwise_forwards"],1800)
        self.assertEqual(result["answer_readouts"],5400)
        self.assertEqual(result["paired_comparisons"]["50"]["two_row_fp32_minus_full_bf16"]["mean_ap10_delta"],0.)
        self.assertNotIn("ci95",str(result))

    def test_more_resolution_with_worse_AP_fails_quality_guards(self):
        result,*_=analysis.analyze_records(*fixture(damage=True))
        self.assertTrue(all(result["technical_gate"].values()))
        self.assertFalse(result["eligible_for_larger_precision_study"])
        self.assertFalse(result["quality_guards"]["k20_mean_ap_not_lower_than_fresh_full_bf16"])
        self.assertFalse(result["quality_guards"]["k50_observed_worst_wording_ap_not_lower"])

    def test_missing_or_duplicate_collection_fails(self):
        queries,inputs,records=fixture()
        with self.assertRaises(ValueError):
            analysis.analyze_records(queries,inputs,records[:-1])
        records[-1]=copy.deepcopy(records[0])
        with self.assertRaises(ValueError):
            analysis.analyze_records(queries,inputs,records)


if __name__=="__main__":
    unittest.main()
