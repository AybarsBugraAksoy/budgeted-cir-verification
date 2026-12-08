"""Failure-focused paired-readout and collection-contract tests.

Torch tests use a small CPU BF16 model and do not require or load a GPU model.
They skip only in the documentation-only project environment lacking Torch;
the GPU environment runs every test on CPU before the study is frozen.
"""
import base64
from copy import deepcopy
import hashlib
import json
import math
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT / "src")); sys.path.insert(0,str(ROOT / "scripts"))
from paired_precision_verifier import READOUT_NAMES,binary_readout,paired_head_forward,tensor_hash,validate_payload,validate_result
import run_precision_probe as collector

try:
    import torch
except ImportError:
    torch=None


def result_fixture():
    raw=b"\0\0"*3; digest=hashlib.sha256(raw).hexdigest()
    normalizer=math.log(math.exp(1)+1+math.exp(-1))
    return {"readouts":{name:binary_readout(1.,0.) for name in READOUT_NAMES},
            "label_token_ids":{"True":0,"False":1},"full_vocab_size":3,
            "full_vocab_logsumexp":normalizer,"true_logprob":1-normalizer,"false_logprob":-normalizer,
            "label_mass":math.exp(1-normalizer)+math.exp(-normalizer),
            "global_greedy_token_id":0,"global_greedy_logit":1.,"global_greedy_is_allowed":True,
            "full_vocab_dtype":"torch.bfloat16","hidden_shape":[1,1,3],"hidden_dtype":"torch.bfloat16",
            "hidden_device":"cpu","hidden_sha256":digest,"weight_rows_sha256":"0"*64,
            "hidden_state":{"dtype":"bfloat16","shape":[1,1,3],"byteorder":"little",
                            "base64":base64.b64encode(raw).decode(),"sha256":digest},
            "same_hidden_state":True,"tf32_disabled":True,"fp32_autocast_disabled":True,"head_bias_is_none":True,
            "bf16_reduced_precision_reduction":True,"bf16_reduced_precision_reduction_unchanged":True,
            "row_bf16_dtype":"torch.bfloat16","row_fp32_dtype":"torch.float32"}


def contexts_fixture():
    query_ids=[f"q{i}" for i in range(9)]; rows=[]
    for qid in query_ids:
        for rank in range(1,51):
            rows.append({"judgment_id":f"{qid}:{rank:02d}","query_id":qid,"component_id":"group-"+qid,
                         "intent_id":"intent-"+qid,"reference_signature":"ref-"+qid,
                         "instruction":"Make it blue","reference":"/reference-"+qid+".jpg",
                         "candidate":f"/candidate-{qid}-{rank}.jpg","candidate_id":f"c{rank}","retrieval_rank":rank})
    return query_ids,rows


class PrecisionContractsTests(unittest.TestCase):
    def test_binary_margin_keeps_resolution_when_probability_saturates(self):
        self.assertEqual(binary_readout(1000.,0.)["score"],1.)
        self.assertEqual(binary_readout(1000.125,0.)["margin"],1000.125)
        self.assertEqual(binary_readout(-1000.,0.)["score"],0.)
        for value in (True,float("nan"),float("inf")):
            with self.assertRaises(ValueError):
                binary_readout(value,0.)

    def test_result_rejects_tampered_actual_support_and_precision_flags(self):
        validate_result(result_fixture())
        for mutate in (
            lambda r:r["readouts"]["two_row_fp32"].update(score=.3),
            lambda r:r.update(tf32_disabled=False),
            lambda r:r.update(row_fp32_dtype="torch.bfloat16"),
            lambda r:r.update(global_greedy_is_allowed=False),
            lambda r:r.update(label_mass=.1),
            lambda r:r.update(full_vocab_logsumexp=999),
        ):
            result=result_fixture(); mutate(result)
            with self.assertRaises(ValueError):
                validate_result(result)

    def test_exact_bf16_payload_hash_length_and_byteorder_are_required(self):
        payload=result_fixture()["hidden_state"]
        self.assertEqual(validate_payload(payload,[1,1,3]),b"\0\0"*3)
        for mutation in ({"base64":"not base64!"},{"sha256":"f"*64},{"byteorder":"big"},{"shape":[1,1,4]}):
            changed={**payload,**mutation}
            with self.assertRaises(ValueError):
                validate_payload(changed,[1,1,3])
        result=result_fixture(); result["hidden_sha256"]="f"*64
        with self.assertRaises(ValueError):
            validate_result(result)

    def test_context_boundary_excludes_labels_future_scores_and_partial_queries(self):
        qids,rows=contexts_fixture(); collector.validate_contexts(rows,qids)
        invalid=[rows[:-1]]
        for field in ("positives","original_scores"):
            changed=deepcopy(rows); changed[0][field]=["leak"]
            invalid.append(changed)
        for bad in invalid:
            with self.assertRaises(ValueError):
                collector.validate_contexts(bad,qids)
        bad=deepcopy(rows); bad[0]["candidate"]=bad[0]["reference"]
        with self.assertRaises(ValueError):
            collector.validate_contexts(bad,qids)

    def test_context_order_duplicates_and_instruction_mutation_are_rejected(self):
        qids,rows=contexts_fixture()
        for mutate in (lambda r:r.reverse(),lambda r:r[0].update(candidate_id="c2"),
                       lambda r:r[0].update(instruction="Different query")):
            bad=deepcopy(rows); mutate(bad)
            with self.assertRaises(ValueError):
                collector.validate_contexts(bad,qids)

    def test_journal_is_an_exact_validated_input_prefix(self):
        _,contexts=contexts_fixture(); context=contexts[0]
        record={**context,"run_fingerprint":"run","input_fingerprint":collector.frozen.fingerprint(context),
                "result":result_fixture(),"batch_stats":{
                    "upstream_forward_count":1,"readout_count":3,"preprocessing_seconds":.1,
                    "instrumented_upstream_forward_seconds":.2,"two_row_bf16_seconds":.01,
                    "two_row_fp32_seconds":.01,"paired_forward_and_evidence_seconds":.3,"total_scorer_wall_seconds":.4}}
        with TemporaryDirectory() as folder:
            path=Path(folder)/"actual.jsonl"
            path.write_text(json.dumps(record)+"\n")
            self.assertEqual(len(collector.load_journal(path,contexts,"run")),1)
            wrong=deepcopy(record); wrong["candidate_id"]="different"
            path.write_text(json.dumps(wrong)+"\n")
            with self.assertRaises(ValueError):
                collector.load_journal(path,contexts,"run")
            path.write_text(json.dumps(record)+"\n{" )
            with self.assertRaises(json.JSONDecodeError):
                collector.load_journal(path,contexts,"run")


@unittest.skipIf(torch is None,"Torch is absent in documentation-only environment; separate Torch CPU run required")
class PrecisionTorchTests(unittest.TestCase):
    def setUp(self):
        torch.backends.cuda.matmul.allow_tf32=False
        class Toy(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.lm_head=torch.nn.Linear(7,6,bias=False).to(dtype=torch.bfloat16)
                with torch.no_grad():
                    self.lm_head.weight.copy_(torch.tensor([[.01*(i+1)*(j+1) for j in range(7)] for i in range(6)],dtype=torch.bfloat16))
                self.calls=0
            def forward(self,toy_hidden,**kwargs):
                self.calls+=1
                return SimpleNamespace(logits=self.lm_head(toy_hidden))
        self.model=Toy().eval()
        self.hidden=torch.tensor([[[.123,.456,.789,-.123,.333,-.75,.021]]],dtype=torch.bfloat16)
        self.inputs={"toy_hidden":self.hidden}; self.ids={"True":1,"False":4}

    def test_one_forward_three_readouts_exact_shared_state_and_no_weight_mutation(self):
        weights=self.model.lm_head.weight.detach().clone(); hidden=self.hidden.clone()
        result,stats=paired_head_forward(self.model,self.inputs,self.ids,torch)
        self.assertEqual(self.model.calls,1)
        self.assertEqual(stats["upstream_forward_count"],1)
        self.assertEqual(stats["readout_count"],3)
        self.assertTrue(torch.equal(self.model.lm_head.weight,weights))
        self.assertTrue(torch.equal(self.hidden,hidden))
        self.assertEqual(result["hidden_sha256"],tensor_hash(hidden,torch))
        expected=torch.nn.functional.linear(hidden.float(),weights[[1,4]].float())[0,0].tolist()
        self.assertEqual(result["readouts"]["two_row_fp32"]["true_logit"],expected[0])
        self.assertEqual(result["readouts"]["two_row_fp32"]["false_logit"],expected[1])
        self.assertEqual(len(self.model.lm_head._forward_pre_hooks),0)
        validate_result(result)

    def test_hook_is_removed_when_original_model_forward_fails(self):
        def broken(**kwargs):
            raise RuntimeError("synthetic failure")
        self.model.forward=broken
        with self.assertRaises(RuntimeError):
            paired_head_forward(self.model,self.inputs,self.ids,torch)
        self.assertEqual(len(self.model.lm_head._forward_pre_hooks),0)

    def test_preexisting_external_hook_is_not_removed(self):
        observed=[]
        handle=self.model.lm_head.register_forward_pre_hook(lambda module,args:observed.append(True))
        paired_head_forward(self.model,self.inputs,self.ids,torch)
        self.assertEqual(len(observed),1)
        self.assertEqual(len(self.model.lm_head._forward_pre_hooks),1)
        handle.remove()

    def test_unsafe_tf32_training_dtype_and_head_bias_fail_before_forward(self):
        self.model.train()
        with self.assertRaises(ValueError):paired_head_forward(self.model,self.inputs,self.ids,torch)
        self.model.eval(); torch.backends.cuda.matmul.allow_tf32=True
        with self.assertRaises(ValueError):paired_head_forward(self.model,self.inputs,self.ids,torch)
        torch.backends.cuda.matmul.allow_tf32=False
        self.model.lm_head=self.model.lm_head.float()
        with self.assertRaises(ValueError):paired_head_forward(self.model,self.inputs,self.ids,torch)
        self.model.lm_head=self.model.lm_head.bfloat16()
        self.model.lm_head.bias=torch.nn.Parameter(torch.ones(6,dtype=torch.bfloat16))
        with self.assertRaises(ValueError):paired_head_forward(self.model,self.inputs,self.ids,torch)
        self.assertEqual(self.model.calls,0)

    def test_nonfinal_state_and_repeated_head_calls_are_rejected_and_cleaned(self):
        bad=torch.cat([self.hidden,self.hidden],dim=1)
        with self.assertRaises(ValueError):paired_head_forward(self.model,{"toy_hidden":bad},self.ids,torch)
        self.assertEqual(len(self.model.lm_head._forward_pre_hooks),0)
        def twice(toy_hidden,**kwargs):
            self.model.lm_head(toy_hidden)
            return SimpleNamespace(logits=self.model.lm_head(toy_hidden))
        self.model.forward=twice
        with self.assertRaises(ValueError):paired_head_forward(self.model,self.inputs,self.ids,torch)
        self.assertEqual(len(self.model.lm_head._forward_pre_hooks),0)


if __name__=="__main__":
    unittest.main()
