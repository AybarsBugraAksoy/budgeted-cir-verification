"""Semantic-channel boundary tests and actual Torch BF16 tests on CPU.

The documentation environment skips Torch cases only when Torch is absent.
The GPU software environment runs the identical toy-model tests on CPU; no
checkpoint, CUDA allocation or model inference service is required.
"""
from copy import deepcopy
import json
import math
from pathlib import Path
import sys
from types import SimpleNamespace
from tempfile import TemporaryDirectory
import unittest

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT / "src"))
sys.path.insert(0,str(ROOT / "scripts"))
from change_keep_program import SCHEMA_VERSION,canonical_sha256,instruction_sha256,make_requirement
from change_keep_verifier import (
    ANSWER_IDS,CHANNELS,full_bf16_forward,messages,predicate_text,
    validate_context_program,validate_prompt,validate_result,
)
import run_change_keep_pilot as collector

try:
    import torch
except ImportError:
    torch=None


def prompt_fixture():
    return json.loads((ROOT / "prompts/change_keep_v1.json").read_text())


def source_fixture(keep=True):
    instruction="Make the jacket blue and keep its hood."
    program={
        "schema_version":SCHEMA_VERSION,"query_id":"synthetic-q1","component_id":"synthetic-c1",
        "source":{"instruction":instruction,"instruction_sha256":instruction_sha256(instruction),
                  "reference_signature":"synthetic-reference","reference_image_path":"/synthetic/reference.jpg",
                  "reference_image_sha256":"a"*64,"projection_path":"synthetic_projection.jsonl",
                  "projection_sha256":"b"*64},
        "requested_changes":[make_requirement("edit-blue","The jacket is blue.",instruction,"Make the jacket blue",
                                               "The reference identifies the jacket being modified.")],
        "required_keeps":[make_requirement("retain-hood","The jacket retains its hood.",instruction,"keep its hood")]
                            if keep else [],
        "unresolved":[],"status":"ready","fallback_reason":"",
        "authoring":{"method":"AI-authored from source-only projection and reference image",
                     "independent_human_certification":False,"new_neural_planning_calls":0,
                     "planning_latency_measured":False,"author":"AUTHOR_METADATA_MUST_NOT_REACH_PROMPT"},
        "review":{"status":"accepted_ai_source_only","independent_human_review":False,
                  "notes":["Synthetic source-only review."],"reviewer":"REVIEW_METADATA_MUST_NOT_REACH_PROMPT"},
    }
    context={"context_id":"synthetic-q1:01:change","query_id":"synthetic-q1","component_id":"synthetic-c1",
             "intent_id":"synthetic-intent","reference_signature":"synthetic-reference",
             "instruction":instruction,"reference":"/synthetic/reference.jpg","candidate":"/synthetic/candidate.jpg",
             "candidate_id":"candidate1","retrieval_rank":1,"channel":"change",
             "program_sha256":canonical_sha256(program)}
    return context,program


def in_channel(context,channel):
    return {**context,"channel":channel,"context_id":f"{context['query_id']}:01:{channel}"}


def result_fixture():
    # A nonanswer vocabulary token is genuinely the greedy token. Its presence
    # is logged rather than silently discarding this valid conditional score.
    normalizer=math.log(math.exp(1.)+1.+math.exp(1.5))
    return {"score":1/(1+math.exp(-1.)),"margin":1.,"true_logit":1.,"false_logit":0.,
            "true_logprob":1.-normalizer,"false_logprob":-normalizer,"full_vocab_logsumexp":normalizer,
            "label_mass":math.exp(1.-normalizer)+math.exp(-normalizer),
            "label_token_ids":{"True":0,"False":1},"full_vocab_size":3,"full_vocab_dtype":"torch.bfloat16",
            "global_greedy_token_id":2,"global_greedy_logit":1.5,"global_greedy_is_allowed":False,
            "tf32_disabled":True,"bf16_reduced_precision_reduction":True}


def driver_fixture():
    contexts=[]; programs={}
    for index in range(6):
        seed,program=source_fixture()
        qid=f"synthetic-q{index:02d}"; component=f"synthetic-c{index:02d}"
        program["query_id"]=qid; program["component_id"]=component
        programs[qid]=program
        for channel in CHANNELS:
            for rank in range(1,16 if channel=="joint_reverse" else 21):
                contexts.append({**seed,"context_id":f"{qid}:{rank:02d}:{channel}","query_id":qid,
                    "component_id":component,"channel":channel,"candidate_id":f"candidate{rank}",
                    "candidate":f"/synthetic/candidate-{rank}.jpg","retrieval_rank":rank,
                    "program_sha256":canonical_sha256(program)})
    contexts.sort(key=lambda c:c["context_id"])
    return contexts,programs,[c["context_id"] for c in contexts]


class ChangeKeepPromptTests(unittest.TestCase):
    def test_exact_prompt_channel_and_answer_contract(self):
        prompt=prompt_fixture(); validate_prompt(prompt)
        self.assertEqual(set(prompt["channels"]),set(CHANNELS))
        self.assertEqual(prompt["answer_token_ids"],ANSWER_IDS)
        for field in ("system_prompt","user_template"):
            self.assertEqual(prompt["channels"]["joint_forward"][field],prompt["channels"]["joint_reverse"][field])

    def test_prompt_rejects_unknown_labels_placeholder_and_joint_content_changes(self):
        for mutate in (
            lambda p:p.update(labels=["yes","no"]),
            lambda p:p["answer_token_ids"].update({"True":17}),
            lambda p:p["channels"]["change"].update(user_template="{instruction} {clauses} {unexpected}"),
            lambda p:p["channels"]["change"].update(clause_order=["required_keeps"]),
            lambda p:p["channels"]["joint_reverse"].update(system_prompt="Changed criterion"),
        ):
            p=prompt_fixture(); mutate(p)
            with self.assertRaises(ValueError):
                validate_prompt(p)

    def test_change_and_keep_predicate_lists_are_distinct_and_metadata_is_absent(self):
        context,program=source_fixture(); prompt=prompt_fixture()
        change=messages(context,program,prompt)
        keep=messages(in_channel(context,"keep"),program,prompt)
        change_user=change[1]["content"][-1]["text"]
        keep_user=keep[1]["content"][-1]["text"]
        self.assertIn(context["instruction"],change_user)
        self.assertIn(context["instruction"],keep_user)
        self.assertIn("Predicate (edit-blue): The jacket is blue.",change_user)
        self.assertNotIn("Predicate (retain-hood)",change_user)
        self.assertIn("Predicate (retain-hood): The jacket retains its hood.",keep_user)
        self.assertNotIn("Predicate (edit-blue)",keep_user)
        for source_messages in (change,keep):
            serialized=json.dumps(source_messages)
            self.assertNotIn("AUTHOR_METADATA_MUST_NOT_REACH_PROMPT",serialized)
            self.assertNotIn("REVIEW_METADATA_MUST_NOT_REACH_PROMPT",serialized)
            self.assertEqual(sum(item.get("type")=="image" for item in source_messages[1]["content"]),2)
        self.assertIn("ONLY",change[0]["content"])
        self.assertIn("ONLY",keep[0]["content"])

    def test_joint_controls_have_identical_predicates_in_reversed_group_order(self):
        context,program=source_fixture(); prompt=prompt_fixture()
        forward=messages(in_channel(context,"joint_forward"),program,prompt)
        reverse=messages(in_channel(context,"joint_reverse"),program,prompt)
        self.assertEqual(forward[0],reverse[0])
        a=forward[1]["content"][-1]["text"]; b=reverse[1]["content"][-1]["text"]
        change="Predicate (edit-blue)"; keep="Predicate (retain-hood)"
        self.assertLess(a.index(change),a.index(keep))
        self.assertLess(b.index(keep),b.index(change))
        for phrase in ("The jacket is blue.","The jacket retains its hood.",context["instruction"]):
            self.assertEqual(a.count(phrase),b.count(phrase))

    def test_program_source_hash_and_review_mismatches_fail_before_messages(self):
        context,program=source_fixture(); prompt=prompt_fixture()
        for mutate_context,mutate_program in (
            (lambda c:c.update(program_sha256="f"*64),lambda p:None),
            (lambda c:c.update(instruction="Make the jacket red."),lambda p:None),
            (lambda c:c.update(reference="/another/reference.jpg"),lambda p:None),
            (lambda c:None,lambda p:p["review"].update(status="pending")),
        ):
            c,p=deepcopy(context),deepcopy(program); mutate_context(c); mutate_program(p)
            with self.assertRaises(ValueError):
                messages(c,p,prompt)

    def test_fallback_never_enters_new_model_channels(self):
        context,program=source_fixture()
        program.update(status="fallback_original20",fallback_reason="Synthetic unresolved attribute")
        program["review"]["status"]="fallback_ai_source_only"
        context["program_sha256"]=canonical_sha256(program)
        for channel in CHANNELS:
            with self.assertRaises(ValueError):
                validate_context_program(in_channel(context,channel),program)

    def test_empty_keep_skips_keep_and_reverse_without_losing_change(self):
        context,program=source_fixture(keep=False); prompt=prompt_fixture()
        for channel in ("change","joint_forward"):
            rendered=messages(in_channel(context,channel),program,prompt)
            self.assertIn("The jacket is blue.",rendered[1]["content"][-1]["text"])
            self.assertNotIn("REQUIRED RETAINED PROPERTIES:",rendered[1]["content"][-1]["text"])
        for channel in ("keep","joint_reverse"):
            with self.assertRaises(ValueError):
                messages(in_channel(context,channel),program,prompt)
        with self.assertRaises(ValueError):
            predicate_text(program,["required_keeps"])

    def test_reference_evidence_stays_explanatory_and_exact_span_is_retained(self):
        context,program=source_fixture()
        text=messages(context,program,prompt_fixture())[1]["content"][-1]["text"]
        self.assertIn("Supporting instruction span: Make the jacket blue",text)
        self.assertIn("Explanatory reference observation (not an additional requirement)",text)
        self.assertIn("The reference identifies the jacket being modified.",text)


class ChangeKeepEvidenceTests(unittest.TestCase):
    def test_valid_nonanswer_greedy_is_recorded_and_not_filtered(self):
        result=result_fixture(); validate_result(result)
        self.assertFalse(result["global_greedy_is_allowed"])
        self.assertGreater(result["score"],.7)

    def test_logit_support_normalizer_mass_and_greedy_tampering_are_rejected(self):
        for field,value in (("score",.2),("margin",2.),("full_vocab_logsumexp",999.),
                            ("label_mass",.01),("global_greedy_is_allowed",True),
                            ("global_greedy_logit",-.1),("global_greedy_token_id",99),
                            ("full_vocab_dtype","torch.float32"),("tf32_disabled",False),
                            ("bf16_reduced_precision_reduction",None)):
            result=result_fixture(); result[field]=value
            with self.subTest(field=field),self.assertRaises(ValueError):
                validate_result(result)

    def test_booleans_nonfinite_logits_and_invalid_answer_ids_fail(self):
        for field,value in (("score",True),("true_logit",float("nan")),("false_logit",float("inf")),
                            ("full_vocab_size",True),("label_token_ids",{"True":0,"False":0})):
            result=result_fixture(); result[field]=value
            with self.subTest(field=field),self.assertRaises(ValueError):
                validate_result(result)

    def test_allowed_greedy_row_requires_its_exact_answer_logit(self):
        result=result_fixture()
        result.update(global_greedy_token_id=0,global_greedy_is_allowed=True,global_greedy_logit=2.)
        with self.assertRaises(ValueError):
            validate_result(result)


class ChangeKeepCollectorTests(unittest.TestCase):
    def baseline_fixture(self,root):
        root=Path(root); precision=root/"precision"; semantic=root/"semantic"
        precision.mkdir(); semantic.mkdir()
        write=lambda path,value:path.write_text(json.dumps(value)+"\n")
        protocol=precision/"protocol.json"; write(protocol,{"study":"synthetic precision test"})
        digest=collector.sha(protocol); protocol.with_suffix(".sha256").write_text(digest+"  protocol.json\n")
        query_ids=[f"synthetic-q{i:02d}" for i in range(36)]
        caches=[]
        for i in range(4):
            path=precision/f"synthetic-cache{i}.jsonl"; path.write_text("synthetic test bytes\n"); caches.append(path)
        write(precision/"manifest.json",{"query_ids":query_ids,"expected_judgments":1800,
              "shards":[{"cache_path":str(path)} for path in caches]})
        analysis=precision/"analysis_summary.json"
        write(analysis,{"status":"PASS","protocol_sha256":digest,
                        "source_artifacts":[{"path":str(path),"sha256":collector.sha(path)} for path in caches]})
        audit=precision/"independent_audit.json"
        write(audit,{"status":"PASS","protocol_sha256":digest,"analysis_sha256":collector.sha(analysis),
                     "queries":36,"new_physical_forward_evaluations":1800,
                     "actual_final_states_and_checkpoint_rows_verified":True,
                     "selected_FP32_dot_products_independently_checked":True,
                     "all_rankings_quality_metrics_and_gate_reconstructed":True,
                     "eligible_for_larger_precision_study":False})
        write(semantic/"baseline_descriptor.json",{"directory":str(precision)})
        closure={"status":"PASS","precision_protocol_sha256":digest,"readout":"full_bf16",
                 "query_ids":query_ids,"expected_judgments":1800,
                 "precision_analysis":{"path":str(analysis),"sha256":collector.sha(analysis)},
                 "precision_independent_audit":{"path":str(audit),"sha256":collector.sha(audit)},
                 "cache_paths":[str(path) for path in caches],
                 "source_artifacts":[{"path":str(path),"sha256":collector.sha(path)} for path in [protocol,analysis,audit,*caches]]}
        path=semantic/"baseline_closure.json"; write(path,closure)
        return path,{"query_ids":query_ids},{path,protocol,analysis,audit,*caches},closure

    def test_actual_baseline_closure_requires_integrity_not_precision_success(self):
        with TemporaryDirectory() as folder:
            path,central,bound,closure=self.baseline_fixture(folder)
            self.assertEqual(collector.validate_baseline_closure(path,central,bound),closure)
            for field,value in (("readout","two_row_fp32"),("status","PLANNED"),("expected_judgments",0)):
                bad=deepcopy(closure); bad[field]=value; path.write_text(json.dumps(bad))
                with self.assertRaises(ValueError):
                    collector.validate_baseline_closure(path,central,bound)
            path.write_text(json.dumps(closure))
            with self.assertRaises(ValueError):
                collector.validate_baseline_closure(path,central,bound-{Path(closure["cache_paths"][0])})

    def test_baseline_source_tampering_and_failed_independent_audit_block_collection(self):
        with TemporaryDirectory() as folder:
            path,central,bound,closure=self.baseline_fixture(folder)
            cache=Path(closure["cache_paths"][0]); saved=cache.read_text(); cache.write_text("changed")
            with self.assertRaises(ValueError):
                collector.validate_baseline_closure(path,central,bound)
            cache.write_text(saved)
            audit=Path(closure["precision_independent_audit"]["path"])
            failed=json.loads(audit.read_text()); failed["status"]="FAIL"; audit.write_text(json.dumps(failed))
            digest=collector.sha(audit); closure["precision_independent_audit"]["sha256"]=digest
            for artifact in closure["source_artifacts"]:
                if Path(artifact["path"])==audit:artifact["sha256"]=digest
            path.write_text(json.dumps(closure))
            with self.assertRaises(ValueError):
                collector.validate_baseline_closure(path,central,bound)

    def test_exact_context_shard_rejects_labels_missing_rows_and_candidate_drift(self):
        contexts,programs,ids=driver_fixture()
        self.assertEqual(len(contexts),450)
        collector.validate_contexts(contexts,programs,ids)
        drift=deepcopy(contexts); drift[0]["candidate_id"]="another-candidate"
        leaked=deepcopy(contexts); leaked[0]["positives"]=["leak"]
        for bad in (contexts[:-1],drift,leaked):
            with self.assertRaises(ValueError):
                collector.validate_contexts(bad,programs,ids)

    def test_journal_requires_exact_input_prefix_and_matching_channel(self):
        contexts,_,_=driver_fixture(); context=contexts[0]
        result=result_fixture(); result.update(label_token_ids=ANSWER_IDS,full_vocab_size=5000,
            channel=context["channel"],program_sha256=context["program_sha256"],rendered_prompt_sha256="a"*64)
        record={**context,"run_fingerprint":"synthetic-run","input_fingerprint":collector.frozen.fingerprint(context),
                "result":result,"batch_stats":{"batch_size":1,"upstream_forward_count":1,"preprocessing_seconds":.1,
                    "gpu_forward_and_readout_seconds":.2,"total_scorer_wall_seconds":.3}}
        with TemporaryDirectory() as folder:
            path=Path(folder)/"observations.jsonl"
            path.write_text(json.dumps(record)+"\n")
            self.assertEqual(len(collector.load_journal(path,contexts,"synthetic-run")),1)
            wrong=deepcopy(record); wrong["result"]["channel"]="keep"
            path.write_text(json.dumps(wrong)+"\n")
            with self.assertRaises(ValueError):collector.load_journal(path,contexts,"synthetic-run")
            path.write_text(json.dumps(record)+"\n{")
            with self.assertRaises(json.JSONDecodeError):collector.load_journal(path,contexts,"synthetic-run")


@unittest.skipIf(torch is None,"Torch absent in documentation environment; separate Torch CPU run required")
class ChangeKeepTorchTests(unittest.TestCase):
    def setUp(self):
        self.prior_tf32=torch.backends.cuda.matmul.allow_tf32
        torch.backends.cuda.matmul.allow_tf32=False
        class Toy(torch.nn.Module):
            def __init__(self):
                super().__init__(); self.calls=0; self.kwargs=None
                self.lm_head=torch.nn.Linear(7,6,bias=False).to(dtype=torch.bfloat16)
                with torch.no_grad():
                    self.lm_head.weight.copy_(torch.arange(42,dtype=torch.float32).reshape(6,7).div(100).to(torch.bfloat16))
            def forward(self,toy_hidden,**kwargs):
                self.calls+=1; self.kwargs=kwargs
                return SimpleNamespace(logits=self.lm_head(toy_hidden))
        self.model=Toy().eval()
        self.hidden=torch.tensor([[[.1,.2,-.3,.5,-.9,.04,.7]]],dtype=torch.bfloat16)
        self.inputs={"toy_hidden":self.hidden}; self.ids={"True":1,"False":4}

    def tearDown(self):
        torch.backends.cuda.matmul.allow_tf32=self.prior_tf32

    def test_one_original_full_bf16_forward_and_weights_unchanged(self):
        weights=self.model.lm_head.weight.detach().clone(); original=self.hidden.clone()
        expected=torch.nn.functional.linear(self.hidden,weights)[0,0].float()
        result=full_bf16_forward(self.model,self.inputs,self.ids,torch)
        self.assertEqual(self.model.calls,1)
        self.assertEqual(self.model.kwargs,{"use_cache":False,"return_dict":True,"logits_to_keep":1})
        self.assertEqual(result["true_logit"],expected[1].item())
        self.assertEqual(result["false_logit"],expected[4].item())
        self.assertEqual(result["full_vocab_dtype"],"torch.bfloat16")
        self.assertTrue(torch.equal(self.model.lm_head.weight,weights))
        self.assertTrue(torch.equal(self.hidden,original))
        validate_result(result)

    def test_train_mode_tf32_and_changed_model_dtype_fail_before_forward(self):
        self.model.train()
        with self.assertRaises(ValueError):full_bf16_forward(self.model,self.inputs,self.ids,torch)
        self.model.eval(); torch.backends.cuda.matmul.allow_tf32=True
        with self.assertRaises(ValueError):full_bf16_forward(self.model,self.inputs,self.ids,torch)
        torch.backends.cuda.matmul.allow_tf32=False; self.model.lm_head=self.model.lm_head.float()
        with self.assertRaises(ValueError):full_bf16_forward(self.model,self.inputs,self.ids,torch)
        self.assertEqual(self.model.calls,0)

    def test_nonfinite_float32_or_multiple_token_outputs_are_rejected(self):
        for dtype,nonfinite in ((torch.bfloat16,True),(torch.float32,False)):
            values=torch.zeros((1,1,6),dtype=dtype)
            if nonfinite:values[0,0,0]=float("nan")
            self.model.forward=lambda **kwargs:SimpleNamespace(logits=values)
            with self.assertRaises(ValueError):full_bf16_forward(self.model,self.inputs,self.ids,torch)
        self.model.forward=lambda **kwargs:SimpleNamespace(logits=torch.zeros((1,2,6),dtype=torch.bfloat16))
        with self.assertRaises(ValueError):full_bf16_forward(self.model,self.inputs,self.ids,torch)

    def test_invalid_selected_rows_do_not_become_conditional_supports(self):
        for ids in ({"True":1},{"True":1,"False":1},{"True":True,"False":4},{"True":1,"False":7}):
            with self.assertRaises(ValueError):full_bf16_forward(self.model,self.inputs,ids,torch)


if __name__=="__main__":
    unittest.main()
