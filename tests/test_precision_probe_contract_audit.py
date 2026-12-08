"""Tamper/failure tests for the independently implemented structural guard."""
import copy
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT / "scripts"))
from precision_probe_audit_contract import (canonical,expected_contexts,expected_query,
                                           prompt_constant,verify_configuration,verify_process_ledger)


def source_fixture():
    ids=[f"candidate{i}" for i in range(50)]
    source={"query_id":"q1","component_id":"c1","intent_id":"i1","reference_signature":"ref1",
            "instruction":"Make the item blue.","candidate_ids":ids,"original_scores":[.5]*50,
            "positives":[ids[0]],"negatives":[ids[1]]}
    metadata={**source,"candidate_ids":ids+[f"extra{i}" for i in range(50)],
              "reference_image_path":"/source/ref.jpg","candidate_images":{i:f"/source/{i}.jpg" for i in ids}}
    return source,metadata


class PrecisionContractAuditTests(unittest.TestCase):
    def test_original_source_reconstruction_retains_all_fifty_ranks(self):
        source,metadata=source_fixture()
        query=expected_query(source,metadata); contexts=expected_contexts(query)
        self.assertEqual(len(contexts),50)
        self.assertEqual(contexts[0]["judgment_id"],"q1:01")
        self.assertEqual(contexts[-1]["retrieval_rank"],50)
        self.assertNotIn("positives",contexts[0])
        self.assertEqual(query["historical_original_scores"],[.5]*50)

    def test_changed_source_labels_instruction_or_candidate_order_rejected(self):
        source,metadata=source_fixture()
        for field,value in (("positives",["different"]),("instruction","Make it red."),
                            ("candidate_ids",list(reversed(metadata["candidate_ids"])))):
            altered=copy.deepcopy(metadata); altered[field]=value
            with self.assertRaises(ValueError):
                expected_query(source,altered)

    def test_original_prompt_read_as_literal_without_import_execution(self):
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/"loader.py"
            path.write_text('raise RuntimeError("must not import")\nSYSTEM_PROMPT = ("Original " "prompt")\n')
            self.assertEqual(prompt_constant(path),"Original prompt")
            path.write_text('SYSTEM_PROMPT = dynamic_value()\n')
            with self.assertRaises((ValueError,TypeError)):
                prompt_constant(path)

    def test_configuration_digest_recomputed_and_tampered_profile_rejected(self):
        expected={"seed":586,"pixels":401408,"image_sha":"a"*64}
        runtime={"bf16_reduced_precision_reduction":True,"tf32_allowed":False,"float32_matmul_precision":"highest"}
        provenance={"configuration":copy.deepcopy(expected),"run_fingerprint":canonical(expected),"runtime":runtime}
        self.assertEqual(verify_configuration(provenance,expected)[0],canonical(expected))
        provenance["configuration"]["seed"]=587
        provenance["run_fingerprint"]=canonical(provenance["configuration"])
        with self.assertRaises(ValueError):
            verify_configuration(provenance,expected)

    def test_runtime_mode_must_be_observed_and_tf32_disabled(self):
        config={"seed":586}; runtime={"bf16_reduced_precision_reduction":False,"tf32_allowed":False,"float32_matmul_precision":"highest"}
        p={"configuration":config,"run_fingerprint":canonical(config),"runtime":runtime}
        verify_configuration(p,config)
        for field,value in (("bf16_reduced_precision_reduction",None),("tf32_allowed",True)):
            changed=copy.deepcopy(p); changed["runtime"][field]=value
            with self.assertRaises(ValueError):
                verify_configuration(changed,config)

    def test_loaded_complete_process_counts_and_prefix_verified(self):
        runtime={"gpu":"synthetic"}; run="r"; pid="p"
        records=[{"batch_stats":{"process_id":pid,"batch_offset":i}} for i in range(450)]
        events=[{"event":"start","process_id":pid,"run_fingerprint":run,"already_complete":0,"pending":450},
                {"event":"model_loaded","process_id":pid,"run_fingerprint":run,"runtime":runtime},
                {"event":"complete","process_id":pid,"run_fingerprint":run,"wall_seconds":5.,"new_upstream_forwards":450}]
        self.assertEqual(verify_process_ledger(events,records,run,runtime),(1,0))
        missing_loaded=[events[0],events[2]]
        with self.assertRaises(ValueError):
            verify_process_ledger(missing_loaded,records,run,runtime)
        corrupt=copy.deepcopy(events); corrupt[-1]["new_upstream_forwards"]=449
        with self.assertRaises(ValueError):
            verify_process_ledger(corrupt,records,run,runtime)

    def test_overlapping_unterminated_or_misordered_process_rejected(self):
        start={"event":"start","process_id":"p","run_fingerprint":"r","already_complete":0,"pending":450}
        with self.assertRaises(ValueError):
            verify_process_ledger([start],[],"r",{})
        with self.assertRaises(ValueError):
            verify_process_ledger([start,{**start,"process_id":"other"}],[],"r",{})

    def test_failed_prefix_then_resume_retains_all_observations(self):
        runtime={"gpu":"synthetic","model_load_seconds":2.}; run="r"
        records=[{"batch_stats":{"process_id":"first" if i<3 else "second","batch_offset":i}} for i in range(450)]
        events=[{"event":"start","process_id":"first","run_fingerprint":run,"already_complete":0,"pending":450},
                {"event":"model_loaded","process_id":"first","run_fingerprint":run,"runtime":{**runtime,"model_load_seconds":1.}},
                {"event":"failed","process_id":"first","run_fingerprint":run,"wall_seconds":1.},
                {"event":"start","process_id":"second","run_fingerprint":run,"already_complete":3,"pending":447},
                {"event":"model_loaded","process_id":"second","run_fingerprint":run,"runtime":runtime},
                {"event":"complete","process_id":"second","run_fingerprint":run,"wall_seconds":4.,"new_upstream_forwards":447}]
        self.assertEqual(verify_process_ledger(events,records,run,runtime),(2,1))
        events[3]["already_complete"]=2
        with self.assertRaises(ValueError):
            verify_process_ledger(events,records,run,runtime)


if __name__=="__main__":
    unittest.main()
