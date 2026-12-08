"""Failure-focused tests for the source-program and evidence-channel boundary."""
import copy
import sys
from pathlib import Path
import unittest

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT / "src"))
from change_keep_program import (
    SCHEMA_VERSION, canonical_sha256, channel_instructions, combine_supports,
    instruction_sha256, judgment_budget, make_requirement, validate_program,
)


def fixture(keep=True):
    instruction="Make the jacket blue and keep its hood."
    projection={"query_id":"synthetic1","component_id":"component1","reference_signature":"ref1",
                "reference_image_path":"/synthetic/reference.jpg","instruction":instruction}
    program={"schema_version":SCHEMA_VERSION,"query_id":"synthetic1","component_id":"component1",
             "source":{**{name:projection[name] for name in ("instruction","reference_signature","reference_image_path")},
                       "instruction_sha256":instruction_sha256(instruction),"reference_image_sha256":"a"*64,
                       "projection_path":"synthetic_projection.jsonl","projection_sha256":"b"*64},
             "requested_changes":[make_requirement("change1","The jacket is blue.",instruction,"Make the jacket blue")],
             "required_keeps":[make_requirement("keep1","The jacket retains its hood.",instruction,"keep its hood")] if keep else [],
             "unresolved":[],"status":"ready","fallback_reason":"",
             "authoring":{"method":"AI-authored from source-only projection and reference image",
                          "independent_human_certification":False,"new_neural_planning_calls":0,
                          "planning_latency_measured":False},
             "review":{"status":"pending","independent_human_review":False}}
    return projection,program


class ChangeKeepProgramTests(unittest.TestCase):
    def test_valid_program_keeps_exact_instruction_and_separate_channels(self):
        projection,program=fixture()
        validate_program(program,projection,reference_image_sha256="a"*64)
        channels=channel_instructions(program)
        self.assertIn(projection["instruction"],channels["change"])
        self.assertIn(projection["instruction"],channels["keep"])
        self.assertIn("jacket is blue",channels["change"])
        self.assertIn("retains its hood",channels["keep"])
        self.assertEqual(judgment_budget(program),40)
        self.assertEqual(combine_supports(program,.9,.2),.2)

    def test_source_projection_rejects_candidate_and_public_label_fields(self):
        projection,program=fixture()
        for name in ("positives","negatives","candidate_ids","scores"):
            leaked={**projection,name:["secret"]}
            with self.assertRaises(ValueError):
                validate_program(program,leaked)
        program["candidate_scores"]=[.9]
        with self.assertRaises(ValueError):
            validate_program(program,projection)

    def test_editing_source_instruction_or_reference_bytes_fails(self):
        projection,program=fixture()
        altered={**projection,"instruction":"Make the jacket red and keep its hood."}
        with self.assertRaises(ValueError):
            validate_program(program,altered)
        with self.assertRaises(ValueError):
            validate_program(program,projection,reference_image_sha256="c"*64)
        program["source"]["instruction_sha256"]="c"*64
        with self.assertRaises(ValueError):
            validate_program(program,projection)

    def test_nonexistent_or_misaligned_support_spans_fail(self):
        projection,program=fixture()
        with self.assertRaises(ValueError):
            make_requirement("x","Keep the background white.",projection["instruction"],"background")
        program["required_keeps"][0]["span_start"]+=1
        with self.assertRaises(ValueError):
            validate_program(program,projection)

    def test_reference_only_observation_cannot_create_hard_keep(self):
        projection,program=fixture()
        program["required_keeps"][0]["support_kind"]="reference_observation_only"
        program["required_keeps"][0]["reference_observation"]="The reference background looks white."
        with self.assertRaises(ValueError):
            validate_program(program,projection)

    def test_empty_keep_skips_channel_and_uses_neutral_value(self):
        projection,program=fixture(keep=False)
        validate_program(program,projection)
        self.assertIsNone(channel_instructions(program)["keep"])
        self.assertEqual(judgment_budget(program),20)
        self.assertEqual(combine_supports(program,.6),.6)
        with self.assertRaises(ValueError):
            combine_supports(program,.6,.9)

    def test_ambiguous_required_meaning_requires_fallback_and_keeps_input(self):
        projection,program=fixture()
        program["unresolved"]=[{"issue":"Requested relation cannot be identified.","blocks_execution":True}]
        with self.assertRaises(ValueError):
            validate_program(program,projection)
        program["status"]="fallback_original20"; program["fallback_reason"]="Unresolved requested relation"
        validate_program(program,projection)
        self.assertEqual(channel_instructions(program),{"change":None,"keep":None})
        self.assertEqual(judgment_budget(program),20)
        with self.assertRaises(ValueError):
            combine_supports(program,.5,.5)

    def test_required_keep_missing_support_and_invalid_supports_fail(self):
        _,program=fixture()
        with self.assertRaises(ValueError):
            combine_supports(program,.8)
        for invalid in (True,float("nan"),float("inf"),-.1,1.1,".5"):
            with self.assertRaises(ValueError):
                combine_supports(program,invalid,.5)

    def test_review_requires_explicit_status_and_raw_provenance(self):
        projection,raw=fixture()
        with self.assertRaises(ValueError):
            validate_program(raw,projection,require_review=True)
        reviewed=copy.deepcopy(raw)
        reviewed["review"]={"status":"accepted_ai_source_only","independent_human_review":False,
                            "notes":["Exact source spans and no unsupported retained properties."],
                            "raw_program_sha256":canonical_sha256(raw)}
        validate_program(reviewed,projection,raw_program=raw,require_review=True)
        changed=copy.deepcopy(raw); changed["requested_changes"][0]["predicate"]="The jacket is red."
        with self.assertRaises(ValueError):
            validate_program(reviewed,projection,raw_program=changed,require_review=True)
        reviewed["authoring"]["independent_human_certification"]=True
        with self.assertRaises(ValueError):
            validate_program(reviewed,projection,require_review=True)

    def test_duplicate_requirement_identity_and_empty_ready_changes_fail(self):
        projection,program=fixture()
        program["required_keeps"][0]["id"]="change1"
        with self.assertRaises(ValueError):
            validate_program(program,projection)
        program["required_keeps"]=[]; program["requested_changes"]=[]
        with self.assertRaises(ValueError):
            validate_program(program,projection)


if __name__=="__main__":
    unittest.main()
