"""Synthetic held-out protocol/shard tests; no model inference or result claims."""
import copy
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
import prepare_development_shards as io
import prepare_heldout_shards as heldout
from heldout_contracts import load_protocol, require_runtime_profile
import curate_heldout_rewrites as curator
from test_development_shards import fixture as development_fixture, write_rows


def fixture(root):
    paths = development_fixture(root)
    actual = io.read_rows(paths["source"])
    expected = io.read_rows(paths["expected_queries"])
    audited = io.read_rows(paths["strict_manifest"])
    for data in (actual, expected, audited):
        extra = []
        for i, row in enumerate(data[:6]):
            new = copy.deepcopy(row)
            new.update(query_id=f"{24+i:05d}", intent_id="intent_4", instruction=f"Another modification, wording {i}.")
            if "normalized_query_id" in new:
                new["normalized_query_id"] = new["query_id"]
            extra.append(new)
        data.extend(extra)
        for row in data:
            row["split"] = "heldout"
    audited.append({**copy.deepcopy(audited[0]), "query_id": "dev_only", "normalized_query_id": "dev_only",
                    "intent_id": "dev_intent", "reference_group": "dev_group", "component_id": "dev_group", "split": "development"})
    write_rows(paths["source"], actual)
    write_rows(paths["expected_queries"], expected)
    write_rows(paths["strict_manifest"], audited)
    score = {"model_id": "synthetic", "model_revision": "a"*40, "model_path": "/synthetic/model",
        "system_prompt": "synthetic score prompt", "dtype": "bfloat16", "attention_implementation": "sdpa",
        "min_pixels": 200704, "max_pixels": 401408, "seed": 586, "batch_size": 2,
        "script_sha256": "s"*64, "model_files": {}, "packages": {"all": "synthetic"}}
    gen = {"model_id": "synthetic", "model_revision": "a"*40, "system_prompt": "synthetic rewrite prompt",
        "rewrite_system_sha256": hashlib.sha256(b"synthetic rewrite prompt").hexdigest(),
        "max_new_tokens": 160, "enforce_anchor_gate": False, "dtype": "bfloat16",
        "attention_implementation": "sdpa", "seed": 586, "script_sha256": "s"*64, "packages": {"all": "synthetic"}}
    dev = root/"development_reference.json"
    runtime = {"torch": "synthetic", "transformers": "synthetic", "cuda": "synthetic",
               "cudnn": 1, "gpu_name": "synthetic_no_GPU"}
    dev.write_text(json.dumps({"common_score_profile": score, "common_generation_profile": gen,
                              "common_runtime_profile": runtime}))
    rubric = root/"rubric.txt"
    rubric.write_text("Synthetic source-only review contract.")
    protocol = {"split": "heldout", "expected_inputs": 30, "expected_intents": 5,
        "expected_reference_components": 4, "shard_count": 4, "seed": 586,
        "strict_manifest_sha256": io.sha256(paths["strict_manifest"]),
        "expected_queries_sha256": io.sha256(paths["expected_queries"]),
        "release_index_sha256": io.sha256(paths["index_signatures"]),
        "development_merge_provenance": {"path": str(dev), "sha256": io.sha256(dev)},
        "common_generation_profile": gen, "common_score_profile": score,
        "common_runtime_profile": runtime,
        "frozen_files": {"src/budgeted_cir.py": io.sha256(io.ROOT/"src/budgeted_cir.py")},
        "review_rubric": {"path": str(rubric), "sha256": io.sha256(rubric)},
        "primary_hypothesis": {"controls": ["random", "entropy", "head_margin"], "metric": "worst_wording_ap10",
            "all_lower_bounds_strictly_positive": True, "mean_noninferiority_control": "entropy", "mean_noninferiority_margin": -.01},
        "bootstrap_replicates": 2000, "random_seeds": 10}
    protocol_path = root/"protocol.json"
    protocol_path.write_text(json.dumps(protocol))
    protocol_path.with_suffix(".sha256").write_text(io.sha256(protocol_path)+"  protocol.json\n")
    retrieval = json.loads(paths["retrieval_provenance"].read_text())
    retrieval.update(split="heldout", heldout_inputs_used=True, development_inputs_used=False,
                     protocol_path=str(protocol_path), protocol_sha256=io.sha256(protocol_path), n_queries=30)
    retrieval["input_hashes"]["queries"] = io.sha256(paths["expected_queries"])
    paths["retrieval_provenance"].write_text(json.dumps(retrieval))
    paths.pop("expected_count")
    paths["protocol_path"] = protocol_path
    return paths


def completed_reviews(root):
    """Temporary text/provenance fixtures, with no empirical scores or GPUs."""
    paths = fixture(root)
    plan = heldout.prepare_shards(**paths)
    protocol, binding = load_protocol(paths["protocol_path"])
    for entry in plan["shards"]:
        generated, journal, decisions = [], [], []
        fingerprint = f"synthetic_generation_{entry['shard_id']}"
        for original in io.read_rows(Path(entry["inputs"])):
            row = copy.deepcopy(original)
            row["rewrites"] = ["Rewrite A: "+row["instruction"], "Rewrite B: "+row["instruction"]]
            raw = json.dumps({"rewrites": row["rewrites"]})
            row["rewrite_provenance"] = {"source_query_id": row["query_id"],
                "source_instruction_sha256": hashlib.sha256(row["instruction"].encode()).hexdigest(),
                "generator_id": protocol["common_generation_profile"]["model_id"],
                "generator_revision": protocol["common_generation_profile"]["model_revision"],
                "generator_run_fingerprint": fingerprint,
                "prompt_sha256": protocol["common_generation_profile"]["rewrite_system_sha256"],
                "benchmark_paraphrases_used": False, "image_input_used": False,
                "raw_response_sha256": hashlib.sha256(raw.encode()).hexdigest()}
            generated.append(row)
            journal.append({"query_id": row["query_id"], "run_fingerprint": fingerprint,
                            "rewrites": row["rewrites"], "raw_response": raw})
            decisions.append({"query_id": row["query_id"], "status": "pass", "edits": [],
                              "notes": "Synthetic source-only contract fixture."})
        gen = Path(entry["generated_rewrites"])
        write_rows(gen, generated)
        write_rows(gen.with_suffix(".jsonl.judgments.jsonl"), journal)
        config = {**protocol["common_generation_profile"], "mode": "generate_rewrites",
                  "input_sha256": io.sha256(Path(entry["inputs"]))}
        gen.with_suffix(".jsonl.provenance.json").write_text(json.dumps({
            "run_fingerprint": fingerprint, "configuration": config,
            "runtime": protocol["common_runtime_profile"]}))
        gen.with_suffix(".jsonl.summary.json").write_text(json.dumps({
            "mode": "generate_rewrites", "complete_inputs": len(generated),
            "rewrite_count": 2*len(generated), "run_fingerprint": fingerprint}))
        decision_path = gen.parent/"review_decisions.json"
        decision_path.write_text(json.dumps({"source_generation_sha256": io.sha256(gen),
            "reviewer": "Synthetic contract test", "decisions": decisions}))
        curator.curate(gen.parent, decision_path, paths["protocol_path"], paths["output_dir"]/"shards.json")
    analysis = root/"analysis_plan.json"
    analysis.write_text(json.dumps({"protocol": binding, "frozen_files": {
        "src/budgeted_cir.py": io.sha256(io.ROOT/"src/budgeted_cir.py")}}))
    return paths, plan, analysis


class HeldoutShardTests(unittest.TestCase):
    def test_unequal_balanced_shards_keep_multi_intent_reference_component_whole(self):
        with tempfile.TemporaryDirectory() as temporary:
            paths = fixture(Path(temporary))
            plan = heldout.prepare_shards(**paths)
            self.assertEqual(sorted(plan["shard_input_counts"]), [6, 6, 6, 12])
            owner = [entry for entry in plan["shards"] if "group_0" in entry["reference_groups"]]
            self.assertEqual(len(owner), 1)
            self.assertEqual(owner[0]["input_count"], 12)
            self.assertEqual(plan["expected_judgments"], 1800)
            self.assertTrue(plan["heldout_inputs_used"])
            self.assertFalse(plan["development_inputs_used"])
            heldout.prepare_shards(**paths)  # Exact resume is read-only/idempotent.

    def test_protocol_drift_and_development_rows_are_rejected_before_artifacts(self):
        for mutation in ("protocol", "development_row", "missing_input"):
            with self.subTest(mutation=mutation), tempfile.TemporaryDirectory() as temporary:
                paths = fixture(Path(temporary))
                if mutation == "protocol":
                    value = json.loads(paths["protocol_path"].read_text())
                    value["seed"] += 1
                    paths["protocol_path"].write_text(json.dumps(value))
                else:
                    data = io.read_rows(paths["source"])
                    if mutation == "development_row":
                        data[0]["split"] = "development"
                    else:
                        data.pop()
                    write_rows(paths["source"], data)
                with self.assertRaises(ValueError):
                    heldout.prepare_shards(**paths)
                self.assertFalse(paths["output_dir"].exists())


class HeldoutReviewClosureTests(unittest.TestCase):
    def test_global_closure_preserves_all_reviews_and_detects_later_edit(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            paths, plan, analysis = completed_reviews(root)
            plan_path = paths["output_dir"]/"shards.json"
            result = curator.close_reviews(paths["protocol_path"], plan_path, analysis_plan_path=analysis)
            self.assertEqual(result["input_count"], 30)
            self.assertEqual(len(result["shards"]), 4)
            self.assertTrue(result["all_reviews_closed_before_scoring"])
            self.assertEqual(curator.verify_closed(paths["protocol_path"], plan_path), result)
            decision = Path(plan["shards"][0]["inputs"]).parent/"review_decisions.json"
            changed = json.loads(decision.read_text())
            changed["decisions"][0]["notes"] += " Changed after closure."
            decision.write_text(json.dumps(changed))
            with self.assertRaisesRegex(ValueError, "decisions changed"):
                curator.verify_closed(paths["protocol_path"], plan_path)

    def test_late_closure_is_rejected_before_existing_score_process(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            paths, plan, analysis = completed_reviews(root)
            score = Path(plan["shards"][0]["model_scores"])
            score.with_suffix(".jsonl.provenance.json").write_text('{"synthetic": true}')
            with self.assertRaisesRegex(ValueError, "Scoring artifacts already exist"):
                curator.close_reviews(paths["protocol_path"], paths["output_dir"]/"shards.json",
                                      analysis_plan_path=analysis)
            self.assertFalse((root/"review_closure.json").exists())

    def test_runtime_must_match_frozen_development_configuration(self):
        with tempfile.TemporaryDirectory() as temporary:
            paths = fixture(Path(temporary))
            protocol, _ = load_protocol(paths["protocol_path"])
            runtime = dict(protocol["common_runtime_profile"])
            self.assertEqual(require_runtime_profile(runtime, protocol), runtime)
            runtime["gpu_name"] = "different_GPU"
            with self.assertRaisesRegex(ValueError, "frozen development runtime"):
                require_runtime_profile(runtime, protocol)


if __name__ == "__main__":
    unittest.main()
